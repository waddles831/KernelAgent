"""Replay fixed diagnostic prompts under phase-v1; never starts an experiment.

Uses fresh API samples/cache; no retries based on answer quality. Optional GPU
checks run all four attention candidates against the original problem shape.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--verify-task97',action='store_true')
    parser.add_argument('--gpu-id',type=int,default=0)
    parser.add_argument('--resume',action='store_true',help='Reuse completed fixed cases; never resample their responses')
    args=parser.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=args.resume)
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    os.environ['OPENAI_API_KEY']=os.environ['DEEPSEEK_API_KEY']
    os.environ['OPENAI_BASE_URL']='https://api.deepseek.com'
    os.environ['KERNELAGENT_FAIR_COMPARISON']='1'
    os.environ['KERNELAGENT_LLM_POLICY']='phase-v1'
    os.environ['KERNELAGENT_LLM_EVENTS']=str(out/'requests.jsonl')
    os.environ['KERNELAGENT_RESPONSE_CACHE_DIR']=str(out/'response_cache')
    os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu_id)
    os.environ['TRITON_F32_DEFAULT']='ieee'
    from utils.providers.openai_provider import OpenAIProvider
    from utils.providers.phase_policy import PROFILES
    from triton_kernel_agent.prompt_manager import PromptManager
    from triton_kernel_agent.agent import TritonKernelAgent
    from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import OptimizationAttempt
    from kernelbench_runner.project_test import build_kernelagent_test_from_path,run_contract_test
    from kernelbench_runner.fairness import validate_fp32_source
    provider=OpenAIProvider();pm=PromptManager()
    plan=json.loads((args.batch/'plan.json').read_text())
    config=json.loads((args.batch/'configs/r01_o_plus_m_plus.json').read_text())
    dataset=Path(config['kernelbench_path'])/'KernelBench/level1'
    if not dataset.exists():dataset=Path(config['kernelbench_path'])/'level1'
    logs=args.batch/'experiments/r01_o_plus_m_plus/logs'
    cases=[];problems={}
    for task,n in [(97,4),(64,1)]:
        problem=next(dataset.glob(f'{task}_*.py'));problems[task]=problem
        prompt=pm.render_kernel_generation_prompt(problem.read_text(),build_kernelagent_test_from_path(problem))
        cases.append((f'generation_{task}','generation',prompt,n))
    for task in (40,42):
        prompt=next(logs.glob(f'{task:03d}*/optimization/workers/w0/r1/artifacts/round001_opt_prompt.txt')).read_text()
        cases.append((f'optimization_{task}','optimization',prompt,1))
    prompt=next(logs.glob('040*/optimization/workers/w0/r1/logs/round001_bottleneck_prompt.txt')).read_text()
    cases.append(('analysis_40','analysis',prompt,1))
    evidence=next(logs.glob('001*/optimization/optimization_attempts.jsonl'))
    raw=json.loads(evidence.read_text().splitlines()[0])['attempts'][0]
    cases.append(('reflexion_1','reflexion',pm.render_reflexion_prompt(OptimizationAttempt.from_dict(raw)),1))
    def sample(case):
        name,phase,prompt,n=case
        directory=out/name
        if args.resume and (directory/'result.json').exists():
            assert (directory/'prompt.txt').read_text()==prompt, 'Resume prompt differs'
            result=json.loads((directory/'result.json').read_text())
            assert result['phase']==phase
            assert result.get('error_type') or len(result.get('responses',[]))==n
            for response in result.get('responses',[]):
                metadata=response['request_metadata']
                assert metadata['policy']=='phase-v1' and metadata['phase']==phase
                assert all(metadata[key]==PROFILES[phase][key] for key in ('max_tokens','reasoning_effort'))
                assert metadata['deadline_s']==min(PROFILES[phase]['deadline_s'],float(os.environ.get('KERNELAGENT_LLM_TIMEOUT_S','1200')))

            return result
        directory.mkdir(exist_ok=args.resume);(directory/'prompt.txt').write_text(prompt)
        try:
            replies=provider.get_multiple_responses('deepseek-flash',[{'role':'user','content':prompt}],n=n,phase=phase)
            rows=[]
            for i,reply in enumerate(replies):
                (directory/f'reply_{i}.txt').write_text(reply.content)
                row=asdict(reply);row.pop('content');row['content_chars']=len(reply.content)
                if phase in ('generation','optimization'):
                    code=TritonKernelAgent._extract_code_from_response(None,reply.content,prefer_kernel_function=True)
                    try:
                        validate_fp32_source(code or '')
                        assert code and 'def kernel_function' in code
                        (directory/f'kernel_{i}.py').write_text(code)
                        row['valid_fp32_python']=True
                    except Exception as exc:row['validation_error']=str(exc)
                elif phase in ('analysis','reflexion'):
                    try:
                        text=reply.content.strip()
                        if text.startswith('```'):text='\n'.join(text.splitlines()[1:-1])
                        json.loads(text);row['valid_json']=True
                    except ValueError:row['valid_json']=False
                rows.append(row)
            result={'name':name,'phase':phase,'responses':rows}
        except Exception as exc:result={'name':name,'phase':phase,'error_type':type(exc).__name__}
        (directory/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({'case':name,'done':True,'error':result.get('error_type')}),flush=True)
        return result
    with ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(sample,cases))
    report={'policy':'phase-v1','profiles':PROFILES,'source_batch':str(args.batch.resolve()),'cases':results}
    if args.verify_task97:
        import fcntl
        with open(f'/tmp/kernelagent-benchmark-gpu-{args.gpu_id}.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            from scripts.wait_for_idle_gpu import wait_for_idle
            wait_for_idle(args.gpu_id, timeout_s=600)
            gpu=[]
            for i in range(4):
                kernel=out/'generation_97'/f'kernel_{i}.py'
                if not kernel.exists():gpu.append({'candidate':i,'passed':False,'reason':'no valid code'});continue
                passed,output=run_contract_test(kernel.read_text(),build_kernelagent_test_from_path(problems[97]),workdir=out/f'gpu_97_{i}',timeout_s=300)
                (out/f'gpu_97_{i}.log').write_text(output)
                gpu.append({'candidate':i,'passed':passed})
                print(json.dumps({'gpu_candidate':i,'passed':passed}),flush=True)
            report['gpu_verification']=gpu
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return int(any(c.get('error_type') or any(not r['content_chars'] or r.get('finish_reason')!='stop' or r.get('validation_error') or r.get('valid_json') is False for r in c.get('responses',[])) for c in results) or (args.verify_task97 and not all(r['passed'] for r in report['gpu_verification'])))

if __name__=='__main__':raise SystemExit(main())
