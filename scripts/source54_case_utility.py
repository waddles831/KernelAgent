"""Zero-LLM exact archived case vs parent/final: no task-transfer claims."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from scripts.supervise_semantic_validation import read,write,utc

ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'runs/source54_case_utility_20261103'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    if B.exists():raise RuntimeError('Existing batch; inspect rather than overwrite')
    run=ROOT/'runs/related_transfer_loop_structure_20261103/experiments/related_r02_normal'
    evidence=next(run.glob('logs/054*/optimization/optimization_attempts.jsonl'))
    raw=[json.loads(l) for l in evidence.read_text().splitlines()]
    a=raw[1]['attempts'][0]
    assert hashlib.sha256(a['candidate_source'].encode()).hexdigest()=='50589b1880d8fae8d9c8e5f2374911efe995aca05090b184d615d3bc49d7f5da'
    rows=[json.loads(l) for l in (run/'memory/attempts.jsonl').read_text().splitlines()]
    exp=next(r['experience'] for r in rows if r['record_id']=='attempt_afc813caed4d43989cc8eb60b7958522')
    final=next(run.glob('kernels/054*/kernel_function_optimized.py'))
    result=next(json.loads(l) for l in (run/'task_results.jsonl').read_text().splitlines() if json.loads(l)['task_id']==54)
    assert final.read_text()==result['metadata']['optimization']['kernel_code']
    problem=ROOT.parent/'KernelBench/KernelBench/level1/54_conv_standard_3D__square_input__square_kernel.py'
    assert sha(problem)==exp['qualification_problem_sha256']
    (B/'sources').mkdir(parents=True)
    for name,code in [('parent',a['parent_source']),('case',a['candidate_source']),('final',final.read_text()),('problem',problem.read_text())]:
        (B/'sources'/f'{name}.py').write_text(code)
    assert sha(B/'sources/parent.py')==exp['parent_sha256'] and sha(B/'sources/case.py')==exp['candidate_sha256']
    trials=[]
    for repeat in (1,2,3):
        order=('parent','final') if repeat!=2 else ('final','parent')
        for control in order:trials.append({'name':f'r{repeat:02d}_{control}_vs_case','repeat':repeat,'control':control,'seed':100042+repeat*1000})
    prereg='''Exact archived r02/source54 direct-FMA case utility,0 LLM calls/no memory writes/promotions.
Three independent subprocess sessions per contrast, parent vs case and final selected vs case, seeds101042/102042/103042, order parent/final then final/parent then parent/final. GPU3 only, no external GPU kills.
Both implementations get semantic-v3 five checks in each session. Three alternating paired timings per session, median latency/control divided by case; within-session samples are not independent repeats. Resource probe recorded for case but not timed trace or causal attribution.
Use exact source hashes and actual source54 geometry. Six fixed sessions, no replacements or changed code. Technical exception/timeout900s stops for inspection; semantic failure retained as failure, not a favorable resample.
Source parent utility supported only if all3 parent/case ratios>1.02 and semantic checks pass. Final/case contrast tests whether the apparently valuable intermediate case beats final known alternative, with same threshold. Report all ratios regardless of pass. No isolated FMA/loop mechanism or source54→59 transfer proof, no full release.
'''
    (B/'PREREG.txt').write_text(prereg)
    files={str(p):sha(p) for p in (B/'sources').glob('*.py')}
    for p in (evidence,final,run/'task_results.jsonl',run/'memory/attempts.jsonl',problem,Path(__file__).resolve()):files[str(p)]=sha(p)
    runtime={str(p):sha(p) for folder in ('kernel_memory','kernelbench_runner','utils') for p in (ROOT/folder).rglob('*.py')}
    for p in (ROOT/'scripts/measure_memory_pair.py',ROOT/'scripts/wait_for_idle_gpu.py'):runtime[str(p)]=sha(p)
    plan={'trials':trials,'inputs':files,'runtime':runtime,'condition_sha256':exp['condition_sha256'],'gpu_id':3,'session_timeout_s':900,'llm_calls':0,'prereg_sha256':sha(B/'PREREG.txt')}
    write(B/'plan.json',plan);write(B/'launch_review.json',{'passed':True,'plan_sha256':sha(B/'plan.json'),'utc':utc(),'exact_source_hashes_confirmed':True})
    print(json.dumps({'batch':str(B),'sessions':6,'model_calls':0,'source_hashes':{p.name:sha(p) for p in (B/'sources').glob('*.py')}}))

def run():
    from scripts.wait_for_idle_gpu import wait_for_idle
    locks=[]
    for p in (ROOT/'runs/memory_v5_active_driver.lock',ROOT/'runs/source54_case_utility.lock'):
        h=p.open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(h)
    if (B/'launch.json').exists():raise RuntimeError('Existing launch; no restart')
    p=read(B/'plan.json');r=read(B/'launch_review.json')
    assert r['passed'] and r['plan_sha256']==sha(B/'plan.json') and len(p['trials'])==6
    assert p['prereg_sha256']==sha(B/'PREREG.txt')
    for path,v in {**p['inputs'],**p['runtime']}.items():assert sha(path)==v
    write(B/'launch.json',{'utc':utc(),'pid':os.getpid()})
    results=[]
    try:
        for trial in p['trials']:
            for path,v in {**p['inputs'],**p['runtime']}.items():assert sha(path)==v
            wait_for_idle(3,86400,confirmations=1)
            folder=B/'measurements'/trial['name'];folder.mkdir(parents=True,exist_ok=False)
            output=folder/'measurement.json'
            cmd=[sys.executable,'-m','scripts.measure_memory_pair','--problem',str(B/'sources/problem.py'),
                '--parent',str(B/'sources'/f'{trial["control"]}.py'),'--candidate',str(B/'sources/case.py'),
                '--condition-sha256',p['condition_sha256'],'--seed',str(trial['seed']),
                '--evaluation-protocol','semantic-v3','--compiler-resources-output',str(folder/'resources.json'),'--output',str(output)]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='3',KERNELAGENT_PRECISION_POLICY='fp32_ieee_v2',KERNELAGENT_INVOCATION_PROTOCOL='explicit-state-v1',KERNELAGENT_EVALUATION_PROTOCOL='semantic-v3',KERNELAGENT_BENCHMARK_CACHE_POLICY='preallocate')
            write(B/'phase.json',{'phase':'measuring','trial':trial['name'],'utc':utc(),'model_calls':0,'full_release':False})
            with (folder/'driver.log').open('w') as log:
                proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                write(folder/'launch.json',{'pid':proc.pid,'utc':utc(),'command':cmd})
                try:rc=proc.wait(timeout=p['session_timeout_s'])
                except subprocess.TimeoutExpired:raise RuntimeError('Measurement still running after timeout; inspect child, do not duplicate')
            if not output.exists():raise RuntimeError('Missing measurement')
            measurement=read(output)
            if rc not in (0,1):raise RuntimeError('Technical measurement failure')
            ratio=None
            if measurement.get('semantic_passed'):
                assert rc==0
                ratio=statistics.median(measurement['parent_samples_ms'])/statistics.median(measurement['candidate_samples_ms'])
            elif rc!=1:raise RuntimeError('Inconsistent failed semantic session')
            results.append({**trial,'ratio_control_over_case':ratio,'semantic_passed':measurement.get('semantic_passed'),'exit_code':rc,'output':str(output),'output_sha256':sha(output)})
            write(B/'progress.json',results);print(json.dumps(results[-1]),flush=True)
        summary={'model_calls':0,'full_release':False,'contrasts':{}}
        for control in ('parent','final'):
            rr=[r for r in results if r['control']==control];ratios=[r['ratio_control_over_case'] for r in rr]
            summary['contrasts'][control]={'ratios':ratios,'all_three_gt_1_02':all(v is not None and v>1.02 for v in ratios)}
        (B/'analysis').mkdir(exist_ok=True);write(B/'analysis/review.json',summary)
        write(B/'phase.json',{'phase':'completed_awaiting_actual_review','utc':utc(),'completed_sessions':6,'model_calls':0,'full_release':False})
    except Exception as e:
        write(B/'phase.json',{'phase':'requires_inspection','error_type':type(e).__name__,'completed_sessions':len(results),'utc':utc(),'full_release':False})
        raise

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=('prepare','run'));args=a.parse_args()
    prepare() if args.action=='prepare' else run()
