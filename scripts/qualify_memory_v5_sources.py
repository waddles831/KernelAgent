"""Revalidate frozen source implementations under v3 without sampling models."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from scripts.supervise_semantic_validation import rows,read,write,utc
from kernelbench_runner.adapter import wrap_kernel_as_modelnew
from kernelbench_runner.project_test import build_kernelagent_test_from_path
from kernelbench_runner.semantic_v3 import IMPLEMENTATION_SHA256

ROOT=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(source,output):
    output.mkdir(parents=True,exist_ok=False)
    jobs={};banks=[]
    def add(tid,text,origin):
        digest=hashlib.sha256(text.encode()).hexdigest();key=f'{tid:03d}_{digest}'
        if key not in jobs:
            directory=output/'cases'/key;directory.mkdir(parents=True)
            raw=directory/'kernel_function.py';raw.write_text(text)
            problem=next((ROOT.parent/'KernelBench/KernelBench/level1').glob(f'{tid}_*.py'))
            adapter=directory/'ModelNew.py';adapter.write_text(wrap_kernel_as_modelnew(problem.read_text(),text,invocation_protocol='explicit-state-v1'))
            test=directory/'test.py';test.write_text(build_kernelagent_test_from_path(problem,seed=42,evaluation_protocol='semantic-v3',invocation_protocol='explicit-state-v1',num_correct_trials=5))
            jobs[key]={'id':key,'task_id':tid,'raw':str(raw),'raw_sha256':digest,'adapter':str(adapter),'adapter_sha256':sha(adapter),'problem':str(problem),'problem_sha256':sha(problem),'test_sha256':sha(test),'origins':[]}
        jobs[key]['origins'].append(origin);return key
    for repeat in (1,2,3):
        config=read(source/'configs'/f'source_r{repeat:02d}_normal.json');bank=Path(config['memory_dir']);run=Path(config['output_root'])/config['experiment_name']
        available={}
        for f in run.rglob('optimization_attempts.jsonl'):
            tid=int(next(p.split('_')[0] for p in f.parts if p[:3].isdigit() and '_' in p))
            for outer in rows(f):
                for a in outer.get('attempts',[]):
                    for role in ('parent_source','candidate_source'):
                        text=a.get(role)
                        if text:available[(tid,hashlib.sha256(text.encode()).hexdigest())]=text
        records=rows(bank/'attempts.jsonl');mapping={}
        for a in records:
            if a.get('phase')!='optimization':continue
            e=a.get('experience') or {};entry={}
            for role,digest in [('parent',e.get('parent_sha256')),('candidate',a.get('candidate_sha256'))]:
                text=available.get((a['task_id'],digest))
                if not text:raise ValueError(f'Missing exact {role} source {a["record_id"]}')
                entry[role]=add(a['task_id'],text,{'repeat':repeat,'record_id':a['record_id'],'role':role})
            mapping[a['record_id']]=entry
        tasks=rows(bank/'task_results.jsonl');task_mapping={}
        for t in tasks:
            path=Path(t['artifacts']['kernel_function']);task_mapping[t['record_id']]=add(t['task_id'],path.read_text(),{'repeat':repeat,'record_id':t['record_id'],'role':'final_task'})
        banks.append({'repeat':repeat,'source_bank':str(bank),'config':str(source/'configs'/f'source_r{repeat:02d}_normal.json'),'attempt_jobs':mapping,'task_jobs':task_mapping})
    manifest={'source_campaign':str(source),'implementation_sha256':IMPLEMENTATION_SHA256,'jobs':list(jobs.values()),'banks':banks,'scope':'Exact saved sources; original task shapes and v3 five trials. No LLM calls or new candidates; deduplicate only identical source/task pairs.'}
    write(output/'manifest.json',manifest);return manifest


def run(output,gpus):
    lock=(output/'driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=read(output/'manifest.json')
    if manifest['implementation_sha256']!=IMPLEMENTATION_SHA256:raise ValueError('Stale qualification implementation')
    write(output/'driver.json',{'pid':os.getpid(),'utc':utc()})
    jobs=manifest['jobs'];assigned={gpu:jobs[i::len(gpus)] for i,gpu in enumerate(gpus)}
    def worker(gpu):
        from scripts.wait_for_idle_gpu import sample
        from kernel_perf_agent.kernel_opt.profiler.ncu_profiler import _run_ncu_command
        gpulock=open(f'/tmp/kernelagent-benchmark-gpu-{gpu}.lock','a');fcntl.flock(gpulock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=sample(gpu)
        if state.compute_pids or state.memory_mib>512:raise RuntimeError(f'GPU{gpu} has resident workload; refusing interference')
        for job in assigned[gpu]:
            case=output/'cases'/job['id'];result_path=case/'qualification.json'
            if result_path.exists():
                old=read(result_path)
                if old.get('resolved') and old.get('implementation_sha256')==IMPLEMENTATION_SHA256 and old.get('source_sha256')==job['raw_sha256']:continue
                raise RuntimeError('Existing unresolved result requires inspection, not a blind rerun')
            if sha(job['raw'])!=job['raw_sha256'] or sha(job['adapter'])!=job['adapter_sha256'] or sha(job['problem'])!=job['problem_sha256']:raise ValueError('Source fingerprint changed')
            write(output/f'gpu{gpu}_status.json',{'phase':'running','job':job['id'],'utc':utc(),'pid':os.getpid()})
            payload=case/'evaluation.json';cmd=[sys.executable,'-m','kernelbench_runner.evaluate_one','--problem',job['problem'],'--modelnew',job['adapter'],'--output',str(payload),'--seed','42','--num-correct-trials','5','--warmup-ms','1000','--rep-ms','100','--gpu-lock-id',str(gpu),'--gpu-arch','Ampere','--evaluation-protocol','semantic-v3','--invocation-protocol','explicit-state-v1','--correctness-only','--benchmark-cache-policy','preallocate']
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),KERNELAGENT_FAIR_COMPARISON='1',KERNELAGENT_INVOCATION_PROTOCOL='explicit-state-v1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
            started=time.monotonic();result=_run_ncu_command(cmd,cwd=str(ROOT),env=env,timeout=900)
            (case/'evaluation.log').write_text(result.stdout+'\n'+result.stderr)
            value=read(payload) if payload.exists() else {};meta=value.get('metadata',{});trials=meta.get('correctness_trials',{}).get('results',[])
            resolved=result.returncode==0 and len(trials)==5 and meta.get('evaluation_protocol')=='semantic-v3' and meta.get('candidate_sha256')==job['adapter_sha256'] and meta.get('problem_sha256')==job['problem_sha256'] and all(t.get('implementation_sha256')==IMPLEMENTATION_SHA256 for t in trials)
            write(result_path,{'source_sha256':job['raw_sha256'],'problem_sha256':job['problem_sha256'],'implementation_sha256':IMPLEMENTATION_SHA256,'evaluation_protocol':'semantic-v3','invocation_protocol':'explicit-state-v1','resolved':resolved,'all_passed':resolved and value.get('correct') is True,'test_sha256':job['test_sha256'],'trials':trials,'evaluation':str(payload),'evaluation_sha256':sha(payload) if payload.exists() else None,'exit_code':result.returncode,'elapsed_s':time.monotonic()-started,'scope':'New correctness qualification only; original generation/selection and timing remain semantic-v2 observations'})
            if not resolved:raise RuntimeError(f'Qualification unresolved: {job["id"]}')
        write(output/f'gpu{gpu}_status.json',{'phase':'completed','jobs':len(assigned[gpu]),'utc':utc()})
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:list(pool.map(worker,gpus))
    results=[read(output/'cases'/j['id']/'qualification.json') for j in jobs]
    write(output/'qualification_complete.json',{'complete':True,'jobs':len(jobs),'passed':sum(r['all_passed'] for r in results),'failed':sum(not r['all_passed'] for r in results),'implementation_sha256':IMPLEMENTATION_SHA256,'manifest_sha256':sha(output/'manifest.json'),'utc':utc()})


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--prepare',action='store_true');p.add_argument('--gpus',default='0,1,2,3');a=p.parse_args()
    if a.prepare:print(json.dumps({'jobs':len(prepare(a.source.resolve(),a.output.resolve())['jobs'])}));return
    run(a.output.resolve(),[int(x) for x in a.gpus.split(',')])

if __name__=='__main__':main()
