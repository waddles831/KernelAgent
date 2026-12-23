"""Version-fingerprinted saved-candidate revalidation; no generation or benchmark."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import signal
import time
from datetime import datetime,timezone
from kernelbench_runner.semantic_contract import IMPLEMENTATION_SHA256

ROOT=Path(__file__).resolve().parents[1]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--previous',type=Path);p.add_argument('--tasks',default='20,28,32,33');p.add_argument('--gpu',type=int,default=3)
    p.add_argument('--arms',nargs='+',choices=['plus','minus','minus_control'],default=['plus','minus'])
    p.add_argument('--resume',action='store_true',help='Reuse only exactly fingerprint-matched completed results')
    p.add_argument('--case-timeout',type=int,default=300,help='Independent diagnostic wall-clock limit; does not change formal evaluation or API budgets')
    a=p.parse_args()
    if a.gpu!=3:p.error('This validation is reserved for experimental GPU3')
    a.output.mkdir(parents=True,exist_ok=a.resume)
    for f in ('semantic_contract.py','evaluate_one.py','project_test.py'):
        shutil.copy2(ROOT/'kernelbench_runner'/f,a.output/f)
    plus=Path(json.loads((ROOT/'runs/active_memory_quality_v4.json').read_text())['batch'])/'full'
    minus=Path(json.loads((ROOT.parent/'KernelAgent/runs/active_full_repair.json').read_text())['batch'])
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),KERNELAGENT_FAIR_COMPARISON='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
    report={'scope':'Independent semantic-v2 diagnostics on fixed saved candidates and original task shapes. Five original trial seeds; no model calls, candidate selection or replacement timing.','utc':datetime.now(timezone.utc).isoformat(),'implementation_sha256':IMPLEMENTATION_SHA256,'task_ids':[int(x) for x in a.tasks.split(',')],'arms':a.arms,'rows':[],'complete':False}
    def save():
        tmp=a.output/'audit.json.tmp';tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(a.output/'audit.json')
    # Separate driver ownership from evaluator's per-GPU benchmarking lock.
    lock=open(f'/tmp/kernelagent-semantic-validation-gpu-{a.gpu}.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    benchmark_lock=open(f'/tmp/kernelagent-benchmark-gpu-{a.gpu}.lock','a');fcntl.flock(benchmark_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (a.output/'driver.pid').write_text(str(os.getpid())+'\n');save()
    choices={'plus':(plus,'r01_o_plus_m_plus'),'minus':(minus,'r01_o_plus_m_minus'),'minus_control':(minus,'r01_o_minus_m_minus')}
    for tid in [int(x) for x in a.tasks.split(',')]:
        for label in a.arms:
            batch,arm=choices[label]
            directory=next((batch/'experiments'/arm/'kernels').glob(f'{tid:03d}_*'));original=json.loads((directory/'task_result.json').read_text());candidate=Path(original['artifacts']['modelnew']);problem=next((ROOT.parent/'KernelBench/KernelBench/level1').glob(f'{tid}_*.py'));output=a.output/f'{label}_task{tid}.json';previous=a.previous/f'{label}_task{tid}.json' if a.previous else None;reused=False
            if a.resume and output.exists():previous=output
            if previous and previous.exists():
                old=json.loads(previous.read_text());trials=old.get('metadata',{}).get('correctness_trials',{}).get('results',[])
                if len(trials)==5 and all(x.get('implementation_sha256')==IMPLEMENTATION_SHA256 for x in trials) and old.get('metadata',{}).get('candidate_sha256')==digest(candidate) and old.get('metadata',{}).get('problem_sha256')==digest(problem) and old.get('metadata',{}).get('correctness_only') is True and old.get('metadata',{}).get('evaluation_protocol')=='semantic-v2' and [t.get('seed') for t in trials]==[42+17171*(i+1) for i in range(5)]:
                    if previous.resolve()!=output.resolve():shutil.copy2(previous,output)
                    reused=True
            if not reused:
                from scripts.wait_for_idle_gpu import sample
                gpu=sample(a.gpu)
                if gpu.compute_pids or gpu.memory_mib>512:raise RuntimeError('GPU3 acquired another resident workload; refusing to interfere')
                cmd=[sys.executable,'-m','kernelbench_runner.evaluate_one','--problem',str(problem),'--modelnew',str(candidate),'--output',str(output),'--seed','42','--num-correct-trials','5','--warmup-ms','1000','--rep-ms','100','--gpu-lock-id',str(a.gpu),'--gpu-arch','Ampere','--benchmark-cache-policy','preallocate','--evaluation-protocol','semantic-v2','--correctness-only']
                log_path=a.output/f'{label}_task{tid}.log'
                if log_path.exists():
                    shutil.copy2(log_path,log_path.with_name(log_path.name+'.before_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')))
                with log_path.open('w') as log:
                    proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    started=time.monotonic()
                    while True:
                        elapsed=time.monotonic()-started
                        report['running']={'task_id':tid,'arm':label,'pid':proc.pid,'elapsed_s':round(elapsed,1),'case_timeout_s':a.case_timeout,'updated_utc':datetime.now(timezone.utc).isoformat()};save()
                        try:code=proc.wait(timeout=max(.01,min(60,a.case_timeout-elapsed)));break
                        except subprocess.TimeoutExpired:
                            if time.monotonic()-started<a.case_timeout:continue
                            os.killpg(proc.pid,signal.SIGKILL);proc.wait();code=f'timeout_{a.case_timeout}s';break
                report.pop('running',None)
                if code!=0:
                    row={'task_id':tid,'arm':label,'correct':None,'runtime_success':False,'qualification_status':'unresolved_timeout' if isinstance(code,str) else 'unresolved_process_error','exit_code':code,'candidate':str(candidate),'candidate_sha256':digest(candidate),'problem_sha256':digest(problem),'errors':[str(code)],'log':str(log_path),'case_timeout_s':a.case_timeout}
                    report['rows'].append(row);save();print(json.dumps(row),flush=True)
                    continue
            result=json.loads(output.read_text());trials=result.get('metadata',{}).get('correctness_trials',{}).get('results',[])
            if len(trials)!=5:
                row={'task_id':tid,'arm':label,'correct':None,'runtime_success':result.get('runtime_success',False),'qualification_status':'unresolved_incomplete_evaluation','candidate':str(candidate),'candidate_sha256':digest(candidate),'problem_sha256':digest(problem),'result':str(output),'errors':[result.get('fatal_error') or 'Five semantic trials not completed']}
                report['rows'].append(row);save();print(json.dumps(row),flush=True)
                continue
            assert all(t.get('implementation_sha256')==IMPLEMENTATION_SHA256 for t in trials)
            row={'task_id':tid,'arm':label,'correct':result['correct'],'runtime_success':result['runtime_success'],'result':str(output),'candidate':str(candidate),'candidate_sha256':digest(candidate),'problem_sha256':digest(problem),'reused_identical_verifier_result':reused,'previous_result':str(previous) if previous else None,'errors':[t.get('error') for t in trials if not t['passed']]}
            report['rows'].append(row);save();print(json.dumps(row),flush=True)
    report['complete']=True;report['all_resolved']=all(r['correct'] is not None for r in report['rows']);save()

if __name__=='__main__':main()
