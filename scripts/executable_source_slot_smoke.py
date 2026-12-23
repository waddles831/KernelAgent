"""Three selected zero-LLM production-component source-slot checks."""
import argparse,fcntl,hashlib,json,logging,math,os,shutil,subprocess,sys,threading
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from scripts.supervise_semantic_validation import read,write,utc
ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'runs/executable_source_slot_smoke_import_fix_20261103'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare():
    if B.exists():raise RuntimeError('Existing batch; no overwrite')
    cases=[];inputs={}
    for name,repeat,task in [('accept',2,59),('regression',1,59),('semantic_boundary',2,16)]:
        run=ROOT/f'runs/related_transfer_loop_structure_20261103/experiments/related_r{repeat:02d}_normal'
        payload=read(next(run.glob(f'kernels/{task:03d}*/memory_config.json')))
        q=json.loads(next(run.glob(f'logs/{task:03d}*/optimization/optimization_retrievals.jsonl')).read_text().splitlines()[0])
        payload.update(source_candidate_protocol='source-slot-v1',task_id=task,run_id=run.name,phase='optimization',compatibility=q['compatibility'])
        folder=B/'inputs'/name;folder.mkdir(parents=True,exist_ok=False);write(folder/'payload.json',payload)
        parent=next(run.glob(f'kernels/{task:03d}*/kernel_function.py'));(folder/'parent.py').write_bytes(parent.read_bytes())
        problem=Path(payload['task_features']['source_path']);(folder/'problem.py').write_bytes(problem.read_bytes())
        cases.append({'name':name,'repeat':repeat,'task_id':task,'folder':str(folder),'seed':130042+len(cases)*1000})
        for p in [parent,problem,*[p for p in (run/'memory').rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl','.txt')]]:inputs[str(p)]=sha(p)
    (B/'PREREG.txt').write_text('''Infrastructure recovery after original smoke failed before a source attempt: direct benchmark script resolved installed older checkout; fixed root bootstrap and finite baseline check. Original failed batch preserved, original cases/seeds unchanged. Three selected functional branches: known earlier source54 useful at r02/task59, source54 slower at r01/task59, and unmodified source1 incompatible with transposed-A task16. Selection by known diagnostic branches, not unbiased performance validation. Exact own earlier candidates chosen automatically by production bridge/scheduler helper, not supplied by test. Production optimizer loop, verifier and benchmark; NCU/LLM diagnosis/reflection disabled for this one-slot component check. One existing slot/case, zero model calls, no refinement/replacement. Baseline must pass semantic-v3 five trials and is freshly timed; source tested with same primary contract and normal internal benchmark. Compare to measured incumbent, no paired/independent speedup claim. Failed source must preserve parent. No new online memory, writes/imports/promotions or full release. GPU3,900s/case; technical exception/timeout holds for child inspection, no duplicate. All3 fixed cases retained even if expected branch differs. This is component integration, not a full manager/runner online study or self-evolution proof.\n''')
    inputs.update({str(p):sha(p) for p in (B/'inputs').rglob('*') if p.is_file()})
    runtime={str(p):sha(p) for f in ('kernel_memory','kernelbench_runner','triton_kernel_agent','utils') for p in (ROOT/f).rglob('*.py')}
    runtime[str(Path(__file__).resolve())]=sha(__file__)
    plan={'cases':cases,'inputs':inputs,'runtime':runtime,'model_calls':0,'gpu':3,'timeout_s':900,'prereg_sha256':sha(B/'PREREG.txt')};write(B/'plan.json',plan);write(B/'launch_review.json',{'passed':True,'plan_sha256':sha(B/'plan.json'),'utc':utc()})
    print(json.dumps({'prepared':str(B),'cases':3,'model_calls':0}))


def case_run(name):
    from kernel_memory.integration import MemoryBridge
    from kernel_memory.executable_candidate import scheduled_worker_kwargs
    from kernelbench_runner.project_test import build_kernelagent_test_from_path
    from triton_kernel_agent.worker import VerificationWorker
    from triton_kernel_agent.opt_worker_component.benchmarking.benchmark import Benchmark
    from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import OptimizationOrchestrator
    plan=read(B/'plan.json');case=next(c for c in plan['cases'] if c['name']==name);src=Path(case['folder']);out=B/'cases'/name;out.mkdir(parents=True,exist_ok=False)
    problem=out/'problem.py';shutil.copy(src/'problem.py',problem)
    payload=scheduled_worker_kwargs({'memory_config':read(src/'payload.json')},1,0)['memory_config']
    bridge=MemoryBridge(payload,allow_historical_read=True)
    selected=bridge.executable_source_candidate();assert selected is not None;write(out/'selected.json',selected['execution'])
    def forbidden(*a,**k):raise AssertionError('Source-slot smoke cannot call model/diagnosis')
    blocked=SimpleNamespace(get_response=forbidden,get_responses=forbidden)
    verifydir=out/'verify';verifydir.mkdir();shutil.copy(problem,verifydir/'problem.py')
    with patch('triton_kernel_agent.worker.get_model_provider',return_value=blocked):
        verifier=VerificationWorker(worker_id=0,workdir=verifydir,log_dir=verifydir,test_timeout_s=900)
    test=[build_kernelagent_test_from_path(problem,seed=case['seed'],evaluation_protocol='semantic-v3',invocation_protocol='explicit-state-v1',num_correct_trials=5)]
    parent=(src/'parent.py').read_text();passed,checked,error=verifier.verify_with_refinement(parent,test,problem.read_text(),max_refine_attempts=0)
    assert passed and checked==parent,error
    artifacts=out/'artifacts';artifacts.mkdir();bench=Benchmark(logging.getLogger(name),artifacts,threading.Lock(),warmup=1000,repeat=100,timing_method='do_bench')
    baseline=bench.benchmark_kernel(src/'parent.py',problem);assert math.isfinite(baseline['time_ms']) and baseline['time_ms']>0, baseline.get('error')
    o=OptimizationOrchestrator.__new__(OptimizationOrchestrator);o.logger=logging.getLogger(name);o.artifact_dir=artifacts;o.output_dir=out/'output';o.output_dir.mkdir();o.attempt_history=deque();o.reflexions=[];o.collect_full_trajectory=True;o.roofline_analyzer=SimpleNamespace(reset_history=lambda:None);o.memory_bridge=bridge;o.verification_worker=verifier;o.benchmarker=bench;o.profiler=SimpleNamespace(profile_kernel=lambda *a,**k:None)
    o._benchmark_baseline=lambda *a,**k:(baseline['time_ms'],baseline,None,0.)
    o._profile_and_analyze=o._generate_optimized_kernel=o._generate_reflexion=forbidden
    success,code,metrics=o.optimize_kernel(parent,problem,test,known_kernel_time=baseline['time_ms'],max_opt_rounds=1)
    assert len(metrics['attempts'])==1 and metrics['rounds']==1
    attempt=metrics['attempts'][0];assert attempt['source_execution']['source_sha256']==selected['execution']['source_sha256']
    assert code==(selected['source'] if attempt['is_improvement'] else parent)
    write(out/'result.json',{'case':case,'worker_success':success,'returned_sha256':hashlib.sha256(code.encode()).hexdigest(),'parent_sha256':hashlib.sha256(parent.encode()).hexdigest(),'baseline':baseline,'metrics':metrics,'model_calls':0,'scope':'Production bridge/optimizer/verifier/benchmark components, archived read-only state; no NCU or full manager-runner online validation.'})
    print(json.dumps({'case':name,'outcome':attempt['source_execution']['outcome'],'before':attempt['time_before_ms'],'after':attempt['time_after_ms'],'model_calls':0}),flush=True)


def run():
    from scripts.wait_for_idle_gpu import wait_for_idle
    locks=[]
    for p in (ROOT/'runs/memory_v5_active_driver.lock',ROOT/'runs/executable_source_slot_smoke.lock'):
        h=p.open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(h)
    if (B/'launch.json').exists():raise RuntimeError('Existing launch, no duplicate')
    plan=read(B/'plan.json');review=read(B/'launch_review.json');assert review['passed'] and review['plan_sha256']==sha(B/'plan.json')
    assert len(plan['cases'])==3 and plan['prereg_sha256']==sha(B/'PREREG.txt')
    write(B/'launch.json',{'pid':os.getpid(),'utc':utc()});completed=[]
    try:
        for case in plan['cases']:
            for p,h in {**plan['inputs'],**plan['runtime']}.items():assert sha(p)==h
            wait_for_idle(3,86400,confirmations=1);write(B/'phase.json',{'phase':'executing','case':case['name'],'utc':utc(),'full_release':False})
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='3',KERNELAGENT_FAIR_COMPARISON='1',KERNELAGENT_PRECISION_POLICY='fp32_ieee_v2',KERNELAGENT_EVALUATION_PROTOCOL='semantic-v3',KERNELAGENT_INVOCATION_PROTOCOL='explicit-state-v1',KERNELAGENT_TEST_TIMEOUT_S='900',KERNELAGENT_BENCHMARK_CACHE_POLICY='preallocate')
            with (B/(case['name']+'.log')).open('w') as log:
                child=subprocess.Popen([sys.executable,'-u','-m','scripts.executable_source_slot_smoke','case','--name',case['name']],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                write(B/(case['name']+'_launch.json'),{'pid':child.pid,'utc':utc()})
                rc=child.wait(timeout=plan['timeout_s'])
            if rc:raise RuntimeError('Component case failed; inspect preserved outputs')
            result=read(B/'cases'/case['name']/'result.json');completed.append({'name':case['name'],'outcome':result['metrics']['attempts'][0]['source_execution']['outcome']});write(B/'progress.json',completed);print(json.dumps(completed[-1]),flush=True)
        write(B/'phase.json',{'phase':'completed_awaiting_review','completed':len(completed),'model_calls':0,'full_release':False,'utc':utc()})
    except Exception as e:
        write(B/'phase.json',{'phase':'requires_inspection','completed':len(completed),'error_type':type(e).__name__,'full_release':False,'utc':utc()});raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run','case'));p.add_argument('--name');a=p.parse_args();prepare() if a.action=='prepare' else case_run(a.name) if a.action=='case' else run()
