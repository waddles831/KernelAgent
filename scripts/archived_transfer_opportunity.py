"""Exact own earlier source54 finals on target59; no model or memory writes."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from scripts.supervise_semantic_validation import read, write, utc

ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'runs/source54_final_target59_opportunity_20261103'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    if B.exists():raise RuntimeError('Existing batch; never overwrite')
    inputs={};trials=[]
    for repeat in (1,2,3):
        run=ROOT/f'runs/related_transfer_loop_structure_20261103/experiments/related_r{repeat:02d}_normal'
        results=read_rows(run/'task_results.jsonl');rows={r['task_id']:r for r in results}
        source=next(run.glob('kernels/054*/kernel_function_optimized.py'))
        initial=next(run.glob('kernels/059*/kernel_function.py'))
        final=next(run.glob('kernels/059*/kernel_function_optimized.py'))
        evidence=next(run.glob('logs/059*/optimization/optimization_attempts.jsonl'))
        assert source.read_text()==rows[54]['metadata']['optimization']['kernel_code']
        assert final.read_text()==rows[59]['metadata']['optimization']['kernel_code']
        assert initial.read_text()==read_rows(evidence)[0]['attempts'][0]['parent_source']
        problem=ROOT.parent/'KernelBench/KernelBench/level1/59_conv_standard_3D__asymmetric_input__square_kernel.py'
        assert sha(problem)==rows[59]['metadata']['benchmark']['metadata']['problem_sha256']
        folder=B/'sources'/f'r{repeat:02d}';folder.mkdir(parents=True,exist_ok=False)
        for name,path in (('source54',source),('initial59',initial),('final59',final),('problem59',problem)):
            (folder/(name+'.py')).write_bytes(path.read_bytes())
            inputs[str(path)]=sha(path);inputs[str(folder/(name+'.py'))]=sha(path)
        inputs[str(run/'task_results.jsonl')]=sha(run/'task_results.jsonl');inputs[str(evidence)]=sha(evidence)
        for control in (('initial59','final59') if repeat!=2 else ('final59','initial59')):
            trials.append({'name':f'r{repeat:02d}_{control}_vs_source54','repeat':repeat,'control':control,
                'seed':110042+repeat*1000,'folder':str(folder),'condition_sha256':sha(problem)})
    prereg='''Archived target opportunity diagnostic, selected because source54 final was omitted before semantic selection, not by measured target transfer results.
All3 normal related-study trajectories included, no favorable source/target replacement. Each own earlier54 final is applied UNMODIFIED to59. Compare to that trajectory's59 initial and final, six fixed fresh-process sessions;3 alternating samples/session,5 semantic-v3 checks per implementation. Seeds111042/112042/113042; contrast order initial/final, final/initial, initial/final. GPU3,900s/session,0 model calls/no memory imports/promotions. Ordinary semantic failures retained with missing timings, no replacements; technical failure/timeout holds for inspection of actual child.
Control latency/source54 latency>1 favors archived source code. Report all6 outcomes; stable target opportunity requires both contrasts valid and>1.02 in all3 source trajectories. Source trajectories differ in code; do not call this three independent repeats of one exact candidate. Original59 states may inherit memory; this is not memory-on/off causality, online learning, heldout evidence, isolated algorithm mechanism, or full-release permission. No agent chose/rewrote these candidates.
'''
    (B/'PREREG.txt').write_text(prereg)
    runtime={str(p):sha(p) for folder in ('kernel_memory','kernelbench_runner','utils') for p in (ROOT/folder).rglob('*.py')}
    for p in (Path(__file__).resolve(),ROOT/'scripts/measure_memory_pair.py',ROOT/'scripts/wait_for_idle_gpu.py',ROOT/'triton_kernel_agent/opt_worker_component/benchmarking/compiler_resources.py'):runtime[str(p)]=sha(p)
    plan={'trials':trials,'inputs':inputs,'runtime':runtime,'gpu_id':3,'session_timeout_s':900,'model_calls':0,'prereg_sha256':sha(B/'PREREG.txt')}
    write(B/'plan.json',plan);write(B/'launch_review.json',{'passed':True,'plan_sha256':sha(B/'plan.json'),'utc':utc(),'all3_own_source_trajectories':True,'initial_final_source_identity_checked':True})
    print(json.dumps({'prepared':str(B),'sessions':6,'model_calls':0}))

def read_rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]

def run():
    from scripts.wait_for_idle_gpu import wait_for_idle
    locks=[]
    for p in (ROOT/'runs/memory_v5_active_driver.lock',ROOT/'runs/archived_transfer_opportunity.lock'):
        h=p.open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(h)
    if (B/'launch.json').exists():raise RuntimeError('Existing launch: no duplicate/retry')
    plan=read(B/'plan.json');review=read(B/'launch_review.json')
    assert review['passed'] and review['plan_sha256']==sha(B/'plan.json') and len(plan['trials'])==6
    assert sha(B/'PREREG.txt')==plan['prereg_sha256']
    for path,v in {**plan['inputs'],**plan['runtime']}.items():assert sha(path)==v
    write(B/'launch.json',{'pid':os.getpid(),'utc':utc()});results=[]
    try:
        for t in plan['trials']:
            for path,v in {**plan['inputs'],**plan['runtime']}.items():assert sha(path)==v
            wait_for_idle(3,86400,confirmations=1)
            out=B/'measurements'/t['name'];out.mkdir(parents=True,exist_ok=False);src=Path(t['folder'])
            cmd=[sys.executable,'-m','scripts.measure_memory_pair','--problem',str(src/'problem59.py'),
                '--parent',str(src/(t['control']+'.py')),'--candidate',str(src/'source54.py'),
                '--condition-sha256',t['condition_sha256'],'--seed',str(t['seed']),
                '--evaluation-protocol','semantic-v3','--compiler-resources-output',str(out/'resources.json'),
                '--output',str(out/'measurement.json')]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='3',KERNELAGENT_PRECISION_POLICY='fp32_ieee_v2',
                KERNELAGENT_INVOCATION_PROTOCOL='explicit-state-v1',KERNELAGENT_EVALUATION_PROTOCOL='semantic-v3',KERNELAGENT_BENCHMARK_CACHE_POLICY='preallocate')
            write(B/'phase.json',{'phase':'measuring','trial':t['name'],'utc':utc(),'model_calls':0,'full_release':False})
            with (out/'driver.log').open('w') as log:
                proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                write(out/'launch.json',{'pid':proc.pid,'utc':utc(),'command':cmd})
                try:rc=proc.wait(timeout=plan['session_timeout_s'])
                except subprocess.TimeoutExpired:raise RuntimeError('Child may still be live; inspect, never duplicate')
            if not (out/'measurement.json').exists():raise RuntimeError('Technical measurement failure')
            m=read(out/'measurement.json');passed=m.get('semantic_passed') is True
            if rc!=(0 if passed else 1):raise RuntimeError('Inconsistent measurement exit/status')
            ratio=statistics.median(m['parent_samples_ms'])/statistics.median(m['candidate_samples_ms']) if passed else None
            results.append({**t,'semantic_passed':passed,'ratio_control_over_source':ratio,'output':str(out/'measurement.json'),'output_sha256':sha(out/'measurement.json')})
            write(B/'progress.json',results);print(json.dumps(results[-1]),flush=True)
        write(B/'phase.json',{'phase':'completed_awaiting_actual_review','utc':utc(),'completed_sessions':6,'model_calls':0,'full_release':False})
    except Exception as e:
        write(B/'phase.json',{'phase':'requires_inspection','utc':utc(),'error_type':type(e).__name__,'completed_sessions':len(results),'full_release':False});raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run'));args=p.parse_args()
    prepare() if args.action=='prepare' else run()
