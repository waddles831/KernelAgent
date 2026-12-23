"""Future-version zero-model utility/boundary calibration on memory-off starts."""
import argparse
import ast
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from scripts.matmul_opportunity_calibration import read,write,sha,utc,environment,classify,preparation_census
from scripts.recorded_gpu_preflight import admit_once,verify as verify_preflight,VERSION as GPU_PROTOCOL,PreflightHold

ROOT=Path(__file__).resolve().parents[1]
BATCH=ROOT/'runs/untreated_matmul_calibration_20261104'
ORIGIN=ROOT/'runs/memory_v5_unified_full_source_feedback_20261103/experiments/full_o_plus_m_minus'
PREREG=ROOT/'docs/UNTREATED_MATMUL_CALIBRATION_PREREG_20261104.md'
VERSION='untreated-exact-option-v1'


def command(state,trial,folder):
    src=Path(state['inputs'])
    return [sys.executable,'-m','scripts.measure_memory_pair','--problem',str(src/'problem.py'),
        '--parent',str(src/'parent.py'),'--candidate',str(src/'candidate.py'),
        '--condition-sha256',state['condition_sha256'],'--seed',str(trial['seed']),
        '--evaluation-protocol','semantic-v3','--compiler-resources-output',str(folder/'resources.json'),
        '--output',str(folder/'measurement.json')]


def prepare(batch=BATCH):
    from scripts.run_related_transfer_study import audit_off
    if batch.exists():raise RuntimeError('Existing batch, no overwrite/reselection')
    cfg=read(ORIGIN/'config.json');rows=[json.loads(l) for l in (ORIGIN/'task_results.jsonl').read_text().splitlines() if l.strip()]
    assert [r['task_id'] for r in rows]==[1,2,3,4]
    off=audit_off(dict(cfg,task_ids=[1,2,3,4]));assert off['passed'],off
    assert cfg['memory_dir'] is None and cfg['memory_namespace_id'] is None
    by_task={r['task_id']:r for r in rows};source=Path(by_task[1]['artifacts']['kernel_function']).resolve()
    assert source.is_relative_to(ORIGIN) and source.name=='kernel_function_optimized.py'
    opt=by_task[1]['metadata']['optimization']
    assert sha(source)==opt['best_kernel_sha256'] and source.read_text()==opt['kernel_code']
    assert opt['selected_program_id']=='r1_w0'
    assert sum(isinstance(n,ast.Call) and ast.unparse(n.func)=='triton.Config' for n in ast.walk(ast.parse(source.read_text())))==9
    winner=next(ORIGIN.glob('logs/001*/optimization/workers/w0/r1/kernel.py'));assert sha(winner)==sha(source)
    inputs={str(p):sha(p) for p in (ORIGIN/'config.json',ORIGIN/'task_results.jsonl',source,winner,PREREG)}
    census=preparation_census();seen={(r['reference_sha256'],r['candidate_sha256'],r['condition_sha256']) for r in census}
    problems={int(p.name.split('_')[0]):p for p in (ROOT.parent/'KernelBench/KernelBench/level1').glob('*.py') if p.name.split('_')[0].isdigit()}
    states=[];batch.mkdir(parents=True)
    for target in (2,3):
        r=by_task[target];o=r['metadata']['optimization'];parent=next(ORIGIN.glob(f'kernels/{target:03d}*/kernel_function.py'))
        assert r['metadata']['start_kernel']=={'reused':False,'source':None}
        assert o['memory']=={'enabled':False,'mode':'off'} and r['metadata'].get('memory') is None
        assert sha(parent)==o['initial_kernel_sha256']
        verifier=next(ORIGIN.glob(f'logs/{target:03d}*/optimization/initial_verify/kernel.py'));assert sha(verifier)==sha(parent)
        problem=problems[target]
        assert sha(problem)==r['metadata']['benchmark']['metadata']['problem_sha256']
        key=(sha(parent),sha(source),sha(problem));assert key not in seen,'Prior exact pair: no substitute'
        folder=batch/'inputs'/str(target);folder.mkdir(parents=True)
        for name,p in [('parent.py',parent),('candidate.py',source),('problem.py',problem)]:
            (folder/name).write_bytes(p.read_bytes());inputs[str(p)]=sha(p);inputs[str(folder/name)]=sha(p)
        inputs[str(verifier)]=sha(verifier)
        states.append(dict(task_id=target,inputs=str(folder),source_task=1,reference_sha256=key[0],
            candidate_sha256=key[1],condition_sha256=key[2],reference_stage='memory_off_generated_initial',
            source_stage='same_archived_run_task1_selected_final',memory_namespace_id=None))
    write(batch/'prior_pair_census.json',census);inputs[str(batch/'prior_pair_census.json')]=sha(batch/'prior_pair_census.json')
    runtime={str(p):sha(p) for folder in ('kernel_memory','kernelbench_runner','triton_kernel_agent','utils')
        for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.j2') and '__pycache__' not in p.parts}
    for name in ('untreated_matmul_calibration.py','matmul_opportunity_calibration.py','recorded_gpu_preflight.py','wait_for_idle_gpu.py','measure_memory_pair.py'):
        p=ROOT/'scripts'/name;runtime[str(p)]=sha(p)
    schedule=[dict(name=f't{t}_r{r}',task_id=t,repeat=r,seed=180042+1000*t+r)
        for r in (1,2,3) for t in ((2,3) if r!=2 else (3,2))]
    plan=dict(version=VERSION,states=states,schedule=schedule,inputs=inputs,runtime=runtime,environment=environment(),
        origin=str(ORIGIN),memory_namespace_id=None,gpu_id=3,preflight_protocol=GPU_PROTOCOL,max_memory_mib=512,
        cooldown_s=5,preflight_reserve_s=35,process_timeout_s=900,batch_timeout_s=6000,max_processes=6,
        model_calls=0,prereg_sha256=sha(PREREG))
    write(batch/'plan.json',plan);write(batch/'launch_review.json',dict(passed=True,plan_sha256=sha(batch/'plan.json'),utc=utc(),
        off_prefix_audit=off,source_autotune_configs=9,adapter='none',prior_paired_outputs=len(census),full_release=False))
    frozen_review(batch);print(json.dumps(dict(prepared=str(batch),gpu_sessions=6,model_calls=0,full_release=False)))


def frozen_review(batch=BATCH):
    p=read(batch/'plan.json');r=read(batch/'launch_review.json')
    assert r['passed'] and r['plan_sha256']==sha(batch/'plan.json') and p['version']==VERSION
    assert p['environment']==environment() and p['prereg_sha256']==sha(PREREG)
    assert p['preflight_protocol']==GPU_PROTOCOL and p['cooldown_s']==5 and p['preflight_reserve_s']==35
    assert p['model_calls']==0 and p['memory_namespace_id'] is None and p['max_processes']==len(p['schedule'])==6
    assert [x['task_id'] for x in p['schedule']]==[2,3,3,2,2,3]
    for path,h in {**p['inputs'],**p['runtime']}.items():
        if sha(path)!=h:raise ValueError('Changed frozen evidence/runtime: '+path)
    return p


def run(batch=BATCH):
    if (batch/'launch.json').exists():raise RuntimeError('Existing launch: never resume/replace')
    p=frozen_review(batch);progress=[];started=time.monotonic()
    with contextlib.ExitStack() as stack:
        for path in (ROOT/'runs/memory_v5_active_driver.lock',batch/'driver.lock'):
            lock=stack.enter_context(path.open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(batch/'launch.json',dict(pid=os.getpid(),utc=utc(),model_calls=0))
        try:
            states={s['task_id']:s for s in p['states']}
            for trial in p['schedule']:
                frozen_review(batch)
                if time.monotonic()-started+p['process_timeout_s']+p['preflight_reserve_s']>p['batch_timeout_s']:
                    raise RuntimeError('Insufficient stage wall budget')
                write(batch/'phase.json',dict(phase='cooldown_preflight',trial=trial['name'],completed=len(progress),utc=utc()))
                time.sleep(p['cooldown_s'])
                certificate=admit_once(p['gpu_id'],batch/'preflights'/(trial['name']+'.json'),max_memory_mib=p['max_memory_mib'])
                folder=batch/'measurements'/trial['name'];folder.mkdir(parents=True,exist_ok=False)
                cmd=command(states[trial['task_id']],trial,folder)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(p['gpu_id']),KERNELAGENT_EVALUATION_PROTOCOL='semantic-v3',
                    KERNELAGENT_INVOCATION_PROTOCOL='explicit-state-v1',KERNELAGENT_PRECISION_POLICY='fp32_ieee_v2',
                    KERNELAGENT_BENCHMARK_CACHE_POLICY='preallocate')
                write(batch/'phase.json',dict(phase='measuring',trial=trial['name'],completed=len(progress),utc=utc()))
                with (folder/'driver.log').open('w') as log:
                    child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                    write(folder/'launch.json',dict(pid=child.pid,command=cmd,utc=utc(),preflight_certificate=certificate))
                    try:rc=child.wait(timeout=p['process_timeout_s'])
                    except subprocess.TimeoutExpired:raise RuntimeError('Original child may still live: inspect recorded PID, no replacement')
                output=folder/'measurement.json';m=read(output);passed=m.get('semantic_passed') is True
                if rc!=(0 if passed else 1):raise RuntimeError('Unexpected measurement exit')
                r=dict(**trial,exit_code=rc,semantic_passed=passed,reference_passed=m.get('checks',{}).get('parent',{}).get('passed') is True,
                    ratio_reference_over_candidate=None,output_sha256=sha(output))
                if passed:
                    for samples in (m['parent_samples_ms'],m['candidate_samples_ms']):
                        if len(samples)!=3 or any(not math.isfinite(x) or x<=0 for x in samples):raise RuntimeError('Nonfinite/invalid timing')
                    r['ratio_reference_over_candidate']=statistics.median(m['parent_samples_ms'])/statistics.median(m['candidate_samples_ms'])
                progress.append(r);write(batch/'progress.json',progress);print(json.dumps(r),flush=True)
            write(batch/'phase.json',dict(phase='completed_awaiting_review',completed=6,utc=utc(),model_calls=0,full_release=False))
        except Exception as exc:
            hold=dict(error_type=type(exc).__name__,error=str(exc),completed=len(progress),utc=utc(),automatic_restart=False)
            if isinstance(exc,PreflightHold):hold['preflight_certificate']=exc.certificate
            write(batch/'hold.json',hold);write(batch/'phase.json',dict(phase='requires_inspection',**hold,full_release=False));raise


def audit(batch=BATCH):
    from kernelbench_runner.project_test import build_kernelagent_test_from_path
    p=frozen_review(batch);phase=read(batch/'phase.json')
    assert phase['phase'] in ('completed_awaiting_review','requires_inspection')
    progress=read(batch/'progress.json') if (batch/'progress.json').exists() else []
    complete=phase['phase']=='completed_awaiting_review';assert len(progress)==phase['completed'] and (not complete or len(progress)==6)
    bindings={};sessions=set();pids=set();results=[]
    def bind(path):
        path=Path(path);bindings[str(path)]=sha(path);return path
    for name in ('plan.json','launch_review.json','launch.json','phase.json'):
        bind(batch/name)
    if (batch/'progress.json').exists():bind(batch/'progress.json')
    dirs={x.name for x in (batch/'measurements').iterdir()} if (batch/'measurements').exists() else set()
    expected_names=[x['name'] for x in p['schedule']]
    assert dirs==set(expected_names[:len(dirs)]) and len(progress)<=len(dirs)<=min(6,len(progress)+1)
    for trial,r in zip(p['schedule'],progress):
        assert all(r[k]==v for k,v in trial.items())
        folder=batch/'measurements'/r['name'];m=read(bind(folder/'measurement.json'));launch=read(bind(folder/'launch.json'))
        s=next(s for s in p['states'] if s['task_id']==r['task_id'])
        assert sha(folder/'measurement.json')==r['output_sha256'] and launch['command']==command(s,trial,folder)
        assert type(launch['pid']) is int and launch['pid'] not in pids;pids.add(launch['pid'])
        cert=launch['preflight_certificate'];assert Path(cert['path'])==batch/'preflights'/(r['name']+'.json')
        assert verify_preflight(cert,gpu_id=p['gpu_id'],max_memory_mib=p['max_memory_mib'])['status']=='idle';bind(cert['path'])
        assert r['semantic_passed'] is (m.get('semantic_passed') is True) and r['exit_code']==(0 if r['semantic_passed'] else 1)
        assert r['reference_passed'] is (m.get('checks',{}).get('parent',{}).get('passed') is True)
        test=build_kernelagent_test_from_path(Path(s['inputs'])/'problem.py',seed=r['seed'],evaluation_protocol='semantic-v3',invocation_protocol='explicit-state-v1',num_correct_trials=5)
        assert set(m['checks']).issubset({'parent','candidate'}) and 'parent' in m['checks']
        for role,check in m['checks'].items():
            log=folder/f'measurement_{role}.log';assert Path(check['log'])==log and sha(bind(log))==check['sha256']
            expected_sha=s['reference_sha256' if role=='parent' else 'candidate_sha256']
            assert sha(bind(folder/f'measurement_{role}_semantic/kernel.py'))==expected_sha
            assert bind(folder/f'measurement_{role}_semantic/contract_test.py').read_text()==test
        if r['semantic_passed']:
            assert all(c['passed'] for c in m['checks'].values()) and m['session_id'] not in sessions;sessions.add(m['session_id'])
            assert m['parent_sha256']==s['reference_sha256'] and m['candidate_sha256']==s['candidate_sha256'] and m['condition_sha256']==s['condition_sha256']
            assert m['seed']==r['seed'] and m['evaluation_protocol']=='semantic-v3' and m['precision']=='fp32_ieee_v2' and m['paired_alternating']
            for samples in (m['parent_samples_ms'],m['candidate_samples_ms']):assert len(samples)==3 and all(math.isfinite(x) and x>0 for x in samples)
            assert r['ratio_reference_over_candidate']==statistics.median(m['parent_samples_ms'])/statistics.median(m['candidate_samples_ms'])
            resources=read(bind(folder/'resources.json'));assert resources['source_sha256']==s['candidate_sha256']
        else:
            assert r['ratio_reference_over_candidate'] is None and not all(c['passed'] for c in m['checks'].values())
        results.append(r)
    interrupted=[]
    for name in expected_names[len(progress):len(dirs)]:
        trial=next(t for t in p['schedule'] if t['name']==name);state=next(s for s in p['states'] if s['task_id']==trial['task_id'])
        folder=batch/'measurements'/name;launch=read(bind(folder/'launch.json'))
        assert launch['command']==command(state,trial,folder) and launch['pid'] not in pids
        pids.add(launch['pid']);cert=launch['preflight_certificate']
        assert Path(cert['path'])==batch/'preflights'/(name+'.json')
        assert verify_preflight(cert,gpu_id=p['gpu_id'],max_memory_mib=p['max_memory_mib'])['status']=='idle';bind(cert['path'])
        for raw in folder.rglob('*'):
            if raw.is_file() and '__pycache__' not in raw.parts:bind(raw)
        interrupted.append(dict(slot=name,pid=launch['pid'],result='infrastructure_interrupted_no_usable_outcome',child_liveness='inspect_original_handle_before_action'))
    if not complete:
        hold=read(bind(batch/'hold.json'));assert not hold['automatic_restart']
        if 'preflight_certificate' in hold:
            cert=hold['preflight_certificate'];assert Path(cert['path'])==batch/'preflights'/(expected_names[len(progress)]+'.json')
            assert verify_preflight(cert,gpu_id=p['gpu_id'],max_memory_mib=p['max_memory_mib'])['status']!='idle';bind(cert['path'])
    snapshots=sorted((batch/'preflights').glob('*.json')) if (batch/'preflights').exists() else []
    assert {f.stem for f in snapshots}==set(expected_names[:len(snapshots)]) and len(progress)<=len(snapshots)<=min(6,len(progress)+1)
    for f in snapshots:
        bind(f)
    labels={str(t):classify([r for r in progress if r['task_id']==t]) for t in (2,3)}
    report=dict(mechanical_audit_passed=True,complete=complete,planned_processes=6,started_processes=len(dirs),
        completed_outcomes=len(progress),unstarted_slots=expected_names[len(dirs):],target_utility_labels=labels,
        outcomes=results,infrastructure_interrupted_slots=interrupted,model_calls=0,full_release=False,input_sha256=bindings,
        scope='Exposed archived exact-option calibration, no causal memory or independent/heldout/model-run effect.')
    write(batch/'review.json',report);print(json.dumps({k:report[k] for k in ('complete','completed_outcomes','target_utility_labels','full_release')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','check','run','audit'));a=parser.parse_args()
    {'prepare':prepare,'check':frozen_review,'run':run,'audit':audit}[a.action]()
