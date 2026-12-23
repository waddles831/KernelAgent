"""Bounded zero-model exact-source opportunity calibration; never resume an archive."""
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'runs/matmul_opportunity_calibration_20261104'
ORIGIN = ROOT / 'runs/memory_v5_unified_full_source_feedback_20261103/experiments/full_o_minus_m_plus'
PREREG = ROOT / 'docs/MATMUL_OPPORTUNITY_CALIBRATION_PREREG_20261104.md'


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p, value): Path(p).write_text(json.dumps(value, indent=2) + '\n')
def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def environment():
    return dict(python=sys.version, prefix=sys.prefix,
        packages={p:importlib.metadata.version(p) for p in ('torch','triton')})


def classify(sessions):
    if len(sessions) != 3: return 'unknown_incomplete'
    if any(not s.get('reference_passed') for s in sessions): return 'unknown_invalid_reference'
    if any(not s.get('semantic_passed') for s in sessions): return 'candidate_semantic_boundary'
    ratios = [s.get('ratio_reference_over_candidate') for s in sessions]
    if any(not isinstance(x, (int,float)) or not math.isfinite(x) or x <= 0 for x in ratios):
        return 'unknown_invalid_timing'
    if all(x > 1.02 for x in ratios): return 'confirmed_positive_exact_option'
    if all(x < 1/1.02 for x in ratios): return 'confirmed_negative_exact_option'
    return 'unknown_mixed_or_near_parity'


def preparation_census():
    rows=[]
    for path in sorted((ROOT/'runs').glob('*/measurements/**/*.json')):
        m=read(path)
        if isinstance(m,dict) and all(k in m for k in ('parent_sha256','candidate_sha256','condition_sha256')):
            rows.append(dict(path=str(path),sha256=sha(path),reference_sha256=m['parent_sha256'],
                candidate_sha256=m['candidate_sha256'],condition_sha256=m['condition_sha256']))
    if not rows: raise ValueError('Missing standalone paired measurement corpus')
    return rows


def prepare(batch=BATCH):
    from kernel_memory.store import MemoryStore
    from kernel_memory.source_implementation import lineage_roots,attach_final_sources
    if batch.exists(): raise RuntimeError('Existing calibration; never overwrite')
    cfg=read(ORIGIN/'config.json')
    assert cfg['evaluation_protocol']=='semantic-v3' and cfg['invocation_protocol']=='explicit-state-v1'
    store=MemoryStore(cfg['memory_dir'],read_only=True,namespace_id=cfg['memory_namespace_id'])
    roots=lineage_roots(store);records={r['task_id']:r for r in store.read_task_results()}
    needed={t:records[t] for t in (1,2,6)}
    bindings={str(p):sha(p) for p in (ORIGIN/'config.json',store.directory/'memory_owner.json',
        store.directory/'task_results.jsonl',ORIGIN/'task_results.jsonl',PREREG)}
    paths={}
    for t,r in needed.items():
        assert r['verification_passed'] is True and r['verification_contract']=='semantic-v3'
        assert r['invocation_protocol']=='explicit-state-v1' and r['memory_namespace_id']==store.namespace_id
        p=Path(r['artifacts']['kernel_function']).resolve()
        assert any(p.is_relative_to(root) for root in roots)
        assert sha(p)==r['code_evidence']['sha256']
        paths[t]=p;bindings[str(p)]=sha(p)
    item={'kind':'task_result','source_id':needed[1]['record_id'],'source_task_ids':[1],
          'memory_namespace_id':store.namespace_id,'code_evidence':needed[1]['code_evidence']}
    assert attach_final_sources(store,[item],2)[0]['source_implementation']['status']=='complete'
    census=preparation_census();prior={(r['reference_sha256'],r['candidate_sha256'],r['condition_sha256']) for r in census}
    task_map={int(p.name.split('_')[0]):p for p in (ROOT.parent/'KernelBench/KernelBench/level1').glob('*.py') if p.name.split('_')[0].isdigit()}
    states=[]
    batch.mkdir(parents=True)
    for target in (2,6):
        problem=task_map[target];record=needed[target]
        assert sha(problem)==record['task_features']['source_sha256']
        key=(sha(paths[target]),sha(paths[1]),sha(problem))
        assert key not in prior, 'Exhausted exact comparison; no replacement'
        folder=batch/'inputs'/str(target);folder.mkdir(parents=True)
        for name,p in [('parent.py',paths[target]),('candidate.py',paths[1]),('problem.py',problem)]:
            (folder/name).write_bytes(p.read_bytes());bindings[str(p)]=sha(p);bindings[str(folder/name)]=sha(p)
        states.append(dict(task_id=target,inputs=str(folder),reference_sha256=key[0],candidate_sha256=key[1],
            condition_sha256=key[2],source_record_id=needed[1]['record_id'],reference_record_id=record['record_id']))
    schedule=[]
    for repeat in (1,2,3):
        for target in ((2,6) if repeat!=2 else (6,2)):
            schedule.append(dict(name=f't{target}_r{repeat}',task_id=target,repeat=repeat,seed=170042+1000*target+repeat))
    write(batch/'exhaustion_census.json',census)
    bindings[str(batch/'exhaustion_census.json')]=sha(batch/'exhaustion_census.json')
    runtime={str(p):sha(p) for folder in ('kernel_memory','kernelbench_runner','utils','triton_kernel_agent')
        for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.j2') and '__pycache__' not in p.parts}
    for p in (Path(__file__),ROOT/'scripts/measure_memory_pair.py',ROOT/'scripts/wait_for_idle_gpu.py'):
        runtime[str(p.resolve())]=sha(p)
    plan=dict(version='exact-matmul-opportunity-v1',states=states,schedule=schedule,inputs=bindings,runtime=runtime,
        origin=str(ORIGIN),namespace_id=store.namespace_id,environment=environment(),gpu_id=3,
        process_timeout_s=900,batch_timeout_s=6000,max_processes=6,model_calls=0,prereg_sha256=sha(PREREG))
    write(batch/'plan.json',plan)
    write(batch/'launch_review.json',dict(passed=True,plan_sha256=sha(batch/'plan.json'),utc=utc(),
        exact_programs_own_lineage=True,adapter='none',prior_paired_sessions=len(census),full_release=False))
    frozen_review(batch)
    print(json.dumps(dict(prepared=str(batch),measurements=6,model_calls=0,full_release=False)))


def frozen_review(batch=BATCH):
    plan=read(batch/'plan.json');r=read(batch/'launch_review.json')
    assert r['passed'] and r['plan_sha256']==sha(batch/'plan.json')
    assert plan['environment']==environment() and plan['prereg_sha256']==sha(PREREG)
    assert len(plan['schedule'])==plan['max_processes']==6
    assert [x['task_id'] for x in plan['schedule']]==[2,6,6,2,2,6]
    for p,h in {**plan['inputs'],**plan['runtime']}.items():
        if sha(p)!=h: raise ValueError('Frozen input/runtime changed: '+p)
    return plan


def run(batch=BATCH):
    from scripts.wait_for_idle_gpu import sample,next_streak
    if (batch/'launch.json').exists(): raise RuntimeError('Existing launch; no duplicate/resume')
    plan=frozen_review(batch);progress=[];started=time.monotonic()
    with contextlib.ExitStack() as stack:
        for p in (ROOT/'runs/memory_v5_active_driver.lock',batch/'driver.lock'):
            lock=stack.enter_context(p.open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(batch/'launch.json',dict(pid=os.getpid(),utc=utc(),model_calls=0))
        try:
            states={x['task_id']:x for x in plan['states']}
            for trial in plan['schedule']:
                frozen_review(batch)
                if time.monotonic()-started+plan['process_timeout_s']+20>plan['batch_timeout_s']:
                    raise RuntimeError('Batch deadline hold')
                if not next_streak(0,sample(plan['gpu_id']),512): raise RuntimeError('GPU busy; hold without polling')
                folder=batch/'measurements'/trial['name'];folder.mkdir(parents=True,exist_ok=False)
                s=states[trial['task_id']];src=Path(s['inputs']);out=folder/'measurement.json'
                cmd=[sys.executable,'-m','scripts.measure_memory_pair','--problem',str(src/'problem.py'),
                    '--parent',str(src/'parent.py'),'--candidate',str(src/'candidate.py'),
                    '--condition-sha256',s['condition_sha256'],'--seed',str(trial['seed']),
                    '--evaluation-protocol','semantic-v3','--compiler-resources-output',str(folder/'resources.json'),'--output',str(out)]
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(plan['gpu_id']),KERNELAGENT_EVALUATION_PROTOCOL='semantic-v3',
                    KERNELAGENT_INVOCATION_PROTOCOL='explicit-state-v1',KERNELAGENT_PRECISION_POLICY='fp32_ieee_v2',
                    KERNELAGENT_BENCHMARK_CACHE_POLICY='preallocate')
                write(batch/'phase.json',dict(phase='measuring',trial=trial['name'],utc=utc(),completed=len(progress)))
                with (folder/'driver.log').open('w') as log:
                    child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                    write(folder/'launch.json',dict(pid=child.pid,utc=utc(),command=cmd))
                    try:rc=child.wait(timeout=plan['process_timeout_s'])
                    except subprocess.TimeoutExpired:raise RuntimeError('Original child may still live; inspect recorded PID, never replace')
                m=read(out);passed=m.get('semantic_passed') is True
                if rc!=(0 if passed else 1): raise RuntimeError('Unexpected measurement exit')
                result=dict(**trial,semantic_passed=passed,reference_passed=(m.get('checks',{}).get('parent',{}).get('passed') is True),
                    ratio_reference_over_candidate=None,output_sha256=sha(out))
                if passed:
                    for samples in (m['parent_samples_ms'],m['candidate_samples_ms']):
                        if len(samples)!=3 or any(not math.isfinite(x) or x<=0 for x in samples):raise RuntimeError('Invalid timing')
                    result['ratio_reference_over_candidate']=statistics.median(m['parent_samples_ms'])/statistics.median(m['candidate_samples_ms'])
                progress.append(result);write(batch/'progress.json',progress)
                print(json.dumps(result),flush=True)
            write(batch/'phase.json',dict(phase='completed_awaiting_review',utc=utc(),completed=6,model_calls=0,full_release=False))
        except Exception as exc:
            write(batch/'hold.json',dict(error_type=type(exc).__name__,error=str(exc),utc=utc(),automatic_restart=False))
            write(batch/'phase.json',dict(phase='requires_inspection',completed=len(progress),automatic_restart=False,full_release=False))
            raise


def audit(batch=BATCH):
    plan=frozen_review(batch);progress=read(batch/'progress.json')
    assert len(progress)==6 and read(batch/'phase.json')['phase']=='completed_awaiting_review'
    sessions=set();pids=set()
    for expected,r in zip(plan['schedule'],progress):
        assert all(r[k]==v for k,v in expected.items())
        folder=batch/'measurements'/r['name'];m=read(folder/'measurement.json')
        assert sha(folder/'measurement.json')==r['output_sha256']
        launch=read(folder/'launch.json')
        assert type(launch['pid']) is int and launch['pid'] not in pids;pids.add(launch['pid'])
        if m.get('semantic_passed'):
            assert m['session_id'] not in sessions;sessions.add(m['session_id'])
        s=next(s for s in plan['states'] if s['task_id']==r['task_id'])
        for key,expected_hash in [('parent_sha256',s['reference_sha256']),('candidate_sha256',s['candidate_sha256']),('condition_sha256',s['condition_sha256'])]:
            if m.get('semantic_passed'): assert m[key]==expected_hash
        assert m.get('semantic_passed') is r['semantic_passed']
        assert r['reference_passed'] is (m.get('checks',{}).get('parent',{}).get('passed') is True)
        from kernelbench_runner.project_test import build_kernelagent_test_from_path
        expected_test=build_kernelagent_test_from_path(Path(s['inputs'])/'problem.py',seed=r['seed'],
            evaluation_protocol='semantic-v3',invocation_protocol='explicit-state-v1',num_correct_trials=5)
        for role,check in m['checks'].items():
            log=folder/f'measurement_{role}.log'
            assert Path(check['log'])==log and sha(log)==check['sha256']
            assert sha(folder/f'measurement_{role}_semantic/kernel.py')==s['reference_sha256' if role=='parent' else 'candidate_sha256']
            assert (folder/f'measurement_{role}_semantic/contract_test.py').read_text()==expected_test
        expected_cmd=[sys.executable,'-m','scripts.measure_memory_pair','--problem',str(Path(s['inputs'])/'problem.py'),
            '--parent',str(Path(s['inputs'])/'parent.py'),'--candidate',str(Path(s['inputs'])/'candidate.py'),
            '--condition-sha256',s['condition_sha256'],'--seed',str(r['seed']),'--evaluation-protocol','semantic-v3',
            '--compiler-resources-output',str(folder/'resources.json'),'--output',str(folder/'measurement.json')]
        assert launch['command']==expected_cmd
        if r['semantic_passed']:
            assert m['paired_alternating'] is True and all(c['passed'] is True for c in m['checks'].values())
            resources=read(folder/'resources.json');assert resources['source_sha256']==s['candidate_sha256']
            for samples in (m['parent_samples_ms'],m['candidate_samples_ms']):
                assert len(samples)==3 and all(math.isfinite(x) and x>0 for x in samples)
            assert m['seed']==r['seed'] and m['evaluation_protocol']=='semantic-v3' and m['precision']=='fp32_ieee_v2'
            assert r['ratio_reference_over_candidate']==statistics.median(m['parent_samples_ms'])/statistics.median(m['candidate_samples_ms'])
    results={str(t):classify([r for r in progress if r['task_id']==t]) for t in (2,6)}
    write(batch/'review.json',dict(mechanical_audit_passed=True,model_calls=0,completed_processes=6,
        outcomes=progress,target_utility_labels=results,full_release=False,
        scope='Exact-program exposed development calibration, not memory-information effect or independent heldout/model repeats.'))
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run','audit','check'));a=p.parse_args()
    {'prepare':prepare,'run':run,'audit':audit,'check':frozen_review}[a.action]()
