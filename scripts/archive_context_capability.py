"""First source/none context ablation on fixed calibrated archive states, not M+."""
import argparse
import asyncio
import contextlib
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
import fcntl
from kernel_memory.adoption import instructions,report
from kernelbench_runner.fairness import PRECISION_INSTRUCTION
from scripts.matmul_opportunity_calibration import sha,read,write,utc,environment
from scripts.memory_transfer_probe import request
from scripts.recorded_gpu_preflight import admit_once,verify as verify_preflight,PreflightHold,VERSION as GPU_PROTOCOL

ROOT=Path(__file__).resolve().parents[1]
BATCH=ROOT/'runs/archive_context_capability_20261104'
ORIGIN=ROOT/'runs/memory_v5_unified_full_source_feedback_20261103/experiments/full_o_plus_m_minus'
CALIBRATION=ROOT/'runs/untreated_matmul_calibration_20261104'
PREREG=ROOT/'docs/ARCHIVE_CONTEXT_CAPABILITY_PREREG_20261104.md'
VERSION='archive-source-context-contrast-v1'
MARKER='__FIXED_ARCHIVE_DIAGNOSTIC_CONTEXT__'


def text_sha(s):return hashlib.sha256(s.encode()).hexdigest()


def archive_context(source,problem,source_id):
    return (instructions([source_id])+ '\nARCHIVE-ONLY PRIOR PROGRAM. No live M+ namespace/store; this is a fixed-context diagnostic.\n'
        +f'[source_id={source_id}] source_task=1; stage=historical_selected_final; archive_origin={ORIGIN}; source_sha256={text_sha(source)}\n'
        +'Source task problem:\n```python\n'+problem+'\n```\nComplete earlier source program:\n```python\n'+source+'\n```\n'
        +'Use, adapt or reject according to actual target semantics and your chosen optimization. Prior selection does not establish target utility.\n')


def prepare(batch=BATCH):
    from scripts.run_related_transfer_study import audit_off
    from scripts.untreated_matmul_calibration import frozen_review as calibration_check
    if batch.exists():raise RuntimeError('Existing study: no overwrite or replacement')
    calibration_check(CALIBRATION);oracle=read(CALIBRATION/'review.json')
    assert oracle['complete'] and oracle['target_utility_labels']=={'2':'confirmed_positive_exact_option','3':'candidate_semantic_boundary'}
    cfg=read(ORIGIN/'config.json');rows=[json.loads(l) for l in (ORIGIN/'task_results.jsonl').read_text().splitlines() if l.strip()]
    assert [r['task_id'] for r in rows]==[1,2,3,4]
    assert audit_off(dict(cfg,task_ids=[1,2,3,4]))['passed']
    assert cfg['memory_dir'] is cfg['memory_namespace_id'] is None
    by_task={r['task_id']:r for r in rows};source=Path(by_task[1]['artifacts']['kernel_function'])
    assert source.is_relative_to(ORIGIN) and sha(source)==by_task[1]['metadata']['optimization']['best_kernel_sha256']
    assert sha(source)==sha(CALIBRATION/'inputs/2/candidate.py')
    problem_source=next((ROOT.parent/'KernelBench/KernelBench/level1').glob('1_*.py'))
    sid='archive_task1_'+sha(source)
    context=archive_context(source.read_text(),problem_source.read_text(),sid)
    empty=instructions([])+'\nARCHIVE-ONLY FIXED CONTEXT DIAGNOSTIC: no earlier program supplied in this condition.\n'
    assert len(context)<=16000 and len(empty)<=16000
    bindings={str(p):sha(p) for p in (ORIGIN/'config.json',ORIGIN/'task_results.jsonl',source,problem_source,PREREG,CALIBRATION/'plan.json',CALIBRATION/'review.json')}
    batch.mkdir(parents=True);states=[]
    for tid in (2,3):
        parent=CALIBRATION/'inputs'/str(tid)/'parent.py';problem=CALIBRATION/'inputs'/str(tid)/'problem.py'
        original=next(ORIGIN.glob(f'kernels/{tid:03d}*/kernel_function.py'))
        assert sha(parent)==sha(original)==by_task[tid]['metadata']['optimization']['initial_kernel_sha256']
        assert by_task[tid]['metadata']['start_kernel']=={'reused':False,'source':None}
        prompt=next(ORIGIN.glob(f'logs/{tid:03d}*/optimization/workers/w0/r1/artifacts/*opt_prompt.txt'))
        common=prompt.read_text();assert common.count(parent.read_text())==1 and MARKER not in common
        common+='\n'+MARKER+'\n'
        folder=batch/'inputs'/str(tid);folder.mkdir(parents=True)
        for name,path in [('parent.py',parent),('problem.py',problem),('source.py',source),('source_problem.py',problem_source)]:
            (folder/name).write_bytes(path.read_bytes());bindings[str(path)]=sha(path)
        (folder/'common_prompt.txt').write_text(common)
        for mode,ctx in [('none',empty),('source',context)]:
            (folder/(mode+'_context.txt')).write_text(ctx)
            messages=[dict(role='system',content=PRECISION_INSTRUCTION),dict(role='user',content=common.replace(MARKER,ctx))]
            assert sum(len(m['content']) for m in messages)<=120000
            assert source.read_text() in messages[1]['content'] if mode=='source' else source.read_text() not in messages[1]['content']
            # Oracle labels/files/timings never enter this explicit allowlist rendering.
            assert all(label not in messages[1]['content'] for label in ('confirmed_positive_exact_option','candidate_semantic_boundary',str(CALIBRATION)))
            write(folder/(mode+'_messages.json'),messages)
        states.append(dict(task_id=tid,inputs=str(folder),source_id=sid,source_task=1,archive_origin=str(ORIGIN),
            memory_namespace_id=None,reference_sha256=sha(parent),source_sha256=sha(source),condition_sha256=sha(problem)))
        bindings[str(prompt)]=sha(prompt);bindings[str(original)]=sha(original)
    for p in (batch/'inputs').rglob('*'):
        if p.is_file():bindings[str(p)]=sha(p)
    trials=[]
    for tid,mode in ((2,'none'),(2,'source'),(3,'source'),(3,'none')):
        state=next(s for s in states if s['task_id']==tid);messages=read(Path(state['inputs'])/(mode+'_messages.json'))
        reservation=sum(len(m['content'].encode()) for m in messages)+65536+256
        trials.append(dict(name=f't{tid}_{mode}',task_id=tid,mode=mode,inputs=state['inputs'],seed=190042+tid,reservation=reservation))
    assert sum(t['reservation'] for t in trials)<=600000
    runtime={str(p):sha(p) for folder in ('kernel_memory','kernelbench_runner','triton_kernel_agent','utils')
        for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.j2') and '__pycache__' not in p.parts}
    for name in ('archive_context_capability.py','audit_archive_context_capability.py','matmul_opportunity_calibration.py','memory_transfer_probe.py','recorded_gpu_preflight.py','wait_for_idle_gpu.py','measure_memory_pair.py'):
        p=ROOT/'scripts'/name;runtime[str(p)]=sha(p)
    plan=dict(version=VERSION,archive_only=True,memory_namespace_id=None,states=states,trials=trials,
        model=cfg['model'],endpoint=cfg['api_base_url'],api_key_env=cfg['api_key_env'],prior_shared_hold=cfg.get('transport_error_hold_file'),
        max_calls=4,max_output_tokens=65536,request_timeout_s=600,observed_token_stop=600000,evaluation_timeout_s=900,
        cooldown_s=5,preflight_reserve_s=35,batch_timeout_s=6600,gpu_id=3,max_memory_mib=512,preflight_protocol=GPU_PROTOCOL,
        context_cap=16000,prompt_cap=120000,inputs=bindings,runtime=runtime,environment=environment(),prereg_sha256=sha(PREREG))
    write(batch/'plan.json',plan);write(batch/'launch_review.json',dict(passed=True,plan_sha256=sha(batch/'plan.json'),utc=utc(),
        worst_case_token_reservation=sum(t['reservation'] for t in trials),oracle_withheld_from_allowlisted_messages=True,
        archive_only=True,automatic_retrieval_test=False,full_release=False))
    frozen_review(batch);print(json.dumps(dict(prepared=str(batch),max_calls=4,token_reservation=sum(t['reservation'] for t in trials))))


def frozen_review(batch=BATCH):
    p=read(batch/'plan.json');r=read(batch/'launch_review.json')
    assert p['version']==VERSION and p['archive_only'] and p['memory_namespace_id'] is None
    assert r['passed'] and r['plan_sha256']==sha(batch/'plan.json') and p['prereg_sha256']==sha(PREREG)
    assert p['environment']==environment() and p['max_calls']==len(p['trials'])==4
    assert [t['name'] for t in p['trials']]==['t2_none','t2_source','t3_source','t3_none']
    assert sum(t['reservation'] for t in p['trials'])<=p['observed_token_stop']==600000
    for path,h in {**p['inputs'],**p['runtime']}.items():
        if sha(path)!=h:raise ValueError('Frozen input/runtime changed: '+path)
    return p


def delivery(state,trial,folder):
    ctx=(Path(trial['inputs'])/(trial['mode']+'_context.txt')).read_text()
    items=[] if trial['mode']=='none' else [dict(kind='archive_program',source_id=state['source_id'],
        source_task_ids=[1],archive_origin=state['archive_origin'],source_sha256=state['source_sha256'],memory_namespace_id=None)]
    return dict(retrieval_id=trial['name'],task_id=trial['task_id'],memory_namespace_id=None,archive_only=True,
        archive_origin=state['archive_origin'],query=dict(phase='optimization'),retrieved=items,prompt_sha256=text_sha(ctx))


def measure_command(state,trial,folder):
    src=Path(trial['inputs'])
    return [sys.executable,'-m','scripts.measure_memory_pair','--problem',str(src/'problem.py'),
        '--parent',str(src/'parent.py'),'--candidate',str(folder/'candidate.py'),'--condition-sha256',state['condition_sha256'],
        '--seed',str(trial['seed']),'--evaluation-protocol','semantic-v3','--compiler-resources-output',str(folder/'resources.json'),
        '--output',str(folder/'measurement.json')]


def run(batch=BATCH):
    from dotenv import load_dotenv
    from triton_kernel_agent.worker import VerificationWorker
    from kernelbench_runner.invocation import validate_source
    if (batch/'launch.json').exists():raise RuntimeError('Existing launch; no duplicate/resume')
    p=frozen_review(batch);load_dotenv(ROOT/'.env')
    if not os.environ.get(p['api_key_env']):raise RuntimeError('Missing credential; no request launched')
    states={s['task_id']:s for s in p['states']};started=time.monotonic();used=0;calls=0;progress=[]
    with contextlib.ExitStack() as stack:
        for path in (ROOT/'runs/memory_v5_active_driver.lock',batch/'driver.lock'):
            lock=stack.enter_context(path.open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (batch/'hold.json').exists() or (p['prior_shared_hold'] and Path(p['prior_shared_hold']).exists()):raise RuntimeError('Existing local/prior hold')
        write(batch/'launch.json',dict(pid=os.getpid(),utc=utc(),archive_only=True))
        try:
            write(batch/'phase.json',dict(phase='initial_admission',calls_started=0,completed=0,observed_tokens=0,utc=utc()))
            time.sleep(p['cooldown_s'])
            initial_cert=admit_once(p['gpu_id'],batch/'initial_admission.json',max_memory_mib=p['max_memory_mib'])
            write(batch/'initial_admission_certificate.json',initial_cert)
            for trial in p['trials']:
                frozen_review(batch)
                if time.monotonic()-started+p['request_timeout_s']+p['evaluation_timeout_s']+p['preflight_reserve_s']>p['batch_timeout_s']:
                    raise RuntimeError('Insufficient full trial wall reservation')
                if calls>=p['max_calls'] or used+trial['reservation']>p['observed_token_stop']:raise RuntimeError('Call/token budget hold')
                if (batch/'hold.json').exists() or (p['prior_shared_hold'] and Path(p['prior_shared_hold']).exists()):raise RuntimeError('Shared hold')
                folder=batch/'cells'/trial['name'];folder.mkdir(parents=True,exist_ok=False);state=states[trial['task_id']]
                messages=read(Path(trial['inputs'])/(trial['mode']+'_messages.json'));write(folder/'messages.json',messages)
                calls+=1;write(folder/'request_started.json',dict(ordinal=calls,utc=utc(),max_attempts=1,reserved_tokens=trial['reservation']))
                write(batch/'phase.json',dict(phase='requesting',trial=trial['name'],calls_started=calls,completed=len(progress),observed_tokens=used,utc=utc()))
                try:response,call_id=asyncio.run(request(p,messages,folder))
                except Exception as exc:
                    write(folder/'transport_error.json',dict(error_type=type(exc).__name__,usage_unknown=True,retry=False));raise RuntimeError('Transport hold; unknown billing, no replacement') from None
                write(folder/'response.json',response.model_dump());usage=response.usage.model_dump() if response.usage else None
                if not usage or type(usage.get('total_tokens')) is not int or usage['total_tokens']<0:raise RuntimeError('Missing/invalid usage')
                used+=usage['total_tokens'];reply=response.choices[0].message.content or '';(folder/'reply.txt').write_text(reply)
                write(folder/'terminal.json',dict(call_id=call_id,usage=usage,finish_reason=response.choices[0].finish_reason,observed_tokens=used))
                if used>p['observed_token_stop']:raise RuntimeError('Observed token cap crossed')
                code=VerificationWorker._extract_code_from_response(SimpleNamespace(logger=logging.getLogger('archive_extract')),reply,prefer_kernel_function=True)
                envelope=delivery(state,trial,folder);write(folder/'delivery.json',envelope)
                result=dict(**trial,status='no_candidate',usage=usage,observed_tokens=used,finish_reason=response.choices[0].finish_reason,
                    adoption=report(reply,envelope,assembled_prompt=messages[1]['content'],parent_source=(Path(trial['inputs'])/'parent.py').read_text(),candidate_available=bool(code)))
                write(folder/'adoption.json',result['adoption'])
                if code:
                    (folder/'candidate.py').write_text(code)
                    try:validate_source(code)
                    except Exception as exc:result.update(status='invalid_source',error_type=type(exc).__name__)
                    else:
                        if time.monotonic()-started+p['evaluation_timeout_s']+p['preflight_reserve_s']>p['batch_timeout_s']:raise RuntimeError('Measurement deadline reservation')
                        time.sleep(p['cooldown_s'])
                        cert=admit_once(p['gpu_id'],batch/'preflights'/(trial['name']+'.json'),max_memory_mib=p['max_memory_mib'])
                        cmd=measure_command(state,trial,folder)
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(p['gpu_id']),KERNELAGENT_EVALUATION_PROTOCOL='semantic-v3',
                            KERNELAGENT_INVOCATION_PROTOCOL='explicit-state-v1',KERNELAGENT_PRECISION_POLICY='fp32_ieee_v2',KERNELAGENT_BENCHMARK_CACHE_POLICY='preallocate')
                        write(batch/'phase.json',dict(phase='measuring',trial=trial['name'],calls_started=calls,completed=len(progress),observed_tokens=used,utc=utc()))
                        with (folder/'measurement.log').open('w') as log:
                            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                            write(folder/'measurement_launch.json',dict(pid=child.pid,utc=utc(),command=cmd,preflight_certificate=cert))
                            try:rc=child.wait(timeout=p['evaluation_timeout_s'])
                            except subprocess.TimeoutExpired:raise RuntimeError('Original measurement child may remain live; inspect its PID, never replace')
                        m=read(folder/'measurement.json');passed=m.get('semantic_passed') is True
                        if rc!=(0 if passed else 1):raise RuntimeError('Unexpected measurement exit')
                        result.update(status='evaluated' if passed else 'semantic_failed',evaluation_exit_code=rc,reference_passed=m.get('checks',{}).get('parent',{}).get('passed') is True)
                        if passed:
                            for samples in (m['parent_samples_ms'],m['candidate_samples_ms']):
                                if len(samples)!=3 or any(not math.isfinite(x) or x<=0 for x in samples):raise RuntimeError('Invalid/nonfinite measurement')
                            result['parent_over_candidate']=statistics.median(m['parent_samples_ms'])/statistics.median(m['candidate_samples_ms'])
                write(folder/'result.json',result);progress.append(result)
                write(batch/'progress.json',dict(completed=len(progress),calls_started=calls,observed_tokens=used,results=progress))
                print(json.dumps(dict(trial=trial['name'],status=result['status'],ratio=result.get('parent_over_candidate'),adoption=result['adoption']['status'],observed_tokens=used)),flush=True)
            write(batch/'phase.json',dict(phase='completed_awaiting_manual_review',completed=4,calls_started=calls,observed_tokens=used,utc=utc(),full_release=False))
        except Exception as exc:
            hold=dict(error_type=type(exc).__name__,error=str(exc),completed=len(progress),calls_started=calls,observed_tokens=used,utc=utc(),automatic_restart=False)
            if isinstance(exc,PreflightHold):hold['preflight_certificate']=exc.certificate
            write(batch/'hold.json',hold);write(batch/'phase.json',dict(phase='requires_inspection',**hold,full_release=False));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','check','run'));a=parser.parse_args()
    {'prepare':prepare,'check':frozen_review,'run':run}[a.action]()
