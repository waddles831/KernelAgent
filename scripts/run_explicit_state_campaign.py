"""Issue-task regression, actual content review, then a fresh uniform four-arm run."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime,timezone
from kernelbench_runner.config import RunnerConfig
from scripts.supervise_semantic_validation import read,write
from scripts.wait_for_idle_gpu import wait_for_idle,sample

ROOT=Path(__file__).resolve().parents[1]
TASKS=[39,40,45,56,79,80,82,97]
TIMEOUTS={'agent_test_timeout_s':900,'evaluation_timeout_s':1200,'generation_timeout_s':5400,'optimization_timeout_s':7200,'llm_timeout_s':1200}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare(batch):
    original=ROOT.parent/'KernelAgent/runs/l1_2x2_full_v10_20261020T022739Z_2743523'
    plan=read(original/'plan.json');batch.mkdir(parents=True,exist_ok=False)
    for stage in ['validation','full']:(batch/stage/'configs').mkdir(parents=True)
    runs=[]
    for arm in plan['runs']:
        cfg=read(arm['config']);cfg.update(**TIMEOUTS,evaluation_protocol='semantic-v2',invocation_protocol='explicit-state-v1',llm_policy='phase-v2',
            memory_protocol='quality-v4',memory_prompt_budget_chars=6000,memory_record_generation_traces=True,
            output_root=str(batch/'full/experiments'),memory_dir=str(batch/'full/memory'/arm['name']),
            response_cache_dir=str(batch/'full/response_cache/r01'),resume_prefix_dir=None,starting_kernel_root=None,
            memory_snapshot_dir=None,memory_snapshot_label=None,benchmark_cache_policy='preallocate',num_correct_trials=5)
        assert cfg['task_ids']==list(range(1,101)) and cfg['optimization_rounds']==3 and cfg['candidate_count']==4 and cfg['search_budget']==5
        cp=batch/'full/configs'/f'{arm["name"]}.json';write(cp,cfg);RunnerConfig.from_json(cp).validate()
        runs.append({**arm,'config':str(cp),'inherited_tasks':0})
    if len(runs)!=4:raise ValueError('Need all four fresh arms')
    fullplan={**plan,'runs':runs,'inherited_prefixes':{},'fairness_protocol':'full-l1-phase-v2-explicit-state-v1-semantic-v2-quality-v4','old_results_reused':False}
    write(batch/'full/plan.json',fullplan)
    validation=[]
    for i,name in enumerate(['r01_o_minus_m_minus','r01_o_plus_m_plus']):
        arm=next(r for r in runs if r['name']==name);cfg=read(arm['config']);vname='regression_'+name
        cfg.update(experiment_name=vname,task_ids=TASKS,output_root=str(batch/'validation/experiments'),memory_dir=str(batch/'validation/memory'/vname),response_cache_dir=str(batch/'validation/response_cache/r01'),gpu_id=i)
        cp=batch/'validation/configs'/f'{vname}.json';write(cp,cfg);RunnerConfig.from_json(cp).validate();validation.append({**arm,'name':vname,'config':str(cp),'gpu_id':i})
    write(batch/'validation/plan.json',{**fullplan,'runs':validation,'task_ids':TASKS,'formal_memory_seed':False})
    for stage in ['full','validation']:
        for filename in ['ncu_probe.py','watch_full.py','task_type_manifest.json']:shutil.copy2(original/filename,batch/stage/filename)
    write(batch/'provenance.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'validation_tasks':TASKS,'negative_control_task76':'Known missing-output-channel failure retained separately; not manually repaired or used as a memory seed.',
        'timeouts':TIMEOUTS,'API_deadlines':{'generation':600,'optimization':600,'refinement':360},'SDK_max_retries':1,
        'all_four_arms_fresh':True,'M_plus_independent_empty_stores':True,'full_order':list(range(1,101)),
        'old_formal_results_untouched':True,'validation_not_old_smoke_selection':True,'formal_does_not_reuse_validation_memory_or_response_cache':True})


def manifest(configs):
    paths=set()
    for cp in configs:
        cp=Path(cp);paths.add(cp);cfg=read(cp)
        for base in [Path(cfg['output_root'])/cfg['experiment_name'],Path(cfg['memory_dir'])]:
            paths.update(p for p in base.rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl','.py','.txt') and '.triton_cache' not in p.parts)
    entries=[{'path':str(p),'sha256':sha(p)} for p in sorted(paths)]
    return entries,hashlib.sha256(json.dumps(entries,sort_keys=True).encode()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);p.add_argument('--prepare',action='store_true');a=p.parse_args()
    if a.prepare:prepare(a.batch)
    lock=(a.batch/'driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (a.batch/'driver.pid').write_text(str(os.getpid())+'\n')
    write(ROOT/'runs/active_explicit_state_phase_v2.json',{'batch':str(a.batch),'driver_pid':os.getpid()})
    def phase(name,**kw):
        r={'utc':datetime.now(timezone.utc).isoformat(),'phase':name,**kw};write(a.batch/'phase.json',r);print(json.dumps(r),flush=True)
    canary=ROOT/'runs/explicit_state_v1_canary_20261028/audit.json'
    if not read(canary).get('passed'):raise ValueError('Explicit-state GPU integration canary did not pass')
    (a.batch/'validation/controllers').mkdir(exist_ok=True)
    with (a.batch/'validation/controllers/guardian.log').open('a') as log:
        guardian=subprocess.Popen([sys.executable,'-u','-m','scripts.supervise_campaign_controllers','--campaign-root',str(a.batch/'validation')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write(a.batch/'validation/guardian.json',{'pid':guardian.pid})
    phase('issue_task_validation',task_ids=TASKS,old_smoke_not_used=True)
    def validate(arm):
        cfg=read(arm['config']);gpu=cfg['gpu_id'];current=sample(gpu)
        if current.compute_pids or current.memory_mib>512 or current.utilization:
            wait_for_idle(gpu,86400,confirmations=4)
        with (a.batch/'validation'/f'{arm["name"]}_preflight.log').open('w') as log:
            subprocess.run(['ncu','--set','basic','--target-processes','all',sys.executable,str(a.batch/'validation/ncu_probe.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT,check=True)
        text=(a.batch/'validation'/f'{arm["name"]}_preflight.log').read_text()
        if 'ERR_' in text or 'No kernels were profiled' in text:raise RuntimeError('NCU preflight failed')
        wait_for_idle(gpu,86400,confirmations=4)
        directory=a.batch/'validation/controllers'/arm['name']
        with (a.batch/'validation'/f'{arm["name"]}.log').open('w') as log:
            proc=subprocess.Popen([sys.executable,'-u','-m','scripts.run_resilient_l1_arm','--config',arm['config'],'--state-dir',str(directory),'--campaign-root',str(a.batch/'validation')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(a.batch/'validation'/f'{arm["name"]}_controller.json',{'pid':proc.pid,'config':arm['config']})
            code=proc.wait()
        if code:raise RuntimeError(f'Validation controller failed: {arm["name"]}; inspect evidence before any full launch')
        effective=read(directory/'effective_config.json')['config'];cfg=read(effective);run=Path(cfg['output_root'])/cfg['experiment_name']
        results=[json.loads(l) for l in (run/'task_results.jsonl').read_text().splitlines()]
        if [r['task_id'] for r in results]!=TASKS:raise ValueError('Regression case coverage differs')
        if cfg['memory_mode']=='continual':
            from scripts.audit_memory_quality_run import audit
            data=audit(cfg)
        else:data={'passed':True,'issues':[],'tasks':len(results)}
        return {'name':arm['name'],'config':effective,'audit':data,'results':[{'task_id':r['task_id'],'status':r['evaluation_status'],'error':r.get('error')} for r in results]}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        reports=list(pool.map(validate,read(a.batch/'validation/plan.json')['runs']))
    audit={'passed':all(r['audit']['passed'] for r in reports),'arms':reports,'scope':'Regression/data-flow gate, not selection by speedup. Ordinary candidate failures retained.'}
    auditpath=a.batch/'validation_audit.json';write(auditpath,audit)
    if not audit['passed']:phase('validation_requires_repair',audit=str(auditpath));return 1
    entries,digest=manifest([r['config'] for r in reports]);write(a.batch/'content_review_input.json',{'audit_sha256':sha(auditpath),'content_sha256':digest,'files':entries})
    phase('awaiting_actual_content_review',audit_sha256=sha(auditpath),content_sha256=digest)
    reviewpath=a.batch/'content_review.json'
    while not reviewpath.exists():time.sleep(60)
    review=read(reviewpath)
    if review.get('passed') is not True or review.get('audit_sha256')!=sha(auditpath) or review.get('content_sha256')!=manifest([r['config'] for r in reports])[1] or not review.get('findings'):
        raise ValueError('Actual regression content review failed/stale; no full launch')
    full=a.batch/'full'
    for arm in read(full/'plan.json')['runs']:
        cfg=read(arm['config'])
        if Path(cfg['memory_dir']).exists() or (Path(cfg['output_root'])/cfg['experiment_name']).exists():raise ValueError('Formal store/output must be fresh')
    write(ROOT/'runs/semantic_v2_launch_release.json',{'passed':True,'batch':str(full),'review':str(reviewpath),'review_sha256':sha(reviewpath),'audit':str(auditpath),'audit_sha256':sha(auditpath)})
    with (full/'scheduler.log').open('a') as log:proc=subprocess.Popen([sys.executable,'-u','scripts/schedule_l1_available.py','--batch',str(full),'--gpu-pool','3,0,1,2'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (full/'launcher.pid').write_text(str(proc.pid)+'\n');(full/'controllers').mkdir(exist_ok=True)
    with (full/'controllers/guardian.log').open('a') as log:guardian=subprocess.Popen([sys.executable,'-u','-m','scripts.supervise_campaign_controllers','--campaign-root',str(full)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write(ROOT/'runs/active_semantic_m_plus_full.json',{'batch':str(full),'source_batch':str(full),'plan_path':str(full/'plan.json'),'execution':'flat-arm-controller-v1','controller_dirs':{r['name']:str(full/'controllers'/r['name']) for r in read(full/'plan.json')['runs']},'scheduler_pid':proc.pid,'guardian_pid':guardian.pid,'protocol':'phase-v2-explicit-state-v1','all_four_arms_fresh':True})
    phase('four_arm_full_running',full_batch=str(full),scheduler_pid=proc.pid)
    code=proc.wait();phase('four_arm_full_finished',exit_code=code);return code


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        locator=ROOT/'runs/active_explicit_state_phase_v2.json'
        if locator.exists():
            info=read(locator)
            if info.get('driver_pid')==os.getpid():write(Path(info['batch'])/'phase.json',{'phase':'requires_inspection','error':f'{type(exc).__name__}: {exc}'})
        raise
