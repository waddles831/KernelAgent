"""Frozen nine-trajectory related-task study with genuine memory-off controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

from kernelbench_runner.config import RunnerConfig
from kernelbench_runner.runner import _l1_task_map
from scripts.run_memory_v5_full import sha, enforce_observed_budget
from scripts.supervise_semantic_validation import read,write,utc,alive
from scripts.audit_memory_v5 import rows
from scripts.audit_memory_facts_run import audit as audit_facts
from scripts.analyze_memory_facts_study import analyze
from scripts.wait_for_idle_gpu import wait_for_idle
from utils.protocol_contract import effective
from kernel_memory.online_distillation import backend
from kernel_memory.distillation import digest
from kernel_memory.store import MemoryStore

ROOT=Path(__file__).resolve().parents[1]
TASKS=[1,16,54,59]


def fingerprint(batch):
    plan=read(batch/'plan.json')
    if plan['version']!='related-transfer-loop-structure-v1' or len(plan['runs'])!=9 or plan['full_run_allowed']:
        raise ValueError('Wrong fixed study plan')
    if plan['holdout_primary']!=[16,59] or plan['planned_outcomes']!=36:
        raise ValueError('Primary targets/coverage changed')
    if plan['seeds']!=[91042,92042,93042] or plan['observed_token_stop']!=10000000:
        raise ValueError('Seeds/budget changed')
    configs=[];paths=set();conditions=set()
    allowed={'experiment_name','gpu_id','random_seed','memory_retrieval_seed','memory_mode','memory_dir',
             'memory_retrieval_policy','memory_distillation_protocol','memory_semantic_selection_protocol','response_cache_dir'}
    common=None
    for e in plan['runs']:
        cp=Path(e['config']);c=read(cp);cfg=RunnerConfig.from_json(cp);cfg.validate()
        if sha(cp)!=e['sha256'] or cfg.task_ids!=TASKS or cfg.gpu_id!=e['repeat']-1:
            raise ValueError('Config/ordering/GPU changed')
        if cfg.random_seed!=plan['seeds'][e['repeat']-1] or cfg.memory_retrieval_seed!=cfg.random_seed:
            raise ValueError('Seed allocation changed')
        if not cfg.optimize or not cfg.fair_comparison or (cfg.optimization_rounds,cfg.candidate_count,cfg.search_budget,cfg.num_correct_trials)!=(3,4,5,5):
            raise ValueError('Qualified optimization/generation/verification budget changed')
        if effective(cfg)!=e['protocols']:raise ValueError('Protocol identity changed')
        if any(c.get(k) for k in ('memory_namespace_id','memory_snapshot_dir','starting_kernel_root','resume_prefix_dir')):
            raise ValueError('Imported memory/source forbidden')
        if c['campaign_stop_file']!=str(batch/'stop_after_task.json') or c.get('transport_error_hold_file')!=str(batch/'transport_hold.json'):
            raise ValueError('Missing shared budget/transport stop')
        if c['response_cache_dir'] in paths:raise ValueError('Shared response cache')
        paths.add(c['response_cache_dir']);conditions.add((e['repeat'],e['arm']))
        policy=(c['memory_mode'],c['memory_retrieval_policy'],c['memory_distillation_protocol'],c['memory_semantic_selection_protocol'])
        expected={'normal':('continual','normal','mechanism-facts-v1','semantic-applicability-v3'),
                  'random_history':('continual','random','mechanism-facts-v1','off'),
                  'disabled':('off','normal','off','off')}[e['arm']]
        if policy!=expected:raise ValueError('Treatment changed')
        budget={k:v for k,v in c.items() if k not in allowed}
        if common is None:common=budget
        if budget!=common:raise ValueError('Unequal common budgets/settings')
        configs.append({'path':str(cp),'sha256':sha(cp)})
    if conditions!={(r,a) for r in (1,2,3) for a in ('normal','random_history','disabled')}:
        raise ValueError('Duplicate or missing trajectories')
    sources={}
    for folder in ('kernel_memory','kernelbench_runner','triton_kernel_agent','kernel_perf_agent','utils','Fuser','scripts'):
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and p.suffix in ('.py','.j2','.jinja','.jinja2','.txt','.md','.json','.yaml','.yml','.cu','.cpp','.h') and '__pycache__' not in p.parts:
                sources[str(p.relative_to(ROOT))]=sha(p)
    c=RunnerConfig.from_json(Path(plan['runs'][0]['config']));problems={str(p):sha(p) for t,p in _l1_task_map(c.resolved_kernelbench_root()).items() if t in TASKS}
    if len(problems)!=4:raise ValueError('Missing problem sources')
    return {'plan_sha256':sha(batch/'plan.json'),'configs':configs,'sources':sources,'problems':problems}


def audit_off(config):
    run=Path(config['output_root'])/config['experiment_name'];actual=read(run/'config.json');issues=[]
    if any(actual.get(k)!='off' for k in ('memory_mode','memory_distillation_protocol','memory_semantic_selection_protocol')):
        issues.append('memory_off_config_not_off')
    if actual.get('memory_namespace_id') or (run/'memory/memory_owner.json').exists():issues.append('unexpected_memory_namespace')
    if any(run.glob('llm_distillation*')) or any(run.glob('llm_semantic_selection*')):issues.append('memory_off_llm_events')
    for p in (run/'kernels').rglob('*memory_retrievals.jsonl'):
        for q in rows(p):
            if q.get('retrieved') or q.get('prompt_context'):issues.append('memory_off_delivery')
    outcomes=rows(run/'task_results.jsonl')
    if [r['task_id'] for r in outcomes]!=config['task_ids']:issues.append('incomplete_outcome_coverage')
    for r in outcomes:
        meta=r.get('metadata') or {}
        if meta.get('memory') or (meta.get('kernelagent') or {}).get('memory'):issues.append('memory_off_ingestion')
    return {'passed':not issues,'issues':sorted(set(issues)),'outcomes':len(outcomes),
            'scope':'Actual memory-off/provenance and coverage only. Correctness/performance and general benefit are separate.'}


def audit_on(config):
    result=audit_facts(config)
    run=Path(config['output_root'])/config['experiment_name'];actual=read(run/'config.json')
    store=MemoryStore(actual['memory_dir'],read_only=True,namespace_id=actual['memory_namespace_id'])
    finals=store.read_task_results();attempts=store.read_attempts();issues=list(result['issues'])
    for task in config['task_ids']:
        final=[r for r in finals if r['task_id']==task]
        source=[r for r in attempts if r['task_id']==task]
        opt=[r for r in source if r.get('phase')=='optimization'];gen=[r for r in source if r.get('phase')!='optimization']
        selected=gen[:1]+opt[:4] if opt else gen[:5]
        expected=backend(config['memory_distillation_protocol']).evidence_packet(final+selected,
            namespace_id=store.namespace_id,before_task_id=task+1)
        path=store.directory/'distillation'/f'task_{task:03d}'/'input.json'
        if not path.exists() or digest(read(path))!=digest(expected):issues.append('noncanonical_distillation_selection')
    result.update(passed=not issues,issues=sorted(set(issues)),canonical_selection_rechecked=True)
    return result


def hold(batch,reason,**extra):
    write(batch/'stop_after_task.json',{'utc':utc(),'reason':reason,**extra})
    write(batch/'campaign_hold.json',{'automatic_restart_allowed':False,'reason':reason})


def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);p.add_argument('--prepare-review',action='store_true');a=p.parse_args();batch=a.batch.resolve()
    payload=fingerprint(batch)
    if a.prepare_review:
        write(batch/'launch_review_input.json',payload);print(sha(batch/'launch_review_input.json'));return
    locks=[]
    for path in (ROOT/'runs/memory_v5_active_driver.lock',batch/'driver.lock'):
        h=path.open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(h)
    if (batch/'driver_launch.json').exists():raise RuntimeError('Existing launch: inspect/adopt, never duplicate')
    review=read(batch/'launch_review.json');plan=read(batch/'plan.json')
    if not plan['launch_allowed'] or not review['passed'] or review['input_sha256']!=sha(batch/'launch_review_input.json') or payload!=read(batch/'launch_review_input.json'):
        raise RuntimeError('Missing/stale actual source/content review')
    locator=ROOT/'runs/active_memory_v5_ablation.json'
    if locator.exists() and alive(read(locator).get('driver_pid',0)):raise RuntimeError('Other master live')
    for e in plan['runs']:
        c=read(e['config'])
        if (Path(c['output_root'])/e['name']).exists() or Path(c['response_cache_dir']).exists():raise RuntimeError('Existing run/cache; seeded or duplicate start')
    if (batch/'transport_hold.json').exists() or (batch/'stop_after_task.json').exists():raise RuntimeError('Study held')
    for relative,digest in payload['sources'].items():
        dst=batch/'frozen_source'/relative;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,dst)
        if sha(dst)!=digest:raise RuntimeError('Snapshot mismatch')
    write(batch/'driver_launch.json',{'utc':utc(),'driver_pid':os.getpid(),'full_release':False})
    write(locator,{'batch':str(batch),'driver_pid':os.getpid(),'scheduler_kind':'related_transfer'})
    (batch/'controllers').mkdir(exist_ok=True)
    with (batch/'guardian.log').open('a') as log:
        guardian=subprocess.Popen([sys.executable,'-u','-m','scripts.supervise_campaign_controllers','--campaign-root',str(batch)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write(batch/'guardian.json',{'pid':guardian.pid})
    progress={};mutex=threading.Lock();done=threading.Event()
    def update(name,**fields):
        with mutex:progress[name]=fields;write(batch/'progress.json',progress)
    def guard():
        failures=0
        while not done.is_set():
            try:
                if (batch/'transport_hold.json').exists():hold(batch,'transport_server_error');return
                if enforce_observed_budget(batch,plan['observed_token_stop']):return
                if fingerprint(batch)!=payload:hold(batch,'frozen_sources_changed');return
                for p in (batch/'controllers').glob('*/status.json'):
                    if read(p).get('recovery_count',0)>=3:hold(batch,'technical_recovery_limit',status=str(p));return
                failures=0
            except Exception as exc:
                failures+=1;write(batch/'guard_error.json',{'utc':utc(),'count':failures,'error_type':type(exc).__name__})
                if failures>=3:hold(batch,'persistent_accounting_error');return
            done.wait(60)
    def lane(repeat):
        for e in sorted((r for r in plan['runs'] if r['repeat']==repeat),key=lambda r:r['position']):
            try:
                if (batch/'transport_hold.json').exists() or (batch/'stop_after_task.json').exists():update(e['name'],phase='held');return False
                if fingerprint(batch)!=payload:raise RuntimeError('Frozen input changed')
                update(e['name'],phase='waiting_for_idle_gpu',gpu_id=e['gpu_id']);wait_for_idle(e['gpu_id'],86400,confirmations=4)
                if (batch/'transport_hold.json').exists() or (batch/'stop_after_task.json').exists():update(e['name'],phase='held');return False
                state=batch/'controllers'/e['name']
                with (batch/(e['name']+'.log')).open('a') as log:
                    child=subprocess.Popen([sys.executable,'-u','-m','scripts.run_resilient_l1_arm','--config',e['config'],'--state-dir',str(state),'--campaign-root',str(batch)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    update(e['name'],phase='running',controller_pid=child.pid,gpu_id=e['gpu_id']);code=child.wait()
                if code:raise RuntimeError('Controller requires inspection')
                cp=Path(read(state/'effective_config.json')['config']);config=read(cp)
                audit=audit_off(config) if config['memory_mode']=='off' else audit_on(config)
                write(batch/(e['name']+'_audit.json'),audit)
                if not audit['passed']:raise RuntimeError('Conformance audit failed; preserve observations')
                update(e['name'],phase='completed',config=str(cp),audit=str(batch/(e['name']+'_audit.json')))
            except Exception as exc:
                update(e['name'],phase='requires_inspection',error=str(exc));return False
        return True
    write(batch/'phase.json',{'utc':utc(),'phase':'related_transfer_running','planned_outcomes':36,'full_release':False})
    watcher=threading.Thread(target=guard,daemon=True);watcher.start()
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures=[pool.submit(lane,r) for r in (1,2,3)];finished=[f.result() for f in futures]
    finally:done.set();watcher.join()
    enforce_observed_budget(batch,plan['observed_token_stop'])
    write(batch/'analysis.json',analyze(batch,'holdout'))
    write(batch/'phase.json',{'utc':utc(),'phase':'completed_awaiting_actual_review' if all(finished) else 'requires_inspection','lane_complete':finished,'full_release':False})


if __name__=='__main__':main()
