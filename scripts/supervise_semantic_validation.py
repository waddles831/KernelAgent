"""Continue saved M- qualification into an isolated strict smoke; never launch full.

Formal experiment holds remain intact. Local checks run every 60 seconds.
Only confirmed API timeouts allow smoke recovery from the unchanged candidate
and completed memory prefix; ordinary candidate failures are never retried.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(Path(p).read_text())
def write(p,r):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(r,indent=2)+'\n');tmp.replace(p)
def utc():return datetime.now(timezone.utc).isoformat()
def rows(p):
    p=Path(p)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
def alive(pid):
    try:return Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except OSError:return False


def add_smoke_tasks(selection, target, extra_ids=(33,)):
    """Extend diagnostic coverage with fixed original control candidates."""
    selection=json.loads(json.dumps(selection));target=Path(target)
    for tid in extra_ids:
        if tid in selection['task_ids']:continue
        matches=list(Path(selection['candidate_source']).glob(f'{tid:03d}_*/kernel_function.py'))
        if len(matches)!=1:raise ValueError(f'Missing unique original candidate for extra smoke task {tid}')
        source=matches[0];pinned=target/source.parent.name/'kernel_function.py'
        pinned.parent.mkdir();shutil.copy2(source,pinned)
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        if hashlib.sha256(pinned.read_bytes()).hexdigest()!=digest:raise ValueError('Pinned source changed')
        selection['candidates'].append({'task_id':tid,'source':str(source),'pinned':str(pinned),'sha256':digest})
        selection['task_ids'].append(tid)
    selection['task_ids'].sort();selection['candidates'].sort(key=lambda r:r['task_id'])
    selection['extra_task_ids']=sorted(extra_ids)
    selection['extension_reason']='User requested task33 BatchNorm semantic regression coverage'
    return selection


def prefix_memory(source, destination, task_ids,*,namespace_id=None,recovery_target=None):
    """Copy only committed-prefix raw evidence; derive summaries afresh."""
    from kernel_memory.store import MemoryStore
    from kernel_memory.quality import consolidate
    source,destination=Path(source),Path(destination)
    destination.mkdir(parents=True,exist_ok=False)
    if namespace_id:
        from kernel_memory.ownership import owner,create_owner
        previous=owner(source,namespace_id);old=MemoryStore(source,read_only=True,namespace_id=namespace_id)
        create_owner(destination,namespace_id,previous['origin_experiment_name'],origin_run_dir=previous['origin_run_dir'],inherited_from=source,recovery_target=recovery_target)
        loaded={'task_results.jsonl':old.read_task_results(),'attempts.jsonl':old.read_attempts(),'retrieval_log.jsonl':old.read_retrievals()}
    else:loaded={name:rows(source/name) for name in ('task_results.jsonl','attempts.jsonl','retrieval_log.jsonl')}
    for name,records in loaded.items():
        kept=[r for r in records if r.get('task_id') in task_ids]
        (destination/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in kept))
    consolidate(MemoryStore(destination))
    if namespace_id:
        target=MemoryStore(destination,namespace_id=namespace_id)
        retained={r.get('experience',{}).get('experience_id') for r in target.read_attempts()}
        target.append_verifications([v for v in old.read_verifications() if v.get('experience_id') in retained])
        from kernel_memory.online_distillation import copy_prefix
        copy_prefix(old, target, task_ids)
    return {'source':str(source),'destination':str(destination),'retained_task_ids':task_ids,
            'note':'Only completed-prefix evidence copied; all source evidence retained unchanged.'}


def confirmed_smoke_timeout(config):
    from scripts.supervise_l1_overnight import optimized
    config=Path(config);cfg=read(config);batch=config.parent.parent
    health_path=batch/(cfg['experiment_name']+'_health.json')
    if not health_path.exists():return None
    health=read(health_path);issue=health.get('issue') or ''
    if alive(health.get('runner_pid')):return None
    if issue.startswith('Infrastructure failure on task '):
        run=Path(cfg['output_root'])/cfg['experiment_name'];results=rows(run/'task_results.jsonl')
        if not results:return None
        failed=results[-1];tid=failed['task_id']
        if f'task {tid}:' not in issue or failed.get('evaluation_status')!='generation_failed':return None
        directory=next((run/'kernels').glob(f'{tid:03d}_*'))
        evidence=directory/'kernelagent_result.json'
        if not evidence.exists():return None
        generation=read(evidence);details=generation.get('details',{})
        if generation.get('infrastructure_error') is not True or details.get('exception')!='APITimeoutError':return None
        if [r['task_id'] for r in results]!=cfg['task_ids'][:len(results)]:raise ValueError('Non-prefix generation timeout results')
        if cfg.get('optimize',True) and any(not optimized(r) for r in results[:-1]):raise ValueError('Invalid optimization prefix')
        if not cfg.get('response_cache_dir'):raise ValueError('Generation recovery requires the original successful-response cache')
        return {'task_id':tid,'prefix':results[:-1],'health':health,'failed_result':failed,
                'run':run,'kernel':None,'failures':[evidence],
                'reason':'confirmed_generation_api_timeout_cached_replay'}
    if not issue.startswith('Optimizer failed on task '):return None
    run=Path(cfg['output_root'])/cfg['experiment_name'];results=rows(run/'task_results.jsonl')
    if not results:return None
    failed=results[-1];stage=failed.get('metadata',{}).get('optimization_stage') or {}
    api_timeout='APITimeoutError' in issue
    if not api_timeout and stage.get('status')!='timed_out':return None
    if [r['task_id'] for r in results]!=cfg['task_ids'][:len(results)] or any(not optimized(r) for r in results[:-1]):
        raise ValueError('Invalid completed prefix for optimization deadline recovery')
    directory=next((run/'kernels').glob(f'{failed["task_id"]:03d}_*'))
    failures=[directory/'task_result.json']
    if api_timeout:
        failures=[]
        for path in (run/'logs'/directory.name).rglob('worker_failures_round_*.json'):
            payload=read(path);items=payload if isinstance(payload,list) else [payload]
            if any(x.get('error_type')=='APITimeoutError' for x in items):failures.append(path)
        if not failures:raise ValueError('Missing worker-level API timeout evidence')
    return {'task_id':failed['task_id'],'prefix':results[:-1],'health':health,'failed_result':failed,
            'run':run,'kernel':directory/'kernel_function.py','failures':failures,
            'reason':'confirmed_optimizer_api_timeout' if api_timeout else 'confirmed_optimizer_wall_timeout'}


def prepare_recovery(batch, config, timeout, index, name=None):
    """New output/store, same ordered tasks, budgets and pinned starting source."""
    from scripts.supervise_l1_overnight import optimized
    cfg=read(config);prefix=timeout['prefix']
    if cfg.get('output_root') and (Path(cfg['output_root'])/cfg['experiment_name']).resolve()!=Path(timeout['run']).resolve():
        raise ValueError('Recovery source is not the run named by this controller configuration')
    if cfg.get('optimize',True):
        rounds = cfg.get('optimization_rounds', 3)
        for row in prefix:
            evidence = row.get('metadata', {}).get('optimization') or {}
            if row.get('agent_success') and not (evidence.get('success') and evidence.get('optimized')
                    and evidence.get('total_rounds') == rounds and not evidence.get('error')):
                raise ValueError('Invalid optimization prefix for configured round budget')
    recovery=batch/(name or f'recovery_{index:02d}');recovery.mkdir();(recovery/'configs').mkdir()
    src=timeout['run'];dst=recovery/'prefix'
    (dst/'kernels').mkdir(parents=True);(dst/'logs').mkdir()
    for row in prefix:
        task=next((src/'kernels').glob(f'{row["task_id"]:03d}_*'))
        (dst/'kernels'/task.name).symlink_to(task.resolve(),target_is_directory=True)
        log=src/'logs'/task.name
        if log.exists():(dst/'logs'/task.name).symlink_to(log.resolve(),target_is_directory=True)
    (dst/'task_results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in prefix))
    effective=read(src/'config.json') if (src/'config.json').exists() else {}
    namespace=effective.get('memory_namespace_id')
    if cfg.get('memory_namespace_id') and cfg['memory_namespace_id']!=namespace:raise ValueError('Recovery controller namespace differs from its source run')
    if namespace:cfg['memory_namespace_id']=namespace
    memory_destination=dst/'memory' if namespace else recovery/'memory'
    if cfg.get('memory_mode')=='off':memory={'source':None,'note':'Memory-off arm never reads an external store'}
    else:memory=prefix_memory(effective.get('memory_dir',cfg['memory_dir']),memory_destination,[r['task_id'] for r in prefix],namespace_id=namespace,recovery_target=recovery/'experiments'/cfg['experiment_name'])
    pinned=None
    if timeout['kernel'] is not None:
        original_root=Path(cfg['starting_kernel_root']) if cfg.get('starting_kernel_root') else None
        pinned=original_root/timeout['kernel'].parent.name/'kernel_function.py' if original_root else None
        if pinned is None or not pinned.exists():
            target=recovery/'pinned_start_kernels'
            if original_root:shutil.copytree(original_root,target)
            pinned=target/timeout['kernel'].parent.name/'kernel_function.py'
            pinned.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(timeout['kernel'],pinned)
            cfg['starting_kernel_root']=str(target)
        if hashlib.sha256(pinned.read_bytes()).hexdigest()!=hashlib.sha256(timeout['kernel'].read_bytes()).hexdigest():
            raise ValueError('Timed-out task original candidate differs from pinned source')
    evidence={'utc':utc(),'reason':timeout.get('reason','confirmed_optimizer_api_timeout'),'task_id':timeout['task_id'],
              'original_health':timeout['health'],'failed_result':timeout['failed_result'],
              'failure_files':[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in timeout['failures']],
              'candidate_sha256':hashlib.sha256(pinned.read_bytes()).hexdigest() if pinned else None,'memory_prefix':memory,
              'generation_recovery_cache':cfg.get('response_cache_dir') if pinned is None else None,
              'all_original_evidence_retained':True,'budgets_unchanged':True}
    write(recovery/'recovery_evidence.json',evidence)
    if prefix:
        from utils.protocol_contract import prefix_identity
        write(dst/'prefix_protocols.json',prefix_identity(cfg))
    cfg.update(output_root=str(recovery/'experiments'),memory_dir=str(recovery/'experiments'/cfg['experiment_name']/'memory') if namespace else str(recovery/'memory'),
               resume_prefix_dir=str(dst) if prefix else None)
    cp=recovery/'configs'/Path(config).name;write(cp,cfg)
    return cp


class AdoptedMonitor:
    def __init__(self,pid,config,health):
        self.pid=pid;self.health=health
        if alive(pid):
            command=Path('/proc',str(pid),'cmdline').read_bytes().replace(b'\0',b' ').decode()
            if 'scripts/monitor_l1_run.py' not in command or str(config) not in command:
                raise ValueError('Monitor identity does not match the current smoke config')
    def poll(self):
        if alive(self.pid):return None
        h=read(self.health)
        return 0 if h.get('runner_exit_code')==0 and not h.get('issue') else 1
    @property
    def returncode(self):return self.poll()


def continue_smoke(batch,config,phase,index=0,process=None):
    from scripts.wait_for_idle_gpu import wait_for_idle
    if process is None:
        phase('waiting_for_idle_GPU3_for_smoke')
        wait_for_idle(3,86400,confirmations=4)
    while True:
        current=read(config);health=config.parent.parent/(current['experiment_name']+'_health.json')
        if process is None:
            with (config.parent.parent/'smoke.log').open('a') as log:
                process=subprocess.Popen([sys.executable,'-u','scripts/monitor_l1_run.py','--config',str(config)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(batch/'current_run.json',{'config':str(config),'health':str(health),'monitor_pid':process.pid,'recovery_count':index})
        phase('strict_smoke_running',config=str(config),monitor_pid=process.pid,recovery_count=index)
        while process.poll() is None:
            write(batch/'health.json',{'utc':utc(),'monitor_pid':process.pid,'config':str(config),
                  'health':read(health) if health.exists() else {'status':'starting'}})
            time.sleep(60)
        if process.returncode==0:
            from scripts.audit_memory_quality_run import audit
            result=audit(current);write(batch/'gpu_smoke_audit.json',result)
            digest=hashlib.sha256((batch/'gpu_smoke_audit.json').read_bytes()).hexdigest()
            phase('awaiting_content_review' if result['passed'] else 'smoke_audit_requires_repair',
                  audit_sha256=digest,config=str(config),full_launch_enabled=False)
            return 0 if result['passed'] else 1
        timeout=confirmed_smoke_timeout(config)
        if timeout:
            index+=1
            config=prepare_recovery(batch,config,timeout,index)
            process=None
            # Repeated infrastructure failures cool down instead of exhausting
            # a campaign-wide retry count and silently abandoning the run.
            if index%3==0:
                phase('timeout_recovery_cooldown',config=str(config),seconds=1800)
                for _ in range(30):time.sleep(60)
            phase('confirmed_smoke_timeout_recovered',task_id=timeout['task_id'],config=str(config))
            wait_for_idle(3,86400,confirmations=4)
            continue
        phase('smoke_requires_inspection',config=str(config),health=read(health) if health.exists() else None)
        return 1


def main():
    p=argparse.ArgumentParser();p.add_argument('--qualification',type=Path,required=True);p.add_argument('--batch',type=Path,required=True);p.add_argument('--adopt-current',action='store_true');a=p.parse_args()
    a.batch.mkdir(parents=True,exist_ok=True)
    lock=(a.batch/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (a.batch/'supervisor.pid').write_text(str(os.getpid())+'\n')
    def phase(name,**kw):
        data={'utc':utc(),'phase':name,**kw};write(a.batch/'phase.json',data)
        with (a.batch/'events.jsonl').open('a') as log:log.write(json.dumps(data)+'\n')
        print(json.dumps(data),flush=True)
    if a.adopt_current:
        state=read(a.batch/'phase.json')
        if state['phase']!='strict_smoke_running':raise ValueError('Can only adopt a running smoke monitor')
        config=Path(state['config']);health=config.parent.parent/(read(config)['experiment_name']+'_health.json')
        return continue_smoke(a.batch,config,phase,index=state['recovery_count'],process=AdoptedMonitor(state['monitor_pid'],config,health))
    locator=read(ROOT/'runs/active_semantic_m_minus_qualification.json')
    if Path(locator['batch']).resolve()!=a.qualification.resolve():raise ValueError('Qualification locator changed')
    while True:
        q=read(a.qualification/'audit.json') if (a.qualification/'audit.json').exists() else {'rows':[],'complete':False}
        if q.get('complete'):break
        phase('qualifying_saved_M_minus',completed=len(q['rows']),total=200,driver_pid=locator['driver_pid'],running=q.get('running'))
        if not alive(locator['driver_pid']):
            phase('qualification_requires_inspection',log=str(a.qualification/'driver.log'))
            return 1
        time.sleep(60)
    if len(q['rows'])!=200 or {(r['task_id'],r['arm']) for r in q['rows']}!={(i,arm) for i in range(1,101) for arm in ('minus','minus_control')}:
        raise ValueError('Incomplete qualification coverage')
    unresolved=[{'task_id':r['task_id'],'arm':r['arm'],'status':r.get('qualification_status')} for r in q['rows'] if r['correct'] is None]
    if unresolved:
        phase('qualification_unresolved_cases',cases=unresolved,full_launch_enabled=False)
        return 1
    summary={arm:{'passed':sum(r['correct'] for r in q['rows'] if r['arm']==arm),
                  'rejected_task_ids':[r['task_id'] for r in q['rows'] if r['arm']==arm and not r['correct']]}
             for arm in ('minus','minus_control')}
    write(a.batch/'M_minus_qualification_summary.json',summary)
    phase('preparing_strict_smoke',qualification_summary=summary)
    old=Path(read(ROOT/'runs/active_memory_quality_v4.json')['batch'])
    cfg=read(old/'smoke/configs/quality_v4_smoke.json')
    source=Path(cfg['starting_kernel_root']);target=a.batch/'pinned_start_kernels'
    if target.exists():raise ValueError('Smoke was already prepared; refuse duplicate launch')
    shutil.copytree(source,target)
    selection=read(old/'smoke_selection.json')
    if cfg['task_ids']!=selection['task_ids'] or len(cfg['task_ids'])!=16:raise ValueError('Diagnostic selection changed')
    for r in selection['candidates']:
        pinned=target/Path(r['pinned']).parent.name/'kernel_function.py'
        if hashlib.sha256(pinned.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Pinned smoke candidate changed')
    selection=add_smoke_tasks(selection,target)
    name=f'semantic_v2_smoke{len(selection["task_ids"])}'
    cfg.update(evaluation_protocol='semantic-v2',experiment_name=name,task_ids=selection['task_ids'],
               output_root=str(a.batch/'experiments'),memory_dir=str(a.batch/'memory'/name),
               starting_kernel_root=str(target),resume_prefix_dir=None,gpu_id=3)
    (a.batch/'configs').mkdir();config=a.batch/'configs'/f'{name}.json';write(config,cfg)
    write(a.batch/'smoke_selection.json',selection)
    from kernelbench_runner.config import RunnerConfig
    RunnerConfig.from_json(config).validate()
    write(a.batch/'provenance.json',{'utc':utc(),'qualification':str(a.qualification),'legacy_campaign':str(old),
          'selection':selection,'evaluation_protocol':'semantic-v2','memory_initial_state':'independent_empty',
          'formal_store_seed':False,'full_launch_enabled':False,'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()})
    return continue_smoke(a.batch,config,phase)


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        print(f'VALIDATION SUPERVISOR STOPPED: {type(exc).__name__}: {exc}',flush=True)
        raise
