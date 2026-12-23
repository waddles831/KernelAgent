"""Durable local health patrol and evidence-preserving M-minus timeout recovery.

No model requests, memory review approval, GPU process termination or M+ restart.
The existing campaign launches its diagnostic smoke after preserved M- completes.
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
from datetime import datetime,timezone


def read(path):return json.loads(Path(path).read_text())
def write(path,data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)
def utc():return datetime.now(timezone.utc).isoformat()
def alive(pid):
    if not pid:return False
    try:return Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except OSError:return False

def rows(path):
    path=Path(path)
    return [json.loads(l) for l in path.read_text().splitlines(keepends=True) if l.endswith('\n') and l.strip()] if path.exists() else []

def optimized(row):
    o=row.get('metadata',{}).get('optimization') or {}
    return not row.get('agent_success') or bool(o.get('success') and o.get('optimized') and o.get('total_rounds')==3 and not o.get('error'))


def confirmed_timeout(batch,arm):
    hp=batch/(arm['name']+'_health.json')
    if not hp.exists():return None
    health=read(hp);issue=health.get('issue') or ''
    if not issue.startswith('Optimizer failed on task ') or 'APITimeoutError' not in issue:return None
    # Never race a runner or a scheduler that still owns the arm/GPU.
    if alive(health.get('runner_pid')):return None
    launcher=batch/'launcher.pid'
    if launcher.exists() and alive(int(launcher.read_text())):return None
    cfg=read(arm['config']);run=Path(cfg['output_root'])/arm['name'];results=rows(run/'task_results.jsonl')
    bad=[r for r in results if not optimized(r)]
    if len(bad)!=1 or bad[0] is not results[-1]:raise ValueError('Timeout is not an isolated final incomplete optimization')
    failed=bad[0];tid=failed['task_id'];expected=cfg['task_ids']
    if [r['task_id'] for r in results]!=expected[:len(results)]:raise ValueError('Non-prefix timeout results')
    if f'task {tid}:' not in issue:raise ValueError('Health task disagrees with results')
    directory=next((run/'kernels').glob(f'{tid:03d}_*'));log=run/'logs'/directory.name
    failures=[]
    for p in log.rglob('worker_failures_round_*.json'):
        payload=read(p);items=payload if isinstance(payload,list) else [payload]
        if any(x.get('error_type')=='APITimeoutError' for x in items):failures.append(p)
    if not failures:raise ValueError('Missing worker-level timeout confirmation')
    kernel=directory/'kernel_function.py'
    if not kernel.is_file():raise ValueError('Missing original candidate')
    return {'task_id':tid,'prefix':results[:-1],'health':health,'failed_result':failed,'run':run,'kernel':kernel,'failures':failures}


def prepare_recovery(root,locator,old,plan,timeout):
    tid=timeout['task_id'];stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    new=root/'runs'/f'l1_m_minus_v10_task{tid}_recovery_{stamp}';new.mkdir();(new/'configs').mkdir();(new/'prefixes').mkdir()
    loc=read(locator);arms=[];inherited={};manifest=[]
    for path in timeout['failures']:
        manifest.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    evidence={'utc':utc(),'type':'confirmed_optimization_api_timeout','task_id':tid,'health':timeout['health'],'failed_result':timeout['failed_result'],'worker_failure_files':manifest,'original_candidate':str(timeout['kernel']),'original_candidate_sha256':hashlib.sha256(timeout['kernel'].read_bytes()).hexdigest(),'original_run_retained':str(timeout['run'])}
    ep=old/f'task{tid}_timeout_evidence.json';write(ep,evidence)
    for arm in plan['runs']:
        if arm['memory_mode']!='off':continue
        cfg=read(arm['config']);name=arm['name'];src=Path(cfg['output_root'])/name
        if arm['optimize']:
            prefix=timeout['prefix']
        else:
            available=rows(src/'task_results.jsonl')
            if len(available)==100:prefix=available
            else:
                src=Path(cfg['resume_prefix_dir']);prefix=rows(src/'task_results.jsonl')
            if [r['task_id'] for r in prefix]!=list(range(1,101)):raise ValueError('Missing complete original M-minus control prefix')
        if [r['task_id'] for r in prefix]!=cfg['task_ids'][:len(prefix)]:raise ValueError('Invalid prefix')
        dst=new/'prefixes'/name;(dst/'kernels').mkdir(parents=True);(dst/'logs').mkdir();cutoff=0
        for row in prefix:
            if arm['optimize'] and not optimized(row):raise ValueError('Invalid O+ prefix')
            p=next((src/'kernels').glob(f'{row["task_id"]:03d}_*'))
            if read(p/'task_result.json')!=row:raise ValueError('Prefix artifact/aggregate mismatch')
            shutil.copytree(p,dst/'kernels'/p.name);cutoff=max(cutoff,(p/'task_result.json').stat().st_mtime)
            log=src/'logs'/p.name
            if log.exists():(dst/'logs'/p.name).symlink_to(log.resolve(),target_is_directory=True)
        (dst/'task_results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in prefix))
        for filename in ('llm_request_events.jsonl','llm_response_cache_events.jsonl'):
            events=src/filename
            if events.exists():(dst/filename).write_bytes(b''.join(line for line in events.read_bytes().splitlines(keepends=True) if line.endswith(b'\n') and json.loads(line).get('time',0)<=cutoff))
        cfg.update(output_root=str(new/'experiments'),resume_prefix_dir=str(dst),gpu_id=3)
        if arm['optimize']:
            target=new/'pinned_start_kernels'/timeout['kernel'].parent.name/'kernel_function.py';target.parent.mkdir(parents=True);shutil.copy2(timeout['kernel'],target)
            assert hashlib.sha256(target.read_bytes()).hexdigest()==evidence['original_candidate_sha256']
            cfg['starting_kernel_root']=str(target.parent.parent)
        cp=new/'configs'/f'{name}.json';write(cp,cfg)
        from kernelbench_runner.config import RunnerConfig
        RunnerConfig.from_json(cp).validate()
        arms.append({**arm,'config':str(cp),'inherited_tasks':len(prefix),'gpu_id':3})
        inherited[name]={'source':str(src),'count':len(prefix),'prefix_results_sha256':hashlib.sha256((dst/'task_results.jsonl').read_bytes()).hexdigest()}
    reason={'task_id':tid,'type':'optimization_api_timeout','evidence':str(ep),'candidate_unchanged':True,'budgets_unchanged':True,'autonomous_recovery':True}
    write(new/'plan.json',{**plan,'runs':arms,'inherited_prefixes':inherited,'recovery_parent':str(old),'recovery_reason':reason})
    for filename in ('ncu_probe.py','task_type_manifest.json','watch_full.py'):shutil.copy2(old/filename,new/filename)
    write(new/'launch_provenance.json',{'parent':str(old),'source_batch':loc['source_batch'],'reason':reason,'inherited_prefixes':inherited,'original_candidate_sha256':evidence['original_candidate_sha256'],'preserves_ordinary_failures':True,'prefix_request_cost_note':'Inherited successful-prefix events retained; full failed-run events remain in parent for separate recovery-overhead accounting.'})
    write(locator,{**loc,'batch':str(new),'recovery_parent':str(old)})
    return new


def launch(root,batch):
    with (batch/'scheduler.log').open('a') as log:
        proc=subprocess.Popen([sys.executable,'-u','scripts/schedule_l1_available.py','--batch',str(batch),'--gpu-pool','3'],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (batch/'launcher.pid').write_text(str(proc.pid)+'\n')
    with (batch/'watcher.log').open('a') as log:
        watcher=subprocess.Popen([sys.executable,'-u',str(batch/'watch_full.py')],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    return {'scheduler_pid':proc.pid,'watcher_pid':watcher.pid}


def main():
    from scripts.experiment_hold import assert_launch_allowed
    assert_launch_allowed()
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/data/root/work/KernelAgent'));p.add_argument('--state-dir',type=Path,required=True);p.add_argument('--check-seconds',type=int,default=60);p.add_argument('--patrol-seconds',type=int,default=1800);a=p.parse_args();a.state_dir.mkdir(parents=True,exist_ok=True)
    lock=(a.state_dir/'lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (a.state_dir/'supervisor.pid').write_text(str(os.getpid())+'\n');locator=a.root/'runs/active_full_repair.json';next_patrol=0;last_recovery=0
    def event(kind,**kw):
        row={'utc':utc(),'event':kind,**kw}
        with (a.state_dir/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    event('supervisor_started',patrol_seconds=a.patrol_seconds,local_check_seconds=a.check_seconds)
    while True:
        try:
            b=Path(read(locator)['batch']);plan=read(b/'plan.json');health={arm['name']:read(b/(arm['name']+'_health.json')) if (b/(arm['name']+'_health.json')).exists() else {'status':'queued_or_preflight'} for arm in plan['runs'] if arm['memory_mode']=='off'}
            cl=a.root.parent/'KernelAgent-memory-v2/runs/active_memory_quality_v4.json';campaign=read(cl);cb=Path(campaign['batch']);phase=read(cb/'phase.json')
            snapshot={'utc':utc(),'M_minus_batch':str(b),'M_minus':health,'campaign':str(cb),'campaign_phase':phase,'content_gate_exists':(cb/'content_review.json').exists()}
            write(a.state_dir/'status.json',snapshot)
            if time.monotonic()>=next_patrol:
                gpu=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True,timeout=20)
                event('half_hour_patrol',snapshot=snapshot,gpu=gpu.stdout.strip(),campaign_driver_live=alive(campaign['driver_pid']));next_patrol=time.monotonic()+a.patrol_seconds
            # A crash between publishing the prepared locator and launching its
            # scheduler must not leave an unattended recovery permanently idle.
            if plan.get('recovery_reason',{}).get('autonomous_recovery') and not (b/'launcher.pid').exists() and not (b/'experiments').exists():
                if phase['phase'] not in ('waiting_for_M_minus_before_smoke','waiting_for_M_minus_completion'):raise ValueError('Prepared recovery cannot acquire GPU during validation')
                event('prepared_recovery_launched',batch=str(b),**launch(a.root,b))
            for arm in plan['runs']:
                if arm['memory_mode']!='off' or not arm['optimize']:continue
                t=confirmed_timeout(b,arm)
                if t and time.monotonic()-last_recovery>=a.patrol_seconds:
                    if phase['phase'] not in ('waiting_for_M_minus_before_smoke','waiting_for_M_minus_completion'):raise ValueError('Campaign is not safely held for M-minus recovery')
                    new=prepare_recovery(a.root,locator,b,plan,t);last_recovery=time.monotonic();event('M_minus_timeout_recovered',task_id=t['task_id'],batch=str(new),**launch(a.root,new))
        except Exception as exc:
            event('inspection_required',error=f'{type(exc).__name__}: {exc}')
        time.sleep(a.check_seconds)

if __name__=='__main__':main()
