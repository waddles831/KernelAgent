"""Durable arm controller: flat attempts, explicit health and safe monitor adoption.

Only confirmed infrastructure timeouts are retried. Ordinary candidate failures
remain experiment outcomes. Model, token, search and deadline budgets are fixed.
"""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from scripts.supervise_semantic_validation import read,write,utc,confirmed_smoke_timeout,prepare_recovery,AdoptedMonitor,alive
from scripts.wait_for_idle_gpu import wait_for_idle


def next_attempt(parent):
    parent=Path(parent);parent.mkdir(parents=True,exist_ok=True)
    numbers=[int(p.name.split('_')[1]) for p in parent.glob('attempt_*') if p.name.split('_')[-1].isdigit()]
    return max(numbers,default=0)+1


def find_monitor(config):
    matches=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:args=(proc/'cmdline').read_bytes().decode().split('\0')
        except (OSError,UnicodeError):continue
        if not any(arg.endswith('/monitor_l1_run.py') for arg in args) or '--config' not in args:continue
        index=args.index('--config')
        if index+1<len(args) and Path(args[index+1]).resolve()==Path(config).resolve() and alive(int(proc.name)):
            matches.append(int(proc.name))
    if len(matches)>1:raise RuntimeError('Multiple monitors own the same config; refusing another launch')
    return matches[0] if matches else None


def run(config,state_dir,campaign_root,adopt_monitor=None,recovery_count=0):
    config,state_dir,campaign_root=map(Path,(config,state_dir,campaign_root))
    state_dir.mkdir(parents=True,exist_ok=True)
    lock=(state_dir/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    hold=campaign_root/'campaign_hold.json'
    if hold.exists() and read(hold).get('automatic_restart_allowed') is False:
        return 3
    (state_dir/'controller.pid').write_text(str(os.getpid())+'\n')
    write(state_dir/'launch.json',{'config':str(config),'campaign_root':str(campaign_root)})
    previous=read(state_dir/'status.json') if (state_dir/'status.json').exists() else {}
    if previous:
        config=Path(previous['config']);recovery_count=max(recovery_count,previous.get('recovery_count',0))
    initial=read(config);name=initial['experiment_name'];attempts=campaign_root/'attempts'/name
    original_batch=config.parent.parent
    adopted=None
    if adopt_monitor:
        hp=original_batch/(name+'_health.json')
        adopted=AdoptedMonitor(adopt_monitor,config,hp)
    if previous and not adopt_monitor:
        pid=previous.get('monitor_pid')
        if pid and alive(pid):adopted=AdoptedMonitor(pid,config,original_batch/(name+'_health.json'))
        if previous.get('phase')=='completed':return 0
    if adopted is None:
        pid=find_monitor(config)
        if pid:adopted=AdoptedMonitor(pid,config,original_batch/(name+'_health.json'))
    consecutive={int(k):int(v) for k,v in previous.get('consecutive_timeout_counts',{}).items()}
    def status(phase,**kwargs):
        row={'utc':utc(),'phase':phase,'controller_pid':os.getpid(),'config':str(config),
             'recovery_count':recovery_count,'consecutive_timeout_counts':consecutive,
             'campaign_root':str(campaign_root),**kwargs}
        write(state_dir/'status.json',row)
        with (state_dir/'events.jsonl').open('a') as f:
            import json
            f.write(json.dumps(row)+'\n')
    def await_idle(cfg,tid):
        def on_sample(gpu_state,streak,total):
            status('waiting_for_idle_gpu',task_id=tid,gpu=cfg['gpu_id'],quiet_samples=streak,required_samples=total,
                gpu_state=None if gpu_state is None else {'memory_mib':gpu_state.memory_mib,'utilization':gpu_state.utilization,'compute_pids':list(gpu_state.compute_pids)})
        while True:
            try:wait_for_idle(cfg['gpu_id'],86400,confirmations=4,on_sample=on_sample);return
            except TimeoutError:status('waiting_for_idle_gpu',task_id=tid,gpu=cfg['gpu_id'],reason='Still occupied; waiting without API calls')
    if adopted is None and previous.get('phase')=='cooldown':
        for remaining in range(previous.get('retry_in_s',1800),0,-60):
            status('cooldown',task_id=previous.get('task_id'),retry_in_s=remaining);time.sleep(60)
    if adopted is None and previous.get('phase') in ('waiting_for_idle_gpu','cooldown','timeout_recovered'):
        await_idle(read(config),previous.get('task_id'))
    while True:
        cfg=read(config);health=config.parent.parent/(name+'_health.json')
        if adopted is not None:proc=adopted;adopted=None
        else:
            run_dir=Path(cfg['output_root'])/name
            if run_dir.exists():
                h=read(health) if health.exists() else {}
                if h.get('runner_exit_code') is not None or h.get('issue'):
                    from types import SimpleNamespace
                    exit_code=0 if h.get('runner_exit_code')==0 and not h.get('issue') else 1
                    proc=SimpleNamespace(pid=h.get('runner_pid'),poll=lambda:exit_code)
                else:
                    status('requires_inspection',reason='Existing incomplete output without an identified monitor; refusing duplicate launch',health=h)
                    return 1
            else:
                with (state_dir/f'monitor_{recovery_count:04d}_{time.time_ns()}.log').open('a') as log:
                    proc=subprocess.Popen([sys.executable,'-u','scripts/monitor_l1_run.py','--config',str(config)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while True:
            code=proc.poll();h=read(health) if health.exists() else {}
            if h:
                write(original_batch/(name+'_health.json'),h)
                write(campaign_root/(name+'_health.json'),h)
            status('running',monitor_pid=proc.pid,health=h)
            if code is not None:break
            time.sleep(60)
        if code==0:
            write(state_dir/'effective_config.json',{'config':str(config),'recovery_count':recovery_count,'complete':True})
            status('completed',health=h)
            return 0
        timeout=confirmed_smoke_timeout(config)
        if not timeout:
            status('requires_inspection',health=h,reason='Not a confirmed infrastructure timeout; no blind candidate retry')
            return code or 1
        tid=timeout['task_id'];consecutive={tid:consecutive.get(tid,0)+1};recovery_count+=1
        number=next_attempt(attempts)
        config=prepare_recovery(attempts,config,timeout,number,name=f'attempt_{number:04d}')
        status('timeout_recovered',task_id=tid,attempt=str(config.parent.parent),attempt_number=number)
        # A repeated failure of the SAME task cools down; unrelated timeouts
        # no longer trigger a campaign-wide third-recovery pause.
        if consecutive[tid]>=3:
            for remaining in range(1800,0,-60):
                status('cooldown',task_id=tid,retry_in_s=remaining);time.sleep(60)
            consecutive[tid]=0
        await_idle(cfg,tid)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--state-dir',type=Path,required=True)
    p.add_argument('--campaign-root',type=Path);p.add_argument('--adopt-monitor',type=int);p.add_argument('--recovery-count',type=int,default=0);a=p.parse_args()
    return run(a.config,a.state_dir,a.campaign_root or a.config.parent.parent,a.adopt_monitor,a.recovery_count)


if __name__=='__main__':raise SystemExit(main())
