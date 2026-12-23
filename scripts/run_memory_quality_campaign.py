"""Validate quality-v4 in isolation, then launch fresh M+ full arms only."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.wait_for_idle_gpu import sample,next_streak,wait_for_idle
from kernelbench_runner.config import RunnerConfig


def write(path,data):path.write_text(json.dumps(data,indent=2)+'\n')


def main():
    from scripts.experiment_hold import assert_launch_allowed
    assert_launch_allowed(ROOT)
    p=argparse.ArgumentParser();p.add_argument('--baseline-batch',required=True,type=Path);p.add_argument('--gpu-pool',default='3,0,1,2');p.add_argument('--batch',type=Path);a=p.parse_args()
    gpus=[int(x) for x in a.gpu_pool.split(',')]
    if not gpus or len(set(gpus))!=len(gpus) or any(g not in range(4) for g in gpus):p.error('GPU pool must contain distinct IDs 0..3')
    baseline=a.baseline_batch.resolve();baseplan=json.loads((baseline/'plan.json').read_text());stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');batch=(a.batch or ROOT/'runs'/f'l1_memory_quality_v4_{stamp}_{os.getpid()}').resolve();batch.mkdir(parents=True,exist_ok=False)
    (batch/'launcher.pid').write_text(str(os.getpid())+'\n')
    def phase(name,**data):
        row={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'phase':name,**data};write(batch/'phase.json',row);print(json.dumps(row),flush=True)
    write(ROOT/'runs/active_memory_quality_v4.json',{'batch':str(batch),'baseline_batch':str(baseline),'driver_pid':os.getpid()})
    protocol='replay-ordered-fp32-ieee-v10-cache-prealloc-v1-memory-quality-v4-semantic-v2'
    write(batch/'provenance.json',{'baseline_batch':str(baseline),'protocol':protocol,'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'M_minus_reused_without_rerun':True,'M_plus_from_independent_empty_stores':True,'full_task_order':list(range(1,101)),'repeats':1,'optimization_rounds':3,'note':'Only memory protocol changes; FP32 IEEE, phase-v1, generation/search budgets and timing protocol remain fixed.'})
    phase('cpu_validation')
    archive=Path('/data/root/work/KernelAgent/runs/l1_2x2_pilot_v10_20261019T132505Z_1105401')
    cfg0=json.loads(Path(baseplan['runs'][0]['config']).read_text());dataset=Path(cfg0['kernelbench_path'])/'KernelBench/level1'
    with (batch/'cpu_validation.log').open('w') as log:
        subprocess.run([sys.executable,'-m','scripts.validate_memory_quality','--dataset',str(dataset),'--output',str(batch/'cpu_validation'),'--archive-pilot',str(archive)],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=subprocess.STDOUT,check=True)
    with (batch/'state_validation.log').open('w') as log:
        subprocess.run([sys.executable,'-m','scripts.validate_bottleneck_state','--profile-root',str(archive/'experiments/r01_o_plus_m_plus/logs'),'--output',str(batch/'state_profile_audit.json')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    v3=Path('/data/root/work/KernelAgent-memory-v2/runs/l1_memory_quality_v3_20261021T101805Z_1073840/full')
    with (batch/'semantic_validation.log').open('w') as log:
        subprocess.run([sys.executable,'-m','scripts.replay_memory_semantics_v4','--v3-batch',str(v3),'--output',str(batch/'semantic_replay')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    full=batch/'full';(full/'configs').mkdir(parents=True)
    runs=[]
    for r in baseplan['runs']:
        if r['memory_mode']!='continual':continue
        cfg=json.loads(Path(r['config']).read_text());cfg.update(evaluation_protocol='semantic-v2',memory_protocol='quality-v4',memory_prompt_budget_chars=6000,memory_record_generation_traces=True,resume_prefix_dir=None,starting_kernel_root=None,output_root=str(full/'experiments'),memory_dir=str(full/'memory'/r['name']))
        assert cfg['task_ids']==list(range(1,101)) and cfg['optimization_rounds']==3 and cfg['llm_policy']=='phase-v1'
        cp=full/'configs'/f'{r["name"]}.json';write(cp,cfg);RunnerConfig.from_json(cp).validate();runs.append({**r,'config':str(cp),'inherited_tasks':0})
    fullplan={**baseplan,'runs':runs,'fairness_protocol':protocol,'inherited_prefixes':{},'memory_protocol':'quality-v4','baseline_batch':str(baseline)};write(full/'plan.json',fullplan)
    for filename in ('ncu_probe.py','task_type_manifest.json','watch_full.py'):shutil.copy2(baseline/filename,full/filename)
    # Reuse the exact 16-task diagnostic selection and archived original control candidates.
    smoke=batch/'smoke';(smoke/'configs').mkdir(parents=True)
    from scripts.memory_smoke_selection import prepare_smoke_candidates
    smoke_selection=prepare_smoke_candidates(baseline,archive,smoke/'pinned_start_kernels')
    write(batch/'smoke_selection.json',smoke_selection)
    scfg=json.loads(Path(next(r['config'] for r in runs if r['optimize'])).read_text());scfg.update(experiment_name='quality_v4_smoke',task_ids=smoke_selection['task_ids'],output_root=str(smoke/'experiments'),memory_dir=str(smoke/'memory/quality_v4_smoke'),starting_kernel_root=str(smoke/'pinned_start_kernels'))
    cp=smoke/'configs/quality_v4_smoke.json';write(cp,scfg);RunnerConfig.from_json(cp).validate()
    def baseline_reservations():
        reserved=[]
        sources=[baseline]
        locator=Path('/data/root/work/KernelAgent/runs/active_full_repair.json')
        if locator.exists():sources.append(Path(json.loads(locator.read_text())['batch']))
        for source in set(sources):
            for r in json.loads((source/'plan.json').read_text())['runs']:
                hp=source/(r['name']+'_health.json')
                if not hp.exists():continue
                h=json.loads(hp.read_text());pid=h.get('runner_pid')
                if not pid:continue
                try:
                    state=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[0]
                    command=Path('/proc',str(pid),'cmdline').read_bytes().replace(b'\0',b' ').decode()
                    if state!='Z' and r['config'] in command:
                        reserved.append((pid,json.loads(Path(r['config']).read_text())['gpu_id']))
                except OSError:pass
            launcher=source/'launcher.pid'
            if launcher.exists():
                scheduler=int(launcher.read_text())
                try:
                    scheduler_state=Path('/proc',str(scheduler),'stat').read_text().rsplit(')',1)[1].split()[0]
                    if scheduler_state not in ('Z','T'):
                        # Retain assignment across the gap between a completed
                        # runner and the remaining inherited-control preflight.
                        for arm in json.loads((source/'plan.json').read_text())['runs']:
                            if arm['memory_mode']=='off':reserved.append((scheduler,json.loads(Path(arm['config']).read_text())['gpu_id']))
                except OSError:pass
        return list(set(reserved))
    from scripts.l1_completion_gate import m_minus_completion
    minus_locator=Path('/data/root/work/KernelAgent/runs/active_full_repair.json')
    while True:
        complete,issues=m_minus_completion(minus_locator)
        if complete:break
        phase('waiting_for_M_minus_before_smoke',issues=issues)
        time.sleep(60)
    phase('waiting_for_idle_gpu_for_smoke',gpu_pool=gpus,reservations=baseline_reservations())
    gpu=None
    while gpu is None:
        reserved={g for pid,g in baseline_reservations()}
        for g in gpus:
            if g in reserved:continue
            s=sample(g)
            if next_streak(0,s,512):gpu=g;break
        if gpu is None:
            phase('waiting_for_idle_gpu_for_smoke',gpu_pool=gpus,reservations=baseline_reservations())
            time.sleep(60)
    scfg['gpu_id']=gpu;write(cp,scfg)
    phase('smoke_preflight',gpu=gpu)
    with (batch/'smoke_preflight.log').open('w') as log:
        subprocess.run(['ncu','--set','basic','--target-processes','all',sys.executable,str(full/'ncu_probe.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT,check=True)
    text=(batch/'smoke_preflight.log').read_text()
    if 'ERR_' in text or 'No kernels were profiled' in text:raise RuntimeError('NCU preflight failed')
    wait_for_idle(gpu,86400,confirmations=4)
    with (batch/'smoke.log').open('w') as log:
        proc=subprocess.Popen([sys.executable,'-u','scripts/monitor_l1_run.py','--config',str(cp)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        phase('gpu_smoke_running',gpu=gpu,monitor_pid=proc.pid)
        if proc.wait()!=0:raise RuntimeError('Smoke failed; inspect before any full M+ launch')
    from scripts.audit_memory_quality_run import audit
    audit_result=audit(scfg);write(batch/'gpu_smoke_audit.json',audit_result)
    if not audit_result['passed']:raise RuntimeError('Memory quality gate failed; full M+ remains unlaunched')
    # Integrity/count gates alone previously missed semantic content defects.
    # A Codex audit of the *new actual prompts* must explicitly attest to this
    # exact smoke audit before automatic full launch. This is an internal
    # evidence gate, not a request for user permission.
    import hashlib
    audit_sha=hashlib.sha256((batch/'gpu_smoke_audit.json').read_bytes()).hexdigest()
    phase('awaiting_content_review',audit_sha256=audit_sha)
    while True:
        review=batch/'content_review.json'
        if review.exists():
            reviewed=json.loads(review.read_text())
            if reviewed.get('passed') is not True:raise RuntimeError('Smoke content review failed; full M+ remains unlaunched')
            if reviewed.get('audit_sha256')!=audit_sha:raise RuntimeError('Content review refers to a different smoke audit')
            break
        time.sleep(60)
    # Explicit launch ordering: even a positive content review cannot start
    # formal M+ until both preserved M- conditions are complete and audited.
    from scripts.l1_completion_gate import m_minus_completion
    minus_locator=Path('/data/root/work/KernelAgent/runs/active_full_repair.json')
    while True:
        complete,issues=m_minus_completion(minus_locator)
        if complete:break
        phase('waiting_for_M_minus_completion',issues=issues)
        time.sleep(60)
    # Smoke store is isolated and never copied into either formal full store.
    if any((full/'memory'/r['name']).exists() for r in runs):raise RuntimeError('Formal M+ store must be absent before launch')
    with (full/'scheduler.log').open('w') as log:
        reservation_args=[arg for pid,g in baseline_reservations() for arg in ('--external-reservation',f'{pid}:{g}')]
        proc=subprocess.Popen([sys.executable,'-u','scripts/schedule_l1_available.py','--batch',str(full),'--gpu-pool',a.gpu_pool,*reservation_args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (full/'launcher.pid').write_text(str(proc.pid)+'\n')
        with (full/'watcher.log').open('w') as watchlog:
            watcher=subprocess.Popen([sys.executable,'-u',str(full/'watch_full.py')],cwd=ROOT,stdout=watchlog,stderr=subprocess.STDOUT,start_new_session=True)
        phase('full_M_plus_running',scheduler_pid=proc.pid,watcher_pid=watcher.pid,full_batch=str(full))
        code=proc.wait()
    phase('full_M_plus_finished',exit_code=code)
    return code

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:
        locator=ROOT/'runs/active_memory_quality_v4.json'
        if locator.exists():
            info=json.loads(locator.read_text())
            if info.get('driver_pid')==os.getpid():
                batch=Path(info['batch']);write(batch/'phase.json',{'phase':'failed','error':f'{type(exc).__name__}: {exc}'});(batch/'exit_code').write_text('1\n')
        print(f'CAMPAIGN STOPPED: {type(exc).__name__}: {exc}',file=sys.stderr,flush=True)
        raise
