"""Wait for the actual strict smoke content review, then launch fresh M+ once.

This watcher never writes a positive review. Legacy holds remain intact.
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

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,r):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(r,indent=2)+'\n');tmp.replace(p)


def content_manifest(config_path):
    cfg=read(config_path);run=Path(cfg['output_root'])/cfg['experiment_name']
    paths={Path(config_path)}
    for base in (run,Path(cfg['memory_dir'])):
        paths.update(p for p in base.rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl','.py','.txt'))
    manifest=[{'path':str(p),'sha256':sha(p)} for p in sorted(paths)]
    return manifest,hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()


def approved(review,audit_path,content_sha):
    return (review.get('passed') is True and review.get('audit_sha256')==sha(audit_path)
            and review.get('content_sha256')==content_sha and bool(review.get('findings')))


def prepare(smoke,batch):
    old=Path(read(ROOT/'runs/active_memory_quality_v4.json')['batch'])/'full'
    plan=read(old/'plan.json');batch.mkdir(parents=True,exist_ok=False);(batch/'configs').mkdir()
    runs=[]
    for r in plan['runs']:
        if r['memory_mode']!='continual':continue
        cfg=read(r['config']);cfg.update(evaluation_protocol='semantic-v2',memory_protocol='quality-v4',
            output_root=str(batch/'experiments'),memory_dir=str(batch/'memory'/r['name']),
            resume_prefix_dir=None,starting_kernel_root=None,gpu_id=3)
        if cfg['task_ids']!=list(range(1,101)) or cfg['optimization_rounds']!=3 or cfg['llm_policy']!='phase-v1':
            raise ValueError('Formal order or budget changed')
        cp=batch/'configs'/f'{r["name"]}.json';write(cp,cfg)
        from kernelbench_runner.config import RunnerConfig
        RunnerConfig.from_json(cp).validate()
        runs.append({**r,'config':str(cp),'inherited_tasks':0,'gpu_id':3})
    if len(runs)!=2 or {r['optimize'] for r in runs}!={True,False}:raise ValueError('Expected exactly both M+ conditions')
    plan.update(runs=runs,inherited_prefixes={},fairness_protocol='replay-ordered-fp32-ieee-v10-cache-prealloc-v1-memory-quality-v4-semantic-v2',baseline_qualification=read(ROOT/'runs/active_semantic_m_minus_qualification.json')['batch'])
    write(batch/'plan.json',plan)
    for name in ('ncu_probe.py','watch_full.py','task_type_manifest.json'):shutil.copy2(old/name,batch/name)
    write(batch/'launch_authorization.json',{'user_authorized_automatic_launch_after_actual_content_review':True,
          'smoke':str(smoke),'gpu_pool':[3],'formal_memory_initial_state':'two_independent_empty_stores',
          'smoke_memory_never_copied':True,'legacy_runs_never_resumed':True})


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',required=True,type=Path);p.add_argument('--batch',required=True,type=Path);p.add_argument('--prepare',action='store_true');a=p.parse_args()
    if a.prepare:prepare(a.smoke,a.batch)
    lock=(a.batch/'review_watcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (a.batch/'review_watcher.pid').write_text(str(os.getpid())+'\n')
    def phase(name,**kw):
        write(a.batch/'phase.json',{'utc':datetime.now(timezone.utc).isoformat(),'phase':name,**kw})
    while True:
        state=read(a.smoke/'phase.json');audit_path=a.smoke/'gpu_smoke_audit.json'
        if state['phase']=='awaiting_content_review':
            if not audit_path.exists() or not read(audit_path).get('passed'):raise ValueError('Smoke audit not passed')
            manifest,digest=content_manifest(state['config'])
            write(a.smoke/'content_review_input.json',{'audit_sha256':sha(audit_path),'content_sha256':digest,'files':manifest})
            review_path=a.smoke/'content_review.json'
            if review_path.exists():
                review=read(review_path)
                if not approved(review,audit_path,digest):raise ValueError('Content review failed or stale; no full launch')
                break
            phase('awaiting_actual_content_review',smoke=str(a.smoke),audit_sha256=sha(audit_path),content_sha256=digest)
        else:phase('waiting_for_smoke',smoke_phase=state['phase'])
        time.sleep(60)
    for r in read(a.batch/'plan.json')['runs']:
        cfg=read(r['config'])
        if cfg.get('evaluation_protocol')!='semantic-v2' or cfg.get('memory_protocol')!='quality-v4':raise ValueError('Unqualified formal config')
        if (Path(cfg['output_root'])/r['name']).exists() or Path(cfg['memory_dir']).exists():raise ValueError('Full arm/store already exists; refusing duplicate or seeded launch')
    if (a.batch/'launcher.pid').exists():raise ValueError('Full scheduler already launched')
    write(ROOT/'runs/semantic_v2_launch_release.json',{'passed':True,'batch':str(a.batch.resolve()),
          'review':str(review_path),'review_sha256':sha(review_path),'audit':str(audit_path),'audit_sha256':sha(audit_path)})
    with (a.batch/'scheduler.log').open('a') as log:
        proc=subprocess.Popen([sys.executable,'-u','scripts/schedule_l1_available.py','--batch',str(a.batch),'--gpu-pool','3'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (a.batch/'launcher.pid').write_text(str(proc.pid)+'\n')
    with (a.batch/'watcher.log').open('a') as log:
        watcher=subprocess.Popen([sys.executable,'-u',str(a.batch/'watch_full.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    phase('full_M_plus_running',scheduler_pid=proc.pid,watcher_pid=watcher.pid)
    phase('full_M_plus_finished',exit_code=proc.wait())


if __name__=='__main__':main()
