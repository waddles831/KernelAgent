"""Frozen six-arm study with durable controllers and an actual holdout gate."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

from scripts.analyze_memory_facts_study import analyze
from scripts.audit_memory_facts_run import audit
from scripts.supervise_semantic_validation import alive, read, write, utc
from scripts.wait_for_idle_gpu import wait_for_idle

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preflight(batch):
    plan = read(batch / 'plan.json')
    if plan['version'] not in ('memory-facts-factorial-v1','memory-facts-factorial-v2') or plan['full_run_allowed']:
        raise ValueError('Wrong study plan')
    configs = []
    for entry in plan['runs']:
        path = Path(entry['config'])
        if sha(path) != entry['sha256']:
            raise ValueError('Config changed')
        c = read(path)
        if entry.get('reused_evidence'):
            evidence=entry['reused_evidence']
            if c.get('memory_semantic_selection_protocol','off')!='off':
                raise ValueError('Affected semantic trajectory cannot be reused')
            for source,expected in evidence['artifacts'].items():
                if sha(source)!=expected:raise ValueError('Reused evidence changed')
        if any(c.get(key) for key in ('resume_prefix_dir','starting_kernel_root','memory_snapshot_dir','memory_namespace_id')):
            raise ValueError('Imported history or candidate forbidden')
        if c['gpu_id'] != entry['repeat']-1 or not c['optimize'] or c['optimization_rounds'] != 3:
            raise ValueError('GPU/budget mismatch')
        configs.append({'path':str(path),'sha256':sha(path)})
    sources = set()
    for directory in ('kernel_memory','kernelbench_runner','triton_kernel_agent','utils','Fuser'):
        sources.update(p for p in (ROOT/directory).rglob('*') if p.is_file()
                       and p.suffix in ('.py','.jinja','.j2','.jinja2','.txt') and '__pycache__' not in p.parts)
    for name in ('run_memory_facts_study','prepare_memory_facts_study','audit_memory_facts_run',
                 'prepare_memory_facts_budget_continuation',
                 'analyze_memory_facts_study','analyze_memory_v5_online','audit_memory_v5',
                 'run_resilient_l1_arm','monitor_l1_run','supervise_semantic_validation',
                 'supervise_campaign_controllers','wait_for_idle_gpu'):
        sources.add(ROOT/'scripts'/f'{name}.py')
    return {'plan_sha256':sha(batch/'plan.json'),'configs':configs,
            'sources':{str(p.relative_to(ROOT)):sha(p) for p in sorted(sources)},
            'full_run_allowed':False}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',type=Path,required=True)
    parser.add_argument('--prepare-review',action='store_true')
    args=parser.parse_args();batch=args.batch.resolve();payload=preflight(batch)
    if args.prepare_review:
        write(batch/'preflight_review_input.json',payload);print(sha(batch/'preflight_review_input.json'));return
    lock=(ROOT/'runs/memory_v5_active_driver.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    local=(batch/'driver.lock').open('a');fcntl.flock(local,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (batch/'driver_launch.json').exists():raise RuntimeError('Existing launch: inspect/adopt, do not duplicate')
    review=read(batch/'preflight_review.json')
    if not review['passed'] or review['input_sha256']!=sha(batch/'preflight_review_input.json'):
        raise RuntimeError('Missing actual preflight review')
    if payload!=read(batch/'preflight_review_input.json'):raise RuntimeError('Stale source/config review')
    for filename, expected in payload['sources'].items():
        target=batch/'frozen_source'/filename;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/filename,target)
        if sha(target)!=expected:raise RuntimeError('Source snapshot mismatch')
    plan=read(batch/'plan.json');(batch/'controllers').mkdir(exist_ok=True)
    write(batch/'driver_launch.json',{'utc':utc(),'driver_pid':os.getpid()})
    locator=ROOT/'runs/active_memory_v5_ablation.json'
    if locator.exists():
        old=read(locator)
        if old.get('driver_pid') and alive(old['driver_pid']):raise RuntimeError('Another live campaign locator')
        write(batch/'previous_active_locator.json',old)
    write(locator,{'batch':str(batch),'driver_pid':os.getpid(),'scheduler_kind':'facts_factorial'})
    with (batch/'guardian.log').open('a') as log:
        guardian=subprocess.Popen([sys.executable,'-u','-m','scripts.supervise_campaign_controllers',
            '--campaign-root',str(batch)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write(batch/'guardian.json',{'pid':guardian.pid})
    mutex=threading.Lock();progress={}

    def phase(name,**fields):write(batch/'phase.json',dict(utc=utc(),phase=name,**fields))

    def run(entry):
        for name, expected in payload['sources'].items():
            if sha(ROOT/name)!=expected:raise RuntimeError('Frozen source changed: '+name)
        cp=Path(entry['config'])
        if sha(cp)!=entry['sha256']:raise RuntimeError('Config changed')
        if entry.get('reused_evidence'):
            result=audit(read(cp));write(batch/(entry['name']+'_audit.json'),result)
            if not result['passed']:raise RuntimeError('Reused unaffected control failed re-audit')
            report={'name':entry['name'],'config':str(cp),
                    'audit':str(batch/(entry['name']+'_audit.json')),'reused_unaffected_control':True}
            with mutex:
                progress[entry['name']]={'phase':'completed_reused',**report};write(batch/'progress.json',progress)
            return report
        state=batch/'controllers'/entry['name']
        with mutex:
            progress[entry['name']]={'phase':'waiting_for_idle_gpu','gpu_id':entry['gpu_id']}
            write(batch/'progress.json',progress)
        wait_for_idle(entry['gpu_id'],86400,confirmations=4)
        with (batch/(entry['name']+'.log')).open('a') as log:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.run_resilient_l1_arm',
                '--config',str(cp),'--state-dir',str(state),'--campaign-root',str(batch)],
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            with mutex:
                progress[entry['name']]={'phase':'running','controller_pid':child.pid}
                write(batch/'progress.json',progress)
            code=child.wait()
        if code:raise RuntimeError(entry['name']+' requires inspection')
        effective=Path(read(state/'effective_config.json')['config']);result=audit(read(effective))
        write(batch/(entry['name']+'_audit.json'),result)
        if not result['passed']:raise RuntimeError(entry['name']+' audit failed')
        report={'name':entry['name'],'config':str(effective),'audit':str(batch/(entry['name']+'_audit.json'))}
        with mutex:
            progress[entry['name']]={'phase':'completed',**report};write(batch/'progress.json',progress)
        return report

    def stage(name):
        phase(name+'_running')
        def repeat(number):
            output=[]
            for entry in sorted((e for e in plan['runs'] if e['stage']==name and e['repeat']==number),key=lambda e:e['position']):
                try:output.append(run(entry))
                except Exception as exc:
                    with mutex:
                        progress[entry['name']]={'phase':'requires_inspection','error':str(exc)}
                        write(batch/'progress.json',progress)
                    return {'repeat':number,'complete':False,'reports':output,'error':str(exc)}
            return {'repeat':number,'complete':True,'reports':output}
        reports=[]
        with ThreadPoolExecutor(max_workers=3) as pool:
            for future in as_completed([pool.submit(repeat,n) for n in (1,2,3)]):
                reports.append(future.result());write(batch/(name+'_reports.json'),reports)
        result=analyze(batch,name);write(batch/(name+'_analysis.json'),result)
        if not all(r['complete'] for r in reports):
            phase(name+'_requires_inspection');return False
        return True

    if not stage('development'):return
    gate={'reports_sha256':sha(batch/'development_reports.json'),
          'analysis_sha256':sha(batch/'development_analysis.json'),'holdout_primary':plan['holdout_primary'],
          'source_bundle':payload['sources'],'full_run_allowed':False}
    write(batch/'development_review_input.json',gate)
    phase('awaiting_development_review',input_sha256=sha(batch/'development_review_input.json'))
    while not (batch/'development_review.json').exists():time.sleep(60)
    review=read(batch/'development_review.json')
    if not review.get('passed') or review.get('input_sha256')!=sha(batch/'development_review_input.json') or not review.get('findings'):
        phase('development_review_rejected');return
    if stage('holdout'):phase('completed_awaiting_final_analysis',full_run_allowed=False)


if __name__=='__main__':main()
