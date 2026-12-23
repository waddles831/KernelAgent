"""Private online-memory ablations; no shared source imports or full-run release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from scripts.supervise_semantic_validation import read,write,utc,rows,alive
from scripts.wait_for_idle_gpu import wait_for_idle
from scripts.audit_memory_v5 import audit

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bank_digest(path):return hashlib.sha256(json.dumps([(str(p.relative_to(path)),sha(p)) for p in sorted(path.glob('*.jsonl'))]).encode()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);a=p.parse_args();b=a.batch
    if (b/'campaign_hold.json').exists() and read(b/'campaign_hold.json').get('automatic_restart_allowed') is False:raise RuntimeError('Campaign explicitly held')
    plan=read(b/'plan.json')
    if plan.get('memory_scope')!='per_run_empty' or plan.get('qualified_source_import'):raise ValueError('Obsolete shared-bank workflow cannot launch; prepare isolated online runs')
    for entry in plan['runs']:
        cfg=read(entry['config'])
        if cfg['memory_mode']!='continual' or cfg.get('memory_snapshot_dir'):raise ValueError('Each arm must own an empty online store')
    lock=(b/'driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(ROOT/'runs/active_memory_v5_ablation.json',{'batch':str(b),'driver_pid':os.getpid()})
    def phase(name,**kw):write(b/'phase.json',{'utc':utc(),'phase':name,**kw})
    def review(name,payload):
        path=b/(name+'_input.json');write(path,payload);digest=sha(path)
        phase('awaiting_'+name,input=str(path),input_sha256=digest)
        approval=b/(name+'.json')
        while not approval.exists():time.sleep(60)
        value=read(approval)
        if not value.get('passed') or value.get('input_sha256')!=digest or not value.get('findings'):raise ValueError('Actual review missing, negative or stale')
    (b/'controllers').mkdir(exist_ok=True);pidfile=b/'controllers/guardian.pid';pid=int(pidfile.read_text()) if pidfile.exists() else None
    if not pid or not alive(pid):
        with (b/'guardian.log').open('a') as f:proc=subprocess.Popen([sys.executable,'-u','-m','scripts.supervise_campaign_controllers','--campaign-root',str(b)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        write(b/'guardian.json',{'pid':proc.pid})
    review('preflight_review',{'plan_sha256':sha(b/'plan.json'),'configs':[{'path':r['config'],'sha256':sha(r['config'])} for r in plan['runs']],'memory_scope':'per_run_empty','shared_bank_import':False,'full_run_allowed':False})
    def run(entry,gpu):
        if entry.get('skip_reason'):return {'name':entry['name'],'status':'skipped','reason':entry['skip_reason']}
        cp=Path(entry['config']);cfg=read(cp)
        if cfg['gpu_id']!=gpu:raise ValueError('GPU assignment differs from reviewed config')
        state=b/'controllers'/entry['name'];status=read(state/'status.json') if (state/'status.json').exists() else {}
        if status.get('phase')!='completed':
            wait_for_idle(gpu,86400,confirmations=4)
            with (b/(entry['name']+'.log')).open('a') as f:
                process=subprocess.Popen([sys.executable,'-u','-m','scripts.run_resilient_l1_arm','--config',str(cp),'--state-dir',str(state),'--campaign-root',str(b)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                code=process.wait()
            if code:raise RuntimeError(entry['name']+' requires inspection; no blind resampling')
        actual=Path(read(state/'effective_config.json')['config']);cfg=read(actual);result=audit(cfg);write(b/(entry['name']+'_audit.json'),result)
        if not result['passed']:raise RuntimeError(entry['name']+' audit failed: '+str(result['issues']))
        return {'name':entry['name'],'config':str(actual),'audit':result}
    def stage(name):
        phase(name+'_running');entries=[r for r in plan['runs'] if r['stage']==name]
        def repeat(number):
            selected=[r for r in entries if r['repeat']==number];shift=number-1;selected=selected[shift:]+selected[:shift]
            return [run(r,number-1) for r in selected]
        with ThreadPoolExecutor(max_workers=3) as pool:reports=[r for group in pool.map(repeat,[1,2,3]) for r in group]
        write(b/(name+'_reports.json'),reports);return reports
    generation=stage('generation')
    review('generation_review',{'reports':generation,'primary_task_ids':plan['development_tasks'],'warmup_task_ids':plan['warmup_tasks'],'scope':'Each policy generated its own earlier tasks and history from an empty store; not a fixed-corpus ranking-only test'})
    for repeat in [1,2,3]:
        source=next(r for r in generation if r['name']==f'generation_r{repeat:02d}_disabled');cfg=read(source['config']);run_dir=Path(cfg['output_root'])/cfg['experiment_name'];records=rows(run_dir/'task_results.jsonl');pinned=b/'pinned_initial'/f'r{repeat:02d}';pinned.mkdir(parents=True,exist_ok=True);eligible=[]
        for tid in plan['fixed_tasks']:
            row=next(r for r in records if r['task_id']==tid)
            if not row.get('agent_success'):continue
            path=Path(row['artifacts']['kernel_function']);target=pinned/path.parent.name;target.mkdir(exist_ok=True);shutil.copy2(path,target/'kernel_function.py');eligible.append(tid)
        write(pinned/'manifest.json',{'eligible_tasks':eligible,'source_config':source['config'],'memory_imported':False,'scope':'Only fixed initial CODE for conditional optimization study; each optimizer arm still creates its own empty memory'})
        for entry in plan['runs']:
            if entry['stage']=='fixed_optimization' and entry['repeat']==repeat:
                if not eligible:entry['skip_reason']='No fixed candidate available; primary failures retained';continue
                cfg=read(entry['config']);cfg.update(task_ids=eligible,starting_kernel_root=str(pinned));write(entry['config'],cfg)
    fixed=stage('fixed_optimization')
    review('development_review',{'generation':generation,'fixed_optimization':fixed,'transfer_tasks':plan['transfer_tasks'],'transfer_starts_new_private_empty_stores':True,'full_run_allowed':False})
    transfer=stage('transfer');phase('small_ablation_complete_awaiting_analysis',reports=str(b/'transfer_reports.json'),full_run_allowed=False)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        locator=ROOT/'runs/active_memory_v5_ablation.json'
        if locator.exists():
            current=read(locator)
            if current.get('driver_pid')==os.getpid():write(Path(current['batch'])/'phase.json',{'phase':'requires_inspection','utc':utc(),'error':f'{type(exc).__name__}: {exc}'})
        raise
