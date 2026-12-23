"""Run preregistered exact-source factor sessions, retaining every outcome."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys

from scripts.supervise_semantic_validation import read,write,utc
from scripts.wait_for_idle_gpu import wait_for_idle

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(batch):
    lock=(batch/'driver.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    global_lock=(ROOT/'runs/task66_factors_gpu3.lock').open('a');fcntl.flock(global_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (batch/'launch.json').exists():raise RuntimeError('Existing launch: inspect, never duplicate')
    manifest=read(batch/'manifest.json');review=read(batch/'launch_review.json')
    if not review['passed'] or review['manifest_sha256']!=sha(batch/'manifest.json'):
        raise RuntimeError('Missing actual review')
    write(batch/'launch.json',{'utc':utc(),'driver_pid':os.getpid(),'gpu_id':manifest['gpu_id']})
    variants={row['name']:row for row in manifest['variants']};results=[]
    for entry in manifest['schedule']:
        for name,expected in manifest['runtime_sources'].items():
            if sha(ROOT/name)!=expected:raise RuntimeError('Measurement source changed: '+name)
        variant=variants[entry['variant']]
        for path,expected in [(manifest['parent'],manifest['parent_sha256']),
                              (variant['candidate'],variant['candidate_sha256']),
                              (manifest['problem'],manifest['problem_sha256'])]:
            if sha(path)!=expected:raise RuntimeError('Frozen source changed')
        write(batch/'phase.json',{'utc':utc(),'phase':'waiting_for_assigned_gpu','gpu_id':manifest['gpu_id'],**entry})
        wait_for_idle(manifest['gpu_id'],manifest.get('idle_timeout_s',86400),
                      confirmations=manifest.get('idle_confirmations',4))
        output=batch/'measurements'/entry['variant']/f'block_{entry["block"]:02d}.json'
        output.parent.mkdir(parents=True,exist_ok=True)
        if output.exists():raise RuntimeError('Existing result: no resampling')
        cmd=[sys.executable,'-u','-m','scripts.measure_memory_pair','--problem',manifest['problem'],
             '--parent',manifest['parent'],'--candidate',variant['candidate'],
             '--condition-sha256',manifest['condition_sha256'],'--seed',str(entry['seed']),
             '--evaluation-protocol','semantic-v3','--output',str(output)]
        if manifest.get('memory_dir'):
            cmd.extend(['--memory-dir',manifest['memory_dir']])
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(manifest['gpu_id']),KERNELAGENT_FAIR_COMPARISON='1')
        with output.with_suffix('.process.log').open('w') as log:
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(batch/'phase.json',{'utc':utc(),'phase':'measuring','child_pid':child.pid,**entry})
            try:code=child.wait(timeout=manifest.get('session_timeout_s',7200))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGTERM)
                try:code=child.wait(timeout=30)
                except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);code=child.wait()
        results.append(dict(entry,exit_code=code,output=str(output),output_exists=output.exists()))
        write(batch/'progress.json',{'utc':utc(),'completed':len(results),'planned':manifest['planned_sessions'],'results':results})
    write(batch/'phase.json',{'utc':utc(),'phase':'completed_awaiting_analysis',
                             'sessions':len(results),'errors':sum(row['exit_code']!=0 for row in results)})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--batch',type=Path,required=True)
    args=parser.parse_args();batch=args.batch.resolve()
    try:run(batch)
    except Exception as exc:
        write(batch/'phase.json',{'utc':utc(),'phase':'requires_inspection','error_type':type(exc).__name__})
        raise
