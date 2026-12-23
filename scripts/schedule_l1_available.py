"""Whole-arm scheduling for a fresh prepared 2x2 batch; never resumes started arms."""
import os,sys,json,time,subprocess,concurrent.futures,datetime
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from scripts.wait_for_idle_gpu import sample,next_streak,wait_for_idle
from scripts.experiment_hold import assert_launch_allowed
import argparse
parser=argparse.ArgumentParser(description='Assign queued whole arms to available GPUs; one sustained idle window after NCU.')
parser.add_argument('--batch',required=True,type=Path)
parser.add_argument('--gpu-pool',default='3,0,1,2')
parser.add_argument('--external-reservation',action='append',default=[],help='PID:GPU reservation; avoid this GPU while the named runner lives')
args=parser.parse_args()
assert_launch_allowed(root,args.batch)
gpus=[int(g) for g in args.gpu_pool.split(',')]
if not gpus or len(set(gpus))!=len(gpus) or any(g not in range(4) for g in gpus):
 parser.error('GPU pool must contain distinct IDs from 0 to 3')
reservations=[tuple(map(int,r.split(':'))) for r in args.external_reservation]
if any(pid <= 0 or gpu not in range(4) for pid,gpu in reservations):parser.error('Invalid external reservation')
def externally_reserved(gpu):
 for pid,g in reservations:
  try:
   if g==gpu and Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[0]!='Z':return True
  except OSError:pass
 return False
b=args.batch.resolve();py=sys.executable
plan=json.loads((b/'plan.json').read_text());pending=list(plan['runs']);active={};streak={g:0 for g in gpus};pool=concurrent.futures.ThreadPoolExecutor(max_workers=4)
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def event(data):
 with (b/'scheduler_events.jsonl').open('a') as f:f.write(json.dumps({'utc':stamp(),**data})+'\n')
 print(data,flush=True)
def run_arm(r,g):
 name=r['name'];env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g))
 with (b/f'{name}_preflight.log').open('a') as log:
  subprocess.run(['ncu','--set','basic','--target-processes','all',py,str(b/'ncu_probe.py')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 text=(b/f'{name}_preflight.log').read_text()
 if 'ERR_' in text or 'No kernels were profiled' in text:raise RuntimeError('NCU preflight failed')
 wait_for_idle(g,86400,confirmations=4)
 event({'event':'arm_started','arm':name,'gpu':g})
 with (b/f'{name}.log').open('a') as log:
  subprocess.run([py,'-u','-m','scripts.run_resilient_l1_arm','--config',r['config'],'--state-dir',str(b/'controllers'/name),'--campaign-root',str(b)],cwd=root,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,check=True)
 effective=json.loads((b/'controllers'/name/'effective_config.json').read_text())
 r['config']=effective['config']
 (b/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
 if r['memory_mode']=='continual':
  current_config=json.loads(Path(r['config']).read_text())
  with (b/f'{name}_memory_report.log').open('w') as log:subprocess.run([py,'-m','kernelbench_runner.memory_cli','report','--store',current_config['memory_dir'],'--output',str(b/f'{name}_memory_report.json')],cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
 event({'event':'arm_finished','arm':name,'gpu':g})
try:
 while pending or active:
  for g,(r,future) in list(active.items()):
   if future.done():future.result();del active[g];streak[g]=0
  for g in streak:
   if g in active or not pending:continue
   if externally_reserved(g):
    streak[g]=0;event({'event':'gpu_reserved_by_existing_runner','gpu':g});continue
   try:s=sample(g);streak[g]=next_streak(streak[g],s,512);event({'event':'gpu_sample','gpu':g,'quiet_samples':streak[g],'memory_mib':s.memory_mib,'utilization':s.utilization,'compute_pids':s.compute_pids})
   except Exception as e:streak[g]=0;event({'event':'gpu_query_failed','gpu':g,'error':str(e)});continue
   # Scheduling only checks immediate availability. The worker performs the
   # single four-sample quiet window after its NCU preflight.
   if streak[g]<1:continue
   r=pending.pop(0);config=Path(r['config']);c=json.loads(config.read_text());assert not (b/'experiments'/r['name']).exists();old=c['gpu_id'];c['gpu_id']=g;config.write_text(json.dumps(c,indent=2)+'\n');r['gpu_id']=g
   plan['execution']='dynamic-whole-arm-on-idle-gpu';(b/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');event({'event':'assigned','arm':r['name'],'previous_gpu':old,'gpu':g});active[g]=(r,pool.submit(run_arm,r,g));streak[g]=0
  if pending or active:time.sleep(60)
 coverage=[]
 for arm in plan['runs']:
  cfg=json.loads(Path(arm['config']).read_text());run=Path(cfg['output_root'])/cfg['experiment_name']
  records=[json.loads(line) for line in (run/'task_results.jsonl').read_text().splitlines() if line.strip()]
  coverage.append({'arm':arm['name'],'effective_config':arm['config'],'run':str(run),'task_ids':[row['task_id'] for row in records]})
 (b/'coverage.json').write_text(json.dumps({'runs':coverage},indent=2)+'\n')
 (b/'exit_code').write_text('0\n');event({'event':'complete'})
except BaseException as exc:
 event({'event':'scheduler_failed','error':repr(exc)});(b/'exit_code').write_text('1\n');raise
finally:pool.shutdown(wait=True)
