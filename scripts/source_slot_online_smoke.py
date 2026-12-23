"""One fresh private four-task trajectory, bounded functional validation only."""
import argparse,fcntl,json,os,shutil,subprocess,sys,time
from pathlib import Path
from kernelbench_runner.config import RunnerConfig
from kernelbench_runner.runner import _l1_task_map
from scripts.supervise_semantic_validation import read,write,utc
from scripts.run_memory_v5_full import sha,enforce_observed_budget

ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'runs/source_slot_fresh_online_20261103'
NAME='source_slot_online_r01'


def fingerprint():
    plan=read(B/'plan.json');config=B/'configs'/f'{NAME}.json';c=RunnerConfig.from_json(config);c.validate()
    if (c.task_ids!=[1,16,54,59] or c.random_seed!=140042 or c.gpu_id!=3
            or not c.optimize or c.optimization_rounds!=3 or c.candidate_count!=4 or c.search_budget!=5
            or c.memory_source_candidate_protocol!='source-slot-v1'
            or c.memory_semantic_selection_protocol!='semantic-applicability-v5'
            or c.memory_semantic_pool_protocol!='final-and-change-v1'
            or any((c.resume_prefix_dir,c.starting_kernel_root,c.memory_snapshot_dir,c.memory_namespace_id))):
        raise ValueError('Fresh protocol/task/budget configuration changed')
    sources={}
    for folder in ('kernel_memory','kernelbench_runner','triton_kernel_agent','kernel_perf_agent','utils','Fuser','scripts'):
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and p.suffix in ('.py','.j2','.jinja','.txt','.json','.yaml','.yml') and '__pycache__' not in p.parts:sources[str(p.relative_to(ROOT))]=sha(p)
    problems={str(p.resolve()):sha(p) for t,p in _l1_task_map(c.resolved_kernelbench_root()).items() if t in c.task_ids}
    assert len(problems)==4
    return {'config_sha256':sha(config),'plan_sha256':sha(B/'plan.json'),'sources':sources,'problems':problems}


def prepare():
    if B.exists():raise RuntimeError('Existing batch, no overwrite')
    cfg=read(ROOT/'runs/related_transfer_loop_structure_20261103/configs/related_r01_normal.json')
    cfg.update(experiment_name=NAME,task_ids=[1,16,54,59],random_seed=140042,memory_retrieval_seed=140042,gpu_id=3,
        output_root=str(B/'experiments'),response_cache_dir=str(B/'response_cache'/NAME),memory_namespace_id=None,
        memory_dir=str(B/'experiments'/NAME/'memory'),resume_prefix_dir=None,starting_kernel_root=None,
        memory_snapshot_dir=None,memory_snapshot_label=None,memory_semantic_selection_protocol='semantic-applicability-v5',
        memory_semantic_pool_protocol='final-and-change-v1',memory_source_candidate_protocol='source-slot-v1',
        campaign_stop_file=str(B/'stop_after_task.json'),transport_error_hold_file=str(B/'transport_hold.json'))
    (B/'configs').mkdir(parents=True,exist_ok=False);write(B/'configs'/f'{NAME}.json',cfg)
    (B/'PREREG.txt').write_text('''Functional fresh online trajectory, one seed140042, ascending[1,16,54,59], new empty own namespace/cache, no imports/starting kernels/recovery. Same qualified generation4/search5/O+3/semantic-v3 five checks/IEEE/explicit-state-v1/phase-v2 budgets. New source-slot-v1 and v5/final-and-change memory. GPU3. No control arm, significance or benefit claim; tasks previously exposed in development, no global unseen/holdout claim.
Question: Does actual manager/NVIDIA-worker source scheduling consume only first worker/round, preserve parent on failure/regression, pass measured source history to later normal optimization, qualify/ingest code under correct task, consolidate/retrieve own earlier memory, and pass strict source/model provenance audits? Four planned outcomes retained including ordinary task/candidate/selector failures. A useful source is not required; acceptance is based on target correctness/internal reference timing. No metadata retries, extra seeds or replacements to seek a pass.
1500000 observed-token task-boundary cap; in-flight/unreported billing may overshoot. First HTTP5xx shared transport hold blocks retries/subsequent requests; local guard requests task-boundary stop. No automatic controller recovery/restart in this functional run; technical exception/timeout requires actual process inspection. All input/config/source hashes frozen before launch. No automatic full release after completion/audit.
''')
    write(B/'plan.json',{'version':'source-slot-fresh-online-functional-v1','planned_outcomes':4,'tasks':[1,16,54,59],'seed':140042,'observed_token_stop':1500000,'full_release':False,'prereg_sha256':sha(B/'PREREG.txt')})
    f=fingerprint();write(B/'launch_review_input.json',f);write(B/'launch_review.json',{'passed':True,'input_sha256':sha(B/'launch_review_input.json'),'fresh_private_no_import':True,'functional_only':True,'utc':utc()})
    print(json.dumps({'prepared':str(B),'tasks':4,'observed_token_stop':1500000,'full_release':False}))


def run():
    from scripts.wait_for_idle_gpu import wait_for_idle
    from scripts.audit_memory_facts_run import audit
    from scripts.run_related_transfer_study import audit_on
    locks=[]
    for p in (ROOT/'runs/memory_v5_active_driver.lock',B/'driver.lock'):
        h=p.open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(h)
    if (B/'launch.json').exists():raise RuntimeError('Existing launch: no duplicate/restart')
    f=fingerprint();review=read(B/'launch_review.json');plan=read(B/'plan.json')
    assert review['passed'] and review['input_sha256']==sha(B/'launch_review_input.json') and f==read(B/'launch_review_input.json')
    assert plan['prereg_sha256']==sha(B/'PREREG.txt')
    c=RunnerConfig.from_json(B/'configs'/f'{NAME}.json');run_dir=B/'experiments'/NAME
    if run_dir.exists() or Path(c.response_cache_dir).exists():raise RuntimeError('Run/cache already exists; no seeding/duplicate')
    for rel,h in f['sources'].items():
        dest=B/'frozen_source'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest);assert sha(dest)==h
    write(B/'launch.json',{'driver_pid':os.getpid(),'utc':utc()});wait_for_idle(3,86400,confirmations=1)
    config=B/'configs'/f'{NAME}.json';write(B/'phase.json',{'phase':'running','utc':utc(),'full_release':False})
    with (B/'driver.log').open('w') as log:
        child=subprocess.Popen([sys.executable,'-u','scripts/monitor_l1_run.py','--config',str(config)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(B/'monitor.json',{'pid':child.pid,'utc':utc()})
        while child.poll() is None:
            enforce_observed_budget(B,plan['observed_token_stop'])
            if (B/'transport_hold.json').exists():
                write(B/'stop_after_task.json',{'reason':'transport_hold','utc':utc()})
                write(B/'campaign_hold.json',{'automatic_restart_allowed':False,'reason':'transport_hold'})
            time.sleep(60)
        rc=child.returncode
    enforce_observed_budget(B,plan['observed_token_stop'])
    if rc:
        write(B/'phase.json',{'phase':'requires_inspection','monitor_exit_code':rc,'automatic_restart':False,'full_release':False,'utc':utc()});return rc
    result=audit_on(read(config));write(B/'audit.json',result)
    write(B/'phase.json',{'phase':'completed_awaiting_actual_review' if result['passed'] else 'requires_inspection','audit_passed':result['passed'],'full_release':False,'utc':utc()})
    return 0 if result['passed'] else 2

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('prepare','run'));a=p.parse_args();prepare() if a.action=='prepare' else sys.exit(run())
