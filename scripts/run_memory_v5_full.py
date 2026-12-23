"""Frozen full400 with duplicate guards, durable controllers and observed-cost stop."""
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
import threading
import time

from kernelbench_runner.config import (
    COMMON_START_OPTIMIZER_ADOPTION, PROTECTED_OPTIMIZER_ADOPTION, RunnerConfig,
)
from scripts.memory_v5_cost_ledger import ledger
from scripts.supervise_semantic_validation import alive, read, write, utc
from scripts.wait_for_idle_gpu import sample, next_streak

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_input(batch):
    plan = read(batch / 'plan.json')
    staged = plan['version'] == 'memory-v5-accumulative-staged-v2'
    if staged:
        validate_staged_plan(batch, plan)
    elif plan['version'] != 'memory-v5-full-source-feedback-v1' or len(plan['runs']) != 4:
        raise ValueError('Invalid full experiment plan')
    expected_problems = ({row['task_id']:row['source_sha256']
                          for row in read(Path(plan['split']))['task_manifest']} if staged else {})
    sources = {}
    for folder in ('kernel_memory', 'kernelbench_runner', 'triton_kernel_agent',
                   'kernel_perf_agent', 'utils', 'Fuser', 'scripts'):
        for p in (ROOT / folder).rglob('*'):
            if p.is_file() and p.suffix in ('.py', '.jinja', '.j2', '.jinja2', '.txt', '.md', '.json', '.yaml', '.yml', '.cu', '.cpp', '.h') and '__pycache__' not in p.parts:
                sources[str(p.relative_to(ROOT))] = sha(p)
    problems = {}
    for entry in plan['runs']:
        cp = Path(entry['config'])
        if sha(cp) != entry['sha256']:
            raise ValueError('Config changed')
        c = RunnerConfig.from_json(cp)
        c.validate()
        if c.task_ids != (plan['task_order'] if staged else list(range(1, 101))) or c.resume_prefix_dir or c.starting_kernel_root or c.memory_snapshot_dir or c.memory_namespace_id:
            raise ValueError('Nonfresh/full configuration')
        if c.common_start_reuse_path:
            archive = str(Path(c.common_start_reuse_path).resolve())
            if plan.get('specification_sha256', {}).get(archive) != c.common_start_reuse_sha256:
                raise ValueError('Archived starts are not bound by the frozen staged plan')
        if c.campaign_stop_file != str(batch / 'stop_after_task.json'):
            raise ValueError('Missing shared task-boundary stop')
        from kernelbench_runner.runner import _l1_task_map
        for task, p in _l1_task_map(Path(c.kernelbench_path)).items():
            if task in c.task_ids:
                if staged and sha(p) != expected_problems[task]:
                    raise ValueError('Problem differs from frozen split metadata')
                problems[str(p.resolve())] = sha(p)
    if len(problems) != 100:
        raise ValueError('Need exact100 problem sources')
    revalidation = {}
    if (batch/'INFRASTRUCTURE_REVALIDATION_EXECUTION.json').exists():
        from kernelbench_runner.resume_prefix import effective_campaign_config
        revalidation[str(batch/'INFRASTRUCTURE_REVALIDATION_EXECUTION.json')] = sha(batch/'INFRASTRUCTURE_REVALIDATION_EXECUTION.json')
        for entry in plan['runs']:
            path = effective_campaign_config(batch, entry)
            revalidation[str(path)] = sha(path)
    token_amendment = batch/'PRIMARY_TOKEN_BUDGET_AMENDMENT.json'
    if token_amendment.exists():
        primary_token_limit(batch, plan['required_observed_token_stop'])
    gpu_amendment = batch/'FOUR_GPU_STAGE_AMENDMENT.json'
    if gpu_amendment.exists():
        from kernelbench_runner.resume_prefix import four_gpu_stage_schedule
        four_gpu_stage_schedule(batch)
    return {'specifications': plan.get('specification_sha256', {}), 'plan_sha256': sha(batch / 'plan.json'), 'sources': sources,
            **({'infrastructure_revalidation': revalidation} if revalidation else {}),
            **({'primary_token_budget_amendment': {str(token_amendment): sha(token_amendment)}}
               if token_amendment.exists() else {}),
            **({'four_gpu_stage_amendment': {str(gpu_amendment): sha(gpu_amendment)}} if gpu_amendment.exists() else {}),
            'problems': problems, 'config_sha256': {e['config']: e['sha256'] for e in plan['runs']}}



def validate_staged_plan(batch, plan):
    """Validate the exact outcomes, blocked task order and optimizer treatment."""
    adoption = plan.get('memory_verified_adoption_protocol')
    paired = adoption == COMMON_START_OPTIMIZER_ADOPTION
    if (plan['planned_outcomes'] != 400 or plan['seeds'] != [241110,241111]
            or len(plan['runs']) != (2 if paired else 4)
            or len(plan['task_order']) != 100 or set(plan['task_order']) != set(range(1,101))
            or plan['required_observed_token_stop'] != (None if paired else 60000000)
            or plan['wall_s'] != 360*3600):
        raise ValueError('Staged primary allocation/budget changed')
    for path, expected in plan['specification_sha256'].items():
        if sha(path) != expected:
            raise ValueError('Staged scientific specification changed: ' + path)
    split = read(Path(plan['split']))
    if split['task_order'] != plan['task_order']:
        raise ValueError('Primary task order differs from original frozen split')
    ends = [block['task_ids'][-1] for block in split['blocks'] if block['role']=='held_out']
    if [stage['pause_after_task_id'] for stage in plan['stages']] != ends:
        raise ValueError('Stage boundaries differ from F/H schedule')
    if [stage['tasks_per_trajectory'] for stage in plan['stages']] != [25,50,75,100]:
        raise ValueError('Stage counts changed')
    allowed = {'experiment_name','random_seed','memory_retrieval_seed','generation_pair_id',
        'memory_mode','memory_dir','response_cache_dir','memory_distillation_protocol',
        'memory_semantic_selection_protocol','memory_semantic_pool_protocol',
        'memory_source_context_protocol','memory_proposal_evidence_protocol','memory_hypothesis_delivery'}
    protected = adoption in (PROTECTED_OPTIMIZER_ADOPTION, COMMON_START_OPTIMIZER_ADOPTION)
    from kernel_memory.source_context import VERSION as COMPLETE_CONTEXT, PROTOCOLS
    source_context = plan.get('primary_memory_source_context_protocol', COMPLETE_CONTEXT)
    if source_context not in PROTOCOLS:
        raise ValueError('Unknown staged primary source context')
    if protected:
        allowed.add('gpu_id')
    if paired:
        allowed.add('common_start_aux_gpu_id')
    common = None; conditions=set(); caches=set(); gpu=set()
    seed_gpus = {}
    auxiliary_gpus = set()
    for entry in plan['runs']:
        c = read(entry['config']); cfg = RunnerConfig.from_json(Path(entry['config'])); cfg.validate()
        if (cfg.experiment_name != entry['name'] or cfg.gpu_id != entry['gpu_id']
                or cfg.resolved_output_root() != batch / 'experiments'
                or Path(cfg.response_cache_dir) != batch / 'response_cache' / entry['name']
                or Path(cfg.generation_pair_cache_dir) != batch / 'common_draws'):
            raise ValueError('Trajectory addressing/GPU changed')
        conditions.add((entry['seed'],entry['arm'])); gpu.add(cfg.gpu_id)
        if paired:
            if cfg.common_start_aux_gpu_id is None or cfg.common_start_aux_gpu_id in auxiliary_gpus:
                raise ValueError('Each paired seed must own a distinct auxiliary search card')
            auxiliary_gpus.add(cfg.common_start_aux_gpu_id)
        if seed_gpus.setdefault(entry['seed'], cfg.gpu_id) != cfg.gpu_id:
            raise ValueError('Paired arms need the same physical GPU')
        if protected and cfg.memory_verified_adoption_protocol != adoption:
            raise ValueError('Protected optimizer protocol differs between arms')
        if cfg.random_seed != entry['seed'] or cfg.memory_retrieval_seed != entry['seed']:
            raise ValueError('Trajectory seed changed')
        if ((cfg.candidate_count, cfg.search_budget, cfg.optimization_rounds) != (3, 2 if paired else 1, 2)
                or cfg.common_start_extra_rounds != plan.get('common_start_extra_rounds', 1)
                or cfg.common_start_feedback_protocol != plan.get('common_start_feedback_protocol', 'off')
                or not cfg.optimize or not cfg.fair_comparison):
            raise ValueError('Unequal optimizer/candidate budget')
        expected_folds=[b['task_ids'] for b in split['blocks'] if b['role']=='prequential']
        expected_h=[t for b in split['blocks'] if b['role']=='held_out' for t in b['task_ids']]
        if (cfg.memory_folds != expected_folds or cfg.memory_held_out_ids != expected_h
                or cfg.pause_after_task_id != ends[0] or cfg.resume_in_place
                or cfg.memory_initial_source_protocol != 'off' or cfg.memory_source_candidate_protocol != 'off'
                or cfg.memory_generation_anchor_protocol != 'off'):
            raise ValueError('Blocked/advisory-only protocol changed')
        on = entry['arm'] in ('memory_on', 'paired')
        expected=('continual','mechanism-facts-v1','semantic-applicability-v5','final-and-change-v1',source_context,'parent-relative-v1',True) if on else ('off','off','off','score-prefix-v1','off','off',False)
        actual=tuple(c[k] for k in ('memory_mode','memory_distillation_protocol','memory_semantic_selection_protocol','memory_semantic_pool_protocol','memory_source_context_protocol','memory_proposal_evidence_protocol','memory_hypothesis_delivery'))
        if actual != expected:
            raise ValueError('Automatic-memory treatment changed')
        if cfg.generation_pair_id != f'primary_seed_{entry["seed"]}' or cfg.response_cache_dir in caches:
            raise ValueError('Invalid paired/private cache scope')
        caches.add(cfg.response_cache_dir)
        budget={k:v for k,v in c.items() if k not in allowed}
        if common is None:common=budget
        if budget != common:raise ValueError('Common primary settings differ')
    arms = ('paired',) if paired else ('memory_on', 'memory_off')
    if paired:
        device_ids = gpu | auxiliary_gpus
        uuids = plan['gpu_uuid_by_index']
        if (len(device_ids) != 4 or set(uuids) != set(map(str, device_ids))
                or len(set(uuids.values())) != 4):
            raise ValueError('Common-start seed lanes must bind four distinct physical GPUs')
    if (conditions != {(seed, arm) for seed in plan['seeds'] for arm in arms}
            or (len(gpu) != 1 and not protected)):
        raise ValueError('Missing trajectory or invalid paired GPU assignment')
    if any(sorted(stage['run_order'])!=sorted(e['name'] for e in plan['runs']) for stage in plan['stages']):
        raise ValueError('Stage must visit every original trajectory exactly once')


def primary_token_limit(batch, historical_limit):
    path = batch/'PRIMARY_TOKEN_BUDGET_AMENDMENT.json'
    if not path.exists():
        return historical_limit
    amendment = read(path)
    if (amendment.get('classification') != 'primary_token_ceiling_removed_user_authorized'
            or amendment.get('original_primary_observed_token_limit') != historical_limit
            or amendment.get('effective_primary_observed_token_limit') is not None
            or amendment.get('primary_unique_outcomes_limit') != 400
            or amendment.get('original_plan_sha256') != sha(batch/'plan.json')
            or amendment.get('original_launch_sha256') != sha(batch/'driver_launch.json')
            or amendment.get('original_wall_s') != 360*3600
            or amendment.get('wall_extension_authorized') is not False
            or amendment.get('controls_observed_token_limit') != 20000000
            or amendment.get('cumulative_usage_preserved') is not True):
        raise ValueError('Unbound primary token budget amendment')
    return None


def enforce_observed_budget(batch, limit):
    # Include all flat recovery attempts; ledger deduplicates copied call IDs.
    roots = {p.parent for base in ('experiments', 'attempts')
             for p in (batch / base).rglob('llm_request_events.jsonl')}
    report = ledger(sorted(roots))
    used = report['observed_usage'].get('total_tokens', 0)
    effective_limit = primary_token_limit(batch, limit)
    report['primary_token_budget_policy'] = {
        'historical_limit': limit, 'effective_limit': effective_limit,
        'token_auto_stop_enabled': effective_limit is not None,
        'unique_primary_outcomes_limit': 400}
    write(batch / 'observed_cost_live.json', report)
    if effective_limit is not None and used >= effective_limit:
        write(batch / 'stop_after_task.json', {'utc': utc(), 'reason': 'observed_token_budget',
            'observed_tokens': used, 'limit': limit, 'scope': 'in-flight tasks may overshoot; billing can exceed observed usage'})
        write(batch / 'campaign_hold.json', {'automatic_restart_allowed': False, 'reason': 'observed_token_budget'})
        return True
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--prepare-review', action='store_true')
    p.add_argument('--resume-campaign', action='store_true')
    p.add_argument('--through-stage', type=int, choices=range(1, 5))
    args = p.parse_args(); batch = args.batch.resolve()
    payload = freeze_input(batch)
    if args.prepare_review:
        write(batch / 'full_review_input.json', payload)
        print(sha(batch / 'full_review_input.json')); return
    plan = read(batch / 'plan.json')
    staged = plan['version'] == 'memory-v5-accumulative-staged-v2'
    common_start = plan.get('memory_verified_adoption_protocol') == COMMON_START_OPTIMIZER_ADOPTION
    if args.through_stage is not None and not staged:
        raise ValueError('--through-stage requires a staged primary plan')
    through_stage = args.through_stage or 4
    amendment = None
    if staged and through_stage > plan.get('authorized_through_stage', 4):
        from kernelbench_runner.resume_prefix import four_gpu_stage_schedule
        amendment = four_gpu_stage_schedule(batch)
        if (amendment is None or not args.resume_campaign or through_stage > amendment['authorized_through_stage']
                or read(batch/'stage1_completed.json')['unique_primary_outcomes'] != 100):
            raise ValueError('Requested stage lacks an admitted continuation from F1/H1')
    if staged and not plan.get('launch_allowed'):
        raise RuntimeError('Staged primary budget/launch not approved; preparation only')
    locks = []
    for path in (ROOT / 'runs/memory_v5_active_driver.lock', batch / 'driver.lock'):
        handle = path.open('a'); fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB); locks.append(handle)
    reviewed_common_start_resume = False
    if (batch/'driver_launch.json').exists():
        if not args.resume_campaign or plan['version']!='memory-v5-accumulative-staged-v2':
            raise RuntimeError('Existing launch: inspect live handles; never duplicate')
        if alive(read(batch/'driver_launch.json')['driver_pid']):
            raise RuntimeError('Original driver still live; no duplicate controller')
        from kernelbench_runner.resume_prefix import validate_operational_runtime
        if common_start:
            previous = read(batch / 'full_review_input.json')
            if dict(payload, sources=previous['sources']) != previous:
                raise RuntimeError('Common-start continuation must use the frozen scientific inputs')
            validate_operational_runtime(previous['sources'], payload['sources'], batch)
            reviewed_common_start_resume = True
        else:
            previous = read(batch / 'recovery_01/original_full_review_input.json')
            validate_operational_runtime(previous['sources'], payload['sources'], batch)
    elif args.resume_campaign:
        raise RuntimeError('Continuation requires original campaign launch evidence')
    review = read(batch / 'full_review.json')
    if (not review.get('passed') or review['input_sha256'] != sha(batch / 'full_review_input.json')
            or (not reviewed_common_start_resume and payload != read(batch / 'full_review_input.json'))):
        raise RuntimeError('Missing or stale actual full review')
    if plan['version'] == 'memory-v5-accumulative-staged-v2':
        if not review.get('scientific_review_completed') or not review.get('main_budget_authorized'):
            raise RuntimeError('Staged primary scientific/budget review is still pending')
        from dotenv import load_dotenv
        load_dotenv(ROOT.parent / 'KernelAgent-memory-v5' / '.env')
        for entry in plan['runs']:
            key_env=read(entry['config'])['api_key_env']
            if not os.environ.get(key_env):raise RuntimeError('Missing credential environment: '+key_env)
        # Establish durable OS descriptors before any detached orchestration.
        durable=(batch/'orchestration.log').open('a',buffering=1)
        os.dup2(durable.fileno(),1);os.dup2(durable.fileno(),2)
    locator = ROOT / 'runs/active_memory_v5_ablation.json'
    if locator.exists() and alive(read(locator).get('driver_pid', 0)):
        raise RuntimeError('Active campaign still live')
    plan = read(batch / 'plan.json')
    for e in plan['runs']:
        from kernelbench_runner.resume_prefix import effective_campaign_config
        c = read(effective_campaign_config(batch, e))
        if not args.resume_campaign and ((Path(c['output_root']) / e['name']).exists() or Path(c['response_cache_dir']).exists()):
            raise RuntimeError('Existing run/cache: refusing seeded or duplicate launch')
        if args.resume_campaign:
            run=Path(c['output_root'])/e['name']
            if run.exists():
                with (run.parent/('.'+e['name']+'.runner.lock')).open('a') as trajectory_lock:
                    try:fcntl.flock(trajectory_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError as exc:raise RuntimeError('Existing trajectory still has a live runner') from exc
            elif Path(c['response_cache_dir']).exists() and not c.get('infrastructure_revalidation_manifest'):
                raise RuntimeError('Uncommitted cached trajectory cannot be silently restarted')
    recovery_name = ('07' if (batch/'OPERATIONAL_RECOVERY_07.json').exists() else
                     '06' if (batch/'OPERATIONAL_RECOVERY_06.json').exists() else
                     '05' if (batch/'OPERATIONAL_RECOVERY_05.json').exists() else
                     '04' if (batch/'OPERATIONAL_RECOVERY_04.json').exists() else
                     '03' if (batch/'OPERATIONAL_RECOVERY_03.json').exists() else
                     '02' if (batch/'OPERATIONAL_RECOVERY_02.json').exists() else '01')
    for relative, expected in payload['sources'].items():
        target = batch / ('frozen_source_operational_' + recovery_name if args.resume_campaign else 'frozen_source') / relative
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / relative, target)
        if sha(target) != expected: raise RuntimeError('Snapshot changed')
    if args.resume_campaign:
        with (batch/'driver_continuations.jsonl').open('a') as log:
            log.write(json.dumps({'utc':utc(),'driver_pid':os.getpid(),
                'original_first_launch_unix':read(batch/'driver_launch.json')['first_launch_unix'],
                'operational_review':str(batch/('OPERATIONAL_RECOVERY_' + recovery_name + '.json'))})+'\n')
    else:
        write(batch / 'driver_launch.json', {'utc': utc(), 'driver_pid': os.getpid(), 'first_launch_unix': time.time()})
    write(locator, {'batch': str(batch), 'driver_pid': os.getpid(), 'scheduler_kind': 'unified_full400'})
    mutex = threading.Lock(); progress = (read(batch/'progress.json') if args.resume_campaign else {}); finished = threading.Event()

    def state(name, **fields):
        with mutex:
            progress[name] = fields; write(batch / 'progress.json', progress)

    def guard():
        failures = 0
        while not finished.is_set():
            try:
                if enforce_observed_budget(batch, plan['required_observed_token_stop']): return
                if plan.get('wall_s') and time.time()-read(batch/'driver_launch.json')['first_launch_unix'] >= plan['wall_s']:
                    write(batch/'stop_after_task.json',{'reason':'original_campaign_wall_bound','utc':utc()})
                    return
                failures = 0
            except Exception as exc:
                failures += 1
                write(batch / 'cost_guard_error.json', {'utc': utc(), 'consecutive_failures': failures, 'error': str(exc)})
                # A partial concurrent log write is not terminal. Persistent
                # accounting failure must not allow unbounded blind spending.
                if failures >= 3:
                    write(batch / 'stop_after_task.json', {'reason': 'cost_guard_error', 'error': str(exc)})
                    write(batch / 'campaign_hold.json', {'automatic_restart_allowed': False, 'reason': 'cost_guard_error'})
                    return
            finished.wait(60)

    def staged_lane(gpu_ids):
        try:
            for gpu in gpu_ids:
                gpu_state=sample(gpu)
                if amendment and gpu_state.uuid != amendment['gpu_uuid_by_index'][str(gpu)]:
                    raise RuntimeError(f'GPU {gpu} identity changed before stage continuation')
                if common_start and gpu_state.uuid != plan['gpu_uuid_by_index'][str(gpu)]:
                    raise RuntimeError(f'GPU {gpu} identity changed before common-start execution')
                available = next_streak(0,gpu_state,512)==1
                write(batch/(f'gpu_{gpu}_continuation_preflight.json' if args.resume_campaign else f'gpu_{gpu}_preflight.json'),{'utc':utc(),'memory_mib':gpu_state.memory_mib,
                    'utilization':gpu_state.utilization,'compute_pids':list(gpu_state.compute_pids),
                    'waiting_for_assigned_gpu':bool(amendment and not available)})
                if not available and amendment is None and not common_start:
                    raise RuntimeError(f'GPU {gpu} admission busy before first outcome')
            by_name={entry['name']:entry for entry in plan['runs']}
            for stage_index,stage in enumerate(plan['stages'][:through_stage]):
                state('staged_primary',phase='running',stage=stage_index+1)
                use_four = amendment is not None and stage_index >= 1
                stage_gpus = (amendment['search_gpu_by_trajectory'] if use_four else
                              {name:entry['gpu_id'] for name,entry in by_name.items()})
                def run_group(names):
                    checkpoint_records=[]
                    try:
                        for name in names:
                            if (batch/'stop_after_task.json').exists():
                                raise RuntimeError('Stage stopped at a trajectory boundary')
                            if freeze_input(batch)!=payload:raise RuntimeError('Frozen primary inputs changed')
                            entry=by_name[name]
                            from kernelbench_runner.resume_prefix import effective_campaign_config
                            cp=effective_campaign_config(batch, entry);original=read(cp)
                            run=Path(original['output_root'])/name
                            current_rows=[]
                            if (run/'task_results.jsonl').exists():
                                current_rows=[json.loads(l) for l in (run/'task_results.jsonl').read_text().splitlines() if l.strip()]
                                if [r['task_id'] for r in current_rows]!=plan['task_order'][:len(current_rows)]:
                                    raise RuntimeError('Existing trajectory is not an intact outcome prefix')
                            expected=plan['task_order'][:stage['tasks_per_trajectory']]
                            if len(current_rows)>=len(expected):
                                if not args.resume_campaign:raise RuntimeError('Unexpected existing stage outcomes')
                                from kernelbench_runner.resume_prefix import restore_blocked_checkpoint
                                if len(current_rows)<100:
                                    cfg=RunnerConfig.from_json(run/'resume_config.json')
                                    from kernelbench_runner.runner import _l1_task_map,select_tasks
                                    restore_blocked_checkpoint(cfg,run,select_tasks(_l1_task_map(cfg.resolved_kernelbench_root()),cfg,False))
                                checkpoint_records.append({'name':name,'completed_task_ids':expected,
                                    'results_sha256':hashlib.sha256(b''.join((run/'task_results.jsonl').read_bytes().splitlines(keepends=True)[:len(expected)])).hexdigest(),
                                    'reused_completed_stage':True})
                                state(name,phase='paused' if len(current_rows)<100 else 'completed_pending_audit',stage=stage_index+1,outcomes=len(current_rows))
                                continue
                            previous_count=plan['stages'][stage_index-1]['tasks_per_trajectory'] if stage_index else 0
                            if len(current_rows)!=previous_count and not (args.resume_campaign
                                    and previous_count < len(current_rows) < len(expected)):
                                raise RuntimeError('Partial block cannot be replayed to reconstruct state')
                            if stage_index or (args.resume_campaign and current_rows):
                                continuation=read(run/'resume_config.json')
                                continuation['pause_after_task_id']=stage['pause_after_task_id'] if stage_index<3 else None
                                if use_four:
                                    continuation['gpu_id']=stage_gpus[name]
                                directory=batch/'continuation_configs';directory.mkdir(exist_ok=True)
                                cp=directory/f'stage{stage_index+1}_{name}.json'
                                write(cp,continuation)
                            with (batch/(name+'.log')).open('a') as log:
                                child_env = None
                                if use_four or common_start:
                                    from kernelbench_runner.campaign_budget import WAIT_FOR_ASSIGNED_GPU_ENV
                                    child_env = dict(os.environ, **{WAIT_FOR_ASSIGNED_GPU_ENV: '1'})
                                    if use_four:
                                        from kernelbench_runner.paired_generation_cache import CONCURRENT_ENV
                                        child_env[CONCURRENT_ENV] = '1'
                                proc=subprocess.Popen([sys.executable,'-u','scripts/monitor_l1_run.py','--config',str(cp)],
                                    cwd=ROOT,env=child_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                                state(name,phase='running',stage=stage_index+1,monitor_pid=proc.pid,config=str(cp))
                                code=proc.wait()
                            if code:raise RuntimeError(f'{name} stage{stage_index+1} requires inspection')
                            rows=[json.loads(line) for line in (run/'task_results.jsonl').read_text().splitlines() if line.strip()]
                            expected=plan['task_order'][:stage['tasks_per_trajectory']]
                            if [row['task_id'] for row in rows]!=expected:
                                raise RuntimeError('Missing/duplicate/non-prefix primary outcome')
                            if stage_index<3:
                                from kernelbench_runner.resume_prefix import planned_pause
                                if not planned_pause(run,read(cp),rows):raise RuntimeError('Missing clean stage checkpoint')
                            checkpoint_records.append({'name':name,'completed_task_ids':expected,
                                'results_sha256':sha(run/'task_results.jsonl')})
                            state(name,phase='paused' if stage_index<3 else 'completed_pending_audit',stage=stage_index+1,outcomes=len(rows))
                    except Exception as exc:
                        with mutex:
                            if not (batch/'stop_after_task.json').exists():
                                write(batch/'stop_after_task.json',{'utc':utc(),'reason':str(exc)})
                        raise
                    return checkpoint_records

                groups = [[name for name in stage['run_order'] if stage_gpus[name] == gpu]
                          for gpu in sorted(set(stage_gpus.values()))]
                if len(groups) == 1:
                    checkpoint_records = run_group(groups[0])
                else:
                    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
                        checkpoint_records = [record for group in pool.map(run_group, groups) for record in group]
                # Operational checks only: no efficacy peeking, noise-max gate,
                # task redraw or requirement for a positive first-fold effect.
                stage_complete=batch/f'stage{stage_index+1}_completed.json'
                if not (amendment and stage_complete.exists()):
                    outcomes_per_row = 2 if common_start else 1
                    write(stage_complete,{'utc':utc(),
                        'unique_primary_outcomes':outcomes_per_row * sum(
                            len(record['completed_task_ids']) for record in checkpoint_records),
                        'trajectories':checkpoint_records,
                        'efficacy_decision':'not_tested_at_interim','benefit_proven':False})
                if amendment and not (batch/f'stage{stage_index+1}_paired_timings.json').exists():
                    from scripts.measure_memory_pair import retime_primary_stage
                    state('staged_primary',phase='paired_retiming',stage=stage_index+1)
                    retime_primary_stage(batch,stage_index+1,plan,amendment)
                from scripts.analyze_memory_v5_online import review_primary_stage
                signal,analysis=review_primary_stage(batch,stage_index+1)
                marker = '_paired' if amendment is not None and stage_index == 0 else ''
                write(batch/f'stage{stage_index+1}{marker}_analysis.json',analysis)
                write(batch/f'stage{stage_index+1}{marker}_signal_review.json',signal)
                if signal['decision']=='hold_for_diagnosis' and stage_index<3:
                    write(batch/'stop_after_task.json',{'utc':utc(),'reason':'stage_adverse_signal',
                        'stage':stage_index+1,'signal_review':signal})
                    state('staged_primary',phase='paused_for_signal_diagnosis',stage=stage_index+1)
                    return False
                if enforce_observed_budget(batch,plan['required_observed_token_stop']):return False
            return True
        except Exception as exc:
            if not (batch/'stop_after_task.json').exists():
                write(batch/'stop_after_task.json',{'utc':utc(),'reason':str(exc)})
            state('staged_primary',phase='requires_inspection',error=str(exc));return False

    def lane(gpu):
        admitted = False
        for e in sorted((r for r in plan['runs'] if r['gpu_id'] == gpu), key=lambda r:r['position']):
            try:
                if (batch / 'stop_after_task.json').exists():
                    state(e['name'], phase='held'); return False
                if freeze_input(batch) != payload: raise RuntimeError('Frozen source/config/problem changed')
                if not admitted:
                    gpu_state = sample(gpu)
                    write(batch / f'gpu_{gpu}_preflight.json', {
                        'utc': utc(), 'memory_mib': gpu_state.memory_mib,
                        'utilization': gpu_state.utilization,
                        'compute_pids': list(gpu_state.compute_pids)})
                    if next_streak(0, gpu_state, 512) != 1:
                        raise RuntimeError('Initial GPU admission busy; hold without polling or substitution')
                    admitted = True
                with (batch / (e['name'] + '.log')).open('a') as log:
                    proc = subprocess.Popen([sys.executable, '-u', 'scripts/monitor_l1_run.py',
                        '--config', e['config']], cwd=ROOT, stdout=log,
                        stderr=subprocess.STDOUT, start_new_session=True)
                    state(e['name'], phase='running', monitor_pid=proc.pid, gpu_id=gpu)
                    code = proc.wait()
                if code: raise RuntimeError('Arm requires inspection; no ordinary-failure resampling')
                effective = Path(e['config']); c = read(effective)
                run = Path(c['output_root']) / c['experiment_name']
                rows = [json.loads(l) for l in (run / 'task_results.jsonl').read_text().splitlines() if l.strip()]
                if [r['task_id'] for r in rows] != list(range(1,101)): raise RuntimeError('Incomplete/duplicate task coverage')
                state(e['name'], phase='completed_pending_audit', config=str(effective), outcomes=len(rows))
            except Exception as exc:
                write(batch / 'stop_after_task.json', {'utc': utc(), 'reason': str(exc)})
                state(e['name'], phase='requires_inspection', error=str(exc)); return False
        return True

    if args.resume_campaign:state('staged_primary',phase='continuing_after_operational_repair')
    phase = f'running_through_stage{through_stage}' if staged and through_stage < 4 else 'full_running'
    write(batch / 'phase.json', {'utc': utc(), 'phase': phase, 'benefit_proven': False})
    watcher = threading.Thread(target=guard, daemon=True); watcher.start()
    try:
        gpu_ids = (sorted(amendment['search_gpu_by_trajectory'].values()) if amendment else
                   sorted({entry['gpu_id'] for entry in plan['runs']}))
        if common_start:
            gpu_ids = sorted(map(int, plan['gpu_uuid_by_index']))
        if staged:
            outcomes = [staged_lane(gpu_ids)]
        else:
            with ThreadPoolExecutor(max_workers=len(gpu_ids)) as pool:
                futures = [pool.submit(lane, gpu) for gpu in gpu_ids]
                outcomes = [f.result() for f in futures]
    finally:
        finished.set(); watcher.join()
    enforce_observed_budget(batch, plan['required_observed_token_stop'])
    if freeze_input(batch) != payload:
        outcomes = [False, False]
    phase = ('completed_awaiting_audit' if through_stage == 4 else f'paused_after_stage{through_stage}')
    write(batch / 'phase.json', {'utc': utc(), 'phase': phase if all(outcomes) else 'requires_inspection',
        'benefit_proven': False, 'lane_complete': outcomes})


if __name__ == '__main__':
    main()
