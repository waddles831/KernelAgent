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

from kernelbench_runner.config import RunnerConfig
from scripts.memory_v5_cost_ledger import ledger
from scripts.supervise_semantic_validation import alive, read, write, utc
from scripts.wait_for_idle_gpu import sample, next_streak

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_input(batch):
    plan = read(batch / 'plan.json')
    staged = plan['version'] == 'memory-v5-accumulative-staged-v2'
    if (not staged and plan['version'] != 'memory-v5-full-source-feedback-v1') or len(plan['runs']) != 4:
        raise ValueError('Not a unified four-arm full plan')
    if staged:
        validate_staged_plan(batch, plan)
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
    return {'specifications': plan.get('specification_sha256', {}), 'plan_sha256': sha(batch / 'plan.json'), 'sources': sources,
            'problems': problems, 'config_sha256': {e['config']: e['sha256'] for e in plan['runs']}}



def validate_staged_plan(batch, plan):
    """Freeze four fresh trajectories, not the retired four-arm factorial."""
    if (plan['planned_outcomes'] != 400 or plan['seeds'] != [241110,241111]
            or len(plan['task_order']) != 100 or set(plan['task_order']) != set(range(1,101))
            or plan['required_observed_token_stop'] != 60000000 or plan['wall_s'] != 360*3600):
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
    common = None; conditions=set(); caches=set(); gpu=set()
    for entry in plan['runs']:
        c = read(entry['config']); cfg = RunnerConfig.from_json(Path(entry['config'])); cfg.validate()
        if (cfg.experiment_name != entry['name'] or cfg.gpu_id != entry['gpu_id']
                or cfg.resolved_output_root() != batch / 'experiments'
                or Path(cfg.response_cache_dir) != batch / 'response_cache' / entry['name']
                or Path(cfg.generation_pair_cache_dir) != batch / 'common_draws'):
            raise ValueError('Trajectory addressing/GPU changed')
        conditions.add((entry['seed'],entry['arm'])); gpu.add(cfg.gpu_id)
        if cfg.random_seed != entry['seed'] or cfg.memory_retrieval_seed != entry['seed']:
            raise ValueError('Trajectory seed changed')
        if (cfg.candidate_count,cfg.search_budget,cfg.optimization_rounds)!=(3,1,2) or not cfg.optimize or not cfg.fair_comparison:
            raise ValueError('Unequal optimizer/candidate budget')
        expected_folds=[b['task_ids'] for b in split['blocks'] if b['role']=='prequential']
        expected_h=[t for b in split['blocks'] if b['role']=='held_out' for t in b['task_ids']]
        if (cfg.memory_folds != expected_folds or cfg.memory_held_out_ids != expected_h
                or cfg.pause_after_task_id != ends[0] or cfg.resume_in_place
                or cfg.memory_initial_source_protocol != 'off' or cfg.memory_source_candidate_protocol != 'off'
                or cfg.memory_generation_anchor_protocol != 'off'):
            raise ValueError('Blocked/advisory-only protocol changed')
        on=entry['arm']=='memory_on'
        expected=('continual','mechanism-facts-v1','semantic-applicability-v5','final-and-change-v1','complete-selected-v1','parent-relative-v1',True) if on else ('off','off','off','score-prefix-v1','off','off',False)
        actual=tuple(c[k] for k in ('memory_mode','memory_distillation_protocol','memory_semantic_selection_protocol','memory_semantic_pool_protocol','memory_source_context_protocol','memory_proposal_evidence_protocol','memory_hypothesis_delivery'))
        if actual != expected:
            raise ValueError('Automatic-memory treatment changed')
        if cfg.generation_pair_id != f'primary_seed_{entry["seed"]}' or cfg.response_cache_dir in caches:
            raise ValueError('Invalid paired/private cache scope')
        caches.add(cfg.response_cache_dir)
        budget={k:v for k,v in c.items() if k not in allowed}
        if common is None:common=budget
        if budget != common:raise ValueError('Common primary settings differ')
    if conditions != {(seed,arm) for seed in plan['seeds'] for arm in ('memory_on','memory_off')} or len(gpu)!=1:
        raise ValueError('Missing trajectory or multiple GPUs')
    if any(sorted(stage['run_order'])!=sorted(e['name'] for e in plan['runs']) for stage in plan['stages']):
        raise ValueError('Stage must visit every original trajectory exactly once')


def enforce_observed_budget(batch, limit):
    # Include all flat recovery attempts; ledger deduplicates copied call IDs.
    roots = {p.parent for base in ('experiments', 'attempts')
             for p in (batch / base).rglob('llm_request_events.jsonl')}
    report = ledger(sorted(roots))
    used = report['observed_usage'].get('total_tokens', 0)
    write(batch / 'observed_cost_live.json', report)
    if used >= limit:
        write(batch / 'stop_after_task.json', {'utc': utc(), 'reason': 'observed_token_budget',
            'observed_tokens': used, 'limit': limit, 'scope': 'in-flight tasks may overshoot; billing can exceed observed usage'})
        write(batch / 'campaign_hold.json', {'automatic_restart_allowed': False, 'reason': 'observed_token_budget'})
        return True
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--prepare-review', action='store_true')
    args = p.parse_args(); batch = args.batch.resolve()
    payload = freeze_input(batch)
    if args.prepare_review:
        write(batch / 'full_review_input.json', payload)
        print(sha(batch / 'full_review_input.json')); return
    plan = read(batch / 'plan.json')
    if plan['version'] == 'memory-v5-accumulative-staged-v2' and not plan.get('launch_allowed'):
        raise RuntimeError('Staged primary budget/launch not approved; preparation only')
    locks = []
    for path in (ROOT / 'runs/memory_v5_active_driver.lock', batch / 'driver.lock'):
        handle = path.open('a'); fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB); locks.append(handle)
    if (batch / 'driver_launch.json').exists():
        raise RuntimeError('Existing launch: inspect live handles; never duplicate')
    review = read(batch / 'full_review.json')
    if not review.get('passed') or review['input_sha256'] != sha(batch / 'full_review_input.json') or payload != read(batch / 'full_review_input.json'):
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
        c = read(e['config'])
        if (Path(c['output_root']) / e['name']).exists() or Path(c['response_cache_dir']).exists():
            raise RuntimeError('Existing run/cache: refusing seeded or duplicate launch')
    for relative, expected in payload['sources'].items():
        target = batch / 'frozen_source' / relative
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / relative, target)
        if sha(target) != expected: raise RuntimeError('Snapshot changed')
    write(batch / 'driver_launch.json', {'utc': utc(), 'driver_pid': os.getpid(), 'first_launch_unix': time.time()})
    write(locator, {'batch': str(batch), 'driver_pid': os.getpid(), 'scheduler_kind': 'unified_full400'})
    mutex = threading.Lock(); progress = {}; finished = threading.Event()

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

    def staged_lane(gpu):
        # All four trajectories use one admitted GPU, serially. Intermediate
        # stages are original outcomes, never discarded/restarted pilot data.
        try:
            gpu_state=sample(gpu)
            write(batch/f'gpu_{gpu}_preflight.json',{'utc':utc(),'memory_mib':gpu_state.memory_mib,
                'utilization':gpu_state.utilization,'compute_pids':list(gpu_state.compute_pids)})
            if next_streak(0,gpu_state,512)!=1:
                raise RuntimeError('GPU admission busy before first outcome')
            by_name={entry['name']:entry for entry in plan['runs']}
            for stage_index,stage in enumerate(plan['stages']):
                checkpoint_records=[]
                for name in stage['run_order']:
                    if (batch/'stop_after_task.json').exists():return False
                    if freeze_input(batch)!=payload:raise RuntimeError('Frozen primary inputs changed')
                    entry=by_name[name];cp=Path(entry['config']);original=read(cp)
                    run=Path(original['output_root'])/name
                    if stage_index:
                        continuation=read(run/'resume_config.json')
                        continuation['pause_after_task_id']=stage['pause_after_task_id'] if stage_index<3 else None
                        directory=batch/'continuation_configs';directory.mkdir(exist_ok=True)
                        cp=directory/f'stage{stage_index+1}_{name}.json'
                        write(cp,continuation)
                    with (batch/(name+'.log')).open('a') as log:
                        proc=subprocess.Popen([sys.executable,'-u','scripts/monitor_l1_run.py','--config',str(cp)],
                            cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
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
                # Operational checks only: no efficacy peeking, noise-max gate,
                # task redraw or requirement for a positive first-fold effect.
                write(batch/f'stage{stage_index+1}_completed.json',{'utc':utc(),
                    'unique_primary_outcomes':4*stage['tasks_per_trajectory'],'trajectories':checkpoint_records,
                    'efficacy_decision':'not_tested_at_interim','benefit_proven':False})
                if enforce_observed_budget(batch,plan['required_observed_token_stop']):return False
            return True
        except Exception as exc:
            write(batch/'stop_after_task.json',{'utc':utc(),'reason':str(exc)})
            state('staged_primary',phase='requires_inspection',error=str(exc));return False

    def lane(gpu):
        if plan['version']=='memory-v5-accumulative-staged-v2':
            return staged_lane(gpu)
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

    write(batch / 'phase.json', {'utc': utc(), 'phase': 'full_running', 'benefit_proven': False})
    watcher = threading.Thread(target=guard, daemon=True); watcher.start()
    try:
        gpu_ids = sorted({entry['gpu_id'] for entry in plan['runs']})
        with ThreadPoolExecutor(max_workers=len(gpu_ids)) as pool:
            futures = [pool.submit(lane, gpu) for gpu in gpu_ids]
            outcomes = [f.result() for f in futures]
    finally:
        finished.set(); watcher.join()
    enforce_observed_budget(batch, plan['required_observed_token_stop'])
    if freeze_input(batch) != payload:
        outcomes = [False, False]
    write(batch / 'phase.json', {'utc': utc(), 'phase': 'completed_awaiting_audit' if all(outcomes) else 'requires_inspection',
        'benefit_proven': False, 'lane_complete': outcomes})


if __name__ == '__main__':
    main()
