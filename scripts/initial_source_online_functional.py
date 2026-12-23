"""First bounded fresh online initial-source functional trajectory; no polling."""
import argparse
from contextlib import ExitStack
from dataclasses import fields, asdict
import datetime
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys

from kernelbench_runner.config import RunnerConfig
from kernelbench_runner.generation_control import Control, VERSION, sha, write, audit as audit_control
from kernelbench_runner.runner import _l1_task_map, run_experiment

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'runs/initial_source_online_functional_20261104'
ORIGIN = ROOT / 'runs/memory_v5_unified_full_source_feedback_20261103/experiments/full_o_minus_m_plus/config.json'
PREREG = ROOT / 'docs/INITIAL_SOURCE_ONLINE_FUNCTIONAL_PREREG_20261104.md'
NAME = 'initial_source_online_r01'


def read(path): return json.loads(Path(path).read_text())
def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def environment(): return {'python': sys.version, 'prefix': sys.prefix,
    'packages': {key: importlib.metadata.version(key) for key in ('torch', 'triton', 'openai')}}
def config_from_public(value): return RunnerConfig(**{f.name: value[f.name] for f in fields(RunnerConfig) if f.name in value})


def prepare(batch=BATCH):
    if batch.exists(): raise FileExistsError('Existing functional study; no overwrite')
    source = read(ORIGIN)
    config = config_from_public(source)
    config.__dict__.update(experiment_name=NAME, output_root=str(batch / 'experiments'),
        gpu_id=3, cpu_worker_limit=2, candidate_count=2, search_budget=1,
        task_ids=[1, 2], task_range=None, random_seed=200042, memory_retrieval_seed=200042,
        optimize=False, generation_selection_protocol='timed-all-v1', memory_initial_source_protocol='initial-source-slot-v1',
        memory_mode='continual', memory_protocol='quality-v5', memory_retrieval_policy='normal',
        memory_namespace_id=None, memory_dir=None, memory_snapshot_dir=None, memory_snapshot_label=None,
        memory_record_generation_traces=True, memory_distillation_protocol='off',
        memory_semantic_selection_protocol='off', memory_semantic_pool_protocol='score-prefix-v1',
        memory_source_context_protocol='off', memory_proposal_evidence_protocol='off',
        memory_source_candidate_protocol='off', memory_prompt_budget_chars=4000,
        starting_kernel_root=None, resume_prefix_dir=None, response_cache_dir=str(batch / 'response_cache'),
        evaluation_protocol='semantic-v3', invocation_protocol='explicit-state-v1', num_correct_trials=5,
        fair_comparison=True, correctness_allow_tf32=False, generation_project_contract=True,
        llm_policy='phase-v2', llm_retry_policy='single-attempt-v1', timeout_protocol='explicit-v1',
        llm_phase_timeouts_s={'generation': 600}, llm_timeout_s=600, generation_timeout_s=5400,
        agent_test_timeout_s=300, evaluation_timeout_s=900,
        campaign_stop_file=str(batch / 'stop_after_task.json'), transport_error_hold_file=str(batch / 'transport_hold.json'))
    if config.model != 'deepseek-flash' or config.api_base_url != 'https://api.deepseek.com':
        raise ValueError('Original paid provider identity changed')
    bindings = {str(PREREG): sha(PREREG), str(ORIGIN): sha(ORIGIN)}
    tasks = _l1_task_map(config.resolved_kernelbench_root())
    bindings.update({str(tasks[t].resolve()): sha(tasks[t]) for t in (1, 2)})
    for folder in ('kernel_memory', 'kernelbench_runner', 'triton_kernel_agent', 'utils', 'Fuser', 'kernel_perf_agent'):
        bindings.update({str(p): sha(p) for p in (ROOT / folder).rglob('*') if p.is_file()
                        and p.suffix in ('.py', '.j2', '.jinja') and '__pycache__' not in p.parts})
    for name in ('initial_source_online_functional.py', 'audit_timed_generation.py', 'recorded_gpu_preflight.py', 'wait_for_idle_gpu.py'):
        p = ROOT / 'scripts' / name;bindings[str(p)] = sha(p)
    batch.mkdir(parents=True)
    actions = {name: {'cap': cap, 'wall_s': wall, 'gpu': gpu} for name, cap, wall, gpu in (
        ('initial_admission', 1, 40, True), ('model', 4, 620, False), ('cpu_probe', 2, 90, False),
        ('environment_probe', 2, 100, True), ('verification', 4, 370, True),
        ('candidate_measurement', 4, 970, True), ('final_evaluation', 2, 970, True))}
    policy = dict(protocol=VERSION, gpu_id=3, cooldown_s=5, max_memory_mib=512,
        batch_timeout_s=12000, max_model_input_bytes=120000, observed_token_cap=800000,
        runtime_bindings=bindings, actions=actions)
    control = batch / 'control.json';write(control, policy)
    config.generation_control_path, config.generation_control_sha256 = str(control), sha(control)
    config.validate();write(batch / 'config.json', asdict(config))
    write(batch / 'plan.json', {'protocol': 'initial-source-online-functional-v1', 'tasks': [1, 2],
        'seed': 200042, 'config_sha256': sha(batch / 'config.json'), 'control_sha256': sha(control),
        'environment': environment(), 'full_release': False,
        'prior_transport_hold': source.get('transport_error_hold_file'),
        'required_wall_s': sum(a['cap'] * a['wall_s'] for a in actions.values())})
    write(batch / 'review.json', {'passed': True, 'plan_sha256': sha(batch / 'plan.json'),
        'prereg_sha256': sha(PREREG), 'functional_only': True, 'utc': utc()})
    check(batch)
    print(json.dumps({'prepared': str(batch), 'max_calls': 4, 'wall_reservation_s': 10200, 'launched': False}))


def check(batch=BATCH):
    plan, review = read(batch / 'plan.json'), read(batch / 'review.json')
    if not review['passed'] or review['plan_sha256'] != sha(batch / 'plan.json') or plan['environment'] != environment():
        raise ValueError('Frozen review/environment changed')
    if sha(batch / 'config.json') != plan['config_sha256'] or sha(batch / 'control.json') != plan['control_sha256']:
        raise ValueError('Frozen configuration/control changed')
    config = RunnerConfig.from_json(batch / 'config.json');config.validate()
    control = Control(batch / 'control.json', plan['control_sha256'])
    with control.locked(): pass
    if config.task_ids != [1, 2] or config.random_seed != 200042 or plan['required_wall_s'] != 10200:
        raise ValueError('Functional task/seed/reservation changed')
    return config, plan


def audit(batch=BATCH):
    from kernel_memory.store import MemoryStore
    from scripts.audit_timed_generation import audit as audit_generation
    config, plan = check(batch)
    run = Path(config.output_root) / config.experiment_name
    actual = config_from_public(read(run / 'config.json'))
    store = MemoryStore(actual.memory_dir, read_only=True, namespace_id=actual.memory_namespace_id)
    rows = [json.loads(line) for line in (run / 'task_results.jsonl').read_text().splitlines() if line.strip()]
    if [r['task_id'] for r in rows] != [1, 2]: raise ValueError('Missing/reordered functional task outcomes')
    tasks = _l1_task_map(actual.resolved_kernelbench_root())
    reviews = []
    for row in rows:
        path = Path(row['artifacts']['kernelagent_result']).parent
        c = RunnerConfig.from_json(path / 'timed_generation_config.json')
        result = audit_generation(path / 'timed_generation', c, tasks[row['task_id']], store=store)
        write(path / 'timed_generation_audit.json', result)
        reviews.append(result)
    controls = audit_control(batch / 'control.json', plan['control_sha256'])
    functional = all(r['passed'] and r['complete'] for r in reviews) and reviews[1]['coverage']['source_slots'] == 1
    result = {'artifact_integrity_passed': all(r['passed'] for r in reviews), 'control': controls,
              'functional_source_coverage_passed': functional, 'task_reviews': reviews,
              'full_release': False, 'incremental_memory_benefit_proved': False}
    write(batch / 'audit.json', result)
    return result


def run(batch=BATCH):
    from dotenv import load_dotenv
    config, plan = check(batch)
    if (batch / 'launch.json').exists(): raise FileExistsError('Existing launch; no restart/resume')
    load_dotenv(ROOT / '.env')
    if not os.environ.get(config.api_key_env): raise RuntimeError('Missing credential; no request')
    with ExitStack() as stack:
        for path in (ROOT / 'runs/memory_v5_active_driver.lock', batch / 'driver.lock'):
            handle = stack.enter_context(path.open('a'));fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(p.exists() for p in (Path(config.output_root) / config.experiment_name, Path(config.response_cache_dir), batch / 'transport_hold.json')):
            raise RuntimeError('Nonfresh run/cache or existing hold')
        if plan['prior_transport_hold'] and Path(plan['prior_transport_hold']).exists():
            raise RuntimeError('Preserved prior shared transport hold')
        for name, expected in read(batch / 'control.json')['runtime_bindings'].items():
            source = Path(name)
            target = batch / 'frozen_source' / source.relative_to(ROOT) if source.is_relative_to(ROOT) else batch / 'frozen_inputs' / source.name
            target.parent.mkdir(parents=True, exist_ok=True);shutil.copy2(source, target)
            if sha(target) != expected: raise ValueError('Frozen snapshot mismatch')
        write(batch / 'launch.json', {'pid': os.getpid(), 'utc': utc()})
        control = Control(batch / 'control.json', plan['control_sha256']);control.initialize()
        try:
            with control.action('initial_admission', batch / 'launch.json'): pass
            write(batch / 'phase.json', {'phase': 'running', 'utc': utc()})
            run_experiment(config)
            control.complete()
            result = audit(batch)
            write(batch / 'phase.json', {'phase': 'completed_awaiting_manual_review', 'utc': utc(),
                'functional_source_coverage_passed': result['functional_source_coverage_passed'], 'full_release': False})
            return 0 if result['artifact_integrity_passed'] else 2
        except Exception as exc:
            control.hold(str(exc))
            write(batch / 'phase.json', {'phase': 'requires_inspection', 'error_type': type(exc).__name__,
                'error': str(exc), 'utc': utc(), 'automatic_restart': False, 'full_release': False})
            return 2


if __name__ == '__main__':
    parser = argparse.ArgumentParser();parser.add_argument('action', choices=('prepare', 'check', 'run', 'audit'))
    args = parser.parse_args()
    if args.action == 'prepare': prepare()
    elif args.action == 'check': check();print('Frozen review passed; no launch/query')
    elif args.action == 'audit': print(json.dumps(audit()))
    else: raise SystemExit(run())
