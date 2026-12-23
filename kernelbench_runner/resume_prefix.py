"""Seed a fresh repair batch from a reviewed immutable completed prefix."""
import json
from pathlib import Path
import shutil


def effective_campaign_config(batch, entry):
    """Resolve only reviewed infrastructure replacements, never task selection."""
    batch = Path(batch).resolve()
    manifest = batch / 'INFRASTRUCTURE_REVALIDATION_EXECUTION.json'
    original_path = Path(entry['config'])
    if not manifest.exists():
        return original_path
    binding = json.loads(manifest.read_text())
    item = binding['runs'].get(entry['name'])
    if item is None:
        return original_path
    path = Path(item['config'])
    if _sha(Path(binding['amendment_path'])) != binding['amendment_sha256']:
        raise ValueError('Infrastructure replacement scope changed')
    if any(_sha(Path(p)) != h for p,h in item['original_generation_bindings'].items()):
        raise ValueError('Original generation evidence changed')
    if _sha(path) != item['config_sha256'] or _sha(original_path) != entry['sha256']:
        raise ValueError('Revalidation config binding changed')
    original, replacement = (json.loads(p.read_text()) for p in (original_path, path))
    allowed = {'output_root', 'infrastructure_revalidation_manifest'}
    narrowed = binding.get('scope_policy') == 'first-confirmed-oom-suffix-v1'
    if narrowed:
        allowed.add('resume_in_place')
    if any(original.get(k) != replacement.get(k)
           for k in original.keys() | replacement.keys() if k not in allowed):
        raise ValueError('Infrastructure replacement changed scientific configuration')
    expected_root = batch / 'attempts' / ('infrastructure_revalidation_from_oom'
                                         if narrowed else 'infrastructure_revalidation')
    if (Path(replacement['output_root']).resolve() != expected_root
            or replacement['infrastructure_revalidation_manifest'] != str(manifest)):
        raise ValueError('Revalidation escaped the original campaign')
    return path


def seed_prefix(source, destination, selected_ids, *, required_protocols=None):
    if not source:
        return set()
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError('Repair prefix must be a separate directory')
    if required_protocols is not None:
        provenance=source/'prefix_protocols.json'
        if provenance.exists():identity=json.loads(provenance.read_text())
        elif (source/'config.json').exists():
            from utils.protocol_contract import prefix_identity
            identity=prefix_identity(json.loads((source/'config.json').read_text()))
        else:raise ValueError('Missing prefix protocol identity; explicit revalidation required')
        if identity!=required_protocols:
            raise ValueError('Prefix protocol mismatch; old results cannot be relabelled')
    data = (source/'task_results.jsonl').read_bytes()
    records = [json.loads(line) for line in data.splitlines() if line.strip()]
    ids = [r['task_id'] for r in records]
    if not ids or ids != selected_ids[:len(ids)]:
        raise ValueError('Repair prefix must exactly match the initial selected task order')
    paths = []
    for task in ids:
        matches = list((source/'kernels').glob(f'{task:03d}_*'))
        if len(matches) != 1:
            raise ValueError(f'Missing or ambiguous prefix artifacts for task {task}')
        artifact = json.loads((matches[0]/'task_result.json').read_text())
        if artifact != records[len(paths)]:
            raise ValueError(f'Prefix aggregate/artifact disagreement for task {task}')
        paths.append(matches[0])
    for name in ('kernels','logs'):
        (destination/name).mkdir(exist_ok=True)
    for path in paths:
        # Reused evidence is read-only by convention; inherited tasks are skipped.
        (destination/'kernels'/path.name).symlink_to(path, target_is_directory=True)
        log = source/'logs'/path.name
        if log.exists():
            (destination/'logs'/path.name).symlink_to(log, target_is_directory=True)
    (destination/'task_results.jsonl').write_bytes(data)
    for name in ('llm_request_events.jsonl','llm_response_cache_events.jsonl'):
        if (source/name).exists():
            shutil.copyfile(source/name,destination/name)
    (destination/'repair_prefix_provenance.json').write_text(json.dumps({
        'source':str(source),'inherited_task_ids':ids,
        'note':'Prefix records are reused without generation, evaluation or memory ingestion.'},indent=2)+'\n')
    return set(ids)


def blocked_boundaries(task_ids, folds, held_out):
    """Ends of complete F folds or contiguous H blocks in the frozen schedule."""
    roles = {task: ('F', i) for i, fold in enumerate(folds) for task in fold}
    roles.update({task: ('H',) for task in held_out})
    if any(task not in roles for task in task_ids):
        raise ValueError('Blocked schedule contains an unassigned task')
    ends = set()
    for i, task in enumerate(task_ids):
        if i + 1 != len(task_ids) and roles[task] == roles[task_ids[i + 1]]:
            continue
        completed = set(task_ids[:i + 1])
        if all(not completed.intersection(fold) or set(fold) <= completed for fold in folds):
            ends.add(task)
    return ends


def _sha(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def four_gpu_stage_schedule(batch):
    """Read the separately authorized device assignment for stages 2–4."""
    batch = Path(batch).resolve()
    path = batch / 'FOUR_GPU_STAGE_AMENDMENT.json'
    if not path.exists():
        return None
    plan_path = batch / 'plan.json'
    plan = json.loads(plan_path.read_text())
    amendment = json.loads(path.read_text())
    mapping = amendment['search_gpu_by_trajectory']
    if (amendment['original_plan_sha256'] != _sha(plan_path)
            or amendment['protocol'] != 'four-card-search-same-device-paired-retiming-v1'
            or amendment['applies_from_stage'] != 2 or amendment['authorized_through_stage'] != 4
            or set(mapping) != {run['name'] for run in plan['runs']}
            or sorted(mapping.values()) != [0, 1, 2, 3]
            or set(amendment['gpu_uuid_by_index']) != {'0', '1', '2', '3'}
            or len(set(amendment['gpu_uuid_by_index'].values())) != 4):
        raise ValueError('Invalid four-card stage amendment')
    return amendment


def _runtime_hashes():
    from .config import REPO_ROOT
    return {str(path.resolve()): _sha(path)
            for folder in ('kernelbench_runner', 'kernel_memory', 'triton_kernel_agent',
                           'kernel_perf_agent', 'utils', 'Fuser', 'scripts')
            for path in (REPO_ROOT / folder).rglob('*')
            if path.is_file() and path.suffix in ('.py', '.j2', '.jinja', '.jinja2')
            and '__pycache__' not in path.parts}


def _dependency_versions():
    import sys
    from importlib.metadata import version, PackageNotFoundError
    versions = {'python': sys.version, 'executable': sys.executable}
    for name in ('torch', 'triton', 'openai', 'numpy', 'tokenizers'):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def _checkpoint_files(run, *, include_triton_cache=True):
    """Hash scientific evidence and cumulative accounting, not compiled caches."""
    files = {}
    roots = [run / name for name in ('memory', 'memory_snapshots', 'kernels', 'logs')]
    paths = [run / name for name in ('config.json', 'task_results.jsonl',
                                    'effective_protocols.json', 'effective_timeouts.json',
                                    'run_started.json', 'interrupted_optimizer.json')]
    paths += list(run.glob('llm*.jsonl'))
    for root in roots:
        if root.is_symlink():
            raise ValueError('Checkpoint evidence cannot be a symlink')
        if root.exists():
            paths += list(root.rglob('*'))
    for path in paths:
        if not include_triton_cache and '.triton_cache' in path.relative_to(run).parts:
            continue
        if path.is_symlink():
            raise ValueError('Checkpoint evidence cannot contain a symlink')
        if path.is_file() and '__pycache__' not in path.parts:
            files[str(path.relative_to(run))] = _sha(path)
    return files


def _atomic_json(path, value):
    import os
    import uuid
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temp.open('x') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    os.replace(temp, path)


def _cache_entries(config):
    paths = set()
    if config.response_cache_dir:
        paths.update(path for path in Path(config.response_cache_dir).rglob('*.json') if path.is_file())
    if config.generation_pair_cache_dir:
        # Another trajectory can be producing a response while this one
        # checkpoints. The origin is published after its entry and attempt.
        for origin in Path(config.generation_pair_cache_dir).rglob('*.pair_origin.json'):
            key = origin.name.removesuffix('.pair_origin.json')
            paths.update((origin, origin.with_name(key + '.json'),
                          origin.with_name(key + '.pair_attempt.json')))
            if json.loads(origin.read_text()).get('producer_request_snapshot'):
                paths.add(origin.with_name(key + '.pair_request.json'))
    return {str(path.resolve()): _sha(path) for path in sorted(paths)}


def pending_source_ids(config, ids):
    if config.memory_mode != 'continual':
        return []
    completed = set(ids)
    return [task for fold in config.memory_folds if not set(fold) <= completed
            for task in fold if task in completed]


def _validate_blocked_state(config, run, ids):
    """Validate committed folds and the recoverable uncommitted source prefix."""
    from .config import COMMON_START_OPTIMIZER_ADOPTION, PROTECTED_OPTIMIZER_ADOPTION
    pending = pending_source_ids(config, ids)
    can_restore_pending = bool(pending) and config.memory_verified_adoption_protocol in (
        PROTECTED_OPTIMIZER_ADOPTION, COMMON_START_OPTIMIZER_ADOPTION)
    # Held-out tasks never enter the volatile ingestion buffer. A stop within
    # an H block is therefore recoverable, provided every source fold touched
    # by the prefix is complete (checked below).
    if ids != config.task_ids[:len(ids)] or not ids or (config.memory_mode != 'off'
            and ids[-1] not in blocked_boundaries(
            config.task_ids, config.memory_folds, config.memory_held_out_ids)
            and ids[-1] not in config.memory_held_out_ids and not can_restore_pending):
        raise ValueError('Checkpoint must be an exact prefix ending at a complete block')
    if len(ids) == len(config.task_ids):
        raise ValueError('Run is already complete; no in-place continuation needed')
    done = set(ids)
    for root in ('kernels', 'logs'):
        if any(path.is_dir() and path.name.split('_', 1)[0].isdigit()
               and int(path.name.split('_', 1)[0]) not in done
               for path in (run / root).iterdir()):
            raise ValueError('Checkpoint contains an unfinished task directory')
    expected = []
    for fold in config.memory_folds:
        overlap = done.intersection(fold)
        if config.memory_mode != 'off' and overlap and overlap != set(fold) and not can_restore_pending:
            raise ValueError('Partial fold cannot be recovered without its staging buffer')
        if overlap == set(fold):
            expected.extend(fold)
    aggregate = [json.loads(line) for line in (run / 'task_results.jsonl').read_text().splitlines() if line.strip()]
    for index, task in enumerate(ids):
        matches = list((run / 'kernels').glob(f'{task:03d}_*/task_result.json'))
        if len(matches) != 1 or json.loads(matches[0].read_text())['task_id'] != task:
            raise ValueError('Missing/ambiguous completed task artifact')
        if json.loads(matches[0].read_text()) != aggregate[index]:
            raise ValueError('Completed task artifact disagrees with aggregate')
        if task in pending:
            record = aggregate[index]
            memory = record['metadata']['memory']
            if (memory.get('blocked') is not True or memory.get('held_out') is not False
                    or memory.get('committed') is not False or memory.get('snapshot_source_ids') != expected
                    or not Path(record['artifacts']['memory_config']).is_file()):
                raise ValueError('Uncommitted source task has incomplete staging evidence')
    if config.memory_mode == 'off':
        return None
    from kernel_memory.store import MemoryStore
    from kernel_memory.ownership import owner
    memory = run / 'memory'
    ownership = owner(memory, config.memory_namespace_id)
    if ownership['origin_experiment_name'] != config.experiment_name:
        raise ValueError('Checkpoint memory belongs to another arm')
    store = MemoryStore(memory, read_only=True, namespace_id=config.memory_namespace_id)
    if [row['task_id'] for row in store.read_task_results()] != expected:
        raise ValueError('Canonical memory is not exactly the completed source folds')
    for records in (store.read_attempts(), store.read_retrievals()):
        if any(row.get('task_id') not in expected for row in records):
            raise ValueError('Held-out/future evidence leaked into checkpoint memory')
    if config.memory_distillation_protocol != 'off':
        from kernel_memory.online_distillation import read_prior
        actual = {int(path.name.removeprefix('task_'))
                  for path in (memory / 'distillation').glob('task_*')}
        if actual != set(expected):
            raise ValueError('Missing/future automatic distillation in checkpoint')
        read_prior(store, -1, prior_task_ids=frozenset(expected))
    return store.memory_version()


def save_blocked_checkpoint(config, run, task_paths):
    """Write a clean same-directory checkpoint AFTER committed results/errors."""
    from scripts.memory_v5_cost_ledger import ledger
    from dataclasses import asdict
    run = Path(run).resolve()
    rows = [json.loads(line) for line in (run / 'task_results.jsonl').read_text().splitlines() if line.strip()]
    ids = [row['task_id'] for row in rows]
    version = _validate_blocked_state(config, run, ids)
    snapshots = []
    for path in sorted((run / 'memory_snapshots').glob('*.json')):
        binding = json.loads(path.read_text())
        if not set(binding['task_ids']).issubset(set(ids) - set(config.memory_held_out_ids)):
            raise ValueError('Invalid snapshot source membership')
        directory = Path(binding['path'])
        if directory.parent != run / 'memory_snapshots' or directory.is_symlink():
            raise ValueError('Checkpoint snapshot outside this run')
        if any(p.is_symlink() for p in directory.rglob('*')):
            raise ValueError('Checkpoint snapshot contains a symlink')
        actual = {str(p.relative_to(directory)): _sha(p)
                  for p in directory.rglob('*') if p.is_file()}
        if actual != binding['files']:
            raise ValueError('Checkpoint snapshot files differ from binding')
        from kernel_memory.store import MemoryStore
        view = MemoryStore(directory, read_only=True, namespace_id=config.memory_namespace_id)
        if ([r['task_id'] for r in view.read_task_results()] != binding['task_ids']
                or view.memory_version() != binding['memory_version']):
            raise ValueError('Checkpoint snapshot membership/version changed')
        snapshots.append(binding)
    payload = {'version': 'blocked-in-place-checkpoint-v1', 'run_dir': str(run),
               'completed_task_ids': ids, 'next_task_id': config.task_ids[len(ids)],
               'memory_namespace_id': config.memory_namespace_id,
               'memory_version': version, 'snapshots': snapshots,
               'problem_sha256': {str(path.resolve()): _sha(path) for path in task_paths},
               'runtime_sha256': _runtime_hashes(),
               'files': _checkpoint_files(run, include_triton_cache=False),
               'includes_triton_cache': False,
               'dependencies': _dependency_versions(),
               'cache_entry_sha256': _cache_entries(config),
               'cumulative_cost': ledger([run]),
               'run_started': json.loads((run / 'run_started.json').read_text())}
    pending = pending_source_ids(config, ids)
    if pending:
        payload['pending_source_task_ids'] = pending
    directory = run / 'checkpoints'; directory.mkdir(exist_ok=True)
    if directory.is_symlink():
        raise ValueError('Checkpoint directory cannot be a symlink')
    path = directory / f'{len(ids):03d}.json'
    if path.exists():
        if path.is_symlink() or json.loads(path.read_text()) != payload:
            raise ValueError('Checkpoint already exists with different evidence')
    else:
        _atomic_json(path, payload)
    continuation = asdict(config)
    continuation.update(resume_in_place=True, pause_after_task_id=None)
    _atomic_json(run / 'resume_config.json', continuation)
    _atomic_json(run / 'checkpoint_state.json', {'status': 'paused', 'checkpoint': str(path),
                                               'sha256': _sha(path)})
    return payload



def validate_operational_runtime(previous, current, batch, *, checkpoint=None):
    """Narrow reviewed exception for the monitor import/continuation repair."""
    from .config import REPO_ROOT
    def normalized(values):
        return {str((Path(p) if Path(p).is_absolute() else REPO_ROOT/p).resolve().relative_to(REPO_ROOT)):h for p,h in values.items()}
    old,new=normalized(previous),normalized(current)
    if old==new:return
    third = Path(batch)/('OPERATIONAL_RECOVERY_07.json'
                        if (Path(batch)/'OPERATIONAL_RECOVERY_07.json').exists()
                        else 'OPERATIONAL_RECOVERY_06.json'
                        if (Path(batch)/'OPERATIONAL_RECOVERY_06.json').exists()
                        else 'OPERATIONAL_RECOVERY_05.json'
                        if (Path(batch)/'OPERATIONAL_RECOVERY_05.json').exists()
                        else 'OPERATIONAL_RECOVERY_04.json'
                        if (Path(batch)/'OPERATIONAL_RECOVERY_04.json').exists()
                        else 'OPERATIONAL_RECOVERY_03.json')
    if third.exists():
        proof3=json.loads(third.read_text())
        allowed3={'scripts/monitor_l1_run.py','scripts/run_memory_v5_full.py',
                  'scripts/analyze_memory_v5_online.py','kernelbench_runner/resume_prefix.py',
                  'kernelbench_runner/campaign_budget.py','kernelbench_runner/runner.py',
                  'kernelbench_runner/config.py','kernel_memory/ownership.py',
                  'kernelbench_runner/timed_generation.py','scripts/wait_for_idle_gpu.py'}
        delta={p:{'before':old.get(p),'after':new.get(p)}
               for p in old.keys()|new.keys() if old.get(p)!=new.get(p)}
        execution=Path(batch)/'INFRASTRUCTURE_REVALIDATION_EXECUTION.json'
        if (not proof3.get('review_passed') or set(delta)-allowed3
                or delta not in proof3['reviewed_source_transitions']
                or _sha(execution)!=proof3['execution_sha256']
                or _sha(Path(batch)/'plan.json')!=proof3['unchanged_plan_sha256']
                or _sha(Path(batch)/'driver_launch.json')!=proof3['original_driver_launch_sha256']):
            raise ValueError('Missing exact infrastructure revalidation runtime review')
        if checkpoint is not None and proof3['checkpoint_sha256'].get(str(checkpoint))!=_sha(checkpoint):
            raise ValueError('Revalidation review does not bind checkpoint')
        return
    second = Path(batch)/'OPERATIONAL_RECOVERY_02.json'
    if second.exists():
        proof2 = json.loads(second.read_text())
        allowed2 = {'scripts/monitor_l1_run.py', 'scripts/run_memory_v5_full.py',
                    'kernelbench_runner/resume_prefix.py',
                    'kernelbench_runner/campaign_budget.py', 'kernelbench_runner/runner.py'}
        if proof2.get('classification') == 'owned_monitor_and_pending_source_recovery':
            allowed2.add('kernelbench_runner/paired_generation_cache.py')
            if four_gpu_stage_schedule(batch) is not None:
                allowed2.update(('scripts/measure_memory_pair.py', 'scripts/analyze_memory_v5_online.py'))
            if proof2.get('external_verification_retry_recovery'):
                allowed2.add('kernelbench_runner/timed_generation.py')
            if proof2.get('external_paired_measurement_retry_recovery'):
                allowed2.add('kernelbench_runner/verified_memory.py')
            if proof2.get('verified_optimizer_start_recovery'):
                allowed2.update(('kernelbench_runner/optimize_one.py', 'triton_kernel_agent/opt_manager.py'))
            if proof2.get('verifier_cleanup_recovery'):
                allowed2.update(('utils/owned_subprocess.py', 'utils/owned_process_supervisor.py',
                                 'triton_kernel_agent/worker.py'))
        changes2 = {p: {'before': old.get(p), 'after': new.get(p)}
                    for p in old.keys() | new.keys() if old.get(p) != new.get(p)}
        bound = proof2.get('reviewed_source_transitions', [])
        if (not proof2.get('review_passed')
                or proof2.get('classification') not in (
                    'gpu_boundary_guard_and_heldout_prefix_continuation', 'owned_monitor_and_pending_source_recovery')
                or not changes2 or set(changes2)-allowed2 or changes2 not in bound
                or _sha(Path(batch)/'plan.json') != proof2['unchanged_plan_sha256']
                or _sha(Path(batch)/'driver_launch.json') != proof2['original_driver_launch_sha256']):
            raise ValueError('Runtime change lacks exact second operational review')
        if checkpoint is not None and proof2['checkpoint_sha256'].get(str(checkpoint)) != _sha(checkpoint):
            raise ValueError('Second operational review does not bind checkpoint')
        return
    proof_path=Path(batch)/'OPERATIONAL_RECOVERY_01.json'
    proof=json.loads(proof_path.read_text())
    allowed={'scripts/monitor_l1_run.py','scripts/run_memory_v5_full.py','kernelbench_runner/resume_prefix.py'}
    changes={p:{'before':old.get(p),'after':new.get(p)} for p in old.keys()|new.keys() if old.get(p)!=new.get(p)}
    if (not proof.get('review_passed') or proof.get('classification')!='monitor_import_path_and_same_campaign_continuation'
            or not changes or set(changes)-allowed or changes!=proof['source_changes']
            or _sha(Path(batch)/'plan.json')!=proof['unchanged_plan_sha256']
            or _sha(Path(batch)/'driver_launch.json')!=proof['original_driver_launch_sha256']):
        raise ValueError('Runtime change lacks the exact operational repair review')
    if checkpoint is not None and proof['checkpoint_sha256'].get(str(checkpoint))!=_sha(checkpoint):
        raise ValueError('Operational review does not bind this original checkpoint')


def restore_blocked_checkpoint(config, run, task_paths):
    """Verify everything before adopting a namespace, opening GPU or appending."""
    from dataclasses import fields
    run = Path(run).resolve()
    if run.is_symlink() or not run.is_dir():
        raise ValueError('In-place continuation requires its original run directory')
    state = json.loads((run / 'checkpoint_state.json').read_text())
    path = Path(state['checkpoint'])
    if (state.get('status') != 'paused' or path.is_symlink() or path.parent.is_symlink()
            or path.parent != run / 'checkpoints' or _sha(path) != state['sha256']):
        raise ValueError('Not an intact paused checkpoint')
    saved = json.loads(path.read_text())
    if saved['version'] != 'blocked-in-place-checkpoint-v1' or saved['run_dir'] != str(run):
        raise ValueError('Checkpoint belongs to another run')
    if saved['files'] != _checkpoint_files(
        run, include_triton_cache=saved.get('includes_triton_cache', True),
    ):
        raise ValueError('Checkpoint evidence/accounting changed after pause')
    campaign = (Path(config.campaign_stop_file).resolve().parent
                if config.campaign_stop_file else run.parent.parent)
    validate_operational_runtime(saved['runtime_sha256'], _runtime_hashes(), campaign, checkpoint=path)
    if saved['dependencies'] != _dependency_versions():
        raise ValueError('Checkpoint Python/toolchain dependencies changed')
    if saved['problem_sha256'] != {str(p.resolve()): _sha(p) for p in task_paths}:
        raise ValueError('Checkpoint problem definitions changed')
    if any(not Path(p).is_file() or _sha(Path(p)) != value
           for p, value in saved['cache_entry_sha256'].items()):
        raise ValueError('Checkpoint response cache entry changed')
    original = json.loads((run / 'config.json').read_text())
    requested = config.public_dict()
    operational = {'resume_in_place', 'pause_after_task_id', 'memory_dir', 'memory_namespace_id'}
    if requested['gpu_id'] != original['gpu_id']:
        amendment = four_gpu_stage_schedule(campaign)
        if (amendment is not None and len(saved['completed_task_ids']) >= 25
                and amendment['search_gpu_by_trajectory'].get(config.experiment_name) == requested['gpu_id']):
            operational.add('gpu_id')
    for field in fields(config):
        if field.name not in operational and requested[field.name] != original.get(field.name):
            raise ValueError('Continuation changed configuration: ' + field.name)
    namespace = saved['memory_namespace_id']
    if config.memory_namespace_id not in (None, namespace):
        raise ValueError('Continuation changed memory namespace')
    expected_dir = str(run / 'memory') if config.memory_mode != 'off' else None
    if config.memory_dir not in (None, expected_dir):
        raise ValueError('Continuation changed memory directory')
    config.memory_namespace_id = namespace
    config.memory_dir = expected_dir
    ids = saved['completed_task_ids']
    if saved.get('pending_source_task_ids', []) != pending_source_ids(config, ids):
        raise ValueError('Checkpoint pending source membership changed')
    if config.pause_after_task_id is not None and config.pause_after_task_id in ids:
        raise ValueError('Next pause must be after the completed prefix')
    if _validate_blocked_state(config, run, ids) != saved['memory_version']:
        raise ValueError('Checkpoint memory version changed')
    return saved


def planned_pause(run, config, records):
    """Let the existing monitor distinguish a clean stage pause from a failure."""
    run = Path(run).resolve()
    path = run / 'checkpoint_state.json'
    if not path.exists() or not records:
        return False
    state = json.loads(path.read_text())
    if state.get('status') != 'paused':
        return False
    checkpoint = Path(state['checkpoint'])
    if checkpoint.parent != run / 'checkpoints' or _sha(checkpoint) != state['sha256']:
        raise ValueError('Paused checkpoint changed')
    saved = json.loads(checkpoint.read_text())
    ids = [record['task_id'] for record in records]
    return (saved['run_dir'] == str(run) and saved['completed_task_ids'] == ids
            and ids == config['task_ids'][:len(ids)]
            and ids[-1] == config.get('pause_after_task_id'))
