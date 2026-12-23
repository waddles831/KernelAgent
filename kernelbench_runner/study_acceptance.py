"""One read-only artifact gate; passing it is not full-matrix efficacy release."""
import json
from pathlib import Path

from .config import RunnerConfig
from .generation_control import sha, audit as audit_control
from .optimization_budget import validate_policy
from .runner import _l1_task_map
from .task_outcome_audit import audit_inventory
from .transport_reconciliation import reconcile


def audit_arm(manifest_path, expected_sha256, *, store=None, source_bridges=None):
    manifest_path = Path(manifest_path).resolve()
    if sha(manifest_path) != expected_sha256:
        raise ValueError('Frozen acceptance manifest changed')
    manifest = json.loads(manifest_path.read_text())
    if manifest['protocol'] != 'bounded-arm-acceptance-v1':
        raise ValueError('Unknown arm acceptance protocol')
    bindings = {str(manifest_path): expected_sha256}
    def bound(name):
        entry = manifest[name];path = Path(entry['path']).resolve()
        if sha(path) != entry['sha256']:
            raise ValueError('Frozen acceptance input changed: ' + name)
        bindings[str(path)] = entry['sha256']
        return path
    config_path, policy_path = bound('config'), bound('policy')
    inventory_path, dataset_path = bound('task_inventory'), bound('dataset_index')
    config = RunnerConfig.from_json(config_path)
    config.validate()
    if (not config.generation_control_path or Path(config.generation_control_path).resolve() != policy_path
            or config.generation_control_sha256 != manifest['policy']['sha256']):
        raise ValueError('Runtime config does not bind the accepted control policy')
    root = Path(manifest['run_root']).resolve()
    if root != (config.resolved_output_root() / config.experiment_name).resolve():
        raise ValueError('Acceptance root differs from configured private run')
    if store is not None and (not config.memory_dir or Path(store.directory).resolve() != Path(config.memory_dir).resolve()
                              or store.namespace_id != config.memory_namespace_id):
        raise ValueError('Accepted memory view differs from configured private store')
    inventory = json.loads(inventory_path.read_text())
    if Path(inventory['run_root']).resolve() != root:
        raise ValueError('Acceptance/task private roots differ')
    dataset = json.loads(dataset_path.read_text())
    if (dataset['protocol'] != 'frozen-l1-task-index-v1'
            or Path(dataset['dataset_root']).resolve() != config.resolved_kernelbench_root()):
        raise ValueError('Frozen/live dataset root mismatch')
    live = _l1_task_map(config.resolved_kernelbench_root())
    if [r['task_id'] for r in dataset['tasks']] != config.task_ids:
        raise ValueError('Dataset index omitted/reordered declared task coverage')
    expected = {}
    for row in dataset['tasks']:
        task_id = row['task_id'];path = Path(row['problem']).resolve()
        if live.get(task_id) != path or sha(path) != row['problem_sha256']:
            raise ValueError('Frozen task ID/problem differs from actual KernelBench index')
        expected[task_id] = (path, row['problem_sha256'])
        bindings[str(path)] = row['problem_sha256']
    for row in inventory['tasks']:
        if expected.get(row['task_id']) != (Path(row['problem']).resolve(), row['problem_sha256']):
            raise ValueError('Outcome inventory refers to a different dataset task')
    policy = json.loads(policy_path.read_text())
    budget = validate_policy(config, config.task_ids, policy,
                             max_model_input_bytes=manifest['max_model_input_bytes'])
    tasks = audit_inventory(inventory_path, manifest['task_inventory']['sha256'], config,
                            store=store, source_bridges=source_bridges)
    controls = audit_control(policy_path, manifest['policy']['sha256'])
    if not controls['complete']:
        raise ValueError('Task artifacts cannot complete a held/pending budget')
    transport = reconcile(policy_path, manifest['policy']['sha256'], root)
    ledger = json.loads(policy_path.with_suffix('.ledger.json').read_text())
    if ledger['counts']['initial_admission'] != 1:
        raise ValueError('Missing one-shot study admission')
    def actual(kind):
        return {Path(r['evidence']).resolve() for r in ledger['actions'] if r['kind'] == kind}
    process_paths = {}
    for path in root.rglob('controlled_processes/*.json'):
        raw = json.loads(path.read_text())
        if raw.get('kind') in ('optimization_verification', 'optimization_benchmark', 'optimization_reference'):
            process_paths.setdefault(raw['kind'], set()).add(path.resolve())
    for kind in ('optimization_verification', 'optimization_benchmark', 'optimization_reference'):
        if actual(kind) != process_paths.get(kind, set()):
            raise ValueError('GPU process/budget inventory mismatch: ' + kind)
    if actual('optimization_profile') != {p.resolve() for p in root.rglob('controlled_profile_*.json')}:
        raise ValueError('Profile snapshot/budget inventory mismatch')
    expected_measures, expected_finals = set(), set()
    for row, report in zip(inventory['tasks'], tasks['tasks']):
        gen_dir = Path(row.get('generation_dir') or Path(row['task_dir']) / 'timed_generation').resolve()
        state = json.loads((gen_dir / 'result.json').read_text())
        passes = sum((s.get('verification') or {}).get('verification_passes_started', 0) for s in state['slots'])
        if sum(p.is_relative_to(gen_dir) for p in actual('optimization_verification')) != passes:
            raise ValueError('Generation verification passes lack actual budgeted test processes')
        expected_measures.update(gen_dir / f"slot_{s['candidate_index']}/measurement" for s in state['slots'] if s.get('measurement'))
        if report['outcome'] != 'target_generation_failed':
            result = json.loads((Path(row['task_dir']) / 'task_result.json').read_text())
            expected_finals.add(Path(result['artifacts']['kernelagent_benchmark_result']).resolve())
    if actual('candidate_measurement') != expected_measures or actual('final_evaluation') != expected_finals:
        raise ValueError('Candidate/final measurements differ from budgeted GPU actions')
    bindings.update(tasks['bindings'])
    bindings.update(transport['request_sha256']);bindings.update(transport['jsonl_sha256'])
    bindings[str(policy_path.with_suffix('.ledger.json'))] = controls['ledger_sha256']
    if controls['ledger_sha256'] != transport['ledger_sha256']:
        raise ValueError('Control changed between acceptance checks')
    return {'protocol': 'bounded-arm-acceptance-audit-v1', 'artifact_validated': True,
            'full_release': False, 'task_ids': config.task_ids, 'budget': budget,
            'tasks': tasks, 'control': controls, 'transport': transport, 'bindings': bindings,
            'scope': 'Frozen arm artifact consistency and cost accounting; no memory efficacy/full release claim.'}
