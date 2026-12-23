"""Read qualified final code from the current owned recovery lineage only."""
import copy
import hashlib
from pathlib import Path
from kernel_memory.ownership import owner

VERSION = 'qualified-final-source-v1'


def lineage_roots(store):
    directory = Path(store.directory).resolve()
    roots = []
    seen = set()
    expected_arm = None
    expected_origin = None
    recovery_destination = None
    while directory:
        if directory in seen or len(seen) >= 64:
            raise ValueError('Invalid memory recovery lineage')
        seen.add(directory)
        manifest = owner(directory, store.namespace_id)
        if expected_arm is None:
            expected_arm = manifest['origin_experiment_name']
            expected_origin = manifest.get('origin_run_dir')
        if manifest['origin_experiment_name'] != expected_arm:
            raise ValueError('Foreign arm in source-code lineage')
        if manifest.get('origin_run_dir') != expected_origin:
            raise ValueError('Foreign origin in source-code lineage')
        if recovery_destination and manifest.get('authorized_recovery_run_dir') != str(recovery_destination):
            # Original empty run stores cannot pre-authorize future checkpoints.
            # Only the exact original root may terminate this same-owner chain;
            # intermediate recovery checkpoints still require destination binding.
            original_root = (manifest.get('initially_empty') is True
                             and manifest.get('inherited_from') is None
                             and manifest.get('authorized_recovery_run_dir') is None
                             and str(directory.parent) == expected_origin)
            if not original_root:
                raise ValueError('Unauthorized source-code recovery lineage')
        roots.append(directory.parent)
        previous = manifest.get('inherited_from')
        recovery_destination = directory.parent
        directory = Path(previous).resolve() if previous else None
    return roots


def attach_final_sources(store, items, current_task_id, *, prior_task_ids=None):
    """Return copies; no writes, imported records or source-code truncation."""
    output = copy.deepcopy(items)
    finals = [i for i in output if i.get('kind') == 'task_result']
    if not finals:
        return output
    records = {r['record_id']: r for r in store.read_task_results()}
    roots = lineage_roots(store)
    for item in finals:
        record = records.get(item['source_id'])
        if (not record or item.get('memory_namespace_id') != store.namespace_id
                or record.get('memory_namespace_id') != store.namespace_id
                or type(record.get('task_id')) is not int
                or record['task_id'] == current_task_id
                or (record['task_id'] not in prior_task_ids if prior_task_ids is not None else record['task_id'] >= current_task_id)
                or item.get('source_task_ids') != [record['task_id']]
                or record.get('verification_passed') is not True
                or record.get('verification_contract') != 'semantic-v3'):
            raise ValueError('Unqualified final source implementation')
        expected = (record.get('code_evidence') or {}).get('sha256')
        if not expected or expected != (item.get('code_evidence') or {}).get('sha256'):
            raise ValueError('Final source evidence hash mismatch')
        evidence = {'version': VERSION, 'source_sha256': expected,
                    'source_record_id': record['record_id'], 'source_task_id': record['task_id'],
                    'scope': 'Complete qualified source implementation, not proof of invocation, selected configuration, target compatibility or causal gain.'}
        path = (record.get('artifacts') or {}).get('kernel_function')
        if not path:
            item['source_implementation'] = dict(evidence, status='unavailable', reason='no_source_artifact')
            continue
        path = Path(path).resolve()
        if not any(path.is_relative_to(root) for root in roots):
            raise ValueError('Final source artifact outside owned lineage')
        if not path.is_file():
            item['source_implementation'] = dict(evidence, status='unavailable', reason='source_artifact_missing')
            continue
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError('Final source artifact changed')
        item['source_implementation'] = dict(evidence, status='complete', source=raw.decode('utf-8'))
    return output
