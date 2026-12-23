"""Audit zero-model owned-source execution against qualified prior memory."""
import json
import math
from pathlib import Path

from kernel_memory.executable_candidate import choose_source
from kernel_memory.features import extract_task_features
from utils.owned_subprocess import verify as verify_ownership
from .generation_control import sha
from .timed_generation import digest, INFRA_MARKERS


def audit(workdir, *, bridge, problem, parent_source, incumbent_time_ms, returned_source, test_code):
    workdir, problem = Path(workdir).resolve(), Path(problem).resolve()
    path = workdir / 'artifacts/source_slot_execution.json'
    record = json.loads(path.read_text())
    candidate = choose_source(bridge)
    if candidate is None:
        raise ValueError('No independently qualified owned prior source')
    if (bridge.task_features != extract_task_features(problem)
            or record['selection_context'] != dict(task_id=bridge.task_id,
                task_features=bridge.task_features, compatibility=bridge.compatibility)):
        raise ValueError('Source selection context differs from actual target/frozen compatibility')
    if (record['protocol'] != 'source-worker-execution-v1' or record['status'] != 'completed'
            or record['source'] != candidate['source'] or record['source_execution'] != candidate['execution']
            or record['parent_source'] != parent_source or record['incumbent_time_ms'] != incumbent_time_ms
            or not math.isfinite(incumbent_time_ms) or incumbent_time_ms <= 0
            or record['problem_sha256'] != sha(problem) or record['test_code'] != test_code
            or record['max_refine_attempts'] != 0 or record['verification_contract'] != 'semantic-v3'
            or record['invocation_protocol'] != 'explicit-state-v1'):
        raise ValueError('Owned source execution/parent/target/contract mismatch')
    state = json.loads((workdir / 'paired_requests/schedule.json').read_text())
    if (state['status'] != 'completed' or type(state['target_success']) is not bool or state['requests'] or state['counts']
            or list(workdir.rglob('request_*.json')) or state['position']['global_round'] != 1
            or state['position']['worker_index'] != 0 or state['position']['task_id'] != bridge.task_id
            or state['parent_sha256'] != digest(parent_source)
            or state['returned_kernel_sha256'] != digest(returned_source)):
        raise ValueError('Zero-call source worker has missing/extra model activity or invalid scope')
    source_sha = digest(candidate['source'])
    verification = record['verification']
    attempt = record['attempt']
    if (verification['checked_sha256'] != source_sha or type(verification['passed']) is not bool
            or attempt['candidate_origin'] != 'qualified_memory_source'
            or attempt['candidate_source'] != candidate['source'] or attempt['parent_source'] != parent_source
            or attempt['timing_reference_source'] != parent_source or attempt['time_before_ms'] != incumbent_time_ms
            or attempt['passed_verification'] != verification['passed']
            or attempt['verification_test_sha256'] != digest(test_code[0])
            or state['target_success'] != verification['passed']):
        raise ValueError('Source verification/attempt/worker return mismatch')
    processes = []
    bindings = {str(path): sha(path), str(workdir / 'paired_requests/schedule.json'): sha(workdir / 'paired_requests/schedule.json')}
    for raw_path in workdir.rglob('controlled_processes/*.json'):
        raw = json.loads(raw_path.read_text())
        if raw.get('kind') not in ('optimization_verification', 'optimization_benchmark'):
            continue
        if raw['status'] != 'returned':
            raise ValueError('Unresolved source subprocess outcome')
        if any(marker in (str(raw.get('stdout', '')) + str(raw.get('stderr', ''))).lower() for marker in INFRA_MARKERS):
            raise ValueError('Source subprocess infrastructure failure is not a target rejection')
        verify_ownership(raw['owned_process'], returncode=raw['returncode'])
        bindings[str(raw_path)] = sha(raw_path)
        bindings[raw['owned_process']['path']] = raw['owned_process']['sha256']
        processes.append(raw)
    tests = [r for r in processes if r['kind'] == 'optimization_verification']
    timings = [r for r in processes if r['kind'] == 'optimization_benchmark']
    if not 1 <= len(tests) <= len(test_code) or (verification['passed'] and len(tests) != len(test_code)):
        raise ValueError('Source test subprocess inventory incomplete or repeated')
    seen_tests = set()
    for raw in tests:
        if raw['inputs'].get(str(workdir / 'kernel.py')) != source_sha:
            raise ValueError('Source subprocess executed different kernel')
        matches = [i for i, code in enumerate(test_code) if any(value == digest(code) for key, value in raw['inputs'].items()
                    if key != str(workdir / 'kernel.py'))]
        if len(matches) != 1 or matches[0] in seen_tests:
            raise ValueError('Source subprocess test differs from frozen target contract')
        seen_tests.add(matches[0])
    if verification['passed'] != all(r['returncode'] == 0 for r in tests):
        raise ValueError('Source subprocess verdict differs from attempt')
    outcome = attempt['source_execution']['outcome']
    if {k: v for k, v in attempt['source_execution'].items() if k != 'outcome'} != candidate['execution']:
        raise ValueError('Attempt source ownership changed')
    if not verification['passed']:
        if timings or outcome != 'target_verification_failed' or attempt['is_improvement']:
            raise ValueError('Rejected source received timing or false adoption')
        expected = parent_source
    else:
        if len(timings) != 1 or timings[0]['returncode'] != 0:
            raise ValueError('Source timing unresolved, missing or repeated')
        raw = timings[0]
        kernel = workdir / 'artifacts/kernel_round_1.py'
        if raw['inputs'].get(str(kernel)) != source_sha or raw['inputs'].get(str(problem)) != sha(problem):
            raise ValueError('Source timing input differs from qualified code/target')
        values = [json.loads(value)['kernels'][kernel.stem]['time_ms'] for value in raw['outputs'].values() if value]
        measured = record['measurement']['time_ms']
        if (len(values) != 1 or values[0] != measured or type(measured) not in (int, float)
                or not math.isfinite(measured) or measured <= 0 or attempt['time_after_ms'] != measured):
            raise ValueError('Source timing differs from raw finite target measurement')
        improved = measured < incumbent_time_ms
        if (attempt['is_improvement'] is not improved
                or outcome != ('accepted' if improved else 'rejected_no_runtime_gain')):
            raise ValueError('Source acceptance rule differs from actual target latency')
        expected = candidate['source'] if improved else parent_source
    if record['returned_source'] != expected or returned_source != expected:
        raise ValueError('Source worker returned an unproven winner')
    return {'protocol': 'owned-source-worker-audit-v1', 'validated': True, 'outcome': outcome,
            'request_records': 0, 'new_local_http_requests': 0, 'paired_replays': 0, 'bindings': bindings,
            'scope': 'Owned unchanged source target execution; qualification alone is not memory-policy benefit.'}
