import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kernelbench_runner.source_worker_audit import audit
from kernelbench_runner.timed_generation import digest
from tests.test_executable_source_slot import bridge, orchestrator
from kernel_memory.executable_candidate import choose_source
from tests.test_optimization_process_control import attach_owned


def execution(tmp_path, monkeypatch, *, passed=True, latency=5., formal_test=False):
    monkeypatch.setenv('KERNELAGENT_EVALUATION_PROTOCOL', 'semantic-v3')
    monkeypatch.setenv('KERNELAGENT_INVOCATION_PROTOCOL', 'explicit-state-v1')
    b, _ = bridge(tmp_path)
    from kernel_memory.features import extract_task_features
    problem = tmp_path / 'problem.py';problem.write_text('class Model: pass\n# torch.conv2d\n')
    b.task_features = extract_task_features(problem)
    candidate = choose_source(b)
    o = orchestrator(tmp_path, candidate, passed, latency)
    b.summary = Mock(return_value={});b.executable_source_candidate = Mock(return_value=candidate)
    o.memory_bridge = b
    tests = ['from kernelbench_runner.semantic_v3 import validate_case,cases_for\n# CALLING CONTRACT explicit-state-v1']
    if formal_test:
        from kernelbench_runner.project_test import build_kernelagent_test_source
        tests = [build_kernelagent_test_source(problem.read_text(), seed=42, evaluation_protocol='semantic-v3',
            invocation_protocol='explicit-state-v1', num_correct_trials=5)]
    success, source, _ = o.optimize_kernel('parent', problem, tests, known_kernel_time=10., max_opt_rounds=1)
    paired = tmp_path / 'paired_requests';paired.mkdir()
    (paired / 'schedule.json').write_text(json.dumps(dict(status='completed', requests=[], counts={},
        position=dict(global_round=1, worker_index=0, task_id=2), parent_sha256=digest('parent'),
        returned_kernel_sha256=digest(source), target_success=success)))
    raw_dir = tmp_path / 'controlled_processes';raw_dir.mkdir()
    def raw(kind, name, inputs, outputs, returncode):
        ownership = attach_owned(SimpleNamespace(returncode=returncode), raw_dir / (name + '.owned.json')).owned_process
        (raw_dir / (name + '.json')).write_text(json.dumps(dict(kind=kind, status='returned',
            inputs=inputs, outputs=outputs, returncode=returncode, owned_process=ownership)))
    raw('optimization_verification', 'test', {str(tmp_path / 'kernel.py'): digest(candidate['source']),
        str(tmp_path / 'test_kernel.py'): digest(tests[0])}, {}, 0 if passed else 1)
    if passed:
        kernel = tmp_path / 'artifacts/kernel_round_1.py'
        raw('optimization_benchmark', 'timing', {str(kernel): digest(candidate['source']), str(problem): digest(problem.read_text())},
            {'result': json.dumps({'kernels': {kernel.stem: {'time_ms': latency}}})}, 0)
    kwargs = dict(bridge=b, problem=problem, parent_source='parent', incumbent_time_ms=10.,
                  returned_source=source, test_code=tests)
    return kwargs, candidate


@pytest.mark.parametrize('passed,latency,outcome', [(True, 5., 'accepted'),
    (True, 20., 'rejected_no_runtime_gain'), (False, 5., 'target_verification_failed')])
def test_actual_source_loop_outcome_join_without_model_calls(tmp_path, monkeypatch, passed, latency, outcome):
    kwargs, _ = execution(tmp_path, monkeypatch, passed=passed, latency=latency)
    report = audit(tmp_path, **kwargs)
    assert report['validated'] and report['outcome'] == outcome and report['request_records'] == 0


@pytest.mark.parametrize('damage', ['prior_source', 'parent', 'test', 'model_call', 'verdict', 'winner',
                                   'latency', 'partial', 'infrastructure', 'attempt_ownership'])
def test_unqualified_changed_unproven_or_partial_source_refused(tmp_path, monkeypatch, damage):
    kwargs, candidate = execution(tmp_path, monkeypatch)
    path = tmp_path / 'artifacts/source_slot_execution.json';record = json.loads(path.read_text())
    if damage == 'prior_source':kwargs['bridge'].config.namespace_id = 'foreign'
    elif damage == 'parent':kwargs['parent_source'] = 'changed'
    elif damage == 'test':kwargs['test_code'] = ['different target contract']
    elif damage == 'model_call':(tmp_path / 'request_unexpected.json').write_text('{}')
    elif damage == 'verdict':record['verification']['passed'] = False
    elif damage == 'winner':record['returned_source'] = 'parent'
    elif damage == 'latency':record['measurement']['time_ms'] = 1.
    elif damage == 'partial':record['status'] = 'measurement_started'
    elif damage == 'attempt_ownership':record['attempt']['source_execution']['source_record_id'] = 'foreign'
    elif damage == 'infrastructure':
        raw_path = tmp_path / 'controlled_processes/test.json'
        raw = json.loads(raw_path.read_text());raw['stderr'] = 'CUDA initialization failed'
        raw_path.write_text(json.dumps(raw))
    path.write_text(json.dumps(record))
    with pytest.raises((ValueError, OSError)):
        audit(tmp_path, **kwargs)


@pytest.mark.parametrize('context', [True, False])
def test_worker_inventory_accepts_zero_calls_only_with_independent_source_context(tmp_path, monkeypatch, context):
    from kernelbench_runner.worker_inventory_audit import audit as audit_inventory
    from kernelbench_runner.optimization_pairing import payload, schedule, VERSION, CAPS
    from kernelbench_runner.generation_control import sha
    from tests.test_timed_generation import config
    log = tmp_path / 'manager';work = log / 'workers/w0/r1';work.mkdir(parents=True)
    kwargs, _ = execution(work, monkeypatch, formal_test=True)
    b = kwargs['bridge'];problem = kwargs['problem']
    c = config(tmp_path, optimize=True, model='deepseek-flash', api_base_url='https://api.deepseek.com',
        llm_retry_policy='single-attempt-v1', generation_pair_cache_dir=str(tmp_path / 'common'),
        generation_pair_id='r01', optimization_pair_protocol=VERSION,
        memory_mode='continual', memory_protocol='quality-v5', memory_namespace_id='own',
        memory_dir=str(b.store.directory), memory_source_candidate_protocol='source-slot-v1')
    position = schedule({'pairing_config': payload(c, 2)}, 1, 0)['pairing_config']
    state_path = work / 'paired_requests/schedule.json'
    state = json.loads(state_path.read_text());state.update(protocol=VERSION, caps=CAPS, position=position, local_round=1)
    state_path.write_text(json.dumps(state))
    (work / 'scheduled_input.json').write_text(json.dumps(dict(protocol='paired-worker-dispatch-v1', position=position,
        parent_id='initial', parent_source='parent', parent_sha256=digest('parent'), incumbent_time_ms=10.,
        problem_path=str(problem), problem_sha256=sha(problem), worker_id=0, global_round=1,
        gpu_id=c.gpu_id, model=c.model, cache_events=None, transport_events=None)))
    (log / 'bounded_worker_results_round_001_worker_000.json').write_text(json.dumps([
        dict(worker_id=0, success=True, parent_id='initial', kernel_code=kwargs['returned_source'])]))
    metadata = dict(optimization_stage_completed=True, round_outcomes=[dict(round=1, workers_returned=1, workers_succeeded=1)])
    if context:
        report = audit_inventory(log, c, 2, problem, metadata, source_bridge=b)
        assert report['source_slots'] == 1 and report['new_local_http_requests'] == 0
    else:
        with pytest.raises(ValueError, match='explicit configured owned-source context'):
            audit_inventory(log, c, 2, problem, metadata)
