import json

import pytest

from kernelbench_runner.worker_inventory_audit import audit
from kernelbench_runner.optimization_pairing import State
from kernelbench_runner.generation_control import sha
from tests.test_optimization_pairing import setup
from tests.test_timed_generation import CODE


def inventory(tmp_path, monkeypatch):
    provider, _, arm = setup(tmp_path, monkeypatch)
    config, template = arm('source', task=17)
    log = tmp_path / 'manager';work = log / 'workers/w0/r1';work.mkdir(parents=True)
    problem = tmp_path / 'problem.py';problem.write_text('synthetic problem')
    state = State(template.value, 0, work);state.begin(CODE, 1);state.local_round(1)
    state.provider(provider, 'candidate').get_response(config.model, [], phase='optimization')
    state.finish((True, CODE, {}))
    dispatch = dict(protocol='paired-worker-dispatch-v1', position=template.value,
        parent_id='initial', parent_source=CODE, parent_sha256=template.data['parent_sha256'],
        problem_path=str(problem), problem_sha256=sha(problem), worker_id=0, global_round=1,
        gpu_id=config.gpu_id, model=config.model, bottleneck_id=1,
        cache_events=str(tmp_path / 'source/llm_response_cache_events.jsonl'),
        transport_events=str(tmp_path / 'source/llm_request_events_transport.jsonl'))
    (work / 'scheduled_input.json').write_text(json.dumps(dispatch))
    result_path = log / 'bounded_worker_results_round_001_worker_000.json'
    result_path.write_text(json.dumps([dict(worker_id=0, success=True, kernel_code=CODE, parent_id='initial')]))
    metadata = dict(optimization_stage_completed=True,
        round_outcomes=[dict(round=1, workers_returned=1, workers_succeeded=1)])
    return log, config, problem, metadata, work, result_path


def test_manager_dispatch_worker_return_and_real_request_origin_join(tmp_path, monkeypatch):
    log, config, problem, metadata, _, _ = inventory(tmp_path, monkeypatch)
    report = audit(log, config, 17, problem, metadata)
    assert report['validated'] and report['workers'] == 1 and report['new_local_http_requests'] == 1


@pytest.mark.parametrize('damage', ['parent', 'task', 'gpu', 'problem', 'return', 'missing',
                                   'extra', 'success', 'count', 'round', 'held'])
def test_changed_missing_or_unplanned_worker_evidence_refused(tmp_path, monkeypatch, damage):
    log, config, problem, metadata, work, result_path = inventory(tmp_path, monkeypatch)
    path = work / 'scheduled_input.json';dispatch = json.loads(path.read_text())
    if damage == 'parent':dispatch['parent_source'] += 'changed'
    elif damage == 'task':dispatch['position']['task_id'] = 18
    elif damage == 'gpu':dispatch['gpu_id'] = 999
    elif damage == 'problem':problem.write_text('changed')
    elif damage == 'return':
        result = json.loads(result_path.read_text());result[0]['kernel_code'] = 'changed'
        result_path.write_text(json.dumps(result))
    elif damage == 'missing':result_path.unlink()
    elif damage == 'extra':(log / 'scheduled_input.json').write_text('{}')
    elif damage == 'success':metadata['round_outcomes'][0]['workers_succeeded'] = 0
    elif damage == 'count':metadata['round_outcomes'][0]['workers_returned'] = 99
    elif damage == 'round':metadata['round_outcomes'][0]['round'] = 2
    elif damage == 'held':metadata['optimization_stage_completed'] = False
    path.write_text(json.dumps(dispatch))
    with pytest.raises((ValueError, OSError)):
        audit(log, config, 17, problem, metadata)
