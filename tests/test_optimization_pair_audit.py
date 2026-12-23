import json

import pytest

from kernelbench_runner.optimization_pair_audit import audit
from tests.test_optimization_pairing import setup
from tests.test_timed_generation import CODE


def produce(tmp_path, monkeypatch):
    provider, calls, arm = setup(tmp_path, monkeypatch)
    results = []
    for name in ('minus', 'plus'):
        config, state = arm(name)
        for phase in ('optimization', 'refinement', 'refinement'):
            state.provider(provider, 'candidate').get_response(
                config.model, [{'role': 'user', 'content': 'same'}], phase=phase)
        state.finish((True, CODE, {}))
        transport = tmp_path / name / 'llm_request_events_transport.jsonl'
        kwargs = dict(expected_position=state.value, parent_source=CODE,
                      returned_source=CODE,
                      cache_events=tmp_path / name / 'llm_response_cache_events.jsonl',
                      transport_events=transport)
        results.append((state, kwargs))
    return results


def test_complete_producer_consumer_and_distinct_refinement_audits(tmp_path, monkeypatch):
    results = produce(tmp_path, monkeypatch)
    reports = [audit(state.directory, **kwargs) for state, kwargs in results]
    assert [r['new_local_http_requests'] for r in reports] == [3, 0]
    assert [r['paired_replays'] for r in reports] == [0, 3]


def test_zero_call_completion_is_not_source_execution_evidence(tmp_path, monkeypatch):
    _, _, arm = setup(tmp_path, monkeypatch)
    _, state = arm('zero')
    state.finish((True, CODE, {}))
    cache = tmp_path / 'cache.jsonl';cache.touch()
    transport = tmp_path / 'transport.jsonl';transport.touch()
    with pytest.raises(ValueError, match='explicit source execution'):
        audit(state.directory, expected_position=state.value, parent_source=CODE,
              returned_source=CODE, cache_events=cache, transport_events=transport)


@pytest.mark.parametrize('damage', ['held', 'count', 'ordinal', 'position', 'output',
                                   'extra', 'reply', 'scope', 'protocol', 'fake_http'])
def test_audit_rejects_tampering_and_incomplete_outcomes(tmp_path, monkeypatch, damage):
    results = produce(tmp_path, monkeypatch)
    state, kwargs = results[1]
    data = json.loads(state.path.read_text())
    path = state.directory / 'candidate/optimization/request_0.json'
    record = json.loads(path.read_text())
    if damage == 'held':data['status'] = 'held'
    elif damage == 'count':data['counts']['candidate/optimization'] = 2
    elif damage == 'ordinal':data['requests'][0]['ordinal'] = 1
    elif damage == 'position':kwargs['expected_position'] = dict(state.value, task_id=2)
    elif damage == 'output':kwargs['returned_source'] = 'changed'
    elif damage == 'extra':(state.directory / 'request_99.json').write_text('{}')
    elif damage == 'reply':record['reply']['content'] += 'changed'
    elif damage == 'scope':record['request']['paired_scope']['global_round'] = 2
    elif damage == 'protocol':
        origin = record['request']['paired_origin']
        value = json.loads(open(origin).read());value['protocol'] = 'replicate-task-slot-request-pair-v1'
        with open(origin, 'w') as handle:json.dump(value, handle)
    elif damage == 'fake_http':
        call_id = record['reply']['request_metadata']['transport']['call_id']
        kwargs['transport_events'].write_text(json.dumps({'call_id': call_id, 'stage': 'http_request_started'}) + '\n')
    state.path.write_text(json.dumps(data));path.write_text(json.dumps(record))
    with pytest.raises(ValueError):audit(state.directory, **kwargs)
