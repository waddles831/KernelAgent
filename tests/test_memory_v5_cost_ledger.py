import pytest
from scripts.memory_v5_cost_ledger import summarize


def test_replay_does_not_count_paid_tokens_and_retries_count_http():
    event = {'transport': {'call_id': 'a'}, 'status': 'completed', 'phase': 'generation',
             'elapsed_s': 10, 'usage': {'total_tokens': 100}}
    error = {'transport': {'call_id': 'b'}, 'status': 'error', 'elapsed_s': 20}
    transports = [{'call_id': 'a', 'attempt': 1, 'stage': 'http_request_started'},
                  {'call_id': 'a', 'attempt': 2, 'stage': 'http_request_started'},
                  {'call_id': 'c', 'attempt': 1, 'stage': 'attempt_started'}]
    report = summarize([event, event, error], transports,
                       [{'cache_hit': True, 'original_usage': [{'total_tokens': 100}]}])
    assert report['logical_calls_with_terminal_events'] == 2
    assert report['observed_usage']['total_tokens'] == 100
    assert report['http_requests_started'] == 2
    assert report['terminal_events_missing_usage'] == 1
    assert report['transport_calls_without_terminal_event'] == ['c']
    assert report['summed_logical_elapsed_s'] == 30


def test_conflicting_call_evidence_is_rejected():
    with pytest.raises(ValueError, match='Conflicting'):
        summarize([{'response_id': 'a', 'usage': {'total_tokens': 1}},
                   {'response_id': 'a', 'usage': {'total_tokens': 2}}], [], [])


def test_distillation_and_semantic_costs_counted_separately_without_replay_double_count(tmp_path):
    import json
    from scripts.memory_v5_cost_ledger import ledger
    for name, phase, tokens in [('llm_request_events', 'generation', 100),
                                 ('llm_distillation_events', 'memory_distillation', 50),
                                 ('llm_semantic_selection_events', 'memory_selection', 20)]:
        row = {'transport': {'call_id': phase}, 'phase': phase,
               'status': 'completed', 'usage': {'total_tokens': tokens}}
        (tmp_path / (name + '.jsonl')).write_text(json.dumps(row) + '\n')
    (tmp_path / 'llm_distillation_events.jsonl.cache.jsonl').write_text(
        json.dumps({'cache_hit': True, 'original_usage': [{'total_tokens': 50}]}) + '\n')
    result = ledger([tmp_path])
    assert result['observed_usage']['total_tokens'] == 170
    assert result['observed_usage_by_phase']['memory_distillation']['total_tokens'] == 50
    assert result['observed_usage_by_phase']['memory_selection']['total_tokens'] == 20
    assert result['local_response_cache_hits'] == 1
