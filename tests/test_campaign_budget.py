import json
import pytest
from kernelbench_runner.campaign_budget import check_task_boundary


def test_budget_stop_preserves_prefix_and_blocks_next_task(tmp_path):
    prefix = tmp_path / 'task_results.jsonl'
    prefix.write_text('{"task_id": 1}\n')
    stop = tmp_path / 'stop.json'
    check_task_boundary(stop, tmp_path, 2)
    stop.write_text('{"observed_tokens": 120000001}')
    with pytest.raises(RuntimeError, match='task boundary'):
        check_task_boundary(stop, tmp_path, 2)
    assert prefix.read_text() == '{"task_id": 1}\n'
    assert json.loads((tmp_path / 'campaign_stop.json').read_text())['next_task'] == 2


def test_partial_stop_request_still_stops(tmp_path):
    stop = tmp_path / 'stop.json'
    stop.write_text('{')
    with pytest.raises(RuntimeError):
        check_task_boundary(stop, tmp_path, 1)
    check_task_boundary(None, tmp_path, 1)


def test_aggregate_guard_counts_recovery_calls_once_and_holds_at_limit(tmp_path):
    from scripts.run_memory_v5_full import enforce_observed_budget
    for directory in ('experiments/first', 'attempts/first/attempt_0001'):
        path = tmp_path / directory
        path.mkdir(parents=True)
        event = {'transport': {'call_id': 'same-paid-call'}, 'phase': 'generation',
                 'status': 'completed', 'usage': {'total_tokens': 100}}
        (path / 'llm_request_events.jsonl').write_text(json.dumps(event) + '\n')
    assert not enforce_observed_budget(tmp_path, 101)
    assert not (tmp_path / 'stop_after_task.json').exists()
    assert enforce_observed_budget(tmp_path, 100)
    assert json.loads((tmp_path / 'observed_cost_live.json').read_text())['observed_usage']['total_tokens'] == 100
    assert json.loads((tmp_path / 'campaign_hold.json').read_text())['automatic_restart_allowed'] is False
