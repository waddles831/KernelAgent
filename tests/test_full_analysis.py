import hashlib
import json

import pytest

from scripts.analyze_l1_full import analyze_full, paired_comparison, request_cost


def write_records(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))


def test_pairing_uses_same_tasks_and_keeps_regressions():
    result = paired_comparison({1: 2, 2: .5, 3: 100}, {1: 4, 2: .25, 4: 100}, [1, 2, 3, 4])
    assert result['task_ids'] == [1, 2]
    assert result['memory_speedup_ratio_geomean'] == pytest.approx(1)
    assert result['improved'] == result['regressed'] == 1
    assert paired_comparison({}, {}, [1])['memory_speedup_ratio_geomean'] is None


def test_replay_original_usage_is_not_counted_as_actual_api_cost(tmp_path):
    write_records(tmp_path / 'llm_request_events.jsonl', [
        dict(status='started', phase='generation'),
        dict(status='completed', phase='generation', usage={'prompt_tokens': 10, 'completion_tokens': 20}, content_chars=100, elapsed_s=2),
        dict(status='error', phase='generation'),
    ])
    write_records(tmp_path / 'llm_response_cache_events.jsonl', [
        dict(cache_hit=True, responses=4, original_usage=[{'prompt_tokens': 9999}]),
    ])
    result = request_cost(tmp_path)
    assert result['by_phase']['generation']['prompt_tokens'] == 10
    assert result['actual_completed_requests'] == 1
    assert result['error_events'] == 1
    assert result['replayed_responses'] == 4


def test_full_report_preserves_failures_and_uses_common_populations(tmp_path):
    # Sparse task IDs also verify that bins use positions, not the ID value.
    ids = [1, 21, 41]
    entries = []
    for optimize in (False, True):
        for memory in ('off', 'continual'):
            name = f'{optimize}_{memory}'
            config = tmp_path / f'{name}.json'
            config.write_text(json.dumps({'memory_dir': str(tmp_path / 'memory' / name)}))
            entries.append(dict(name=name, config=str(config), optimize=optimize, memory_mode=memory, gpu_id=0))
            values = [2, .5, None] if memory == 'off' else [4, .25, 3]
            write_records(tmp_path / 'experiments' / name / 'task_results.jsonl', [
                dict(task_id=t, evaluation_status='passed' if value else 'oom', speedup=value, correct=True,
                     agent_success=True, metadata={'optimization': {'success': True, 'optimized': True, 'total_rounds': 3}})
                for t, value in zip(ids, values)
            ])
    (tmp_path / 'plan.json').write_text(json.dumps(dict(task_ids=ids, runs=entries, fairness_protocol='v10')))
    manifest = dict(tasks=[dict(task_id=t, operator_group='matrix' if t != 41 else 'norm') for t in ids])
    (tmp_path / 'task_type_manifest.json').write_text(json.dumps(manifest))
    result = analyze_full(tmp_path)
    assert result['comparable_task_ids'] == [1, 21]
    assert result['all_arms_complete']
    assert result['arms']['False_off']['statuses'] == {'passed': 2, 'oom': 1}
    assert result['arms']['False_off']['success_fraction_planned'] == pytest.approx(2/3)
    assert result['arms']['False_off']['correctness_passed_count'] == 3
    assert result['arms']['False_off']['oom_after_correctness_task_ids'] == [41]
    assert result['strata']['position']['1-20'] == ids
    pair = result['memory_comparisons']['O-']
    assert pair['four_arm_common_valid']['memory_speedup_ratio_geomean'] == pytest.approx(1)
    assert pair['operator']['norm']['pairwise_valid']['n'] == 0
    assert pair['operator']['norm']['minus_statuses'] == {'oom': 1}
    (tmp_path/'False_continual_health.json').write_text(json.dumps({'runner_pid':123}))
    boundary = tmp_path/'allocator_probe'/'boundary.json'
    boundary.parent.mkdir()
    boundary.write_text(json.dumps({'runner_pid':123,'events':[
        {'event':'runner_dispatch_stopped_current_children_continue','utc':'2026-10-20T00:00:00+00:00'},
        {'event':'existing_children_finished','utc':'2026-10-20T00:00:04+00:00'},
        {'event':'runner_resumed','utc':'2026-10-20T00:00:10+00:00'}]}))
    pauses = analyze_full(tmp_path)['arms']['False_continual']['cost']['diagnostic_pauses']
    assert pauses[0]['dispatch_pause_s'] == 10
    assert pauses[0]['observed_post_child_gap_s'] == 6
    assert analyze_full(tmp_path)['arms']['False_off']['cost'].get('diagnostic_pauses',[]) == []
    manifest['tasks'].pop()
    (tmp_path / 'task_type_manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='exactly once'):
        analyze_full(tmp_path)


def test_common_start_coverage_keeps_valid_control_when_treated_endpoint_times_out(tmp_path):
    from kernelbench_runner.config import COMMON_START_OPTIMIZER_ADOPTION
    from scripts.analyze_memory_v5_online import _primary_arm_rows

    source = 'shared_incumbent'
    common = tmp_path / 'common.json'
    common.write_text(json.dumps({'binding': {'kernel_sha256': source},
                                  'initial_state': {'initial_kernel_ms': 2.0}}))
    diagnosis = hashlib.sha256(common.read_bytes()).hexdigest()
    evaluation = tmp_path / 'control.json'
    evaluation.write_text(json.dumps({'correct': True, 'candidate_latency_ms': 2.0}))
    shared = {'ordinary_incumbent_sha256': source, 'retained_ratio': 1.0, 'adopted': False,
              'branch_evidence': {'common_start_sha256': diagnosis, 'start_internal_ms': 2.0}}
    control = dict(shared, final_evaluation={
        'evaluation_status': 'passed', 'correct': True, 'candidate_latency_ms': 2.0,
        'path': str(evaluation), 'sha256': hashlib.sha256(evaluation.read_bytes()).hexdigest(),
        'endpoint_sha256': source,
    })
    treated = dict(shared, protocol=COMMON_START_OPTIMIZER_ADOPTION, common_start_path=str(common),
                   common_start_sha256=diagnosis, common_start_control=control)
    outcomes = _primary_arm_rows({'arm': 'paired'}, [
        {'task_id': 33, 'evaluation_status': 'evaluation_timeout', 'correct': None,
         'metadata': {'protected_continuation': treated}},
    ], None)
    assert outcomes['memory_off'][0]['candidate_latency_ms'] == 1.0
    assert outcomes['memory_on'][0]['candidate_latency_ms'] is None
