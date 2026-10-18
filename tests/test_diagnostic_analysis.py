from scripts.analyze_l1_diagnostic import summarize_arm


def test_fallback_pass_is_not_optimization_benefit():
    records = [dict(task_id=5, agent_success=True, evaluation_status='passed', speedup=2.0,
                    metadata={'optimization': {'success': False, 'optimized': False}})]
    report = summarize_arm(records, optimize=True)
    assert report['statuses'] == {'passed': 1}
    assert report['incomplete_optimization_task_ids'] == [5]
    assert report['geomean_valid_speedup'] is None


def test_geomean_does_not_count_oom_or_failed_stages():
    report = summarize_arm([
        dict(task_id=1, evaluation_status='passed', speedup=2.0),
        dict(task_id=5, evaluation_status='passed', speedup=0.5),
        dict(task_id=40, evaluation_status='oom', speedup=None),
    ], optimize=False)
    assert report['geomean_valid_speedup'] == 1.0
    assert report['valid_performance_task_ids'] == [1, 5]


def test_unchanged_kernel_is_not_optimization_gain_even_if_final_speedup_high():
    report = summarize_arm([dict(task_id=1, agent_success=True, evaluation_status='passed', speedup=2.0,
        metadata={'optimization': {'success': True, 'optimized': True, 'kernel_changed': False,
                                  'runtime_improved': True, 'optimizer_speedup_vs_initial': 1.1,
                                  'total_rounds': 3}})], optimize=True)
    assert report['optimization_gain_task_ids'] == []
    assert report['optimization_unchanged_task_ids'] == [1]
    assert report['tasks'][0]['optimization_rounds'] == 3
    assert report['tasks'][0]['final_speedup_vs_compile'] == 2.0
    assert report['tasks'][0]['optimizer_speedup_vs_initial'] == 1.1
