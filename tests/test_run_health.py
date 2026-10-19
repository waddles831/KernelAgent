from scripts.monitor_l1_run import audit, audit_logs


def config(**overrides):
    return dict(task_ids=[1, 2, 3], optimize=False, memory_mode='off', **overrides)


def test_infrastructure_failure_stops_immediately():
    records = [dict(task_id=1, evaluation_status='generation_failed',
                    error="Using SOCKS proxy, but the 'socksio' package is not installed")]
    assert 'Infrastructure failure' in audit(records, config())


def test_candidate_failure_and_oom_are_outcomes():
    records = [dict(task_id=1, evaluation_status='incorrect'),
               dict(task_id=2, evaluation_status='oom')]
    assert audit(records, config()) is None


def test_invalid_speedup_and_order_are_rejected():
    records = [dict(task_id=1, evaluation_status='passed', speedup=float('nan'))]
    assert 'Invalid speedup' in audit(records, config())
    assert 'order/coverage' in audit([dict(task_id=2)], config())


def test_memory_ingestion_failure_is_not_silenced():
    record = dict(task_id=1, metadata=dict(memory=dict(error='write failed')))
    assert 'Memory ingestion failed' in audit([record], config())


def test_repeated_generation_failure_stops():
    records = [dict(task_id=i, evaluation_status='generation_failed') for i in (1, 2, 3)]
    assert 'Three consecutive' in audit(records, config())


def test_mock_fallback_detected_before_task_completion(tmp_path):
    logs = tmp_path / 'logs' / '001_task'
    logs.mkdir(parents=True)
    (logs / 'kernelagent.log').write_text('Generating 4 seeds (mock implementation)')
    assert 'mock implementation' in audit_logs(tmp_path)


def test_missing_optimizer_metadata_does_not_silently_pass():
    record = dict(task_id=1, agent_success=True, evaluation_status='incorrect', metadata={})
    settings = config()
    settings['optimize'] = True
    assert 'missing successful optimizer result' in audit([record], settings)


def test_unchanged_but_successful_optimization_is_valid():
    record = dict(task_id=1, agent_success=True, evaluation_status='incorrect',
                  metadata={'optimization': {'success': True, 'optimized': True, 'kernel_changed': False}})
    settings = config()
    settings['optimize'] = True
    assert audit([record], settings) is None


def test_wrapped_provider_failure_stops_before_three_tasks():
    record = dict(task_id=1, evaluation_status='generation_failed', error='no kernel',
                  metadata={'kernelagent': {'infrastructure_error': True, 'error': 'request timed out'}})
    assert 'Infrastructure failure' in audit([record], config())
