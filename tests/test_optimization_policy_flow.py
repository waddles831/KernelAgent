import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kernelbench_runner.generation_control import OPTIMIZATION_VERSION, verification_action
from tests.test_generation_control import fixture, admitted, state
from tests.test_timed_generation import CODE


def bounded(tmp_path, monkeypatch):
    control, clock = fixture(tmp_path, protocol=OPTIMIZATION_VERSION)
    admitted(control)
    monkeypatch.setattr('kernelbench_runner.optimization_process.control', lambda: control)
    return control, clock


@pytest.mark.parametrize('stage', ['verify', 'eager', 'compiled', 'initial', 'workers'])
def test_actual_manager_cannot_accept_swallowed_hold_at_any_stage(tmp_path, monkeypatch, stage):
    from triton_kernel_agent.opt_manager import OptimizationManager
    control, _ = bounded(tmp_path, monkeypatch)
    manager = OptimizationManager(log_dir=tmp_path / 'manager', strategy='greedy',
        num_workers=1, max_rounds=2, gpu_ids=[3], gpu_name='local-test')
    methods = {'verify': '_verify_initial_kernel', 'eager': '_benchmark_pytorch_baseline',
               'compiled': '_benchmark_pytorch_compile', 'initial': '_benchmark_initial_kernel',
               'workers': '_run_workers'}
    calls = []
    for key, name in methods.items():
        def function(*args, _key=key, **kwargs):
            calls.append(_key)
            if stage == _key:control.hold('original failure')
            if _key == 'verify':return True
            if _key == 'workers':return [{'success': True, 'time_ms': 1., 'worker_id': 0}]
            return 1.
        monkeypatch.setattr(manager, name, function)
    manager.strategy.update_with_results = Mock()
    with pytest.raises(RuntimeError, match='no selection or continuation'):
        manager.run_optimization(CODE, tmp_path / 'problem.py', [])
    assert calls[-1] == stage
    manager.strategy.update_with_results.assert_not_called()
    assert state(control)['hold_reason'] == 'original failure'


@pytest.mark.parametrize('failure', ['exception', 'empty'])
def test_actual_manager_profile_failure_never_requests_worker_replacement(tmp_path, monkeypatch, failure):
    from triton_kernel_agent.opt_manager import OptimizationManager
    control, _ = bounded(tmp_path, monkeypatch)
    manager = OptimizationManager(log_dir=tmp_path / 'manager', strategy='greedy',
        num_workers=1, gpu_ids=[3], gpu_name='local-test')
    manager._mgr_profiler = SimpleNamespace(profile_kernel=Mock(
        **({'side_effect': RuntimeError('profile failed')} if failure == 'exception' else {'return_value': None})))
    manager._mgr_roofline = Mock()
    manager.worker_runner.run_workers = Mock()
    parent = SimpleNamespace(program_id='initial', kernel_code=CODE)
    with pytest.raises(RuntimeError):
        manager._run_workers([{'parent': parent}], 1, tmp_path / 'problem.py', [], 1.)
    manager.worker_runner.run_workers.assert_not_called()
    assert state(control)['status'] == 'held'


@pytest.mark.parametrize('stop', ['none', 'held', 'crashed', 'missing', 'wrong_id', 'infrastructure'])
def test_bounded_scheduler_serializes_preserves_positions_and_stops_before_next(tmp_path, monkeypatch, stop):
    from triton_kernel_agent.platform.nvidia import NvidiaWorkerRunner
    control, _ = bounded(tmp_path, monkeypatch)
    runner = NvidiaWorkerRunner(tmp_path, logging.getLogger('serial'), None, None, 'local', False, None, {})
    positions = []
    def batch(*args, _worker_index_offset, **kwargs):
        assert len(args[0]) == 1
        positions.append(_worker_index_offset)
        if stop == 'held':control.hold('worker action failed')
        if stop == 'missing':return []
        return [{'success': True, 'worker_id': 999 if stop == 'wrong_id' else _worker_index_offset,
                 **({'infrastructure_error': True} if stop == 'infrastructure' else {}),
                 **({'traceback': 'worker crashed'} if stop == 'crashed' else {})}]
    monkeypatch.setattr(runner, '_run_workers_batch', batch)
    if stop == 'none':
        results = runner.run_workers([{}, {}, {}], 2, tmp_path / 'p.py', [], 1., [], [])
        assert positions == [0, 1, 2] and [r['worker_id'] for r in results] == positions
    else:
        with pytest.raises(RuntimeError):runner.run_workers([{}, {}, {}], 2, tmp_path / 'p.py', [], 1., [], [])
        assert positions == [0] and state(control)['status'] == 'held'
    assert (tmp_path / 'bounded_worker_results_round_002_worker_000.json').exists()


def test_generation_verification_outer_scope_does_not_nest_actual_child_actions(tmp_path, monkeypatch):
    control, _ = bounded(tmp_path, monkeypatch)
    config = SimpleNamespace(generation_control_path=str(control.path), generation_control_sha256=control.expected_sha)
    with verification_action(config, tmp_path / 'outer'):
        assert state(control)['active'] is None
        # Paid correctness repair and GPU child can take sequential own leases.
        with control.action('model', 'request', api_params={'max_tokens': 1}) as record:
            record['observed_tokens'] = 1
    assert state(control)['counts']['verification'] == 0
    assert state(control)['counts']['model'] == 1


def test_ready_deadline_exhaustion_holds_before_next_action(tmp_path, monkeypatch):
    control, clock = bounded(tmp_path, monkeypatch)
    clock.value += 1001
    with pytest.raises(RuntimeError, match='deadline exhausted'):control.ready()
    assert state(control)['status'] == 'held'


@pytest.mark.parametrize('mode', ['timeout', 'missing', 'incomplete', 'held'])
def test_parent_cannot_accept_optimizer_fallback(tmp_path, monkeypatch, mode):
    from kernelbench_runner.optimization_process import check_outcome
    control, _ = bounded(tmp_path, monkeypatch)
    config = SimpleNamespace(generation_control_path=str(control.path), generation_control_sha256=control.expected_sha)
    metadata = {'optimization_stage_completed': mode in ('held', 'timeout')}
    if mode == 'held':control.hold('worker failure')
    with pytest.raises(RuntimeError):
        check_outcome(config, None if mode == 'missing' else metadata, timed_out=mode == 'timeout')
    assert state(control)['status'] == 'held'
