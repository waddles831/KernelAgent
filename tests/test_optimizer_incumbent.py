"""Rejected mutations must preserve the verified and measured search incumbent."""
import logging
from unittest.mock import Mock

import pytest

from triton_kernel_agent.opt_manager import OptimizationManager
from triton_kernel_agent.opt_worker_component.searching.history.json_db import JSONProgramDatabase
from triton_kernel_agent.opt_worker_component.searching.strategy.greedy import GreedyStrategy
from triton_kernel_agent.opt_worker_component.searching.strategy.beam_search import BeamSearchStrategy


@pytest.mark.parametrize('strategy_cls', [GreedyStrategy, BeamSearchStrategy])
@pytest.mark.parametrize('worker_result', [
    {'worker_id': 0, 'success': False, 'error': 'Malformed LLM kernel response: truncated Python'},
    {'worker_id': 0, 'success': True, 'kernel_code': 'slower', 'time_ms': 12.0},
    {'worker_id': 0, 'success': True, 'kernel_code': 'faster', 'time_ms': 5.0},
])
def test_manager_keeps_measured_incumbent(monkeypatch, tmp_path, strategy_cls, worker_result):
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    manager = OptimizationManager.__new__(OptimizationManager)
    manager.max_rounds = 1
    manager.logger = logging.getLogger('incumbent-test')
    manager.database = JSONProgramDatabase(tmp_path / 'db.json')
    manager.strategy = strategy_cls(database=manager.database, **(
        {"num_top_kernels": 1, "num_bottlenecks": 1} if strategy_cls is BeamSearchStrategy else {}))
    manager._verify_initial_kernel = Mock(return_value=True)
    manager._benchmark_pytorch_baseline = Mock(return_value=20.0)
    manager._benchmark_pytorch_compile = Mock(return_value=20.0)
    manager._benchmark_initial_kernel = Mock(return_value=10.0)
    manager._run_workers = Mock(return_value=[worker_result])
    manager._write_memory_evidence = Mock(return_value={})
    result = manager.run_optimization('initial code', tmp_path / 'problem.py', 'test')
    expected = 'faster' if worker_result.get('time_ms', 99) < 10 else 'initial code'
    assert result['success']
    assert result['kernel_code'] == expected
    assert result['best_time_ms'] == (5.0 if expected == 'faster' else 10.0)
    assert manager.database.get_program('initial').metrics.time_ms == 10
    assert result['round_outcomes'][0]['workers_succeeded'] == int(worker_result['success'])


@pytest.mark.parametrize('latency', [float('inf'), float('nan'), 0, -1])
def test_unmeasured_incumbent_still_fails(monkeypatch, tmp_path, latency):
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    manager = OptimizationManager.__new__(OptimizationManager)
    manager.max_rounds = 1
    manager.logger = logging.getLogger('incumbent-test')
    manager.database = JSONProgramDatabase(tmp_path / 'db.json')
    manager.strategy = GreedyStrategy(database=manager.database)
    manager._verify_initial_kernel = Mock(return_value=True)
    manager._benchmark_pytorch_baseline = Mock(return_value=20.0)
    manager._benchmark_pytorch_compile = Mock(return_value=20.0)
    manager._benchmark_initial_kernel = Mock(return_value=latency)
    manager._run_workers = Mock()
    manager._write_memory_evidence = Mock(return_value={})
    result = manager.run_optimization('initial code', tmp_path / 'problem.py', 'test')
    assert not result['success']
    assert 'finite positive' in result['error']
    manager._run_workers.assert_not_called()


def test_worker_crash_does_not_become_successful_no_gain(monkeypatch, tmp_path):
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    manager = OptimizationManager.__new__(OptimizationManager)
    manager.max_rounds = 1
    manager.logger = logging.getLogger('incumbent-test')
    manager.database = JSONProgramDatabase(tmp_path / 'db.json')
    manager.strategy = GreedyStrategy(database=manager.database)
    manager._verify_initial_kernel = Mock(return_value=True)
    manager._benchmark_pytorch_baseline = Mock(return_value=20.0)
    manager._benchmark_pytorch_compile = Mock(return_value=20.0)
    manager._benchmark_initial_kernel = Mock(return_value=10.0)
    manager._run_workers = Mock(return_value=[{'success': False, 'error': 'missing dependency', 'traceback': 'Traceback...'}])
    manager._write_memory_evidence = Mock(return_value={})
    with pytest.raises(RuntimeError, match='worker crashed'):
        manager.run_optimization('initial code', tmp_path / 'problem.py', 'test')
