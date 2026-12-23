import json
import logging
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.test_optimization_process_control import prepare
from tests.test_generation_control import state
from kernelbench_runner.generation_control import PATH_ENV, SHA_ENV, audit
from triton_kernel_agent.opt_worker_component.benchmarking.benchmark import Benchmark


@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('outcome', ['success', 'timeout', 'invalid', 'failed'])
def test_reference_is_isolated_bounded_seeded_and_raw_audited(tmp_path, monkeypatch, compiled, outcome):
    control, clock, _, problem = prepare(tmp_path, monkeypatch, 'optimization_reference')
    monkeypatch.setenv(PATH_ENV, str(control.path));monkeypatch.setenv(SHA_ENV, control.expected_sha)
    monkeypatch.setenv('KERNELAGENT_OPTIMIZATION_BENCHMARK_TIMEOUT_S', '10')
    monkeypatch.setattr('triton_kernel_agent.opt_worker_component.benchmarking.benchmark.prepare_pytorch_model',
                        Mock(side_effect=AssertionError('Parent touched GPU')))
    def launch(command, **kwargs):
        assert PATH_ENV not in kwargs['env'] and SHA_ENV not in kwargs['env']
        assert state(control)['active'] is not None and clock.samples == 2
        assert ('--compiled' in command) is compiled
        assert command[command.index('--seed') + 1] == '42'
        if outcome == 'timeout':raise subprocess.TimeoutExpired('reference', 10)
        output = command[command.index('--output') + 1]
        with open(output, 'w') as handle:
            json.dump({'time_ms': 2.5 if outcome == 'success' else 'inf'}, handle)
        from kernelbench_runner.generation_control import sha
        report = {'protocol': 'owned-subreaper-v1', 'status': 'cleaned', 'remaining': {},
                  'root_returncode': 1 if outcome == 'failed' else 0}
        report_path = kwargs['report_path'];report_path.write_text(json.dumps(report))
        return SimpleNamespace(returncode=report['root_returncode'], stdout='', stderr='',
            owned_process={'path': str(report_path), 'sha256': sha(report_path), 'report': report})
    runner = Mock(side_effect=launch)
    monkeypatch.setattr('triton_kernel_agent.opt_worker_component.benchmarking.benchmark.owned_reference_run', runner)
    lock = Mock();lock.acquire.return_value = True
    benchmark = Benchmark(logging.getLogger('reference'), tmp_path, lock)
    method = benchmark.benchmark_pytorch_compile if compiled else benchmark.benchmark_pytorch
    if outcome == 'success':
        assert method(problem)['time_ms'] == 2.5
        assert audit(control.path, control.expected_sha)['integrity_passed']
    else:
        with pytest.raises((ValueError, RuntimeError, subprocess.TimeoutExpired)):method(problem)
        assert state(control)['status'] == 'held'
    assert runner.call_count == 1
    lock.release.assert_called_once()
    if outcome == 'success':
        action = state(control)['actions'][-1]
        raw = json.loads(open(action['evidence']).read())
        report_path = raw['owned_process']['path']
        with open(report_path, 'a') as handle:handle.write(' ')
        with pytest.raises(ValueError, match='cleanup evidence mismatch'):
            audit(control.path, control.expected_sha)


@pytest.mark.parametrize('compiled', [False, True])
def test_reference_child_cli_dispatches_seeded_existing_routine(tmp_path, monkeypatch, compiled):
    import sys
    import torch
    import random
    import numpy as np
    from kernelbench_runner import optimization_baseline
    import triton_kernel_agent.opt_worker_component.benchmarking.benchmark as module
    monkeypatch.delenv(PATH_ENV, raising=False);monkeypatch.delenv(SHA_ENV, raising=False)
    output = tmp_path / 'reference.json'
    args = ['baseline', '--problem', str(tmp_path / 'problem.py'), '--output', str(output),
            '--warmup', '2', '--repeat', '3', '--seed', '123', '--dtype', 'float32',
            '--timing-method', 'cuda_event'] + (['--compiled'] if compiled else [])
    monkeypatch.setattr(sys, 'argv', args)
    seed = Mock()
    monkeypatch.setattr(torch, 'manual_seed', seed)
    monkeypatch.setattr(random, 'seed', Mock())
    monkeypatch.setattr(np.random, 'seed', Mock())
    seen = []
    class LocalBenchmark:
        def __init__(self, *args, **kwargs):assert kwargs['repeat'] == 3
        def benchmark_pytorch(self, problem, dtype):
            seen.append(False);assert dtype == torch.float32
            seed.assert_called_once_with(123)
            return {'time_ms': 1.5}
        def benchmark_pytorch_compile(self, problem, dtype):
            result = self.benchmark_pytorch(problem, dtype);seen[-1] = True
            return result
    monkeypatch.setattr(module, 'Benchmark', LocalBenchmark)
    optimization_baseline.main()
    assert seen == [compiled] and json.loads(output.read_text())['time_ms'] == 1.5
