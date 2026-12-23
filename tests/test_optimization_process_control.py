import json
import logging
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kernelbench_runner.generation_control import OPTIMIZATION_VERSION, audit
from tests.test_generation_control import fixture, admitted, state


def attach_owned(result, report_path):
    from kernelbench_runner.generation_control import sha
    report = {'protocol': 'owned-subreaper-v1', 'status': 'cleaned', 'remaining': {},
              'root_returncode': result.returncode}
    report_path.write_text(json.dumps(report))
    result.owned_process = {'path': str(report_path), 'sha256': sha(report_path), 'report': report}
    return result


def prepare(tmp_path, monkeypatch, kind):
    control, clock = fixture(tmp_path, protocol=OPTIMIZATION_VERSION,
        extra_actions={kind: {'cap': 1, 'wall_s': 100, 'gpu': True}})
    admitted(control)
    monkeypatch.setattr('kernelbench_runner.optimization_process.control', lambda: control)
    def owned(command, *, report_path, **kwargs):
        result = subprocess.run(command, **kwargs)
        return attach_owned(result, report_path)
    monkeypatch.setattr('utils.owned_subprocess.run', owned)
    kernel = tmp_path / 'kernel.py';kernel.write_text('def kernel_function(x): return x\n')
    problem = tmp_path / 'problem.py';problem.write_text('')
    return control, clock, kernel, problem


@pytest.mark.parametrize('kind', ['optimization_benchmark', 'optimization_verification'])
def test_process_admission_preserves_target_failure_and_rejects_replacement(tmp_path, monkeypatch, kind):
    from kernelbench_runner.optimization_process import run
    control, clock, kernel, problem = prepare(tmp_path, monkeypatch, kind)
    def execute(*args, **kwargs):
        assert clock.samples == 2 and state(control)['counts'][kind] == 1
        return SimpleNamespace(returncode=1, stdout='candidate mismatch', stderr='assert failed')
    runner = Mock(side_effect=execute)
    result = run(runner, ['local'], kind=kind, directory=tmp_path / 'evidence',
                 inputs=(kernel, problem), timeout=10)
    assert result.returncode == 1 and state(control)['status'] == 'running'
    assert audit(control.path, control.expected_sha)['integrity_passed']
    with pytest.raises(RuntimeError, match='capacity'):
        run(runner, ['local'], kind=kind, directory=tmp_path / 'evidence', timeout=10)
    assert runner.call_count == 1 and clock.samples == 2


def test_actual_benchmark_timeout_propagates_holds_and_releases_lock(tmp_path, monkeypatch):
    from triton_kernel_agent.opt_worker_component.benchmarking import benchmark as module
    control, clock, kernel, problem = prepare(tmp_path, monkeypatch, 'optimization_benchmark')
    monkeypatch.setenv('KERNELAGENT_OPTIMIZATION_BENCHMARK_TIMEOUT_S', '10')
    launch = Mock(side_effect=subprocess.TimeoutExpired('local', 10, output=b'partial'))
    monkeypatch.setattr(module.subprocess, 'run', launch)
    lock = Mock();lock.acquire.return_value = True
    bench = module.Benchmark(logging.getLogger('bounded'), tmp_path, lock)
    with pytest.raises(subprocess.TimeoutExpired):bench.benchmark_kernel(kernel, problem)
    assert clock.samples == 2 and launch.call_count == 1 and state(control)['status'] == 'held'
    lock.release.assert_called_once()
    evidence = json.loads(Path(state(control)['actions'][-1]['evidence']).read_text())
    assert evidence['stdout'] == 'partial' and evidence['status'] == 'failed'


@pytest.mark.parametrize('mode', ['success', 'malformed', 'target_failure'])
def test_actual_benchmark_result_validation_and_saved_output(tmp_path, monkeypatch, mode):
    from triton_kernel_agent.opt_worker_component.benchmarking import benchmark as module
    control, _, kernel, problem = prepare(tmp_path, monkeypatch, 'optimization_benchmark')
    monkeypatch.setenv('KERNELAGENT_OPTIMIZATION_BENCHMARK_TIMEOUT_S', '10')
    def launch(*args, **kwargs):
        if mode != 'target_failure':
            (tmp_path / 'benchmark_results.json').write_text(json.dumps(
                {'kernels': {'kernel': {'time_ms': 1.25}}} if mode == 'success' else {}))
        return SimpleNamespace(returncode=1 if mode == 'target_failure' else 0,
                               stdout='', stderr='candidate failed')
    monkeypatch.setattr(module.subprocess, 'run', launch)
    monkeypatch.setattr(module, 'ptx_hash_from_cache', lambda path: None)
    lock = Mock();lock.acquire.return_value = True
    bench = module.Benchmark(logging.getLogger('bounded'), tmp_path, lock)
    if mode == 'malformed':
        with pytest.raises(ValueError, match='finite positive'):bench.benchmark_kernel(kernel, problem)
        assert state(control)['status'] == 'held'
    else:
        measured = bench.benchmark_kernel(kernel, problem)
        assert measured['time_ms'] == (1.25 if mode == 'success' else float('inf'))
        assert audit(control.path, control.expected_sha)['integrity_passed']
    saved = json.loads(Path(state(control)['actions'][-1]['evidence']).read_text())
    if mode != 'target_failure':
        assert saved['outputs'][str((tmp_path / 'benchmark_results.json').resolve())] is not None
    else:
        assert saved['returncode'] == 1


@pytest.mark.parametrize('mode', ['success', 'target_failure', 'timeout', 'infrastructure'])
def test_actual_verification_boundary_distinguishes_negatives_from_holds(tmp_path, monkeypatch, mode):
    import triton_kernel_agent.worker as module
    control, clock, kernel, _ = prepare(tmp_path, monkeypatch, 'optimization_verification')
    test = tmp_path / 'test.py';test.write_text('assert True')
    worker = module.VerificationWorker.__new__(module.VerificationWorker)
    worker.workdir = tmp_path;worker.test_files = [test];worker.test_timeout_s = 10
    worker.logger = logging.getLogger('verification')
    if mode == 'timeout':launch = Mock(side_effect=subprocess.TimeoutExpired('local', 10))
    else:
        launch = Mock(return_value=SimpleNamespace(returncode=0 if mode == 'success' else 1,
            stdout='', stderr='CUDA initialization failed' if mode == 'infrastructure' else 'assert mismatch'))
    monkeypatch.setattr(module.subprocess, 'run', launch)
    if mode in ('timeout', 'infrastructure'):
        with pytest.raises((RuntimeError, subprocess.TimeoutExpired)):worker._run_test()
        assert state(control)['status'] == 'held'
    else:
        assert worker._run_test()[0] is (mode == 'success')
        assert state(control)['status'] == 'running'
        assert audit(control.path, control.expected_sha)['integrity_passed']
    assert launch.call_count == 1 and clock.samples == 2


def test_timeout_larger_than_lease_rejected_before_launch(tmp_path, monkeypatch):
    from kernelbench_runner.optimization_process import run
    control, _, _, _ = prepare(tmp_path, monkeypatch, 'optimization_benchmark')
    launch = Mock()
    with pytest.raises(ValueError, match='does not fit'):
        run(launch, ['local'], kind='optimization_benchmark', directory=tmp_path, timeout=100)
    launch.assert_not_called()
    assert state(control)['status'] == 'held'


def test_completed_process_evidence_tamper_detected(tmp_path, monkeypatch):
    from kernelbench_runner.optimization_process import run
    control, _, _, _ = prepare(tmp_path, monkeypatch, 'optimization_benchmark')
    run(Mock(return_value=SimpleNamespace(returncode=0, stdout='', stderr='')), ['local'],
        kind='optimization_benchmark', directory=tmp_path / 'evidence', timeout=10)
    path = next((tmp_path / 'evidence').glob('*.json'));path.write_text('{}')
    with pytest.raises(ValueError, match='evidence changed'):audit(control.path, control.expected_sha)


def test_outer_error_cannot_rewrite_terminal_control_state(tmp_path, monkeypatch):
    control, _, _, _ = prepare(tmp_path, monkeypatch, 'optimization_benchmark')
    control.hold('original failure')
    control.hold('later outer handler')
    assert state(control)['hold_reason'] == 'original failure'
