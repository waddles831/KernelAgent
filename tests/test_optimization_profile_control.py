"""Actual profiler boundary with fake hardware/NCU; no external GPU sampling."""
from unittest.mock import Mock
import subprocess
from types import SimpleNamespace
from pathlib import Path

import pytest

from kernelbench_runner.generation_control import OPTIMIZATION_VERSION, VERSION, audit
from tests.test_generation_control import fixture, admitted, state
from tests.test_profile_reuse import setup
from tests.test_optimization_process_control import attach_owned


def controlled(tmp_path, monkeypatch):
    control, clock = fixture(tmp_path, protocol=OPTIMIZATION_VERSION,
        extra_actions={'optimization_profile': {'cap': 1, 'wall_s': 100, 'gpu': True}})
    admitted(control)
    monkeypatch.setattr('kernelbench_runner.generation_control.from_environment', lambda: control)
    monkeypatch.setattr('kernelbench_runner.optimization_process.control', lambda: control)
    return control, clock


def test_profile_reserves_and_admits_before_launch_and_caps_retries(tmp_path, monkeypatch):
    p, kernel, problem = setup(tmp_path)
    p.ncu_timeout_seconds = 10
    control, clock = controlled(tmp_path, monkeypatch)
    original = p._profile_kernel_impl.return_value
    original.metadata.owned_process = attach_owned(SimpleNamespace(returncode=0), tmp_path / 'owned.json').owned_process
    def profile(*args):
        assert state(control)['counts']['optimization_profile'] == 1
        assert state(control)['active'] is not None and clock.samples == 2
        assert args[-1] == 1
        return original
    p._profile_kernel_impl.side_effect = profile
    p.profile_kernel(kernel, problem, 1, max_retries=5)
    assert state(control)['actions'][-1]['status'] == 'completed'
    # An exact successful cache hit consumes no GPU admission or new NCU draw.
    p.profile_kernel(kernel, problem, 2)
    assert p._profile_kernel_impl.call_count == 1 and clock.samples == 2
    report = audit(control.path, control.expected_sha)
    assert report['protocol'] == OPTIMIZATION_VERSION and report['integrity_passed']
    proof = Path(state(control)['actions'][-1]['evidence'])
    original_bytes = proof.read_bytes()
    p.profile_kernel(kernel, problem, 1)  # final same-round cache lookup
    assert proof.read_bytes() == original_bytes
    assert audit(control.path, control.expected_sha)['integrity_passed']
    kernel.write_text(kernel.read_text() + '\n# changed')
    with pytest.raises(RuntimeError, match='capacity'):
        p.profile_kernel(kernel, problem, 3)
    assert p._profile_kernel_impl.call_count == 1 and clock.samples == 2


def test_actual_profile_timeout_is_one_attempt_and_holds_no_fallback(tmp_path, monkeypatch):
    from triton_kernel_agent.opt_worker_component.profiling import kernel_profiler as module
    p, kernel, problem = setup(tmp_path)
    p.ncu_timeout_seconds = 10
    control, clock = controlled(tmp_path, monkeypatch)
    # Use actual legacy implementation to verify its retry handler cannot retry.
    del p._profile_kernel_impl
    launch = Mock(side_effect=subprocess.TimeoutExpired('ncu', 1))
    monkeypatch.setattr(module, 'profile_triton_kernel', launch)
    p._wait_with_backoff = Mock(side_effect=AssertionError('Unexpected retry'))
    lock = Mock();lock.acquire.return_value = True;p.profiling_semaphore = lock
    with pytest.raises(subprocess.TimeoutExpired):
        p.profile_kernel(kernel, problem, 1, max_retries=8)
    assert launch.call_count == 1 and clock.samples == 2
    assert state(control)['status'] == 'held'
    lock.release.assert_called_once()
    with pytest.raises(RuntimeError, match='no resume'):
        p.profile_kernel(kernel, problem, 1)
    assert launch.call_count == 1 and clock.samples == 2


def test_old_policy_cannot_opt_into_new_gpu_actions(tmp_path):
    with pytest.raises(ValueError, match='classification'):
        fixture(tmp_path, protocol=VERSION,
            extra_actions={'optimization_profile': {'cap': 1, 'wall_s': 100, 'gpu': True}})


def test_completed_profile_raw_metrics_tampering_is_detected(tmp_path, monkeypatch):
    p, kernel, problem = setup(tmp_path)
    p.ncu_timeout_seconds = 10
    control, _ = controlled(tmp_path, monkeypatch)
    p._profile_kernel_impl.return_value.metadata.owned_process = attach_owned(
        SimpleNamespace(returncode=0), tmp_path / 'owned.json').owned_process
    p.profile_kernel(kernel, problem, 1)
    path = Path(state(control)['actions'][-1]['evidence'])
    path.write_text(path.read_text() + ' ')
    with pytest.raises(ValueError, match='evidence changed'):
        audit(control.path, control.expected_sha)
