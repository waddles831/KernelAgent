"""Real CPU descendant trees through GPU execution adapters; no GPU execution."""
import json
import logging
import os
from pathlib import Path
import sys

import pandas as pd
import pytest

from kernelbench_runner.generation_control import PATH_ENV, SHA_ENV, OPTIMIZATION_VERSION, audit
from tests.test_generation_control import fixture, admitted, state
from tests.test_owned_subprocess import tree
from tests.test_optimization_profile_control import controlled


def test_actual_verification_process_owns_detached_cpu_descendant(tmp_path, monkeypatch):
    from triton_kernel_agent.worker import VerificationWorker
    root, child = tree(tmp_path, timeout=False)
    control, _ = fixture(tmp_path, protocol=OPTIMIZATION_VERSION,
        extra_actions={'optimization_verification': {'cap': 1, 'wall_s': 100, 'gpu': True}})
    admitted(control)
    monkeypatch.setattr('kernelbench_runner.optimization_process.control', lambda: control)
    (tmp_path / 'kernel.py').write_text('def kernel_function(x): return x\n')
    worker = VerificationWorker.__new__(VerificationWorker)
    worker.workdir = tmp_path;worker.test_files = [root];worker.test_timeout_s = 5
    worker.logger = logging.getLogger('owned-verification')
    assert worker._run_test()[0]
    assert not Path('/proc', child.read_text()).exists()
    assert audit(control.path, control.expected_sha)['integrity_passed']


@pytest.mark.parametrize('timeout', [False, True])
def test_outer_runner_owns_child_tree_and_keeps_log(tmp_path, monkeypatch, timeout):
    from kernelbench_runner.runner import _run_child
    root, child = tree(tmp_path, timeout=timeout)
    control, _ = fixture(tmp_path, protocol=OPTIMIZATION_VERSION)
    env = dict(os.environ, **{PATH_ENV: str(control.path), SHA_ENV: control.expected_sha})
    log = tmp_path / 'task.log'
    code, timed_out = _run_child([sys.executable, str(root)], cwd=tmp_path, env=env,
                                log_path=log, timeout_s=1 if timeout else 5)
    assert timed_out is timeout and code == (None if timeout else 0)
    assert not Path('/proc', child.read_text()).exists()
    report = json.loads(log.with_suffix('.owned.json').read_text())
    assert report['status'] == 'cleaned' and not report['remaining']
    if not timeout:assert 'root complete' in log.read_text()
    else:assert state(control)['status'] == 'held'


def test_real_profiler_chain_with_fake_ncu_owns_tree_and_audits(tmp_path, monkeypatch):
    from triton_kernel_agent.opt_worker_component.profiling import kernel_profiler as module
    control, _ = controlled(tmp_path, monkeypatch)
    pid_file = tmp_path / 'ncu_child.pid'
    ncu = tmp_path / 'fake_ncu'
    child_code = ('import os,signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);'
                  f'open({str(pid_file)!r},"w").write(str(os.getpid()));time.sleep(30)')
    ncu.write_text(f'#!{sys.executable}\nimport subprocess,sys,time\nfrom pathlib import Path\n'
        f'subprocess.Popen([sys.executable,"-c",{child_code!r}],start_new_session=True)\n'
        f'while not Path({str(pid_file)!r}).exists():time.sleep(.01)\n'
        'output=next(a.split("=",1)[1] for a in sys.argv if a.startswith("--log-file="))\n'
        'Path(output).write_text("synthetic CSV fixture "*20)\n')
    ncu.chmod(0o700)
    kernel = tmp_path / 'kernel.py';kernel.write_text('def kernel_function(x): return x')
    problem = tmp_path / 'problem.py';problem.write_text('')
    monkeypatch.setattr(module, 'load_ncu_metrics', lambda *a, **kw: pd.DataFrame())
    monkeypatch.setattr(module, 'metrics_to_prompt', lambda frame: '{"kernel":{"fixture":42}}')
    profiler = module.KernelProfiler(logging.getLogger('owned-ncu'), tmp_path, tmp_path, ncu_bin_path=str(ncu))
    profiler.ncu_version = 'synthetic';profiler.ncu_timeout_seconds = 5
    result = profiler.profile_kernel(kernel, problem, 1)
    assert result.metadata.owned_process['report']['status'] == 'cleaned'
    assert not Path('/proc', pid_file.read_text()).exists()
    assert audit(control.path, control.expected_sha)['integrity_passed']
