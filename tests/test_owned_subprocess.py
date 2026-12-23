"""Real local CPU process trees; only this test's owned processes are signaled."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from utils.owned_subprocess import run

REPO = Path(__file__).resolve().parents[1]


def tree(tmp_path, *, timeout):
    pid_file = tmp_path / 'child.pid'
    root = tmp_path / 'root.py'
    # The detached child survives root exit and ignores TERM, exercising both
    # subreaping and identity-bound KILL without touching the test's sentinel.
    child = ('import os,signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);'
             f'open({str(pid_file)!r},"w").write(str(os.getpid()));time.sleep(30)')
    root.write_text('import subprocess,sys,time\n'
                    f'p=subprocess.Popen([sys.executable,"-c",{child!r}], start_new_session=True)\n'
                    f'from pathlib import Path\nf=Path({str(pid_file)!r})\n'
                    'while not f.exists():time.sleep(.01)\n'
                    + ('time.sleep(30)\n' if timeout else 'print("root complete",flush=True)\n'))
    return root, pid_file


@pytest.mark.parametrize('timeout', [False, True])
def test_detached_descendant_cleaned_on_success_or_timeout_without_external_kill(tmp_path, timeout):
    sentinel = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(30)'])
    try:
        root, pid_file = tree(tmp_path, timeout=timeout)
        report_path = tmp_path / 'report.json'
        if timeout:
            with pytest.raises(subprocess.TimeoutExpired) as caught:
                run([sys.executable, str(root)], report_path=report_path, timeout=1, cwd=REPO)
            assert caught.value.owned_process['report']['status'] == 'cleaned'
        else:
            result = run([sys.executable, str(root)], report_path=report_path, timeout=5, cwd=REPO)
            assert result.returncode == 0 and 'root complete' in result.stdout
        report = json.loads(report_path.read_text())
        child_pid = int(pid_file.read_text())
        assert report['status'] == 'cleaned' and not report['remaining']
        assert any(str(child_pid) in row['identities'] for row in report['signals'])
        assert not Path('/proc', str(child_pid)).exists()
        assert sentinel.poll() is None
        assert all(str(sentinel.pid) not in row['identities'] for row in report['signals'])
    finally:
        sentinel.terminate();sentinel.wait(timeout=5)


def test_root_negative_exit_preserved_and_report_not_overwritten(tmp_path):
    path = tmp_path / 'report.json'
    result = run([sys.executable, '-c', 'import sys;print("negative");sys.exit(7)'],
                 report_path=path, timeout=5, cwd=REPO)
    assert result.returncode == 7 and result.stdout.strip() == 'negative'
    with pytest.raises(FileExistsError):
        run([sys.executable, '-c', 'pass'], report_path=path, timeout=5, cwd=REPO)


def test_actual_owned_runner_control_ledger_and_audit_join(tmp_path, monkeypatch):
    from kernelbench_runner.optimization_process import run as bounded_run
    from kernelbench_runner.generation_control import OPTIMIZATION_VERSION, audit
    from tests.test_generation_control import fixture, admitted
    control, clock = fixture(tmp_path, protocol=OPTIMIZATION_VERSION,
        extra_actions={'optimization_reference': {'cap': 1, 'wall_s': 100, 'gpu': True}})
    admitted(control)
    monkeypatch.setattr('kernelbench_runner.optimization_process.control', lambda: control)
    result = bounded_run(run, [sys.executable, '-c', 'print("CPU control fixture")'],
        kind='optimization_reference', directory=tmp_path / 'raw', report_path=tmp_path / 'owned.json',
        timeout=5, cleanup_reservation_s=5, cwd=REPO)
    assert result.returncode == 0 and clock.samples == 2
    control.complete()
    review = audit(control.path, control.expected_sha)
    assert review['complete'] and review['counts']['optimization_reference'] == 1
