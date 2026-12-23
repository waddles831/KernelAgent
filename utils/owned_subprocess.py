"""Subprocess.run-style capture with a dedicated Linux descendant subreaper."""
import json
import os
import hashlib
from pathlib import Path
import signal
import subprocess
import sys


def verify(ownership, *, returncode=None):
    path = Path(ownership['path'])
    report = json.loads(path.read_text())
    if (hashlib.sha256(path.read_bytes()).hexdigest() != ownership['sha256']
            or report != ownership['report'] or report.get('protocol') != 'owned-subreaper-v1'
            or report.get('status') != 'cleaned' or report.get('remaining')
            or type(report.get('root_returncode')) is not int
            or (returncode is not None and report['root_returncode'] != returncode)):
        raise ValueError('Owned process cleanup evidence mismatch')
    return report


def run(command, *, report_path, timeout, capture_output=True, text=True, cwd=None, env=None,
        log_path=None, cleanup_timeout_s=2, timeout_grace=None):
    if log_path is None:
        return _run(command, report_path=report_path, timeout=timeout,
                    capture_output=capture_output, text=text, cwd=cwd, env=env,
                    cleanup_timeout_s=cleanup_timeout_s, timeout_grace=timeout_grace)
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as log:
        return _run(command, report_path=report_path, timeout=timeout,
                    capture_output=capture_output, text=text, cwd=cwd, env=env, _log=log,
                    cleanup_timeout_s=cleanup_timeout_s, timeout_grace=timeout_grace)


def _run(command, *, report_path, timeout, capture_output=True, text=True, cwd=None, env=None,
         _log=None, cleanup_timeout_s=2, timeout_grace=None):
    if not capture_output or not text:
        raise ValueError('Owned reference runner requires text capture')
    report_path = Path(report_path).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if report_path.exists():
        raise FileExistsError('Owned process report already exists')
    supervisor = [sys.executable, '-m', 'utils.owned_process_supervisor',
                  '--report', str(report_path), '--cleanup-timeout-s', str(cleanup_timeout_s),
                  '--', *map(str, command)]
    child_env = dict(os.environ if env is None else env)
    repo = str(Path(__file__).resolve().parents[1])
    child_env['PYTHONPATH'] = repo + os.pathsep + child_env.get('PYTHONPATH', '')
    process = subprocess.Popen(supervisor, stdout=_log if _log else subprocess.PIPE,
                               stderr=subprocess.STDOUT if _log else subprocess.PIPE,
                               text=True, cwd=cwd, env=child_env, start_new_session=True)
    timed_out = False
    try:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            grace = timeout_grace(exc.output) if timeout_grace is not None else 0
            if not grace:
                raise
            timeout += grace
            stdout, stderr = process.communicate(timeout=grace)
    except subprocess.TimeoutExpired:
        timed_out = True
        process.send_signal(signal.SIGTERM)
        try:
            stdout, stderr = process.communicate(timeout=cleanup_timeout_s + 2)
        except subprocess.TimeoutExpired:
            # Do not declare cleanup successful or continue the experiment.
            process.kill()
            stdout, stderr = process.communicate(timeout=1)
            raise RuntimeError('Owned supervisor did not acknowledge cleanup; inspection required')
    except BaseException:
        process.send_signal(signal.SIGTERM)
        process.communicate(timeout=cleanup_timeout_s + 2)
        raise
    if _log:
        _log.flush()
        stdout, stderr = Path(_log.name).read_text(), ''
    from kernelbench_runner.generation_control import sha
    report = json.loads(report_path.read_text())
    ownership = {'path': str(report_path), 'sha256': sha(report_path), 'report': report}
    if (report.get('protocol') != 'owned-subreaper-v1' or report.get('status') != 'cleaned'
            or report.get('remaining') or type(report.get('root_returncode')) is not int):
        error = RuntimeError('Owned descendant cleanup failed; no continuation')
        error.owned_process = ownership
        raise error
    if timed_out:
        error = subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr)
        error.owned_process = ownership
        raise error
    result = subprocess.CompletedProcess(command, report['root_returncode'], stdout, stderr)
    result.owned_process = ownership
    return result
