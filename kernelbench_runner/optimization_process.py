"""Bounded optimization subprocesses with immutable per-action observations."""
from pathlib import Path
import uuid

from .generation_control import from_environment, OPTIMIZATION_VERSION, sha
from .timed_generation import save, INFRA_MARKERS


def control():
    value = from_environment()
    return value if value and value.policy['protocol'] == OPTIMIZATION_VERSION else None


def ready():
    bounded = control()
    if bounded:
        bounded.ready()


def check_outcome(config, metadata, *, timed_out):
    """Parent runner must not evaluate a fallback after an incomplete O+ stage."""
    from .generation_control import Control
    if not config.generation_control_path:
        return
    bounded = Control(config.generation_control_path, config.generation_control_sha256)
    if bounded.policy['protocol'] != OPTIMIZATION_VERSION:
        return
    if timed_out or not metadata or not metadata.get('optimization_stage_completed'):
        bounded.hold('Optimization stage incomplete; no fallback final evaluation')
        raise RuntimeError('Optimization stage incomplete; no fallback final evaluation')
    bounded.ready()


def run(runner, command, *, kind, directory, inputs=(), outputs=(), cleanup_reservation_s=0, owned_cleanup=False, **kwargs):
    bounded = control()
    if bounded is None:
        return runner(command, **kwargs)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{kind}_{uuid.uuid4().hex}.json'
    if owned_cleanup:
        from utils.owned_subprocess import run as runner
        kwargs['report_path'] = path.with_suffix('.owned.json')
        cleanup_reservation_s = max(5, cleanup_reservation_s)
    with bounded.action(kind, path) as reservation:
        timeout = kwargs.get('timeout')
        # Reject before the process if its own timeout cannot fit the lease.
        available = reservation['wall_reservation_s'] - (bounded.now() - reservation['started_monotonic'])
        if (type(timeout) not in (int, float) or timeout <= 0 or cleanup_reservation_s < 0
                or timeout + cleanup_reservation_s >= available):
            raise ValueError('Optimization process timeout does not fit reserved wall time')
        record = {'status': 'entered', 'kind': kind, 'command': list(command),
                  'cwd': str(kwargs.get('cwd', '')), 'timeout_s': timeout,
                  'cleanup_reservation_s': cleanup_reservation_s,
                  'owned_cleanup_required': owned_cleanup,
                  'inputs': {str(Path(p).resolve()): sha(p) for p in inputs}}
        save(path, record)
        try:
            result = runner(command, **kwargs)
            if hasattr(result, 'owned_process'):
                record['owned_process'] = result.owned_process
            record.update(status='returned', returncode=result.returncode,
                          stdout=result.stdout, stderr=result.stderr,
                          outputs={str(Path(p).resolve()): Path(p).read_text() if Path(p).exists() else None
                                   for p in outputs})
            save(path, record)
            if result.returncode != 0 and any(
                    marker in (result.stdout + '\n' + result.stderr).lower() for marker in INFRA_MARKERS):
                raise RuntimeError('Optimization subprocess infrastructure failure; evidence preserved')
            reservation['process_evidence_sha256'] = sha(path)
            return result
        except BaseException as exc:
            record.update(status='failed', error_type=type(exc).__name__)
            if hasattr(exc, 'owned_process'):
                record['owned_process'] = exc.owned_process
            for name in ('stdout', 'stderr'):
                value = getattr(exc, name, None)
                if value is not None:
                    record[name] = value.decode(errors='replace') if isinstance(value, bytes) else value
            save(path, record)
            raise
