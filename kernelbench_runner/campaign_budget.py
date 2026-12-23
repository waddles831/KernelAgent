"""Preserve completed prefixes when an external campaign cost guard requests stop."""
import json
from pathlib import Path


WAIT_FOR_ASSIGNED_GPU_ENV = 'KERNELAGENT_WAIT_FOR_ASSIGNED_GPU'


def host_process_tree():
    """Read-only host PID attribution; never infer ownership from memory size."""
    import http.client
    import os
    import re
    import socket
    command = ' '.join(Path('/proc/self/cmdline').read_bytes().decode().strip('\0').split('\0'))
    match = re.search(r'/docker/([0-9a-f]{64})', Path('/proc/self/cgroup').read_text())
    if not match:
        raise RuntimeError('Cannot identify container for host GPU PID attribution')
    class Connection(http.client.HTTPConnection):
        def connect(self):
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.settimeout(10)
            self.sock.connect('/var/run/docker.sock')
    connection = Connection('localhost', timeout=10)
    try:
        connection.request('GET', f'/containers/{match.group(1)}/top?ps_args=-eo%20pid,ppid,args')
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f'Host process attribution HTTP {response.status}')
        table = json.loads(response.read())
    finally:
        connection.close()
    titles = [s.upper() for s in table['Titles']]
    pi, ppi = titles.index('PID'), titles.index('PPID')
    ai = next(i for i,s in enumerate(titles) if s in ('COMMAND', 'CMD', 'ARGS'))
    processes = table['Processes']
    roots = [int(row[pi]) for row in processes if row[ai] == command]
    if len(roots) != 1:
        raise RuntimeError('Host process attribution lacks a unique exact runner command')
    owned = set(roots)
    while True:
        expanded = owned | {int(row[pi]) for row in processes if int(row[ppi]) in owned}
        if expanded == owned:
            return owned
        owned = expanded


def gpu_ownership_monitor(config, *, wait_for_admission=False):
    """Monitor inside each runner, including API waits; fail before memory commit."""
    from contextlib import contextmanager
    import threading
    import time
    from scripts.wait_for_idle_gpu import sample
    from .resume_prefix import _atomic_json

    @contextmanager
    def monitor():
        waiting = threading.Event() if wait_for_admission and config.campaign_stop_file else None
        if waiting is not None:
            waiting.set()
        if not config.campaign_stop_file:
            yield waiting
            return
        # Check attribution before any paid request or CUDA work. In this PID
        # namespace nvidia-smi reports host PIDs, so local /proc is insufficient.
        # User authorized continuation with telemetry-only fallback when the
        # host PID view is unavailable; OOM still stops before ingestion.
        done = threading.Event()
        root = config.resolved_output_root()
        events = root / (config.experiment_name + '.gpu_monitor.jsonl')
        def observe():
            while not done.is_set():
                at_boundary = waiting is not None and waiting.is_set()
                try:
                    state = sample(config.gpu_id)
                    attribution_error = None
                    try:
                        owned = host_process_tree()
                        unknown = set(state.compute_pids) - owned
                    except Exception as exc:
                        owned, unknown = set(), set()
                        attribution_error = f'{type(exc).__name__}: {exc}'
                    record = {'time': time.time(), 'gpu_id': config.gpu_id,
                              'gpu_uuid': state.uuid, 'memory_mib': state.memory_mib,
                              'utilization': state.utilization,
                              'compute_pids': list(state.compute_pids),
                              'owned_host_pids': sorted(owned), 'unknown_pids': sorted(unknown),
                              'waiting_for_admission': at_boundary,
                              'ownership_verified': attribution_error is None,
                              'attribution_error': attribution_error}
                except Exception as exc:
                    unknown = True
                    record = {'time': time.time(), 'gpu_id': config.gpu_id,
                              'attribution_error': f'{type(exc).__name__}: {exc}'}
                with events.open('a') as log:
                    log.write(json.dumps(record) + '\n')
                if unknown and (unknown is True or not at_boundary):
                    _atomic_json(Path(config.campaign_stop_file), {
                        'reason': 'gpu_ownership_monitor_conflict', **record})
                    return
                done.wait(10)
        thread = threading.Thread(target=observe, name='gpu-ownership-monitor', daemon=True)
        thread.start()
        try:
            yield waiting
        finally:
            done.set()
            thread.join(timeout=25)
    return monitor()


def gpu_contention_after_oom(gpu, error):
    """Confirm an OOM-named CUDA holder that survived owned child cleanup."""
    import re
    import subprocess
    from scripts.wait_for_idle_gpu import sample

    if 'cuda out of memory' not in error.lower():
        return None
    charged = {int(pid) for pid in re.findall(
        r'\bProcess (\d+) has [^\n]+? memory in use', error)}
    if not charged:
        return None
    try:
        state = sample(gpu)
    except (subprocess.SubprocessError, OSError, ValueError):
        return None
    still_occupying = charged.intersection(state.compute_pids)
    if not still_occupying:
        return None
    try:
        owned = host_process_tree()
    except (OSError, ValueError, RuntimeError):
        # The exact evaluation/test child was reaped before sampling. Known
        # campaigns serialize owned CUDA phases on the same physical device.
        owned = set()
    competitors = sorted(still_occupying - owned)
    if not competitors:
        return None
    return {'gpu_id': gpu, 'gpu_uuid': state.uuid, 'gpu_memory_mib_after_exit': state.memory_mib,
            'occupying_pids_after_exit': competitors}


def check_task_boundary(stop_file, run_dir, next_task, *, gpu_id=None, admission_wait=None):
    from collections import deque
    import time

    stop = Path(stop_file) if stop_file else None
    if admission_wait is not None:
        admission_wait.set()
    if stop and not stop.exists() and gpu_id is not None:
        # Runner owns no CUDA context between tasks; GPU work runs in children
        # which have finished before this boundary. Fail closed on occupancy
        # or an unreadable device, without launching or redrawing a candidate.
        from scripts.wait_for_idle_gpu import sample, next_streak
        from .resume_prefix import _atomic_json
        events = Path(run_dir) / 'gpu_boundary_events.jsonl'
        try:
            state = sample(gpu_id)
            start = time.monotonic()
            settle_samples = deque(maxlen=15)
            wait_samples = 0
            while not stop.exists() and not next_streak(0, state, 512):
                occupied = state.memory_mib > 512 or bool(state.compute_pids)
                if admission_wait is None and (occupied or time.monotonic() - start >= 15):
                    break
                if admission_wait is not None and wait_samples == 0:
                    with events.open('a') as log:
                        log.write(json.dumps({'time': time.time(), 'next_task': next_task,
                                              'gpu_id': gpu_id, 'status': 'waiting_for_assigned_gpu',
                                              'compute_pids': list(state.compute_pids)}) + '\n')
                settle_samples.append({'memory_mib': state.memory_mib,
                                       'utilization': state.utilization,
                                       'compute_pids': list(state.compute_pids)})
                wait_samples += 1
                time.sleep(30 if occupied else 1)
                if stop.exists():
                    break
                state = sample(gpu_id)
            detail = {'gpu_id': gpu_id, 'memory_mib': state.memory_mib,
                      'utilization': state.utilization,
                      'compute_pids': list(state.compute_pids),
                      'settle_samples': list(settle_samples), 'wait_samples': wait_samples}
            quiet = next_streak(0, state, 512) == 1
        except Exception as exc:
            quiet = False
            detail = {'gpu_id': gpu_id, 'query_error': str(exc)}
        with events.open('a') as log:
            log.write(json.dumps({'time': time.time(), 'next_task': next_task,
                                  'quiet': quiet, **detail}) + '\n')
        if not quiet and not stop.exists():
            _atomic_json(stop, {'reason': 'gpu_busy_at_task_boundary',
                               'next_task': next_task, **detail})
    if not stop or not stop.exists():
        if admission_wait is not None:
            admission_wait.clear()
        return
    # Presence is authoritative, including a malformed/partially written request.
    evidence = {'status': 'held_at_task_boundary', 'next_task': next_task,
                'stop_file': str(stop.resolve()),
                'request': stop.read_text()}
    (Path(run_dir) / 'campaign_stop.json').write_text(json.dumps(evidence, indent=2) + '\n')
    raise RuntimeError('Campaign stop requested at task boundary; inspect budget before resuming')
