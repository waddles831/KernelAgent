"""Linux subreaper supervising only a single invocation's descendants."""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from utils.process_tree import snapshot_descendants, signal_snapshot

VERSION = 'owned-subreaper-v1'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--cleanup-timeout-s', type=float, default=2)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        raise ValueError('Missing owned command')
    if not math.isfinite(args.cleanup_timeout_s) or args.cleanup_timeout_s <= 0:
        parser.error('--cleanup-timeout-s must be finite and positive')
    # Reparent double-forked/new-session compiler children to this dedicated
    # supervisor, never to the long-lived experiment/agent process.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), 'Cannot enable owned child subreaper')
    stopping = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda number, frame: stopping.append(number))
    report = {'protocol': VERSION, 'supervisor_pid': os.getpid(), 'status': 'running',
              'signals': [], 'root_returncode': None}
    process = None
    try:
        process = subprocess.Popen(command, start_new_session=True)
        report['root_pid'] = process.pid
        while process.poll() is None and not stopping:
            time.sleep(.02)
        report['root_returncode'] = process.poll()
    finally:
        # Subreaping keeps descendants attributable even after the root exits.
        # Refresh before each pass; identity checks prevent recycled PID kills.
        start = time.monotonic()
        kill_after = start + min(1, args.cleanup_timeout_s / 2)
        deadline = start + args.cleanup_timeout_s
        signaled = {signal.SIGTERM: {}, signal.SIGKILL: {}}
        while True:
            owned = snapshot_descendants(os.getpid())
            if not owned:
                break
            sig = signal.SIGTERM if time.monotonic() < kill_after else signal.SIGKILL
            pending = {pid: identity for pid, identity in owned.items()
                       if signaled[sig].get(pid) != identity}
            if pending:
                report['signals'].append({'signal': int(sig), 'identities': pending})
                signal_snapshot(pending, sig)
                signaled[sig].update(pending)
            if process is not None:
                process.poll()
            while True:
                try:
                    pid, _ = os.waitpid(-1, os.WNOHANG)
                except ChildProcessError:
                    break
                if pid == 0:
                    break
            if time.monotonic() >= deadline:
                break
            time.sleep(.02)
        remaining = snapshot_descendants(os.getpid())
        report.update(status='cleaned' if not remaining else 'cleanup_failed',
                      remaining=remaining, interrupted=stopping)
        if process is not None and report['root_returncode'] is None:
            report['root_returncode'] = process.poll()
        args.report.write_text(json.dumps(report, indent=2) + '\n')
    return 0 if report['status'] == 'cleaned' else 1


if __name__ == '__main__':
    raise SystemExit(main())
