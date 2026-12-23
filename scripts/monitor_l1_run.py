"""Launch one arm and audit completed results every 60 seconds.

Stops its own runner process group on infrastructure/protocol failures. Ordinary
candidate correctness failures and OOM remain experiment outcomes, not bugs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

# Script invocation otherwise prefers an editable-installed sibling checkout.
# Only this monitor's own repository may supply its checkpoint helper.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def descendant_groups(pid: int) -> set[int]:
    """Include runner children which start their own sessions for timeouts."""
    table = {}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / 'stat').read_text().rsplit(')', 1)[1].split()
            table[int(entry.name)] = (int(fields[1]), int(fields[2]))
        except (OSError, ValueError, IndexError):
            continue
    descendants = {pid}
    while True:
        expanded = descendants | {child for child, (parent, _) in table.items()
                                  if parent in descendants}
        if expanded == descendants:
            break
        descendants = expanded
    return {table[child][1] for child in descendants if child in table} - {os.getpgrp()}


def audit(records: list[dict], config: dict) -> str | None:
    ids = [r['task_id'] for r in records]
    if ids != config['task_ids'][:len(ids)]:
        return 'Task order/coverage differs from the experiment plan'
    infrastructure = (
        'socksio', 'modulenotfounderror', 'no module named',
        'authenticationerror', 'invalid api key', 'insufficient balance',
        'err_nvgpuctrperm', 'connection error', 'connecterror',
    )
    for record in records:
        metadata = record.get('metadata') or {}
        generation = metadata.get('kernelagent') or {}
        if generation.get('infrastructure_error'):
            return f'Infrastructure failure on task {record["task_id"]}: {generation.get("error")}'
        memory = metadata.get('memory') or {}
        if memory.get('error'):
            return f'Memory ingestion failed on task {record["task_id"]}: {memory["error"]}'
        if config['memory_mode'] == 'continual' and memory.get('mode') != 'continual':
            return f'Missing continual memory metadata on task {record["task_id"]}'
        error = str(record.get('error') or '').lower()
        if any(marker in error for marker in infrastructure):
            return f'Infrastructure failure on task {record["task_id"]}: {record["error"]}'
        optimization = metadata.get('optimization') or {}
        if config['optimize'] and record.get('agent_success'):
            stage = metadata.get('optimization_stage') or {}
            if (optimization.get('error') or stage.get('status') in ('failed', 'timed_out')
                    or not optimization.get('success') or not optimization.get('optimized')):
                return f'Optimizer failed on task {record["task_id"]}: {optimization.get("error") or stage.get("status") or "missing successful optimizer result"}'
        if record.get('evaluation_status') == 'passed':
            for key in ('speedup', 'baseline_latency_ms', 'candidate_latency_ms'):
                value = record.get(key)
                if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                    return f'Invalid {key} on passed task {record["task_id"]}: {value}'
    # Repeated generation failures need investigation even if not recognized above.
    if len(records) >= 3 and all(r.get('evaluation_status') in
                               ('generation_failed', 'generation_timeout') for r in records[-3:]):
        return 'Three consecutive generation failures/timeouts; inspect before proceeding'
    if config['memory_mode'] == 'continual' and records:
        store = Path(config['output_root']) / config['experiment_name'] / 'memory' / 'task_results.jsonl'
        data = store.read_text() if store.exists() else ''
        stored = [json.loads(line) for line in data.splitlines() if line.strip()]
        stored_ids = [r['task_id'] for r in stored]
        # A subsequent task may finish ingestion before runner results are flushed.
        if config.get('memory_folds'):
            completed = set(ids)
            required = [t for fold in config['memory_folds'] if set(fold) <= completed for t in fold]
            allowed = [t for fold in config['memory_folds'] for t in fold]
            # Last task promotion can flush before its result line, as in continual mode.
            if (stored_ids[:len(required)] != required or stored_ids != allowed[:len(stored_ids)]
                    or set(stored_ids) & set(config.get('memory_held_out_ids', []))):
                return 'Blocked store violates fold commits or contains held-out evidence'
        elif stored_ids[:len(ids)] != ids:
            return 'Continual store is missing or reorders completed task evidence'
    return None


def audit_logs(run: Path) -> str | None:
    # These failures can be hidden by upstream fallback before task completion.
    for path in (run / 'logs').glob('*/kernelagent.log'):
        text = path.read_text(errors='replace')
        for marker in ('mock implementation', 'ERR_NVGPUCTRPERM',
                       'Invalid n value', "'socksio' package is not installed"):
            if marker in text:
                return f'{marker} in {path.relative_to(run)}'
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    run = Path(config['output_root']) / config['experiment_name']
    batch = args.config.parent.parent
    if config.get('resume_in_place'):
        batch = run.parent.parent
    report = batch / f'{config["experiment_name"]}_health.json'
    process = subprocess.Popen([sys.executable, '-u', '-m', 'kernelbench_runner.cli',
                                '--config', str(args.config)], start_new_session=True)

    def stop():
        # Snapshot before terminating parents: task children create new sessions.
        groups = descendant_groups(process.pid) | {process.pid}
        for group in groups:
            try:
                os.killpg(group, signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        for group in groups:
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def interrupted(signum, frame):
        stop()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    previous = -1
    try:
        while True:
            code = process.poll()
            results = run / 'task_results.jsonl'
            # Ignore a final partial line while the runner is writing it.
            data = results.read_text() if results.exists() else ''
            records = [json.loads(line) for line in data.splitlines(keepends=True)
                       if line.endswith('\n') and line.strip()]
            issue = audit(records, config) or audit_logs(run)
            paused = False
            if code == 0 and not issue:
                from kernelbench_runner.resume_prefix import planned_pause
                try:
                    paused = planned_pause(run, config, records)
                except (OSError, ValueError, KeyError) as exc:
                    issue = f'Invalid paused checkpoint: {exc}'
            if code is not None and not issue and not paused and len(records) != len(config['task_ids']):
                issue = f'Runner exited with {len(records)}/{len(config["task_ids"])} results (exit {code})'
            health = {'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                      'runner_pid': process.pid, 'completed': len(records),
                      'total': len(config['task_ids']), 'statuses': dict(Counter(
                          r.get('evaluation_status') for r in records)), 'issue': issue,
                      'runner_exit_code': code, 'paused_at_block_boundary': paused}
            temp = report.with_suffix('.tmp')
            temp.write_text(json.dumps(health, indent=2) + '\n')
            temp.replace(report)
            if issue:
                print(f'[health] STOP: {issue}', flush=True)
                stop()
                return 1
            if len(records) != previous:
                print(f'[health] {health}', flush=True)
                previous = len(records)
            if code is not None:
                return code
            time.sleep(60)
    finally:
        if process.poll() is None:
            stop()


if __name__ == '__main__':
    sys.exit(main())
