"""Preserve completed prefixes when an external campaign cost guard requests stop."""
import json
from pathlib import Path


def check_task_boundary(stop_file, run_dir, next_task):
    if not stop_file or not Path(stop_file).exists():
        return
    # Presence is authoritative, including a malformed/partially written request.
    evidence = {'status': 'held_at_task_boundary', 'next_task': next_task,
                'stop_file': str(Path(stop_file).resolve()),
                'request': Path(stop_file).read_text()}
    (Path(run_dir) / 'campaign_stop.json').write_text(json.dumps(evidence, indent=2) + '\n')
    raise RuntimeError('Campaign stop requested at task boundary; inspect budget before resuming')
