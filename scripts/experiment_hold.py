"""Respect an explicit user hold before any automated experiment launcher."""
import json
import hashlib
from pathlib import Path


def assert_launch_allowed(root=None,batch=None):
    root=Path(root) if root is not None else Path(__file__).resolve().parents[1]
    hold=root/'runs/experiment_hold_eval_v2.json'
    if hold.exists() and json.loads(hold.read_text()).get('automatic_restart_allowed') is False:
        # A reviewed strict campaign may be released without reviving legacy queues.
        release=root/'runs/semantic_v2_launch_release.json'
        if batch is not None and release.exists():
            r=json.loads(release.read_text())
            if r.get('passed') is True and Path(r['batch']).resolve()==Path(batch).resolve():
                review=Path(r['review']);audit=Path(r['audit'])
                if (hashlib.sha256(review.read_bytes()).hexdigest()==r['review_sha256']
                    and hashlib.sha256(audit.read_bytes()).hexdigest()==r['audit_sha256']
                    and json.loads(review.read_text()).get('passed') is True
                    and json.loads(review.read_text()).get('audit_sha256')==r['audit_sha256']
                    and json.loads(audit.read_text()).get('passed') is True):
                    return
        raise RuntimeError(f'Experiment explicitly held for evaluator repair: {hold}')
