"""Locked end-to-end O+ campaign with hashed internal evidence gates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.audit_memory_v5 import audit
from scripts.supervise_semantic_validation import read, write, utc, alive
from scripts.wait_for_idle_gpu import wait_for_idle

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight_input(batch):
    plan = read(batch / 'plan.json')
    if plan['version'] != 'memory-v5-e2e-o-plus-v1' or plan['full_run_allowed']:
        raise ValueError('Wrong or full-run plan')
    sources = [p for directory in ['kernelbench_runner', 'kernel_memory', 'triton_kernel_agent', 'utils', 'Fuser', 'scripts']
               for p in (ROOT / directory).rglob('*') if p.is_file() and p.suffix in ('.py', '.jinja', '.j2', '.txt') and '__pycache__' not in p.parts]
    for e in plan['runs']:
        cp = Path(e['config'])
        if sha(cp) != e['sha256']:
            raise ValueError('Prospective config changed: ' + str(cp))
        c = read(cp)
        if not c['optimize'] or c['optimization_rounds'] != 3:
            raise ValueError('Must independently generate and optimize three rounds')
        if c['starting_kernel_root'] or c['resume_prefix_dir'] or c['memory_snapshot_dir'] or c['memory_namespace_id']:
            raise ValueError('Initial code or memory reuse forbidden')
        if c['memory_mode'] != 'continual' or c['gpu_id'] != e['repeat'] - 1:
            raise ValueError('Invalid memory/GPU binding')
    return {'plan_sha256': sha(batch / 'plan.json'),
            'configs': [{'path': e['config'], 'sha256': sha(Path(e['config']))} for e in plan['runs']],
            'sources': {str(p.relative_to(ROOT)): sha(p) for p in sorted(sources)},
            'scope': 'Independent generation plus three optimization rounds; no frozen candidate replay',
            'full_run_allowed': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', required=True, type=Path)
    parser.add_argument('--prepare-review', action='store_true')
    args = parser.parse_args()
    batch = args.batch.resolve()
    payload = preflight_input(batch)
    if args.prepare_review:
        write(batch / 'preflight_review_input.json', payload)
        print(sha(batch / 'preflight_review_input.json'))
        return
    lock = (batch / 'driver.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # A campaign-global lock prevents an accidental second independent driver.
    global_lock = (ROOT / 'runs/memory_v5_active_driver.lock').open('a')
    fcntl.flock(global_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    locator = ROOT / 'runs/active_memory_v5_ablation.json'
    if locator.exists():
        previous = read(locator)
        if previous['batch'] != str(batch) and alive(previous['driver_pid']):
            raise RuntimeError('Another campaign driver is live')
    plan = read(batch / 'plan.json')
    if (batch / 'campaign_hold.json').exists() and not read(batch / 'campaign_hold.json').get('automatic_restart_allowed', True):
        raise RuntimeError('Campaign held')

    def phase(name, **fields):
        write(batch / 'phase.json', dict(utc=utc(), phase=name, **fields))

    def gate(name, value):
        path = batch / (name + '_input.json')
        write(path, value)
        digest = sha(path)
        phase('awaiting_' + name, input_sha256=digest)
        approval = batch / (name + '.json')
        while not approval.exists():
            time.sleep(60)
        result = read(approval)
        if not result.get('passed') or result.get('input_sha256') != digest or not result.get('findings'):
            raise RuntimeError('Negative or stale actual content review')

    gate('preflight_review', payload)
    write(locator, dict(batch=str(batch), driver_pid=os.getpid()))
    (batch / 'controllers').mkdir(exist_ok=True)
    pidpath = batch / 'controllers/guardian.pid'
    pid = int(pidpath.read_text()) if pidpath.exists() else None
    if not pid or not alive(pid):
        with (batch / 'guardian.log').open('a') as log:
            guardian = subprocess.Popen([sys.executable, '-u', '-m', 'scripts.supervise_campaign_controllers',
                '--campaign-root', str(batch)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write(batch / 'guardian.json', {'pid': guardian.pid})

    def run(entry):
        cp = Path(entry['config'])
        if sha(cp) != entry['sha256']:
            raise RuntimeError('Reviewed config changed')
        # Runtime-source mutation must be deliberate/versioned, not mixed into a campaign.
        for name, digest in payload['sources'].items():
            if sha(ROOT / name) != digest:
                raise RuntimeError('Reviewed runtime source changed: ' + name)
        state = batch / 'controllers' / entry['name']
        status = read(state / 'status.json') if (state / 'status.json').exists() else {}
        if status.get('phase') != 'completed':
            wait_for_idle(entry['repeat'] - 1, 86400, confirmations=4)
            with (batch / (entry['name'] + '.log')).open('a') as log:
                child = subprocess.Popen([sys.executable, '-u', '-m', 'scripts.run_resilient_l1_arm',
                    '--config', str(cp), '--state-dir', str(state), '--campaign-root', str(batch)],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                code = child.wait()
            if code:
                raise RuntimeError(entry['name'] + ' needs inspection; no blind resampling')
        effective = Path(read(state / 'effective_config.json')['config'])
        result = audit(read(effective))
        write(batch / (entry['name'] + '_audit.json'), result)
        if not result['passed']:
            raise RuntimeError(entry['name'] + ' audit failed')
        return {'name': entry['name'], 'config': str(effective), 'audit': result}

    def stage(name):
        phase(name + '_running')
        def repeat(number):
            entries = [e for e in plan['runs'] if e['stage'] == name and e['repeat'] == number]
            shift = number - 1
            return [run(e) for e in entries[shift:] + entries[:shift]]
        with ThreadPoolExecutor(max_workers=3) as pool:
            reports = [item for group in pool.map(repeat, [1, 2, 3]) for item in group]
        write(batch / (name + '_reports.json'), reports)
        return reports

    development = stage('e2e_development')
    gate('e2e_development_review', {'reports': development, 'transfer_tasks': plan['transfer_tasks'],
        'transfer_scope': plan['transfer_caveat'], 'full_run_allowed': False})
    stage('e2e_transfer')
    phase('e2e_complete_awaiting_analysis', full_run_allowed=False)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        locator = ROOT / 'runs/active_memory_v5_ablation.json'
        if locator.exists():
            current = read(locator)
            if current.get('driver_pid') == os.getpid():
                write(Path(current['batch']) / 'phase.json', {'utc': utc(), 'phase': 'requires_inspection',
                    'error': f'{type(exc).__name__}: {exc}'})
        raise
