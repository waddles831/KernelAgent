"""Shared pre-action reservations and one-shot GPU admissions for bounded studies.

No polling, process control, refunds, retries or automatic ledger initialization.
Legacy paths are inert unless an explicitly hashed policy is configured.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

VERSION = 'bounded-generation-control-v1'
OPTIMIZATION_VERSION = 'bounded-optimization-control-v1'
PATH_ENV = 'KERNELAGENT_GENERATION_CONTROL_PATH'
SHA_ENV = 'KERNELAGENT_GENERATION_CONTROL_SHA256'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


class Control:
    def __init__(self, path, expected_sha, *, now=time.monotonic, sleep=time.sleep, admit=None):
        self.path = Path(path).resolve()
        if sha(self.path) != expected_sha:
            raise ValueError('Generation control policy hash changed')
        self.policy = json.loads(self.path.read_text())
        if self.policy['protocol'] not in (VERSION, OPTIMIZATION_VERSION):
            raise ValueError('Foreign generation control protocol')
        self.expected_sha = expected_sha
        self.ledger = self.path.with_suffix('.ledger.json')
        self.lock = self.path.with_suffix('.lock')
        self.now, self.sleep, self.admit = now, sleep, admit

    @contextmanager
    def locked(self):
        with self.lock.open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            if sha(self.path) != self.expected_sha:
                raise ValueError('Generation control policy changed during execution')
            for filename, expected in self.policy.get('runtime_bindings', {}).items():
                if sha(filename) != expected:
                    raise ValueError('Frozen study input/runtime changed: ' + filename)
            yield

    def initialize(self):
        """Launcher only, once, after global exclusion and freshness review."""
        with self.locked():
            if self.ledger.exists():
                raise FileExistsError('Existing control ledger: no restart/resume')
            p = self.policy
            if p['protocol'] == OPTIMIZATION_VERSION and (
                    type(p.get('random_seed')) is not int or not 0 <= p['random_seed'] < 2**32):
                raise ValueError('Bounded optimization requires an explicit valid random seed')
            if (p['cooldown_s'] != 5 or p['max_memory_mib'] != 512
                    or p['max_model_input_bytes'] <= 0 or p['observed_token_cap'] <= 0
                    or p['batch_timeout_s'] <= 0):
                raise ValueError('Invalid bounded-study control policy')
            for entry in p['actions'].values():
                if type(entry['cap']) is not int or entry['cap'] < 1 or entry['wall_s'] <= 0 or type(entry['gpu']) is not bool:
                    raise ValueError('Invalid action reservation')
            gpu_kinds = {'initial_admission': True, 'model': False, 'cpu_probe': False,
                         'environment_probe': True, 'verification': True,
                         'candidate_measurement': True, 'final_evaluation': True}
            if p['protocol'] == OPTIMIZATION_VERSION:
                gpu_kinds.update(optimization_profile=True, optimization_benchmark=True,
                                 optimization_verification=True, optimization_reference=True)
            if p['actions']['initial_admission']['cap'] != 1:
                raise ValueError('Exactly one initial admission is allowed')
            if any(k not in gpu_kinds or entry['gpu'] != gpu_kinds[k] for k, entry in p['actions'].items()):
                raise ValueError('Action/GPU admission classification changed')
            required = sum(e['cap'] * e['wall_s'] for e in p['actions'].values())
            if required > p['batch_timeout_s']:
                raise ValueError('Full action wall reservation exceeds batch deadline')
            start = self.now()
            write(self.ledger, {'protocol': p['protocol'], 'policy_sha256': self.expected_sha,
                'status': 'running', 'started_monotonic': start, 'deadline_monotonic': start + p['batch_timeout_s'],
                'observed_tokens': 0, 'unknown_usage': False, 'initial_admitted': False,
                'counts': {key: 0 for key in p['actions']}, 'actions': [], 'active': None})

    def hold(self, reason):
        with self.locked():
            state = json.loads(self.ledger.read_text())
            if state['status'] != 'running':
                return
            state.update(status='held', hold_reason=reason)
            write(self.ledger, state)

    def ready(self):
        """Read-only checkpoint before policy selection or another external action."""
        with self.locked():
            state = json.loads(self.ledger.read_text())
            if (state['protocol'] != self.policy['protocol'] or state['status'] != 'running'
                    or state['active'] is not None or state['unknown_usage']):
                raise RuntimeError('Bounded policy is held/completed/pending; no selection or continuation')
            if self.now() >= state['deadline_monotonic']:
                state.update(status='held', hold_reason='Batch deadline exhausted before continuation')
                write(self.ledger, state)
                raise RuntimeError('Bounded policy deadline exhausted; no continuation')

    def authorize_transport(self, params):
        """Reject actual HTTP entry without this PID's matching model lease."""
        with self.locked():
            state = json.loads(self.ledger.read_text())
            try:
                active = state['active']
                if (state['status'] != 'running' or type(active) is not int
                        or state['unknown_usage'] or self.now() >= state['deadline_monotonic']):
                    raise RuntimeError('HTTP requires an active running model lease')
                record = state['actions'][active]
                if record['kind'] != 'model' or record['pid'] != os.getpid() or record['status'] != 'entered':
                    raise RuntimeError('HTTP model lease belongs to another action/process')
                if record.get('http_entry_authorized'):
                    raise RuntimeError('Model lease already authorized an HTTP entry; no duplicate')
                raw = json.loads(Path(record['evidence']).read_text())
                if raw['status'] != 'requesting' or raw['request']['effective_api_params'] != params:
                    raise RuntimeError('HTTP parameters differ from reserved raw request')
                if record.get('reserved_api_sha256') != hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest():
                    raise RuntimeError('HTTP parameters differ from pre-action reservation receipt')
                record['http_entry_authorized'] = True
                write(self.ledger, state)
            except BaseException as exc:
                if state['status'] == 'running':
                    state.update(status='held', hold_reason=str(exc))
                    write(self.ledger, state)
                raise

    @contextmanager
    def action(self, kind, evidence, *, api_params=None):
        """Consume capacity before any query/call/process; preserve held leases."""
        with self.locked():
            state = json.loads(self.ledger.read_text())
            p = self.policy
            if state['status'] != 'running':
                raise RuntimeError('Existing held/completed study: no resume or mutation')
            try:
                if state['active'] is not None:
                    raise RuntimeError('Existing held/completed/pending action: inspect original handle')
                if not state['initial_admitted'] and kind != 'initial_admission':
                    raise RuntimeError('Initial admission required before any study action')
                entry = p['actions'][kind]
                if state['counts'][kind] >= entry['cap']:
                    raise RuntimeError('Action capacity exhausted; no replacement')
                remaining = sum((e['cap'] - state['counts'][k]) * e['wall_s'] for k, e in p['actions'].items())
                if self.now() + remaining > state['deadline_monotonic']:
                    raise RuntimeError('Insufficient full remaining action wall reservation')
                reservation = 0
                if kind == 'model':
                    if not isinstance(api_params, dict):
                        raise ValueError('Actual effective API parameters required for reservation')
                    size = len(json.dumps(api_params, ensure_ascii=True).encode())
                    output = api_params.get('max_tokens')
                    if size > p['max_model_input_bytes'] or type(output) is not int or output <= 0:
                        raise ValueError('Input/output reservation exceeds declared request schema/cap')
                    reservation = size + output + 256
                    if state['unknown_usage'] or state['observed_tokens'] + reservation > p['observed_token_cap']:
                        raise RuntimeError('Observed/reserved token capacity exhausted or billing unknown')
                ordinal = len(state['actions'])
                record = {'ordinal': ordinal, 'kind': kind, 'evidence': str(evidence), 'pid': os.getpid(),
                          'started_monotonic': self.now(), 'wall_reservation_s': entry['wall_s'],
                          'reserved_tokens': reservation, 'status': 'entered'}
                if kind == 'model' and p['protocol'] == OPTIMIZATION_VERSION:
                    record['reserved_api_sha256'] = hashlib.sha256(json.dumps(api_params, sort_keys=True).encode()).hexdigest()
                state['actions'].append(record)
                state['counts'][kind] += 1
                state['active'] = ordinal
                write(self.ledger, state)
            except Exception as exc:
                state.update(status='held', hold_reason=str(exc))
                write(self.ledger, state)
                raise
        try:
            if entry['gpu']:
                from scripts.recorded_gpu_preflight import admit_once
                self.sleep(p['cooldown_s'])
                snapshot = self.path.parent / 'admissions' / f'{ordinal:03d}_{kind}.json'
                certificate = (self.admit or admit_once)(p['gpu_id'], snapshot, max_memory_mib=p['max_memory_mib'])
                with self.locked():
                    state = json.loads(self.ledger.read_text())
                    state['actions'][ordinal]['preflight_certificate'] = certificate
                    write(self.ledger, state)
            yield record


            with self.locked():
                state = json.loads(self.ledger.read_text())
                if state['status'] != 'running' or state['active'] != ordinal:
                    raise RuntimeError('Control state changed while action ran')
                elapsed = self.now() - record['started_monotonic']
                if elapsed > entry['wall_s']:
                    raise RuntimeError('Action exceeded reserved wall time')
                if kind == 'model':
                    usage = record.get('observed_tokens')
                    if type(usage) is not int or not 0 <= usage <= reservation:
                        raise RuntimeError('Unknown/invalid/over-reservation model usage')
                    state['observed_tokens'] += usage
                    if state['observed_tokens'] > p['observed_token_cap']:
                        raise RuntimeError('Observed token cap crossed')
                state['actions'][ordinal].update(record, status='completed', elapsed_s=elapsed)
                state['active'] = None
                if kind == 'initial_admission':
                    state['initial_admitted'] = True
                write(self.ledger, state)
        except BaseException as exc:
            with self.locked():
                state = json.loads(self.ledger.read_text())
                if hasattr(exc, 'certificate'):
                    record['preflight_certificate'] = exc.certificate
                known = record.get('observed_tokens')
                if kind == 'model' and state['actions'][ordinal]['status'] != 'completed':
                    if type(known) is int and known >= 0:
                        state['observed_tokens'] += known
                    else:
                        state['unknown_usage'] = True
                state['actions'][ordinal].update(record, status='held', error_type=type(exc).__name__)
                state.update(status='held', hold_reason=str(exc))
                write(self.ledger, state)
            raise

    def complete(self):
        with self.locked():
            state = json.loads(self.ledger.read_text())
            if state['status'] != 'running' or state['active'] is not None:
                raise RuntimeError('Cannot complete held/pending study')
            state['status'] = 'completed'
            write(self.ledger, state)


def from_environment():
    path, expected = os.environ.get(PATH_ENV), os.environ.get(SHA_ENV)
    if bool(path) != bool(expected):
        raise ValueError('Incomplete bounded generation control environment')
    return Control(path, expected) if path else None


@contextmanager
def verification_action(config, evidence):
    """V1 leases the whole pass; O+ leases each actual test subprocess instead."""
    bounded = Control(config.generation_control_path, config.generation_control_sha256) if config.generation_control_path else None
    if bounded is None or bounded.policy['protocol'] == VERSION:
        with action('verification', evidence, config=config) as record:
            yield record
        return
    bounded.ready()
    try:
        yield {}
        bounded.ready()
    except BaseException as exc:
        bounded.hold(str(exc))
        raise


@contextmanager
def action(kind, evidence, *, config=None, api_params=None):
    if config is None:
        control = from_environment()
    else:
        control = Control(config.generation_control_path, config.generation_control_sha256) if config.generation_control_path else None
    if control is None:
        yield {}
    else:
        with control.action(kind, evidence, api_params=api_params) as record:
            yield record


def audit(path, expected_sha):
    """Verify saved reservations/admissions/usage without new hardware queries."""
    control = Control(path, expected_sha)
    with control.locked():
        state = json.loads(control.ledger.read_text())
        if state['protocol'] != control.policy['protocol']:
            raise ValueError('Control ledger protocol differs from frozen policy')
        if state['status'] == 'completed' and (
                not state['initial_admitted'] or any(r['status'] != 'completed' for r in state['actions'])):
            raise ValueError('Completed control contains unadmitted or incomplete actions')
        counts = {key: 0 for key in control.policy['actions']}
        tokens = 0
        for ordinal, record in enumerate(state['actions']):
            kind = record['kind']
            entry = control.policy['actions'][kind]
            if record['ordinal'] != ordinal or record['wall_reservation_s'] != entry['wall_s']:
                raise ValueError('Control action ordering/reservation mismatch')
            counts[kind] += 1
            if counts[kind] > entry['cap']:
                raise ValueError('Control action ceiling exceeded')
            if record['status'] == 'completed' and record['elapsed_s'] > entry['wall_s']:
                raise ValueError('Completed action exceeded wall allocation')
            if entry['gpu'] and record['status'] == 'completed':
                from scripts.recorded_gpu_preflight import verify
                cert = record['preflight_certificate']
                snapshot = verify(cert, gpu_id=control.policy['gpu_id'], max_memory_mib=512)
                if snapshot['status'] != 'idle' or snapshot['elapsed_s'] > entry['wall_s']:
                    raise ValueError('Completed GPU action lacks valid idle admission')
            if kind == 'optimization_profile' and record['status'] == 'completed':
                if (record['cleanup_reservation_s'] < 5 or record['process_timeout_s'] <= 0
                        or record['process_timeout_s'] + record['cleanup_reservation_s'] >= entry['wall_s']):
                    raise ValueError('Controlled profile timeout/cleanup reservation mismatch')
                evidence = Path(record['evidence'])
                if sha(evidence) != record['profile_evidence_sha256']:
                    raise ValueError('Controlled profile evidence changed')
                profile = json.loads(evidence.read_text())
                if not profile['metrics'] or not profile['metadata']['cache_key']:
                    raise ValueError('Controlled profile lacks successful metrics/cache identity')
                from utils.owned_subprocess import verify as verify_ownership
                verify_ownership(profile['metadata']['owned_process'], returncode=0)
            if kind in ('optimization_benchmark', 'optimization_verification', 'optimization_reference') and record['status'] == 'completed':
                evidence = Path(record['evidence'])
                if sha(evidence) != record['process_evidence_sha256']:
                    raise ValueError('Controlled process evidence changed')
                process = json.loads(evidence.read_text())
                if (process['status'] != 'returned' or process['kind'] != kind
                        or type(process['returncode']) is not int
                        or process.get('cleanup_reservation_s', 0) < 0
                        or not 0 < process['timeout_s'] + process.get('cleanup_reservation_s', 0) < entry['wall_s']):
                    raise ValueError('Controlled process observation mismatch')
                if kind == 'optimization_reference' or process.get('owned_cleanup_required'):
                    from utils.owned_subprocess import verify as verify_ownership
                    verify_ownership(process['owned_process'], returncode=process['returncode'])
                    if process['cleanup_reservation_s'] < 5:
                        raise ValueError('Owned process cleanup reservation missing')
            if kind == 'model':
                request = json.loads(Path(record['evidence']).read_text())
                params = request['request']['effective_api_params']
                if (control.policy['protocol'] == OPTIMIZATION_VERSION
                        and record.get('reserved_api_sha256') != hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()):
                    raise ValueError('Raw model API differs from pre-action reservation receipt')
                reserved = len(json.dumps(params, ensure_ascii=True).encode()) + params['max_tokens'] + 256
                if reserved != record['reserved_tokens']:
                    raise ValueError('Actual request/token reservation mismatch')
                if request['status'] == 'returned':
                    observed = (request['reply'].get('usage') or {}).get('total_tokens')
                    if type(observed) is int and observed >= 0:
                        if record.get('observed_tokens') != observed:
                            raise ValueError('Control usage differs from raw reply')
                        tokens += observed
        if counts != state['counts'] or tokens != state['observed_tokens']:
            raise ValueError('Control ledger totals mismatch')
        if state['status'] == 'completed' and (state['active'] is not None or state['unknown_usage']):
            raise ValueError('Completed study has pending action or unknown usage')
        return {'protocol': control.policy['protocol'], 'integrity_passed': True, 'complete': state['status'] == 'completed',
                'status': state['status'], 'counts': counts, 'observed_tokens': tokens,
                'unknown_usage': state['unknown_usage'], 'policy_sha256': expected_sha,
                'ledger_sha256': sha(control.ledger), 'billing_scope': 'Observed reply usage; dollar cost unknown'}
