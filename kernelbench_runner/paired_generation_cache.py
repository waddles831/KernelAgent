"""Attested common draws for corresponding experimental generation slots.

Shared replay is experimental noise control, not an online memory namespace.
Every entry retains immutable producer request/cache/HTTP evidence. Incomplete
origins fail closed before any replacement call. Parallel arms serialize requests
for the same cache key.
"""
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path

ENV = 'KERNELAGENT_GENERATION_PAIR_SCOPE'
CONCURRENT_ENV = 'KERNELAGENT_CONCURRENT_PAIR_CACHE'
VERSION = 'replicate-task-slot-request-pair-v1'
OPTIMIZATION_VERSION = 'worker-phase-request-pair-v1'


def validate_memory_pair_group(configs, *, require_optimization=False):
    """Validate initial-generation coupling in prospective M contrasts.

    require_optimization explicitly checks opt-in main-worker pairing in O+ arms;
    neither form attests numerical correctness or whole-policy cost control.
    """
    if len(configs) not in (2, 4):
        raise ValueError('A paired memory group needs two or four arms')
    for config in configs:
        config.validate()
        if not config.generation_pair_id:
            raise ValueError('Every paired arm requires an explicit common draw scope')
    fields = ('memory_generation_anchor_protocol', 'generation_pair_id', 'model', 'api_base_url', 'random_seed', 'task_ids', 'task_range',
              'candidate_count', 'search_budget', 'cpu_worker_limit', 'evaluation_protocol',
              'invocation_protocol', 'llm_policy', 'llm_retry_policy', 'llm_phase_timeouts_s',
              'llm_timeout_s', 'generation_timeout_s', 'agent_test_timeout_s', 'evaluation_timeout_s',
              'num_correct_trials', 'correctness_allow_tf32',
              'benchmark_cache_policy', 'benchmark_warmup_ms', 'benchmark_rep_ms', 'compiler_cache_protocol')
    for key in fields:
        values = {json.dumps(getattr(c, key), sort_keys=True) for c in configs}
        if len(values) != 1:
            raise ValueError('Paired arm condition mismatch: ' + key)
    roots = {str(Path(c.generation_pair_cache_dir).resolve()) for c in configs}
    if len(roots) != 1:
        raise ValueError('Paired arms have different common cache roots')
    if len({str(c.resolved_kernelbench_root()) for c in configs}) != 1:
        raise ValueError('Paired arms use different task datasets')
    for optimize in {c.optimize for c in configs}:
        pair = [c for c in configs if c.optimize == optimize]
        if sorted(c.memory_mode for c in pair) != ['continual', 'off'] or len({c.gpu_id for c in pair}) != 1:
            raise ValueError('Each O stratum needs M-minus/M-plus on the same GPU')
        if optimize and require_optimization and any(c.optimization_pair_protocol != OPTIMIZATION_VERSION for c in pair):
            raise ValueError('O-plus arms lack main-worker optimization pairing')
        if optimize:
            for key in ('optimization_rounds', 'optimization_strategy', 'optimization_top_kernels',
                        'optimization_bottlenecks', 'optimization_max_no_improvement',
                        'optimization_timeout_s', 'optimization_worker_timeout_s',
                        'optimization_benchmark_timeout_s', 'optimization_profile_timeout_s',
                        'optimization_gpu_lock_timeout_s', 'timeout_protocol'):
                if len({json.dumps(getattr(c, key), sort_keys=True) for c in pair}) != 1:
                    raise ValueError('Paired optimizer condition mismatch: ' + key)
    return {'protocol': VERSION, 'pair_id': configs[0].generation_pair_id,
            'pair_cache_root': next(iter(roots)), 'arms': len(configs), 'validated': True}


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def call_rows(path, call_id):
    return [r for r in rows(path) if r.get('call_id') == call_id]


def verify_origin(path, api, cache_directory, reply=None, scope=None):
    path = Path(path)
    value = json.loads(path.read_text())
    if value['protocol'] not in (VERSION, OPTIMIZATION_VERSION) or path.parent.resolve() != Path(cache_directory).resolve():
        raise ValueError('Foreign paired replay origin')
    if path.name != value['cache_key'] + '.pair_origin.json':
        raise ValueError('Paired origin key/path mismatch')
    attempt = path.parent / (value['cache_key'] + '.pair_attempt.json')
    if file_sha(attempt) != value['attempt_sha256']:
        raise ValueError('Paired attempt reservation changed')
    attempted = json.loads(attempt.read_text())
    if attempted['status'] != 'completed' or attempted['producer_request'] != value['producer_request']:
        raise ValueError('Incomplete paired attempt')
    snapshot = value.get('producer_request_snapshot')
    producer_path = Path(value['producer_request'])
    if snapshot is None:
        request_path = producer_path
    else:
        request_path = path.parent / (value['cache_key'] + '.pair_request.json')
        if Path(snapshot) != request_path or request_path.is_symlink():
            raise ValueError('Paired producer request snapshot path mismatch')
        if producer_path.is_file() and file_sha(producer_path) != value['producer_request_sha256']:
            raise ValueError('Paired producer request changed')
    if file_sha(request_path) != value['producer_request_sha256']:
        raise ValueError('Paired producer request changed')
    producer = json.loads(request_path.read_text())
    if (producer['status'] != 'returned' or producer['request']['effective_api_params'] != api
            or producer['request']['cache_directory'] != str(Path(cache_directory).resolve())):
        raise ValueError('Paired producer/request scope mismatch')
    original = producer['reply']
    if scope is not None and producer['request'].get('paired_scope') != scope:
        raise ValueError('Paired producer position/replicate scope changed')
    if reply is not None and original != reply:
        raise ValueError('Paired reply differs from producer')
    entry = Path(cache_directory) / (value['cache_key'] + '.json')
    if file_sha(entry) != value['cache_entry_sha256']:
        raise ValueError('Paired cache entry changed')
    cached = json.loads(entry.read_text())
    if cached['cache_key'] != value['cache_key'] or cached['responses'] != [original]:
        raise ValueError('Paired cache response changed')
    call_id = original['request_metadata']['transport']['call_id']
    if call_rows(value['producer_transport_path'], call_id) != value['producer_transport_events']:
        raise ValueError('Paired original HTTP events changed')
    matches = [r for r in rows(value['producer_cache_event_path']) if r.get('cache_hit') is False and any(
        (m or {}).get('transport', {}).get('call_id') == call_id for m in r.get('request_metadata', []))]
    if (matches != [value['producer_cache_event']] or matches[0]['cache_hit'] is not False
            or matches[0].get('cache_key') != value['cache_key']):
        raise ValueError('Paired origin is not one independent producer draw')
    return value


@contextmanager
def request_scope(provider, api, packet, request_path, draw_index):
    scope_text = os.environ.get(ENV)
    if not scope_text:
        yield lambda reply: None
        return
    if api is None or api.get('n', 1) != 1:
        raise ValueError('Paired replay requires one effective provider response')
    scope = json.loads(scope_text)
    version = scope.get('protocol', VERSION)
    phase = packet['settings']['phase']
    allowed = {VERSION: ('generation', 'refinement'), OPTIMIZATION_VERSION: ('analysis', 'optimization', 'refinement', 'reflexion')}
    if version not in allowed or phase not in allowed[version]:
        raise ValueError('Unsupported paired generation phase')
    directory = Path(packet['cache_directory']).resolve() / phase / f'draw_{draw_index}'
    directory.mkdir(parents=True, exist_ok=True)
    endpoint = str(getattr(provider.client, 'base_url', '') or provider.base_url).rstrip('/')
    key = hashlib.sha256(json.dumps({'version': 1, 'endpoint': endpoint, 'provider': provider.name,
                                    'params': api}, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    entry, origin = directory / f'{key}.json', directory / f'{key}.pair_origin.json'
    attempt = directory / f'{key}.pair_attempt.json'
    previous = os.environ.get('KERNELAGENT_RESPONSE_CACHE_DIR')
    packet['cache_directory'] = str(directory)
    packet['paired_scope'] = dict(scope, protocol=version, phase=phase, draw_index=draw_index)
    packet['paired_origin'] = str(origin)
    with (directory / f'{key}.pair_lock').open('a') as lock:
        # The owning worker already bounds the complete generation or optimizer
        # phase, including any wait for the original producer.
        lock_mode = fcntl.LOCK_EX
        if os.environ.get(CONCURRENT_ENV) != '1':
            lock_mode |= fcntl.LOCK_NB
        fcntl.flock(lock, lock_mode)
        if entry.exists() != origin.exists():
            raise ValueError('Incomplete paired sample; no resample/recovery')
        replay_only = json.loads(os.environ.get('KERNELAGENT_PAIRED_REPLAY_ONLY_TASKS', '[]'))
        if isinstance(replay_only, dict):
            replay_only = replay_only.get(scope['pair_id'], [])
        if (version == VERSION and phase == 'generation'
                and scope['task_id'] in replay_only and not origin.exists()):
            raise ValueError('Recovery requires original candidate response; no replacement HTTP draw')
        if origin.exists():
            verify_origin(origin, api, directory, scope=packet['paired_scope'])
        else:
            with attempt.open('x') as handle:
                json.dump({'status': 'entered', 'producer_request': str(Path(request_path).resolve()), 'cache_key': key}, handle)
        os.environ['KERNELAGENT_RESPONSE_CACHE_DIR'] = str(directory)
        event_path = Path(os.environ['KERNELAGENT_RESPONSE_CACHE_EVENTS']).resolve()
        event_offset = event_path.stat().st_size if event_path.exists() else 0

        def finish(reply):
            original = asdict(reply)
            call_id = (reply.request_metadata or {}).get('transport', {}).get('call_id')
            if not call_id:
                raise ValueError('Paired sample lacks original transport call ID')
            # A replay reuses the original HTTP call ID, including on the same
            # arm after an operational interruption. Inspect just this call.
            with event_path.open('rb') as events:
                events.seek(event_offset)
                appended = [json.loads(line) for line in events if line.strip()]
            matches = [r for r in appended if any(
                (m or {}).get('transport', {}).get('call_id') == call_id for m in r.get('request_metadata', []))]
            if len(matches) != 1 or matches[0]['cache_key'] != key:
                raise ValueError('Paired cache event missing/ambiguous')
            event = matches[0]
            if event['cache_hit']:
                verify_origin(origin, api, directory, original, packet['paired_scope'])
                return
            if origin.exists():
                raise ValueError('Paired sample unexpectedly regenerated')
            transport_path = Path(os.environ['KERNELAGENT_LLM_EVENTS']).resolve()
            transport_path = transport_path.with_name(transport_path.stem + '_transport.jsonl')
            producer_request = Path(request_path).resolve()
            request_snapshot = directory / f'{key}.pair_request.json'
            with request_snapshot.open('xb') as handle:
                handle.write(producer_request.read_bytes())
            value = {'protocol': version, 'cache_key': key, 'cache_entry_sha256': file_sha(entry),
                     'producer_request': str(producer_request),
                     'producer_request_snapshot': str(request_snapshot),
                     'producer_request_sha256': file_sha(request_snapshot),
                     'producer_cache_event_path': str(event_path), 'producer_cache_event': event,
                     'producer_transport_path': str(transport_path),
                     'producer_transport_events': call_rows(transport_path, call_id)}
            temporary = attempt.with_suffix('.tmp')
            temporary.write_text(json.dumps({'status': 'completed', 'producer_request': str(Path(request_path).resolve()), 'cache_key': key}))
            temporary.replace(attempt)
            value['attempt_sha256'] = file_sha(attempt)
            published = origin.with_suffix('.tmp')
            with published.open('x') as handle:
                json.dump(value, handle, indent=2)
            published.replace(origin)
            verify_origin(origin, api, directory, original, packet['paired_scope'])

        try:
            yield finish
        finally:
            if previous is None:
                os.environ.pop('KERNELAGENT_RESPONSE_CACHE_DIR', None)
            else:
                os.environ['KERNELAGENT_RESPONSE_CACHE_DIR'] = previous
