"""Read-only verification of one completed paired worker's raw request evidence.

Callers supply the frozen expected position and actual input/output sources;
this audit does not infer them from the schedule it is checking. It certifies
request provenance, not correctness, GPU timing or whole-policy coverage.
"""
import json
from pathlib import Path

from .optimization_pairing import VERSION, CAPS
from .paired_generation_cache import verify_origin, rows, call_rows
from .timed_generation import digest


def audit(directory, *, expected_position, parent_source, returned_source,
          cache_events, transport_events):
    directory = Path(directory).resolve()
    state = json.loads((directory / 'schedule.json').read_text())
    if (state['protocol'] != VERSION or state['position'] != expected_position
            or state['caps'] != CAPS or state['status'] != 'completed'
            or state['local_round'] != 1 or 'error_type' in state
            or state['parent_sha256'] != digest(parent_source)
            or state['returned_kernel_sha256'] != digest(returned_source)
            or type(state['target_success']) is not bool):
        raise ValueError('Worker schedule/completion/source mismatch')
    p = expected_position
    root = Path(p['pair_cache_dir']).resolve() / p['pair_id']
    counts, paths = {}, set()
    producers = replays = 0
    events = rows(cache_events)
    for entry in state['requests']:
        component, phase = entry['component'], entry['phase']
        allowed = {'analysis': ('analysis',), 'candidate': ('optimization', 'refinement'),
                   'reflexion': ('reflexion',)}
        key = component + '/' + phase
        ordinal = counts.get(key, 0)
        if (phase not in allowed.get(component, ()) or entry['status'] != 'returned'
                or type(entry['ordinal']) is not int or entry['ordinal'] != ordinal
                or ordinal >= CAPS[phase]):
            raise ValueError('Worker phase/ordinal/cap mismatch')
        counts[key] = ordinal + 1
        path = directory / key / f'request_{ordinal}.json'
        paths.add(path)
        record = json.loads(path.read_text())
        request, reply = record['request'], record['reply']
        scope = dict(protocol=VERSION, pair_id=p['pair_id'], pair_root=str(root),
                     task_id=p['task_id'], global_round=p['global_round'],
                     worker_index=p['worker_index'], local_round=1,
                     component=component, phase=phase, draw_index=ordinal)
        cache = (root / 'optimization' / f"task_{p['task_id']}" /
                 f"global_{p['global_round']}" / f"worker_{p['worker_index']}" /
                 'local_1' / component / phase / f'draw_{ordinal}')
        if (record['status'] != 'returned' or request['model'] != p['model']
                or request['settings']['phase'] != phase
                or request['paired_scope'] != scope
                or request['cache_directory'] != str(cache)
                or type(reply['usage']['total_tokens']) is not int
                or reply['usage']['total_tokens'] < 0):
            raise ValueError('Worker raw request/scope/usage mismatch')
        origin = verify_origin(request['paired_origin'], request['effective_api_params'],
                               cache, reply, scope)
        if origin['protocol'] != VERSION:
            raise ValueError('Worker origin protocol mismatch')
        call_id = reply['request_metadata']['transport']['call_id']
        original = origin['producer_transport_events']
        for stage in ('attempt_started', 'http_request_started', 'completion_finished'):
            if sum(row.get('stage') == stage for row in original) != 1:
                raise ValueError('Worker original HTTP evidence incomplete')
        matches = [row for row in events if row.get('cache_key') == origin['cache_key']
                   and any((m or {}).get('transport', {}).get('call_id') == call_id
                           for m in row.get('request_metadata', []))]
        producer = Path(origin['producer_request']).resolve() == path
        if len(matches) != 1 or matches[0]['cache_hit'] is not (not producer):
            raise ValueError('Worker local cache event mismatch')
        local_http = call_rows(transport_events, call_id) if Path(transport_events).exists() else []
        if (producer and local_http != original) or (not producer and local_http):
            raise ValueError('Worker local HTTP/replay mismatch')
        producers += producer
        replays += not producer
    if counts != state['counts'] or paths != set(directory.rglob('request_*.json')):
        raise ValueError('Worker request inventory/count mismatch')
    # Zero model calls are not silently interpreted as a qualified source slot.
    if not paths:
        raise ValueError('No worker requests: explicit source execution evidence required')
    return {'protocol': VERSION, 'validated': True, 'request_records': len(paths),
            'new_local_http_requests': producers, 'paired_replays': replays,
            'scope': 'Main-worker request provenance only; no efficacy or whole-policy claim.'}
