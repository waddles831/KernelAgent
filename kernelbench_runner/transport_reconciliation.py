"""Read-only, exhaustive model-action/HTTP/cache accounting for completed arms."""
import json
import hashlib
from pathlib import Path

from .generation_control import Control, OPTIMIZATION_VERSION, audit as audit_control, sha
from .paired_generation_cache import verify_origin


def reconcile(policy_path, policy_sha256, run_root):
    root = Path(run_root).resolve()
    control = Control(policy_path, policy_sha256)
    audit_control(policy_path, policy_sha256)
    with control.locked():
        state = json.loads(control.ledger.read_text())
        if (control.policy['protocol'] != OPTIMIZATION_VERSION or state['status'] != 'completed'
                or state['active'] is not None or state['unknown_usage']):
            raise ValueError('Transport reconciliation requires a completed known-usage policy')
        actions = [a for a in state['actions'] if a['kind'] == 'model']
        requests = {Path(a['evidence']).resolve() for a in actions}
        if len(requests) != len(actions) or requests != {p.resolve() for p in root.rglob('request_*.json')}:
            raise ValueError('Model action/raw request inventory mismatch')
        consumed = set()
        fresh, private_replays, paired_replays, tokens = {}, [], [], 0

        def read(path):
            path = Path(path).resolve()
            if not path.is_relative_to(root):
                raise ValueError('Local transport evidence outside arm root')
            return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

        for action in actions:
            path = Path(action['evidence']).resolve()
            record = json.loads(path.read_text())
            if action['status'] != 'completed' or record['status'] != 'returned':
                raise ValueError('Unresolved model outcome/billing preserved; cannot certify completion')
            request, reply = record['request'], record['reply']
            usage = reply['usage']['total_tokens']
            if type(usage) is not int or usage < 0 or action['observed_tokens'] != usage:
                raise ValueError('Model raw usage/action mismatch')
            tokens += usage
            transport = reply['request_metadata']['transport']
            call_id = transport['call_id']
            if (transport['retry_policy'] != 'single-attempt-v1' or transport['max_attempts'] != 1
                    or transport['attempts_started'] != 1 or transport['http_requests_started'] != 1
                    or transport['sdk_max_retries'] != 0):
                raise ValueError('Unbounded/nested model transport')
            selected = {}
            if set(record['event_ranges']) != {'transport', 'cache'}:
                raise ValueError('Missing actual model transport/cache ranges')
            for key, span in record['event_ranges'].items():
                log = Path(span['path']).resolve()
                rows = read(log)
                start, end = span['start'], span['end']
                if type(start) is not int or type(end) is not int or not 0 <= start <= end <= len(rows):
                    raise ValueError('Invalid model event range')
                selected[key] = rows[start:end]
                for index in range(start, end):
                    identity = (log, index)
                    if identity in consumed:
                        raise ValueError('Overlapping model event ranges')
                    consumed.add(identity)
            cache = selected['cache']
            if len(cache) != 1 or cache[0]['responses'] != 1:
                raise ValueError('Missing/ambiguous cache disposition')
            event = cache[0]
            expected_key = hashlib.sha256(json.dumps({'version': 1,
                'endpoint': request['provider_endpoint'], 'provider': request['provider_name'],
                'params': request['effective_api_params']}, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            if event['cache_key'] != expected_key:
                raise ValueError('Cache key differs from effective API request')
            if (event['original_usage'] != [reply['usage']]
                    or event['request_metadata'] != [reply['request_metadata']]):
                raise ValueError('Cache reply/usage provenance mismatch')
            entry = Path(request['cache_directory']) / (event['cache_key'] + '.json')
            cached = json.loads(entry.read_text())
            if cached['cache_key'] != event['cache_key'] or cached['responses'] != [reply]:
                raise ValueError('Cached response differs from observed model reply')
            if request.get('paired_origin'):
                origin = verify_origin(request['paired_origin'], request['effective_api_params'],
                                       request['cache_directory'], reply, request['paired_scope'])
                if origin['protocol'] != request['paired_scope']['protocol']:
                    raise ValueError('Paired replay origin protocol mismatch')
            if event['cache_hit'] is False:
                if action.get('http_entry_authorized') is not True:
                    raise ValueError('Fresh HTTP lacks pretransport lease authorization')
                local = selected['transport']
                if any(row.get('call_id') != call_id for row in local):
                    raise ValueError('Unattributed transport within model action')
                for stage in ('attempt_started', 'http_request_started', 'completion_finished'):
                    if sum(row.get('stage') == stage for row in local) != 1:
                        raise ValueError('Incomplete/duplicated fresh HTTP request')
                if event['actual_api_calls'] != 1 or call_id in fresh:
                    raise ValueError('Duplicate fresh model draw')
                fresh[call_id] = record
            elif event['cache_hit'] is True:
                if action.get('http_entry_authorized'):
                    raise ValueError('Cache replay unexpectedly authorized new HTTP')
                if selected['transport'] or event['actual_api_calls'] != 0:
                    raise ValueError('Cache replay performed local HTTP')
                if request.get('paired_origin'):
                    paired_replays.append(call_id)
                else:
                    producer = fresh.get(call_id)
                    if (producer is None or producer['reply'] != reply
                            or producer['request']['effective_api_params'] != request['effective_api_params']
                            or producer['request']['cache_directory'] != request['cache_directory']):
                        raise ValueError('Private replay has no prior owned producer')
                    private_replays.append(call_id)
            else:
                raise ValueError('Invalid cache disposition')
        # Inspect every JSONL in the declared private arm, including unexpected
        # filenames. Main-worker and paid memory-helper logs share this rule.
        for log in root.rglob('*.jsonl'):
            for index, row in enumerate(read(log)):
                if (('stage' in row and 'call_id' in row)
                        or row.get('stage') in ('attempt_started', 'http_request_started', 'completion_finished', 'attempt_failed')
                        or ('cache_hit' in row and 'cache_key' in row)):
                    if (log.resolve(), index) not in consumed:
                        raise ValueError('Unbudgeted/unattributed HTTP or cache event')
        if tokens != state['observed_tokens']:
            raise ValueError('Whole-policy logical usage mismatch')
        return {'protocol': 'whole-policy-transport-reconciliation-v1', 'validated': True,
                'model_actions': len(actions), 'new_local_http_requests': len(fresh),
                'private_cache_replays': len(private_replays), 'paired_replays': len(paired_replays),
                'logical_observed_tokens': tokens, 'dollar_cost': None,
                'ledger_sha256': sha(control.ledger),
                'request_sha256': {str(p): sha(p) for p in sorted(requests)},
                'jsonl_sha256': {str(p.resolve()): sha(p) for p in sorted(root.rglob('*.jsonl'))}}
