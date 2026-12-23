"""Observed API cost ledger. No pricing assumptions or invented failed-call usage."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def summarize(event_rows, transport_rows, cache_rows):
    calls = {}
    anonymous = []
    for row in event_rows:
        key = (row.get('transport') or {}).get('call_id') or row.get('response_id')
        if key is None:
            anonymous.append(row)
        elif key in calls and calls[key] != row:
            raise ValueError('Conflicting events for the same API call')
        else:
            calls[key] = row
    events = list(calls.values()) + anonymous
    usage = Counter()
    phases = Counter()
    phase_usage = {}
    for row in events:
        phase = row.get('phase', 'unknown')
        phases[phase] += 1
        phase_usage.setdefault(phase, Counter())
        for field in ['prompt_tokens', 'completion_tokens', 'total_tokens', 'prompt_cache_hit_tokens', 'prompt_cache_miss_tokens']:
            value = (row.get('usage') or {}).get(field)
            if isinstance(value, (int, float)):
                usage[field] += value
                phase_usage[phase][field] += value
    attempts = {(r.get('call_id'), r.get('attempt')) for r in transport_rows if r.get('stage') == 'attempt_started'}
    http = {(r.get('call_id'), r.get('attempt')) for r in transport_rows if r.get('stage') == 'http_request_started'}
    completed_transport = {r.get('call_id') for r in transport_rows if r.get('stage') == 'completion_finished'}
    transport_ids = {r.get('call_id') for r in transport_rows if r.get('call_id')}
    return {'logical_calls_with_terminal_events': len(events),
        'terminal_statuses': dict(Counter(r.get('status', 'unknown') for r in events)),
        'calls_by_phase': dict(phases), 'observed_usage': dict(usage),
        'observed_usage_by_phase': {phase: dict(values) for phase, values in phase_usage.items()},
        'terminal_events_missing_usage': sum(not r.get('usage') for r in events),
        'summed_logical_elapsed_s': sum(r.get('elapsed_s', 0) for r in events),
        'transport_attempts_started': len(attempts), 'http_requests_started': len(http),
        'transport_calls_without_terminal_event': sorted(transport_ids - set(calls)),
        'transport_calls_finished': len(completed_transport),
        'local_response_cache_hits': sum(r.get('cache_hit') is True for r in cache_rows),
        'local_response_cache_misses': sum(r.get('cache_hit') is False for r in cache_rows),
        'scope': 'Observed events only. Failed or interrupted calls may incur unreported billed tokens. Summed parallel latency is not wall time. Provider prompt-cache tokens differ from local response replay. Cache original_usage is not added to paid usage.'}


def ledger(run_dirs):
    streams = [[], [], []]
    hashes = {}
    names = ['llm_request_events.jsonl', 'llm_request_events_transport.jsonl', 'llm_response_cache_events.jsonl']
    optional = [(index, name) for prefix in ('llm_distillation_events', 'llm_semantic_selection_events')
                for index, name in enumerate((prefix + '.jsonl', prefix + '_transport.jsonl',
                                              prefix + '.jsonl.cache.jsonl'))]
    for root in run_dirs:
        for index, name in list(enumerate(names)) + optional:
            path = root / name
            if not path.exists():
                continue
            data = path.read_bytes()
            hashes[str(path)] = hashlib.sha256(data).hexdigest()
            streams[index].extend(json.loads(line) for line in data.decode().splitlines() if line.strip())
    return {**summarize(*streams), 'input_sha256': hashes, 'run_dirs': [str(r) for r in run_dirs],
            'missing_logs': [str(r / n) for r in run_dirs for n in names if not (r / n).exists()]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = ledger(args.run_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ['input_sha256', 'run_dirs']}))


if __name__ == '__main__':
    main()
