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
        candidates = [(index, root / name) for index, name in list(enumerate(names)) + optional]
        # Older blocked views wrote selector logs beside snapshot directories.
        # These are live run logs, not copied evidence inside a numbered snapshot.
        candidates += [(index, root / 'memory_snapshots' / name) for index, name in optional]
        for branch in (root / 'kernels').glob('*/protected_continuation/memory_*'):
            candidates.extend((index, branch / name) for index, name in enumerate(names))
        for index, path in candidates:
            if str(path) in hashes or not path.exists():
                continue
            data = path.read_bytes()
            hashes[str(path)] = hashlib.sha256(data).hexdigest()
            streams[index].extend(json.loads(line) for line in data.decode().splitlines() if line.strip())
    return {**summarize(*streams), 'input_sha256': hashes, 'run_dirs': [str(r) for r in run_dirs],
            'missing_logs': [str(r / n) for r in run_dirs for n in names if not (r / n).exists()]}



def search_efficiency(run_dirs, *, treatment_run=None, opportunity_task_ids=()):
    """Exploratory budget/quality trajectories; never infer causality from cost."""
    import ast
    import math
    import statistics
    inputs = {}
    arms = []
    def load(path):
        data = path.read_bytes()
        inputs[str(path)] = hashlib.sha256(data).hexdigest()
        return json.loads(data)
    for root in run_dirs:
        result_path = root / 'task_results.jsonl'
        data = result_path.read_bytes()
        inputs[str(result_path)] = hashlib.sha256(data).hexdigest()
        rows = []
        for result in (json.loads(line) for line in data.decode().splitlines() if line.strip()):
            task = result['task_id']
            paths = list((root / 'kernels').glob(f'{task:03d}_*/timed_generation/result.json'))
            if len(paths) != 1:
                raise ValueError(f'Expected one generation trajectory for {root.name} task {task}')
            generation = load(paths[0])
            best = None
            token_sum = 0
            token_known = True
            curve = []
            slots = sorted(generation['slots'], key=lambda slot: slot['candidate_index'])
            indices = [slot['candidate_index'] for slot in slots]
            if indices != list(range(len(slots))):
                raise ValueError('Generation candidate indices must form the original contiguous budget')
            for slot in slots:
                usage = (slot.get('generation') or {}).get('usage') or {}
                tokens = usage.get('total_tokens')
                if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0:
                    token_sum += tokens
                else:
                    token_known = False
                measurement = slot.get('measurement') or {}
                latency = measurement.get('candidate_latency_ms')
                valid = (slot.get('status') == 'passed' and measurement.get('qualified') is True
                         and isinstance(latency, (int, float)) and not isinstance(latency, bool)
                         and math.isfinite(latency) and latency > 0)
                if valid:
                    best = latency if best is None else min(best, latency)
                curve.append({'candidate_budget': slot['candidate_index'] + 1,
                              'best_project_evaluator_latency_ms': best,
                              'cumulative_reported_generation_tokens': token_sum if token_known else None,
                              'this_candidate_valid': valid})
            opt = result.get('metadata', {}).get('optimization') or {}
            rows.append({'task_id': task, 'final_correct': result.get('correct'),
                         'final_project_evaluator_latency_ms': result.get('candidate_latency_ms'),
                         'task_elapsed_s': result.get('elapsed_time_s'),
                         'generation_budget_curve': curve,
                         'distinct_generation_candidate_asts': (len({ast.dump(ast.parse(slot['final_source']), include_attributes=False) for slot in slots if slot.get('status') == 'passed'}) if all(isinstance(slot.get('final_source'), str) for slot in slots if slot.get('status') == 'passed') else None),
                         'optimizer_initial_internal_ms': opt.get('initial_kernel_time_ms'),
                         'optimizer_final_internal_ms': opt.get('best_time_ms'),
                         'optimizer_rounds': opt.get('total_rounds'),
                         'optimizer_initial_sha256': opt.get('initial_kernel_sha256'),
                         'optimizer_final_sha256': opt.get('best_kernel_sha256'),
                         'quality_matched_time_to_threshold': None})
        cost = ledger([root])
        inputs.update(cost['input_sha256'])
        arms.append({'run_dir': str(root), 'tasks': rows, 'observed_cost': cost})
    comparisons = []
    if treatment_run is not None:
        treatment = next(a for a in arms if Path(a['run_dir']).resolve() == treatment_run.resolve())
        if not opportunity_task_ids:
            raise ValueError('Explicit prospective opportunity stratum IDs required')
        for control in arms:
            if control is treatment:
                continue
            paired = []
            for task in opportunity_task_ids:
                x = next(r for r in treatment['tasks'] if r['task_id'] == task)
                y = next(r for r in control['tasks'] if r['task_id'] == task)
                if not x['final_correct'] or not y['final_correct']:
                    raise ValueError('Cannot silently omit incorrect paired task')
                xc, yc = x['generation_budget_curve'], y['generation_budget_curve']
                if len(xc) != len(yc) or any(v['best_project_evaluator_latency_ms'] is None for v in xc + yc):
                    raise ValueError('Cannot silently omit an unmatched/invalid generation prefix')
                paired.append({'task_id': task,
                    'generation_prefix_auto_over_control': [a['best_project_evaluator_latency_ms']/b['best_project_evaluator_latency_ms'] for a,b in zip(xc,yc)],
                    'final_latency_auto_over_control': x['final_project_evaluator_latency_ms']/y['final_project_evaluator_latency_ms'],
                    'task_elapsed_auto_over_control': x['task_elapsed_s']/y['task_elapsed_s']})
            tc, cc = treatment['observed_cost'], control['observed_cost']
            known = all(not cost['terminal_events_missing_usage'] and not cost['transport_calls_without_terminal_event'] for cost in (tc,cc))
            comparisons.append({'control': Path(control['run_dir']).name,
                'opportunity_task_rows': paired,
                'generation_prefix_latency_GMR': [statistics.geometric_mean(r['generation_prefix_auto_over_control'][k] for r in paired) for k in range(len(paired[0]['generation_prefix_auto_over_control']))],
                'final_latency_GMR': statistics.geometric_mean(r['final_latency_auto_over_control'] for r in paired),
                'task_elapsed_GMR': statistics.geometric_mean(r['task_elapsed_auto_over_control'] for r in paired),
                'whole_trajectory_observed_token_ratio': tc['observed_usage'].get('total_tokens',0)/cc['observed_usage']['total_tokens'] if known and cc['observed_usage'].get('total_tokens') else None})
    return {'analysis': 'exploratory_search_efficiency_not_preregistered', 'arms': arms,
            'exploratory_paired_comparisons': comparisons,
            'opportunity_task_ids': list(opportunity_task_ids),
            'input_sha256': inputs,
            'scope': 'Generation prefix curves use original candidate-index budget and project-evaluator measurements, not request completion chronology. Reported generation tokens may include replay; authoritative paid usage is arm observed_cost including selection/distillation. Internal optimizer timing is separate from project evaluation. Fixed-round runs do not implement adaptive stopping; task elapsed time is not time to a common quality threshold and may omit inter-task consolidation. One-seed exposed-task comparison is not causal self-evolution evidence. Opportunity IDs are explicit input, not selected by latency. Prefix metrics are post-hoc; token ratios cover whole supplied trajectories including source acquisition. No historical verdict is changed.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--search-efficiency', action='store_true')
    parser.add_argument('--treatment-run', type=Path)
    parser.add_argument('--opportunity-task', type=int, action='append', default=[])
    args = parser.parse_args()
    report = search_efficiency(args.run_dir, treatment_run=args.treatment_run, opportunity_task_ids=args.opportunity_task) if args.search_efficiency else ledger(args.run_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'analysis': report['analysis'], 'arms': len(report['arms']), 'output': str(args.output)}) if args.search_efficiency else json.dumps({k: v for k, v in report.items() if k not in ['input_sha256', 'run_dirs']}))


if __name__ == '__main__':
    main()
