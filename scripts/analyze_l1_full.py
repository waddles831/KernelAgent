"""Offline full-L1 analysis using the batch's predefined task groups and order."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics

from scripts.analyze_l1_diagnostic import analyze, geomean, read_records


def paired_comparison(minus, plus, task_ids):
    common = sorted(set(task_ids) & set(minus) & set(plus))
    ratios = [plus[t] / minus[t] for t in common]
    return {
        'task_ids': common, 'n': len(common),
        'minus_geomean': geomean(minus[t] for t in common),
        'plus_geomean': geomean(plus[t] for t in common),
        'memory_speedup_ratio_geomean': geomean(ratios),
        'memory_speedup_ratio_median': statistics.median(ratios) if ratios else None,
        'improved': sum(r > 1 for r in ratios),
        'regressed': sum(r < 1 for r in ratios),
        'equal': sum(r == 1 for r in ratios),
    }


def request_cost(run):
    events = read_records(run / 'llm_request_events.jsonl')
    cache = read_records(run / 'llm_response_cache_events.jsonl')
    completed = [e for e in events if e.get('status') == 'completed']
    by_phase = {}
    for phase in sorted({e.get('phase', 'unknown') for e in completed}):
        rows = [e for e in completed if e.get('phase', 'unknown') == phase]
        by_phase[phase] = {
            'actual_completed_requests': len(rows),
            'usage_missing': sum(not isinstance(e.get('usage'), dict) for e in rows),
            'prompt_tokens': sum((e.get('usage') or {}).get('prompt_tokens', 0) or 0 for e in rows),
            'completion_tokens': sum((e.get('usage') or {}).get('completion_tokens', 0) or 0 for e in rows),
            'reasoning_tokens': sum(((e.get('usage') or {}).get('completion_tokens_details') or {}).get('reasoning_tokens', 0) or 0 for e in rows),
            'sum_request_elapsed_s': sum(e.get('elapsed_s', 0) for e in rows),
            'empty_responses': sum(e.get('content_chars', 0) == 0 for e in rows),
            'finish_reasons': dict(Counter(e.get('finish_reason') for e in rows)),
        }
    return {
        'by_phase': by_phase,
        'actual_completed_requests': len(completed),
        'transport_http_requests_observed':sum((e.get('transport') or {}).get('http_requests_started',0) for e in events),
        'retried_logical_requests':sum((e.get('transport') or {}).get('attempts_started',0)>1 for e in events),
        'requests_without_transport_counts':sum(e.get('status') in ('completed','error') and 'http_requests_started' not in (e.get('transport') or {}) for e in events),
        'error_events': sum(e.get('status') == 'error' for e in events),
        'replayed_responses': sum(e.get('responses', 0) for e in cache if e.get('cache_hit')),
        'cache_hit_events': sum(bool(e.get('cache_hit')) for e in cache),
        'note': 'Token counts use actual completed API events only. Replayed original usage is not billed again. Failed requests may have unreported usage. Concurrent request durations are not wall time.',
    }


def analyze_full(batch):
    batch = Path(batch).resolve()
    plan = json.loads((batch / 'plan.json').read_text())
    manifest = json.loads((batch / 'task_type_manifest.json').read_text())
    order = plan['task_ids']
    manifest_ids = [t['task_id'] for t in manifest['tasks']]
    if len(set(manifest_ids)) != len(manifest_ids) or set(manifest_ids) != set(order):
        raise ValueError('Task type manifest must cover the planned task IDs exactly once')
    report = analyze(batch)
    report['utc'] = datetime.now(timezone.utc).isoformat()
    report['partial'] = not report['all_arms_complete']
    report['analysis_kind'] = 'full_l1'
    report.pop('full_run_requires_review', None)
    positions = {t: i for i, t in enumerate(order, 1)}
    groups = {t['task_id']: t['operator_group'] for t in manifest['tasks']}
    strata = {'position': {f'{lo}-{lo+19}': [t for t in order if lo <= positions[t] < lo+20]
                           for lo in range(1, len(order)+1, 20)},
              'operator': {g: [t for t in order if groups[t] == g]
                           for g in sorted(set(groups.values()))}}
    report['strata'] = strata
    entries = {e['name']: e for e in plan['runs']}
    scheduler_events = read_records(batch / 'scheduler_events.jsonl')
    for name, arm in report['arms'].items():
        run = batch / 'experiments' / name
        records = read_records(run / 'task_results.jsonl')
        arm['passed_count'] = arm['statuses'].get('passed', 0)
        arm['correctness_passed_count'] = sum(r.get('correct') is True for r in records)
        arm['correctness_unknown_count'] = sum('correct' not in r for r in records)
        arm['oom_after_correctness_task_ids'] = [r['task_id'] for r in records
            if r.get('correct') is True and r.get('evaluation_status') == 'oom']
        arm['success_fraction_planned'] = arm['passed_count'] / len(order)
        arm['success_fraction_recorded'] = arm['passed_count'] / len(records) if records else None
        arm['sum_task_elapsed_s'] = sum(r.get('elapsed_time_s', 0) or 0 for r in records)
        arm['cost'] = request_cost(run)
        health_path = batch / f'{name}_health.json'
        if health_path.exists():
            runner_pid = json.loads(health_path.read_text()).get('runner_pid')
            pauses = []
            evidence = batch / 'allocator_probe'
            for path in [evidence / 'boundary.json', *evidence.glob('supplement_boundary_*.json')]:
                if not path.exists():
                    continue
                boundary = json.loads(path.read_text())
                if boundary.get('runner_pid') != runner_pid:
                    continue
                events = boundary.get('events', [])
                starts = [e for e in events if e['event'] == 'runner_dispatch_stopped_current_children_continue']
                ends = [e for e in events if e['event'] == 'runner_resumed']
                idle = [e for e in events if e['event'] == 'existing_children_finished']
                if len(starts) == len(ends) == 1:
                    end = datetime.fromisoformat(ends[0]['utc'])
                    pauses.append({'evidence': str(path),
                        'dispatch_pause_s': (end-datetime.fromisoformat(starts[0]['utc'])).total_seconds(),
                        'observed_post_child_gap_s': (end-datetime.fromisoformat(idle[0]['utc'])).total_seconds() if len(idle)==1 else None})
            arm['cost']['diagnostic_pauses'] = pauses
            arm['cost']['diagnostic_pause_note'] = 'Reported wall durations include these pauses. Some paused time overlaps productive child work; do not subtract the entire dispatch pause. Timing samples and API token usage are separate.'
        starts = [e for e in scheduler_events if e.get('arm') == name and e.get('event') == 'arm_started']
        finishes = [e for e in scheduler_events if e.get('arm') == name and e.get('event') == 'arm_finished']
        if len(starts) == 1:
            start = datetime.fromisoformat(starts[0]['utc'])
            end = datetime.fromisoformat(finishes[0]['utc']) if len(finishes) == 1 else datetime.fromisoformat(report['utc'])
            arm['cost']['gpu_assignment_elapsed_s'] = (end - start).total_seconds()
            arm['cost']['gpu_assignment_interval_complete'] = len(finishes) == 1
        arm['arithmetic_mean_comparable_speedup'] = (
            statistics.mean(arm['valid_speedups'][t] for t in report['comparable_task_ids'])
            if report['comparable_task_ids'] else None)
        if entries[name]['memory_mode'] == 'continual':
            config = json.loads(Path(entries[name]['config']).read_text())
            store = Path(config['memory_dir'])
            retrievals = read_records(store / 'retrieval_log.jsonl')
            arm['memory_usage'] = {
                'stored_attempts': len(read_records(store / 'attempts.jsonl')),
                'stored_task_results': len(read_records(store / 'task_results.jsonl')),
                'retrieval_queries': len(retrievals),
                'nonempty_retrieval_queries': sum(bool(r.get('retrieved')) for r in retrievals),
                'retrieved_items': sum(len(r.get('retrieved') or []) for r in retrievals),
                'queries_with_prompt_block': sum((r.get('prompt_block_chars') or 0) > 0 for r in retrievals),
                'excluded_irrelevant': sum((r.get('_retrieval_stats') or {}).get('excluded_irrelevant', 0) for r in retrievals),
                'excluded_same_task': sum((r.get('_retrieval_stats') or {}).get('excluded_same_task', 0) for r in retrievals),
                'queries_by_round': dict(Counter(str(r.get('round_num', 'unknown')) for r in retrievals)),
                'store_bytes': sum(p.stat().st_size for p in store.rglob('*') if p.is_file()) if store.exists() else 0,
            }
    report['memory_comparisons'] = {}
    for optimize in (False, True):
        arms = [e for e in plan['runs'] if e['optimize'] == optimize]
        minus = [e for e in arms if e['memory_mode'] == 'off']
        plus = [e for e in arms if e['memory_mode'] == 'continual']
        if len(minus) != 1 or len(plus) != 1:
            raise ValueError('Full analysis expects one repeat and one M-/M+ pair per O condition')
        mn, pn = minus[0]['name'], plus[0]['name']
        ms, ps = report['arms'][mn]['valid_speedups'], report['arms'][pn]['valid_speedups']
        comparison = {'minus_arm': mn, 'plus_arm': pn,
                      'pairwise_valid': paired_comparison(ms, ps, order),
                      'four_arm_common_valid': paired_comparison(ms, ps, report['comparable_task_ids'])}
        for kind, buckets in strata.items():
            comparison[kind] = {label: {
                'planned_task_ids': ids,
                'minus_statuses': dict(Counter(t['status'] for t in report['arms'][mn]['tasks'] if t['task_id'] in ids)),
                'plus_statuses': dict(Counter(t['status'] for t in report['arms'][pn]['tasks'] if t['task_id'] in ids)),
                'pairwise_valid': paired_comparison(ms, ps, ids),
                'four_arm_common_valid': paired_comparison(ms, ps, set(ids) & set(report['comparable_task_ids'])),
            } for label, ids in buckets.items()}
        report['memory_comparisons']['O+' if optimize else 'O-'] = comparison
    report['limitations'] = [
        'One repeat; differences are descriptive and do not establish statistical significance.',
        'Fixed ascending task order confounds task position with operator composition; position trends do not establish causal learning.',
        'Performance geomeans exclude invalid outcomes. Status counts retain failures and OOM; compare success rates alongside speedups.',
        'Partial reports do not establish final memory benefit. The primary performance population is the common valid task set across all four arms.',
        'Task elapsed time includes API waits and CPU work; it is not measured active GPU time. No monetary cost is inferred without verified rates.',
    ]
    return report


def markdown(report):
    def fmt(value):
        return f'{value:.4f}x' if value is not None else 'unavailable'
    lines = ['# Full L1 2x2 analysis', '',
             f"Protocol: `{report['protocol']}`. Partial: {report['partial']}. Generated: {report['utc']}.", '',
             '| Arm | Recorded | Evaluation passed | Numerically correct | Statuses | Common-task geomean |',
             '| --- | --- | --- | --- | --- | --- |']
    for name, arm in report['arms'].items():
        lines.append(f"| {name} | {arm['recorded']}/{arm['expected']} | {arm['passed_count']} | {arm['correctness_passed_count']} | {arm['statuses']} | {fmt(arm['geomean_comparable_speedup'])} |")
    lines += ['', f"Four-arm common valid task IDs: {report['comparable_task_ids']}.", '',
              '| Optimization | Population | Tasks | M+/M- geometric ratio |',
              '| --- | --- | --- | --- |']
    for opt, comparison in report['memory_comparisons'].items():
        for population in ('four_arm_common_valid', 'pairwise_valid'):
            row = comparison[population]
            lines.append(f"| {opt} | {population} | {row['n']} | {fmt(row['memory_speedup_ratio_geomean'])} |")
    for kind in ('position', 'operator'):
        lines += ['', f'## Memory differences by {kind}', '',
                  '| Optimization | Stratum | Pairwise valid tasks | M+/M- geometric ratio | M- statuses | M+ statuses |',
                  '| --- | --- | --- | --- | --- | --- |']
        for opt, comparison in report['memory_comparisons'].items():
            for label, bucket in comparison[kind].items():
                row = bucket['pairwise_valid']
                lines.append(f"| {opt} | {label} | {row['n']} | {fmt(row['memory_speedup_ratio_geomean'])} | {bucket['minus_statuses']} | {bucket['plus_statuses']} |")
    lines += ['', '## Costs and retrieval', '']
    for name, arm in report['arms'].items():
        lines.append(f"- {name}: {arm['cost']['actual_completed_requests']} actual completed API requests; {arm['cost']['replayed_responses']} replayed responses; summed task wall duration {arm['sum_task_elapsed_s']:.1f} s.")
        pauses = arm['cost'].get('diagnostic_pauses') or []
        if pauses:
            lines.append(f"  Diagnostic dispatch pauses: {sum(p['dispatch_pause_s'] for p in pauses):.1f} s; some overlap productive child work. These are included in reported wall durations; see JSON for separate observed post-child gaps.")
        if 'memory_usage' in arm:
            memory = arm['memory_usage']
            lines.append(f"  Retrievals: {memory['nonempty_retrieval_queries']}/{memory['retrieval_queries']} nonempty; {memory['retrieved_items']} items. Store: {memory['stored_task_results']} task results, {memory['stored_attempts']} attempts.")
    lines += ['', 'Phase token usage, memory provenance and all per-task outcomes are in the accompanying JSON.', '', '## Limitations', '']
    lines += ['- ' + text for text in report['limitations']]
    lines += ['', '## Automatic analysis issues', '']
    lines += ['- ' + text for text in report['issues']] or ['None detected; source and runtime audits are still required.']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', required=True, type=Path)
    args = parser.parse_args()
    report = analyze_full(args.batch)
    (args.batch / 'full_analysis.json').write_text(json.dumps(report, indent=2) + '\n')
    (args.batch / 'full_analysis.md').write_text(markdown(report))
    print(json.dumps({'complete': report['all_arms_complete'], 'issues': report['issues'],
                      'common_tasks': len(report['comparable_task_ids'])}))


if __name__ == '__main__':
    main()
