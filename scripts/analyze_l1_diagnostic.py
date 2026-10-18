"""Offline diagnostic report; no GPU work/model calls or automatic promotion."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


def positive(value):
    return isinstance(value, (float, int)) and math.isfinite(value) and value > 0


def geomean(values):
    values = [v for v in values if positive(v)]
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else None


def read_records(path):
    return [json.loads(line) for line in path.read_text().splitlines(keepends=True)
            if line.endswith('\n') and line.strip()] if path.exists() else []


def summarize_arm(records, optimize):
    valid = []
    incomplete_optimization = []
    for record in records:
        optimization = record.get('metadata', {}).get('optimization') or {}
        if optimize and record.get('agent_success') and not (
                optimization.get('success') and optimization.get('optimized')):
            incomplete_optimization.append(record['task_id'])
            continue
        if record.get('evaluation_status') == 'passed' and positive(record.get('speedup')):
            valid.append(record)
    return {'recorded': len(records),
            'statuses': dict(Counter(r.get('evaluation_status') for r in records)),
            'incomplete_optimization_task_ids': incomplete_optimization,
            'valid_performance_task_ids': [r['task_id'] for r in valid],
            'geomean_valid_speedup': geomean(r['speedup'] for r in valid),
            'valid_speedups': {r['task_id']: r['speedup'] for r in valid}}


def analyze(batch):
    batch = Path(batch).resolve()
    plan = json.loads((batch / 'plan.json').read_text())
    report = {'batch': str(batch), 'protocol': plan.get('fairness_protocol'),
              'selected_task_ids': plan['task_ids'], 'arms': {}, 'issues': [],
              'full_run_requires_review': True}
    cold_hashes = {}
    for entry in plan['runs']:
        name = entry['name']
        run = Path(entry['reused_run']) if entry.get('reused_run') else batch / 'experiments' / name
        records = read_records(run / 'task_results.jsonl')
        arm = summarize_arm(records, entry['optimize'])
        arm['expected'] = len(plan['task_ids'])
        arm['complete'] = arm['recorded'] == arm['expected']
        arm['gpu_id'] = entry.get('gpu_id')
        arm['memory_mode'] = entry['memory_mode']
        health = batch / f'{name}_health.json'
        if health.exists():
            arm['monitor_issue'] = json.loads(health.read_text()).get('issue')
            if arm['monitor_issue']:
                report['issues'].append(f'{name}: {arm["monitor_issue"]}')
        if arm['incomplete_optimization_task_ids']:
            report['issues'].append(f'{name}: incomplete optimization at {arm["incomplete_optimization_task_ids"]}')
        for record in records:
            memory = record.get('metadata', {}).get('memory') or {}
            if memory.get('error'):
                report['issues'].append(f'{name}/{record["task_id"]}: memory ingestion failed')
        retrievals = [r for p in run.glob('kernels/*/generation_memory_retrievals.jsonl')
                      for r in read_records(p)]
        arm['generation_retrievals'] = len(retrievals)
        arm['generation_retrievals_with_items'] = sum(bool(r.get('retrieved')) for r in retrievals)
        events = read_records(run / 'llm_response_cache_events.jsonl')
        arm['cache_hits'] = sum(bool(e.get('cache_hit')) for e in events)
        arm['logical_api_calls'] = sum(e.get('actual_api_calls', 0) for e in events)
        first_id = plan['task_ids'][0]
        paths = list(run.glob(f'kernels/{first_id:03d}_*/kernel_function.py'))
        if paths:
            cold_hashes[name] = hashlib.sha256(paths[0].read_bytes()).hexdigest()
        report['arms'][name] = arm
    report['all_arms_complete'] = all(arm['complete'] for arm in report['arms'].values())
    report['cold_start_kernel_hashes'] = cold_hashes
    if len(set(cold_hashes.values())) > 1:
        report['issues'].append('First-task starting kernel hashes differ across recorded arms')
    sets = [set(arm['valid_performance_task_ids']) for arm in report['arms'].values()]
    common = sorted(set.intersection(*sets)) if sets else []
    report['comparable_task_ids'] = common
    for arm in report['arms'].values():
        arm['geomean_comparable_speedup'] = geomean(arm['valid_speedups'][task] for task in common)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', required=True, type=Path)
    args = parser.parse_args()
    report = analyze(args.batch)
    (args.batch / 'diagnostic_analysis.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['# Representative-task diagnostic', '',
             f'Protocol: `{report["protocol"]}`. All arms complete: {report["all_arms_complete"]}.', '',
             '| Arm | GPU | Recorded | Statuses | Valid comparable geomean |',
             '| --- | --- | --- | --- | --- |']
    for name, arm in report['arms'].items():
        mean = arm['geomean_comparable_speedup']
        value = f'{mean:.3f}x' if mean is not None else 'not available'
        lines.append(f'| {name} | {arm["gpu_id"]} | {arm["recorded"]}/{arm["expected"]} | {arm["statuses"]} | {value} |')
    lines += ['', f'Comparable task IDs: {report["comparable_task_ids"]}.', '',
              'O+ records without a successful optimization stage are excluded from performance comparison even if the fallback kernel passed.', '',
              '## Issues', '']
    lines += [f'- {issue}' for issue in report['issues']] or ['No automatic protocol issues found.']
    lines += ['', 'A single pilot is exploratory. Review failure logs, numerical policy, optimization gains and retrieval evidence before any full run.']
    (args.batch / 'diagnostic_analysis.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'complete': report['all_arms_complete'], 'issues': report['issues'],
                      'comparable_task_ids': report['comparable_task_ids']}, indent=2))


if __name__ == '__main__':
    main()
