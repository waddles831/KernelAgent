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
    tasks = []
    for record in records:
        metadata = record.get('metadata') or {}
        optimization = metadata.get('optimization') or {}
        stage = metadata.get('optimization_stage') or {}
        complete = bool(optimization.get('success') and optimization.get('optimized')) if optimize else False
        sampling = ((metadata.get('benchmark') or {}).get('metadata') or {}).get('benchmark_sampling') or {}
        tasks.append({
            'task_id': record['task_id'], 'status': record.get('evaluation_status'),
            'final_speedup_vs_compile': record.get('speedup'),
            'optimization_stage': stage.get('status', 'completed' if complete else 'unknown' if optimize else 'not_requested'),
            'optimization_rounds': optimization.get('total_rounds'),
            'kernel_changed': optimization.get('kernel_changed') if complete else None,
            'optimizer_speedup_vs_initial': optimization.get('optimizer_speedup_vs_initial') if complete else None,
            'runtime_improved': optimization.get('runtime_improved') if complete else None,
            'selected_program_id': optimization.get('selected_program_id'),
            'round_outcomes': optimization.get('round_outcomes') or [],
            'benchmark_sampling': sampling,
        })
        if optimize and record.get('agent_success') and not (
                optimization.get('success') and optimization.get('optimized')):
            incomplete_optimization.append(record['task_id'])
            continue
        if record.get('evaluation_status') == 'passed' and positive(record.get('speedup')):
            valid.append(record)
    return {'recorded': len(records), 'tasks': tasks,
            'optimization_gain_task_ids': [r['task_id'] for r in tasks if r['kernel_changed'] and r['runtime_improved']],
            'optimization_unchanged_task_ids': [r['task_id'] for r in tasks if r['kernel_changed'] is False],
            'statuses': dict(Counter(r.get('evaluation_status') for r in records)),
            'incomplete_optimization_task_ids': incomplete_optimization,
            'valid_performance_task_ids': [r['task_id'] for r in valid],
            'geomean_valid_speedup': geomean(r['speedup'] for r in valid),
            'valid_speedups': {r['task_id']: r['speedup'] for r in valid}}


def audit_memory_provenance(store, task_order):
    """Resolve immutable evidence IDs and check task order, not timing claims."""
    store = Path(store)
    evidence = {r['record_id']: r.get('task_id')
                for name in ('attempts.jsonl', 'task_results.jsonl')
                for r in read_records(store / name)}
    positions = {task: i for i, task in enumerate(task_order)}
    violations, unresolved = [], []
    retrievals = read_records(store / 'retrieval_log.jsonl')
    references = 0
    for retrieval in retrievals:
        target = retrieval.get('task_id')
        for item in retrieval.get('retrieved') or []:
            ids = item.get('evidence_ids') or ([item.get('source_id')] if item.get('kind') != 'summary' else [])
            for source in ids:
                references += 1
                source_task = evidence.get(source)
                detail = {'query_task_id': target, 'source_id': source, 'source_task_id': source_task}
                if source_task not in positions or target not in positions:
                    unresolved.append(detail)
                elif positions[source_task] >= positions[target]:
                    violations.append(detail)
    return {'retrieval_records': len(retrievals), 'references_checked': references,
            'same_or_future_task_references': violations, 'unresolved_references': unresolved}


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
        arm['complete'] = [r['task_id'] for r in records] == plan['task_ids']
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
        if entry['memory_mode'] == 'continual':
            config_path = entry.get('config')
            config = json.loads(Path(config_path).read_text()) if config_path else {}
            store = Path(config.get('memory_dir') or batch / 'memory' / name)
            arm['memory_provenance'] = audit_memory_provenance(store, plan['task_ids'])
            if arm['memory_provenance']['same_or_future_task_references']:
                report['issues'].append(f'{name}: memory contains same/future-task evidence')
            if arm['memory_provenance']['unresolved_references']:
                report['issues'].append(f'{name}: memory evidence references could not be resolved')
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
    lines += ['', '## Per-task outcomes', '',
              '| Arm | Task | Evaluation | Final vs compile | Optimizer stage | Rounds | Changed | Internal vs initial |',
              '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for name, arm in report['arms'].items():
        for task in arm['tasks']:
            final, internal = task['final_speedup_vs_compile'], task['optimizer_speedup_vs_initial']
            final_text = f'{final:.3f}x' if positive(final) else 'unavailable'
            internal_text = f'{internal:.3f}x' if positive(internal) else 'unavailable'
            lines.append(f'| {name} | {task["task_id"]} | {task["status"]} | {final_text} | {task["optimization_stage"]} | {task["optimization_rounds"]} | {task["kernel_changed"]} | {internal_text} |')
    lines += ['', 'Internal optimizer gain is measured against its starting kernel; final speedup uses torch.compile. An unchanged program is not evidence of an optimization improvement.', '']
    for name, arm in report['arms'].items():
        provenance = arm.get('memory_provenance')
        if provenance:
            lines.append(f"Memory provenance for {name}: {provenance['references_checked']} evidence references checked; "
                         f"{len(provenance['same_or_future_task_references'])} same/future-task references; "
                         f"{len(provenance['unresolved_references'])} unresolved references.")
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
