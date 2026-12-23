"""Analyze all planned online trajectories, retaining failures and absent tasks.

This reads artifacts only, and never releases a gate. Paired timing estimates
condition on joint success; coverage denominators remain all planned tasks.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from scripts.audit_memory_v5 import rows


def geometric(values):
    return math.exp(statistics.mean(math.log(v) for v in values)) if values else None


def valid_speed(row):
    value = row.get('speedup')
    return (row.get('evaluation_status') == 'passed' and row.get('correct') is True
            and isinstance(value, (int, float)) and math.isfinite(value) and value > 0)


def analyze(batch, stage):
    plan_path = batch / 'plan.json'
    plan = json.loads(plan_path.read_text())
    targets = set(plan['transfer_tasks'] if stage in ('transfer', 'e2e_transfer') else
                  plan['fixed_tasks'] if stage == 'fixed_optimization' else plan['development_tasks'])
    report = {'stage': stage, 'complete': True, 'runs': [], 'comparisons': [],
        'interpretation': 'Online policy effect with endogenous histories. Timing estimates condition on joint success; absent and failed tasks remain in planned coverage. No task bootstrap is an LLM repeat.',
        'inputs': {str(plan_path): hashlib.sha256(plan_path.read_bytes()).hexdigest()}}
    flat = []
    lookup = {}
    for entry in plan['runs']:
        if entry['stage'] != stage:
            continue
        cp = Path(entry['config'])
        ep = batch / 'controllers' / entry['name'] / 'effective_config.json'
        if ep.exists():
            cp = Path(json.loads(ep.read_text())['config'])
        cfg = json.loads(cp.read_text())
        run = Path(cfg['output_root']) / cfg['experiment_name']
        result_path = run / 'task_results.jsonl'
        actual = rows(result_path)
        tids = [r['task_id'] for r in actual]
        if len(tids) != len(set(tids)):
            raise ValueError(f'Duplicate task results: {run}')
        if tids != cfg['task_ids'][:len(tids)]:
            raise ValueError(f'Non-prefix task results: {run}')
        by_id = {r['task_id']: r for r in actual}
        lookup[(entry['repeat'], entry['policy'])] = (cfg['task_ids'], by_id)
        complete = tids == cfg['task_ids']
        report['complete'] &= complete
        for p in [cp, result_path]:
            if p.exists():
                report['inputs'][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        groups = {}
        for label, ids in [('primary', [t for t in cfg['task_ids'] if t in targets]), ('all', cfg['task_ids'])]:
            passing = [by_id[t]['speedup'] for t in ids if t in by_id and valid_speed(by_id[t])]
            groups[label] = {'planned': len(ids), 'observed': sum(t in by_id for t in ids),
                'valid': len(passing), 'failed_observed': sum(t in by_id and not valid_speed(by_id[t]) for t in ids),
                'missing': sum(t not in by_id for t in ids), 'geomean_conditional': geometric(passing),
                'median_conditional': statistics.median(passing) if passing else None,
                'fast_p_1_all_planned': sum(v > 1 for v in passing) / len(ids) if ids else None,
                'fast_p_2_all_planned': sum(v > 2 for v in passing) / len(ids) if ids else None}
        report['runs'].append({'name': entry['name'], 'repeat': entry['repeat'], 'policy': entry['policy'],
            'complete': complete, 'groups': groups,
            'observed_elapsed_s': sum(r.get('elapsed_time_s') or 0 for r in actual),
            'cost_scope': 'Recorded task elapsed only; excludes uncommitted failures and is not aggregate API/GPU cost.'})
        for position, tid in enumerate(cfg['task_ids'], 1):
            row = by_id.get(tid, {})
            flat.append({'run': entry['name'], 'repeat': entry['repeat'], 'policy': entry['policy'],
                'task_id': tid, 'position': position, 'primary': tid in targets,
                'status': row.get('evaluation_status', 'not_observed'),
                'valid_speed': valid_speed(row), 'speedup': row.get('speedup'),
                'baseline_latency_ms': row.get('baseline_latency_ms'),
                'candidate_latency_ms': row.get('candidate_latency_ms'), 'error': row.get('error')})
    repeats = sorted({e['repeat'] for e in plan['runs'] if e['stage'] == stage})
    for repeat in repeats:
        for control in ['disabled', 'random']:
            normal_ids, normal = lookup[(repeat, 'normal')]
            control_ids, other = lookup[(repeat, control)]
            if normal_ids != control_ids:
                raise ValueError('Paired arms have different task lists')
            for label, ids in [('primary', [t for t in normal_ids if t in targets]), ('all', normal_ids)]:
                pairs = [{'task_id': t, 'ratio': normal[t]['speedup'] / other[t]['speedup']}
                         for t in ids if t in normal and t in other and valid_speed(normal[t]) and valid_speed(other[t])]
                ratios = [p['ratio'] for p in pairs]
                report['comparisons'].append({'repeat': repeat, 'comparison': 'normal/' + control, 'group': label,
                    'planned': len(ids), 'joint_valid': len(pairs), 'excluded_from_timing': [t for t in ids if t not in {p['task_id'] for p in pairs}],
                    'geomean_ratio_conditional': geometric(ratios),
                    'median_ratio_conditional': statistics.median(ratios) if ratios else None,
                    'improved_gt_2pct': sum(v > 1.02 for v in ratios),
                    'regressed_gt_2pct': sum(v < 1 / 1.02 for v in ratios), 'per_task': pairs})
    report['inference_ready'] = report['complete']
    return report, flat


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--stage', choices=['generation', 'fixed_optimization', 'transfer', 'e2e_development', 'e2e_transfer'], required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    report, flat = analyze(args.batch, args.stage)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'analysis.json').write_text(json.dumps(report, indent=2) + '\n')
    if flat:
        with (args.output / 'per_task.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    print(json.dumps({'complete': report['complete'], 'runs': len(report['runs']), 'planned_rows': len(flat),
                      'inference_ready': report['inference_ready']}))


if __name__ == '__main__':
    main()
