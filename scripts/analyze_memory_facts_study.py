"""Paired factorial-policy summaries with every planned task retained."""
import hashlib
import json
import statistics
from pathlib import Path

from scripts.analyze_memory_v5_online import geometric, valid_speed
from scripts.audit_memory_v5 import rows


def analyze(batch, stage):
    batch = Path(batch)
    plan = json.loads((batch / 'plan.json').read_text())
    targets = plan['development_primary' if stage == 'development' else 'holdout_primary']
    report = {'stage': stage, 'complete': True, 'primary_tasks': targets,
              'runs': [], 'comparisons': [], 'input_sha256': {},
              'scope': 'Online policy effects with endogenous histories. Paired latency ratios condition on joint correctness success; all missing/failed planned outcomes remain in coverage. Repeats are independent trajectories, not tasks or timing samples.'}
    lookup = {}
    reused_lookup = {}
    for entry in plan['runs']:
        if entry['stage'] != stage:
            continue
        cp = Path(entry['config'])
        effective = batch / 'controllers' / entry['name'] / 'effective_config.json'
        if effective.exists():
            cp = Path(json.loads(effective.read_text())['config'])
        config = json.loads(cp.read_text())
        path = Path(config['output_root']) / config['experiment_name'] / 'task_results.jsonl'
        actual = rows(path)
        ids = [row['task_id'] for row in actual]
        if ids != config['task_ids'][:len(ids)] or len(ids) != len(set(ids)):
            raise ValueError('Non-prefix/duplicate task outcomes: ' + entry['name'])
        by_id = {row['task_id']: row for row in actual}
        lookup[(entry['repeat'], entry['arm'])] = by_id
        reused_lookup[(entry['repeat'], entry['arm'])] = bool(entry.get('reused_evidence'))
        complete = ids == config['task_ids']
        report['complete'] &= complete
        coverage = {}
        for label, planned in [('primary', targets), ('all', config['task_ids'])]:
            valid = [by_id[t]['speedup'] for t in planned if t in by_id and valid_speed(by_id[t])]
            coverage[label] = {'planned': len(planned), 'observed': sum(t in by_id for t in planned),
                               'valid': len(valid), 'missing': sum(t not in by_id for t in planned),
                               'failed_observed': sum(t in by_id and not valid_speed(by_id[t]) for t in planned),
                               'geomean_speedup_vs_compile_conditional': geometric(valid)}
        report['runs'].append(dict(name=entry['name'], repeat=entry['repeat'], arm=entry['arm'],
                                   complete=complete, coverage=coverage,
                                   reused_unaffected_control=bool(entry.get('reused_evidence')),
                                   source_run=str(Path(config['output_root'])/config['experiment_name'])))
        for source in (cp, path):
            if source.exists():report['input_sha256'][str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    contrasts = plan['primary_contrasts' if stage == 'development' else 'holdout_contrasts']
    for contrast in contrasts:
        treatment, control = contrast.split('/')
        for repeat in (1, 2, 3):
            left, right = lookup.get((repeat, treatment), {}), lookup.get((repeat, control), {})
            paired = []
            for task in targets:
                l, r = left.get(task, {}), right.get(task, {})
                if valid_speed(l) and valid_speed(r):
                    ratio = r['candidate_latency_ms'] / l['candidate_latency_ms']
                    paired.append({'task_id': task, 'ratio': ratio})
            ratios = [row['ratio'] for row in paired]
            report['comparisons'].append(dict(contrast=contrast, repeat=repeat, planned=len(targets),
                contains_reused_evidence=(reused_lookup.get((repeat,treatment),False) or reused_lookup.get((repeat,control),False)),
                jointly_valid=len(ratios), unavailable=len(targets)-len(ratios), paired=paired,
                geomean_ratio=geometric(ratios), median_ratio=statistics.median(ratios) if ratios else None,
                improved_gt2pct=sum(x>1.02 for x in ratios), regressed_gt2pct=sum(x<1/1.02 for x in ratios)))
    report['fresh_only_sensitivity'] = [row for row in report['comparisons'] if not row['contains_reused_evidence']]
    report['reused_pairs_excluded_from_sensitivity'] = sum(row['contains_reused_evidence'] for row in report['comparisons'])
    return report
