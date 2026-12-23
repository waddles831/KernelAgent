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
    if stage == 'accumulative_primary':
        return analyze_accumulative_primary(batch)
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



def analyze_accumulative_primary(batch):
    """Registered task-unit estimates; never converts interim data to a verdict."""
    import numpy as np
    plan=json.loads((batch/'plan.json').read_text())
    if plan['version']!='memory-v5-accumulative-staged-v2':raise ValueError('Wrong primary plan')
    split=json.loads(Path(plan['split']).read_text())
    graph=json.loads(Path(plan['opportunity_map']).read_text())['target_opportunities']
    inputs={str(batch/'plan.json'):hashlib.sha256((batch/'plan.json').read_bytes()).hexdigest()}
    inputs.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(plan['split']),Path(plan['opportunity_map']))})
    lookup={};runs=[];flat=[];complete=True
    def valid(r):
        v=r.get('candidate_latency_ms')
        return r.get('evaluation_status')=='passed' and r.get('correct') is True and type(v) in (int,float) and math.isfinite(v) and v>0
    for entry in plan['runs']:
        cfg=json.loads(Path(entry['config']).read_text());root=Path(cfg['output_root'])/entry['name']
        path=root/'task_results.jsonl';actual=rows(path);ids=[r['task_id'] for r in actual]
        if ids!=plan['task_order'][:len(ids)]:raise ValueError('Duplicate/non-prefix primary outcome')
        if path.exists():inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        by_id={r['task_id']:r for r in actual};lookup[(entry['seed'],entry['arm'])]=by_id
        complete=complete and len(ids)==100
        runs.append({'name':entry['name'],'seed':entry['seed'],'arm':entry['arm'],
            'planned':100,'observed':len(ids),'correct':sum(valid(r) for r in actual),
            'failed_observed':[t for t,r in by_id.items() if not valid(r)],
            'missing':[t for t in plan['task_order'] if t not in by_id]})
        for t in plan['task_order']:
            r=by_id.get(t,{})
            flat.append({'run':entry['name'],'seed':entry['seed'],'arm':entry['arm'],'task_id':t,
                'status':r.get('evaluation_status','not_observed'),'valid':valid(r),
                'candidate_latency_ms':r.get('candidate_latency_ms')})
    advantages={};null={};missing=[]
    for t in plan['task_order']:
        records=[lookup[(seed,arm)].get(t,{}) for seed in plan['seeds'] for arm in ('memory_off','memory_on')]
        if not all(valid(r) for r in records):missing.append(t);continue
        advantages[t]=[math.log(records[i]['candidate_latency_ms']/records[i+1]['candidate_latency_ms']) for i in (0,2)]
        null[t]=math.log(records[0]['candidate_latency_ms']/records[2]['candidate_latency_ms'])
    blocks=[]
    for block in split['blocks']:
        ids=block['task_ids'];a=[statistics.mean(advantages[t]) for t in ids if t in advantages]
        blocks.append({'name':block['name'],'planned_task_seed_pairs':2*len(ids),
            'joint_valid_both_seed_tasks':len(a),'missing_or_failed': [t for t in ids if t not in advantages],
            'conditional_latency_GMR_on_over_off':math.exp(-statistics.mean(a)) if a else None})
    report={'stage':'accumulative_primary','complete':complete,'runs':runs,'blocks':blocks,'inputs':inputs,
        'inference_ready':complete and not missing,'missing_or_failed_joint_tasks':missing,
        'strong_self_evolution_proven':False,'separate_content_and_reset_controls_observed':False,
        'interpretation':'Final evaluator latency only; task is the independent unit, two seeds remain paired. Incomplete stages have coverage/descriptive conditional ratios only, no interim efficacy verdict. Strong claim additionally requires separately authorized content/reset data and all frozen gates.'}
    if not report['inference_ready']:return report,flat
    metadata={r['task_id']:r for r in split['task_manifest']}
    pre=[t for b in split['blocks'] if b['role']=='prequential' for t in b['task_ids']]
    held=[t for b in split['blocks'] if b['role']=='held_out' for t in b['task_ids']]
    families=sorted({metadata[t]['family'] for t in pre});baseline='activation_elementwise'
    family_columns=[f for f in families if f!=baseline]
    exposure={t:i/3 for i,b in enumerate([b for b in split['blocks'] if b['role']=='prequential']) for t in b['task_ids']}
    x=np.array([[1.,exposure[t],*[float(metadata[t]['family']==f) for f in family_columns],float(graph[str(t)]['has_opportunity'])] for t in pre])
    y=np.array([statistics.mean(advantages[t]) for t in pre]);d=np.array([null[t] for t in pre])
    if np.linalg.matrix_rank(x)!=x.shape[1]:
        report['inference_ready']=False;report['model_status']='unidentified';return report,flat
    fit=np.linalg.lstsq(x,y,rcond=None)[0];noise=np.linalg.lstsq(x,d,rcond=None)[0]
    seed_fits=[np.linalg.lstsq(x,np.array([advantages[t][j] for t in pre]),rcond=None)[0] for j in (0,1)]
    rng=np.random.default_rng(241112);boot=[];hboot=[];singular=0
    pgroups=[np.array([i for i,t in enumerate(pre) if metadata[t]['family']==f]) for f in families]
    hgroups=[np.array([i for i,t in enumerate(held) if metadata[t]['family']==f]) for f in sorted({metadata[t]['family'] for t in held})]
    hy=np.array([statistics.mean(advantages[t]) for t in held])
    for _ in range(10000):
        ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in pgroups])
        if np.linalg.matrix_rank(x[ix])!=x.shape[1]:singular+=1
        else:
            b=np.linalg.lstsq(x[ix],y[ix],rcond=None)[0];boot.append([b[1],b[-1]])
        ih=np.concatenate([rng.choice(g,len(g),replace=True) for g in hgroups]);hboot.append(float(hy[ih].mean()))
    def interval(values,point):
        a=np.asarray(values);return {'estimate_log':float(point),'CI95_log':np.quantile(a,[.025,.975]).tolist(),
            'one_sided_centered_bootstrap_p':float((1+np.sum(a-point>=point))/(len(a)+1))}
    if singular:
        report['inference_ready']=False;report['model_status']='bootstrap_unidentified';report['singular_bootstrap_draws']=singular;return report,flat
    beta=interval([b[0] for b in boot],fit[1]);gamma=interval([b[1] for b in boot],fit[-1]);h=interval(hboot,float(hy.mean()))
    bh=statistics.mean(abs(null[t]) for t in held)
    report.update(model_columns=['intercept','exposure/60',*family_columns,'opportunity'],
        beta=beta,gamma=gamma,heldout=h,per_seed_beta=[float(b[1]) for b in seed_fits],
        null_estimand_points={'beta':float(noise[1]),'gamma':float(noise[-1]),'heldout_descriptive_mean_abs_log':bh},
        primary_unadjusted_screen=(beta['estimate_log']>abs(noise[1]) and beta['CI95_log'][0]>0
            and all(b[1]>0 for b in seed_fits) and gamma['estimate_log']>abs(noise[-1])
            and gamma['CI95_log'][0]>0 and h['estimate_log']>bh and h['CI95_log'][0]>0),
        primary_screen_scope='Unadjusted primary-only screen, not strong seven-endpoint/Holm/content-equivalence/reset claim. Controls absent, no automatic release.')
    return report,flat


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--stage', choices=['generation', 'fixed_optimization', 'transfer', 'e2e_development', 'e2e_transfer', 'accumulative_primary'], required=True)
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
