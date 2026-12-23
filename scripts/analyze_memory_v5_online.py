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



def _primary_pair_timing_input(batch, plan):
    """Resolve completed same-device timing blocks without replacing raw outcomes."""
    files = sorted(batch.glob('stage[1-4]_paired_timings.json'))
    if not files:
        return None, {}
    from kernelbench_runner.resume_prefix import four_gpu_stage_schedule, _sha
    amendment = four_gpu_stage_schedule(batch)
    if amendment is None:
        raise ValueError('Paired timings lack an authorized device amendment')
    binding = batch/'FOUR_GPU_STAGE_AMENDMENT.json'
    manifest_sha = _sha(binding)
    inputs = {str(binding):manifest_sha}
    timings = {}
    for stage, path in enumerate(files,1):
        d = json.loads(path.read_text())
        begin = 0 if stage == 1 else plan['stages'][stage-2]['tasks_per_trajectory']
        end = plan['stages'][stage-1]['tasks_per_trajectory']
        expected = {(t,s) for t in plan['task_order'][begin:end] for s in plan['seeds']}
        records = d['records']
        if (d['stage'] != stage or d['amendment_sha256'] != manifest_sha
                or d['expected_pairs'] != len(records) or len(records) != len(expected)
                or {(r['task_id'],r['seed']) for r in records} != expected):
            raise ValueError('Paired timing block differs from expected stage coverage')
        inputs[str(path)] = _sha(path)
        for r in records:
            task, seed = r['task_id'], r['seed']
            gpu = plan['task_order'].index(task) % 4
            if r['gpu_id'] != gpu or r['gpu_uuid'] != amendment['gpu_uuid_by_index'][str(gpu)]:
                raise ValueError('Paired timing device differs from the frozen assignment')
            if r['status'] == 'original_endpoint_unavailable':
                continue
            measurement = Path(r['measurement'])
            if (not measurement.resolve().is_relative_to(batch.resolve()/'paired_retiming')
                    or _sha(measurement) != r['measurement_sha256']):
                raise ValueError('Paired timing evidence changed')
            inputs[str(measurement)] = r['measurement_sha256']
            if r['status'] == 'measured':
                pair = json.loads(measurement.read_text())
                off, on = [statistics.median(pair[k]) for k in ('parent_samples_ms','candidate_samples_ms')]
                if (pair['semantic_passed'] is not True or pair['paired_alternating'] is not True
                        or pair['seed'] != seed or off != r['memory_off_ms'] or on != r['memory_on_ms']):
                    raise ValueError('Paired timing summary differs from measurement')
                timings[(seed,'memory_off',task)] = (off,r['parent_sha256'])
                timings[(seed,'memory_on',task)] = (on,r['candidate_sha256'])
            elif r['status'] != 'paired_semantic_failure':
                raise ValueError('Unknown paired timing outcome')
    return timings, inputs


def _with_primary_pair_time(row, seed, arm, timings):
    if timings is None:
        return row
    evidence = timings.get((seed,arm,row['task_id']))
    if evidence is not None:
        from kernelbench_runner.resume_prefix import _sha
        if _sha(Path(row['artifacts']['kernel_function'])) != evidence[1]:
            raise ValueError('Final kernel differs from paired timing')
    return dict(row, candidate_latency_ms=evidence[0] if evidence is not None else None,
                raw_candidate_latency_ms=row.get('candidate_latency_ms'))


def _valid_primary_outcome(row, *, raw=False):
    latency = row.get('candidate_latency_ms')
    if raw:
        latency = row.get('raw_candidate_latency_ms', latency)
    return (row.get('evaluation_status') == 'passed' and row.get('correct') is True
            and type(latency) in (int, float) and math.isfinite(latency) and latency > 0)


def _primary_arm_rows(entry, rows, timings):
    if entry['arm'] != 'paired':
        arm = entry['arm']
        return {arm: [_with_primary_pair_time(row, entry['seed'], arm, timings) for row in rows]}
    from kernelbench_runner.config import COMMON_START_OPTIMIZER_ADOPTION
    from kernelbench_runner.resume_prefix import _sha
    rounds = json.loads(Path(entry['config']).read_text()).get('common_start_extra_rounds', 1) if 'config' in entry else 1
    arms = {'memory_off': [], 'memory_on': []}
    for row in rows:
        metadata = row.get('metadata') or {}
        on = metadata.get('protected_continuation') or {}
        if not on and not _valid_primary_outcome(row, raw=True):
            for output in arms.values():
                output.append(dict(row, candidate_latency_ms=None))
            continue
        off = on.get('common_start_control') or {}
        source = on.get('ordinary_incumbent_sha256')
        diagnosis = on.get('common_start_sha256')
        common_path = Path(on['common_start_path'])
        if (on.get('protocol') != COMMON_START_OPTIMIZER_ADOPTION or not source or not diagnosis
                or _sha(common_path) != diagnosis):
            raise ValueError('Invalid common optimizer start evidence')
        start = json.loads(common_path.read_text())
        if start['binding']['kernel_sha256'] != source:
            raise ValueError('Common optimizer start does not bind the retained incumbent')
        for arm, decision in (('memory_off', off), ('memory_on', on)):
            evidence = decision.get('branch_evidence') or {}
            ratio = decision.get('retained_ratio')
            if (decision.get('ordinary_incumbent_sha256') != source
                    or evidence.get('common_start_sha256') != diagnosis
                    or evidence.get('search_rounds', 1) != rounds
                    or evidence.get('start_internal_ms') != start['initial_state']['initial_kernel_ms']
                    or type(ratio) not in (int, float) or not 0 < ratio <= 1
                    or not decision.get('adopted') and ratio != 1):
                raise ValueError('Common-start arm differs from the verified parent, diagnosis or search budget')
            endpoint = row
            if arm == 'memory_off':
                endpoint = decision.get('final_evaluation') or {}
                if endpoint.get('evaluation_status') == 'passed':
                    expected = decision['finalist_sha256'] if decision['adopted'] else source
                    if endpoint['endpoint_sha256'] != expected or _sha(Path(endpoint['path'])) != endpoint['sha256']:
                        raise ValueError('Final control evidence differs from the retained executable')
            eligible = not metadata.get('infrastructure_contamination') and _valid_primary_outcome(endpoint, raw=True)
            arms[arm].append(dict(row, evaluation_status=endpoint.get('evaluation_status', 'evaluation_failed'),
                                   correct=endpoint.get('correct'), candidate_latency_ms=ratio if eligible else None,
                                   metadata=dict(metadata, protected_continuation=decision)))
    return arms


def _continuation_summary(task_ids, seeds, lookup):
    """Report gains from ordinary incumbents, with a separate common-start contrast."""
    def continuation(row):
        if not _valid_primary_outcome(row, raw=True):
            return None
        result = (row.get('metadata') or {}).get('protected_continuation') or {}
        ratio = result.get('retained_ratio')
        start = result.get('ordinary_incumbent_sha256')
        if isinstance(start, str) and start and type(ratio) in (float, int) and 0 < ratio <= 1:
            return start, ratio
        return None

    summary = []
    for seed in seeds:
        arms = ('memory_off', 'memory_on')
        results = {arm: {task: continuation(lookup[(seed, arm)].get(task, {}))
                         for task in task_ids} for arm in arms}
        ratios = {arm: [result[1] for result in results[arm].values() if result is not None]
                  for arm in arms}
        common = []
        for task in task_ids:
            off, on = (results[arm][task] for arm in arms)
            if off is not None and on is not None and off[0] == on[0]:
                common.append(on[1] / off[1])
        summary.append({
            'seed': seed,
            'ordinary_to_final': {arm: {'n': len(values),
                                        'final_over_ordinary_GMR': statistics.geometric_mean(values) if values else None}
                                  for arm, values in ratios.items()},
            'same_ordinary_kernel': {'n': len(common),
                                     'on_over_off_retained_ratio_GMR': statistics.geometric_mean(common) if common else None},
        })
    return summary


def analyze_accumulative_primary(batch, *, timing_input=None):
    """Registered task-unit estimates; never converts interim data to a verdict."""
    import numpy as np
    plan=json.loads((batch/'plan.json').read_text())
    if plan['version']!='memory-v5-accumulative-staged-v2':raise ValueError('Wrong primary plan')
    split=json.loads(Path(plan['split']).read_text())
    graph=json.loads(Path(plan['opportunity_map']).read_text())['target_opportunities']
    inputs={str(batch/'plan.json'):hashlib.sha256((batch/'plan.json').read_bytes()).hexdigest()}
    inputs.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(plan['split']),Path(plan['opportunity_map']))})
    lookup={};runs=[];flat=[];complete=True
    timings, timing_proofs = timing_input if timing_input is not None else _primary_pair_timing_input(batch, plan)
    inputs.update(timing_proofs)
    for entry in plan['runs']:
        from kernelbench_runner.resume_prefix import effective_campaign_config
        config_path=effective_campaign_config(batch,entry)
        cfg=json.loads(config_path.read_text());root=Path(cfg['output_root'])/entry['name']
        inputs[str(config_path)]=hashlib.sha256(config_path.read_bytes()).hexdigest()
        path=root/'task_results.jsonl'
        if path.exists():inputs[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        for arm, actual in _primary_arm_rows(entry, rows(path), timings).items():
            ids=[r['task_id'] for r in actual]
            if ids!=plan['task_order'][:len(ids)]:raise ValueError('Duplicate/non-prefix primary outcome')
            by_id={r['task_id']:r for r in actual};lookup[(entry['seed'],arm)]=by_id
            complete=complete and len(ids)==100
            runs.append({'name':entry['name'],'seed':entry['seed'],'arm':arm,
                'planned':100,'observed':len(ids),'correct':sum(_valid_primary_outcome(r, raw=True) for r in actual),
                'failed_observed':[t for t,r in by_id.items() if not _valid_primary_outcome(r, raw=True)],
                'missing':[t for t in plan['task_order'] if t not in by_id]})
            for t in plan['task_order']:
                r=by_id.get(t,{})
                flat.append({'run':entry['name'],'seed':entry['seed'],'arm':arm,'task_id':t,
                    'status':r.get('evaluation_status','not_observed'),'valid':_valid_primary_outcome(r),
                    'candidate_latency_ms':r.get('candidate_latency_ms') if entry['arm'] != 'paired' else None,
                    **({'latency_over_common_start':r.get('candidate_latency_ms')} if entry['arm']=='paired' else {})})
    advantages={};null={};missing=[]
    for t in plan['task_order']:
        records=[lookup[(seed,arm)].get(t,{}) for seed in plan['seeds'] for arm in ('memory_off','memory_on')]
        if not all(_valid_primary_outcome(r) for r in records):missing.append(t);continue
        advantages[t]=[math.log(records[i]['candidate_latency_ms']/records[i+1]['candidate_latency_ms']) for i in (0,2)]
        null[t]=math.log(records[0]['candidate_latency_ms']/records[2]['candidate_latency_ms'])
    blocks=[]
    for block in split['blocks']:
        ids=block['task_ids'];a=[statistics.mean(advantages[t]) for t in ids if t in advantages]
        blocks.append({'name':block['name'],'planned_task_seed_pairs':2*len(ids),
            'joint_valid_both_seed_tasks':len(a),'missing_or_failed': [t for t in ids if t not in advantages],
            'conditional_latency_GMR_on_over_off':math.exp(-statistics.mean(a)) if a else None})
    report={'stage':'accumulative_primary','complete':complete,'runs':runs,'blocks':blocks,'inputs':inputs,
        'continuation_blocks': {block['name']: _continuation_summary(block['task_ids'], plan['seeds'], lookup)
                                for block in split['blocks']},
        'primary_timing':('retained_latency_relative_to_common_start'
                          if any(entry['arm']=='paired' for entry in plan['runs'])
                          else 'same_device_paired_retiming' if timings is not None else 'original_final_evaluator'),
        'inference_ready':complete and not missing,'missing_or_failed_joint_tasks':missing,
        'strong_self_evolution_proven':False,'separate_content_and_reset_controls_observed':False,
        'interpretation':'Final evaluator latency only; task is the independent unit, two seeds remain paired. Incomplete stages have coverage/descriptive conditional ratios only, no interim efficacy verdict. Strong claim additionally requires separately authorized content/reset data and all frozen gates.'}
    if report['primary_timing'] == 'retained_latency_relative_to_common_start':
        report['interpretation'] = (
            'Guarded retained latency relative to the common ordinary incumbent. '
            'Task is the independent unit and the two seeds remain paired. '
            'Incomplete stages report descriptive conditional ratios and planned coverage. '
            'Attribution to memory content and reset still requires the separate controls.'
        )
        report['heldout_progress'] = []
        for index, block in enumerate((b for b in split['blocks'] if b['role'] == 'held_out'), start=1):
            ids = block['task_ids']
            entry = {'block': block['name'], 'source_tasks_scheduled_before_evaluation': index * 20,
                     'summary_by_seed': report['continuation_blocks'][block['name']]}
            for opportunity in (True, False):
                planned = [task for task in ids if graph[str(task)]['has_opportunity'] == opportunity]
                effects = [statistics.mean(advantages[task]) for task in planned if task in advantages]
                entry['opportunity' if opportunity else 'no_opportunity'] = {
                    'planned_tasks': len(planned), 'joint_valid_tasks': len(effects),
                    'on_over_off_gain_ratio_GMR': math.exp(-statistics.mean(effects)) if effects else None,
                }
            report['heldout_progress'].append(entry)
    if not complete:return report,flat
    report['estimation_scope']='paired-correct conditional tasks; missing/failed targets excluded transparently; confirmatory all-target gate unchanged'
    metadata={r['task_id']:r for r in split['task_manifest']}
    pre=[t for b in split['blocks'] if b['role']=='prequential' for t in b['task_ids'] if t in advantages]
    held=[t for b in split['blocks'] if b['role']=='held_out' for t in b['task_ids'] if t in advantages]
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
    report.update(conditional_prequential_tasks=pre,conditional_heldout_tasks=held,model_columns=['intercept','exposure/60',*family_columns,'opportunity'],
        beta=beta,gamma=gamma,heldout=h,per_seed_beta=[float(b[1]) for b in seed_fits],
        null_estimand_points={'beta':float(noise[1]),'gamma':float(noise[-1]),'heldout_descriptive_mean_abs_log':bh},
        primary_unadjusted_screen=(report['inference_ready'] and beta['estimate_log']>abs(noise[1]) and beta['CI95_log'][0]>0
            and all(b[1]>0 for b in seed_fits) and gamma['estimate_log']>abs(noise[-1])
            and gamma['CI95_log'][0]>0 and h['estimate_log']>bh and h['CI95_log'][0]>0),
        primary_screen_scope='Unadjusted primary-only screen, not strong seven-endpoint/Holm/content-equivalence/reset claim. Controls absent, no automatic release.')
    return report,flat



def review_primary_stage(batch, stage_number):
    """Nonbinding harm review only; never an early efficacy declaration."""
    import numpy as np
    plan=json.loads((batch/'plan.json').read_text())
    timing_input=_primary_pair_timing_input(batch,plan)
    report,_=analyze_accumulative_primary(batch,timing_input=timing_input)
    policy=plan['stage_signal_review']
    graph=json.loads(Path(plan['opportunity_map']).read_text())['target_opportunities']
    tables={}
    for e in plan['runs']:
        from kernelbench_runner.resume_prefix import effective_campaign_config
        c=json.loads(effective_campaign_config(batch,e).read_text())
        primary_rows = rows(Path(c['output_root'])/e['name']/'task_results.jsonl')
        for arm, outcome in _primary_arm_rows(e, primary_rows, timing_input[0]).items():
            tables[(e['seed'],arm)]={row['task_id']:row for row in outcome}
    target_ids=plan['task_order'][:plan['stages'][stage_number-1]['tasks_per_trajectory']]
    paired=[];seed_logs=[[],[]];failure_counts=[]
    for seed in plan['seeds']:
        off=tables[(seed,'memory_off')];on=tables[(seed,'memory_on')]
        failure_counts.append({'seed':seed,
                              'off':sum(not _valid_primary_outcome(off.get(t,{}), raw=True) for t in target_ids),
                              'on':sum(not _valid_primary_outcome(on.get(t,{}), raw=True) for t in target_ids)})
    for task in target_ids:
        if not graph[str(task)]['has_opportunity']:continue
        rr=[tables[(seed,arm)].get(task,{}) for seed in plan['seeds'] for arm in ('memory_off','memory_on')]
        if not all(_valid_primary_outcome(r) for r in rr):continue
        a=[math.log(rr[i]['candidate_latency_ms']/rr[i+1]['candidate_latency_ms']) for i in (0,2)]
        for j in range(2):seed_logs[j].append(a[j])
        paired.append({'task_id':task,'mean_log_advantage':statistics.mean(a)})
    mature=stage_number>=policy['first_signal_stage'] and len(paired)>=policy['minimum_joint_opportunity_tasks']
    seed_gmr=[math.exp(-statistics.mean(a)) if a else None for a in seed_logs]
    harm=False;upper=None
    if mature:
        metadata={r['task_id']:r for r in json.loads(Path(plan['split']).read_text())['task_manifest']}
        values=np.array([r['mean_log_advantage'] for r in paired]);rng=np.random.default_rng(241120+stage_number)
        groups=[np.array([i for i,r in enumerate(paired) if metadata[r['task_id']]['family']==f])
                for f in sorted({metadata[r['task_id']]['family'] for r in paired})]
        draws=[float(values[np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])].mean()) for _ in range(10000)]
        upper=float(np.quantile(draws,.975))
        harm=all(g>=policy['both_seed_harm_latency_ratio'] for g in seed_gmr) and upper<0
    coverage_harm=stage_number>=policy['first_signal_stage'] and all(
        c['on']-c['off']>=policy['both_seed_excess_failures'] for c in failure_counts)
    result={'stage':stage_number,'decision':'hold_for_diagnosis' if harm or coverage_harm else 'continue',
        'paired_opportunity_tasks':paired,'per_seed_latency_GMR_on_over_off':seed_gmr,
        'mean_log_advantage_CI95_upper':upper,'observed_failure_counts':failure_counts,
        'harm_signal':harm,'coverage_harm_signal':coverage_harm,'mature_for_signal_review':mature,
        'reason':'persistent_adverse_signal' if harm or coverage_harm else 'no_prespecified_adverse_signal',
        'scope':'Nonbinding futility/harm look, not efficacy proof or a claim that memory cannot work. Weak/nonsignificant signal alone is not a bug. No interim success; stopped study remains partial. Diagnose before any repair; treatment changes terminate this version.'}
    return result,report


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
