"""Analysis must retain failed/missing planned tasks and pair only valid times."""
import json
from pathlib import Path

import pytest

from scripts.analyze_memory_v5_online import analyze


def fixture(tmp_path):
    runs = []
    for policy in ['normal', 'disabled', 'random']:
        name = 'generation_r01_' + policy
        root = tmp_path / 'experiments' / name
        root.mkdir(parents=True)
        cp = tmp_path / (name + '.json')
        cp.write_text(json.dumps({'output_root': str(tmp_path / 'experiments'),
            'experiment_name': name, 'task_ids': [1, 2, 3]}))
        runs.append({'name': name, 'stage': 'generation', 'repeat': 1,
                     'policy': policy, 'config': str(cp)})
        records = [dict(task_id=1, correct=True, evaluation_status='passed', speedup=2 if policy == 'normal' else 1),
                   dict(task_id=2, correct=False, evaluation_status='failed', speedup=99)]
        (root / 'task_results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    (tmp_path / 'plan.json').write_text(json.dumps({'runs': runs, 'development_tasks': [1, 2, 3]}))
    return tmp_path


def test_failed_and_missing_denominators(tmp_path):
    report, flat = analyze(fixture(tmp_path), 'generation')
    assert not report['complete'] and not report['inference_ready']
    assert len(flat) == 9
    group = report['runs'][0]['groups']['primary']
    assert (group['planned'], group['observed'], group['valid'], group['failed_observed'], group['missing']) == (3, 2, 1, 1, 1)
    assert group['fast_p_1_all_planned'] == pytest.approx(1 / 3)
    pair = report['comparisons'][0]
    assert pair['joint_valid'] == 1
    assert pair['excluded_from_timing'] == [2, 3]
    assert pair['geomean_ratio_conditional'] == pytest.approx(2)


def test_duplicate_results_rejected(tmp_path):
    root = fixture(tmp_path)
    path = root / 'experiments/generation_r01_normal/task_results.jsonl'
    path.write_text(path.read_text() + path.read_text().splitlines()[0] + '\n')
    with pytest.raises(ValueError, match='Duplicate'):
        analyze(root, 'generation')


def test_nonprefix_results_rejected(tmp_path):
    root = fixture(tmp_path)
    path = root / 'experiments/generation_r01_normal/task_results.jsonl'
    path.write_text(json.dumps(dict(task_id=3, correct=True, evaluation_status='passed', speedup=1)) + '\n')
    with pytest.raises(ValueError, match='Non-prefix'):
        analyze(root, 'generation')


def test_effective_recovery_path_is_authoritative(tmp_path):
    root = fixture(tmp_path)
    controller = root / 'controllers/generation_r01_normal'
    controller.mkdir(parents=True)
    recovered = root / 'attempts/recovered'
    recovered.mkdir(parents=True)
    original = root / 'experiments/generation_r01_normal/task_results.jsonl'
    records = [dict(task_id=t, correct=True, evaluation_status='passed', speedup=4) for t in [1, 2, 3]]
    (recovered / 'task_results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    cp = root / 'recovered.json'
    cp.write_text(json.dumps({'output_root': str(root / 'attempts'), 'experiment_name': 'recovered', 'task_ids': [1, 2, 3]}))
    (controller / 'effective_config.json').write_text(json.dumps({'config': str(cp)}))
    report, flat = analyze(root, 'generation')
    assert report['runs'][0]['complete']
    assert report['runs'][0]['groups']['primary']['geomean_conditional'] == pytest.approx(4)
    assert original.exists()


def test_e2e_transfer_uses_transfer_targets(tmp_path):
    root = fixture(tmp_path)
    path = root / 'plan.json'
    plan = json.loads(path.read_text())
    for run in plan['runs']:
        run['stage'] = 'e2e_transfer'
    plan['transfer_tasks'] = [2, 3]
    plan['development_tasks'] = [1]
    path.write_text(json.dumps(plan))
    report, flat = analyze(root, 'e2e_transfer')
    group = report['runs'][0]['groups']['primary']
    assert group['planned'] == 2
    assert group['valid'] == 0
    assert report['comparisons'][0]['joint_valid'] == 0


def test_primary_estimator_uses_task_units_and_never_grants_strong_claim(tmp_path):
    import math
    root=Path(__file__).resolve().parents[1]
    sp=root/'docs/ACCUMULATIVE_SPLIT_241109.json'
    gp=root/'docs/ACCUMULATIVE_OPPORTUNITY_MAP_241109.json'
    split=json.loads(sp.read_text());graph=json.loads(gp.read_text())['target_opportunities']
    exposure={t:i/3 for i,b in enumerate([b for b in split['blocks'] if b['role']=='prequential']) for t in b['task_ids']}
    runs=[]
    for seed in (241110,241111):
        for arm in ('memory_on','memory_off'):
            name=f'{seed}_{arm}';run=tmp_path/'experiments'/name;run.mkdir(parents=True)
            cp=tmp_path/(name+'.json');cp.write_text(json.dumps({'output_root':str(tmp_path/'experiments')}))
            rr=[]
            for t in split['task_order']:
                # Synthetic fixture only, not a measured memory result.
                advantage=.005+.02*exposure.get(t,1)+.01*graph[str(t)]['has_opportunity']
                latency=10*(1.001 if seed==241111 else 1)*math.exp(-advantage if arm=='memory_on' else 0)
                rr.append({'task_id':t,'correct':True,'evaluation_status':'passed','candidate_latency_ms':latency})
            (run/'task_results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rr))
            runs.append({'name':name,'seed':seed,'arm':arm,'config':str(cp)})
    (tmp_path/'plan.json').write_text(json.dumps({'version':'memory-v5-accumulative-staged-v2',
        'runs':runs,'seeds':[241110,241111],'task_order':split['task_order'],'split':str(sp),'opportunity_map':str(gp),
        'stages':[{'tasks_per_trajectory':i} for i in (25,50,75,100)],
        'stage_signal_review':{'first_signal_stage':2,'minimum_joint_opportunity_tasks':12,'both_seed_harm_latency_ratio':1.10,'both_seed_excess_failures':3}}))
    result,flat=analyze(tmp_path,'accumulative_primary')
    assert len(flat)==400 and result['complete'] and result['inference_ready']
    assert result['beta']['estimate_log']==pytest.approx(.02)
    assert result['gamma']['estimate_log']==pytest.approx(.01)
    assert result['strong_self_evolution_proven'] is False
    from scripts.analyze_memory_v5_online import review_primary_stage
    assert review_primary_stage(tmp_path,1)[0]['decision']=='continue'
    originals={}
    for e in runs:
        if e['arm']!='memory_on':continue
        f=tmp_path/'experiments'/e['name']/'task_results.jsonl';originals[f]=f.read_text()
        bad=[json.loads(l) for l in originals[f].splitlines()]
        for r in bad:r['candidate_latency_ms']*=1.3
        f.write_text(''.join(json.dumps(r)+'\n' for r in bad))
    assert review_primary_stage(tmp_path,2)[0]['decision']=='hold_for_diagnosis'
    for f,text in originals.items():f.write_text(text)
    path=tmp_path/'experiments'/runs[0]['name']/'task_results.jsonl'
    rr=[json.loads(l) for l in path.read_text().splitlines()];rr[0]['correct']=False
    path.write_text(''.join(json.dumps(r)+'\n' for r in rr))
    result,flat=analyze(tmp_path,'accumulative_primary')
    assert result['complete'] and not result['inference_ready']
    assert result['missing_or_failed_joint_tasks']==[split['task_order'][0]]


def test_prepared_primary_cannot_launch_or_query_gpu_without_authorization(monkeypatch,tmp_path):
    import scripts.run_memory_v5_full as driver
    root=Path(__file__).resolve().parents[1]
    batch=tmp_path
    (batch/'plan.json').write_text(json.dumps({'version':'memory-v5-accumulative-staged-v2','launch_allowed':False}))
    monkeypatch.setattr(driver,'freeze_input',lambda path:{})
    monkeypatch.setattr(driver,'sample',lambda *a:pytest.fail('unapproved GPU admission'))
    monkeypatch.setattr('sys.argv',['driver','--batch',str(batch)])
    with pytest.raises(RuntimeError,match='budget/launch not approved'):
        driver.main()
    assert not (batch/'driver_launch.json').exists()
