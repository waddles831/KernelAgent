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
