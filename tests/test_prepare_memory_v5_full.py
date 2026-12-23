import json
from dataclasses import asdict
import pytest
from kernelbench_runner.config import RunnerConfig
from scripts.prepare_memory_v5_full import prepare


def test_full_configs_are_fresh_and_memory_off_has_no_learning_compute(tmp_path):
    template = tmp_path / 'template.json'
    template.write_text(json.dumps(asdict(RunnerConfig(evaluation_protocol='semantic-v3',
        invocation_protocol='explicit-state-v1', llm_policy='phase-v2',
        memory_protocol='quality-v5', fair_comparison=True))))
    plan = prepare(tmp_path / 'full', template)
    configs = [json.loads(open(r['config']).read()) for r in plan['runs']]
    assert len(configs) == 4
    assert {(c['optimize'], c['memory_mode']) for c in configs} == {
        (False, 'off'), (True, 'off'), (False, 'continual'), (True, 'continual')}
    assert all(c['task_ids'] == list(range(1, 101)) for c in configs)
    assert len({c['response_cache_dir'] for c in configs}) == 4
    for c in configs:
        assert all(c[k] is None for k in ['resume_prefix_dir', 'starting_kernel_root',
            'memory_snapshot_dir', 'memory_namespace_id'])
        if c['memory_mode'] == 'off':
            assert c['memory_dir'] is None
            assert c['memory_distillation_protocol'] == c['memory_semantic_selection_protocol'] == 'off'
    for optimize in [True, False]:
        pair = [c for c in configs if c['optimize'] == optimize]
        assert pair[0]['gpu_id'] == pair[1]['gpu_id']
    assert plan['full_run_allowed'] is False
    with pytest.raises(FileExistsError):
        prepare(tmp_path / 'full', template)


def test_freeze_binds_all_problem_sources_and_rejects_config_edits(tmp_path):
    from scripts.run_memory_v5_full import freeze_input
    problems = tmp_path / 'bench' / 'KernelBench' / 'level1'
    problems.mkdir(parents=True)
    for task in range(1, 101):
        (problems / f'{task}_example.py').write_text(f'TASK = {task}\n')
    template = tmp_path / 'template.json'
    template.write_text(json.dumps(asdict(RunnerConfig(kernelbench_path=str(tmp_path / 'bench'),
        evaluation_protocol='semantic-v3', invocation_protocol='explicit-state-v1',
        llm_policy='phase-v2', memory_protocol='quality-v5', fair_comparison=True))))
    batch = tmp_path / 'full'
    plan = prepare(batch, template)
    original = freeze_input(batch)
    assert len(original['problems']) == 100
    (problems / '100_example.py').write_text('TASK = 999\n')
    assert freeze_input(batch) != original
    cp = plan['runs'][0]['config']
    with open(cp, 'a') as f:
        f.write(' ')
    with pytest.raises(ValueError, match='Config changed'):
        freeze_input(batch)
