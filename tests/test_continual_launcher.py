import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
from kernelbench_runner.config import RunnerConfig

ROOT = Path(__file__).resolve().parents[1]


def baseline_environment(tmp_path):
    dataset = tmp_path / 'dataset'
    level = dataset / 'KernelBench/level1'
    level.mkdir(parents=True)
    for task in (1, 2):
        (level / f'{task}_task.py').write_text('# dry-run fixture\n')
    baseline = tmp_path / 'baseline'
    baseline.mkdir()
    config = json.loads((ROOT / 'configs/memory_control_off.json').read_text())
    config.update(kernelbench_path=str(dataset), model='deepseek-flash',
                  api_base_url='https://api.deepseek.com', api_key_env='DEEPSEEK_API_KEY',
                  optimize=False, memory_mode='off', selected_task_ids=[1, 2])
    (baseline / 'config.json').write_text(json.dumps(config))
    return dict(os.environ, PY=sys.executable, KERNELBENCH_PATH=str(dataset),
                BASELINE_RUN=str(baseline), GPU_ID='1', REPEATS='1', FAIR_COMPARISON='0',
                OPTIMIZATION_ROUNDS='1', SEED='42', MODEL='deepseek-flash',
                API_BASE_URL='https://api.deepseek.com', API_KEY_ENV='DEEPSEEK_API_KEY',
                BATCH_NAME='dry_run_reuse_test')


def launch(env):
    return subprocess.run(['bash', str(ROOT / 'scripts/run_l1_2x2_continual.sh'),
                           '--dry-run'], env=env, text=True, capture_output=True)


def test_reuses_matching_baseline_without_writing(tmp_path):
    result = launch(baseline_environment(tmp_path))
    assert result.returncode == 0, result.stderr
    assert 'reuse ' in result.stdout
    assert result.stdout.count('2 tasks,') == 3
    assert not (ROOT / 'runs/dry_run_reuse_test').exists()


def test_full_defaults_use_one_repeat_three_rounds_and_v10(tmp_path):
    env = baseline_environment(tmp_path)
    env.update(BASELINE_RUN='', GPU_IDS='', TASK_IDS='')
    for key in ('REPEATS', 'OPTIMIZATION_ROUNDS', 'FAIR_COMPARISON'):
        env.pop(key, None)
    result = launch(env)
    assert result.returncode == 0, result.stderr
    assert 'Protocol: replay-ordered-fp32-ieee-v10; repeats=1; optimization_rounds=3; llm_policy=phase-v1' in result.stdout
    assert result.stdout.count('2 tasks,') == 4
    assert result.stdout.count('optimization_rounds=3, fair_comparison=True, llm_policy=phase-v1') == 4
    assert 'r02_' not in result.stdout
    assert 'Task IDs: 1,2' in result.stdout
    assert not (ROOT / 'runs/dry_run_reuse_test').exists()


def test_rejects_changed_seed(tmp_path):
    env = baseline_environment(tmp_path)
    env['SEED'] = '43'
    result = launch(env)
    assert result.returncode != 0
    assert 'differs in random_seed' in result.stderr


def test_reuse_requires_single_repeat(tmp_path):
    env = baseline_environment(tmp_path)
    env['REPEATS'] = '2'
    result = launch(env)
    assert result.returncode != 0
    assert 'requires REPEATS=1' in result.stderr


def test_parallel_four_gpu_mapping(tmp_path):
    env = baseline_environment(tmp_path)
    env['BASELINE_RUN'] = ''
    env['GPU_IDS'] = '0,1,2,3'
    result = launch(env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count('2 tasks,') == 4
    for gpu in range(4):
        assert f'gpu={gpu}' in result.stdout


def test_parallel_rejects_duplicate_gpu(tmp_path):
    env = baseline_environment(tmp_path)
    env.update(BASELINE_RUN='', GPU_IDS='0,1,1,3')
    result = launch(env)
    assert result.returncode != 0
    assert 'distinct' in result.stderr


@pytest.mark.parametrize('gpu', [0, 1, 2, 3])
def test_runner_accepts_four_card_allocation(gpu):
    RunnerConfig(gpu_id=gpu).validate()


@pytest.mark.parametrize('gpu', [-1, 4])
def test_runner_rejects_out_of_allocation_gpu(gpu):
    with pytest.raises(ValueError, match='gpu_id'):
        RunnerConfig(gpu_id=gpu).validate()


def test_fair_mode_is_fresh_batch_only(tmp_path):
    env = baseline_environment(tmp_path)
    env['FAIR_COMPARISON'] = '1'
    result = launch(env)
    assert result.returncode != 0
    assert 'cannot reuse' in result.stderr
    env['BASELINE_RUN'] = ''
    result = launch(env)
    assert result.returncode == 0, result.stderr


def test_explicit_selection_rejects_missing_task(tmp_path):
    env = baseline_environment(tmp_path)
    env.update(BASELINE_RUN='', TASK_IDS='1,3')
    result = launch(env)
    assert result.returncode != 0
    assert 'unavailable' in result.stderr


def test_explicit_selection_is_sorted_and_recorded_as_subset(tmp_path):
    env = baseline_environment(tmp_path)
    env.update(BASELINE_RUN='', TASK_IDS='2,1')
    result = launch(env)
    assert result.returncode == 0, result.stderr
    assert 'Task IDs: 1,2' in result.stdout


def test_pilot_covers_sixteen_fixed_tasks_with_fair_protocol(tmp_path):
    env = baseline_environment(tmp_path)
    ids = [1,5,40,42,47,49,63,64,82,83,88,89,95,97,98,99]
    level = Path(env['KERNELBENCH_PATH']) / 'KernelBench/level1'
    for task in ids[1:]:
        (level / f'{task}_task.py').write_text('# fixture\n')
    result = subprocess.run(['bash', str(ROOT / 'scripts/run_l1_2x2_pilot.sh'), '--dry-run'],
                            env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count('16 tasks,') == 4
    assert 'Task IDs: ' + ','.join(map(str, ids)) in result.stdout
