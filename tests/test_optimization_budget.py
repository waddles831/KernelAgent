import copy

import pytest

from kernelbench_runner.generation_control import OPTIMIZATION_VERSION
from kernelbench_runner.optimization_budget import derive, validate_policy
from tests.test_timed_generation import config


def prospective(tmp_path, **kwargs):
    values = dict(task_ids=[1, 2], task_range=None, model='deepseek-flash',
        api_base_url='https://api.deepseek.com', llm_retry_policy='single-attempt-v1',
        timeout_protocol='explicit-v1', generation_timeout_s=1000000,
        optimization_timeout_s=1000000, optimization_profile_timeout_s=300,
        optimization_benchmark_timeout_s=300, llm_timeout_s=600,
        optimize=True, optimization_rounds=2, candidate_count=2, search_budget=2)
    values.update(kwargs)
    return config(tmp_path, **values)


def policy_for(c, ceiling):
    return dict(protocol=OPTIMIZATION_VERSION, cooldown_s=5, max_memory_mib=512,
        actions=copy.deepcopy(ceiling['actions']), gpu_id=c.gpu_id, random_seed=c.random_seed,
        batch_timeout_s=ceiling['batch_wall_s'], max_model_input_bytes=1000,
        observed_token_cap=ceiling['logical_token_reservation'])


def test_beam_fanout_includes_repairs_helpers_and_all_task_reservations(tmp_path):
    c = prospective(tmp_path, optimization_strategy='beam_search', optimization_top_kernels=2,
        optimization_bottlenecks=2, memory_mode='continual', memory_protocol='quality-v5',
        memory_namespace_id='own', memory_dir=str(tmp_path / 'memory'),
        memory_semantic_selection_protocol='semantic-applicability-v1', memory_distillation_protocol='mechanism-facts-v1')
    bound = derive(c, [1, 2], max_model_input_bytes=1000)
    assert bound['workers_per_round'] == 4 and bound['workers_per_task_max'] == 8
    assert bound['model_breakdown_per_task'] == {'main': 52, 'paid_helpers': 10}
    assert bound['actions']['model']['cap'] == 124
    assert bound['actions']['optimization_verification']['cap'] == 74
    assert bound['actions']['optimization_reference']['cap'] == 4
    assert bound['deadline_issues'] == [] and bound['launch_ready'] is False
    validate_policy(c, [1, 2], policy_for(c, bound), max_model_input_bytes=1000)


def test_o_minus_has_no_hidden_optimizer_budget_and_keeps_generation_repairs(tmp_path):
    c = prospective(tmp_path, optimize=False)
    bound = derive(c, [1, 2], max_model_input_bytes=1000)
    assert bound['workers_per_task_max'] == 0
    assert bound['actions']['model']['cap'] == 8
    assert bound['actions']['optimization_verification']['cap'] == 8
    assert 'optimization_profile' not in bound['actions']


@pytest.mark.parametrize('damage', ['model_cap', 'gpu', 'seed', 'batch', 'tokens', 'protocol'])
def test_changed_or_incomplete_policy_refused(tmp_path, damage):
    c = prospective(tmp_path)
    bound = derive(c, [1, 2], max_model_input_bytes=1000)
    policy = policy_for(c, bound)
    if damage == 'model_cap':policy['actions']['model']['cap'] -= 1
    elif damage == 'gpu':policy['gpu_id'] += 1
    elif damage == 'seed':policy['random_seed'] += 1
    elif damage == 'batch':policy['batch_timeout_s'] -= 1
    elif damage == 'tokens':policy['observed_token_cap'] -= 1
    elif damage == 'protocol':policy['protocol'] = 'bounded-generation-control-v1'
    with pytest.raises(ValueError):validate_policy(c, [1, 2], policy, max_model_input_bytes=1000)


def test_short_outer_deadline_cannot_validate_a_favorable_prefix(tmp_path):
    c = prospective(tmp_path, generation_timeout_s=1)
    bound = derive(c, [1, 2], max_model_input_bytes=1000)
    assert any('generation timeout' in issue for issue in bound['deadline_issues'])
    with pytest.raises(ValueError, match='full remaining reservation'):
        validate_policy(c, [1, 2], policy_for(c, bound), max_model_input_bytes=1000)


@pytest.mark.parametrize('tasks', [[2, 1], [1], [1, 1], []])
def test_task_coverage_and_order_cannot_be_shrunk(tmp_path, tasks):
    with pytest.raises(ValueError):derive(prospective(tmp_path), tasks, max_model_input_bytes=1000)
