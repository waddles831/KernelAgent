import copy
import pytest
from kernel_memory.candidate_pool import source_contrasts
from kernelbench_runner.config import RunnerConfig
from kernelbench_runner.runner import _child_memory_payload
from kernel_memory.integration import make_memory_config
from utils.protocol_contract import prefix_identity


def item(name,task,kind='summary',role='implementation_case',sha=None,verified=True):
    return {'source_id':name,'kind':kind,'verification_passed':verified,
            'experience':{'task_id':task,'role':role},'code_evidence':{'sha256':sha or name}}


def test_final_and_distinct_change_replace_score_prefix_without_mutation():
    pool=[item('high',54),item('direct',54),item('later_change',54),item('final',54,'task_result')]
    original=copy.deepcopy(pool)
    assert [x['source_id'] for x in source_contrasts(pool,8)]==['final','high']
    assert pool==original
    assert source_contrasts(pool,8)[0]['candidate_pool_role']=='final_selected_source_implementation'
    assert [x['source_id'] for x in source_contrasts(pool,1)]==['final']


def test_counterexample_retained_even_with_same_code_as_final():
    pool=[item('good',1),item('final',1,'task_result',sha='same'),
          item('negative',1,role='counterexample',sha='same')]
    assert [x['source_id'] for x in source_contrasts(pool,8)]==['final','negative']


def test_no_qualified_final_keeps_legacy_prefix_and_no_code_duplication():
    pool=[item('high',1),item('second',1),item('unverified_final',1,'task_result',verified=False)]
    assert [x['source_id'] for x in source_contrasts(pool,8)]==['high','second']
    pool=[item('same_change',1,sha='same'),item('final',1,'task_result',sha='same')]
    assert [x['source_id'] for x in source_contrasts(pool,8)]==['final']


def test_global_budget_and_ranked_source_group_order():
    pool=[item('high2',2),item('high1',1),item('final1',1,'task_result'),item('final2',2,'task_result')]
    assert [x['source_id'] for x in source_contrasts(pool,3)]==['final2','high2','final1']
    assert source_contrasts(pool,0)==[]


def test_configuration_identity_and_child_payload_roundtrip():
    c=RunnerConfig(memory_protocol='quality-v5',memory_mode='continual',evaluation_protocol='semantic-v3',
       llm_policy='phase-v2',memory_semantic_selection_protocol='semantic-applicability-v4')
    original=prefix_identity(c)
    assert 'memory_semantic_pool_protocol' not in original
    c.memory_semantic_pool_protocol='final-and-change-v1';c.validate()
    assert prefix_identity(c)!=original
    c.memory_dir='/tmp/test-candidate-pool';c.memory_namespace_id='own'
    payload=_child_memory_payload(c.memory_config())
    assert make_memory_config(payload).extra['semantic_pool_protocol']=='final-and-change-v1'
    c.memory_retrieval_policy='random'
    with pytest.raises(ValueError,match='normal semantic'):c.validate()


def test_new_pool_requires_complete_prompt_budget_selector():
    c=RunnerConfig(memory_protocol='quality-v5',memory_mode='continual',evaluation_protocol='semantic-v3',
       llm_policy='phase-v2',memory_semantic_selection_protocol='semantic-applicability-v1',
       memory_semantic_pool_protocol='final-and-change-v1')
    with pytest.raises(ValueError,match='v3/v4'):c.validate()
