from kernel_memory.semantic_selection import packet_for, prompt_for
from scripts.replay_semantic_budget_failure import bounded_proposal
from kernel_memory.semantic_selection import select


def test_complete_prompt_not_payload_fragment_sets_candidate_budget():
    target = {'task_id': 10, 'metrics': {('metric_' + str(i) + '_observed_value'): i for i in range(600)}}
    items = [{'source_id': f's{i}', 'source_task_ids': [i], 'memory_namespace_id': 'own',
              'experience': {'task_id': i, 'transformation': {'observed': 'x' * 28000}}}
             for i in range(1, 4)]
    packet = packet_for(items, target, namespace_id='own', task_id=10, protocol='semantic-applicability-v2')
    assert len(prompt_for(packet)) > 120000
    fixed, status = bounded_proposal(packet)
    assert status == 'bounded' and len(prompt_for(fixed)) <= 120000
    assert fixed['target'] == packet['target']
    assert fixed['target_fact_catalog'] == packet['target_fact_catalog']
    assert fixed['candidates'] == packet['candidates'][:len(fixed['candidates'])]
    assert len(packet['candidates']) == 3  # Original failed input stays untouched.


def test_target_only_overflow_is_reported_without_claiming_a_bounded_model_call():
    target = {'task_id': 10, 'candidate_source': 'x' * 130000}
    packet = {'version': 'semantic-applicability-v2', 'memory_namespace_id': 'own',
              'target': target, 'target_fact_catalog': [], 'candidates': [],
              'pool_candidate_count': 2, 'omitted_by_input_budget': 2}
    fixed, status = bounded_proposal(packet)
    assert status == 'target_alone_over_budget' and not fixed['candidates']


def test_installed_v3_accounts_for_catalog_and_envelope_before_selector_call(tmp_path):
    target = {'task_id':10,'metrics':{('metric_'+str(i)+'_observed_value'):i for i in range(600)}}
    items = [{'source_id':f's{i}','source_task_ids':[i],'memory_namespace_id':'own',
              'experience':{'task_id':i,'transformation':{'observed':'x'*28000}}} for i in range(1,4)]
    packet = packet_for(items,target,namespace_id='own',task_id=10)
    assert packet['version'] == 'semantic-applicability-v3'
    assert packet['packet_status'] == 'ready' and len(prompt_for(packet)) <= 120000
    assert packet['omitted_by_input_budget'] > 0
    called = []
    def call(prompt):
        assert len(prompt) <= 120000
        called.append(prompt)
        return '{"decisions":[]}', {}
    _, result = select(packet,call,tmp_path/'query')
    assert len(called) == 1 and result['status'] == 'invalid_response'


def test_v3_target_overflow_retains_namespace_and_is_a_no_call_outcome(tmp_path):
    packet = packet_for([{'source_id':'s1','source_task_ids':[1],'memory_namespace_id':'own'}],
                         {'task_id':2,'candidate_source':'x'*130000},namespace_id='own',task_id=2)
    def forbidden(_):
        raise AssertionError('oversize target must not start an API request')
    chosen,result = select(packet,forbidden,tmp_path/'query')
    assert chosen == [] and result['status'] == 'not_called_input_budget'
    assert result['actual_api_calls'] == 0
    assert packet['memory_namespace_id'] == 'own'
    assert select(packet,forbidden,tmp_path/'query')[1] == result
