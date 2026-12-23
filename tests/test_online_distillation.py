import json

import pytest

from kernel_memory.online_distillation import attach_hypotheses, consolidate_task, copy_prefix, read_prior
from kernel_memory.ownership import create_owner
from kernel_memory.store import MemoryStore


def store_at(path):
    path.mkdir()
    create_owner(path, 'own', 'arm')
    return MemoryStore(path, namespace_id='own')


def seed(store, task=1):
    store.append_task_results([{'record_id': f'final{task}', 'task_id': task,
                               'correctness_status': 'project_failed'}])
    store.append_attempts([{'record_id': f'attempt{task}_{i}', 'task_id': task,
                           'correctness_status': 'internal_failed'} for i in range(8)])


def model(prompt):
    packet = json.loads(prompt.split('EVIDENCE:\n')[1])
    rid = packet['records'][0]['record_id']
    return json.dumps({'hypotheses': [{
        'mechanism': 'padding may be wrong', 'evidence_ids': [rid],
        'observations': [{'record_id': rid, 'path': '/correctness_status', 'value': 'project_failed'}],
        'transformation': 'check mask semantics',
        'preconditions': [{'predicate': 'nonmultiple dimensions', 'basis': 'hypothesized', 'evidence_ids': [rid]}],
        'failure_boundaries': ['operator-dependent neutral value'],
        'alternative_explanations': ['wrong axis'], 'discriminating_test': 'vary only padding mask',
        'unknowns': ['actual failure mechanism'],
    }]}), {'model': 'test'}


def test_online_commit_visibility_recovery_and_memory_identity(tmp_path):
    store = store_at(tmp_path / 'memory')
    seed(store)
    before = store.memory_version()
    result = consolidate_task(store, 1, model)
    assert result['status'] == 'hypotheses_proposed'
    assert before != store.memory_version()
    assert read_prior(store, 1) == []
    assert len(read_prior(store, 2)) == 1
    packet = json.loads((store.directory / 'distillation/task_001/input.json').read_text())
    assert [r['record_id'] for r in packet['records']] == ['final1'] + [f'attempt1_{i}' for i in range(5)]

    def forbidden(_):
        pytest.fail('must reuse saved model outcome')

    assert consolidate_task(store, 1, forbidden) == result
    recovered = store_at(tmp_path / 'recovery')
    recovered.append_task_results(store.read_task_results())
    recovered.append_attempts(store.read_attempts())
    copy_prefix(store, recovered, {1})
    assert read_prior(recovered, 2) == read_prior(store, 2)
    assert consolidate_task(recovered, 1, forbidden) == result


def test_refuses_uncommitted_or_changed_source(tmp_path):
    store = store_at(tmp_path / 'memory')
    with pytest.raises(ValueError, match='committed'):
        consolidate_task(store, 1, model)
    seed(store)
    consolidate_task(store, 1, model)
    source = store.task_results_path
    rows = store.read_task_results()
    rows[0]['correctness_status'] = 'project_passed'
    source.write_text(json.dumps(rows[0]) + '\n')
    with pytest.raises(ValueError, match='committed source'):
        read_prior(store, 2)


def test_prefix_does_not_copy_future_hypotheses(tmp_path):
    source = store_at(tmp_path / 'source')
    seed(source, 1)
    seed(source, 2)
    consolidate_task(source, 1, model)
    consolidate_task(source, 2, model)
    target = store_at(tmp_path / 'target')
    target.append_task_results([r for r in source.read_task_results() if r['task_id'] == 1])
    target.append_attempts([r for r in source.read_attempts() if r['task_id'] == 1])
    copy_prefix(source, target, {1})
    assert not (target.directory / 'distillation/task_002').exists()
    assert len(read_prior(target, 3)) == 1


def test_only_evidence_linked_hypotheses_delivered_with_boundaries(tmp_path):
    from kernel_memory.experience_v5 import render
    store = store_at(tmp_path / 'memory')
    seed(store)
    consolidate_task(store, 1, model)
    item = {'source_id': 'case1', 'evidence_ids': ['final1'],
            'experience': {'task_id': 1, 'role': 'counterexample',
                           'transformation': {'observed': {}}}}
    unrelated = {'source_id': 'other', 'evidence_ids': ['unrelated']}
    attach_hypotheses(store, [item, unrelated], 2)
    assert len(item['distilled_hypotheses']) == 1
    assert unrelated['distilled_hypotheses'] == []
    text = render([item], 12000)
    assert '[hypothesis_id=' in text and 'UNVERIFIED LLM HYPOTHESIS' in text
    assert 'operator-dependent neutral value' in text
    assert 'actual failure mechanism' in text
    assert render([item], 50) == ''


def test_optimization_evidence_not_crowded_out_by_generation_traces(tmp_path):
    store = store_at(tmp_path / 'memory')
    seed(store)
    store.append_attempts([{'record_id': f'opt{i}', 'task_id': 1,
                           'phase': 'optimization', 'correctness_status': 'internal_failed'}
                          for i in range(6)])
    consolidate_task(store, 1, model)
    packet = json.loads((store.directory / 'distillation/task_001/input.json').read_text())
    assert [r['record_id'] for r in packet['records']] == ['final1', 'attempt1_0', 'opt0', 'opt1', 'opt2', 'opt3']


def test_distillation_is_a_separate_prefix_protocol_identity():
    from kernelbench_runner.config import RunnerConfig
    from utils.protocol_contract import prefix_identity
    baseline = RunnerConfig(experiment_name='arm')
    assert 'memory_distillation_protocol' not in prefix_identity(baseline)
    baseline.memory_distillation_protocol = 'mechanism-hypothesis-v3'
    assert prefix_identity(baseline)['memory_distillation_protocol'] == 'mechanism-hypothesis-v3'
    with pytest.raises(ValueError, match='Distillation requires'):
        baseline.validate()


def test_parent_provider_uses_scoped_budget_logs_and_restores_environment(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace
    from kernel_memory.online_distillation import provider_call
    from utils.providers.base import LLMResponse
    from utils.providers.openai_base import OpenAICompatibleProvider

    def initialize(self):
        self.client = SimpleNamespace(base_url=self.base_url)

    def get_response(self, model, messages, **kwargs):
        assert os.environ['KERNELAGENT_LLM_POLICY'] == 'phase-v2'
        assert os.environ['KERNELAGENT_LLM_EVENTS'] == str(tmp_path / 'events.jsonl')
        assert os.environ['KERNELAGENT_RESPONSE_CACHE_DIR'] == str(tmp_path / 'cache')
        params = self._build_api_params(model, messages, **kwargs)
        assert params['max_tokens'] == 16384
        assert params['reasoning_effort'] == 'low'
        assert params['extra_body']['thinking']['type'] == 'enabled'
        return LLMResponse(content='{}', model=model, provider='test')

    monkeypatch.setattr(OpenAICompatibleProvider, '_initialize_client', initialize)
    monkeypatch.setattr(OpenAICompatibleProvider, 'get_response', get_response)
    monkeypatch.setenv('KERNELAGENT_LLM_POLICY', 'legacy')
    monkeypatch.setenv('KERNELAGENT_PHASE_TIMEOUTS', '{"analysis":1}')
    monkeypatch.delenv('KERNELAGENT_LLM_EVENTS', raising=False)
    call = provider_call(model='deepseek-flash', api_key_env='DEEPSEEK_API_KEY',
                         base_url='https://api.deepseek.com', events_path=tmp_path / 'events.jsonl',
                         cache_dir=tmp_path / 'cache')
    text, meta = call('test')
    assert text == '{}' and 'content' not in meta
    assert os.environ['KERNELAGENT_LLM_POLICY'] == 'legacy'
    assert os.environ['KERNELAGENT_PHASE_TIMEOUTS'] == '{"analysis":1}'
    assert 'KERNELAGENT_LLM_EVENTS' not in os.environ


def test_fact_backend_online_commit_and_same_lineage_recovery(tmp_path):
    source = store_at(tmp_path / 'source')
    seed(source)

    def call(prompt):
        packet = json.loads(prompt.split('EVIDENCE:\n')[1])
        fact_id = packet['fact_catalog'][0]['fact_id']
        return json.dumps({'hypotheses': [{
            'mechanism': 'padding may be wrong', 'fact_ids': [fact_id],
            'transformation': 'check mask', 'preconditions': ['nonmultiple length'],
            'failure_boundaries': ['operator-dependent neutral value'],
            'alternative_explanations': ['wrong axis'],
            'discriminating_test': 'vary only mask', 'unknowns': ['actual cause'],
        }]}), {}

    result = consolidate_task(source, 1, call, protocol='mechanism-facts-v1')
    assert result['status'] == 'hypotheses_proposed'
    assert read_prior(source, 1) == []
    assert read_prior(source, 2)[0]['version'] == 'mechanism-facts-v1'
    target = store_at(tmp_path / 'target')
    target.append_task_results(source.read_task_results())
    target.append_attempts(source.read_attempts())
    copy_prefix(source, target, {1})
    assert read_prior(target, 2) == read_prior(source, 2)
    assert consolidate_task(target, 1, lambda _: pytest.fail('must not resample'),
                            protocol='mechanism-facts-v1') == result


def test_case_only_ablation_does_not_read_or_deliver_distilled_hypotheses(tmp_path, monkeypatch):
    from kernel_memory.integration import MemoryBridge
    from kernelbench_runner.config import RunnerConfig
    from kernelbench_runner.runner import _child_memory_payload
    from utils.protocol_contract import prefix_identity
    store = store_at(tmp_path / 'memory')
    config = RunnerConfig(experiment_name='arm', memory_mode='continual',
                          memory_protocol='quality-v5', memory_dir=str(store.directory),
                          memory_namespace_id='own', memory_distillation_protocol='mechanism-facts-v1',
                          memory_hypothesis_delivery=False)
    payload = _child_memory_payload(config.memory_config())
    assert payload['hypothesis_delivery'] is False
    assert prefix_identity(config)['memory_hypothesis_delivery'] is False
    payload.update(task_id=2, run_id='arm', task_features={})
    item = {'source_id': 'case1', 'evidence_ids': ['r1'], 'memory_protocol': 'quality-v5',
            'experience': {'task_id': 1, 'role': 'implementation_case',
                           'transformation': {'observed': {}}}}
    monkeypatch.setattr('kernel_memory.integration.retrieve_measured', lambda *a, **k: ([item], {}))
    monkeypatch.setattr('kernel_memory.online_distillation.attach_hypotheses',
                        lambda *a: pytest.fail('case-only arm must not read distilled content'))
    bridge = MemoryBridge(payload, allow_historical_read=True)
    context = bridge.build_context(bottleneck_category='unknown')
    assert '[source_id=case1]' in context
    assert 'UNVERIFIED LLM HYPOTHESIS' not in context


def test_overbudget_semantic_target_still_has_owned_empty_delivery(tmp_path, monkeypatch):
    from kernel_memory.integration import MemoryBridge
    from kernel_memory.adoption import report
    store = store_at(tmp_path/'memory')
    payload = {'mode':'continual','protocol':'quality-v5','namespace_id':'own',
               'store_dir':str(store.directory),'task_id':2,'run_id':'arm',
               'semantic_selection_protocol':'semantic-applicability-v3'}
    item = {'source_id':'s1','source_task_ids':[1],'memory_namespace_id':'own',
            'memory_protocol':'quality-v5','experience':{'task_id':1,'role':'implementation_case',
                                                       'transformation':{'observed':{}}}}
    monkeypatch.setattr('kernel_memory.integration.retrieve_measured',lambda *a,**k:([item],{}))
    monkeypatch.setattr('kernel_memory.semantic_selection.target_for',lambda *a,**k:
                        {'task_id':2,'candidate_source':'x'*130000})
    monkeypatch.setattr('kernel_memory.online_distillation.provider_call',lambda **k:
                        lambda _:pytest.fail('oversize input must not call provider'))
    bridge = MemoryBridge(payload,allow_historical_read=True)
    assert bridge.build_context(bottleneck_category='unknown') == ''
    delivery = bridge.retrieval_records[-1]
    assert delivery['memory_namespace_id']=='own' and delivery['retrieved']==[]
    assert delivery['_retrieval_stats']['semantic_selection']['status']=='not_called_input_budget'
    decision = report('',delivery,candidate_available=True)
    assert decision['status']=='not_applicable'
    assert decision['exposure']['memory_namespace_id']=='own'
