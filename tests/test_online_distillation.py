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


def test_owned_snapshot_membership_overrides_numeric_order(tmp_path):
    store = store_at(tmp_path / 'memory')
    seed(store, 56)
    consolidate_task(store, 56, model)
    assert read_prior(store, 7) == []  # Legacy behavior preserved.
    assert len(read_prior(store, 7, prior_task_ids=frozenset({56}))) == 1
    assert read_prior(store, 7, prior_task_ids=frozenset()) == []
    assert read_prior(store, 56, prior_task_ids=frozenset({56})) == []
    item = {'source_id': 'final56', 'evidence_ids': ['final56']}
    attach_hypotheses(store, [item], 7, prior_task_ids=frozenset({56}))
    assert len(item['distilled_hypotheses']) == 1


def test_source_hypothesis_gets_committed_target_rejection_without_promotion(tmp_path):
    store = store_at(tmp_path / 'memory')
    seed(store, 1)
    consolidate_task(store, 1, model)
    seed(store, 56)
    seed(store, 82)
    for task in (56, 7, 82):
        store.append_attempts([{'record_id': f'use{task}', 'task_id': task,
            'correctness_status': 'internal_failed', 'measurement': {'available': False},
            'memory_decision': {'status': 'reported', 'decision': {'decision': 'reject_all'},
                'exposure': {'task_id': task, 'memory_namespace_id': 'own',
                             'delivered_source_ids': ['final1']}}}])
    item = {'source_id': 'final1', 'evidence_ids': ['final1']}
    unrelated = {'source_id': 'other', 'evidence_ids': ['other']}
    attach_hypotheses(store, [item, unrelated], 7, prior_task_ids=frozenset({1, 56}))
    hypothesis = item['distilled_hypotheses'][0]
    linked = hypothesis['later_target_observations']
    assert [row['target_task_id'] for row in linked] == [56]
    assert linked[0]['self_reported_decision']['decision'] == 'reject_all'
    assert linked[0]['measurement']['available'] is False
    assert 'not proof' in linked[0]['scope']
    assert hypothesis['reliable_gain_established'] is False
    assert unrelated['distilled_hypotheses'] == []


def test_matched_boundary_follows_the_tested_edit_and_its_incumbent(tmp_path):
    store = store_at(tmp_path / 'memory')
    for task in (1, 2, 3, 4):
        seed(store, task)
    store.append_attempts([
        {'record_id': f'use{task}', 'task_id': task, 'correctness_status': 'internal_passed',
         'measurement': {'local_speedup': 0.8, 'reference_candidate_sha256': reference},
         'code_evidence': {'parent_sha256': 'parent'}, 'actual_change': {'changed': True},
         'experience': {'conditions': {'state_primary': 'memory'}},
         'memory_decision': {'status': 'reported', 'parent_code_sha256': 'parent',
             'exposure': {'task_id': task, 'memory_namespace_id': 'own',
                          'delivered_source_ids': ['final1', 'final2']},
             'implementation': [{'source_id': 'final1', 'status': 'matches_selected_edit'},
                                {'source_id': 'final2', 'status': 'differs_from_selected_edit'}]}}
        for task, reference in ((3, 'parent'), (4, 'other'))
    ])
    matched = {'source_id': 'final1'}
    changed = {'source_id': 'final2'}
    attach_hypotheses(store, [matched, changed], 5, include_target_boundaries=True,
                      require_matched_target_edits=True)
    boundary = matched['prior_target_boundary']
    assert boundary['target_task_id'] == 3
    assert boundary['target_conditions'] == {'state_primary': 'memory'}
    assert 'prior_target_boundary' not in changed


def test_shuffled_association_preserves_owned_hypothesis_and_excludes_future(tmp_path):
    store = store_at(tmp_path / 'memory')
    for task, family in ((2, 'matmul'), (53, 'reduction'), (82, 'other')):
        store.append_task_results([{'record_id': f'final{task}', 'task_id': task,
            'task_features': {'op_hints': [family]}, 'correctness_status': 'project_failed'}])
        consolidate_task(store, task, model)
    before = read_prior(store, 8, prior_task_ids=frozenset({2, 53}))
    originals = {r['source_task_id']: r['hypotheses'] for r in before}
    items = [{'source_id': f'final{t}', 'evidence_ids': [f'final{t}']} for t in (2, 53)]
    attach_hypotheses(store, items, 8, prior_task_ids=frozenset({2, 53}), control='shuffled')
    assert [i['distilled_hypotheses'][0]['source_task_id'] for i in items] == [53, 2]
    for item, origin in zip(items, (53, 2)):
        assert item['distilled_hypotheses'][0]['content'] == originals[origin][0]
        assert item['hypothesis_control']['bindings'][0]['different_known_family']
        assert item['distilled_hypotheses'][0]['reliable_gain_established'] is False
    assert read_prior(store, 8, prior_task_ids=frozenset({2, 53})) == before
    singleton = [{'source_id': 'final2', 'evidence_ids': ['final2']}]
    attach_hypotheses(store, singleton, 8, prior_task_ids=frozenset({2}), control='shuffled')
    assert singleton[0]['distilled_hypotheses'] == []
    assert singleton[0]['hypothesis_control']['status'] == 'no_eligible_distinct_source'


def test_blocked_automatic_control_payload_and_identity(tmp_path):
    from kernelbench_runner.config import RunnerConfig
    from kernelbench_runner.runner import _child_memory_payload
    from kernel_memory.integration import make_memory_config
    from utils.protocol_contract import prefix_identity
    cfg = RunnerConfig(memory_mode='continual', memory_protocol='quality-v5',
        memory_distillation_protocol='mechanism-facts-v1', memory_hypothesis_control='shuffled',
        memory_hypothesis_delivery=True, evaluation_protocol='semantic-v3',
        llm_policy='phase-v2', fair_comparison=True, invocation_protocol='explicit-state-v1',
        response_cache_dir=str(tmp_path / 'cache'), memory_dir=str(tmp_path / 'memory'),
        task_ids=[2,53,21,8,47,48], memory_folds=[[2,53],[8,47]], memory_held_out_ids=[21,48])
    cfg.validate()
    identity = prefix_identity(cfg)
    restored = make_memory_config(_child_memory_payload(cfg.memory_config()))
    assert restored.extra['hypothesis_control'] == 'shuffled'
    cfg.memory_hypothesis_control = 'linked'
    assert prefix_identity(cfg) != identity
    cfg.memory_hypothesis_control = 'shuffled'
    cfg.memory_distillation_protocol = 'off'
    with pytest.raises(ValueError, match='active owned automatic'):
        cfg.validate()


def test_final_case_links_only_exact_verified_attempt_candidate(tmp_path):
    import copy
    import hashlib
    store = store_at(tmp_path / 'memory')
    sha = hashlib.sha256(b'exact source').hexdigest()
    store.append_task_results([{'record_id': 'final53', 'task_id': 53,
        'correctness_status': 'project_passed', 'verification_contract': 'semantic-v3',
        'verification_passed': True, 'code_evidence': {'sha256': sha}}])
    for rid, candidate in [('matching', sha), ('different', 'other-code')]:
        store.append_attempts([{'record_id': rid, 'task_id': 53, 'phase': 'optimization',
            'correctness_status': 'internal_passed', 'verification_contract': 'semantic-v3',
            'verification_passed': True, 'candidate_sha256': candidate,
            'code_evidence': {'sha256': candidate}}])
    def call(prompt):
        data = json.loads(model(prompt)[0]); template = data['hypotheses'][0]
        data['hypotheses'] = []
        for rid in ('matching', 'different'):
            h = copy.deepcopy(template); h['evidence_ids'] = [rid]
            h['observations'] = [{'record_id': rid, 'path': '/correctness_status', 'value': 'internal_passed'}]
            h['preconditions'][0]['evidence_ids'] = [rid]
            data['hypotheses'].append(h)
        return json.dumps(data), {'model': 'test'}
    consolidate_task(store, 53, call)
    item = {'kind': 'task_result', 'source_id': 'final53', 'evidence_ids': ['final53'],
            'source_task_ids': [53], 'memory_namespace_id': 'own',
            'verification_contract': 'semantic-v3', 'code_evidence': {'sha256': sha}}
    legacy = copy.deepcopy(item)
    attach_hypotheses(store, [legacy], 8, prior_task_ids=frozenset({53}), exact_code_links=False)
    assert legacy['distilled_hypotheses'] == []
    linked = copy.deepcopy(item)
    attach_hypotheses(store, [linked], 8, prior_task_ids=frozenset({53}))
    assert linked['hypothesis_code_binding']['attempt_record_ids'] == ['matching']
    assert [h['content']['evidence_ids'] for h in linked['distilled_hypotheses']] == [['matching']]
    assert linked['distilled_hypotheses'][0]['reliable_gain_established'] is False
    for change in ({'memory_namespace_id': 'foreign'}, {'source_task_ids': [2]},
                   {'code_evidence': {'sha256': 'other-code'}}, {'verification_contract': 'legacy'}):
        bad = dict(item, **change)
        attach_hypotheses(store, [bad], 8, prior_task_ids=frozenset({53}))
        assert bad['distilled_hypotheses'] == []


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


@pytest.mark.parametrize('retry_policy', ['per-attempt-v1', 'single-attempt-v1'])
def test_parent_provider_uses_scoped_budget_logs_and_restores_environment(tmp_path, monkeypatch, retry_policy):
    import os
    from types import SimpleNamespace
    from kernel_memory.online_distillation import provider_call
    from utils.providers.base import LLMResponse
    from utils.providers.openai_base import OpenAICompatibleProvider

    def initialize(self):
        self.client = SimpleNamespace(base_url=self.base_url)

    def get_response(self, model, messages, **kwargs):
        assert os.environ['KERNELAGENT_LLM_POLICY'] == 'phase-v2'
        assert os.environ['KERNELAGENT_REQUEST_RETRY_POLICY'] == retry_policy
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
    monkeypatch.setenv('KERNELAGENT_REQUEST_RETRY_POLICY', 'shared-deadline-v1')
    monkeypatch.setenv('KERNELAGENT_PHASE_TIMEOUTS', '{"analysis":1}')
    monkeypatch.delenv('KERNELAGENT_LLM_EVENTS', raising=False)
    call = provider_call(model='deepseek-flash', api_key_env='DEEPSEEK_API_KEY',
                         base_url='https://api.deepseek.com', events_path=tmp_path / 'events.jsonl',
                         cache_dir=tmp_path / 'cache', retry_policy=retry_policy)
    text, meta = call('test')
    assert text == '{}' and 'content' not in meta
    assert os.environ['KERNELAGENT_LLM_POLICY'] == 'legacy'
    assert os.environ['KERNELAGENT_REQUEST_RETRY_POLICY'] == 'shared-deadline-v1'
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
