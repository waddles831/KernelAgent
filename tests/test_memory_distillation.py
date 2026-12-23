import copy
import json

import pytest

from kernel_memory.distillation import distill, evidence_packet


def record():
    return {'record_id': 'r1', 'task_id': 1, 'memory_namespace_id': 'own',
            'correctness_status': 'internal_failed',
            'measurement': {'available': False},
            'failure_category': 'verification', 'error_summary': 'wrong output'}


def test_later_memory_use_is_evidence_bound_and_remains_a_self_report():
    from kernel_memory import fact_distillation
    raw = record()
    raw['memory_decision'] = {'status': 'reported', 'decision': {'decision': 'reject_all'},
        'exposure': {'task_id': 1, 'memory_namespace_id': 'own',
                     'retrieval_id': 'q1', 'delivered_source_ids': ['source56']}}
    original = copy.deepcopy(raw)
    packet = fact_distillation.evidence_packet([raw], namespace_id='own', before_task_id=2)
    row = packet['records'][0]
    observation = row['memory_use_observation']
    assert observation['self_reported_decision'] == {'decision': 'reject_all'}
    assert observation['memory_causal_effect'] == 'not_established'
    assert observation['implementation_fidelity'] == 'not_established_by_declaration'
    assert row['measurement']['available'] is False
    assert any(f['path'] == '/memory_use_observation/self_reported_decision/decision'
               and f['value'] == 'reject_all' for f in packet['fact_catalog'])
    assert 'SELF-REPORTED' in fact_distillation.build_prompt(packet)
    assert raw == original
    for change in ({'task_id': 99}, {'memory_namespace_id': 'foreign'}, {'delivered_source_ids': []}):
        bad = copy.deepcopy(raw)
        bad['memory_decision']['exposure'].update(change)
        assert 'memory_use_observation' not in evidence_packet([bad], namespace_id='own', before_task_id=2)['records'][0]


def response():
    return {'hypotheses': [{
        'mechanism': 'mask omission may expose padded elements', 'evidence_ids': ['r1'],
        'observations': [{'record_id': 'r1', 'path': '/correctness_status',
                          'value': 'internal_failed'}],
        'transformation': 'mask loads and neutralize padded reduction lanes',
        'preconditions': [{'predicate': 'reduction length is not a tile multiple',
                           'evidence_ids': ['r1'], 'basis': 'hypothesized'}],
        'failure_boundaries': ['identity depends on reduction operator'],
        'alternative_explanations': ['incorrect reduction axis'],
        'discriminating_test': 'vary only padding mask on nonmultiple lengths',
        'unknowns': ['no paired test supplied'],
        'reliable_gain_established': True,
    }]}


def test_failure_evidence_and_raw_output_preserved_without_self_promotion(tmp_path):
    raw = [record()]
    original = copy.deepcopy(raw)
    packet = evidence_packet(raw, namespace_id='own', before_task_id=2)
    text = json.dumps(response())
    calls = []

    def call(prompt):
        calls.append(prompt)
        assert 'internal_failed' in prompt and 'wrong output' in prompt
        return text, {'model': 'test', 'usage': {'total_tokens': 10}}

    result = distill(packet, call, tmp_path / 'audit')
    assert raw == original and len(calls) == 1
    assert result['status'] == 'hypotheses_proposed'
    assert result['verification_status'] == 'unverified_hypothesis'
    assert result['reliable_gain_established'] is False
    assert 'reliable_gain_established' not in result['hypotheses'][0]
    assert (tmp_path / 'audit' / 'response.txt').read_text() == text
    with pytest.raises(FileExistsError):
        distill(packet, call, tmp_path / 'audit')
    assert len(calls) == 1


@pytest.mark.parametrize('change', [{'memory_namespace_id': 'other'},
                                   {'task_id': 2}, {'task_id': 3}, {'record_id': None}])
def test_reject_foreign_same_future_or_unidentified_evidence(change):
    row = record()
    row.update(change)
    with pytest.raises(ValueError):
        evidence_packet([row], namespace_id='own', before_task_id=2)


@pytest.mark.parametrize('mutation', ['invented_id', 'no_boundary', 'bad_basis', 'bad_json'])
def test_invalid_model_output_retained_no_retry(tmp_path, mutation):
    payload = response()
    item = payload['hypotheses'][0]
    if mutation == 'invented_id':
        item['evidence_ids'] = ['invented']
    elif mutation == 'no_boundary':
        item['failure_boundaries'] = []
    elif mutation == 'bad_basis':
        item['preconditions'][0]['basis'] = 'verified'
    text = 'not json' if mutation == 'bad_json' else json.dumps(payload)
    calls = []
    result = distill(evidence_packet([record()], namespace_id='own', before_task_id=2),
                     lambda p: (calls.append(p) or text, {}), tmp_path / 'audit')
    assert result['status'] == 'invalid_response'
    assert result['hypotheses'] == [] and len(calls) == 1
    assert (tmp_path / 'audit' / 'response.txt').read_text() == text


def test_call_error_recorded_without_leaking_provider_message(tmp_path):
    def call(_):
        raise RuntimeError('secret from provider')

    with pytest.raises(RuntimeError):
        distill(evidence_packet([record()], namespace_id='own', before_task_id=2),
                call, tmp_path / 'audit')
    saved = (tmp_path / 'audit' / 'result.json').read_text()
    assert 'secret' not in saved
    assert json.loads(saved)['status'] == 'call_failed'


def test_compaction_keeps_numeric_provenance_not_prior_model_diagnoses():
    row = record()
    row['before_state'] = {
        'metrics': {'registers': 168}, 'source_sha256': 'parent',
        'metric_provenance': {'registers': 'profile'},
        'diagnoses': {'claim': 'an unverified causal story'},
        'profile_attribution': {'version': 'launch-attribution-v1',
                                'status': 'observed', 'raw_table': 'x' * 10000},
    }
    packet = evidence_packet([row], namespace_id='own', before_task_id=2)
    compact = packet['records'][0]
    assert compact['before_state']['metrics'] == {'registers': 168}
    assert compact['before_state']['metric_provenance'] == {'registers': 'profile'}
    assert 'diagnoses' not in compact['before_state']
    assert 'raw_table' not in compact['before_state']['profile_attribution']
    assert len(compact['raw_record_sha256']) == 64
    assert row['before_state']['diagnoses']['claim'] == 'an unverified causal story'


@pytest.mark.parametrize('observation', [
    {'record_id': 'r1', 'path': '/measurement/available', 'value': 0},
    {'record_id': 'r1', 'path': '/measurement/local_speedup', 'value': 2.0},
    {'record_id': 'r1', 'path': '/correctness_status', 'value': 'internal_passed'},
    {'record_id': 'other', 'path': '/correctness_status', 'value': 'internal_failed'},
])
def test_reject_invented_or_misattributed_field_observations(tmp_path, observation):
    payload = response()
    payload['hypotheses'][0]['observations'] = [observation]
    result = distill(evidence_packet([record()], namespace_id='own', before_task_id=2),
                     lambda _: (json.dumps(payload), {}), tmp_path / 'audit')
    assert result['status'] == 'invalid_response'
    assert result['hypotheses'] == []


def test_free_text_prerequisite_cannot_be_promoted_to_observed(tmp_path):
    payload = response()
    payload['hypotheses'][0]['preconditions'][0]['basis'] = 'observed'
    result = distill(evidence_packet([record()], namespace_id='own', before_task_id=2),
                     lambda _: (json.dumps(payload), {}), tmp_path / 'audit')
    assert result['status'] == 'invalid_response'


@pytest.mark.parametrize('text', ['not json', json.dumps(response()),
                                '{"hypotheses":[],"abstention_reason":"insufficient evidence"}'])
def test_completed_calls_reused_without_resampling_even_invalid(tmp_path, text):
    packet = evidence_packet([record()], namespace_id='own', before_task_id=2)
    result = distill(packet, lambda _: (text, {}), tmp_path / 'audit')

    def forbidden(_):
        pytest.fail('recovery must not call the model again')

    assert distill(packet, forbidden, tmp_path / 'audit', reuse_existing=True) == result
    (tmp_path / 'audit' / 'response.txt').write_text('changed')
    with pytest.raises(ValueError, match='response changed'):
        distill(packet, forbidden, tmp_path / 'audit', reuse_existing=True)


def test_incomplete_call_and_oversize_input_never_resampled(tmp_path):
    packet = evidence_packet([record()], namespace_id='own', before_task_id=2)

    def forbidden(_):
        pytest.fail('must not invoke model')

    with pytest.raises(ValueError, match='budget'):
        distill(packet, forbidden, tmp_path / 'large', max_prompt_chars=1)
    assert not (tmp_path / 'large').exists()
    (tmp_path / 'incomplete').mkdir()
    with pytest.raises(RuntimeError, match='inspection'):
        distill(packet, forbidden, tmp_path / 'incomplete', reuse_existing=True)
