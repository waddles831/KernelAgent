import json

import pytest

from kernel_memory import fact_distillation as engine


def packet():
    return engine.evidence_packet([{'record_id': 'r1', 'task_id': 1,
                                    'memory_namespace_id': 'own',
                                    'correctness_status': 'internal_failed',
                                    'measurement': {'available': False}}],
                                  namespace_id='own', before_task_id=2)


def response(fact_id='F0000'):
    return {'hypotheses': [{
        'mechanism': 'padding may be incorrect', 'fact_ids': [fact_id],
        'transformation': 'check reduction neutral value',
        'preconditions': ['nonmultiple reduction length'],
        'failure_boundaries': ['neutral value depends on operator'],
        'alternative_explanations': ['incorrect axis'],
        'discriminating_test': 'change only padding mask',
        'unknowns': ['actual mechanism not isolated'],
    }]}


def test_fact_ids_resolved_to_exact_original_values_and_recovered(tmp_path):
    p = packet()
    calls = []
    def call(prompt):
        assert 'Reference ONLY provided fact IDs' in prompt
        calls.append(prompt)
        return json.dumps(response()), {}
    result = engine.distill(p, call, tmp_path / 'audit')
    assert result['version'] == engine.VERSION
    assert result['status'] == 'hypotheses_proposed'
    assert result['hypotheses'][0]['observations'] == [
        {'record_id': 'r1', 'path': '/correctness_status', 'value': 'internal_failed'}]
    assert result['hypotheses'][0]['preconditions'][0]['basis'] == 'hypothesized'
    assert engine.distill(p, call, tmp_path / 'audit', reuse_existing=True) == result
    assert len(calls) == 1


def test_invented_fact_id_is_retained_invalid_without_partial_acceptance(tmp_path):
    result = engine.distill(packet(), lambda _: (json.dumps(response('invented')), {}), tmp_path / 'audit')
    assert result['status'] == 'invalid_response' and not result['hypotheses']


def test_changed_catalog_cannot_manufacture_observations():
    p = packet()
    p['fact_catalog'][0]['value'] = 'internal_passed'
    with pytest.raises(ValueError, match='catalog differs'):
        engine.validate_response(json.dumps(response()), p)


def test_new_backend_isolated_from_old_saved_contract(tmp_path):
    from kernel_memory import distillation
    p = packet()
    engine.distill(p, lambda _: (json.dumps(response()), {}), tmp_path / 'audit')
    with pytest.raises(ValueError, match='version mismatch'):
        distillation.reuse_result(p, tmp_path / 'audit')
