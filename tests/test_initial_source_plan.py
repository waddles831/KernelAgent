import copy

import pytest

from kernel_memory.initial_source_plan import VERSION, build_plan
from tests.test_executable_source_slot import bridge


def setup(tmp_path):
    b, record = bridge(tmp_path)
    b.phase = 'generation'
    return b, record


def plan(b, count=4, **kwargs):
    return build_plan(b, count, protocol=VERSION,
                      verification_contract='semantic-v3',
                      invocation_protocol='explicit-state-v1', **kwargs)


def test_disabled_never_reads_memory_and_preserves_original_budget():
    p = build_plan(None, 4)
    assert p['status'] == 'disabled' and p['model_seed_count'] == 4
    assert p['source_candidate'] is None and not p['runtime_enabled']


def test_owned_earlier_code_reserves_one_slot_without_execution_or_mutation(tmp_path):
    b, record = setup(tmp_path)
    before = copy.deepcopy(record)
    p = plan(b)
    source = p['source_candidate']
    assert p['candidate_count'] == 4 and p['model_seed_count'] == 3
    assert source['candidate_index'] == 3
    assert source['source_execution']['source_task_id'] == 1
    assert source['source_execution']['target_task_id'] == 2
    assert source['source_execution']['outcome'] == 'not_executed'
    assert source['source_execution']['refinement_budget'] == 0
    assert not source['source_execution']['model_generated']
    assert p['required_selection'] == 'all_planned_candidates_target_verified_and_timed'
    assert not p['runtime_enabled'] and record == before


@pytest.mark.parametrize('field,value', [
    ('task_id', 2), ('task_id', 0), ('task_id', True),
    ('memory_namespace_id', 'foreign'), ('verification_passed', False),
    ('verification_contract', 'semantic-v2'), ('invocation_protocol', 'legacy'),
    ('compatibility', {'compatibility_key': 'foreign'}),
    ('task_features', {'op_hints': ['different']}),
])
def test_ineligible_source_leaves_all_slots_for_model(tmp_path, field, value):
    b, record = setup(tmp_path)
    record[field] = value
    p = plan(b)
    assert p['status'] == 'no_qualified_source'
    assert p['model_seed_count'] == 4 and p['source_candidate'] is None


@pytest.mark.parametrize('count', [0, -1, True, 1.5])
def test_invalid_budgets_fail(count):
    with pytest.raises(ValueError, match='positive integer'):
        build_plan(None, count)


def test_single_candidate_cannot_remove_all_model_exploration(tmp_path):
    b, _ = setup(tmp_path)
    with pytest.raises(ValueError, match='independent model slot'):
        plan(b, 1)


@pytest.mark.parametrize('field,value', [('phase', 'optimization'), ('enabled', False)])
def test_wrong_phase_or_disabled_bridge_is_not_silently_enabled(tmp_path, field, value):
    b, _ = setup(tmp_path)
    setattr(b, field, value)
    with pytest.raises(ValueError, match='continual generation'):
        plan(b)


def test_target_contract_required(tmp_path):
    b, _ = setup(tmp_path)
    with pytest.raises(ValueError, match='semantic-v3'):
        build_plan(b, 4, protocol=VERSION)


def test_changed_source_is_integrity_error_not_quiet_no_opportunity(tmp_path):
    b, record = setup(tmp_path)
    from pathlib import Path
    Path(record['artifacts']['kernel_function']).write_text('changed')
    with pytest.raises(ValueError, match='artifact changed'):
        plan(b)


def test_missing_top_ranked_artifact_records_reason_and_uses_next_qualified(tmp_path):
    b, record = setup(tmp_path)
    next_record = copy.deepcopy(record)
    next_record['record_id'] = 'z-next'
    record['artifacts'] = {}
    b.store.read_task_results = lambda: [next_record, record]
    p = plan(b)
    assert p['unavailable_sources'] == [
        {'source_record_id': 't1', 'reason': 'no_source_artifact'}]
    assert p['source_candidate']['source_execution']['source_record_id'] == 'z-next'


@pytest.mark.parametrize('source,reason', [
    ('def broken(', 'source_syntax_error'),
    ('def other(x):\n    return x\n', 'no_top_level_kernel_function'),
])
def test_wrapper_gate_is_only_static_not_target_abi_proof(tmp_path, source, reason):
    import hashlib
    from pathlib import Path
    b, record = setup(tmp_path)
    Path(record['artifacts']['kernel_function']).write_text(source)
    record['code_evidence']['sha256'] = hashlib.sha256(source.encode()).hexdigest()
    p = plan(b)
    assert p['source_candidate'] is None and p['model_seed_count'] == 4
    assert p['unavailable_sources'][0]['reason'] == reason


def test_foreign_artifact_cannot_become_candidate(tmp_path):
    from pathlib import Path
    b, record = setup(tmp_path)
    outside = tmp_path / 'foreign.py'
    outside.write_text(Path(record['artifacts']['kernel_function']).read_text())
    record['artifacts']['kernel_function'] = str(outside)
    with pytest.raises(ValueError, match='outside owned lineage'):
        plan(b)
