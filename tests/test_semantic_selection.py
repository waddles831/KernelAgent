import copy
import json

import pytest

from kernel_memory.semantic_selection import packet_for, select, target_for


def packet():
    return packet_for([{'source_id': 'case1', 'memory_namespace_id': 'own',
                        'source_task_ids': [1], 'experience': {'role': 'counterexample'}}],
                      {'task_id': 2, 'shape': [128, 64]}, namespace_id='own', task_id=2,
                      protocol='semantic-applicability-v1')


def response(decision='adapt'):
    return {'decisions': [{'source_id': 'case1', 'decision': decision,
                           'reason': 'aligned reduction is plausible',
                           'planned_change': 'specialize aligned loads',
                           'checks': [{'path': '/shape/1', 'value': 64,
                                       'interpretation': 'reduction size'}],
                           'unresolved_preconditions': []}]}


def test_semantic_selection_reuses_exact_outcome(tmp_path):
    calls = []
    original = packet()
    frozen = copy.deepcopy(original)
    def call(prompt):
        calls.append(prompt)
        return json.dumps(response()), {'usage': {'total_tokens': 10}}
    chosen, result = select(original, call, tmp_path / 'query')
    assert chosen == ['case1'] and original == frozen
    assert result['scope'].endswith('not verified transfer or causal evidence')
    assert select(original, call, tmp_path / 'query')[0] == chosen
    assert len(calls) == 1


@pytest.mark.parametrize('mutation', ['invented_field', 'wrong_value', 'unresolved', 'unknown_id', 'duplicate'])
def test_invalid_semantic_decision_never_delivers_or_retries(tmp_path, mutation):
    payload = response()
    row = payload['decisions'][0]
    if mutation == 'invented_field':row['checks'][0]['path'] = '/selected_config'
    elif mutation == 'wrong_value':row['checks'][0]['value'] = 128
    elif mutation == 'unresolved':row['unresolved_preconditions'] = ['strides unknown']
    elif mutation == 'unknown_id':row['source_id'] = 'invented'
    else:payload['decisions'].append(copy.deepcopy(row))
    calls = []
    def call(_):
        calls.append(1)
        return json.dumps(payload), {}
    for _ in range(2):
        chosen, result = select(packet(), call, tmp_path / 'query')
        assert chosen == [] and result['status'] == 'invalid_response'
    assert len(calls) == 1


@pytest.mark.parametrize('change', [{'source_task_ids': [2]}, {'source_task_ids': [3]},
                                   {'memory_namespace_id': 'other'}, {'source_task_ids': []}])
def test_semantic_pool_cannot_cross_task_or_namespace_boundary(change):
    candidate = {'source_id': 'case1', 'memory_namespace_id': 'own', 'source_task_ids': [1]}
    candidate.update(change)
    with pytest.raises(ValueError):
        packet_for([candidate], {'task_id': 2}, namespace_id='own', task_id=2)


def test_snapshot_membership_admits_higher_id_and_rejects_uncommitted_lower_id():
    candidate = {'source_id': 'case56', 'memory_namespace_id': 'own', 'source_task_ids': [56]}
    kwargs = dict(namespace_id='own', task_id=7, prior_task_ids=frozenset({56}))
    saved = packet_for([candidate], {'task_id': 7}, **kwargs)
    assert saved['prior_task_ids'] == [56]
    for source in (1, 7, 82):
        with pytest.raises(ValueError, match='semantic candidate'):
            packet_for([dict(candidate, source_task_ids=[source])], {'task_id': 7}, **kwargs)


def test_reject_all_is_a_valid_outcome(tmp_path):
    chosen, result = select(packet(), lambda _: (json.dumps(response('reject')), {}), tmp_path / 'query')
    assert chosen == [] and result['status'] == 'decisions_proposed'


def test_semantic_target_contains_verified_problem_semantics(tmp_path):
    import hashlib
    source = tmp_path / 'problem.py'
    source.write_text('def forward(a, b): return a.triu() @ b.triu()\n')
    features = {'source_path': str(source),
                'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    target = target_for(features, task_id=14, phase='generation')
    assert 'triu()' in target['problem_source']
    source.write_text('changed')
    with pytest.raises(ValueError, match='source changed'):
        target_for(features, task_id=14, phase='generation')


def test_v2_target_fact_ids_prevent_invented_paths_and_preserve_values(tmp_path):
    p = packet_for([{'source_id': 'case1', 'memory_namespace_id': 'own', 'source_task_ids': [1]}],
                   {'task_id': 2, 'shape': [128, 64]}, namespace_id='own', task_id=2)
    fact = next(f for f in p['target_fact_catalog'] if f['path'] == '/shape/1')
    r = response()
    r['decisions'][0]['empirical_unknowns'] = ['speed effect must be measured']
    r['decisions'][0]['checks'] = [{'fact_id': fact['fact_id'], 'interpretation': 'aligned length'}]
    selected, result = select(p, lambda _: (json.dumps(r), {}), tmp_path / 'valid')
    assert selected == ['case1']
    assert result['decisions'][0]['empirical_unknowns'] == ['speed effect must be measured']
    assert result['decisions'][0]['checks'][0]['value'] == 64
    r['decisions'][0]['checks'][0]['fact_id'] = 'invented'
    selected, result = select(p, lambda _: (json.dumps(r), {}), tmp_path / 'invalid')
    assert selected == [] and result['status'] == 'invalid_response'


def test_semantic_delivery_keeps_diversity_and_single_negative_boundary(tmp_path):
    candidates = []
    for index, task, role in [(1,1,'implementation_case'),(2,1,'implementation_case'),
                               (3,2,'counterexample'),(4,3,'counterexample')]:
        candidates.append({'source_id': f'case{index}', 'source_task_ids': [task],
                           'memory_namespace_id': 'own', 'experience': {'task_id': task,
                           'role': role, 'transformation': {'kind': 'tile_configuration'}}})
    p = packet_for(candidates, {'task_id':4,'shape':[128,64]}, namespace_id='own', task_id=4)
    fact = next(f for f in p['target_fact_catalog'] if f['path'] == '/shape/1')
    data = {'decisions': []}
    for candidate in candidates:
        row = response()['decisions'][0]
        row.update(source_id=candidate['source_id'], checks=[{'fact_id':fact['fact_id'],'interpretation':'aligned reduction'}])
        data['decisions'].append(row)
    selected, result = select(p, lambda _: (json.dumps(data),{}), tmp_path/'query')
    assert result['status'] == 'decisions_proposed'
    assert selected == ['case1','case3']
