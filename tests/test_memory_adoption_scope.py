import ast
import hashlib
import json
import pytest
from kernel_memory.adoption import declaration,report,instructions,strip_inherited_reports,retrieve_scoped,bind_global_scope


def delivery(ids):
    return {'retrieval_id':'query-current','task_id':54,'round_num':1,'worker_id':0,
            'query':{'phase':'optimization'},'prompt_sha256':'context-hash','retrieved':[{'source_id':s} for s in ids]}


def claim(ids=('s',),decision='adapt'):
    value={'memory_decision':{'decision':decision,'items':[{'source_id':s,'decision':'reject' if decision=='reject_all' else decision,'reason':'same shape but different strides require indexing adaptation','planned_change':'' if decision=='reject_all' else 'use explicit stride indexing','preconditions_checked':['IEEE FP32 and strided input layout']} for s in ids]}}
    return '# MEMORY_DECISION_JSON: '+json.dumps(value)


@pytest.mark.parametrize('text',['',claim(('Attempt 1',)),claim(('stale-generation-id',))])
def test_no_current_delivery_is_not_graded_as_model_adoption(text):
    result=report(text,delivery([]))
    assert result['status']=='not_applicable' and result['decision'] is None
    assert result['raw_model_report']['status'] in ('missing','invalid')
    assert result['exposure']['delivered_source_ids']==[]


def test_missing_or_invalid_real_delivery_is_preserved_without_resampling():
    assert report('',delivery(['s']))['status']=='missing'
    bad=report(claim(('old',)),delivery(['s']))
    assert bad['status']=='invalid' and bad['raw_model_report']['unknown_source_ids']==['old']
    assert bad['raw_model_report']['missing_source_ids']==['s']
    assert report(claim(),delivery(['s']))['status']=='reported'
    assert report(claim(decision='reject_all'),delivery(['s']))['status']=='reported'


def test_conflicting_decisions_and_uncovered_ids_cannot_silently_pass():
    text=claim()+'\n'+claim(decision='reject_all')
    assert 'conflicting_structured_decisions' in declaration(text,['s'])['errors']
    assert 'missing_source_dispositions' in declaration(claim(),['s','other'])['errors']
    duplicate=claim(('s','s'))
    assert declaration(duplicate,['s'])['duplicate_source_ids']==['s']


@pytest.mark.parametrize('value',[None,[],{'decision':'adapt','items':[{'source_id':[]}]}])
def test_malformed_claim_shapes_are_recorded_without_crashing(value):
    assert declaration('# MEMORY_DECISION_JSON: '+json.dumps({'memory_decision':value}),['s'])['status']=='invalid'


def test_copied_schema_example_is_not_a_concrete_reason():
    text=next(line for line in instructions(['s']).splitlines() if line.startswith('# MEMORY_DECISION_JSON:'))
    assert 'placeholder_reason' in declaration(text,['s'])['errors']
    assert 'No memory adoption report is required' in instructions([])
    assert 'separate JSON fence' in instructions(['s'])


def test_parent_metadata_removed_only_from_prompt_copy_and_lineage_not_whitelisted(tmp_path):
    source=claim(('old',))+'\ndef kernel_function(x):\n    return x\n'
    path=tmp_path/'candidate.py';path.write_text(source);before=path.read_bytes()
    sanitized=strip_inherited_reports(source)
    assert 'MEMORY_DECISION_JSON' not in sanitized
    assert ast.dump(ast.parse(source))==ast.dump(ast.parse(sanitized))
    assert path.read_bytes()==before
    value=report(claim(),delivery(['s']),parent_source=source,assembled_prompt='actual assembled prompt',worker_local_round_num=1)
    assert value['parent_declared_source_ids']==['old'] and value['exposure']['delivered_source_ids']==['s']
    assert value['parent_code_sha256']==hashlib.sha256(source.encode()).hexdigest()
    bind_global_scope(value,3,2)
    assert value['exposure']['worker_local_round_num']==1 and value['exposure']['global_round_num']==3 and value['exposure']['worker_id']==2


def test_failed_retrieval_cannot_reuse_previous_query():
    old=delivery(['old'])
    class Bridge:
        retrieval_records=[old]
        def build_context(self,**kwargs):raise RuntimeError('test retrieval failure')
    context,current,error=retrieve_scoped(Bridge())
    assert context is None and current is None and error
    value=report(claim(('old',)),current,retrieval_error=error)
    assert value['status']=='unavailable' and not value['exposure']['delivered_source_ids']


def test_new_query_is_snapshotted_and_ordinary_no_candidate_is_not_metadata_failure():
    class Bridge:
        def __init__(self):self.retrieval_records=[]
        def build_context(self,**kwargs):self.retrieval_records.append(delivery(['s']));return 'context'
    bridge=Bridge();context,current,error=retrieve_scoped(bridge)
    bridge.retrieval_records[-1]['retrieved'][0]['source_id']='mutated'
    assert current['retrieved'][0]['source_id']=='s' and context=='context' and not error
    value=report('',current,candidate_available=False)
    assert value['status']=='not_generated' and value['raw_model_report']['status']=='missing'


def test_optimization_output_format_preserves_current_adoption_requirement():
    from triton_kernel_agent.prompt_manager import PromptManager
    pm=PromptManager()
    args=dict(problem_description='probe',kernel_code='def kernel_function(x): return x',
              gpu_specs={},roofline={},category='unknown',summary='',reasoning='',
              root_cause={},recommended_fix={},current_best_ms=1.0)
    baseline=pm.render_kernel_optimization_prompt(**args)
    exposed=pm.render_kernel_optimization_prompt(**args,experience_context=instructions(['current']))
    assert 'Exception: include exactly one MEMORY_DECISION_JSON' not in baseline
    assert 'Exception: include exactly one MEMORY_DECISION_JSON' in exposed.split('## OUTPUT FORMAT')[1]


def test_literal_edit_binds_source_timing_and_target_parent():
    from kernel_memory.adoption import execute_proposal
    from kernel_memory.parent_relative import parent_for

    source = 'def kernel_function(x):\n    return x + 0\n'
    parent = parent_for(source, 'own', 54)
    evidence = {k: v for k, v in parent.items() if k != 'lines'}
    evidence.update(retained=[], changes=[
        {'start_line': 2, 'end_line': 2, 'parent_sha256': parent['sha256'],
         'quote': '    return x + 0\n', 'replacement': '    return x\n', 'reason': 'Omit the addition'},
    ])
    requested = delivery(['s'])
    requested['memory_namespace_id'] = 'own'
    timing = {'parent_sha256': 'source_before', 'candidate_sha256': 'source_after',
              'candidate_over_parent': [0.9, 0.91]}
    requested['retrieved'][0].update(
        experience={'role': 'implementation_case', 'parent_sha256': 'source_before',
                    'candidate_sha256': 'source_after', 'paired_source_timing': timing},
        semantic_adaptation_proposal={'source_id': 's', 'decision': 'adapt', 'parent_relative_evidence': evidence})
    candidate, record = execute_proposal(requested, source, 1)
    assert candidate == 'def kernel_function(x):\n    return x\n'
    assert record['status'] == 'executed_edit' and record['decision'] is None
    assert record['proposal_execution']['candidate_sha256'] == hashlib.sha256(candidate.encode()).hexdigest()
    with pytest.raises(ValueError, match='stale parent'):
        execute_proposal(requested, source.replace('+ 0', '+ 1'), 1)
    timing['candidate_sha256'] = 'unrelated'
    with pytest.raises(ValueError, match='measured source'):
        execute_proposal(requested, source, 1)


def test_literal_ranking_prefers_the_measured_isolated_move():
    from kernel_memory.adoption import rank_literal_proposals
    from kernel_memory.parent_relative import parent_for

    code = 'def kernel_function(x):\n    BLOCK_N = 128\n    return x\n'
    parent = parent_for(code, 'own', 54)
    decisions = [
        {'source_id': source, 'decision': 'adapt', 'parent_relative_evidence': {'changes': [
            {'start_line': 2, 'end_line': 2, 'quote': '    BLOCK_N = 128\n',
             'parent_sha256': parent['sha256'], 'replacement': '    BLOCK_N = 64\n'},
        ]}} for source in ('bundled', 'isolated', 'other_operator')
    ]
    candidates = [
        {'source_id': source, 'experience': {
            'role': 'implementation_case', 'conditions': {'ops': [op]},
            'parent_sha256': 'before', 'candidate_sha256': 'after',
            'paired_source_timing': {'parent_sha256': 'before', 'candidate_sha256': 'after',
                                     'candidate_over_parent': [0.9, 0.9]},
            'transformation': {'kind': kind, 'parameter_updates': {'before': {'BLOCK_N': 128},
                                                                    'after': {'BLOCK_N': 64}}},
        }} for source, op, kind in (
            ('bundled', 'matmul', 'source_rewrite'),
            ('isolated', 'matmul', 'tile_configuration'),
            ('other_operator', 'conv', 'tile_configuration'),
        )
    ]
    packet = {'target': {'candidate_source': code, 'parent_relative_evidence': parent,
                         'task_features': {'experience_conditions': {'ops': ['matmul']}}},
              'candidates': candidates}
    assert rank_literal_proposals(packet, decisions) == ['isolated', 'bundled']
