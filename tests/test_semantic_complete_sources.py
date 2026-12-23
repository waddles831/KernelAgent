import copy,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import pytest
from kernel_memory.ownership import create_owner
from kernel_memory.source_implementation import attach_final_sources
from kernel_memory.semantic_selection import packet_for,prompt_for,validate,select

SOURCE='def kernel_function(x):\n    return x\n'
SHA=hashlib.sha256(SOURCE.encode()).hexdigest()


def owned_store(tmp_path):
    root=tmp_path/'run';memory=root/'memory';memory.mkdir(parents=True)
    create_owner(memory,'own','arm')
    path=root/'kernels/task1.py';path.parent.mkdir();path.write_text(SOURCE)
    record={'record_id':'t1','task_id':1,'memory_namespace_id':'own','verification_contract':'semantic-v3',
            'verification_passed':True,'code_evidence':{'sha256':SHA},'artifacts':{'kernel_function':str(path)}}
    store=SimpleNamespace(directory=memory,namespace_id='own',read_task_results=lambda:[record])
    item={'source_id':'t1','kind':'task_result','source_task_ids':[1],'memory_namespace_id':'own','code_evidence':{'sha256':SHA}}
    return store,item,record,path


def test_complete_code_bound_to_private_qualified_final_and_not_mutated(tmp_path):
    store,item,record,path=owned_store(tmp_path);original=copy.deepcopy(item)
    result=attach_final_sources(store,[item],2)[0]
    assert result['source_implementation']['source']==SOURCE and item==original
    path.unlink();result=attach_final_sources(store,[item],2)[0]
    assert result['source_implementation']['status']=='unavailable'


@pytest.mark.parametrize('mutation',['current','foreign','foreign_item','unverified','wrong_hash','outside','changed'])
def test_foreign_unqualified_changed_or_outside_source_fails_closed(tmp_path,mutation):
    store,item,record,path=owned_store(tmp_path)
    if mutation=='current':record['task_id']=2;item['source_task_ids']=[2]
    elif mutation=='foreign':record['memory_namespace_id']='other'
    elif mutation=='foreign_item':item['memory_namespace_id']='other'
    elif mutation=='unverified':record['verification_passed']=False
    elif mutation=='wrong_hash':item['code_evidence']['sha256']='bad'
    elif mutation=='outside':
        outside=tmp_path/'foreign.py';outside.write_text(SOURCE);path.unlink();path.symlink_to(outside)
    elif mutation=='changed':path.write_text('changed')
    with pytest.raises(ValueError):attach_final_sources(store,[item],2)


def test_same_namespace_recovery_requires_authorized_chain(tmp_path):
    store,item,record,path=owned_store(tmp_path)
    root=tmp_path/'recovery';memory=root/'memory';memory.mkdir(parents=True)
    manifest=store.directory/'memory_owner.json';value=json.loads(manifest.read_text())
    value['authorized_recovery_run_dir']=str(root);manifest.write_text(json.dumps(value))
    create_owner(memory,'own','arm',origin_run_dir=store.directory.parent,inherited_from=store.directory)
    recovered=SimpleNamespace(directory=memory,namespace_id='own',read_task_results=lambda:[record])
    assert attach_final_sources(recovered,[item],2)[0]['source_implementation']['source']==SOURCE
    value['authorized_recovery_run_dir']=str(tmp_path/'different');manifest.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='Unauthorized'):attach_final_sources(recovered,[item],2)


def packet(tmp_path):
    store,item,record,path=owned_store(tmp_path)
    items=attach_final_sources(store,[item],2)
    return packet_for(items,{'task_id':2,'shape':[64]},namespace_id='own',task_id=2,protocol='semantic-applicability-v5')


def response(p):
    fact=next(f for f in p['target_fact_catalog'] if f['path']=='/shape/0')
    return {'decisions':[{'candidate_id':'C000','decision':'adapt','reason':'Source function preserves input; check actual shape.',
          'planned_change':'Preserve input shape and dtype','checks':[{'fact_id':fact['fact_id'],'interpretation':'actual length'}],
          'unresolved_preconditions':[],'empirical_unknowns':['performance unknown']}]}


def test_response_handles_and_audit_omissions_are_separate(tmp_path):
    p=packet(tmp_path);p['omitted_source_ids']=['audit-only-id']
    text=prompt_for(p)
    assert 'audit-only-id' not in text and 'decision_candidate_ids' in text
    r=validate(json.dumps(response(p)),p)
    assert r[0]['source_id']=='t1' and 'candidate_id' not in r[0]
    for mutation in ('extra','missing','mixed','duplicate'):
        x=response(p)
        if mutation=='extra':x['decisions'][0]['candidate_id']='C001'
        elif mutation=='missing':x['decisions']=[]
        elif mutation=='mixed':x['decisions'][0]['source_id']='t1'
        else:x['decisions']*=2
        with pytest.raises(ValueError):validate(json.dumps(x),p)


def test_complete_source_hash_and_handle_checked_before_prompt(tmp_path):
    p=packet(tmp_path)
    p['candidates'][0]['source_implementation']['source']='changed'
    with pytest.raises(ValueError,match='implementation mismatch'):prompt_for(p)


def test_whole_large_source_omitted_without_silent_truncation_or_model_call(tmp_path):
    store,item,record,path=owned_store(tmp_path)
    source=SOURCE+'#'+'x'*130000;path.write_text(source);digest=hashlib.sha256(source.encode()).hexdigest()
    record['code_evidence']['sha256']=digest;item['code_evidence']['sha256']=digest
    items=attach_final_sources(store,[item],2)
    p=packet_for(items,{'task_id':2},namespace_id='own',task_id=2,protocol='semantic-applicability-v5')
    assert not p['candidates'] and p['omitted_source_ids']==['t1']
    def forbidden(_):raise AssertionError('No call when whole source cannot fit')
    assert select(p,forbidden,tmp_path/'query')[1]['actual_api_calls']==0


def test_source_selector_protocol_has_distinct_runtime_identity():
    from kernelbench_runner.config import RunnerConfig
    from utils.protocol_contract import prefix_identity
    c=RunnerConfig(memory_protocol='quality-v5',memory_mode='continual',evaluation_protocol='semantic-v3',
        llm_policy='phase-v2',memory_semantic_selection_protocol='semantic-applicability-v5',
        memory_semantic_pool_protocol='final-and-change-v1')
    c.validate();new=prefix_identity(c)
    c.memory_semantic_selection_protocol='semantic-applicability-v4'
    assert prefix_identity(c)!=new
