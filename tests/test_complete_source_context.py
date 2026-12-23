import copy,hashlib,json,logging
from pathlib import Path
from types import SimpleNamespace
import pytest
from kernel_memory.source_context import render,VERSION
from kernel_memory.source_implementation import attach_final_sources
from kernel_memory.ownership import create_owner
from kernel_memory.store import MemoryConfig

SOURCE='def kernel_function(x):\n    return x + 1\n'
SHA=hashlib.sha256(SOURCE.encode()).hexdigest()


def item():
    return {'kind':'task_result','source_id':'s1','source_task_ids':[1],'memory_namespace_id':'own',
      'verification_contract':'semantic-v3','code_evidence':{'sha256':SHA},
      'experience':{'role':'candidate','conditions':{'precision':'ieee'},'transformation':{'kind':'final'}},
      'semantic_adaptation_proposal':{'source_id':'s1','decision':'adapt','planned_change':'Use source arithmetic, preserve target dimensions'},
      'source_implementation':{'status':'complete','source':SOURCE,'source_sha256':SHA,'source_record_id':'s1','source_task_id':1}}


def test_entire_source_plan_and_exact_budget_omission():
    i=item();old=copy.deepcopy(i);text,e=render([i],16000)
    assert SOURCE in text and i['semantic_adaptation_proposal']['planned_change'] in text
    assert i==old and e['included_source_ids']==['s1']
    assert render([i],len(text))[0]==text
    context,small=render([i],len(text)-1)
    assert context=='' and small['omitted']==[{'source_id':'s1','reason':'whole_item_exceeds_context_budget'}]


@pytest.mark.parametrize('mutation',['source','hash','source_id','task_id','proposal'])
def test_code_and_plan_binding_fail_closed(mutation):
    i=item()
    if mutation=='source':i['source_implementation']['source']='changed'
    if mutation=='hash':i['source_implementation']['source_sha256']='bad'
    if mutation=='source_id':i['source_implementation']['source_record_id']='other'
    if mutation=='task_id':i['source_implementation']['source_task_id']=2
    if mutation=='proposal':i['semantic_adaptation_proposal']['source_id']='other'
    with pytest.raises(ValueError):render([i],16000)


def test_unavailable_not_downgraded_and_whole_hypothesis_boundaries():
    i=item();i['source_implementation']={'status':'unavailable'}
    assert render([i],16000)[1]['omitted'][0]['reason']=='complete_source_unavailable'
    i=item();i['distilled_hypotheses']=[{'hypothesis_id':'h1','content':{'claim':'x'*20000}}]
    text,e=render([i],16000);assert SOURCE in text and not e['included_hypothesis_ids']
    i['distilled_hypotheses'][0]['content']={'claim':'unverified'}
    text,e=render([i],16000);assert '[hypothesis_id=h1]' in text and e['included_hypothesis_ids']==['h1']


def test_partial_counterexample_never_labelled_complete():
    i=item();i['kind']='summary';i['source_implementation']={'status':'not_provided'}
    i['code_evidence']['excerpt']='observed partial code';i['experience']['role']='counterexample'
    text,e=render([i],16000)
    assert 'COMPLETE QUALIFIED SOURCE' not in text and 'PARTIAL SOURCE EXCERPT' in text
    assert e['items'][0]['status']=='partial_change_evidence'


def test_protocol_payload_identity_and_validation():
    from kernelbench_runner.config import RunnerConfig
    from kernelbench_runner.runner import _child_memory_payload
    from kernel_memory.integration import make_memory_config
    from utils.protocol_contract import prefix_identity
    c=RunnerConfig(memory_protocol='quality-v5',memory_mode='continual',evaluation_protocol='semantic-v3',
        invocation_protocol='explicit-state-v1',llm_policy='phase-v2',memory_semantic_selection_protocol='semantic-applicability-v5',
        memory_prompt_budget_chars=16000,fair_comparison=True,response_cache_dir='/tmp/unused-cache')
    old=prefix_identity(c);c.memory_source_context_protocol=VERSION;c.validate()
    assert prefix_identity(c)!=old
    m=c.memory_config();m.store_dir='/tmp/run/memory'
    assert make_memory_config(_child_memory_payload(m)).extra['source_context_protocol']==VERSION
    for key,value in [('memory_retrieval_policy','random'),('memory_semantic_selection_protocol','semantic-applicability-v4'),('memory_prompt_budget_chars',0)]:
        bad=copy.deepcopy(c);setattr(bad,key,value)
        with pytest.raises(ValueError):bad.validate()


def bridge_fixture(tmp_path,monkeypatch):
    import kernel_memory.integration as integration
    import kernel_memory.semantic_selection as selection
    import kernel_memory.online_distillation as distillation
    run=tmp_path/'arm';directory=run/'memory';directory.mkdir(parents=True);create_owner(directory,'own','arm')
    path=run/'kernels/source.py';path.parent.mkdir();path.write_text(SOURCE)
    record={'record_id':'s1','task_id':1,'memory_namespace_id':'own','verification_passed':True,
       'verification_contract':'semantic-v3','code_evidence':{'sha256':SHA},'artifacts':{'kernel_function':str(path)}}
    store=SimpleNamespace(directory=directory,namespace_id='own',read_task_results=lambda:[record])
    source=run/'problem.py';source.write_text('class Model: pass\n')
    b=integration.MemoryBridge.__new__(integration.MemoryBridge)
    b.config=MemoryConfig(protocol='quality-v5',mode='continual',namespace_id='own',prompt_budget_chars=16000,
        extra={'semantic_selection_protocol':'semantic-applicability-v5','source_context_protocol':VERSION})
    b.enabled=True;b.store=store;b.task_features={'source_path':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    b.task_id=2;b.phase='optimization';b.compatibility={};b.memory_version='v';b.snapshot_label=None
    b.run_id='arm';b.static_rag_enabled=False;b.retrieval_records=[];b.logger=logging.getLogger('test')
    b.semantic_options={'semantic_model':'fake','semantic_api_key_env':'unused','semantic_api_base_url':None}
    i=item();i.pop('source_implementation');i.pop('semantic_adaptation_proposal')
    monkeypatch.setattr(integration,'retrieve_measured',lambda *a,**kw:([copy.deepcopy(i)],{}))
    monkeypatch.setattr(distillation,'provider_call',lambda **kw:None)
    records={}
    def select(packet,provider,path,max_items):
        assert provider is None
        path.mkdir(parents=True);(path/'input.json').write_text(json.dumps(packet))
        proposed={'source_id':'s1','decision':'adapt','reason':'Preserve dimensions','planned_change':'Use source arithmetic'}
        result={'status':'decisions_proposed','decisions':[proposed],'input_sha256':distillation.digest(packet)}
        records[str(path.resolve())]=(result,[proposed])
        return ['s1'],result
    monkeypatch.setattr(selection,'select',select)
    return b,records,run


def test_bridge_delivery_and_independent_auditor(tmp_path,monkeypatch):
    from scripts.audit_source_contexts import check_query
    b,records,run=bridge_fixture(tmp_path,monkeypatch)
    text=b.build_context(bottleneck_category='memory',round_num=2)
    assert SOURCE in text and len(text)<=16000
    q=b.retrieval_records[-1]
    assert check_query(q,b.store,run,records,16000)['included_source_ids']==['s1']
    q['prompt_context']+='changed'
    with pytest.raises(ValueError):check_query(q,b.store,run,records,16000)


def test_omitted_item_is_not_reported_as_exposure(tmp_path,monkeypatch):
    from scripts.audit_source_contexts import check_query
    b,records,run=bridge_fixture(tmp_path,monkeypatch);b.config.prompt_budget_chars=20
    assert b.build_context(bottleneck_category='memory',round_num=2)==''
    q=b.retrieval_records[-1];assert q['retrieved']==[]
    assert q['_retrieval_stats']['omitted_by_prompt_budget']==1
    assert check_query(q,b.store,run,records,20)['included_source_ids']==[]


def test_summary_delivery_audits_without_inventing_complete_source(tmp_path,monkeypatch):
    import kernel_memory.integration as integration
    from scripts.audit_source_contexts import check_query
    b,records,run=bridge_fixture(tmp_path,monkeypatch)
    i=item();i.pop('source_implementation');i.pop('semantic_adaptation_proposal')
    i['kind']='summary';i['code_evidence']['excerpt']='partial historical change'
    i['experience']['role']='counterexample'
    monkeypatch.setattr(integration,'retrieve_measured',lambda *a,**kw:([copy.deepcopy(i)],{}))
    text=b.build_context(bottleneck_category='memory',round_num=2)
    assert SOURCE not in text
    assert check_query(b.retrieval_records[-1],b.store,run,records,16000)['items'][0]['status']=='partial_change_evidence'


def test_empty_pool_has_zero_exposure_and_replayable_delivery(tmp_path,monkeypatch):
    import kernel_memory.integration as integration
    from scripts.audit_source_contexts import check_query
    b,records,run=bridge_fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(integration,'retrieve_measured',lambda *a,**kw:([],{}))
    assert b.build_context(bottleneck_category='memory',round_num=2)==''
    assert not records and not b.retrieval_records[-1]['retrieved']
    assert check_query(b.retrieval_records[-1],b.store,run,records,16000)['included_source_ids']==[]


def test_optional_hypotheses_do_not_evict_other_complete_source():
    first=item();second=item();second['source_id']='s2';second['source_task_ids']=[2]
    second['source_implementation']=dict(second['source_implementation'],source_record_id='s2',source_task_id=2)
    second['semantic_adaptation_proposal']=dict(second['semantic_adaptation_proposal'],source_id='s2')
    text,_=render([first,second],16000)
    first['distilled_hypotheses']=[{'hypothesis_id':'h1','content':{'claim':'x'*3000}}]
    output,delivery=render([first,second],len(text))
    assert delivery['included_source_ids']==['s1','s2']
    assert delivery['included_hypothesis_ids']==[] and len(output)==len(text)
