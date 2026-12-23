import copy
import hashlib
import json
import logging
from types import SimpleNamespace

from kernel_memory.local_feedback import feedback_for
from kernel_memory.semantic_selection import packet_for, prompt_for


def attempt():
    s='def kernel_function(x):\n    for k in range(27):\n        x = x + k\n    return x\n'
    return {'round_num':1,'worker_id':0,'candidate_source':s,'parent_source':'parent',
            'time_before_ms':10.,'time_after_ms':100.,'passed_verification':True,
            'memory_decision':{'status':'missing','decision':None,'exposure':{
                'task_id':59,'memory_namespace_id':'own','retrieval_id':'r1',
                'delivered_source_ids':['case54']}},
            'compiler_resources':{'source_sha256':hashlib.sha256(s.encode()).hexdigest(),
                'launches':[{'registers_per_thread':32,'local_memory_bytes_per_thread':4520}]}}


def test_keeps_measured_regression_missing_report_and_bound_resources_without_mutation():
    a=attempt(); original=copy.deepcopy(a)
    r=feedback_for([a],task_id=59,namespace_id='own')['records'][0]
    assert a==original and r['after_ms']==100 and r['declaration_status']=='missing'
    assert r['candidate_compiler_launches'][0]['local_memory_bytes_per_thread']==4520
    a['compiler_resources']['source_sha256']='foreign'
    assert not feedback_for([a],task_id=59,namespace_id='own')['records'][0]['candidate_compiler_launches']


def test_foreign_task_namespace_and_empty_exposure_are_excluded():
    a=attempt()
    for key,value in [('task_id',60),('memory_namespace_id','other'),('delivered_source_ids',[])]:
        b=copy.deepcopy(a);b['memory_decision']['exposure'][key]=value
        assert not feedback_for([b],task_id=59,namespace_id='own')['records']


def test_bounded_recent_history_keeps_successes_and_unknown_timings():
    aa=[attempt() for _ in range(6)]
    for i,a in enumerate(aa):a['round_num']=i
    aa[-1]['time_after_ms']=float('inf');aa[-2]['time_after_ms']=1.
    r=feedback_for(aa,task_id=59,namespace_id='own')
    assert [a['round'] for a in r['records']]==[3,4,5]
    assert r['records'][-1]['after_ms'] is None and r['records'][-2]['after_ms']==1
    assert r['omitted_count']==3
    aa[-1]['memory_decision']['decision']={'reason':'x'*20000}
    r=feedback_for(aa,task_id=59,namespace_id='own')
    assert len(json.dumps(r,allow_nan=False))<=12000 and r['omitted_count']>3


def test_v4_budget_fact_catalog_and_old_prompt_identity():
    items=[{'source_id':'case54','source_task_ids':[54],'memory_namespace_id':'own'}]
    target={'task_id':59,'local_adaptation_feedback':feedback_for([attempt()],task_id=59,namespace_id='own')}
    p=packet_for(items,target,namespace_id='own',task_id=59,protocol='semantic-applicability-v4')
    assert len(prompt_for(p))<=120000
    assert any(x['path'].endswith('/after_ms') and x['value']==100 for x in p['target_fact_catalog'])
    old=packet_for(items,{'task_id':59},namespace_id='own',task_id=59)
    assert 'reconsider prior target adaptations' not in prompt_for(old)
    huge=packet_for(items,{'task_id':59,'payload':'x'*130000},namespace_id='own',task_id=59,protocol='semantic-applicability-v4')
    assert not huge['candidates'] and huge['packet_status']=='target_exceeds_budget'


def test_bridge_delivers_prior_history_to_new_selector_only(tmp_path,monkeypatch):
    import kernel_memory.integration as integration
    import kernel_memory.semantic_selection as selection
    import kernel_memory.online_distillation as distillation
    from kernel_memory.store import MemoryConfig
    source=tmp_path/'problem.py';source.write_text('class Model: pass\n')
    b=integration.MemoryBridge.__new__(integration.MemoryBridge)
    b.config=MemoryConfig(protocol='quality-v5',mode='continual',namespace_id='own',
        extra={'semantic_selection_protocol':'semantic-applicability-v4'})
    b.enabled=True;b.store=SimpleNamespace(directory=tmp_path/'memory')
    b.task_features={'source_path':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    b.task_id=59;b.phase='optimization';b.compatibility={};b.memory_version='v';b.snapshot_label=None
    b.run_id='run';b.static_rag_enabled=False;b.retrieval_records=[];b.logger=logging.getLogger('test')
    b.semantic_options={'semantic_model':'fake','semantic_api_key_env':'unused','semantic_api_base_url':None}
    monkeypatch.setattr(integration,'retrieve_measured',lambda *a,**kw:([{'source_id':'case54','source_task_ids':[54],'memory_namespace_id':'own'}],{}))
    monkeypatch.setattr(integration,'build_experience_context',lambda *a,**kw:'')
    monkeypatch.setattr(distillation,'provider_call',lambda **kw:None)
    original_select=selection.select
    seen=[]
    def select(p,*a,**kw):
        seen.append(p);return [],{'status':'decisions_proposed','decisions':[],'input_sha256':'x'}
    monkeypatch.setattr(selection,'select',select)
    b.build_context(bottleneck_category='memory',round_num=2,local_attempts=[attempt()])
    assert seen[-1]['target']['local_adaptation_feedback']['records'][0]['after_ms']==100
    assert 'excluded_unbound_count' not in seen[-1]['target']['local_adaptation_feedback']
    # Restore the real selector to prove saved decisions avoid provider calls.
    monkeypatch.setattr(selection,'select',original_select)
    calls=[]
    def respond(prompt):
        calls.append(prompt)
        return json.dumps({'decisions':[{'source_id':'case54','decision':'reject',
            'reason':'no demonstrated prerequisite','planned_change':'','checks':[],
            'unresolved_preconditions':['unknown target geometry'],'empirical_unknowns':[]}]}),{}
    monkeypatch.setattr(distillation,'provider_call',lambda **kw:respond)
    b.build_context(bottleneck_category='memory',round_num=10,local_attempts=[])
    first=b.retrieval_records[-1]['_retrieval_stats']['semantic_selection']['artifact']
    unbound=attempt();unbound['memory_decision']['exposure']['memory_namespace_id']='foreign'
    b.build_context(bottleneck_category='memory',round_num=11,local_attempts=[unbound])
    second=b.retrieval_records[-1]['_retrieval_stats']['semantic_selection']['artifact']
    assert first==second and len(calls)==1
    assert b.retrieval_records[-1]['_retrieval_stats']['local_feedback_telemetry']['excluded_unbound_count']==1
    b.build_context(bottleneck_category='memory',round_num=12,local_attempts=[attempt()])
    assert len(calls)==2  # new bound measured feedback must not reuse the decision
    monkeypatch.setattr(selection,'select',select)
    b.config.extra['semantic_selection_protocol']='semantic-applicability-v3'
    b.build_context(bottleneck_category='memory',round_num=2,local_attempts=[attempt()])
    assert 'local_adaptation_feedback' not in seen[-1]['target']


def test_v4_budget_no_call_and_replay(tmp_path):
    from kernel_memory.semantic_selection import select
    p=packet_for([],{'task_id':59},namespace_id='own',task_id=59,
                 protocol='semantic-applicability-v4')
    def forbidden(_):
        raise AssertionError('empty selection cannot call model')
    first=select(p,forbidden,tmp_path/'query')
    assert first[1]['actual_api_calls']==0
    assert select(p,forbidden,tmp_path/'query')==first
