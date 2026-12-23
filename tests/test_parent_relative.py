import copy
import json
import pytest
from kernel_memory.parent_relative import VERSION,parent_for,validate,identity,dispositions
from kernel_memory.semantic_selection import packet_for,validate as selection_validate,select
from kernel_memory.adoption import report

SOURCE='def f(x):\n    return x + 1\n'

def evidence(source=SOURCE):
    parent=parent_for(source,'own',2)
    return {k:v for k,v in parent.items() if k!='lines'} | {'retained':[], 'changes':[]}

def change():
    return dict(parent_sha256=parent_for(SOURCE,'own',2)['sha256'],start_line=2,end_line=2,
                quote='    return x + 1\n',replacement='    return x + 2\n',reason='Change arithmetic for target')

def packet(source=SOURCE):
    target=dict(task_id=2,candidate_source=source,parent_relative_evidence=parent_for(source,'own',2),shape=[64])
    return packet_for([dict(source_id='s1',source_task_ids=[1],memory_namespace_id='own')],target,namespace_id='own',task_id=2,protocol='semantic-applicability-v5')

def reply(p):
    e=evidence(p['target']['candidate_source'])
    if e['status']=='current_parent':e['changes']=[change()]
    return {'decisions':[dict(candidate_id='C000',decision='adapt',reason='Test change',planned_change='Change arithmetic',
        checks=[dict(fact_id=next(f['fact_id'] for f in p['target_fact_catalog'] if f['path']=='/shape/0'),interpretation='Target extent')],
        unresolved_preconditions=[],empirical_unknowns=['benefit'],parent_relative_evidence=e)]}

@pytest.mark.parametrize('mutation',['hash','foreign','task','quote','span','bool','noop','comment','missing','retained_only'])
def test_bad_evidence(mutation):
    p=packet();r=reply(p);e=r['decisions'][0]['parent_relative_evidence'];c=e['changes'][0]
    if mutation=='hash':e['sha256']='old'
    if mutation=='foreign':e['namespace_id']='foreign'
    if mutation=='task':e['task_id']=3
    if mutation=='quote':c['quote']='invented'
    if mutation=='span':c['end_line']=99
    if mutation=='bool':c['start_line']=True
    if mutation=='noop':c['replacement']=c['quote']
    if mutation=='comment':c['replacement']='    return x+1 # pretend change\n'
    if mutation=='missing':r['decisions'][0].pop('parent_relative_evidence')
    if mutation=='retained_only':e['retained']=e['changes'];e['changes']=[]
    with pytest.raises(ValueError):selection_validate(json.dumps(r),p)

def test_retained_and_real_change_and_generation():
    p=packet();r=reply(p);e=r['decisions'][0]['parent_relative_evidence']
    e['retained']=[dict(parent_sha256=e['sha256'],start_line=1,end_line=1,quote='def f(x):\n')]
    assert selection_validate(json.dumps(r),p)[0]['parent_relative_evidence']==e
    p=packet('');r=reply(p)
    assert selection_validate(json.dumps(r),p)[0]['parent_relative_evidence']['status']=='no_parent'
    r['decisions'][0]['parent_relative_evidence']['changes']=[change()]
    with pytest.raises(ValueError):selection_validate(json.dumps(r),p)


def test_selection_example_includes_required_parent_evidence():
    from kernel_memory.semantic_selection import prompt_for
    p=packet()
    prompt=prompt_for(p)
    example=json.loads(prompt.split('Shape: ',1)[1].split('\nDATA:\n',1)[0])
    evidence=example['decisions'][0]['parent_relative_evidence']
    assert evidence['sha256']==p['target']['parent_relative_evidence']['sha256']
    assert {'parent_sha256','start_line','end_line','quote','replacement','reason'}<=set(evidence['changes'][0])
    assert 'smallest meaningful changed span' in prompt


@pytest.mark.parametrize('source,start,end,replacement',[
    ('def f(x):\n    if x:\n        x += 1\n    return x\n',3,4,
     '        x += 2\n    return x\n'),
    ('def f(x):\n    return sum(\n        [x, 1]\n    )\n',3,3,
     '        [x, 2]\n'),
    ('def f():\n    return """first\nsecond\nlast"""\n',3,3,
     'changed\n'),
])
def test_parent_spans_use_complete_lexical_context(source,start,end,replacement):
    p=parent_for(source,'own',2)
    a=dict(parent_sha256=p['sha256'],start_line=start,end_line=end,
           quote=''.join(p['lines'][start-1:end]),replacement=replacement,reason='Real change')
    e={k:v for k,v in p.items() if k!='lines'} | {'retained':[a], 'changes':[a]}
    validate(e,p,'adapt')
    a['replacement']=a['quote']
    with pytest.raises(ValueError,match='Textual no-op'):validate(e,p,'adapt')
    a['quote']='invented\n'
    with pytest.raises(ValueError,match='quotation'):validate(e,p,'adapt')


def test_fragment_fix_keeps_comments_and_malformed_replacement_rejected():
    p=parent_for('def f(x):\n    # comment\n    return (x + 1)\n','own',2)
    e={k:v for k,v in p.items() if k!='lines'} | {'retained':[], 'changes':[]}
    a=dict(parent_sha256=p['sha256'],start_line=2,end_line=2,quote=p['lines'][1])
    e['retained']=[a]
    with pytest.raises(ValueError,match='quotation'):validate(e,p,'reject')
    e['retained']=[]
    a.update(start_line=3,end_line=3,quote=p['lines'][2],replacement='    return (x + 2\n',reason='bad')
    e['changes']=[a]
    with pytest.raises(ValueError,match='Malformed code'):validate(e,p,'adapt')

def test_invalid_is_retained_not_retried(tmp_path):
    p=packet();r=reply(p);r['decisions'][0]['parent_relative_evidence']['changes']=[];calls=[]
    for _ in range(2):
        chosen,result=select(p,lambda prompt:(calls.append(prompt) or json.dumps(r),{}),tmp_path/'q')
        assert chosen==[] and result['status']=='invalid_response'
    assert len(calls)==1

def delivered():
    p=packet();proposal=selection_validate(json.dumps(reply(p)),p)[0]
    return dict(retrieval_id='q',task_id=2,memory_namespace_id='own',retrieved=[dict(source_id='s1',semantic_adaptation_proposal=proposal)],query={'phase':'optimization'})

@pytest.mark.parametrize('disposition',['accept','amend','reject'])
def test_generator_dispositions(disposition):
    delivery=delivered();proposal=delivery['retrieved'][0]['semantic_adaptation_proposal']
    d=dict(protocol=VERSION,proposal_sha256=identity(proposal),disposition=disposition,reason='Measured target warrants choice',amendment='Use a different tile' if disposition=='amend' else '')
    row=dict(source_id='s1',decision='reject' if disposition=='reject' else 'adapt',reason='Target structure',planned_change='Change arithmetic',preconditions_checked=['shape'],proposal_disposition=d)
    decision=dict(decision='reject_all' if disposition=='reject' else 'adapt',items=[row])
    text='# MEMORY_DECISION_JSON: '+json.dumps(dict(memory_decision=decision))
    value=report(text,delivery,parent_source=SOURCE)
    assert value['status']=='reported' and value['decision']['items'][0]['proposal_disposition']==d
    assert report(text,delivery,parent_source=SOURCE+'\n')['status']=='invalid'
    row['proposal_disposition']['proposal_sha256']='foreign'
    text='# MEMORY_DECISION_JSON: '+json.dumps(dict(memory_decision=decision))
    assert report(text,delivery,parent_source=SOURCE)['status']=='invalid'

def test_malformed_report_never_crashes():
    for decision in [None,[],{'items':None},{'items':['bad']}]:
        assert dispositions(decision,delivered()['retrieved'])

def test_bridge_prefix_payload_and_audit(tmp_path,monkeypatch):
    from test_complete_source_context import bridge_fixture
    from scripts.audit_source_contexts import check_query
    import kernel_memory.semantic_selection as selection
    b,records,run=bridge_fixture(tmp_path,monkeypatch)
    b.config.extra['proposal_evidence_protocol']=VERSION
    def fake(packet,provider,path,max_items):
        assert packet['target']['parent_relative_evidence']==parent_for(SOURCE,'own',2)
        # Shape only supplies the fact citation for this controlled stub.
        fact=packet['target_fact_catalog'][0]['fact_id']
        r=reply(globals()['packet']());r['decisions'][0]['checks'][0]['fact_id']=fact
        decisions=selection_validate(json.dumps(r),packet)
        path.mkdir(parents=True);(path/'input.json').write_text(json.dumps(packet))
        from kernel_memory.distillation import digest
        result=dict(status='decisions_proposed',decisions=decisions,input_sha256=digest(packet))
        records[str(path.resolve())]=(result,decisions)
        return ['s1'],result
    monkeypatch.setattr(selection,'select',fake)
    context=b.build_context(bottleneck_category='memory',round_num=1,candidate_source=SOURCE)
    assert 'PARENT-RELATIVE PROPOSAL HASHES' in context and 'retained' in context
    assert check_query(b.retrieval_records[-1],b.store,run,records,16000)['included_source_ids']==['s1']
    altered=copy.deepcopy(b.retrieval_records[-1])
    altered['retrieved'][0]['semantic_adaptation_proposal']['planned_change']='Invented'
    with pytest.raises(ValueError):check_query(altered,b.store,run,records,16000)
    from kernelbench_runner.config import RunnerConfig
    from kernelbench_runner.runner import _child_memory_payload
    from kernel_memory.integration import make_memory_config
    from utils.protocol_contract import prefix_identity
    c=RunnerConfig(memory_protocol='quality-v5',memory_mode='continual',memory_namespace_id='own',evaluation_protocol='semantic-v3',invocation_protocol='explicit-state-v1',llm_policy='phase-v2',memory_semantic_selection_protocol='semantic-applicability-v5',memory_source_context_protocol='complete-selected-v1',memory_prompt_budget_chars=16000,fair_comparison=True,response_cache_dir='/tmp/unused')
    before=prefix_identity(c);c.memory_proposal_evidence_protocol=VERSION;c.validate()
    assert prefix_identity(c)!=before
    m=c.memory_config();m.store_dir='/tmp/unused/memory'
    assert make_memory_config(_child_memory_payload(m)).extra['proposal_evidence_protocol']==VERSION
    c.memory_source_context_protocol='off'
    with pytest.raises(ValueError):c.validate()


@pytest.mark.parametrize('mutation',['remove_protocol','changed_parent','changed_hash','foreign_namespace'])
def test_packet_binding_cannot_be_downgraded(mutation):
    from kernel_memory.semantic_selection import prompt_for
    p=packet()
    if mutation=='remove_protocol':p.pop('proposal_evidence_protocol')
    if mutation=='changed_parent':p['target']['candidate_source']+='\n'
    if mutation=='changed_hash':p['target']['parent_relative_evidence']['sha256']='old'
    if mutation=='foreign_namespace':p['memory_namespace_id']='foreign'
    with pytest.raises(ValueError):prompt_for(p)
    with pytest.raises(ValueError):selection_validate(json.dumps(reply(packet())),p)


def test_budget_no_call_and_missing_report(tmp_path):
    source=SOURCE+'# huge parent\n'*12000
    p=packet(source)
    assert not p['candidates'] and p['packet_status']=='target_exceeds_budget'
    def forbidden(_):raise AssertionError('No call permitted')
    for _ in range(2):
        chosen,result=select(p,forbidden,tmp_path/'empty')
        assert not chosen and result['actual_api_calls']==0
    value=report('def f(x): return x',delivered(),parent_source=SOURCE)
    assert value['status']=='invalid' and 'no_structured_decision' in value['errors']


def test_runtime_allocates_namespace_after_config_validation():
    from kernelbench_runner.config import RunnerConfig
    c=RunnerConfig(memory_protocol='quality-v5',memory_mode='continual',evaluation_protocol='semantic-v3',
        invocation_protocol='explicit-state-v1',llm_policy='phase-v2',memory_semantic_selection_protocol='semantic-applicability-v5',
        memory_source_context_protocol='complete-selected-v1',memory_proposal_evidence_protocol=VERSION,
        memory_prompt_budget_chars=16000,fair_comparison=True,response_cache_dir='/tmp/unused')
    c.validate()
