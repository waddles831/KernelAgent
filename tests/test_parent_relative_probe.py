import copy
import json
from types import SimpleNamespace
import pytest
import scripts.parent_relative_behavior_probe as probe
from kernel_memory.semantic_selection import packet_for
from test_parent_relative import packet, reply, SOURCE
from test_complete_source_context import item


def inputs(path):
    path.mkdir(parents=True)
    i=item();i.pop('semantic_adaptation_proposal')
    p=packet();p=packet_for([i],p['target'],namespace_id='own',task_id=2,protocol=p['version'])
    probe.write(path/'selector_packet.json',p)
    probe.write(path/'items.json',[i])
    (path/'selector_prompt.txt').write_text(probe.prompt_for(p))
    (path/'common_prompt.txt').write_text('Frozen parent/history\n'+probe.MARKER+'\nreturn complete kernel')
    (path/'parent.py').write_text(SOURCE)
    return p


def test_strict_selection_and_complete_plan_render(tmp_path):
    p=inputs(tmp_path/'i');r=reply(p)
    messages,items,context,delivery,result=probe.generator_input(tmp_path/'i',json.dumps(r))
    assert result['status']=='decisions_proposed' and result['selected_ids']==['s1']
    assert delivery['included_source_ids']==['s1'] and items[0]['source_implementation']['source'] in context
    assert 'PARENT-RELATIVE PROPOSAL HASHES' in context and context in messages[1]['content']
    assert probe.MARKER not in messages[1]['content']


@pytest.mark.parametrize('value',['not JSON','{}','extra_id','no_change'])
def test_invalid_selector_produces_no_current_context(tmp_path,value):
    p=inputs(tmp_path/'i')
    if value in ('extra_id','no_change'):
        r=reply(p)
        if value=='extra_id':r['decisions'][0]['candidate_id']='C999'
        else:r['decisions'][0]['parent_relative_evidence']['changes']=[]
        value=json.dumps(r)
    messages,items,context,delivery,result=probe.generator_input(tmp_path/'i',value,'length')
    assert result['status']=='invalid_response' and not result['decisions']
    assert not items and context=='' and not delivery['included_source_ids']
    assert 'PARENT-RELATIVE PROPOSAL HASHES' not in messages[1]['content']
    assert result['selector_finish_reason']=='length'


def test_reject_all_is_valid_and_does_not_force_adaptation(tmp_path):
    p=inputs(tmp_path/'i');r=reply(p);row=r['decisions'][0]
    row['decision']='reject';row['parent_relative_evidence']['changes']=[]
    assert probe.generator_input(tmp_path/'i',json.dumps(r))[4]['status']=='decisions_proposed'
    assert probe.generator_input(tmp_path/'i',json.dumps(r))[1]==[]


@pytest.mark.parametrize('usage',[None,{}, {'total_tokens':True},{'total_tokens':0},{'total_tokens':-1},{'total_tokens':'123'}])
def test_unknown_usage_holds(usage):
    with pytest.raises(RuntimeError):probe.check_usage(usage)


def test_deadline_reserves_full_next_stage(monkeypatch):
    monkeypatch.setattr(probe.time,'monotonic',lambda:100)
    probe.check_deadline(400,300)
    with pytest.raises(RuntimeError):probe.check_deadline(399,300)


def batch(tmp_path,monkeypatch):
    b=tmp_path/'batch';b.mkdir();states=[];slots=[]
    for index in (1,2):
        folder=b/'inputs'/f'r{index:02d}';inputs(folder)
        states.append(dict(name=f'r{index:02d}',inputs=str(folder),namespace_id='own',parent_sha256=probe.text_sha(SOURCE)))
        for stage in ('selector','generator'):
            slots.append(dict(ordinal=len(slots)+1,state=f'r{index:02d}',stage=stage,max_output_tokens=32768 if stage=='selector' else 65536,request_timeout_s=300 if stage=='selector' else 600))
    (b/'PREREG.md').write_text('Synthetic no-call fixture')
    plan=dict(prereg_sha256=probe.sha(b/'PREREG.md'),max_calls=4,slots=slots,states=states,
        worst_case_token_reservation=500000,observed_token_stop=600000,inputs={},runtime={},
        prior_shared_hold=None,api_key_env='PROBE_TEST_KEY',batch_timeout_s=3900,
        model='fake',endpoint='fake',evaluation_timeout_s=900,gpu_id=3)
    probe.write(b/'plan.json',plan);probe.write(b/'launch_review.json',probe.review_frozen(b))
    monkeypatch.setattr(probe,'BATCH',b);monkeypatch.setattr(probe,'GLOBAL_LOCK',tmp_path/'global.lock')
    monkeypatch.setenv('PROBE_TEST_KEY','dummy-not-a-credential')
    return b


def response(text,usage=True):
    return SimpleNamespace(model_dump=lambda:{'usage':{'total_tokens':10} if usage else None,'choices':[{'message':{'content':text},'finish_reason':'stop'}]},
        usage=SimpleNamespace(model_dump=lambda:{'total_tokens':10}) if usage else None,
        choices=[SimpleNamespace(message=SimpleNamespace(content=text),finish_reason='stop')])


def test_fixed_four_slots_invalid_replies_and_no_relaunch(tmp_path,monkeypatch):
    b=batch(tmp_path,monkeypatch);calls=[]
    async def fake(plan,messages,folder):
        calls.append((plan['stage'],messages))
        assert plan['max_calls']==4
        probe.write(folder/'transport.json',dict(http_requests_started=1,sdk_max_retries=0,call_id='fake-id'))
        return response('not a JSON reply' if plan['stage']=='selector' else 'No code.'),'fake-id'
    monkeypatch.setattr(probe,'request',fake)
    probe.run()
    assert [s for s,_ in calls]==['selector','generator']*2
    phase=probe.read(b/'phase.json')
    assert phase['calls_started']==4 and phase['observed_tokens']==40
    for state in ('r01','r02'):
        result=probe.read(b/'cells'/state/'result.json')
        assert result['status']=='no_candidate' and result['selector']['status']=='invalid_response'
        assert result['adoption']['status']=='not_generated'
    with pytest.raises(RuntimeError,match='Existing launch'):probe.run()
    assert len(calls)==4
    audit=probe.audit_results(b)
    assert audit['mechanical_checks_passed'] and audit['calls_started']==4
    assert audit['manual_novelty_fidelity_gate']=='pending_not_claimed'


@pytest.mark.parametrize('failure',['transport','missing_usage'])
def test_first_failure_preserves_slot_and_holds_without_replacement(tmp_path,monkeypatch,failure):
    b=batch(tmp_path,monkeypatch);calls=[]
    async def fake(plan,messages,folder):
        calls.append(1)
        if failure=='transport':raise TimeoutError('synthetic')
        return response('raw reply preserved',usage=False),'fake-id'
    monkeypatch.setattr(probe,'request',fake)
    with pytest.raises(RuntimeError):probe.run()
    assert len(calls)==1 and probe.read(b/'campaign_hold.json')['automatic_restart'] is False
    assert probe.read(b/'phase.json')['calls_started']==1
    if failure=='missing_usage':assert (b/'cells/r01/selector/reply.txt').read_text()=='raw reply preserved'
    with pytest.raises(RuntimeError):probe.run()
    assert len(calls)==1


def test_frozen_review_rejects_bad_slot_count_and_parent(tmp_path,monkeypatch):
    b=batch(tmp_path,monkeypatch);original=probe.read(b/'plan.json')
    for mutation in ('slots','parent'):
        plan=copy.deepcopy(original)
        if mutation=='slots':plan['slots'].pop()
        else:plan['states'][0]['parent_sha256']='stale'
        probe.write(b/'plan.json',plan)
        with pytest.raises(ValueError):probe.review_frozen(b)


@pytest.mark.parametrize('mutation',['raw_reply','messages','transport'])
def test_output_auditor_detects_tampering_without_calls(tmp_path,monkeypatch,mutation):
    b=batch(tmp_path,monkeypatch);calls=[]
    async def fake(plan,messages,folder):
        calls.append(1)
        probe.write(folder/'transport.json',dict(http_requests_started=1,sdk_max_retries=0,call_id='fake-id'))
        return response('not JSON' if plan['stage']=='selector' else 'No code.'),'fake-id'
    monkeypatch.setattr(probe,'request',fake);probe.run()
    cell=b/'cells/r01'
    if mutation=='raw_reply':(cell/'selector/reply.txt').write_text('changed invalid JSON')
    if mutation=='messages':probe.write(cell/'generator/messages.json',[])
    if mutation=='transport':probe.write(cell/'selector/transport.json',dict(http_requests_started=2,sdk_max_retries=0,call_id='fake-id'))
    assert not probe.audit_results(b)['mechanical_checks_passed']
    assert len(calls)==4
