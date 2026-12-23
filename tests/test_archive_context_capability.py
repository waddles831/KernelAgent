"""No real HTTP/GPU: four source/none slots and honest failure accounting."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts import archive_context_capability as m
from scripts.audit_archive_context_capability import audit
from scripts import recorded_gpu_preflight as gpu
from scripts.wait_for_idle_gpu import GPUState


@pytest.fixture
def setup(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path);monkeypatch.setattr(m,'ORIGIN',tmp_path/'archive');(tmp_path/'runs').mkdir()
    b=tmp_path/'batch';b.mkdir();states=[];trials=[]
    parent='def kernel_function(A, B):\n    return A\n';source='def kernel_function(A, B):\n    return B\n'
    sid='archive_task1_'+m.text_sha(source)
    for t in (2,3):
        src=b/'inputs'/str(t);src.mkdir(parents=True)
        for name,text in [('parent.py',parent),('source.py',source),('problem.py','class Model: pass\n'),('source_problem.py','class Model: pass\n')]:
            (src/name).write_text(text)
        for mode in ('none','source'):
            ctx=m.archive_context(source,'source problem',sid) if mode=='source' else m.instructions([])
            (src/(mode+'_context.txt')).write_text(ctx)
            m.write(src/(mode+'_messages.json'),[dict(role='system',content='precision'),dict(role='user',content=parent+'\n'+ctx)])
        states.append(dict(task_id=t,inputs=str(src),source_id=sid,source_task=1,source_sha256=m.text_sha(source),
            reference_sha256=m.text_sha(parent),condition_sha256=m.sha(src/'problem.py'),archive_origin=str(tmp_path/'archive'),memory_namespace_id=None))
    for tid,mode in ((2,'none'),(2,'source'),(3,'source'),(3,'none')):
        s=next(s for s in states if s['task_id']==tid)
        trials.append(dict(name=f't{tid}_{mode}',task_id=tid,mode=mode,inputs=s['inputs'],seed=190042+tid,reservation=100000))
    p=dict(states=states,trials=trials,max_calls=4,max_output_tokens=65536,request_timeout_s=600,evaluation_timeout_s=900,
        observed_token_stop=600000,batch_timeout_s=6600,preflight_reserve_s=35,cooldown_s=5,gpu_id=3,max_memory_mib=512,
        prior_shared_hold=None,api_key_env='TEST_ARCHIVE_CAPABILITY_KEY')
    m.write(b/'plan.json',p);m.write(b/'launch_review.json',dict(passed=True))
    monkeypatch.setattr(m,'frozen_review',lambda _:p)
    import scripts.audit_archive_context_capability as auditor
    monkeypatch.setattr(auditor,'frozen_review',lambda _:p)
    monkeypatch.setenv('TEST_ARCHIVE_CAPABILITY_KEY','mock-only')
    monkeypatch.setattr(m.time,'sleep',lambda _:None);monkeypatch.setattr(gpu,'sample',lambda _:GPUState(0,0,()))
    import kernelbench_runner.project_test as contract
    monkeypatch.setattr(contract,'build_kernelagent_test_from_path',lambda *a,**k:'test bytes')
    return b,p,sid


def requests(monkeypatch,sid,mode='normal'):
    calls=[]
    async def fake(plan,messages,folder):
        calls.append(folder.name);assert len(calls)<=4
        cid='call'+str(len(calls));m.write(folder/'transport.json',dict(call_id=cid,http_requests_started=1,sdk_max_retries=0))
        if mode=='transport':raise OSError('mock failure')
        code='def kernel_function(A, B):\n    return A\n'
        if '_source' in folder.name:
            metadata={'memory_decision':{'decision':'reject_all','items':[dict(source_id=sid,decision='reject',reason='Use an independent local proposal for this target.',planned_change='',preconditions_checked=[])]}}
            code+='# MEMORY_DECISION_JSON: '+json.dumps(metadata)+'\n'
        reply='```python\n'+code+'```'
        usage=dict(total_tokens=3,prompt_tokens=1,completion_tokens=2) if mode!='usage' else None
        response=dict(choices=[dict(message=dict(content=reply),finish_reason='stop')],usage=usage)
        obj=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply),finish_reason='stop')],
            usage=SimpleNamespace(model_dump=lambda:usage) if usage else None,model_dump=lambda:response)
        return obj,cid
    monkeypatch.setattr(m,'request',fake);return calls


def processes(monkeypatch,boundary=False):
    calls=[]
    def start(cmd,**kwargs):
        calls.append(cmd);assert len(calls)<=4
        f=Path(cmd[cmd.index('--output')+1]).parent;src=Path(cmd[cmd.index('--parent')+1]).parent
        passed=not(boundary and f.name=='t3_source');data=dict(semantic_passed=passed,checks={})
        for role in ('parent','candidate'):
            log=f/f'measurement_{role}.log';log.write_text('PASS' if passed or role=='parent' else 'FAIL')
            wd=f/f'measurement_{role}_semantic';wd.mkdir()
            code_path=src/'parent.py' if role=='parent' else f/'candidate.py'
            (wd/'kernel.py').write_bytes(code_path.read_bytes());(wd/'contract_test.py').write_text('test bytes')
            data['checks'][role]=dict(passed=passed or role=='parent',log=str(log),sha256=m.sha(log))
        if passed:
            data.update(session_id=str(len(calls)),parent_sha256=m.sha(src/'parent.py'),candidate_sha256=m.sha(f/'candidate.py'),
                condition_sha256=m.sha(src/'problem.py'),seed=int(cmd[cmd.index('--seed')+1]),evaluation_protocol='semantic-v3',precision='fp32_ieee_v2',
                paired_alternating=True,parent_samples_ms=[10.,10.,10.],candidate_samples_ms=[8.,8.,8.])
            m.write(f/'resources.json',dict(source_sha256=m.sha(f/'candidate.py')))
        m.write(f/'measurement.json',data)
        return SimpleNamespace(pid=3000+len(calls),wait=lambda timeout:0 if passed else 1)
    monkeypatch.setattr(m.subprocess,'Popen',start);return calls


def test_four_slots_null_namespace_and_reports(setup,monkeypatch):
    b,p,sid=setup;calls=requests(monkeypatch,sid);jobs=processes(monkeypatch)
    m.run(b);r=audit(b)
    assert calls==['t2_none','t2_source','t3_source','t3_none'] and len(jobs)==4
    assert r['complete'] and r['observed_tokens']==12 and r['memory_namespace_id'] is None and r['archive_only']
    assert [x['adoption_status'] for x in r['rows']]==['not_applicable','reported','reported','not_applicable']
    assert not (b/'memory').exists()


def test_semantic_boundary_no_replacement(setup,monkeypatch):
    b,_,sid=setup;calls=requests(monkeypatch,sid);jobs=processes(monkeypatch,True)
    m.run(b);r=audit(b)
    assert len(calls)==len(jobs)==4 and r['complete']
    boundary=next(x for x in r['rows'] if x['name']=='t3_source')
    assert not boundary['semantic_passed'] and boundary['retained_parent_gain']==1


@pytest.mark.parametrize('failure',['transport','usage'])
def test_request_failure_holds_and_preserves_raw(setup,monkeypatch,failure):
    b,_,sid=setup;calls=requests(monkeypatch,sid,failure);jobs=processes(monkeypatch)
    with pytest.raises(RuntimeError):m.run(b)
    r=audit(b)
    assert len(calls)==1 and jobs==[] and not r['complete'] and r['observed_tokens']==0
    assert r['rows'][0]['billing'] in ('unknown','missing_or_invalid_usage')
    assert (b/'hold.json').exists()


def test_busy_after_reply_preserves_candidate_and_report(setup,monkeypatch):
    b,_,sid=setup;calls=requests(monkeypatch,sid);jobs=processes(monkeypatch)
    samples=[]
    def sample(_):
        samples.append(1);return GPUState(0,0,()) if len(samples)==1 else GPUState(1024,10,(999,))
    monkeypatch.setattr(gpu,'sample',sample)
    with pytest.raises(gpu.PreflightHold):m.run(b)
    r=audit(b)
    assert len(calls)==1 and jobs==[] and r['observed_tokens']==3 and not r['complete']
    assert (b/'cells/t2_none/adoption.json').exists() and (b/'cells/t2_none/candidate.py').exists()


def test_duplicate_launch_does_not_call_model(setup,monkeypatch):
    b,_,sid=setup;calls=requests(monkeypatch,sid);(b/'launch.json').write_text('{}')
    with pytest.raises(RuntimeError,match='Existing launch'):m.run(b)
    assert calls==[]


def test_message_tampering_detected(setup,monkeypatch):
    b,_,sid=setup;requests(monkeypatch,sid);processes(monkeypatch);m.run(b)
    m.write(b/'cells/t2_source/messages.json',[])
    with pytest.raises(AssertionError):audit(b)


def test_archive_delivery_cannot_invent_namespace(setup,monkeypatch):
    b,_,sid=setup;requests(monkeypatch,sid);processes(monkeypatch);m.run(b)
    f=b/'cells/t2_source/delivery.json';d=m.read(f);d['memory_namespace_id']='fake';m.write(f,d)
    with pytest.raises(AssertionError):audit(b)


def test_initial_busy_spends_no_model_request(setup,monkeypatch):
    b,_,sid=setup;calls=requests(monkeypatch,sid);jobs=processes(monkeypatch)
    monkeypatch.setattr(gpu,'sample',lambda _:GPUState(0,90,(999,)))
    with pytest.raises(gpu.PreflightHold):m.run(b)
    r=audit(b)
    assert calls==jobs==[] and r['logical_requests_started']==0 and not r['complete']


def test_transport_counter_tampering_detected(setup,monkeypatch):
    b,_,sid=setup;requests(monkeypatch,sid);processes(monkeypatch);m.run(b)
    f=b/'cells/t2_none/transport.json';d=m.read(f);d['http_requests_started']=2;m.write(f,d)
    with pytest.raises(AssertionError):audit(b)
