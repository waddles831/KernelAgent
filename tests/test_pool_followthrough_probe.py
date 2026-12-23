import json
from types import SimpleNamespace
import pytest
from scripts import pool_followthrough_probe as probe
from scripts.supervise_semantic_validation import write
from kernel_memory.semantic_selection import packet_for


def prepare_fixture(tmp_path,monkeypatch):
    root=tmp_path/'root';(root/'runs').mkdir(parents=True)
    b=root/'batch';b.mkdir();monkeypatch.setattr(probe,'ROOT',root);monkeypatch.setattr(probe,'B',b)
    source=b/'inputs';source.mkdir()
    (source/'common_prompt.txt').write_text(probe.MARKER)
    (source/'parent.py').write_text('def kernel_function(x): return x\n')
    write(source/'render_config.json',{'memory_version':'v','namespace_id':'own','compatibility':{},'prompt_budget_chars':16000})
    packet=packet_for([{'source_id':'s','source_task_ids':[54],'memory_namespace_id':'own'}],{'task_id':59},namespace_id='own',task_id=59,protocol='semantic-applicability-v4')
    for mode in ('legacy','contrast'):
        write(source/(mode+'_packet.json'),packet);write(source/(mode+'_items.json'),[])
    trials=[{'name':f'{i}_{mode}','mode':mode,'inputs':str(source),'evaluation_seed':1} for i,mode in enumerate(('legacy','contrast')*3)]
    (b/'PREREG.txt').write_text('fixed')
    plan={'inputs':{},'runtime':{},'trials':trials,'max_calls':12,'observed_token_stop':1500000,
       'selector_output_tokens':16384,'selector_timeout_s':180,'code_output_tokens':65536,'code_timeout_s':600,
       'prereg_sha256':probe.sha(b/'PREREG.txt')}
    write(b/'plan.json',plan);write(b/'launch_review.json',{'passed':True,'plan_sha256':probe.sha(b/'plan.json')})
    return b


def test_invalid_selection_still_runs_planned_code_draw_no_replacement(tmp_path,monkeypatch):
    b=prepare_fixture(tmp_path,monkeypatch);calls=[]
    async def request(plan,messages,folder):
        calls.append(plan['max_output_tokens'])
        return SimpleNamespace(model_dump=lambda:{},usage=SimpleNamespace(model_dump=lambda:{'total_tokens':1}),
            choices=[SimpleNamespace(message=SimpleNamespace(content='unusable'),finish_reason='length')]),str(len(calls))
    monkeypatch.setattr(probe,'request',request);probe.run()
    p=json.loads((b/'progress.json').read_text())
    assert calls==[16384,65536]*6 and p['completed']==6
    assert all(r['selector_status']=='invalid_response' and r['status']=='no_candidate' for r in p['results'])
    with pytest.raises(RuntimeError,match='Existing launch'):probe.run()
    assert len(calls)==12


def test_first_transport_error_holds_entire_probe_without_code_request(tmp_path,monkeypatch):
    b=prepare_fixture(tmp_path,monkeypatch);calls=[]
    async def request(*a):calls.append(1);raise TimeoutError()
    monkeypatch.setattr(probe,'request',request)
    with pytest.raises(TimeoutError):probe.run()
    p=json.loads((b/'phase.json').read_text())
    assert len(calls)==1 and p['phase']=='requires_inspection' and p['retry'] is False
