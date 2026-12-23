import json
from types import SimpleNamespace
import pytest
from scripts import selector_v5_reasoning_probe as probe
from scripts.supervise_semantic_validation import write
from kernel_memory.semantic_selection import packet_for,prompt_for


def fixture(tmp_path,monkeypatch):
    root=tmp_path/'root';(root/'runs').mkdir(parents=True);b=root/'batch';b.mkdir()
    monkeypatch.setattr(probe,'ROOT',root);monkeypatch.setattr(probe,'B',b)
    src=b/'inputs';src.mkdir()
    packet=packet_for([{'source_id':'s','source_task_ids':[54],'memory_namespace_id':'own'}],{'task_id':59},namespace_id='own',task_id=59,protocol='semantic-applicability-v5')
    write(src/'packet.json',packet);(src/'prompt.txt').write_text(prompt_for(packet));(b/'PREREG.txt').write_text('fixed')
    plan={'trials':[{'name':name,'input_dir':str(src)} for name in ('r02','r03')],'inputs':{},'runtime':{},'max_calls':2,'observed_token_stop':300000,'max_output_tokens':16384,'prereg_sha256':probe.sha(b/'PREREG.txt')}
    write(b/'plan.json',plan);write(b/'launch_review.json',{'passed':True,'plan_sha256':probe.sha(b/'plan.json')});return b


def test_exact_two_invalid_draws_preserved_and_duplicate_launch_refused(tmp_path,monkeypatch):
    b=fixture(tmp_path,monkeypatch);calls=[]
    async def request(*a):
        calls.append(1)
        return SimpleNamespace(model_dump=lambda:{},usage=SimpleNamespace(model_dump=lambda:{'total_tokens':1}),
            choices=[SimpleNamespace(message=SimpleNamespace(content='invalid'),finish_reason='length')]),str(len(calls))
    monkeypatch.setattr(probe,'request',request);probe.run()
    rows=json.loads((b/'results.json').read_text());assert len(calls)==len(rows)==2 and all(r['status']=='invalid' for r in rows)
    with pytest.raises(RuntimeError,match='Existing launch'):probe.run()
    assert len(calls)==2


def test_first_transport_exception_stops_without_replacement(tmp_path,monkeypatch):
    b=fixture(tmp_path,monkeypatch);calls=[]
    async def request(*a):calls.append(1);raise TimeoutError()
    monkeypatch.setattr(probe,'request',request)
    with pytest.raises(TimeoutError):probe.run()
    p=json.loads((b/'phase.json').read_text());assert len(calls)==1 and p['phase']=='requires_inspection' and p['retry'] is False
