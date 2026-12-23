import json
from types import SimpleNamespace
import pytest
from kernel_memory.semantic_selection import packet_for, prompt_for
from scripts.supervise_semantic_validation import write
from scripts import selector_feedback_probe as probe


def setup(tmp_path,monkeypatch):
    monkeypatch.setattr(probe,'BATCH',tmp_path/'batch')
    root=tmp_path/'root';(root/'runs').mkdir(parents=True)
    monkeypatch.setattr(probe,'ROOT',root)
    b=probe.BATCH;b.mkdir()
    for mode in ('on','off'):
        p=b/'inputs'/mode;p.mkdir(parents=True)
        packet=packet_for([{'source_id':'s','source_task_ids':[1],'memory_namespace_id':'own'}],
            {'task_id':59},namespace_id='own',task_id=59,protocol='semantic-applicability-v4')
        write(p/'packet.json',packet);(p/'prompt.txt').write_text(prompt_for(packet))
    (b/'PREREG.txt').write_text('preregistered')
    plan={'trials':[{'name':f'{i}_{mode}','mode':mode} for i,mode in enumerate(('off','on','on','off'))],
          'max_calls':4,'artifacts':{},'runtime':{},'prereg_sha256':probe.sha(b/'PREREG.txt'),
          'observed_token_stop':600000,'max_output_tokens':8192}
    write(b/'plan.json',plan);write(b/'review.json',{'passed':True,'plan_sha256':probe.sha(b/'plan.json')})
    return b


def test_exact_four_draws_retain_invalid_no_replacement_and_duplicate_refused(tmp_path,monkeypatch):
    b=setup(tmp_path,monkeypatch);calls=[]
    async def request(*args):
        calls.append(1)
        return SimpleNamespace(model_dump=lambda:{'saved':True},usage=SimpleNamespace(model_dump=lambda:{'total_tokens':100}),
            choices=[SimpleNamespace(message=SimpleNamespace(content='invalid json'),finish_reason='length')]),'call'
    monkeypatch.setattr(probe,'request',request);probe.run()
    assert len(calls)==4 and len(json.loads((b/'results.json').read_text()))==4
    assert all(r['status']=='invalid' for r in json.loads((b/'results.json').read_text()))
    with pytest.raises(RuntimeError,match='Existing launch'):probe.run()
    assert len(calls)==4


def test_transport_failure_stops_without_retry(tmp_path,monkeypatch):
    b=setup(tmp_path,monkeypatch);calls=[]
    async def request(*args):
        calls.append(1);raise TimeoutError()
    monkeypatch.setattr(probe,'request',request)
    with pytest.raises(RuntimeError,match='Probe stopped'):probe.run()
    phase=json.loads((b/'phase.json').read_text())
    assert len(calls)==1 and phase['phase']=='requires_inspection' and phase['retry'] is False
