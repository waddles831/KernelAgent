import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.test_deepseek_completions import provider
from utils.providers import phase_policy


def configure(monkeypatch):
    monkeypatch.setenv('KERNELAGENT_LLM_POLICY', 'phase-v1')
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')


def test_short_reflexion_does_not_spend_budget_on_reasoning(monkeypatch):
    configure(monkeypatch)
    p=provider('https://api.deepseek.com')
    params=p._build_api_params('deepseek-flash', [], max_tokens=2048, phase='reflexion')
    assert params['max_tokens']==4096
    assert params['reasoning_effort']=='none'
    assert params['extra_body']['thinking']['type']=='disabled'
    assert 'temperature' not in params
    code=p._build_api_params('deepseek-flash', [], max_tokens=20000, phase='generation')
    assert code['max_tokens']==65536 and code['reasoning_effort']=='low'
    assert p.get_max_tokens_limit('deepseek-flash')>=code['max_tokens']


def test_other_endpoint_keeps_existing_request(monkeypatch):
    configure(monkeypatch)
    p=provider('https://example.invalid')
    params=p._build_api_params('deepseek-flash', [], max_tokens=2048, phase='reflexion')
    assert params['max_tokens']==2048 and 'extra_body' not in params


def test_deadline_cancels_request_even_if_server_keeps_connection_alive():
    cancelled=[]
    async def hanging(**params):
        try:
            while True: await asyncio.sleep(.001)
        finally: cancelled.append(True)
    client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=hanging)))
    async def run():
        with pytest.raises(asyncio.TimeoutError):
            await phase_policy.bounded_completion(client, {}, .02)
        assert len(asyncio.all_tasks())==1  # No abandoned request or executor.
    asyncio.run(run())
    assert cancelled==[True]


def test_metadata_roundtrips_cache_without_reissuing_paid_request(monkeypatch,tmp_path):
    configure(monkeypatch)
    monkeypatch.setenv('KERNELAGENT_RESPONSE_CACHE_DIR', str(tmp_path/'cache'))
    monkeypatch.setenv('KERNELAGENT_LLM_EVENTS', str(tmp_path/'events.jsonl'))
    create=Mock(return_value=SimpleNamespace(id='request-id', usage=None,
        choices=[SimpleNamespace(finish_reason='length', message=SimpleNamespace(content=''))]))
    monkeypatch.setattr(phase_policy,'create_completion',create)
    p=provider('https://api.deepseek.com')
    first=p.get_response('deepseek-flash', [], phase='optimization')
    replay=p.get_response('deepseek-flash', [], phase='optimization')
    assert first==replay and first.finish_reason=='length'
    assert first.response_id=='request-id' and first.elapsed_s>=0
    assert first.request_metadata['phase']=='optimization'
    create.assert_called_once()
    event=json.loads((tmp_path/'events.jsonl').read_text())
    assert event['finish_reason']=='length' and event['content_chars']==0
    p.get_response('deepseek-flash', [], phase='reflexion')
    assert create.call_count==2  # Different thinking/budget => different cache key.


def test_deadline_failure_is_visible_and_not_cached(monkeypatch,tmp_path):
    configure(monkeypatch)
    monkeypatch.setenv('KERNELAGENT_RESPONSE_CACHE_DIR', str(tmp_path/'cache'))
    monkeypatch.setenv('KERNELAGENT_LLM_EVENTS', str(tmp_path/'events.jsonl'))
    from openai import APITimeoutError
    import httpx
    failure=APITimeoutError(request=httpx.Request('POST','https://api.deepseek.com'))
    monkeypatch.setattr(phase_policy,'create_completion',Mock(side_effect=failure))
    p=provider('https://api.deepseek.com')
    with pytest.raises(APITimeoutError):p.get_response('deepseek-flash', [], phase='generation')
    assert not list((tmp_path/'cache').glob('*.json'))
    event=json.loads((tmp_path/'events.jsonl').read_text())
    assert event['status']=='error' and event['error_type']=='APITimeoutError'
    assert event['deadline_s']==240


def test_unrelated_same_model_memory_is_rejected_but_related_conv_is_retained(tmp_path):
    from kernel_memory.retrieval import retrieve_measured
    from kernel_memory.store import MemoryStore
    from tests.test_memory_retrieval import _stored_task_result
    from tests.memory_helpers import compat
    from kernel_memory.features import task_similarity
    store=MemoryStore(tmp_path/'mem')
    records=[]
    for task,ops in [(1,['matmul']),(5,[]),(82,['conv'])]:
        r=_stored_task_result(task)
        r['task_features']={'source_sha256':str(task),'op_hints':ops,'model_class':'Model'}
        records.append(r)
    store.append_task_results(records)
    query={'source_sha256':'40','op_hints':['layernorm','normalization'],'model_class':'Model'}
    assert task_similarity(query, records[0]['task_features'])==0
    items,stats=retrieve_measured(store,compatibility=compat(), task_features=query,
                                  bottleneck_category='unknown',current_task_id=40)
    assert items==[] and stats['excluded_irrelevant']==3
    items,_=retrieve_measured(store,compatibility=compat(),
         task_features={'source_sha256':'83','op_hints':['conv'],'model_class':'Model'},
         bottleneck_category='unknown',current_task_id=83)
    assert [i['source_task_ids'] for i in items]==[[82]]


def test_runner_pins_phase_policy_and_does_not_leak_it_to_legacy(monkeypatch,tmp_path):
    from kernelbench_runner.config import RunnerConfig
    from kernelbench_runner.runner import _prepare_environment
    monkeypatch.setenv('DEEPSEEK_API_KEY','not-a-real-key')
    monkeypatch.setenv('KERNELAGENT_LLM_POLICY','invalid-parent-setting')
    config=RunnerConfig(api_key_env='DEEPSEEK_API_KEY',fair_comparison=True,
        response_cache_dir=str(tmp_path/'cache'),llm_policy='phase-v1')
    env=_prepare_environment(config)
    assert env['KERNELAGENT_LLM_POLICY']=='phase-v1'
    assert env['KERNELAGENT_LLM_EVENTS'].endswith('llm_request_events.jsonl')
    config.fair_comparison=False
    env=_prepare_environment(config)
    assert 'KERNELAGENT_LLM_POLICY' not in env and 'KERNELAGENT_LLM_EVENTS' not in env


def test_transport_trace_records_attempts_without_changing_budgets_or_logging_content(monkeypatch,tmp_path):
    import openai,httpx
    events=tmp_path/'events.jsonl';monkeypatch.setenv('KERNELAGENT_LLM_EVENTS',str(events))
    options={}
    class FakeClient:
        def __init__(self,**kwargs):
            options.update(kwargs);self._client=SimpleNamespace(event_hooks={})
            self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
        async def __aenter__(self):return self
        async def __aexit__(self,*args):pass
        async def create(self,**params):
            for status in [500,200]:
                request=httpx.Request('POST','https://api.deepseek.com/chat/completions',headers={'Authorization':'secret-key'},json=params)
                for hook in self._client.event_hooks['request']:await hook(request)
                response=httpx.Response(status,request=request)
                for hook in self._client.event_hooks['response']:await hook(response)
            return 'unchanged-result'
    monkeypatch.setattr(openai,'AsyncOpenAI',FakeClient)
    sync=SimpleNamespace(api_key='secret-key',base_url='https://api.deepseek.com')
    assert phase_policy.create_completion(sync,{'messages':['secret-prompt']},240)=='unchanged-result'
    assert options['timeout'].read==240 and options['timeout'].connect==15
    assert options['max_retries']==1
    data=(tmp_path/'events_transport.jsonl').read_text()
    assert 'secret-key' not in data and 'secret-prompt' not in data
    rs=[json.loads(l) for l in data.splitlines()]
    assert [r['attempt'] for r in rs if r['stage']=='http_request_started']==[1,2]
    assert [r['status_code'] for r in rs if r['stage']=='http_response_headers']==[500,200]
    assert rs[-1]['stage']=='completion_finished' and rs[-1]['deadline_s']==240
    assert len({r['call_id'] for r in rs})==1
    assert not events.exists()  # Transport traces do not inflate logical request counts.


def test_phase_v2_changes_deadlines_only_and_preserves_v1(monkeypatch):
    monkeypatch.setenv('KERNELAGENT_LLM_POLICY','phase-v1')
    old={p:phase_policy.profile(p) for p in phase_policy.PROFILES}
    monkeypatch.setenv('KERNELAGENT_LLM_POLICY','phase-v2')
    assert phase_policy.enabled('https://api.deepseek.com')
    for p,settings in old.items():
        new=phase_policy.profile(p)
        assert new['max_tokens']==settings['max_tokens'] and new['reasoning_effort']==settings['reasoning_effort']
    assert phase_policy.profile('generation')['deadline_s']==600
    assert phase_policy.profile('optimization')['deadline_s']==600
    assert phase_policy.profile('refinement')['deadline_s']==360
    monkeypatch.setenv('KERNELAGENT_LLM_POLICY','phase-v1')
    assert phase_policy.profile('optimization')['deadline_s']==240
