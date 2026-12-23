import asyncio
import hashlib
import json
import re
from types import SimpleNamespace
import pytest

from scripts.memory_transfer_probe import context_for, request, MAX_OUTPUT_TOKENS


def test_hypothesis_context_differs_only_by_explicit_hypothesis_block():
    item = {'source_id':'s1', 'experience':{'role':'implementation_case', 'task_id':57,
            'conditions':{}, 'transformation':{}}, 'code_evidence':{'excerpt':'def kernel_function(x): return x'},
            'semantic_adaptation_proposal':{'reason':'HIDDEN_SELECTOR_REASON'},
            'distilled_hypotheses':[{'hypothesis_id':'h1','content':{
                'mechanism':'test mechanism', 'transformation':'test transform', 'preconditions':[],
                'failure_boundaries':[], 'unknowns':[], 'evidence_ids':['e1']}}]}
    cases = context_for(item,'cases'); hypotheses = context_for(item,'hypotheses')
    stripped = re.sub(r'\[hypothesis_id=[^\n]+\n[^\n]+\n','',hypotheses)
    assert stripped == cases
    assert 'HIDDEN_SELECTOR_REASON' not in cases + hypotheses
    assert context_for(item,'none') == ''
    assert item['semantic_adaptation_proposal']['reason'] == 'HIDDEN_SELECTOR_REASON'


def test_request_has_one_attempt_low_reasoning_and_fixed_output_budget(monkeypatch,tmp_path):
    import openai
    calls=[]
    class Client:
        def __init__(self,**kwargs):
            assert kwargs['max_retries'] == 0
            self._client = SimpleNamespace(event_hooks={})
            self.chat = SimpleNamespace(completions=self)
        async def __aenter__(self): return self
        async def __aexit__(self,*args): pass
        async def create(self,**kwargs):
            calls.append(kwargs)
            for hook in self._client.event_hooks['request']: await hook(None)
            return SimpleNamespace(id='response')
    monkeypatch.setattr(openai,'AsyncOpenAI',Client);monkeypatch.setenv('PROBE_TEST_KEY','placeholder')
    plan={'api_key_env':'PROBE_TEST_KEY','endpoint':'https://api.deepseek.com','request_timeout_s':600,
          'model':'deepseek-flash','max_output_tokens':MAX_OUTPUT_TOKENS}
    response,_=asyncio.run(request(plan,[{'role':'user','content':'test'}],tmp_path))
    assert response.id == 'response' and len(calls) == 1
    assert calls[0]['max_tokens'] == 24576 and calls[0]['reasoning_effort'] == 'low'
    assert json.loads((tmp_path/'transport.json').read_text())['http_requests_started'] == 1
