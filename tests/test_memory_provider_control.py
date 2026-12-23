import os
from types import SimpleNamespace

import pytest

from kernel_memory.online_distillation import provider_call
from kernelbench_runner.generation_control import OPTIMIZATION_VERSION, PATH_ENV, SHA_ENV, audit
from tests.test_generation_control import fixture, admitted, state
from utils.providers.openai_base import OpenAICompatibleProvider
from utils.providers.base import LLMResponse


@pytest.mark.parametrize('phase', ['memory_selection_facts_v2', 'memory_distillation_facts_v1'])
def test_parent_paid_helper_reserves_records_usage_and_restores_scope(tmp_path, monkeypatch, phase):
    control, _ = fixture(tmp_path, protocol=OPTIMIZATION_VERSION, cap=100000)
    admitted(control)
    monkeypatch.delenv(PATH_ENV, raising=False);monkeypatch.delenv(SHA_ENV, raising=False)
    monkeypatch.setenv('KERNELAGENT_GENERATION_PAIR_SCOPE', 'unrelated-worker-scope')
    calls = []
    def initialize(self):self.client = SimpleNamespace(base_url=self.base_url)
    def response(self, model, messages, **kwargs):
        calls.append(messages)
        assert state(control)['active'] is not None
        assert os.environ[PATH_ENV] == str(control.path)
        assert 'KERNELAGENT_GENERATION_PAIR_SCOPE' not in os.environ
        return LLMResponse('{}', model, 'local', usage={'total_tokens': 40})
    monkeypatch.setattr(OpenAICompatibleProvider, '_initialize_client', initialize)
    monkeypatch.setattr(OpenAICompatibleProvider, 'get_response', response)
    call = provider_call(model='deepseek-flash', api_key_env='DEEPSEEK_API_KEY',
        base_url='https://api.deepseek.com', events_path=tmp_path / 'memory.jsonl',
        retry_policy='single-attempt-v1', phase=phase,
        control_path=str(control.path), control_sha256=control.expected_sha)
    for _ in range(2):assert call('facts')[0] == '{}'
    with pytest.raises(RuntimeError, match='capacity'):call('third request')
    assert len(calls) == 2 and state(control)['observed_tokens'] == 80
    assert PATH_ENV not in os.environ and SHA_ENV not in os.environ
    assert os.environ['KERNELAGENT_GENERATION_PAIR_SCOPE'] == 'unrelated-worker-scope'
    assert audit(control.path, control.expected_sha)['integrity_passed']


def test_unknown_helper_usage_holds_and_blocks_later_requests(tmp_path, monkeypatch):
    control, _ = fixture(tmp_path, protocol=OPTIMIZATION_VERSION, cap=100000)
    admitted(control)
    calls = []
    monkeypatch.setattr(OpenAICompatibleProvider, '_initialize_client',
                        lambda self: setattr(self, 'client', SimpleNamespace(base_url=self.base_url)))
    def response(self, model, messages, **kwargs):
        calls.append(1)
        return LLMResponse('{}', model, 'local')
    monkeypatch.setattr(OpenAICompatibleProvider, 'get_response', response)
    call = provider_call(model='deepseek-flash', api_key_env='DEEPSEEK_API_KEY',
        base_url='https://api.deepseek.com', events_path=tmp_path / 'memory.jsonl',
        retry_policy='single-attempt-v1', control_path=str(control.path), control_sha256=control.expected_sha)
    with pytest.raises(ValueError, match='usage'):call('facts')
    assert state(control)['unknown_usage'] and state(control)['status'] == 'held'
    with pytest.raises(RuntimeError, match='no resume'):call('again')
    assert len(calls) == 1


def test_helper_cannot_replace_existing_budget_scope(tmp_path, monkeypatch):
    control, _ = fixture(tmp_path, protocol=OPTIMIZATION_VERSION)
    monkeypatch.setenv(PATH_ENV, str(tmp_path / 'other.json'));monkeypatch.setenv(SHA_ENV, 'other')
    call = provider_call(model='deepseek-flash', api_key_env='DEEPSEEK_API_KEY',
        base_url='https://api.deepseek.com', events_path=tmp_path / 'memory.jsonl',
        control_path=str(control.path), control_sha256=control.expected_sha)
    with pytest.raises(ValueError, match='replace ambient'):call('facts')
