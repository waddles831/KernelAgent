from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from utils.providers.openai_provider import OpenAIProvider


def provider(endpoint):
    instance = OpenAIProvider.__new__(OpenAIProvider)
    instance.base_url = endpoint
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='kernel'))], usage=None)
    instance.client = SimpleNamespace(base_url=endpoint, chat=SimpleNamespace(
        completions=SimpleNamespace(create=Mock(return_value=response))))
    return instance


def test_deepseek_uses_independent_requests():
    instance = provider('https://api.deepseek.com/v1/')
    responses = instance.get_multiple_responses('deepseek-flash', [], n=4, max_tokens=20000)
    assert len(responses) == 4
    calls = instance.client.chat.completions.create.call_args_list
    assert len(calls) == 4
    assert all(call.kwargs.get('n', 1) == 1 for call in calls)
    assert all(call.kwargs['max_tokens'] == 20000 for call in calls)


def test_other_endpoints_keep_native_multiple_completions():
    instance = provider('https://api.openai.com/v1/')
    instance.get_multiple_responses('gpt-5', [], n=4)
    instance.client.chat.completions.create.assert_called_once()
    assert instance.client.chat.completions.create.call_args.kwargs['n'] == 4


def test_deepseek_errors_propagate():
    instance = provider('https://api.deepseek.com/')
    instance.client.chat.completions.create.side_effect = RuntimeError('API unavailable')
    with pytest.raises(RuntimeError, match='API unavailable'):
        instance.get_multiple_responses('deepseek-flash', [], n=4)
