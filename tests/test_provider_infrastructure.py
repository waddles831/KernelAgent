from types import SimpleNamespace
from unittest.mock import Mock

from utils.providers.errors import is_infrastructure_error
from Fuser.auto_agent import _allow_route_fallback


def test_wrapped_provider_timeout_is_not_hidden_by_fallback(monkeypatch):
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    APITimeoutError = type('APITimeoutError', (Exception,), {})
    failure = RuntimeError('seed generation failed')
    failure.__cause__ = APITimeoutError('request timed out')
    assert is_infrastructure_error(failure)
    assert not is_infrastructure_error(TimeoutError('kernel test timed out'))
    assert not _allow_route_fallback(SimpleNamespace(details={'infrastructure_error': True}), True)
    assert _allow_route_fallback(SimpleNamespace(details={'error': 'all candidates incorrect'}), True)


def test_fair_provider_honors_timeout_and_longer_connection_window(monkeypatch):
    import utils.providers.openai_base as module
    from utils.providers.openai_provider import OpenAIProvider
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    monkeypatch.setenv('KERNELAGENT_LLM_TIMEOUT_S', '900')
    monkeypatch.setattr(module, 'OPENAI_AVAILABLE', True)
    factory = Mock()
    monkeypatch.setattr(module, 'OpenAI', factory)
    monkeypatch.setattr(module, 'configure_proxy_environment', lambda: None)
    instance = OpenAIProvider.__new__(OpenAIProvider)
    instance.api_key_env = 'TEST_KEY'
    instance.base_url = 'https://example.invalid'
    instance._get_api_key = lambda _: 'not-a-real-key'
    instance._initialize_client()
    timeout = factory.call_args.kwargs['timeout']
    assert timeout.read == 900
    assert timeout.connect == 30
    assert factory.call_args.kwargs['max_retries'] == 5


def test_optimizer_generation_does_not_hide_provider_failure(monkeypatch, tmp_path):
    import pytest
    from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import OptimizationOrchestrator
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    instance = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
    instance.logger = Mock()
    instance.provider = Mock()
    instance.provider.get_max_tokens_limit.return_value = 32768
    instance.model = 'test'
    instance.verification_worker = Mock()
    instance.verification_worker._call_llm.side_effect = RuntimeError('provider unavailable')
    instance.artifact_dir = tmp_path
    with pytest.raises(RuntimeError, match='provider unavailable'):
        instance._generate_optimized_kernel('prompt', 1)




def test_exception_chain_includes_wrapped_transport_cause():
    from utils.providers.errors import exception_types
    outer = RuntimeError('wrapper')
    outer.__cause__ = ConnectionError('transport')
    assert exception_types(outer) == ['RuntimeError', 'ConnectionError']
