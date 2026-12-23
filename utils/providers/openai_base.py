# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Base provider for OpenAI-compatible APIs."""

import os
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
from typing import Any
from .base import BaseProvider, LLMResponse
from .env_config import configure_proxy_environment
from .response_cache import replay_responses

try:
    from openai import OpenAI

    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    OpenAI = None


class OpenAICompatibleProvider(BaseProvider):
    """Base provider for OpenAI-compatible APIs."""

    def __init__(self, api_key_env: str, base_url: str | None = None):
        self.api_key_env = api_key_env
        self.base_url = base_url
        self._original_proxy_env = None
        super().__init__()

    def _initialize_client(self) -> None:
        """Initialize OpenAI-compatible client."""
        if not OPENAI_AVAILABLE:
            return

        api_key = self._get_api_key(self.api_key_env)
        if api_key:
            # Configure proxy using centralized utility function
            self._original_proxy_env = configure_proxy_environment()

            # Initialize client (proxy configured via environment variables)
            base_url = self.base_url or os.getenv("OPENAI_BASE_URL")
            client_options = {}
            if os.environ.get('KERNELAGENT_FAIR_COMPARISON') == '1':
                import httpx
                client_options['timeout'] = httpx.Timeout(
                    float(os.environ.get('KERNELAGENT_LLM_TIMEOUT_S', '1200')), connect=30.0)
                # SDK retries transport/timeouts, rate limits and server errors;
                # it does not retry malformed or unhelpful model completions.
                client_options['max_retries'] = 5
            if base_url:
                self.client = OpenAI(api_key=api_key, base_url=base_url, **client_options)
            else:
                self.client = OpenAI(api_key=api_key, **client_options)

    def get_response(
        self, model_name: str, messages: list[dict[str, str]], **kwargs
    ) -> LLMResponse:
        params = self._build_api_params(model_name, messages, **kwargs)
        endpoint = str(getattr(self.client, 'base_url', '') or self.base_url or '')
        return replay_responses(endpoint, self.name, params,
                                lambda: [self._get_response_uncached(model_name, messages, **kwargs)])[0]

    def _get_response_uncached(
        self, model_name: str, messages: list[dict[str, str]], **kwargs
    ) -> LLMResponse:
        """Get single response."""
        if not self.is_available():
            raise RuntimeError(f"{self.name} client not available")

        api_params = self._build_api_params(model_name, messages, **kwargs)
        response, elapsed, metadata = self._request(api_params, kwargs.get('phase', 'generation'))
        return self._response(response, response.choices[0], model_name, elapsed, metadata)

    def _request(self, params, phase):
        from . import phase_policy
        endpoint = str(getattr(self.client, 'base_url', '') or self.base_url or '')
        calibrated = phase_policy.enabled(endpoint)
        metadata = {'phase': phase, 'policy': phase_policy.active_version() if calibrated else 'legacy',
                    'max_tokens': params.get('max_tokens', params.get('max_completion_tokens'))}
        if calibrated:
            metadata.update(phase_policy.profile(phase))
            metadata['max_tokens'] = params.get('max_tokens', params.get('max_completion_tokens'))
            metadata['deadline_s'] = min(metadata['deadline_s'], float(os.environ.get('KERNELAGENT_LLM_TIMEOUT_S', '1200')))
        started = time.monotonic()
        phase_policy.clear_transport_metadata()
        try:
            response = (phase_policy.create_completion(self.client, params, metadata['deadline_s'])
                        if calibrated else self.client.chat.completions.create(**params))
        except Exception as exc:
            if calibrated:metadata['transport']=phase_policy.last_transport_metadata()
            phase_policy.record_event({**metadata, 'elapsed_s': time.monotonic() - started,
                                       'status': 'error', 'error_type': type(exc).__name__})
            raise
        if calibrated:metadata['transport']=phase_policy.last_transport_metadata()
        return response, time.monotonic() - started, metadata

    def _response(self, response, choice, model_name, elapsed, metadata):
        from .phase_policy import record_event
        result = LLMResponse(
            content=choice.message.content or '', model=model_name, provider=self.name,
            usage=response.usage.dict() if getattr(response, 'usage', None) else None,
            response_id=getattr(response, 'id', None),
            finish_reason=getattr(choice, 'finish_reason', None), elapsed_s=elapsed,
            request_metadata=metadata,
        )
        event = {**metadata, 'status': 'completed', 'elapsed_s': elapsed,
                 'finish_reason': result.finish_reason, 'response_id': result.response_id,
                 'content_chars': len(result.content), 'usage': result.usage}
        record_event(event)
        logging.getLogger(__name__).info('LLM response: %s', event)
        return result

    def get_multiple_responses(
        self, model_name: str, messages: list[dict[str, str]], n: int = 1, **kwargs
    ) -> list[LLMResponse]:
        params = self._build_api_params(model_name, messages, n=n, **kwargs)
        endpoint = str(getattr(self.client, 'base_url', '') or self.base_url or '')
        return replay_responses(endpoint, self.name, params,
                                lambda: self._get_multiple_uncached(model_name, messages, n=n, **kwargs))

    def _get_multiple_uncached(
        self, model_name: str, messages: list[dict[str, str]], n: int = 1, **kwargs
    ) -> list[LLMResponse]:
        """Get multiple responses using n parameter."""
        if not self.is_available():
            raise RuntimeError(f"{self.name} client not available")

        # DeepSeek's OpenAI-compatible endpoint accepts only n=1. Preserve the
        # requested candidate count through independent calls instead of a 400.
        endpoint = str(getattr(self.client, 'base_url', '') or self.base_url or '')
        if n > 1 and urlparse(endpoint).hostname == 'api.deepseek.com':
            with ThreadPoolExecutor(max_workers=min(n, 4)) as pool:
                futures = [pool.submit(self._get_response_uncached, model_name, messages, **kwargs)
                           for _ in range(n)]
                return [future.result() for future in futures]

        api_params = self._build_api_params(model_name, messages, n=n, **kwargs)
        response, elapsed, metadata = self._request(api_params, kwargs.get('phase', 'generation'))
        return [self._response(response, choice, model_name, elapsed, metadata)
                for choice in response.choices]

    def _build_api_params(
        self, model_name: str, messages: list[dict[str, str]], **kwargs
    ) -> dict[str, Any]:
        """Build API parameters for OpenAI-compatible call."""
        params = {
            "model": model_name,
            "messages": messages,
        }
        if os.environ.get('KERNELAGENT_FAIR_COMPARISON') == '1':
            from kernelbench_runner.fairness import PRECISION_INSTRUCTION
            params['messages'] = [{'role': 'system', 'content': PRECISION_INSTRUCTION}] + list(messages)

        # GPT-5 and o-series models pin their own sampling behaviour
        if not (model_name.startswith("gpt-5") or model_name.startswith("o")):
            params["temperature"] = kwargs.get("temperature", 0.7)

        # Use max_completion_tokens for newer models like GPT-5, fallback to max_tokens
        max_tokens_value = min(
            kwargs.get("max_tokens", 8192), self.get_max_tokens_limit(model_name)
        )
        if model_name.startswith("gpt-5") or model_name.startswith("o"):
            params["max_completion_tokens"] = max_tokens_value
        else:
            params["max_tokens"] = max_tokens_value

        from . import phase_policy
        endpoint = str(getattr(self.client, 'base_url', '') or self.base_url or '')
        if phase_policy.enabled(endpoint):
            settings = phase_policy.profile(kwargs.get('phase', 'generation'))
            params['max_tokens'] = min(settings['max_tokens'], self.get_max_tokens_limit(model_name))
            params['reasoning_effort'] = settings['reasoning_effort']
            params['extra_body'] = {'thinking': {'type': 'disabled' if settings['reasoning_effort'] == 'none' else 'enabled'}}
            params.pop('temperature', None)  # Ignored for this model; keep cache keys honest.

        # Add n parameter if specified
        if "n" in kwargs:
            params["n"] = kwargs["n"]

        # Auto-enable high reasoning for GPT-5
        if model_name.startswith("gpt-5"):
            params["reasoning_effort"] = "high"
        elif kwargs.get("high_reasoning_effort") and model_name.startswith(
            ("o3", "o1")
        ):
            params["reasoning_effort"] = "high"

        return params

    def is_available(self) -> bool:
        """Check if provider is available."""
        return OPENAI_AVAILABLE and self.client is not None

    def supports_multiple_completions(self) -> bool:
        """OpenAI-compatible APIs support native multiple completions."""
        return True
