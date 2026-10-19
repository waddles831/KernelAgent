"""Versioned DeepSeek phase budgets and cancellable, wall-clock-bounded calls."""
import asyncio
import fcntl
import json
import os
from pathlib import Path
import time
from urllib.parse import urlparse

POLICY_VERSION = 'phase-v1'
# Token budgets include reasoning. Short structured tasks explicitly disable it.
PROFILES = {
    'generation': {'max_tokens': 65536, 'reasoning_effort': 'low', 'deadline_s': 240},
    'optimization': {'max_tokens': 65536, 'reasoning_effort': 'low', 'deadline_s': 240},
    'refinement': {'max_tokens': 32768, 'reasoning_effort': 'low', 'deadline_s': 180},
    'analysis': {'max_tokens': 8192, 'reasoning_effort': 'none', 'deadline_s': 90},
    'reflexion': {'max_tokens': 4096, 'reasoning_effort': 'none', 'deadline_s': 45},
    'test_generation': {'max_tokens': 8192, 'reasoning_effort': 'none', 'deadline_s': 90},
}


def enabled(endpoint):
    return (os.environ.get('KERNELAGENT_LLM_POLICY') == POLICY_VERSION
            and urlparse(endpoint).hostname == 'api.deepseek.com')


def profile(phase):
    if phase not in PROFILES:
        raise ValueError(f'Unknown LLM phase: {phase}')
    return dict(PROFILES[phase])


async def bounded_completion(client, params, deadline_s):
    # Cancels the actual async HTTP operation, including SDK retries, instead of
    # abandoning a blocking thread or waiting for keep-alive/read timeouts.
    return await asyncio.wait_for(client.chat.completions.create(**params), timeout=deadline_s)


def create_completion(sync_client, params, deadline_s):
    from openai import AsyncOpenAI, APITimeoutError
    import httpx

    async def run():
        async with AsyncOpenAI(
            api_key=sync_client.api_key, base_url=str(sync_client.base_url),
            timeout=httpx.Timeout(min(60., deadline_s), connect=min(15., deadline_s)),
            max_retries=1,
        ) as client:
            try:
                return await bounded_completion(client, params, deadline_s)
            except asyncio.TimeoutError as exc:
                request = httpx.Request('POST', str(sync_client.base_url).rstrip('/') + '/chat/completions')
                raise APITimeoutError(request=request) from exc
    return asyncio.run(run())


def record_event(event):
    target = os.environ.get('KERNELAGENT_LLM_EVENTS')
    if not target:
        return
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps({'time': time.time(), **event}) + '\n')
