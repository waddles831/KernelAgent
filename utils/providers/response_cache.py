"""Opt-in, process-safe replay of identical requests within one replicate.

Entries contain response content/usage and hashes, never credentials or prompts.
The caller must use a different directory for each independent replicate.
"""
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from .base import LLMResponse


def replay_responses(endpoint, provider, params, produce):
    directory = os.environ.get('KERNELAGENT_RESPONSE_CACHE_DIR')
    if not directory:
        return produce()
    key = hashlib.sha256(json.dumps(
        {'version': 1, 'endpoint': endpoint.rstrip('/'), 'provider': provider,
         'params': params}, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f'{key}.json'
    with (root / f'{key}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hit = path.exists()
        if hit:
            payload = json.loads(path.read_text())
            responses = [LLMResponse(**r) for r in payload['responses']]
        else:
            responses = produce()
            # Empty/non-code completions are sampled outcomes too: replay them
            # rather than silently replacing them with extra paid attempts.
            if len(responses) != params.get('n', 1):
                raise ValueError('Fair replay requires a complete response batch')
            payload = {'cache_key': key, 'responses': [asdict(r) for r in responses]}
            with tempfile.NamedTemporaryFile(mode='w', dir=root, delete=False) as temp:
                json.dump(payload, temp)
                temporary = Path(temp.name)
            temporary.replace(path)
    events = os.environ.get('KERNELAGENT_RESPONSE_CACHE_EVENTS')
    if events:
        event = {'cache_key': key, 'cache_hit': hit, 'time': time.time(),
                 'responses': len(responses), 'actual_api_calls': 0 if hit else (
                     params.get('n', 1) if 'deepseek.com' in endpoint else 1),
                 'original_usage': [r.usage for r in responses],
                 'finish_reasons': [r.finish_reason for r in responses],
                 'original_elapsed_s': [r.elapsed_s for r in responses],
                 'request_metadata': [r.request_metadata for r in responses]}
        with Path(events).open('a') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(json.dumps(event) + '\n')
    return responses
