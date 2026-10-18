from concurrent.futures import ThreadPoolExecutor
import multiprocessing
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kernelbench_runner.config import RunnerConfig
from kernelbench_runner.fairness import validate_fp32_source
from utils.providers.base import LLMResponse
from utils.providers.openai_provider import OpenAIProvider
from utils.providers.response_cache import replay_responses


def enable_cache(monkeypatch, tmp_path):
    monkeypatch.setenv('KERNELAGENT_RESPONSE_CACHE_DIR', str(tmp_path / 'cache'))
    monkeypatch.setenv('KERNELAGENT_RESPONSE_CACHE_EVENTS', str(tmp_path / 'events.jsonl'))


def test_concurrent_batch_replay_preserves_distinct_candidates(monkeypatch, tmp_path):
    enable_cache(monkeypatch, tmp_path)
    calls = []
    def produce():
        calls.append(1)
        time.sleep(0.02)
        return [LLMResponse(f'candidate {i}', 'model', 'openai') for i in range(4)]
    def request():
        return replay_responses('https://endpoint', 'openai',
                                {'messages': ['same'], 'n': 4}, produce)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: request(), range(4)))
    assert len(calls) == 1
    assert all([r.content for r in rs] == [f'candidate {i}' for i in range(4)] for rs in results)
    events = [json.loads(l) for l in (tmp_path / 'events.jsonl').read_text().splitlines()]
    assert sum(not e['cache_hit'] for e in events) == 1
    entry = next((tmp_path / 'cache').glob('*.json')).read_text()
    assert 'messages' not in entry


def test_changed_memory_prompt_and_repeat_are_not_replayed(monkeypatch, tmp_path):
    enable_cache(monkeypatch, tmp_path)
    produce = Mock(return_value=[LLMResponse('answer', 'model', 'openai')])
    for prompt in ('empty memory', 'new experience'):
        replay_responses('endpoint', 'openai', {'messages': [prompt]}, produce)
    monkeypatch.setenv('KERNELAGENT_RESPONSE_CACHE_DIR', str(tmp_path / 'repeat2'))
    replay_responses('endpoint', 'openai', {'messages': ['empty memory']}, produce)
    assert produce.call_count == 3


def test_provider_replays_batch_without_collapsing_four_requests(monkeypatch, tmp_path):
    enable_cache(monkeypatch, tmp_path)
    instance = OpenAIProvider.__new__(OpenAIProvider)
    instance.base_url = 'https://api.deepseek.com/'
    lock = threading.Lock()
    calls = []
    def create(**kwargs):
        with lock:
            index = len(calls)
            calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=f'kernel {index}'))], usage=None)
    instance.client = SimpleNamespace(base_url=instance.base_url, chat=SimpleNamespace(
        completions=SimpleNamespace(create=create)))
    first = instance.get_multiple_responses('deepseek-flash', [{'role': 'user', 'content': 'test'}], n=4)
    second = instance.get_multiple_responses('deepseek-flash', [{'role': 'user', 'content': 'test'}], n=4)
    assert len(calls) == 4
    assert len({r.content for r in first}) == 4
    assert first == second


def test_failed_request_is_not_cached(monkeypatch, tmp_path):
    enable_cache(monkeypatch, tmp_path)
    def fail():
        raise RuntimeError('network')
    with pytest.raises(RuntimeError):
        replay_responses('endpoint', 'openai', {}, fail)
    assert not list((tmp_path / 'cache').glob('*.json'))


def test_empty_completion_is_replayed_without_extra_sampling(monkeypatch, tmp_path):
    enable_cache(monkeypatch, tmp_path)
    produce = Mock(return_value=[LLMResponse('', 'model', 'openai')])
    for _ in range(2):
        result = replay_responses('endpoint', 'openai', {}, produce)
        assert result[0].content == ''
    assert produce.call_count == 1


def test_runner_explicitly_gates_fairness_environment(monkeypatch, tmp_path):
    from kernelbench_runner.runner import _prepare_environment
    monkeypatch.setenv('FAIR_TEST_KEY', 'unit-test-placeholder')
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    monkeypatch.setenv('KERNELAGENT_RESPONSE_CACHE_DIR', 'inherited')
    legacy = _prepare_environment(RunnerConfig(api_key_env='FAIR_TEST_KEY'))
    assert 'KERNELAGENT_FAIR_COMPARISON' not in legacy
    assert 'KERNELAGENT_RESPONSE_CACHE_DIR' not in legacy
    fair = _prepare_environment(RunnerConfig(
        api_key_env='FAIR_TEST_KEY', fair_comparison=True,
        response_cache_dir=str(tmp_path / 'cache')))
    assert fair['KERNELAGENT_FAIR_COMPARISON'] == '1'
    assert fair['TRITON_F32_DEFAULT'] == 'ieee'
    assert fair['KERNELAGENT_RESPONSE_CACHE_DIR'] == str(tmp_path / 'cache')


def _process_replay_worker(counter, output):
    def produce():
        with open(counter, 'a') as stream:
            stream.write('api request\n')
        time.sleep(0.05)
        return [LLMResponse('shared', 'model', 'openai')]
    result = replay_responses('endpoint', 'openai', {'messages': ['same']}, produce)
    output.put(result[0].content)


def test_replay_lock_is_shared_between_arm_processes(monkeypatch, tmp_path):
    enable_cache(monkeypatch, tmp_path)
    context = multiprocessing.get_context('fork')
    output = context.Queue()
    counter = tmp_path / 'actual_requests'
    workers = [context.Process(target=_process_replay_worker, args=(str(counter), output))
               for _ in range(4)]
    try:
        for worker in workers:
            worker.start()
        assert [output.get(timeout=5) for _ in workers] == ['shared'] * 4
        for worker in workers:
            worker.join(timeout=5)
            assert worker.exitcode == 0
        assert counter.read_text().splitlines() == ['api request']
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join()


def test_precision_runtime_pins_torch_and_triton_without_gpu_work(monkeypatch):
    from kernelbench_runner.fairness import enforce_runtime
    import torch
    import triton
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
           triton.knobs.language.fp32_default)
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    monkeypatch.setenv('TRITON_F32_DEFAULT', 'tf32')
    try:
        enforce_runtime()
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
        assert triton.knobs.language.fp32_default == 'ieee'
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old[0]
        torch.backends.cudnn.allow_tf32 = old[1]
        triton.knobs.language.fp32_default = old[2]


@pytest.mark.parametrize('source', [
    'x = tl.dot(a, b)',
    'x = tl.dot(a, b, input_precision="ieee")',
    'x = tl.dot(a, b, allow_tf32=False)',
    'x = a.to(tl.float32)',
])
def test_ieee_sources_allowed(source):
    validate_fp32_source(source)


@pytest.mark.parametrize('source', [
    'x = tl.dot(a, b, input_precision="tf32")',
    'x = tl.dot(a, b, input_precision=MODE)',
    'x = tl.dot(a, b, None, "tf32x3")',
    'from triton.language import dot as d\nx = d(a,b,None,"tf32")',
    'x = a.to(tl.float16)',
    'x = a.to("bfloat16")',
    'from torch import float16 as dtype',
    'x = a.half()',
    'torch.backends.cuda.matmul.allow_tf32 = True',
    'x = tl.inline_asm_elementwise("asm")',
])
def test_relaxed_precision_rejected(source):
    with pytest.raises(ValueError, match='precision contract'):
        validate_fp32_source(source)


def test_ordered_selection_does_not_launch_later_candidates(monkeypatch, tmp_path):
    from triton_kernel_agent import manager as module
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    calls = []
    def worker(*args):
        index, results = args[0], args[9]
        calls.append(index)
        results.put({'success': index == 1, 'worker_id': index, 'kernel_code': args[1]})
    class Process:
        def __init__(self, target, args): self.target, self.args = target, args
        def start(self): self.target(*self.args)
        def is_alive(self): return False
        def join(self, **kwargs): pass
    monkeypatch.setattr(module, 'worker_process', worker)
    monkeypatch.setattr(module.mp, 'Process', Process)
    manager = module.WorkerManager(num_workers=3, log_dir=str(tmp_path))
    result = manager.run_verification(['a', 'b', 'c'], ['test'], 'problem')
    assert calls == [0, 1]
    assert result['kernel_code'] == 'b'


def test_fair_config_requires_complete_contract():
    with pytest.raises(ValueError, match='fair_comparison'):
        RunnerConfig(fair_comparison=True).validate()
    with pytest.raises(ValueError, match='fair_comparison'):
        RunnerConfig(fair_comparison=True, response_cache_dir='cache', correctness_allow_tf32=True).validate()
    RunnerConfig(fair_comparison=True, response_cache_dir='cache').validate()
