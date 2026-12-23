"""Common-random-draw pairing with real parameter/cache paths, local transport."""
import copy
import fcntl
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from kernelbench_runner.timed_generation import RecordedProvider, candidate_cache
from kernelbench_runner.paired_generation_cache import verify_origin
from tests.test_timed_generation import config, CODE
from utils.providers.openai_provider import OpenAIProvider
from utils.protocol_contract import prefix_identity


def setup(tmp_path, monkeypatch, fail=False):
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    monkeypatch.setenv('KERNELAGENT_LLM_POLICY', 'phase-v2')
    monkeypatch.setenv('KERNELAGENT_REQUEST_RETRY_POLICY', 'single-attempt-v1')
    provider = OpenAIProvider.__new__(OpenAIProvider)
    provider.base_url = 'https://api.deepseek.com'
    provider.client = SimpleNamespace(base_url=provider.base_url)
    calls = []
    def request(params, phase):
        calls.append(copy.deepcopy(params));call_id = f'local_call_{len(calls)}'
        if fail:
            raise RuntimeError('Local simulated transport failure; no replacement')
        metadata = {'phase': phase, 'transport': {'call_id': call_id, 'retry_policy': 'single-attempt-v1',
            'max_attempts': 1, 'attempts_started': 1, 'http_requests_started': 1, 'sdk_max_retries': 0}}
        events = Path(os.environ['KERNELAGENT_LLM_EVENTS'])
        events = events.with_name(events.stem + '_transport.jsonl')
        with events.open('a') as handle:
            for stage in ('attempt_started', 'http_request_started', 'completion_finished'):
                handle.write(json.dumps({'call_id': call_id, 'stage': stage}) + '\n')
        response = SimpleNamespace(id=call_id, choices=[SimpleNamespace(finish_reason='stop',
            message=SimpleNamespace(content=CODE + f'# draw {len(calls)}'))],
            usage=SimpleNamespace(dict=lambda: {'total_tokens': 10}))
        return response, .02, metadata
    provider._request = request

    def arm(name, repeat='r01'):
        return config(tmp_path, experiment_name=name, output_root=str(tmp_path),
            model='deepseek-flash', api_base_url=provider.base_url, llm_retry_policy='single-attempt-v1',
            response_cache_dir=str(tmp_path / name / 'private_cache'),
            generation_pair_cache_dir=str(tmp_path / 'paired'), generation_pair_id=repeat)

    def call(c, index, prompt='same target prompt', task=1, label='initial'):
        c.validate()
        root = tmp_path / c.experiment_name
        root.mkdir(exist_ok=True)
        monkeypatch.setenv('KERNELAGENT_LLM_EVENTS', str(root / 'llm_request_events.jsonl'))
        monkeypatch.setenv('KERNELAGENT_RESPONSE_CACHE_EVENTS', str(root / 'llm_response_cache_events.jsonl'))
        output = root / f'{label}_task{task}_slot{index}'
        with candidate_cache(c, task, index):
            reply = RecordedProvider(provider, output).get_response(c.model,
                [{'role': 'user', 'content': prompt}], phase='generation', max_tokens=20000,
                temperature=.8 + index * .1)
        return reply, output / 'request_0.json'
    return arm, call, calls


def test_cross_arm_pairing_keeps_distinct_slots_context_and_independent_repeats(tmp_path, monkeypatch):
    arm, call, calls = setup(tmp_path, monkeypatch)
    minus, plus = arm('minus'), arm('plus')
    plus.memory_mode, plus.memory_protocol = 'continual', 'quality-v5'
    a0, p0 = call(minus, 0);a1, p1 = call(minus, 1)
    b0, q0 = call(plus, 0);b1, q1 = call(plus, 1)
    assert a0.content == b0.content and a1.content == b1.content
    assert a0.content != a1.content and len(calls) == 2
    assert calls[0] == calls[1]  # Temperature removed by real DeepSeek builder.
    assert minus.response_cache_dir != plus.response_cache_dir
    for path in (p0, p1, q0, q1):
        value = json.loads(path.read_text());packet = value['request']
        origin = verify_origin(packet['paired_origin'], packet['effective_api_params'], packet['cache_directory'], value['reply'])
        assert Path(origin['producer_request']) in (p0, p1)
    new_context, _ = call(plus, 0, prompt='same target prompt plus actual useful memory', label='memory')
    repeat, _ = call(arm('repeat', 'r02'), 0)
    other_task, _ = call(plus, 0, task=2)
    assert len(calls) == 5
    assert all(r.content != a0.content for r in (new_context, repeat, other_task))
    events = [json.loads(line) for line in (tmp_path / 'plus/llm_response_cache_events.jsonl').read_text().splitlines()]
    assert [e['cache_hit'] for e in events] == [True, True, False, False]
    assert prefix_identity(minus)['generation_pair_id'] == 'r01'
    assert prefix_identity(arm('repeat2', 'r02'))['generation_pair_id'] == 'r02'


def test_same_arm_replays_after_archiving_original_task_directory(tmp_path, monkeypatch):
    arm, call, calls = setup(tmp_path, monkeypatch)
    config = arm('paired')
    original, request_path = call(config, 0)
    original_request = request_path.read_bytes()
    request_path.parent.rename(tmp_path / 'archived_task')

    replay, replay_path = call(config, 0)

    assert replay == original and len(calls) == 1
    assert replay_path == request_path and replay_path.read_bytes() == original_request
    assert (tmp_path / 'archived_task' / request_path.name).read_bytes() == original_request


@pytest.mark.parametrize('mutation', ['origin_missing', 'entry_missing', 'entry_changed', 'producer_changed', 'http_missing', 'attempt_changed', 'cache_event_changed', 'busy'])
def test_incomplete_corrupt_or_pending_sample_cannot_trigger_another_call(tmp_path, monkeypatch, mutation):
    arm, call, calls = setup(tmp_path, monkeypatch)
    _, raw = call(arm('minus'), 0)
    value = json.loads(raw.read_text());packet = value['request']
    origin = Path(packet['paired_origin']);proof = json.loads(origin.read_text())
    entry = origin.parent / (proof['cache_key'] + '.json')
    lock = None
    if mutation == 'origin_missing':origin.unlink()
    elif mutation == 'entry_missing':entry.unlink()
    elif mutation == 'entry_changed':entry.write_text(entry.read_text() + ' ')
    elif mutation == 'producer_changed':raw.write_text(raw.read_text() + ' ')
    elif mutation == 'http_missing':Path(proof['producer_transport_path']).unlink()
    elif mutation == 'attempt_changed':
        attempt = origin.parent / (proof['cache_key'] + '.pair_attempt.json');attempt.write_text(attempt.read_text() + ' ')
    elif mutation == 'cache_event_changed':
        path = Path(proof['producer_cache_event_path'])
        event = json.loads(path.read_text());event['cache_hit'] = True;path.write_text(json.dumps(event) + '\n')
    else:
        lock = (origin.parent / (proof['cache_key'] + '.pair_lock')).open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises((ValueError, FileNotFoundError, BlockingIOError)):
            call(arm('plus'), 0)
    finally:
        if lock:lock.close()
    assert len(calls) == 1


def test_empty_owned_memory_has_identical_generation_prompt_to_memory_off(tmp_path, monkeypatch):
    from kernelbench_runner.generate_one import _build_generation_memory
    from kernel_memory.ownership import create_owner
    from tests.test_memory_generation import _PROBLEM
    from triton_kernel_agent.prompt_manager import PromptManager
    root = tmp_path / 'plus';memory = root / 'memory';memory.mkdir(parents=True)
    create_owner(memory, 'own', 'plus')
    monkeypatch.setenv('KERNELAGENT_RUN_DIR', str(root));monkeypatch.setenv('KERNELAGENT_MEMORY_NAMESPACE_ID', 'own')
    path = tmp_path / '1_problem.py';path.write_text(_PROBLEM)
    payload = tmp_path / 'memory_config.json';payload.write_text(json.dumps({'mode': 'continual',
        'protocol': 'quality-v5', 'namespace_id': 'own', 'store_dir': str(memory)}))
    args = SimpleNamespace(memory_config=payload, problem=path, model='deepseek-flash',
        run_id='plus', task_id=1, task_name=path.name)
    bridge, context = _build_generation_memory(args, compatibility={'compatibility_key': 'cpu-fixture'})
    assert context is None and bridge.retrieval_records[-1]['retrieved'] == []
    pm = PromptManager()
    params = dict(problem_description=_PROBLEM, test_code='same contract', no_cusolver=False)
    assert pm.render_kernel_generation_prompt(**params, retrieval_context=context) == pm.render_kernel_generation_prompt(**params, retrieval_context=None)


def test_failed_original_call_is_not_resampled_by_another_arm(tmp_path, monkeypatch):
    arm, call, calls = setup(tmp_path, monkeypatch, fail=True)
    with pytest.raises(RuntimeError, match='transport failure'):
        call(arm('minus'), 0)
    with pytest.raises(FileExistsError):
        call(arm('plus'), 0)
    assert len(calls) == 1


@pytest.mark.parametrize('kwargs', [{'generation_pair_id': 'r1'}, {'generation_pair_cache_dir': '/tmp/cache'},
    {'generation_pair_id': '../r1', 'generation_pair_cache_dir': '/tmp/cache'},
    {'generation_pair_id': 'r1', 'generation_pair_cache_dir': '/tmp/cache', 'llm_retry_policy': 'shared-deadline-v1'}])
def test_pair_scope_requires_explicit_safe_replicate_and_root(tmp_path, kwargs):
    with pytest.raises(ValueError):
        config(tmp_path, **kwargs).validate()


@pytest.mark.parametrize('mismatch', [None, 'root', 'seed', 'missing', 'dataset'])
def test_prospective_memory_group_detects_original_separate_root_configuration(tmp_path, monkeypatch, mismatch):
    from kernelbench_runner.paired_generation_cache import validate_memory_pair_group
    arm, _, _ = setup(tmp_path, monkeypatch)
    minus, plus = arm('minus'), arm('plus')
    plus.memory_mode, plus.memory_protocol = 'continual', 'quality-v5'
    if mismatch == 'root':plus.generation_pair_cache_dir = str(tmp_path / 'different')
    elif mismatch == 'seed':plus.random_seed += 1
    elif mismatch == 'missing':plus.generation_pair_cache_dir = plus.generation_pair_id = None
    elif mismatch == 'dataset':plus.kernelbench_path = str(tmp_path / 'different_dataset')
    if mismatch:
        with pytest.raises(ValueError):validate_memory_pair_group([minus, plus])
    else:
        assert validate_memory_pair_group([minus, plus])['validated']


def test_explicit_paired_transport_retry_is_bounded_and_declared(tmp_path):
    from utils.timeout_contract import effective
    c = config(tmp_path, generation_pair_id='r1',
               generation_pair_cache_dir=str(tmp_path / 'common'),
               llm_retry_policy='per-attempt-v1')
    c.validate()
    assert effective(c)['llm_retry_attempts'] == 2
    assert c.memory_config() is None


def test_task_scoped_recovery_replays_but_never_redraws(tmp_path, monkeypatch):
    arm, call, calls = setup(tmp_path, monkeypatch)
    original, _ = call(arm('original'), 0)
    monkeypatch.setenv('KERNELAGENT_PAIRED_REPLAY_ONLY_TASKS', '[1]')
    replay, _ = call(arm('recovered'), 0)
    assert replay.content == original.content and len(calls) == 1
    with pytest.raises(ValueError, match='no replacement HTTP draw'):
        call(arm('missing'), 1)
    assert len(calls) == 1
