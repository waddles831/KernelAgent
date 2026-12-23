"""Real provider/cache paths with local transport; no profiling/GPU experiments."""
import copy
from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kernelbench_runner.optimization_pairing import State, VERSION, payload, schedule, install
from kernelbench_runner.paired_generation_cache import verify_origin, validate_memory_pair_group
from tests.test_timed_generation import config, CODE
from utils.providers.openai_provider import OpenAIProvider
from utils.protocol_contract import prefix_identity


def setup(tmp_path, monkeypatch, *, failure=None):
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    monkeypatch.setenv('KERNELAGENT_LLM_POLICY', 'phase-v2')
    monkeypatch.setenv('KERNELAGENT_REQUEST_RETRY_POLICY', 'single-attempt-v1')
    provider = OpenAIProvider.__new__(OpenAIProvider)
    provider.base_url = 'https://api.deepseek.com';provider.client = SimpleNamespace(base_url=provider.base_url)
    calls = []
    def request(params, phase):
        calls.append((phase, copy.deepcopy(params)));call_id = f'opt_call_{len(calls)}'
        if phase == failure:raise RuntimeError('simulated transport failure')
        metadata = {'phase': phase, 'transport': {'call_id': call_id, 'retry_policy': 'single-attempt-v1',
            'max_attempts': 1, 'attempts_started': 1, 'http_requests_started': 1, 'sdk_max_retries': 0}}
        path = Path(os.environ['KERNELAGENT_LLM_EVENTS']);path = path.with_name(path.stem + '_transport.jsonl')
        with path.open('a') as handle:
            for stage in ('attempt_started', 'http_request_started', 'completion_finished'):
                handle.write(json.dumps({'call_id': call_id, 'stage': stage}) + '\n')
        response = SimpleNamespace(id=call_id, usage=SimpleNamespace(dict=lambda: {'total_tokens': 10}),
            choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content=CODE + f'# draw{len(calls)}'))])
        return response, .01, metadata
    provider._request = request
    def arm(name, *, round_num=1, worker_index=0, task=1, repeat='r01'):
        root = tmp_path / name;root.mkdir(exist_ok=True)
        monkeypatch.setenv('KERNELAGENT_LLM_EVENTS', str(root / 'llm_request_events.jsonl'))
        monkeypatch.setenv('KERNELAGENT_RESPONSE_CACHE_EVENTS', str(root / 'llm_response_cache_events.jsonl'))
        c = config(tmp_path, optimize=True, model='deepseek-flash', api_base_url=provider.base_url,
            llm_retry_policy='single-attempt-v1', generation_pair_cache_dir=str(tmp_path / 'common'),
            generation_pair_id=repeat, optimization_pair_protocol=VERSION)
        c.validate()
        value = schedule({'pairing_config': payload(c, task)}, round_num, worker_index)['pairing_config']
        workdir = root / f'worker{worker_index}_global{round_num}_task{task}_{repeat}'
        workdir.mkdir()
        state = State(value, worker_index, workdir);state.begin(CODE, 1);state.local_round(1)
        return c, state
    return provider, calls, arm


def test_all_worker_components_pair_corresponding_draws_without_collapsing_refinements(tmp_path, monkeypatch):
    provider, calls, arm = setup(tmp_path, monkeypatch)
    outputs = []
    for name in ('minus', 'plus'):
        c, state = arm(name)
        responses = []
        for component, phase, count in (('analysis', 'analysis', 1), ('candidate', 'optimization', 1),
                                       ('candidate', 'refinement', 3), ('reflexion', 'reflexion', 1)):
            proxy = state.provider(provider, component)
            for _ in range(count):
                responses.append(proxy.get_response(c.model, [{'role': 'user', 'content': 'same prompt'}], phase=phase).content)
        state.finish((True, CODE, {}));outputs.append(responses)
        assert state.data['counts'] == {'analysis/analysis': 1, 'candidate/optimization': 1,
                                       'candidate/refinement': 3, 'reflexion/reflexion': 1}
        for path in state.directory.rglob('request_*.json'):
            record = json.loads(path.read_text());p = record['request']
            verify_origin(p['paired_origin'], p['effective_api_params'], p['cache_directory'], record['reply'], p['paired_scope'])
    assert outputs[0] == outputs[1] and len(set(outputs[0])) == len(calls) == 6
    assert calls[2][1] == calls[3][1] == calls[4][1]  # distinct refinement positions, identical actual requests


def test_completion_requires_running_local_round_and_cannot_repeat(tmp_path, monkeypatch):
    provider, calls, arm = setup(tmp_path, monkeypatch)
    config, state = arm('lifecycle')
    state.data['local_round'] = None
    with pytest.raises(ValueError, match='scheduled local round'):
        state.finish((True, CODE, {}))
    state.local_round(1)
    state.finish((True, CODE, {}))
    with pytest.raises(ValueError, match='scheduled local round'):
        state.finish((True, CODE, {}))
    with pytest.raises(ValueError, match='Unscoped'):
        state.provider(provider, 'candidate').get_response(
            config.model, [{'role': 'user', 'content': 'same'}], phase='optimization')
    assert not calls


@pytest.mark.parametrize('dimension', ['worker', 'round', 'task', 'repeat', 'memory'])
def test_real_position_and_context_changes_produce_independent_draws(tmp_path, monkeypatch, dimension):
    provider, calls, arm = setup(tmp_path, monkeypatch)
    c, state = arm('minus')
    a = state.provider(provider, 'candidate').get_response(c.model, [{'role': 'user', 'content': 'same'}], phase='optimization')
    kwargs = {'worker_index': 1} if dimension == 'worker' else {'round_num': 2} if dimension == 'round' else {'task': 2} if dimension == 'task' else {'repeat': 'r02'} if dimension == 'repeat' else {}
    c, other = arm('changed', **kwargs)
    text = 'same plus real prior experience' if dimension == 'memory' else 'same'
    b = other.provider(provider, 'candidate').get_response(c.model, [{'role': 'user', 'content': text}], phase='optimization')
    assert a.content != b.content and len(calls) == 2


def test_reflexion_failure_cannot_be_hidden_by_fallback_or_allow_more_calls(tmp_path, monkeypatch):
    from triton_kernel_agent.opt_worker_component.orchestrator.optimization_orchestrator import OptimizationOrchestrator, OptimizationAttempt
    provider, calls, arm = setup(tmp_path, monkeypatch, failure='reflexion')
    c, state = arm('minus')
    o = OptimizationOrchestrator.__new__(OptimizationOrchestrator)
    o.provider = state.provider(provider, 'reflexion');o.pairing_state = state;o.model = c.model
    o.prompt_manager = SimpleNamespace(render_reflexion_prompt=Mock(return_value='same'))
    o.logger = logging.getLogger('pair_failure');o.artifact_dir = tmp_path
    o._fallback_reflexion = Mock()
    with pytest.raises(RuntimeError, match='no valid fallback'):
        o._generate_reflexion(OptimizationAttempt(round_num=1, passed_verification=True))
    o._fallback_reflexion.assert_not_called()
    with pytest.raises(RuntimeError):state.finish((True, CODE, {}))
    with pytest.raises(RuntimeError):
        state.provider(provider, 'candidate').get_response(c.model, [], phase='optimization')
    assert len(calls) == 1 and state.data['status'] == 'held'


def test_scheduler_and_install_do_not_mutate_payload_or_miss_provider_sites(tmp_path, monkeypatch):
    provider, _, arm = setup(tmp_path, monkeypatch)
    c, state = arm('source')
    base = {'pairing_config': payload(c, 1), 'memory_config': {'source_candidate_protocol': 'source-slot-v1'}}
    original = copy.deepcopy(base)
    assert schedule(base, 3, 2)['pairing_config']['worker_index'] == 2 and base == original
    assert schedule({}, 1, 0) == {}
    work = tmp_path / 'install';work.mkdir()
    analyzer = SimpleNamespace(provider=provider)
    worker = SimpleNamespace(use_rag=False, worker_id=0, workdir=work, provider=provider,
        verification_worker=SimpleNamespace(provider=provider), bottleneck_analyzer=analyzer)
    installed = install(worker, schedule({'pairing_config': payload(c, 1)}, 1, 0)['pairing_config'])
    assert worker.provider.state is worker.verification_worker.provider.state is analyzer.provider.state is installed
    with pytest.raises(FileExistsError):install(worker, installed.value)


@pytest.mark.parametrize('case', ['unscheduled', 'wrong_worker', 'local_rounds', 'no_round', 'multi', 'capacity'])
def test_bad_positions_and_extra_calls_fail_before_transport(tmp_path, monkeypatch, case):
    provider, calls, arm = setup(tmp_path, monkeypatch)
    c, state = arm('base')
    if case in ('unscheduled', 'wrong_worker'):
        value = payload(c, 1) if case == 'unscheduled' else state.value
        with pytest.raises(ValueError):State(value, 4, tmp_path)
    elif case == 'local_rounds':
        with pytest.raises(ValueError):state.local_round(2)
    elif case == 'no_round':
        state.data['local_round'] = None
        with pytest.raises(ValueError):state.provider(provider, 'candidate').get_response(c.model, [], phase='optimization')
    elif case == 'multi':
        with pytest.raises(ValueError):state.provider(provider, 'candidate').get_multiple_responses(c.model, [], n=2)
    else:
        p = state.provider(provider, 'analysis');p.get_response(c.model, [], phase='analysis')
        with pytest.raises(ValueError):p.get_response(c.model, [], phase='analysis')
    assert len(calls) == (1 if case == 'capacity' else 0)


def test_private_compiler_caches_are_per_arm_and_change_protocol_identity(tmp_path, monkeypatch):
    from kernelbench_runner.runner import _prepare_environment
    monkeypatch.setenv('OPENAI_API_KEY', 'local-test-placeholder')
    first = config(tmp_path, experiment_name='minus', output_root=str(tmp_path), compiler_cache_protocol='private-arm-v1')
    second = copy.deepcopy(first);second.experiment_name = 'plus'
    a, b = _prepare_environment(first), _prepare_environment(second)
    for key in ('TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'CUDA_CACHE_PATH', 'PYTORCH_KERNEL_CACHE_PATH'):
        assert a[key] != b[key] and a[key].startswith(str(tmp_path / 'minus')) and b[key].startswith(str(tmp_path / 'plus'))
    assert a['TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE'] == '0'
    before = copy.deepcopy(first);before.compiler_cache_protocol = 'legacy'
    assert prefix_identity(before) != prefix_identity(first)


def test_group_requires_explicit_o_plus_worker_pairing_when_requested(tmp_path):
    a = config(tmp_path, optimize=True, model='deepseek-flash', api_base_url='https://api.deepseek.com',
        llm_retry_policy='single-attempt-v1', generation_pair_cache_dir=str(tmp_path / 'common'), generation_pair_id='r1')
    b = copy.deepcopy(a);b.memory_mode = 'continual';b.memory_protocol = 'quality-v5'
    with pytest.raises(ValueError, match='O-plus'):
        validate_memory_pair_group([a, b], require_optimization=True)
    a.optimization_pair_protocol = b.optimization_pair_protocol = VERSION
    assert validate_memory_pair_group([a, b], require_optimization=True)['validated']


@pytest.mark.parametrize('field,value', [('optimization_rounds', 5), ('optimization_top_kernels', 5),
    ('optimization_bottlenecks', 5), ('optimization_worker_timeout_s', 10)])
def test_group_rejects_unequal_optimizer_opportunities_or_deadlines(tmp_path, field, value):
    a = config(tmp_path, optimize=True, model='deepseek-flash', api_base_url='https://api.deepseek.com',
        llm_retry_policy='single-attempt-v1', generation_pair_cache_dir=str(tmp_path / 'common'),
        generation_pair_id='r1', optimization_pair_protocol=VERSION)
    b = copy.deepcopy(a);b.memory_mode = 'continual';b.memory_protocol = 'quality-v5'
    setattr(b, field, value)
    with pytest.raises(ValueError, match='optimizer condition mismatch'):
        validate_memory_pair_group([a, b], require_optimization=True)
