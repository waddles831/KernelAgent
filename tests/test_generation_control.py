import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from kernelbench_runner.generation_control import Control, sha, VERSION, PATH_ENV, SHA_ENV
from scripts.recorded_gpu_preflight import admit_once, PreflightHold
from scripts.wait_for_idle_gpu import GPUState


def fixture(tmp_path, *, busy=False, cap=10000, protocol=VERSION, extra_actions=None, batch_timeout_s=1000,
            max_model_input_bytes=1000):
    path = tmp_path / 'control.json'
    policy = {'protocol': protocol, 'gpu_id': 3, 'random_seed': 42, 'cooldown_s': 5, 'max_memory_mib': 512,
              'batch_timeout_s': batch_timeout_s, 'max_model_input_bytes': max_model_input_bytes, 'observed_token_cap': cap,
              'actions': {'initial_admission': {'cap': 1, 'wall_s': 40, 'gpu': True},
                          'model': {'cap': 2, 'wall_s': 100, 'gpu': False},
                          'verification': {'cap': 1, 'wall_s': 100, 'gpu': True}}}
    policy['actions'].update(extra_actions or {})
    path.write_text(json.dumps(policy))
    clock = SimpleNamespace(value=time.monotonic(), samples=0, sleeps=[])
    def sleep(seconds):
        clock.value += seconds
        clock.sleeps.append(seconds)
    def read(gpu):
        clock.samples += 1
        assert gpu == 3
        return GPUState(1024 if busy else 0, 0, ())
    control = Control(path, sha(path), now=lambda: clock.value, sleep=sleep,
                      admit=lambda gpu, output, **kw: admit_once(gpu, output, read=read, **kw))
    control.initialize()
    return control, clock


def admitted(control):
    with control.action('initial_admission', 'initial'):
        pass


def state(control):
    return json.loads(control.ledger.read_text())


def test_shared_ledger_reserves_before_actions_and_saves_actual_usage(tmp_path):
    control, clock = fixture(tmp_path)
    admitted(control)
    second = Control(control.path, control.expected_sha, now=lambda: clock.value)
    with second.action('model', 'request', api_params={'messages': [], 'max_tokens': 100}) as action:
        assert state(control)['counts']['model'] == 1
        action['observed_tokens'] = 50
    with control.action('verification', 'test'):
        pass
    control.complete()
    assert state(control)['observed_tokens'] == 50 and state(control)['status'] == 'completed'
    assert clock.samples == 2 and clock.sleeps == [5, 5]
    with pytest.raises(RuntimeError):
        with second.action('model', 'extra', api_params={'messages': [], 'max_tokens': 1}):
            pytest.fail('Completed ledger allowed another request')
    assert state(control)['status'] == 'completed'


def test_busy_initial_admission_is_exhausted_and_forbids_paid_work(tmp_path):
    control, clock = fixture(tmp_path, busy=True)
    with pytest.raises(PreflightHold):
        admitted(control)
    assert clock.samples == 1 and state(control)['counts']['model'] == 0
    assert state(control)['actions'][0]['preflight_certificate']
    with pytest.raises(RuntimeError):
        admitted(control)
    assert clock.samples == 1


@pytest.mark.parametrize('case', ['initial', 'input', 'tokens', 'wall', 'pending'])
def test_rejection_precedes_external_action(tmp_path, case):
    control, clock = fixture(tmp_path, cap=300 if case == 'tokens' else 10000)
    if case != 'initial':
        admitted(control)
    if case == 'wall':
        clock.value += 900
    if case == 'pending':
        value = state(control);value['active'] = 99;control.ledger.write_text(json.dumps(value))
    params = {'messages': ['x' * (2000 if case == 'input' else 0)], 'max_tokens': 100}
    with pytest.raises((RuntimeError, ValueError)):
        with control.action('model', 'request', api_params=params):
            pytest.fail('Rejected reservation performed external work')
    assert state(control)['counts']['model'] == 0


def test_missing_usage_holds_without_refund_or_future_calls(tmp_path):
    control, _ = fixture(tmp_path)
    admitted(control)
    with pytest.raises(RuntimeError, match='usage'):
        with control.action('model', 'request', api_params={'max_tokens': 10}):
            pass
    assert state(control)['counts']['model'] == 1 and state(control)['unknown_usage']
    with pytest.raises(RuntimeError):
        with control.action('model', 'retry', api_params={'max_tokens': 10}):
            pytest.fail('Retried unknown billing')


def test_known_over_reservation_usage_is_preserved_on_hold(tmp_path):
    control, _ = fixture(tmp_path)
    admitted(control)
    with pytest.raises(RuntimeError):
        with control.action('model', 'request', api_params={'max_tokens': 10}) as action:
            action['observed_tokens'] = 2000
    assert state(control)['observed_tokens'] == 2000
    assert not state(control)['unknown_usage']


def test_duplicate_initialization_and_changed_policy_do_not_resume(tmp_path):
    control, _ = fixture(tmp_path)
    with pytest.raises(FileExistsError):
        control.initialize()
    control.path.write_text(control.path.read_text() + ' ')
    with pytest.raises(ValueError, match='hash changed'):
        Control(control.path, control.expected_sha)
    with pytest.raises(ValueError, match='changed'):
        admitted(control)


def test_compatibility_override_does_not_initialize_cuda_in_generator_host(tmp_path, monkeypatch):
    from kernelbench_runner.generate_one import _build_generation_memory
    from kernel_memory import integration
    problem = tmp_path / 'problem.py';problem.write_text('class Model: pass\n')
    config = tmp_path / 'memory.json';config.write_text(json.dumps({'mode': 'continual'}))
    expected = {'compatibility_key': 'isolated'}
    def bridge(payload):
        assert payload['compatibility'] == expected
        return SimpleNamespace(enabled=False)
    monkeypatch.setattr(integration, 'MemoryBridge', bridge)
    monkeypatch.setattr(integration, 'detect_environment', lambda **kw: pytest.fail('Host CUDA query'))
    args = SimpleNamespace(memory_config=config, run_id='r', task_id=1, task_name='task', problem=problem, model='m')
    b, context = _build_generation_memory(args, compatibility=expected)
    assert not b.enabled and context is None


def test_recorded_provider_is_controlled_before_real_provider_call(tmp_path, monkeypatch):
    from kernelbench_runner.timed_generation import RecordedProvider
    from utils.providers.base import LLMResponse
    control, _ = fixture(tmp_path)
    admitted(control)
    monkeypatch.setenv(PATH_ENV, str(control.path));monkeypatch.setenv(SHA_ENV, control.expected_sha)
    monkeypatch.setenv('KERNELAGENT_REQUEST_RETRY_POLICY', 'single-attempt-v1')
    monkeypatch.setenv('KERNELAGENT_LLM_POLICY', 'phase-v2')
    class Provider:
        client = SimpleNamespace(base_url='https://api.deepseek.com')
        calls = 0
        def _build_api_params(self, model, messages, **kw):
            return {'model': model, 'messages': messages, 'max_tokens': 10}
        def get_response(self, *a, **kw):
            self.calls += 1
            assert state(control)['active'] is not None
            return LLMResponse('code', 'm', 'test', usage={'total_tokens': 5})
    provider = Provider()
    for index in range(2):
        RecordedProvider(provider, tmp_path / f'request{index}').get_response('m', [])
    with pytest.raises(RuntimeError, match='capacity'):
        RecordedProvider(provider, tmp_path / 'extra').get_response('m', [])
    assert provider.calls == 2 and state(control)['observed_tokens'] == 10
    from kernelbench_runner.generation_control import audit
    review = audit(control.path, control.expected_sha)
    assert review['integrity_passed'] and not review['complete'] and review['observed_tokens'] == 10
    value = state(control);value['observed_tokens'] += 1;control.ledger.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='totals'):
        audit(control.path, control.expected_sha)


def test_prepare_freezes_new_functional_study_without_launch(tmp_path, monkeypatch):
    from dataclasses import asdict
    from kernelbench_runner.config import RunnerConfig
    from scripts import initial_source_online_functional as study
    origin = tmp_path / 'origin.json'
    origin.write_text(json.dumps(asdict(RunnerConfig(model='deepseek-flash', api_base_url='https://api.deepseek.com'))))
    prereg = tmp_path / 'prereg.md';prereg.write_text('Synthetic preparation test, not an experiment')
    tasks = {}
    for t in (1, 2):
        path = tmp_path / f'{t}_problem.py';path.write_text('class Model: pass\n');tasks[t] = path
    monkeypatch.setattr(study, 'ORIGIN', origin);monkeypatch.setattr(study, 'PREREG', prereg)
    monkeypatch.setattr(study, '_l1_task_map', lambda _: tasks)
    batch = tmp_path / 'batch'
    study.prepare(batch)
    config, plan = study.check(batch)
    assert plan['required_wall_s'] == 10200 and config.task_ids == [1, 2]
    assert not (batch / 'launch.json').exists() and not (batch / 'control.ledger.json').exists()
    assert not Path(config.response_cache_dir).exists()
    with pytest.raises(FileExistsError):
        study.prepare(batch)
