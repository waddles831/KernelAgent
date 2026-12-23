import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kernelbench_runner.generation_control import OPTIMIZATION_VERSION, PATH_ENV, SHA_ENV
from kernelbench_runner.transport_reconciliation import reconcile
from tests.test_generation_control import fixture, admitted
from tests.test_optimization_pairing import setup
from tests.test_timed_generation import CODE


def paired(tmp_path, monkeypatch):
    provider, calls, arm = setup(tmp_path, monkeypatch)
    original = provider._request
    def authorized(params, phase):
        from kernelbench_runner.generation_control import from_environment
        from_environment().authorize_transport(params)
        return original(params, phase)
    provider._request = authorized
    controls = []
    for name in ('minus', 'plus'):
        config, state = arm(name)
        root = tmp_path / name
        control, _ = fixture(root, protocol=OPTIMIZATION_VERSION, cap=100000)
        admitted(control)
        monkeypatch.setenv(PATH_ENV, str(control.path));monkeypatch.setenv(SHA_ENV, control.expected_sha)
        for phase in ('optimization', 'refinement'):
            state.provider(provider, 'candidate').get_response(config.model, [], phase=phase)
        state.finish((True, CODE, {}));control.complete()
        controls.append((control, root))
    return controls


def test_whole_arm_producer_consumer_reconciliation(tmp_path, monkeypatch):
    reports = [reconcile(c.path, c.expected_sha, root) for c, root in paired(tmp_path, monkeypatch)]
    assert [r['new_local_http_requests'] for r in reports] == [2, 0]
    assert [r['paired_replays'] for r in reports] == [0, 2]
    assert [r['logical_observed_tokens'] for r in reports] == [20, 20]


@pytest.mark.parametrize('phase', ['memory_selection_facts_v2', 'memory_distillation_facts_v1'])
def test_actual_paid_helper_transport_and_private_replay_reconcile(tmp_path, monkeypatch, phase):
    from kernel_memory.online_distillation import provider_call
    from utils.providers.openai_base import OpenAICompatibleProvider
    from utils.providers.openai_provider import OpenAIProvider
    provider, calls, _ = setup(tmp_path, monkeypatch)
    original = provider._request
    def authorized(params, phase):
        from kernelbench_runner.generation_control import from_environment
        from_environment().authorize_transport(params)
        return original(params, phase)
    provider._request = authorized
    monkeypatch.setattr(OpenAICompatibleProvider, '_initialize_client',
        lambda self: setattr(self, 'client', SimpleNamespace(base_url=self.base_url)))
    monkeypatch.setattr(OpenAIProvider, '_request', lambda self, params, phase: provider._request(params, phase))
    root = tmp_path / 'helper';root.mkdir()
    control, _ = fixture(root, protocol=OPTIMIZATION_VERSION, cap=100000)
    admitted(control)
    call = provider_call(model='deepseek-flash', api_key_env='DEEPSEEK_API_KEY',
        base_url='https://api.deepseek.com', events_path=root / 'memory_events.jsonl',
        cache_dir=root / 'cache', retry_policy='single-attempt-v1', phase=phase,
        control_path=str(control.path), control_sha256=control.expected_sha)
    call('same actual prompt');call('same actual prompt')
    control.complete()
    report = reconcile(control.path, control.expected_sha, root)
    assert report['new_local_http_requests'] == len(calls) == 1
    assert report['private_cache_replays'] == 1 and report['logical_observed_tokens'] == 20


@pytest.mark.parametrize('damage', ['extra_http', 'extra_cache', 'extra_raw', 'missing_span',
                                   'duplicate_span', 'wrong_params', 'missing_origin'])
def test_unattributed_or_changed_work_is_rejected(tmp_path, monkeypatch, damage):
    controls = paired(tmp_path, monkeypatch)
    control, root = controls[1]
    paths = sorted(root.rglob('request_*.json'))
    if damage == 'extra_http':
        (root / 'unexpected.jsonl').write_text(json.dumps({'call_id': 'unbudgeted', 'stage': 'http_request_started'}) + '\n')
    elif damage == 'extra_cache':
        (root / 'unexpected.jsonl').write_text(json.dumps({'cache_key': 'unbudgeted', 'cache_hit': True}) + '\n')
    elif damage == 'extra_raw':(root / 'request_unbudgeted.json').write_text('{}')
    elif damage == 'missing_origin':
        record = json.loads(paths[0].read_text())
        Path(record['request']['paired_origin']).unlink()
    else:
        record = json.loads(paths[0].read_text())
        if damage == 'missing_span':record['event_ranges'].pop('transport')
        elif damage == 'duplicate_span':
            other = json.loads(paths[1].read_text())
            record['event_ranges']['cache'] = other['event_ranges']['cache']
        elif damage == 'wrong_params':record['request']['effective_api_params']['messages'] = ['changed']
        paths[0].write_text(json.dumps(record))
    with pytest.raises((ValueError, OSError)):
        reconcile(control.path, control.expected_sha, root)
