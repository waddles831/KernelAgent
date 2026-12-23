import json
from unittest.mock import Mock

import pytest

from kernelbench_runner.generation_control import OPTIMIZATION_VERSION
from tests.test_generation_control import fixture, admitted, state
from utils.providers import phase_policy


@pytest.mark.parametrize('damage', ['none', 'no_lease', 'params', 'pid', 'duplicate', 'retry', 'receipt'])
def test_real_transport_entry_requires_one_matching_current_process_lease(tmp_path, monkeypatch, damage):
    control, _ = fixture(tmp_path, protocol=OPTIMIZATION_VERSION)
    admitted(control)
    monkeypatch.setattr('kernelbench_runner.generation_control.from_environment', lambda: control)
    monkeypatch.setenv('KERNELAGENT_REQUEST_RETRY_POLICY', 'single-attempt-v1')
    transport = Mock(return_value='local-response')
    monkeypatch.setattr(phase_policy, '_create_completion_per_attempt', transport)
    params = {'messages': [], 'max_tokens': 10}
    path = tmp_path / 'request_0.json'
    path.write_text(json.dumps({'status': 'requesting', 'request': {'effective_api_params': params}}))
    if damage == 'no_lease':
        with pytest.raises(RuntimeError, match='active running model lease'):
            phase_policy.create_completion(None, params, 10)
        transport.assert_not_called()
        return
    def execute(reservation):
        reservation['observed_tokens'] = 1
        actual = dict(params, max_tokens=11) if damage in ('params', 'receipt') else params
        if damage == 'receipt':
            path.write_text(json.dumps({'status': 'requesting', 'request': {'effective_api_params': actual}}))
        if damage == 'pid':
            ledger = state(control);ledger['actions'][-1]['pid'] = -1
            control.ledger.write_text(json.dumps(ledger))
        if damage == 'retry':monkeypatch.setenv('KERNELAGENT_REQUEST_RETRY_POLICY', 'per-attempt-v1')
        assert phase_policy.create_completion(None, actual, 10) == 'local-response'
        if damage == 'duplicate':phase_policy.create_completion(None, actual, 10)
    if damage == 'none':
        with control.action('model', path, api_params=params) as reservation:execute(reservation)
        assert state(control)['actions'][-1]['http_entry_authorized'] is True
        transport.assert_called_once()
    else:
        with pytest.raises(RuntimeError):
            with control.action('model', path, api_params=params) as reservation:execute(reservation)
        assert state(control)['status'] == 'held'
        assert transport.call_count == (1 if damage == 'duplicate' else 0)
