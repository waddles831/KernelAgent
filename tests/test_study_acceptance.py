"""Whole gate over synthetic GPU artifacts and real local provider/cache ledgers.

No GPU, provider network, or efficacy measurement is performed by this fixture.
"""
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kernelbench_runner.generation_control import Control, OPTIMIZATION_VERSION, PATH_ENV, SHA_ENV, sha
from kernelbench_runner.optimization_budget import derive
from kernelbench_runner.study_acceptance import audit_arm
from kernelbench_runner.timed_generation import RecordedProvider, candidate_cache, request_costs
from tests.test_task_outcome_audit import task
from tests.test_optimization_process_control import attach_owned
from scripts.recorded_gpu_preflight import admit_once
from scripts.wait_for_idle_gpu import GPUState
from utils.providers.openai_provider import OpenAIProvider


def completed_arm(tmp_path, monkeypatch):
    c, problem, gen, _, result = task(tmp_path)
    # Replace only synthetic scaffolding requests/logs with actual recorded
    # LOCAL provider/cache calls; this is never a persistent study recovery.
    replies = []
    for path in sorted(gen.glob('slot_*/generation/request_0.json')):
        replies.append(json.loads(path.read_text()));path.unlink()
    for path in (tmp_path / 'arm').glob('*.jsonl'):path.unlink()
    dataset = tmp_path / 'dataset/KernelBench/level1';dataset.mkdir(parents=True)
    (dataset / '2_problem.py').symlink_to(problem)
    c.kernelbench_path = str(tmp_path / 'dataset')
    c.output_root = str(tmp_path.parent);c.experiment_name = tmp_path.name
    c.task_ids = [2];c.task_range = None;c.timeout_protocol = 'explicit-v1'
    c.generation_timeout_s = c.optimization_timeout_s = 1000000
    c.llm_timeout_s = 600
    ceiling = derive(c, [2], max_model_input_bytes=120000)
    policy = dict(protocol=OPTIMIZATION_VERSION, gpu_id=c.gpu_id, random_seed=c.random_seed,
        cooldown_s=5, max_memory_mib=512, actions=ceiling['actions'],
        batch_timeout_s=ceiling['batch_wall_s'], max_model_input_bytes=120000,
        observed_token_cap=ceiling['logical_token_reservation'])
    policy_path = tmp_path / 'control.json';policy_path.write_text(json.dumps(policy))
    c.generation_control_path = str(policy_path);c.generation_control_sha256 = sha(policy_path)
    c.validate()
    control = Control(policy_path, sha(policy_path), sleep=lambda seconds: None,
        admit=lambda gpu, path, **kw: admit_once(gpu, path, read=lambda _: GPUState(0, 0, ()), **kw))
    control.initialize()
    with control.action('initial_admission', 'synthetic-admission'):pass
    monkeypatch.setenv(PATH_ENV, str(policy_path));monkeypatch.setenv(SHA_ENV, sha(policy_path))
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1');monkeypatch.setenv('KERNELAGENT_LLM_POLICY', 'phase-v2')
    monkeypatch.setenv('KERNELAGENT_REQUEST_RETRY_POLICY', 'single-attempt-v1')
    events = tmp_path / 'llm_request_events.jsonl';cache_events = tmp_path / 'llm_response_cache_events.jsonl'
    monkeypatch.setenv('KERNELAGENT_LLM_EVENTS', str(events))
    monkeypatch.setenv('KERNELAGENT_RESPONSE_CACHE_EVENTS', str(cache_events))
    monkeypatch.setattr('kernelbench_runner.optimization_process.control', lambda: control)
    provider = OpenAIProvider.__new__(OpenAIProvider)
    provider.base_url = c.api_base_url;provider.client = SimpleNamespace(base_url=c.api_base_url)
    def local_request(params, phase):
        control.authorize_transport(params)
        index = local_request.calls;local_request.calls += 1
        call_id = f'local_{index}'
        with events.with_name(events.stem + '_transport.jsonl').open('a') as handle:
            for stage in ('attempt_started', 'http_request_started', 'completion_finished'):
                handle.write(json.dumps(dict(call_id=call_id, stage=stage)) + '\n')
        metadata = {'transport': dict(call_id=call_id, retry_policy='single-attempt-v1', max_attempts=1,
            attempts_started=1, http_requests_started=1, sdk_max_retries=0)}
        response = SimpleNamespace(id=call_id, usage=SimpleNamespace(dict=lambda: {'total_tokens': 50}),
            choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content=replies[index]['reply']['content']))])
        return response, .01, metadata
    local_request.calls = 0;provider._request = local_request
    for index, old in enumerate(replies):
        with candidate_cache(c, 2, index):
            RecordedProvider(provider, gen / f'slot_{index}/generation').get_response(c.model,
                old['request']['messages'], phase='generation', temperature=.8 + .1 * index)
    inputs_path = gen / 'inputs.json';inputs = json.loads(inputs_path.read_text())
    inputs['config'] = asdict(c);inputs_path.write_text(json.dumps(inputs))
    state = json.loads((gen / 'result.json').read_text());state['request_costs'] = request_costs(gen)
    (gen / 'result.json').write_text(json.dumps(state))
    from kernelbench_runner.optimization_process import run
    def owned(command, *, report_path, **kwargs):
        return attach_owned(SimpleNamespace(returncode=0, stdout='', stderr=''), report_path)
    monkeypatch.setattr('utils.owned_subprocess.run', owned)
    for index in range(2):
        verify = gen / f'slot_{index}/verification'
        run(None, ['synthetic-test'], kind='optimization_verification', directory=verify / 'controlled_processes',
            inputs=(verify / 'kernel.py', verify / 'test_kernel.py'), timeout=10, owned_cleanup=True)
        with control.action('candidate_measurement', gen / f'slot_{index}/measurement'):pass
    with control.action('final_evaluation', result['artifacts']['kernelagent_benchmark_result']):pass
    control.complete()
    config_path = tmp_path / 'config.json';config_path.write_text(json.dumps(asdict(c)))
    (tmp_path / 'task_results.jsonl').write_text(json.dumps(result) + '\n')
    task_row = dict(task_id=2, task_dir=str(tmp_path), generation_dir=str(gen), problem=str(problem), problem_sha256=sha(problem))
    inventory = tmp_path / 'inventory.json';inventory.write_text(json.dumps(dict(protocol='arm-task-inventory-v1',
        config=asdict(c), run_root=str(tmp_path), tasks=[task_row])))
    index = tmp_path / 'dataset.json';index.write_text(json.dumps(dict(protocol='frozen-l1-task-index-v1',
        dataset_root=str(c.resolved_kernelbench_root()), tasks=[{k: task_row[k] for k in ('task_id', 'problem', 'problem_sha256')}])))
    manifest = dict(protocol='bounded-arm-acceptance-v1', run_root=str(tmp_path), max_model_input_bytes=120000)
    for name, path in [('config', config_path), ('policy', policy_path), ('task_inventory', inventory), ('dataset_index', index)]:
        manifest[name] = dict(path=str(path), sha256=sha(path))
    path = tmp_path / 'acceptance.json';path.write_text(json.dumps(manifest))
    return path


def test_whole_gate_joins_real_auditors_without_gpu_or_network(tmp_path, monkeypatch):
    path = completed_arm(tmp_path, monkeypatch)
    result = audit_arm(path, sha(path))
    assert result['artifact_validated'] and result['task_ids'] == [2]
    assert result['full_release'] is False and result['transport']['new_local_http_requests'] == 2


@pytest.mark.parametrize('damage', ['dataset', 'held', 'extra_http', 'unbudgeted_gpu', 'manifest', 'hidden_verification', 'held_action'])
def test_whole_gate_refuses_any_broken_component(tmp_path, monkeypatch, damage):
    path = completed_arm(tmp_path, monkeypatch);expected = sha(path)
    if damage == 'dataset':(tmp_path / '2_problem.py').write_text('wrong dataset')
    elif damage == 'held':
        ledger = tmp_path / 'control.ledger.json';data = json.loads(ledger.read_text());data['status'] = 'held'
        ledger.write_text(json.dumps(data))
    elif damage == 'extra_http':(tmp_path / 'extra.jsonl').write_text('{"stage":"http_request_started","call_id":"extra"}\n')
    elif damage == 'unbudgeted_gpu':
        ledger = json.loads((tmp_path / 'control.ledger.json').read_text())
        source = Path(next(row['evidence'] for row in ledger['actions'] if row['kind'] == 'optimization_verification'))
        (source.parent / 'extra.json').write_text(source.read_text())
    elif damage == 'manifest':path.write_text('{}')
    elif damage in ('hidden_verification', 'held_action'):
        ledger_path = tmp_path / 'control.ledger.json';ledger = json.loads(ledger_path.read_text())
        if damage == 'held_action':ledger['actions'][-1]['status'] = 'held'
        else:
            index = next(i for i, row in enumerate(ledger['actions']) if row['kind'] == 'optimization_verification')
            removed = ledger['actions'].pop(index);Path(removed['evidence']).unlink()
            ledger['counts']['optimization_verification'] -= 1
            for ordinal, row in enumerate(ledger['actions']):row['ordinal'] = ordinal
        ledger_path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError):audit_arm(path, expected)
