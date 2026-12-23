"""Synthetic artifact audit fixtures; no model calls/GPU correctness claims."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from kernel_memory.features import extract_task_features, compatibility_from_environment
from kernel_memory.initial_source_plan import build_plan, VERSION
from kernel_memory.ownership import create_owner
from kernelbench_runner.adapter import wrap_kernel_as_modelnew
from kernelbench_runner.fairness import PRECISION_INSTRUCTION
from kernelbench_runner.project_test import build_kernelagent_test_from_path
from kernelbench_runner.timed_generation import execute, save, digest, request_costs
from triton_kernel_agent.prompt_manager import PromptManager
from scripts.audit_timed_generation import audit
from tests.test_memory_generation import _PROBLEM
from tests.test_timed_generation import config, complete_payload, CODE


def fixture(tmp_path, *, source=True, malformed=False, held=False, repair=None, static_invalid=False,
            paired=False, pair_from=None, arm_name='arm'):
    problem = tmp_path / '2_problem.py'
    problem.write_text(_PROBLEM)
    c = config(tmp_path, model='deepseek-flash', candidate_count=2, search_budget=2 if repair else 1,
               experiment_name=arm_name, output_root=str(tmp_path), llm_retry_policy='single-attempt-v1',
               api_base_url='https://api.deepseek.com')
    if paired:
        c.generation_pair_cache_dir, c.generation_pair_id = str(tmp_path / 'paired'), 'r01'
    store = bridge = None
    if source:
        memory = tmp_path / 'arm/memory'
        memory.mkdir(parents=True)
        create_owner(memory, 'own', 'arm')
        original = tmp_path / 'arm/kernels/001/kernel_function.py'
        original.parent.mkdir(parents=True)
        original.write_text(CODE)
        compatibility = compatibility_from_environment(gpu_name='synthetic-gpu', torch_version='test', triton_version='test')
        record = {'kind': 'task_result', 'record_id': 't1', 'task_id': 1, 'memory_namespace_id': 'own',
                  'verification_passed': True, 'verification_contract': 'semantic-v3',
                  'invocation_protocol': 'explicit-state-v1', 'compatibility': compatibility,
                  'task_features': {'op_hints': ['relu']}, 'code_evidence': {'sha256': digest(CODE)},
                  'artifacts': {'kernel_function': str(original)}}
        (memory / 'task_results.jsonl').write_text(json.dumps(record) + '\n')
        store = SimpleNamespace(directory=memory, namespace_id='own', read_task_results=lambda: [
            json.loads(line) for line in (memory / 'task_results.jsonl').read_text().splitlines()])
        c.memory_mode, c.memory_protocol = 'continual', 'quality-v5'
        c.memory_namespace_id, c.memory_dir = 'own', str(memory)
        c.memory_initial_source_protocol = 'initial-source-slot-v1'
        bridge = SimpleNamespace(enabled=True, phase='generation', store=store, config=c.memory_config(),
            task_id=2, compatibility=compatibility, task_features=extract_task_features(problem))
    plan = build_plan(bridge, 2, protocol=VERSION if source else 'off',
                      verification_contract=c.evaluation_protocol, invocation_protocol=c.invocation_protocol)
    test = build_kernelagent_test_from_path(problem, seed=c.random_seed, evaluation_protocol=c.evaluation_protocol,
        invocation_protocol=c.invocation_protocol, num_correct_trials=c.num_correct_trials)
    prompt = PromptManager().render_kernel_generation_prompt(problem_description=problem.read_text(),
        test_code=test, no_cusolver=False, retrieval_context=None)
    directory = tmp_path / ('out' if arm_name == 'arm' else 'out_' + arm_name)
    inputs = dict(task_id=2, problem_path=str(problem), problem_sha256=digest(problem.read_text()),
        test_code=test, retrieval_context=None, prompt=prompt, no_cusolver=False, config=asdict(c),
        task_features=bridge.task_features if bridge else None, compatibility=bridge.compatibility if bridge else None)
    cache_events = []

    def generate(index):
        folder = directory / f'slot_{index}/generation'
        folder.mkdir(parents=True)
        code = (CODE + f'# independent draw {index}\n').strip()
        if static_invalid:
            code = 'def other(x):\n    return x'
        raw = 'no code' if malformed else '```python\n' + code + '```'
        reply = {'content': raw, 'usage': {'total_tokens': 50}, 'finish_reason': 'stop',
                 'request_metadata': {'transport': {'call_id': f'call{index}', 'retry_policy': 'single-attempt-v1',
                    'max_attempts': 1, 'attempts_started': 1, 'http_requests_started': 1, 'sdk_max_retries': 0}}}
        messages = [{'role': 'user', 'content': prompt}]
        packet = {'model': c.model, 'messages': messages,
                  'settings': {'phase': 'generation', 'temperature': .8 + .1 * index},
                  'effective_api_params': {'model': c.model, 'messages': [{'role': 'system', 'content': PRECISION_INSTRUCTION}] + messages,
                                           'max_tokens': 65536, 'reasoning_effort': 'low'},
                  'cache_directory': str(Path(c.response_cache_dir).resolve() / 'timed_all/task_2' / f'slot_{index}')}
        if paired:
            import hashlib
            root = Path(c.generation_pair_cache_dir).resolve() / c.generation_pair_id
            cache = root / 'timed_all/task_2' / f'slot_{index}/generation/draw_0'
            key = hashlib.sha256(json.dumps({'version': 1, 'endpoint': c.api_base_url, 'provider': 'openai',
                'params': packet['effective_api_params']}, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            packet.update(cache_directory=str(cache), paired_origin=str(cache / (key + '.pair_origin.json')),
                paired_scope={'protocol': 'replicate-task-slot-request-pair-v1', 'pair_id': c.generation_pair_id,
                    'pair_root': str(root), 'task_id': 2, 'slot_index': index, 'phase': 'generation', 'draw_index': 0})
            if pair_from:
                reply = json.loads((pair_from / f'slot_{index}/generation/request_0.json').read_text())['reply']
        save(folder / 'request_0.json', {'status': 'returned', 'request': packet, 'reply': reply})
        event = {'cache_hit': bool(pair_from), 'request_metadata': [reply['request_metadata']]}
        if paired:
            event['cache_key'] = key
        cache_events.append(event)
        return {'source': None if malformed else code, 'raw': raw, 'usage': reply['usage'], 'finish_reason': 'stop'}

    def verify(index, code, repairs):
        folder = directory / f'slot_{index}/verification'
        folder.mkdir(parents=True)
        observations = [{'status': 'returned', 'success': not (repair and index == 0),
             'candidate_sha256': digest(code), 'stdout': '', 'stderr': '', 'violation': None}]
        repaired = 0
        passed = True
        if static_invalid and index == 0:
            observations = []
            passed = False
        if repair and index == 0:
            repaired = 1
            request_folder = folder / 'requests'
            request_folder.mkdir()
            revised = (code + '\n# repaired').strip()
            raw = 'not code' if repair == 'malformed' else '```python\n' + revised + '\n```'
            messages = [{'role': 'user', 'content': 'synthetic refinement prompt'}]
            reply = {'content': raw, 'usage': {'total_tokens': 25}, 'finish_reason': 'stop',
                'request_metadata': {'transport': {'call_id': 'repair0', 'retry_policy': 'single-attempt-v1',
                    'max_attempts': 1, 'attempts_started': 1, 'http_requests_started': 1, 'sdk_max_retries': 0}}}
            packet = {'model': c.model, 'messages': messages, 'settings': {'phase': 'refinement'},
                'cache_directory': str(Path(c.response_cache_dir).resolve() / 'timed_all/task_2/slot_0'),
                'effective_api_params': {'model': c.model, 'messages': [{'role': 'system', 'content': PRECISION_INSTRUCTION}] + messages,
                                         'max_tokens': 32768, 'reasoning_effort': 'low'}}
            save(request_folder / 'request_0.json', {'status': 'returned', 'request': packet, 'reply': reply})
            cache_events.append({'cache_hit': False, 'request_metadata': [reply['request_metadata']]})
            if repair == 'malformed':
                passed = False
            else:
                code = revised
                observations.append({'status': 'returned', 'success': True,
                    'candidate_sha256': digest(code), 'stdout': '', 'stderr': '', 'violation': None})
        if observations:
            (folder / 'kernel.py').write_text(code)
            (folder / 'test_kernel.py').write_text(test)
            save(folder / 'verification_passes.json', observations)
        return {'success': passed, 'source': code, 'error': '' if passed else 'Malformed LLM kernel response', 'history': [],
                'refinement_requests_started': repaired, 'verification_passes_started': len(observations),
                'verification_contract': c.evaluation_protocol, 'invocation_protocol': c.invocation_protocol,
                'verification_test_sha256': digest(test)}

    def measure(index, code):
        if held:
            raise RuntimeError('synthetic infrastructure hold before process launch')
        folder = directory / f'slot_{index}/measurement'
        folder.mkdir(parents=True)
        candidate, output = folder / 'ModelNew.py', folder / 'evaluation.json'
        candidate.write_text(wrap_kernel_as_modelnew(problem.read_text(), code, invocation_protocol=c.invocation_protocol))
        payload = complete_payload(c, problem, candidate)
        save(output, payload)
        command = [sys.executable, '-m', 'kernelbench_runner.evaluate_one', '--problem', str(problem),
            '--modelnew', str(candidate), '--output', str(output), '--seed', str(c.random_seed),
            '--num-correct-trials', str(c.num_correct_trials), '--warmup-ms', str(c.benchmark_warmup_ms),
            '--rep-ms', str(c.benchmark_rep_ms), '--gpu-lock-id', str(c.gpu_id),
            '--benchmark-cache-policy', c.benchmark_cache_policy, '--evaluation-protocol', c.evaluation_protocol,
            '--invocation-protocol', c.invocation_protocol, '--allow-tf32', '0']
        for arch in c.gpu_arch:
            command.extend(['--gpu-arch', arch])
        save(folder / 'process.json', {'pid': 20001 + index, 'status': 'terminal', 'exit_code': 0, 'command': command})
        return {'qualified': True, 'candidate_latency_ms': payload['candidate_latency_ms'],
                'evaluation': payload, 'elapsed_s': 1., 'evidence_path': str(output)}

    state = execute(plan, directory, search_budget=c.search_budget, generate=generate, verify=verify, measure=measure, inputs=inputs)
    state['request_costs'] = request_costs(directory)
    save(directory / 'result.json', state)
    events_path = tmp_path / arm_name / 'llm_response_cache_events.jsonl'
    events_path.parent.mkdir(parents=True, exist_ok=True)
    events_path.write_text(''.join(json.dumps(event) + '\n' for event in cache_events))
    (events_path.with_name('llm_request_events_transport.jsonl')).write_text(''.join(
        json.dumps({'call_id': event['request_metadata'][0]['transport']['call_id'], 'stage': stage}) + '\n'
        for event in cache_events if not event['cache_hit'] for stage in ('attempt_started', 'http_request_started', 'completion_finished')))
    if paired and not pair_from:
        from kernelbench_runner.paired_generation_cache import file_sha, call_rows
        for index in range(c.candidate_count):
            request_path = directory / f'slot_{index}/generation/request_0.json'
            raw = json.loads(request_path.read_text());packet = raw['request']
            origin = Path(packet['paired_origin']);cache = origin.parent;cache.mkdir(parents=True)
            key = origin.name.removesuffix('.pair_origin.json')
            entry = cache / (key + '.json');save(entry, {'cache_key': key, 'responses': [raw['reply']]})
            attempt = cache / (key + '.pair_attempt.json')
            save(attempt, {'status': 'completed', 'cache_key': key, 'producer_request': str(request_path)})
            event = cache_events[index]
            transport = events_path.with_name('llm_request_events_transport.jsonl')
            proof = {'protocol': 'replicate-task-slot-request-pair-v1', 'cache_key': key,
                'cache_entry_sha256': file_sha(entry), 'producer_request': str(request_path),
                'producer_request_sha256': file_sha(request_path), 'attempt_sha256': file_sha(attempt),
                'producer_cache_event_path': str(events_path), 'producer_cache_event': event,
                'producer_transport_path': str(transport),
                'producer_transport_events': call_rows(transport, raw['reply']['request_metadata']['transport']['call_id'])}
            save(origin, proof)
    return directory, c, problem, store


@pytest.mark.parametrize('source,malformed,held', [(True, False, False), (False, False, False),
    (True, True, False), (False, True, False), (True, False, True)])
def test_complete_negative_and_partial_artifacts_are_distinguished(tmp_path, source, malformed, held):
    args = fixture(tmp_path, source=source, malformed=malformed, held=held)
    directory, c, problem, store = args
    result = audit(directory, c, problem, store=store)
    assert result['passed'], result['issues']
    assert result['complete'] is not held
    assert result['coverage']['source_slots'] == int(source)


@pytest.mark.parametrize('repair', ['valid', 'malformed'])
def test_refinement_replies_back_final_code_and_preserve_malformed_repair(tmp_path, repair):
    directory, c, problem, store = fixture(tmp_path, repair=repair)
    result = audit(directory, c, problem, store=store)
    assert result['passed'] and result['complete'], result['issues']


def test_structural_rejection_is_distinct_from_unrecorded_verification(tmp_path):
    directory, c, problem, store = fixture(tmp_path, static_invalid=True)
    result = audit(directory, c, problem, store=store)
    assert result['passed'] and result['complete'], result['issues']


def test_paired_producer_and_consumer_pass_audit_without_fake_http_credit(tmp_path):
    producer, c, problem, _ = fixture(tmp_path, source=False, paired=True)
    first = audit(producer, c, problem)
    assert first['passed'], first['issues']
    assert first['completed_model_records_new_http_requests'] == 2
    consumer, c2, problem, _ = fixture(tmp_path, source=False, paired=True, pair_from=producer, arm_name='consumer')
    second = audit(consumer, c2, problem)
    assert second['passed'] and second['complete'], second['issues']
    assert second['completed_model_records_new_http_requests'] == 0 and second['paired_replayed_records'] == 2
    assert (tmp_path / 'consumer/llm_request_events_transport.jsonl').read_text() == ''
    request = consumer / 'slot_0/generation/request_0.json'
    value = json.loads(request.read_text());value['request']['paired_scope']['pair_id'] = 'wrong-repeat';save(request, value)
    assert not audit(consumer, c2, problem)['passed']


@pytest.mark.parametrize('mutation', ['winner', 'slot', 'source_hash', 'source_artifact', 'seed', 'verification',
    'test', 'measurement', 'command', 'nonterminal', 'cached', 'shared_cache', 'prompt', 'effective_request',
    'tokens', 'retry', 'extra_request', 'extra_seed', 'extra_process', 'owner', 'extra_http', 'missing_http', 'unbacked_final'])
def test_tampering_cannot_pass_raw_evidence_audit(tmp_path, mutation):
    directory, c, problem, store = fixture(tmp_path)
    master = directory / 'result.json'
    state = json.loads(master.read_text())
    path = None
    if mutation == 'winner':
        state['selected_index'] = 1
    elif mutation == 'slot':
        state['slots'].pop()
    elif mutation == 'source_hash':
        state['slots'][1]['source_execution']['source_sha256'] = 'wrong'
    elif mutation == 'source_artifact':
        Path(store.read_task_results()[0]['artifacts']['kernel_function']).write_text('changed')
    elif mutation == 'seed':
        (directory / 'seed_0.py').write_text('changed')
    elif mutation == 'unbacked_final':
        revised = state['slots'][0]['final_source'] + '\n# unbacked'
        state['slots'][0].update(final_source=revised, candidate_sha256=digest(revised))
        state['slots'][0]['verification']['source'] = revised
    elif mutation == 'verification':
        path = directory / 'slot_0/verification/verification_passes.json'
        value = json.loads(path.read_text());value[-1]['success'] = False
    elif mutation == 'test':
        (directory / 'slot_0/verification/test_kernel.py').write_text('pass')
    elif mutation in ('measurement', 'nonterminal', 'command'):
        path = directory / ('slot_0/measurement/evaluation.json' if mutation == 'measurement' else 'slot_0/measurement/process.json')
        value = json.loads(path.read_text())
        if mutation == 'measurement':value['candidate_latency_ms'] = .00001
        elif mutation == 'nonterminal':value['status'] = 'running'
        else:value['command'][value['command'].index('--seed') + 1] = '999'
    elif mutation == 'cached':
        path = tmp_path / 'arm/llm_response_cache_events.jsonl'
        value = json.loads(path.read_text());value['cache_hit'] = True
    elif mutation in ('shared_cache', 'prompt', 'effective_request', 'retry'):
        path = directory / 'slot_0/generation/request_0.json'
        value = json.loads(path.read_text())
        if mutation == 'shared_cache':value['request']['cache_directory'] = c.response_cache_dir
        elif mutation == 'prompt':value['request']['messages'][0]['content'] = 'changed'
        elif mutation == 'effective_request':value['request']['effective_api_params']['max_tokens'] = 1
        else:value['reply']['request_metadata']['transport']['http_requests_started'] = 2
    elif mutation == 'tokens':
        state['request_costs']['known_observed_tokens'] = 1
    elif mutation == 'extra_http':
        with (tmp_path / 'arm/llm_request_events_transport.jsonl').open('a') as handle:
            handle.write(json.dumps({'call_id': 'call0', 'stage': 'http_request_started'}) + '\n')
    elif mutation == 'missing_http':
        (tmp_path / 'arm/llm_request_events_transport.jsonl').unlink()
    elif mutation == 'extra_request':
        (directory / 'slot_1/generation').mkdir()
        (directory / 'slot_1/generation/request_0.json').write_text('{}')
    elif mutation == 'extra_seed':
        (directory / 'seed_2.py').write_text(CODE)
    elif mutation == 'extra_process':
        (directory / 'slot_2/measurement').mkdir(parents=True)
        (directory / 'slot_2/measurement/process.json').write_text('{}')
    elif mutation == 'owner':
        path = Path(store.directory) / 'memory_owner.json'
        value = json.loads(path.read_text());value['origin_experiment_name'] = 'foreign'
    save(master, state)
    if path:
        if mutation == 'cached':
            path.write_text(json.dumps(value) + '\n')
        else:
            save(path, value)
    result = audit(directory, c, problem, store=store)
    assert not result['passed'] and result['issues']
