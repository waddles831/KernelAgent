"""Read-only audit of raw timed generation evidence; no GPU/provider requests."""
import argparse
from dataclasses import asdict
import hashlib
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

from kernelbench_runner.adapter import wrap_kernel_as_modelnew
from kernelbench_runner.completion import completed_evaluation
from kernelbench_runner.config import COMMON_START_OPTIMIZER_ADOPTION, RunnerConfig
from kernelbench_runner.fairness import PRECISION_INSTRUCTION, validate_fp32_source
from kernelbench_runner.project_test import build_kernelagent_test_from_path
from kernel_memory.initial_source_plan import build_plan, VERSION
from kernel_memory.features import extract_task_features
from triton_kernel_agent.agent import TritonKernelAgent
from triton_kernel_agent.prompt_manager import PromptManager
from triton_kernel_agent.worker import VerificationWorker

PROTOCOL = 'timed-generation-artifact-audit-v1'


def audit(directory, config, problem, *, store=None):
    """Audit completed or interrupted batches without promoting partial evidence.

    An integrity pass on a held batch is not completed coverage. Raw input,
    provider-call/effective HTTP parameters, cache, verification, process and
    measurement artifacts must agree. This does not attest arbitrary code,
    certify useful transfer, or infer compilation/dollar cost.
    """
    directory = Path(directory).resolve()
    problem = Path(problem).resolve()
    bindings = {}
    issues = []
    coverage = {'planned': 0, 'verified': 0, 'timed': 0, 'source_slots': 0}
    state = {}
    new_http = replayed = 0

    def bind(path):
        path = Path(path).resolve()
        raw = path.read_bytes()
        bindings[str(path)] = hashlib.sha256(raw).hexdigest()
        return raw

    def read(path):
        return json.loads(bind(path))

    def check(condition, message):
        if not condition:
            raise ValueError(message)

    def sha(source):
        return hashlib.sha256(source.encode()).hexdigest()

    def extract(raw):
        return TritonKernelAgent._extract_code_from_response(
            SimpleNamespace(logger=logging.getLogger('timed_audit')), raw,
            prefer_kernel_function=True)

    try:
        config.validate()
        check(config.generation_selection_protocol == 'timed-all-v1', 'Config does not enable timed selection')
        state = read(directory / 'result.json')
        inputs = read(directory / 'inputs.json')
        reference = bind(problem).decode()
        check(state['protocol'] == 'timed-all-v1' and state['status'] in ('completed', 'held', 'running'),
              'Foreign generation protocol/status')
        complete = state['status'] == 'completed'
        check(inputs['config'] == asdict(config), 'Runtime config mismatch')
        check(inputs['problem_path'] == str(problem) and inputs['problem_sha256'] == sha(reference), 'Problem binding mismatch')
        task = inputs['task_id']
        check(type(task) is int and task >= 1, 'Invalid target task ID')
        test = build_kernelagent_test_from_path(problem, seed=config.random_seed,
            evaluation_protocol=config.evaluation_protocol, num_correct_trials=config.num_correct_trials,
            invocation_protocol=config.invocation_protocol)
        check(inputs['test_code'] == test, 'Target test code changed')
        prompt = PromptManager().render_kernel_generation_prompt(
            problem_description=reference, test_code=test, no_cusolver=inputs['no_cusolver'],
            retrieval_context=inputs['retrieval_context'])
        check(inputs['prompt'] == prompt, 'Generation prompt does not match inputs/template')
        enabled = config.memory_initial_source_protocol == 'initial-source-slot-v1'
        bridge = None
        if enabled:
            check(store is not None and store.namespace_id == config.memory_namespace_id,
                  'Source audit requires actual owned store')
            owner = read(Path(store.directory) / 'memory_owner.json')
            check(owner['origin_experiment_name'] == config.experiment_name
                  and Path(config.memory_dir).resolve() == Path(store.directory).resolve(), 'Source owner/arm path mismatch')
            static = extract_task_features(problem)
            check(all(inputs['task_features'].get(key) == static[key] for key in ('source_sha256', 'op_hints')),
                  'Source ranking uses wrong target task features')
            for filename in ('task_results.jsonl',):
                path = Path(store.directory) / filename
                if path.exists():
                    bind(path)
            bridge = SimpleNamespace(enabled=True, phase='generation', store=store,
                config=config.memory_config(), task_id=task,
                compatibility=inputs['compatibility'], task_features=inputs['task_features'])
        plan = build_plan(bridge, config.candidate_count, protocol=VERSION if enabled else 'off',
                          verification_contract=config.evaluation_protocol,
                          invocation_protocol=config.invocation_protocol)
        check(state['plan'] == plan, 'Source qualification/ranking plan differs from owned evidence')
        source = plan['source_candidate']
        if source:
            record = next(r for r in store.read_task_results() if r['record_id'] == source['source_execution']['source_record_id'])
            check(bind(record['artifacts']['kernel_function']).decode() == source['source'], 'Owned source artifact changed')
        n = config.candidate_count
        m = plan['model_seed_count']
        budget = {'candidate_slots': n, 'model_seed_requests_max': m,
                  'refinement_requests_max': m * (config.search_budget - 1),
                  'verification_attempts_max': m * config.search_budget + int(source is not None),
                  'measurement_processes_max': n}
        check(state['budget'] == budget, 'Candidate/request/verification reservations changed')
        slots = state['slots']
        check(len(slots) == n and [s['candidate_index'] for s in slots] == list(range(n)), 'Slot coverage/index changed')
        coverage['planned'] = n
        cache_path = config.resolved_output_root() / config.experiment_name / 'llm_response_cache_events.jsonl'
        events = [json.loads(line) for line in bind(cache_path).decode().splitlines() if line.strip()] if cache_path.exists() else []
        transport_path = cache_path.with_name('llm_request_events_transport.jsonl')
        transport_events = [json.loads(line) for line in bind(transport_path).decode().splitlines() if line.strip()] if transport_path.exists() else []
        request_count = tokens = unknown = verified = measured = 0
        expected_requests = set()
        expected_measures = set()
        expected_seeds = set()
        generation_starts = sum(s['status'] != 'planned' for s in slots if s['candidate_origin'] == 'model_generated')

        def request(path, index, phase):
            nonlocal request_count, tokens, unknown, new_http, replayed
            expected_requests.add(path.resolve())
            value = read(path)
            request_count += 1
            packet = value['request']
            check(packet['model'] == config.model and packet['settings']['phase'] == phase, 'Request model/phase changed')
            expected_cache = Path(config.response_cache_dir).resolve() / 'timed_all' / f'task_{task}' / f'slot_{index}'
            if config.generation_pair_id:
                draw = int(path.stem.split('_')[-1])
                root = Path(config.generation_pair_cache_dir).resolve() / config.generation_pair_id
                expected_cache = root / 'timed_all' / f'task_{task}' / f'slot_{index}' / phase / f'draw_{draw}'
                check(packet['paired_scope'] == {'protocol': 'replicate-task-slot-request-pair-v1',
                      'pair_id': config.generation_pair_id, 'pair_root': str(root), 'task_id': task,
                      'slot_index': index, 'phase': phase, 'draw_index': draw}, 'Paired replicate/task/slot/draw scope mismatch')
            else:
                check(not packet.get('paired_scope'), 'Unconfigured shared paired replay')
            check(packet['cache_directory'] == str(expected_cache), 'Shared/foreign candidate cache directory')
            api = packet['effective_api_params']
            check(isinstance(api, dict) and api['model'] == config.model and api.get('n', 1) == 1, 'Missing/changed effective API request')
            check(api['messages'] == [{'role': 'system', 'content': PRECISION_INSTRUCTION}] + packet['messages'], 'Provider message transformation changed')
            if config.model.startswith('deepseek'):
                check('temperature' not in api and api['max_tokens'] == (65536 if phase == 'generation' else 32768),
                      'DeepSeek effective sampling/token budget changed')
            if phase == 'generation':
                check(packet['messages'] == [{'role': 'user', 'content': prompt}], 'Generation messages changed')
                check(packet['settings']['temperature'] == .8 + index * .1, 'Model slot settings shifted')
            if value['status'] != 'returned':
                unknown += 1
                check(not complete, 'Completed batch contains unfinished/failed request')
                return None
            reply = value['reply']
            usage = reply.get('usage') or {}
            total = usage.get('total_tokens')
            if type(total) is not int or total < 0:
                unknown += 1
                check(not complete, 'Completed batch contains unknown usage')
            else:
                tokens += total
            transport = (reply.get('request_metadata') or {}).get('transport') or {}
            if config.llm_retry_policy == 'single-attempt-v1':
                check(transport.get('retry_policy') == 'single-attempt-v1'
                      and transport.get('max_attempts') == transport.get('attempts_started') == transport.get('http_requests_started') == 1
                      and transport.get('sdk_max_retries') == 0, 'Single-attempt transport proof missing/changed')
            call_id = transport.get('call_id')
            check(call_id, 'Provider transport call ID missing')
            matched = [event for event in events if any(
                (meta or {}).get('transport', {}).get('call_id') == call_id for meta in event.get('request_metadata', []))]
            check(len(matched) == 1, 'Cache event missing/ambiguous')
            raw = [event for event in transport_events if event.get('call_id') == call_id]
            new_http += sum(event['stage'] == 'http_request_started' for event in raw)
            if config.generation_pair_id:
                from kernelbench_runner.paired_generation_cache import verify_origin
                origin_path = packet['paired_origin']
                origin = verify_origin(origin_path, api, expected_cache, reply, packet['paired_scope'])
                check(matched[0].get('cache_key') == origin['cache_key'], 'Paired local cache event key changed')
                bind(origin_path)
                for key in ('producer_request', 'producer_transport_path', 'producer_cache_event_path'):
                    bind(origin[key])
                bind(expected_cache / (origin['cache_key'] + '.json'))
                bind(expected_cache / (origin['cache_key'] + '.pair_attempt.json'))
                if matched[0]['cache_hit']:
                    replayed += 1
                    check(not raw and Path(origin['producer_request']).resolve() != path.resolve(), 'Replayed sample has new/own HTTP work')
                    raw = origin['producer_transport_events']
                else:
                    check(Path(origin['producer_request']).resolve() == path.resolve(), 'Fresh draw claims a different producer')
            else:
                check(matched[0]['cache_hit'] is False, 'Independent draw found replay')
            check(sum(event['stage'] == 'http_request_started' for event in raw) == transport.get('http_requests_started')
                  and sum(event['stage'] == 'attempt_started' for event in raw) == transport.get('attempts_started')
                  and sum(event['stage'] == 'completion_finished' for event in raw) == 1,
                  'Raw HTTP/attempt/completion events disagree with transport summary')
            if config.llm_retry_policy == 'single-attempt-v1':
                check(not any(event['stage'] == 'retry_scheduled' for event in raw), 'Unexpected retry event')
            return reply

        for index, slot in enumerate(slots):
            owned = source is not None and index == n - 1
            check(slot['candidate_origin'] == ('qualified_memory_source' if owned else 'model_generated'), 'Candidate origin changed')
            check(slot['refinement_budget'] == (0 if owned else config.search_budget - 1), 'Source/model refinement budget changed')
            folder = directory / f'slot_{index}'
            if owned:
                coverage['source_slots'] += 1
                execution = dict(source['source_execution'], protocol='initial-source-slot-v1')
                observed_execution = slot['source_execution']
                check({k: observed_execution.get(k) for k in execution if k != 'outcome'} ==
                      {k: v for k, v in execution.items() if k != 'outcome'}, 'Source execution provenance mismatch')
                check(slot['seed_source'] == source['source'], 'Source seed changed')
                check(not (folder / 'generation').exists(), 'Source slot made a generation request')
            else:
                check(slot.get('source_execution') is None, 'Model slot claims physical source execution')
                path = folder / 'generation/request_0.json'
                if path.exists():
                    reply = request(path, index, 'generation')
                    if 'generation' in slot:
                        check(reply is not None and slot['generation']['raw'] == reply['content']
                              and slot['generation']['usage'] == reply['usage']
                              and slot['generation']['finish_reason'] == reply['finish_reason'], 'Generation reply/usage changed')
                        check(slot['seed_source'] == slot['generation']['source'] == extract(reply['content']), 'Extracted seed changed')
                elif complete or slot['status'] not in ('planned', 'requesting'):
                    raise ValueError('Missing model request evidence')
            seed = slot.get('seed_source')
            seed_path = directory / f'seed_{index}.py'
            repair_empty = (config.memory_verified_adoption_protocol == COMMON_START_OPTIMIZER_ADOPTION
                            and slot['refinement_budget'] and slot.get('generation') is not None)
            if seed_path.exists() and (seed or repair_empty):
                seed = seed or ''
                expected_seeds.add(seed_path.resolve())
                check(bind(seed_path).decode() == seed and slot['seed_sha256'] == sha(seed), 'Saved seed/hash mismatch')
            elif complete and (seed or repair_empty):
                raise ValueError('Completed slot omitted saved seed')
            if complete:
                check(slot['status'] in ('malformed_response', 'target_verification_failed',
                                         'target_verification_timeout', 'target_measurement_failed', 'passed'),
                      'Incomplete slot hidden in completed batch')
            verification = slot.get('verification')
            if complete and seed_path.exists():
                check(isinstance(verification, dict), 'Completed candidate omitted verification evidence')
            passes_path = folder / 'verification/verification_passes.json'
            observations = read(passes_path) if passes_path.exists() else []
            refinements = sorted((folder / 'verification/requests').glob('request_*.json'),
                                 key=lambda p: int(p.stem.split('_')[-1]))
            check(len(refinements) <= slot['refinement_budget'], 'Too many refinements/source repair')
            check([p.name for p in refinements] == [f'request_{i}.json' for i in range(len(refinements))], 'Refinement request indices changed')
            expected_final = seed
            for path in refinements:
                reply = request(path, index, 'refinement')
                if reply:
                    proposed = extract(reply['content'])
                    malformed = VerificationWorker._validate_kernel_candidate(None, proposed)
                    if not malformed:
                        expected_final = proposed
            check(len(observations) <= slot['refinement_budget'] + 1, 'Verification cap exceeded')
            if verification:
                verified += 1
                coverage['verified'] += 1
                final = slot['final_source']
                check(final == expected_final, 'Final candidate not backed by seed/refinement replies')
                check(slot['candidate_sha256'] == sha(final) and verification['source'] == final, 'Final candidate/hash mismatch')
                check(not owned or final == seed, 'Source was modified/refined')
                check(verification['refinement_requests_started'] == len(refinements)
                      and verification['verification_passes_started'] == len(observations), 'Verification/repair counters changed')
                check(verification['verification_contract'] == config.evaluation_protocol
                      and verification['invocation_protocol'] == config.invocation_protocol
                      and verification['verification_test_sha256'] == sha(test), 'Verification contract changed')
                if observations:
                    check(bind(folder / 'verification/test_kernel.py').decode() == test, 'Executed target test changed')
                    check(bind(folder / 'verification/kernel.py').decode() == final, 'Verified kernel file changed')
                else:
                    malformed = VerificationWorker._validate_kernel_candidate(None, seed)
                    check(malformed and (not refinements or repair_empty) and verification['success'] is False
                          and 'Malformed LLM kernel response' in verification['error'],
                          'Verification was skipped without a structural rejection')
                if verification['success']:
                    check(observations and observations[-1]['status'] == 'returned'
                          and observations[-1]['success'] is True
                          and observations[-1]['candidate_sha256'] == sha(final), 'Verification success lacks final-code observation')
                elif complete:
                    timed_out = verification.get('candidate_timeout', False)
                    check(slot['status'] == ('target_verification_timeout' if timed_out else 'target_verification_failed'),
                          'Failed verification promoted')
                    if timed_out:
                        from utils.owned_subprocess import verify as verify_cleanup
                        check(observations and observations[-1].get('timed_out') is True,
                              'Timeout lacks verification observation')
                        verify_cleanup(observations[-1]['owned_cleanup'])
            process_path = folder / 'measurement/process.json'
            if process_path.exists():
                expected_measures.add(process_path.resolve())
                process = read(process_path)
                check(type(process['pid']) is int and process['pid'] > 0, 'Measurement PID missing')
                if process['status'] != 'terminal':
                    check(not complete, 'Nonterminal measurement selected')
                    continue
                if process['exit_code'] != 0:
                    check(not complete, 'Failed measurement process in completed batch')
                    continue
                candidate = folder / 'measurement/ModelNew.py'
                output = folder / 'measurement/evaluation.json'
                expected_command = [sys.executable, '-m', 'kernelbench_runner.evaluate_one', '--problem', str(problem),
                    '--modelnew', str(candidate), '--output', str(output), '--seed', str(config.random_seed),
                    '--num-correct-trials', str(config.num_correct_trials), '--warmup-ms', str(config.benchmark_warmup_ms),
                    '--rep-ms', str(config.benchmark_rep_ms), '--gpu-lock-id', str(config.gpu_id),
                    '--benchmark-cache-policy', config.benchmark_cache_policy, '--evaluation-protocol', config.evaluation_protocol,
                    '--invocation-protocol', config.invocation_protocol, '--allow-tf32', '0']
                for arch in config.gpu_arch:
                    expected_command.extend(['--gpu-arch', arch])
                check(process['command'] == expected_command, 'Measurement process command/budget changed')
                check(bind(candidate).decode() == wrap_kernel_as_modelnew(reference, slot['final_source'], invocation_protocol=config.invocation_protocol), 'Measured program differs from final slot')
                validate_fp32_source(slot['final_source'])
                evaluation = read(folder / 'measurement/evaluation.json')
                measurement = slot.get('measurement')
                if measurement:
                    check(measurement['evidence_path'] == str(output), 'Foreign measurement evidence path')
                    check(measurement['evaluation'] == evaluation, 'Inline/file measurement mismatch')
                    qualified = completed_evaluation(evaluation, config, problem, candidate)
                    check(measurement['qualified'] == qualified, 'Measurement qualification changed')
                    check(measurement['candidate_latency_ms'] == evaluation['candidate_latency_ms'], 'Candidate latency changed')
                    check((slot['status'] == 'passed') == qualified, 'Unqualified candidate promoted')
                    coverage['timed'] += int(qualified)
                    measured += 1
                elif complete:
                    raise ValueError('Completed batch omitted measurement result')
            elif slot.get('measurement') or (complete and verification and verification['success']):
                raise ValueError('Missing actual measurement process evidence')
        actual_requests = {p.resolve() for p in directory.rglob('request_*.json')}
        check(actual_requests == expected_requests, 'Extra/unbound request artifacts')
        check({p.resolve() for p in directory.glob('seed_*.py')} == expected_seeds, 'Extra/unbound seed artifacts')
        check({p.resolve() for p in directory.glob('slot_*/measurement/process.json')} == expected_measures, 'Extra measurement artifacts')
        check(len(list(directory.glob('slot_*'))) <= n, 'Extra candidate slot directory')
        check(state['counts']['generation_requests_started'] == generation_starts, 'Generation start count changed')
        if complete:
            check(request_count <= m * config.search_budget, 'Model request ceiling exceeded')
            check(state['counts']['verification_slots_started'] == verified
                  and state['counts']['measurement_slots_started'] == measured, 'Completed slot-start counters mismatch')
            passed = [s for s in slots if s['status'] == 'passed']
            winner = min(passed, key=lambda s: (s['measurement']['candidate_latency_ms'], s['candidate_index'])) if passed else None
            check(state['success'] is bool(winner) and state['selected_index'] == (winner['candidate_index'] if winner else None), 'Wrong/partial winner')
            if winner:
                check(bind(directory / 'final_kernel.py').decode() == winner['final_source'], 'Selected kernel changed')
            else:
                check(not (directory / 'final_kernel.py').exists(), 'All-failed batch has final kernel')
            if source:
                source_slot = slots[-1]
                expected_outcome = source_slot['status']
                if expected_outcome == 'passed':
                    expected_outcome = 'selected' if winner is source_slot else 'rejected_no_runtime_gain'
                check(source_slot['source_execution']['outcome'] == expected_outcome, 'Source acceptance/rejection outcome changed')
        else:
            check(state['selected_index'] is None and state['success'] is False, 'Partial/held batch promotes a winner')
        check(state['request_costs']['request_records'] == request_count
              and state['request_costs']['known_observed_tokens'] == tokens
              and state['request_costs']['requests_with_unknown_usage'] == unknown, 'Request cost summary changed')
    except (KeyError, ValueError, TypeError, OSError, IndexError, SyntaxError) as exc:
        issues.append(f'{type(exc).__name__}: {exc}')
    return {'protocol': PROTOCOL, 'passed': not issues, 'complete': state.get('status') == 'completed',
            'coverage': coverage, 'issues': issues, 'bindings': bindings,
            'completed_model_records_new_http_requests': new_http, 'paired_replayed_records': replayed,
            'scope': 'Mechanical artifact consistency only. No memory benefit, semantic interpretation, heldout or compilation-cost claim.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--problem', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    config = RunnerConfig.from_json(args.config)
    store = None
    if config.memory_initial_source_protocol != 'off':
        from kernel_memory.store import MemoryStore
        store = MemoryStore(config.memory_dir, read_only=True, namespace_id=config.memory_namespace_id)
    result = audit(args.directory, config, args.problem, store=store)
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps({'passed': result['passed'], 'complete': result['complete'], 'issues': result['issues']}))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
