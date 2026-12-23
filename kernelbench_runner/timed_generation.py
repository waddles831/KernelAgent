"""Opt-in all-candidate generation with explicit source origin and bounded repair.

Legacy generation/router behavior is unchanged. This route never uses Fuser or
router fallback. Every planned slot is retained, including malformed responses.
"""
from dataclasses import asdict
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

SELECTION = 'timed-all-v1'
SOURCE = 'initial-source-slot-v1'
INFRA_MARKERS = ('timed out', 'timeout', 'driver shutting down', 'cuda initialization',
                 'no cuda gpus', 'cuda is unavailable')


class CandidateVerificationTimeout(RuntimeError):
    """A bounded candidate test ended and all its owned children were reaped."""
    def __init__(self, source, message):
        super().__init__(message)
        self.source = source


@contextmanager
def candidate_cache(config, task_id, index):
    """Separate draws even when a provider ignores temperature in cache keys."""
    key = 'KERNELAGENT_RESPONSE_CACHE_DIR'
    previous = os.environ.get(key)
    from .paired_generation_cache import ENV
    previous_pair = os.environ.get(ENV)
    root = Path(config.response_cache_dir).resolve()
    if config.generation_pair_id:
        root = Path(config.generation_pair_cache_dir).resolve() / config.generation_pair_id
        os.environ[ENV] = json.dumps({'pair_id': config.generation_pair_id, 'pair_root': str(root),
                                     'task_id': task_id, 'slot_index': index})
    else:
        os.environ.pop(ENV, None)
    os.environ[key] = str(root / 'timed_all' /
                          f'task_{task_id}' / f'slot_{index}')
    try:
        yield
    finally:
        if previous_pair is None:
            os.environ.pop(ENV, None)
        else:
            os.environ[ENV] = previous_pair
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def save(path, value):
    def safe(item):
        if isinstance(item, float) and not math.isfinite(item):
            return repr(item)
        if isinstance(item, dict):
            return {key: safe(child) for key, child in item.items()}
        if isinstance(item, (list, tuple)):
            return [safe(child) for child in item]
        return item
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(safe(value), indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def digest(source):
    return hashlib.sha256(source.encode()).hexdigest()


def request_costs(directory):
    paths = list(Path(directory).rglob('request_*.json'))
    records = [json.loads(path.read_text()) for path in paths]
    known_tokens = 0
    unknown = 0
    replayed = unproven_pairs = 0
    for path, record in zip(paths, records):
        origin_path = (record.get('request') or {}).get('paired_origin')
        if origin_path:
            try:
                origin = json.loads(Path(origin_path).read_text())
                replayed += Path(origin['producer_request']).resolve() != path.resolve()
            except (ValueError, TypeError, KeyError, OSError):
                unproven_pairs += 1
        usage = (record.get('reply') or {}).get('usage') or {}
        tokens = usage.get('total_tokens')
        if record.get('status') != 'returned' or type(tokens) is not int or tokens < 0:
            unknown += 1
        else:
            known_tokens += tokens
    return {'request_records': len(records), 'known_observed_tokens': known_tokens,
            'requests_with_unknown_usage': unknown,
            'paired_replayed_records': replayed, 'paired_records_without_origin': unproven_pairs,
            'http_attempts': None, 'dollar_cost': None,
            'scope': 'Generation/refinement response records only; retrieval, HTTP retries, '
                     'cache-hit billing and full-policy cost require separate provider logs.'}


def _retry_verification_after_gpu_contention(original, source, answer, *, config, task_id, evidence):
    """Retry exact-source verification while failed tests show competing CUDA contexts."""
    from threading import Event
    from .campaign_budget import check_task_boundary, gpu_contention_after_oom

    attempts = []
    while not answer[0]:
        _, stdout, stderr, _ = answer
        contention = gpu_contention_after_oom(config.gpu_id, stdout + '\n' + stderr)
        if contention is None:
            break
        record = {'status': 'waiting_for_device', 'candidate_sha256': digest(source),
                  **contention, 'stdout': stdout, 'stderr': stderr}
        attempts.append(record)
        save(evidence, attempts)
        check_task_boundary(config.campaign_stop_file, evidence.parent, task_id,
                            gpu_id=config.gpu_id, admission_wait=Event())
        record['status'] = 'retrying_same_source'
        save(evidence, attempts)
        answer = original(source)
        record.update(status='retry_returned', retry_success=answer[0])
        save(evidence, attempts)
    return answer


def guard_verification(worker, path, *, max_passes=None, retry_gpu=None):
    """Stop infrastructure failures before an existing worker can refine them."""
    original = worker._single_verification_pass
    observations = []
    worker._candidate_local_timeouts = True
    if retry_gpu is not None:
        worker._candidate_cleanup_timeout_s = 30

    def guarded(source):
        if max_passes is not None and len(observations) >= max_passes:
            raise ValueError('Verification reservation exhausted before another test')
        observation = {'status': 'started', 'candidate_sha256': digest(source)}
        observations.append(observation)
        save(path, observations)
        worker._last_verification_cleanup = None
        answer = original(source)
        if retry_gpu is not None and not answer[0]:
            config, task_id = retry_gpu
            evidence = path.with_name(f'gpu_contention_retry_{len(observations):02d}.json')
            answer = _retry_verification_after_gpu_contention(
                original, source, answer, config=config, task_id=task_id, evidence=evidence,
            )
        success, stdout, stderr, violation = answer
        observation.update(status='returned', success=success, stdout=stdout, stderr=stderr,
                           violation=violation)
        save(path, observations)
        error = (stdout + '\n' + stderr).lower()
        if stderr.startswith('Test execution timed out after ') and worker._last_verification_cleanup:
            from utils.owned_subprocess import verify as verify_cleanup
            verify_cleanup(worker._last_verification_cleanup)
            observation.update(failure_scope='candidate', timed_out=True,
                               owned_cleanup=worker._last_verification_cleanup)
            save(path, observations)
            raise CandidateVerificationTimeout(source, stderr)
        if any(token in error for token in INFRA_MARKERS):
            raise RuntimeError('Verification infrastructure/timeout hold before refinement')
        return answer

    worker._single_verification_pass = guarded
    return observations


def execute(plan, directory, *, search_budget, generate, verify, measure, inputs=None,
            repair_malformed=False):
    """Execute a fixed plan using adapters; persist before every external action.

    Adapters must return raw evidence and distinguish infrastructure errors by
    raising. No compensation/retry occurs here. A hold forbids selecting an
    earlier apparently successful slot from an incomplete batch.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    if inputs is not None:
        save(directory / 'inputs.json', inputs)
    if type(search_budget) is not int or search_budget < 1:
        raise ValueError('search_budget must be a positive integer')
    n = plan['candidate_count']
    source = plan.get('source_candidate')
    if (type(n) is not int or n < 1
            or plan['model_seed_count'] != n - int(source is not None)
            or (source is not None and (n < 2 or source['candidate_index'] != n - 1
                or digest(source['source']) != source['source_execution']['source_sha256']
                or source['source_execution']['model_generated'] is not False
                or source['source_execution']['refinement_budget'] != 0
                or source['source_execution']['outcome'] != 'not_executed'))):
        raise ValueError('Invalid fixed initial-source plan')
    slots = []
    for index in range(n):
        owned = source is not None and index == source['candidate_index']
        slots.append({'candidate_index': index,
                      'candidate_origin': 'qualified_memory_source' if owned else 'model_generated',
                      'source_execution': dict(source['source_execution'], protocol=SOURCE) if owned else None,
                      'seed_source': source['source'] if owned else None,
                      'refinement_budget': 0 if owned else search_budget - 1,
                      'status': 'planned'})
    state = {'protocol': SELECTION, 'status': 'running', 'plan': plan, 'slots': slots,
             'selected_index': None, 'success': False,
             'budget': {'candidate_slots': n, 'model_seed_requests_max': plan['model_seed_count'],
                        'refinement_requests_max': plan['model_seed_count'] * (search_budget - 1),
                        'verification_attempts_max': plan['model_seed_count'] * search_budget + int(source is not None),
                        'measurement_processes_max': n},
             'counts': {'generation_requests_started': 0, 'verification_slots_started': 0,
                        'measurement_slots_started': 0},
             'cost_scope': 'Counts are logical reservations/starts, not HTTP calls or dollar cost. '
                           'Compile/autotune wall time is included in process elapsed time, not isolated.',
             'compile_autotune_cost': None}
    path = directory / 'result.json'
    save(path, state)
    try:
        # Generate all independent seeds first. Never compact failed indices.
        for slot in slots:
            if slot['candidate_origin'] != 'model_generated':
                continue
            slot['status'] = 'requesting'
            state['counts']['generation_requests_started'] += 1
            save(path, state)
            reply = generate(slot['candidate_index'])
            slot['generation'] = reply
            slot['seed_source'] = reply.get('source')
            slot['status'] = 'generated' if slot['seed_source'] else 'malformed_response'
            save(path, state)
        for slot in slots:
            index = slot['candidate_index']
            seed = slot['seed_source']
            if not seed and not (repair_malformed and slot['refinement_budget']):
                continue
            seed = seed or ''
            (directory / f'seed_{index}.py').write_text(seed)
            slot['seed_sha256'] = digest(seed)
            slot['status'] = 'verifying'
            if slot['source_execution']:
                slot['source_execution']['outcome'] = 'verification_started'
            state['counts']['verification_slots_started'] += 1
            save(path, state)
            verification = verify(index, seed, slot['refinement_budget'])
            slot['verification'] = verification
            final = verification['source']
            if slot['source_execution'] and final != seed:
                raise ValueError('Owned source was changed during verification')
            slot['final_source'] = final
            slot['candidate_sha256'] = digest(final)
            if verification['success'] is not True:
                slot['status'] = ('target_verification_timeout' if verification.get('candidate_timeout')
                                  else 'target_verification_failed')
            else:
                slot['status'] = 'measuring'
                if slot['source_execution']:
                    slot['source_execution']['outcome'] = 'measurement_started'
                state['counts']['measurement_slots_started'] += 1
                save(path, state)
                measurement = measure(index, final)
                slot['measurement'] = measurement
                # Production adapter validates hashes, full semantic evidence,
                # precision, sampling and termination before setting qualified.
                ms = measurement.get('candidate_latency_ms')
                if measurement.get('qualified') is True:
                    if type(ms) not in (int, float) or not math.isfinite(ms) or ms <= 0:
                        raise ValueError('Qualified measurement has invalid latency')
                    slot['status'] = 'passed'
                else:
                    slot['status'] = 'target_measurement_failed'
            if slot['source_execution']:
                slot['source_execution']['outcome'] = slot['status']
            save(path, state)
        passed = [s for s in slots if s['status'] == 'passed']
        if passed:
            winner = min(passed, key=lambda s: (s['measurement']['candidate_latency_ms'], s['candidate_index']))
            state.update(selected_index=winner['candidate_index'], success=True)
            (directory / 'final_kernel.py').write_text(winner['final_source'])
            for slot in slots:
                if slot['source_execution'] and slot['status'] == 'passed':
                    slot['source_execution']['outcome'] = (
                        'selected' if slot is winner else 'rejected_no_runtime_gain')
        state['status'] = 'completed'
    except Exception as exc:
        state.update(status='held', success=False, selected_index=None,
                     error=str(exc), error_type=type(exc).__name__)
        # Preserve terminal/partial slot evidence; never promote a partial winner.
    save(path, state)
    return state


class RecordedProvider:
    """Persist original generation/refinement replies before checking usage."""
    def __init__(self, provider, directory, *, max_calls=1):
        if type(max_calls) is not int or max_calls < 0:
            raise ValueError('Invalid provider request reservation')
        self.provider = provider
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.max_calls = max_calls

    def get_response(self, *args, **kwargs):
        if self.calls >= self.max_calls:
            raise ValueError('Model request reservation exhausted before another call')
        index = self.calls
        self.calls += 1
        path = self.directory / f'request_{index}.json'
        # Explicit allowlist excludes provider clients, credentials and arbitrary
        # kwargs. These are actual rendered messages, not reconstructed prompts.
        packet = {'model': args[0] if args else kwargs.get('model_name'),
                  'messages': args[1] if len(args) > 1 else kwargs.get('messages'),
                  'settings': {key: kwargs[key] for key in (
                      'phase', 'temperature', 'max_tokens', 'high_reasoning_effort') if key in kwargs},
                  'cache_directory': os.environ.get('KERNELAGENT_RESPONSE_CACHE_DIR'),
                  'scope': 'Provider call inputs; effective_api_params include provider precision/phase transformations.'}
        builder = getattr(type(self.provider), '_build_api_params', None)
        if os.environ.get('KERNELAGENT_REQUEST_RETRY_POLICY') == 'single-attempt-v1':
            from utils.providers.phase_policy import enabled
            endpoint = str(getattr(getattr(self.provider, 'client', None), 'base_url', '') or
                           getattr(self.provider, 'base_url', '') or '')
            if builder is None or not enabled(endpoint):
                raise ValueError('Single-attempt request requires calibrated provider transport; no call')
        effective = builder(self.provider, *args, **kwargs) if builder is not None else None
        if effective is not None:
            allowed = {'model', 'messages', 'temperature', 'max_tokens', 'max_completion_tokens',
                       'reasoning_effort', 'extra_body', 'n'}
            if not isinstance(effective, dict) or set(effective) - allowed:
                raise ValueError('Unsupported effective API parameter schema; no call')
        packet['effective_api_params'] = effective
        from .paired_generation_cache import request_scope
        with request_scope(self.provider, effective, packet, path, index) as finish_pair:
            return self._record_call(path, packet, effective, finish_pair, args, kwargs)

    def _record_call(self, path, packet, effective, finish_pair, args, kwargs):
        from .optimization_process import control
        tracked = control() is not None
        logs = {}
        if tracked:
            event_path = os.environ.get('KERNELAGENT_LLM_EVENTS')
            if event_path:
                value = Path(event_path).resolve()
                logs['transport'] = value.with_name(value.stem + '_transport.jsonl')
            if os.environ.get('KERNELAGENT_RESPONSE_CACHE_EVENTS'):
                logs['cache'] = Path(os.environ['KERNELAGENT_RESPONSE_CACHE_EVENTS']).resolve()
            packet['provider_endpoint'] = str(getattr(getattr(self.provider, 'client', None), 'base_url', '') or
                                               getattr(self.provider, 'base_url', '')).rstrip('/')
            packet['provider_name'] = self.provider.name
        def ranges():
            return {key: {'path': str(value), 'start': starts[key],
                          'end': len(value.read_text().splitlines()) if value.exists() else 0}
                    for key, value in logs.items()}
        starts = {key: len(value.read_text().splitlines()) if value.exists() else 0 for key, value in logs.items()}
        with path.open('x') as handle:
            handle.write(json.dumps({'status': 'requesting', 'request': packet}))
        from utils.providers.phase_policy import clear_transport_metadata, last_transport_metadata
        from .generation_control import action
        with action('model', path, api_params=effective) as reservation:
            clear_transport_metadata()
            try:
                reply = self.provider.get_response(*args, **kwargs)
            except Exception as exc:
                save(path, {'status': 'failed', 'request': packet, 'error_type': type(exc).__name__,
                            **({'event_ranges': ranges()} if tracked else {}),
                            'transport': last_transport_metadata()})
                raise
            save(path, {'status': 'returned', 'request': packet, 'reply': asdict(reply),
                        **({'event_ranges': ranges()} if tracked else {})})
            usage = reply.usage
            if (not isinstance(usage, dict) or type(usage.get('total_tokens')) is not int
                    or usage['total_tokens'] < 0):
                raise ValueError('Missing/invalid response token usage; raw reply preserved')
            reservation['observed_tokens'] = usage['total_tokens']
            finish_pair(reply)
            return reply


def generation_context(config, index, retrieval_context):
    # Reserve the last slot for memory; all preceding slots stay untreated.
    # With two slots this preserves the frozen slot-zero behavior.
    if config.memory_generation_anchor_protocol == 'slot-zero-v1' and index < getattr(config, 'candidate_count', 2) - 1:
        return None
    return retrieval_context


def run(args, config, bridge=None, retrieval_context=None):
    """Concrete direct-only generation route, called by generate_one opt-in."""
    from kernel_memory.initial_source_plan import build_plan
    from kernelbench_runner.adapter import wrap_kernel_as_modelnew
    from kernelbench_runner.completion import completed_evaluation
    from kernelbench_runner.config import COMMON_START_OPTIMIZER_ADOPTION
    from kernelbench_runner.fairness import validate_fp32_source
    from kernelbench_runner.project_test import build_kernelagent_test_from_path
    from triton_kernel_agent.agent import TritonKernelAgent
    from triton_kernel_agent.worker import VerificationWorker

    config.validate()
    config.validate_generation_isolation()
    if bridge is not None or retrieval_context is not None:
        raise ValueError('Initial generation cannot receive cross-task memory')
    if (config.generation_selection_protocol != SELECTION
            or os.environ.get('KERNELAGENT_FAIR_COMPARISON') != '1'
            or os.environ.get('KERNELAGENT_INVOCATION_PROTOCOL') != config.invocation_protocol
            or os.environ.get('KERNELAGENT_LLM_POLICY') != config.llm_policy):
        raise ValueError('Timed generation requires explicit timed-all-v1 fair environment')
    if type(args.task_id) is not int or args.task_id < 1:
        raise ValueError('Timed generation requires the actual target task ID in all arms')
    common_start = config.memory_verified_adoption_protocol == COMMON_START_OPTIMIZER_ADOPTION
    plan = build_plan(None, args.candidate_count, protocol='off',
                      verification_contract=config.evaluation_protocol,
                      invocation_protocol=config.invocation_protocol)
    directory = args.metadata_output.parent / 'timed_generation'
    problem = args.problem.resolve()
    problem_source = problem.read_text()
    test = build_kernelagent_test_from_path(
        problem, seed=args.seed, evaluation_protocol=config.evaluation_protocol,
        num_correct_trials=config.num_correct_trials, invocation_protocol=config.invocation_protocol)
    # This object supplies the existing template, parser and provider. Its legacy
    # worker manager/selector is never called on this route.
    agent = TritonKernelAgent(num_workers=args.candidate_count, max_rounds=args.search_budget,
                             model_name=args.model, test_timeout_s=args.test_timeout_s,
                             log_dir=str(args.metadata_output.parent / 'timed_generation_support'),
                             retrieval_context=retrieval_context)
    prompt = agent.prompt_manager.render_kernel_generation_prompt(
        problem_description=problem_source, test_code=test, no_cusolver=agent.no_cusolver,
        retrieval_context=retrieval_context)

    def generate(index):
        context = generation_context(config, index, retrieval_context)
        candidate_prompt = agent.prompt_manager.render_kernel_generation_prompt(
            problem_description=problem_source, test_code=test, no_cusolver=agent.no_cusolver,
            retrieval_context=context)
        original_seed = None
        if config.infrastructure_revalidation_manifest:
            binding = json.loads(Path(config.infrastructure_revalidation_manifest).read_text())
            item = binding['runs'][config.experiment_name]
            original_root = Path(item['original_run_dir'])/'kernels'
            original_tasks = list(original_root.glob(f'{args.task_id:03d}_*'))
            if original_tasks:
                original = original_tasks[0]/'timed_generation'
                exposure = json.loads((original/f'slot_{index}'/'memory_exposure.json').read_text())
                if exposure['prompt_sha256'] == digest(candidate_prompt):
                    original_seed = (original/f'seed_{index}.py').read_text()
                elif config.memory_mode == 'off' or args.task_id not in config.memory_held_out_ids:
                    raise ValueError('Infrastructure replay changed an independent generation prompt')
        (directory / f'slot_{index}').mkdir(parents=True, exist_ok=True)
        save(directory / f'slot_{index}' / 'memory_exposure.json', {
            'protocol': config.memory_generation_anchor_protocol,
            'role': ('untreated_anchor' if index == 0 else 'independent_control') if config.memory_generation_anchor_protocol == 'slot-zero-v1' and index < config.candidate_count - 1 else 'ordinary',
            'context_sha256': digest(context or ''), 'context_delivered': bool(context),
            'prompt_sha256': digest(candidate_prompt)})
        recorder = RecordedProvider(agent.provider, directory / f'slot_{index}' / 'generation')
        with candidate_cache(config, args.task_id, index):
            reply = recorder.get_response(
                args.model, [{'role': 'user', 'content': candidate_prompt}], max_tokens=20000,
                phase='generation', temperature=0.8 + index * 0.1,
                high_reasoning_effort=agent.high_reasoning_effort)
        source = agent._extract_code_from_response(reply.content, prefer_kernel_function=True)
        if original_seed is not None and digest(source or '') != digest(original_seed):
            raise ValueError('Infrastructure replay changed its frozen candidate draw')
        return {'raw': reply.content, 'usage': reply.usage, 'finish_reason': reply.finish_reason,
                'source': source}

    def verify_impl(index, source, refinements):
        work = directory / f'slot_{index}' / 'verification'
        work.mkdir(parents=True)
        (work / 'logs').mkdir()
        worker = VerificationWorker(index, work, work / 'logs', openai_model=args.model,
                                    max_rounds=args.search_budget, test_timeout_s=args.test_timeout_s)
        worker._candidate_progress_grace = common_start
        recorder = RecordedProvider(worker.provider, work / 'requests', max_calls=refinements)
        worker.provider = recorder
        from .campaign_budget import WAIT_FOR_ASSIGNED_GPU_ENV
        retry_gpu = ((config, args.task_id) if config.campaign_stop_file
                     and os.environ.get(WAIT_FOR_ASSIGNED_GPU_ENV) == '1' else None)
        observations = guard_verification(
            worker, work / 'verification_passes.json', max_passes=refinements + 1, retry_gpu=retry_gpu,
        )
        started = time.monotonic()
        candidate_timeout = False
        try:
            with candidate_cache(config, args.task_id, index):
                repair_options = {'repair_malformed': True} if common_start else {}
                ok, final, error = worker.verify_with_refinement(
                    source, [test], problem_source, max_refine_attempts=refinements, **repair_options)
        except CandidateVerificationTimeout as exc:
            ok, final, error = False, exc.source, str(exc)
            candidate_timeout = True
        if recorder.calls > refinements:
            raise ValueError('Refinement reservation exceeded')
        if not candidate_timeout and any(token in error.lower() for token in INFRA_MARKERS):
            raise RuntimeError('Verification infrastructure/timeout hold: ' + error[:500])
        return {'success': ok, 'source': final, 'error': error,
                'candidate_timeout': candidate_timeout,
                'timeout_policy': 'fail-slot-after-owned-cleanup-v1',
                'history': list(worker.history), 'refinement_requests_started': recorder.calls,
                'verification_passes_started': len(observations),
                'verification_contract': config.evaluation_protocol,
                'invocation_protocol': config.invocation_protocol,
                'verification_test_sha256': digest(test),
                'elapsed_s': time.monotonic() - started}

    def verify(index, source, refinements):
        from .generation_control import verification_action
        with verification_action(config, directory / f'slot_{index}/verification'):
            return verify_impl(index, source, refinements)

    def measure_impl(index, source):
        folder = directory / f'slot_{index}' / 'measurement'
        folder.mkdir(parents=True)
        kernel = folder / 'ModelNew.py'
        validate_fp32_source(source)
        kernel.write_text(wrap_kernel_as_modelnew(problem_source, source,
                                                  invocation_protocol=config.invocation_protocol))
        output = folder / 'evaluation.json'
        command = [sys.executable, '-m', 'kernelbench_runner.evaluate_one', '--problem', str(problem),
                   '--modelnew', str(kernel), '--output', str(output), '--seed', str(args.seed),
                   '--num-correct-trials', str(config.num_correct_trials),
                   '--warmup-ms', str(config.benchmark_warmup_ms), '--rep-ms', str(config.benchmark_rep_ms),
                   '--gpu-lock-id', str(config.gpu_id), '--benchmark-cache-policy', config.benchmark_cache_policy,
                   '--evaluation-protocol', config.evaluation_protocol,
                   '--invocation-protocol', config.invocation_protocol, '--allow-tf32', '0']
        for arch in config.gpu_arch:
            command.extend(['--gpu-arch', arch])
        started = time.monotonic()
        from .campaign_budget import WAIT_FOR_ASSIGNED_GPU_ENV
        if (config.campaign_stop_file and not config.generation_control_path
                and os.environ.get(WAIT_FOR_ASSIGNED_GPU_ENV) == '1'):
            from threading import Event
            from utils.owned_subprocess import run as run_owned, verify as verify_cleanup
            from .campaign_budget import check_task_boundary
            for attempt in range(2):
                name = 'process' if attempt == 0 else 'process_retry'
                try:
                    result = run_owned(
                        command, report_path=folder / f'{name}.owned.json',
                        timeout=config.evaluation_timeout_s, cleanup_timeout_s=30,
                        log_path=folder / f'{name}.log',
                    )
                except subprocess.TimeoutExpired as exc:
                    ownership = getattr(exc, 'owned_process', None)
                    if ownership is None:
                        raise
                    report = verify_cleanup(ownership)
                    save(folder / f'{name}.timeout.json', {'pid': report['root_pid'],
                         'timeout_s': config.evaluation_timeout_s, 'owned_cleanup': ownership})
                    try:
                        saved = json.loads(output.read_text()) if output.is_file() else {}
                    except (OSError, ValueError):
                        saved = {}
                    if completed_evaluation(saved, config, problem, kernel):
                        code, pid = 0, report['root_pid']
                        break
                    if attempt == 1:
                        raise RuntimeError(f'Candidate measurement timed out after a cleaned retry: {folder}') from exc
                    if output.exists():
                        output.rename(folder / 'first_timeout_evaluation.json')
                    check_task_boundary(config.campaign_stop_file, folder, args.task_id,
                                        gpu_id=config.gpu_id, admission_wait=Event())
                else:
                    code = result.returncode
                    pid = result.owned_process['report']['root_pid']
                    break
        else:
            with (folder / 'process.log').open('x') as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                pid = process.pid
                save(folder / 'process.json', {'pid': pid, 'command': command, 'status': 'running'})
                try:
                    code = process.wait(timeout=config.evaluation_timeout_s)
                except subprocess.TimeoutExpired:
                    save(folder / 'process.json', {'pid': pid, 'command': command,
                                                  'status': 'observation_timeout_child_may_be_live'})
                    raise RuntimeError(f'Measurement timeout; inspect original PID {pid}; no restart/kill')
        save(folder / 'process.json', {'pid': pid, 'command': command, 'status': 'terminal', 'exit_code': code})
        if code != 0 or not output.exists():
            raise RuntimeError('Measurement process failed or omitted evidence')
        payload = json.loads(output.read_text())
        if payload.get('evaluation_complete') is not True:
            raise ValueError('Incomplete measurement evidence')
        meta = payload.get('metadata') or {}
        if (meta.get('problem_sha256') != hashlib.sha256(problem.read_bytes()).hexdigest()
                or meta.get('candidate_sha256') != hashlib.sha256(kernel.read_bytes()).hexdigest()
                or meta.get('evaluation_protocol') != config.evaluation_protocol
                or meta.get('invocation_protocol') != config.invocation_protocol):
            raise ValueError('Unbound/foreign measurement evidence')
        error = str(payload.get('error') or payload.get('fatal_error') or '').lower()
        if any(token in error for token in INFRA_MARKERS):
            raise RuntimeError('Measurement infrastructure/timeout hold')
        qualified = completed_evaluation(payload, config, problem, kernel)
        if payload.get('correct') is True and not qualified:
            raise ValueError('Correctness/timing evidence failed complete-evaluation audit')
        return {'qualified': qualified, 'candidate_latency_ms': payload.get('candidate_latency_ms'),
                'evaluation': payload, 'elapsed_s': time.monotonic() - started,
                'evidence_path': str(output)}

    def measure(index, source):
        from .generation_control import action
        with action('candidate_measurement', directory / f'slot_{index}/measurement', config=config):
            return measure_impl(index, source)

    try:
        state = execute(plan, directory, search_budget=args.search_budget,
                        generate=generate, verify=verify, measure=measure,
                        repair_malformed=common_start,
                        inputs={'task_id': args.task_id, 'problem_path': str(problem),
                                'problem_sha256': hashlib.sha256(problem.read_bytes()).hexdigest(),
                                'test_code': test, 'retrieval_context': retrieval_context,
                                'prompt': prompt, 'no_cusolver': agent.no_cusolver,
                                'compatibility': None, 'task_features': None,
                                'config': asdict(config)})
    finally:
        agent.cleanup()
    state['request_costs'] = request_costs(directory)
    save(directory / 'result.json', state)
    winner = state['slots'][state['selected_index']] if state['success'] else None
    failure_counts = {}
    if winner is None:
        from collections import Counter
        failure_counts = dict(Counter(slot['status'] for slot in state['slots']))
    error = state.get('error')
    if not error and failure_counts:
        error = 'No verified and timed initial candidate (' + ', '.join(
            f'{status}: {count}' for status, count in sorted(failure_counts.items())) + ')'
    return {'success': state['success'], 'route': 'kernelagent_timed_all',
            'details': {'session_dir': str(directory), 'generation_protocol': SELECTION,
                        'status': state['status'], 'error': error, 'slot_status_counts': failure_counts},
            'candidate_count': len(state['slots']), 'worker_id': state['selected_index'],
            'iterations': None, 'project_contract_test_provided': True,
            'project_contract_test_used': True,
            'kernel_code': winner['final_source'] if winner else None,
            'infrastructure_error': state['status'] == 'held',
            'selected_candidate_origin': winner['candidate_origin'] if winner else None,
            'selected_source_execution': winner['source_execution'] if winner else None,
            'memory_decision': None,
            'memory_generation_anchor_protocol': config.memory_generation_anchor_protocol,
            'selected_generation_context_delivered': bool(winner and generation_context(config, state['selected_index'], retrieval_context)),
            'request_costs': state['request_costs'],
            'error': error, 'generation_budget': state['budget'],
            'generation_counts': state['counts']}
