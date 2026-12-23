import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kernel_memory.initial_source_plan import build_plan, VERSION
from kernelbench_runner.timed_generation import execute, RecordedProvider, SOURCE, SELECTION, digest
from kernelbench_runner.config import RunnerConfig
from tests.test_initial_source_plan import setup
from utils.providers.base import LLMResponse
from utils.protocol_contract import prefix_identity

CODE = 'def kernel_function(x):\n    return x\n'


def owned_plan(tmp_path, count=4):
    b, _ = setup(tmp_path)
    return build_plan(b, count, protocol=VERSION,
                      verification_contract='semantic-v3', invocation_protocol='explicit-state-v1')


def adapters(latencies=None):
    latencies = latencies or [5., 4., 3., 2.]
    generate = Mock(side_effect=lambda i: {'source': CODE, 'raw': CODE})
    verify = Mock(side_effect=lambda i, s, r: {'success': True, 'source': s})
    measure = Mock(side_effect=lambda i, s: {'qualified': True, 'candidate_latency_ms': latencies[i]})
    return dict(generate=generate, verify=verify, measure=measure)


def test_executes_all_slots_selects_by_latency_source_not_by_index(tmp_path):
    p = owned_plan(tmp_path)
    a = adapters()
    result = execute(p, tmp_path / 'out', search_budget=5, **a)
    assert result['status'] == 'completed' and result['selected_index'] == 3
    assert [c.args[0] for c in a['generate'].call_args_list] == [0, 1, 2]
    assert [c.args[2] for c in a['verify'].call_args_list] == [4, 4, 4, 0]
    assert a['measure'].call_count == 4
    assert result['slots'][3]['source_execution']['outcome'] == 'selected'
    assert (tmp_path / 'out/final_kernel.py').read_text() == CODE
    assert result['budget']['refinement_requests_max'] == 12
    assert result['budget']['verification_attempts_max'] == 16


def test_better_independent_candidate_rejects_correct_source(tmp_path):
    a = adapters([1., 2., 3., 4.])
    result = execute(owned_plan(tmp_path), tmp_path / 'out', search_budget=5, **a)
    assert result['selected_index'] == 0 and a['measure'].call_count == 4
    assert result['slots'][3]['source_execution']['outcome'] == 'rejected_no_runtime_gain'


def test_control_uses_same_selection_measurement_slots_and_stable_tie(tmp_path):
    a = adapters([2., 2., 2., 2.])
    result = execute(build_plan(None, 4), tmp_path / 'out', search_budget=5, **a)
    assert result['selected_index'] == 0
    assert a['generate'].call_count == a['measure'].call_count == 4
    assert all(c.args[2] == 4 for c in a['verify'].call_args_list)


def test_malformed_seed_keeps_index_and_no_replacement(tmp_path):
    a = adapters()
    a['generate'].side_effect = lambda i: {'source': None if i == 1 else CODE, 'raw': 'not code'}
    result = execute(owned_plan(tmp_path), tmp_path / 'out', search_budget=5, **a)
    assert [s['candidate_index'] for s in result['slots']] == [0, 1, 2, 3]
    assert result['slots'][1]['status'] == 'malformed_response'
    assert [c.args[0] for c in a['verify'].call_args_list] == [0, 2, 3]
    assert a['generate'].call_count == 3


def test_common_start_can_repair_an_empty_seed_within_its_original_slot(tmp_path):
    a = adapters()
    a['generate'].side_effect = lambda i: {'source': None, 'raw': ''}
    a['verify'].side_effect = lambda i, source, budget: {'success': True, 'source': CODE}
    out = tmp_path / 'out'
    result = execute(build_plan(None, 3), out, search_budget=2, repair_malformed=True, **a)
    assert result['success']
    assert [call.args for call in a['verify'].call_args_list] == [(i, '', 1) for i in range(3)]
    assert all((out / f'seed_{i}.py').read_bytes() == b'' for i in range(3))
    assert a['generate'].call_count == 3


def test_source_semantic_failure_consumes_slot_and_never_repairs(tmp_path):
    a = adapters()
    a['verify'].side_effect = lambda i, s, r: {'success': i != 3, 'source': s, 'error': 'rank mismatch'}
    result = execute(owned_plan(tmp_path), tmp_path / 'out', search_budget=5, **a)
    assert result['success'] and result['selected_index'] == 2
    assert a['measure'].call_count == 3 and a['generate'].call_count == 3
    assert result['slots'][3]['source_execution']['outcome'] == 'target_verification_failed'


@pytest.mark.parametrize('stage', ['generate', 'verify', 'measure'])
def test_infrastructure_hold_preserves_evidence_and_never_selects_partial_winner(tmp_path, stage):
    a = adapters()
    original = a[stage].side_effect
    a[stage].side_effect = lambda i, *args: (_ for _ in ()).throw(RuntimeError('infra')) if i == 2 else original(i, *args)
    result = execute(owned_plan(tmp_path), tmp_path / 'out', search_budget=5, **a)
    assert result['status'] == 'held' and not result['success']
    assert result['selected_index'] is None and not (tmp_path / 'out/final_kernel.py').exists()
    saved = json.loads((tmp_path / 'out/result.json').read_text())
    assert saved == result and saved['slots'][3]['seed_source'] == CODE


def test_changed_source_during_verification_holds(tmp_path):
    a = adapters()
    a['verify'].side_effect = lambda i, s, r: {'success': True, 'source': s + '# changed' if i == 3 else s}
    result = execute(owned_plan(tmp_path), tmp_path / 'out', search_budget=5, **a)
    assert result['status'] == 'held' and a['measure'].call_count == 3


@pytest.mark.parametrize('latency', [float('nan'), float('inf'), -1., 0., True, None])
def test_bad_qualified_timing_cannot_win(tmp_path, latency):
    a = adapters()
    a['measure'].side_effect = lambda i, s: {'qualified': True, 'candidate_latency_ms': latency}
    result = execute(build_plan(None, 4), tmp_path / 'out', search_budget=1, **a)
    assert result['status'] == 'held' and not result['success']


def test_unqualified_timing_remains_negative_and_later_slots_run(tmp_path):
    a = adapters()
    a['measure'].side_effect = lambda i, s: {'qualified': False, 'candidate_latency_ms': None}
    result = execute(owned_plan(tmp_path), tmp_path / 'out', search_budget=1, **a)
    assert result['status'] == 'completed' and not result['success']
    assert a['measure'].call_count == 4


def test_duplicate_directory_does_not_make_calls(tmp_path):
    p = build_plan(None, 4)
    a = adapters()
    execute(p, tmp_path / 'out', search_budget=1, **a)
    a = adapters()
    with pytest.raises(FileExistsError):
        execute(p, tmp_path / 'out', search_budget=1, **a)
    a['generate'].assert_not_called()


@pytest.mark.parametrize('mutation', ['budget', 'hash', 'index', 'refine'])
def test_tampered_plan_rejected_before_calls(tmp_path, mutation):
    p = owned_plan(tmp_path)
    if mutation == 'budget':
        p['model_seed_count'] += 1
    elif mutation == 'hash':
        p['source_candidate']['source'] += '# changed'
    elif mutation == 'index':
        p['source_candidate']['candidate_index'] = 0
    else:
        p['source_candidate']['source_execution']['refinement_budget'] = 1
    a = adapters()
    with pytest.raises(ValueError):
        execute(p, tmp_path / 'out', search_budget=5, **a)
    a['generate'].assert_not_called()


@pytest.mark.parametrize('usage', [None, {}, {'total_tokens': -1}, {'total_tokens': True}])
def test_unknown_usage_holds_after_preserving_raw_reply(tmp_path, usage):
    provider = Mock(get_response=Mock(return_value=LLMResponse(CODE, 'm', 'p', usage=usage)))
    recorder = RecordedProvider(provider, tmp_path)
    with pytest.raises(ValueError, match='usage'):
        recorder.get_response('m', [], phase='generation')
    saved = json.loads((tmp_path / 'request_0.json').read_text())
    assert saved['reply']['content'] == CODE and saved['reply']['usage'] == usage
    assert provider.get_response.call_count == 1


def config(tmp_path, **kwargs):
    values = dict(fair_comparison=True, response_cache_dir=str(tmp_path / 'cache'),
                  generation_selection_protocol=SELECTION, memory_record_generation_traces=True,
                  evaluation_protocol='semantic-v3', invocation_protocol='explicit-state-v1', llm_policy='phase-v2')
    values.update(kwargs)
    return RunnerConfig(**values)


def test_protocol_identity_changes_both_selection_and_source_without_changing_legacy(tmp_path):
    legacy = RunnerConfig()
    identity = prefix_identity(legacy)
    assert 'generation_selection_protocol' not in identity
    c = config(tmp_path)
    c.validate()
    assert prefix_identity(c)['generation_selection_protocol'] == SELECTION
    c.memory_mode = 'continual'
    c.memory_protocol = 'quality-v5'
    c.memory_initial_source_protocol = SOURCE
    c.validate()
    assert prefix_identity(c)['memory_initial_source_protocol'] == SOURCE


@pytest.mark.parametrize('field,value', [
    ('fair_comparison', False), ('starting_kernel_root', '/tmp/old'),
    ('memory_record_generation_traces', False), ('evaluation_protocol', 'legacy'),
    ('invocation_protocol', 'legacy'), ('llm_policy', 'legacy'),
])
def test_config_forbids_silent_route_or_contract_changes(tmp_path, field, value):
    c = config(tmp_path, **{field: value})
    with pytest.raises(ValueError):
        c.validate()


def test_collector_preserves_all_slots_source_identity_and_absolute_timing(tmp_path):
    from kernel_memory.collector import generation_attempt_records_from_session
    from kernel_memory.fact_distillation import catalog
    p = owned_plan(tmp_path)
    result = execute(p, tmp_path / 'out', search_budget=5, **adapters())
    records = generation_attempt_records_from_session(tmp_path / 'out', run_id='r', task_id=2,
        task_name='target', task_features={}, compatibility={}, memory_version='v')
    assert len(records) == 4
    r = records[3]
    assert r['candidate_origin'] == 'qualified_memory_source'
    assert r['source_execution'] == result['slots'][3]['source_execution']
    assert r['measurement']['available'] and not r['measurement']['parent_relative']
    assert r['measurement']['time_before_ms'] is None
    assert r['correctness_status'] == 'project_passed' and r['memory_decision'] is None
    r['memory_namespace_id'] = 'own'
    assert any(f['path'] == '/source_execution/outcome' for f in catalog([r]))
    r['source_execution']['refinement_budget'] = 1
    with pytest.raises(ValueError, match='provenance mismatch'):
        catalog([r])


def test_generate_one_explicit_entry_bypasses_router_and_writes_output(tmp_path, monkeypatch):
    from dataclasses import asdict
    from kernelbench_runner import generate_one
    from kernelbench_runner import timed_generation
    from Fuser.auto_agent import AutoKernelRouter
    c = config(tmp_path, memory_mode='continual', memory_protocol='quality-v5',
               memory_namespace_id='own', optimize=True)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(asdict(c)))
    monkeypatch.setattr(generate_one, '_build_generation_memory',
                        Mock(side_effect=AssertionError('Generation cannot read cross-task memory')))
    run = Mock(return_value={'success': True, 'kernel_code': CODE, 'route': 'kernelagent_timed_all'})
    monkeypatch.setattr(timed_generation, 'run', run)
    monkeypatch.setattr(AutoKernelRouter, '__init__', Mock(side_effect=AssertionError('Router forbidden')))
    metadata = tmp_path / 'metadata.json'
    output = tmp_path / 'kernel.py'
    monkeypatch.setattr('sys.argv', ['generate_one', '--problem', str(tmp_path / 'problem.py'),
        '--model', c.model, '--candidate-count', str(c.candidate_count), '--cpu-worker-limit', '4',
        '--search-budget', str(c.search_budget), '--llm-timeout-s', str(c.llm_timeout_s),
        '--test-timeout-s', str(c.agent_test_timeout_s), '--kernel-output', str(output),
        '--metadata-output', str(metadata), '--timed-generation-config', str(path)])
    assert generate_one.main() == 0 and output.read_text() == CODE
    assert json.loads(metadata.read_text())['route'] == 'kernelagent_timed_all'
    run.assert_called_once()
    saved = metadata.read_bytes()
    with pytest.raises(FileExistsError):
        generate_one.main()
    assert metadata.read_bytes() == saved
    run.assert_called_once()
    generate_one._build_generation_memory.assert_not_called()
    assert len(run.call_args.args) == 2


def complete_payload(config, problem, candidate):
    from kernelbench_runner.semantic_v3 import IMPLEMENTATION_SHA256
    trials = [{'seed': config.random_seed + 17171 * (i + 1), 'passed': True,
               'implementation_sha256': IMPLEMENTATION_SHA256, 'contract': 'semantic-v3',
               'case': f'case{i}'} for i in range(config.num_correct_trials)]
    return {'evaluation_complete': True, 'compiled': True, 'runtime_success': True,
            'correct': True, 'oom': False, 'elapsed_time_s': 1.,
            'baseline_latency_ms': 3., 'candidate_latency_ms': 2., 'speedup': 1.5,
            'metadata': {'problem_sha256': digest(problem.read_text()),
                         'candidate_sha256': digest(candidate.read_text()),
                         'evaluation_protocol': 'semantic-v3', 'invocation_protocol': 'explicit-state-v1',
                         'precision_policy': {'cudnn_allow_tf32': False, 'matmul_allow_tf32': False},
                         'semantic_validation': {'contract': 'semantic-v3', 'all_passed': True,
                                                 'cases': [t['case'] for t in trials]},
                         'correctness_trials': {'results': trials},
                         'benchmark_sampling': {'repeats': 3, 'aggregation': 'median',
                                                'baseline_samples_ms': [3., 3., 3.],
                                                'candidate_samples_ms': [2., 2., 2.]}}}


@pytest.mark.parametrize('mode', ['pass', 'source_pass', 'source_fail', 'verification_timeout', 'stale', 'timeout', 'nonzero', 'missing', 'bad_usage'])
def test_concrete_runtime_binds_evaluator_evidence_and_preserves_original_handle(tmp_path, monkeypatch, mode):
    import subprocess
    from kernelbench_runner import timed_generation
    from triton_kernel_agent import agent as agent_module, worker as worker_module
    c = config(tmp_path, model='test-model', candidate_count=2)
    b = None
    if mode.startswith('source_'):
        b, _ = setup(tmp_path)
        c.memory_mode = 'continual'
        c.memory_protocol = 'quality-v5'
        c.memory_namespace_id = 'own'
        c.memory_initial_source_protocol = SOURCE
        b.retrieval_records = []
    problem = tmp_path / 'problem.py'
    problem.write_text('class Model: pass\n')
    args = SimpleNamespace(problem=problem, model=c.model, candidate_count=2,
        metadata_output=tmp_path / 'metadata.json', search_budget=c.search_budget,
        test_timeout_s=c.agent_test_timeout_s, seed=c.random_seed, task_id=2)
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    monkeypatch.setenv('KERNELAGENT_INVOCATION_PROTOCOL', c.invocation_protocol)
    monkeypatch.setenv('KERNELAGENT_LLM_POLICY', c.llm_policy)
    provider = Mock(get_response=Mock(return_value=LLMResponse(CODE, c.model, 'test',
                        usage=None if mode == 'bad_usage' else {'total_tokens': 10})))
    fake_agent = SimpleNamespace(provider=provider, no_cusolver=False, high_reasoning_effort=True,
        prompt_manager=SimpleNamespace(render_kernel_generation_prompt=Mock(return_value='prompt')),
        _extract_code_from_response=lambda text, **kw: text, cleanup=Mock())
    monkeypatch.setattr(agent_module, 'TritonKernelAgent', Mock(return_value=fake_agent))
    refinements = []
    def worker(*a, **kw):
        assert a[1].is_dir() and a[2].is_dir()
        def verify(source, tests, problem, max_refine_attempts):
            refinements.append(max_refine_attempts)
            if mode == 'verification_timeout' and a[0] == 1:
                raise timed_generation.CandidateVerificationTimeout(source, 'Test execution timed out after 300 seconds')
            if mode == 'source_fail' and a[0] == 1:
                return False, source, 'rank mismatch'
            return True, source, ''
        return SimpleNamespace(provider=provider, verify_with_refinement=verify, history=[],
                               _single_verification_pass=lambda source: (True, '', '', None))
    monkeypatch.setattr(worker_module, 'VerificationWorker', worker)
    processes = []
    class Process:
        pid = 7654321
        def __init__(self, command, **kw):
            self.command = command
            processes.append(self)
        def wait(self, timeout):
            if mode == 'timeout':
                raise subprocess.TimeoutExpired(self.command, timeout)
            if mode != 'missing':
                candidate = __import__('pathlib').Path(self.command[self.command.index('--modelnew') + 1])
                value = complete_payload(c, problem, candidate)
                if mode == 'source_pass' and 'slot_1' in str(candidate):
                    value['candidate_latency_ms'] = 1.
                    value['speedup'] = 3.
                    value['metadata']['benchmark_sampling']['candidate_samples_ms'] = [1., 1., 1.]
                if mode == 'stale':
                    value['metadata']['candidate_sha256'] = 'stale'
                __import__('pathlib').Path(self.command[self.command.index('--output') + 1]).write_text(json.dumps(value))
            return 1 if mode == 'nonzero' else 0
    monkeypatch.setattr(timed_generation.subprocess, 'Popen', Process)
    if b is not None:
        with pytest.raises(ValueError, match='Initial generation cannot use cross-task memory'):
            timed_generation.run(args, c, b, None)
        assert not processes
        return
    result = timed_generation.run(args, c, b, None)
    state = json.loads((tmp_path / 'timed_generation/result.json').read_text())
    fake_agent.cleanup.assert_called_once()
    if mode in ('pass', 'source_pass', 'source_fail', 'verification_timeout'):
        assert result['success'] and len(processes) == (1 if mode in ('source_fail', 'verification_timeout') else 2)
        assert refinements == [c.search_budget - 1, 0 if b else c.search_budget - 1]
        assert result['route'] == 'kernelagent_timed_all'
        assert result['request_costs']['known_observed_tokens'] == (10 if b else 20)
        if mode == 'source_pass':
            assert result['selected_candidate_origin'] == 'qualified_memory_source'
            assert result['selected_source_execution']['outcome'] == 'selected'
            assert result['memory_decision'] is None
        if mode == 'source_fail':
            assert state['slots'][1]['source_execution']['outcome'] == 'target_verification_failed'
    else:
        assert not result['success'] and result['infrastructure_error']
        assert state['status'] == 'held'
        assert len(processes) == (0 if mode == 'bad_usage' else 1)
    if mode == 'verification_timeout':
        assert state['status'] == 'completed' and state['selected_index'] == 0
        assert state['slots'][1]['status'] == 'target_verification_timeout'
        assert state['slots'][1]['verification']['candidate_timeout'] is True
    if mode == 'timeout':
        handle = json.loads((tmp_path / 'timed_generation/slot_0/measurement/process.json').read_text())
        assert handle['pid'] == Process.pid
        assert handle['status'] == 'observation_timeout_child_may_be_live'
    if mode == 'bad_usage':
        raw = json.loads((tmp_path / 'timed_generation/slot_0/generation/request_0.json').read_text())
        assert raw['reply']['content'] == CODE


def test_verification_guard_holds_before_refiner_can_run(tmp_path):
    from kernelbench_runner.timed_generation import guard_verification
    worker = SimpleNamespace(_single_verification_pass=Mock(return_value=(False, '', 'Test timed out', None)))
    observations = guard_verification(worker, tmp_path / 'passes.json')
    refiner = Mock()
    with pytest.raises(RuntimeError, match='before refinement'):
        worker._single_verification_pass(CODE)
        refiner()
    refiner.assert_not_called()
    assert observations[0]['stderr'] == 'Test timed out'
    assert json.loads((tmp_path / 'passes.json').read_text()) == observations


def test_request_costs_preserve_unknown_billing_without_estimates(tmp_path):
    from kernelbench_runner.timed_generation import request_costs
    (tmp_path / 'request_0.json').write_text(json.dumps({'status': 'returned', 'reply': {'usage': {'total_tokens': 10}}}))
    (tmp_path / 'request_1.json').write_text(json.dumps({'status': 'failed'}))
    costs = request_costs(tmp_path)
    assert costs['request_records'] == 2 and costs['known_observed_tokens'] == 10
    assert costs['requests_with_unknown_usage'] == 1
    assert costs['http_attempts'] is None and costs['dollar_cost'] is None


@pytest.mark.parametrize('limit', [0, 1])
def test_request_reservation_enforced_before_provider_call(tmp_path, limit):
    provider = Mock(get_response=Mock(return_value=LLMResponse(CODE, 'm', 'p', usage={'total_tokens': 1})))
    recorder = RecordedProvider(provider, tmp_path, max_calls=limit)
    for _ in range(limit):
        recorder.get_response('m', [])
    with pytest.raises(ValueError, match='reservation exhausted'):
        recorder.get_response('m', [])
    assert provider.get_response.call_count == limit and recorder.calls == limit


def test_verification_reservation_enforced_before_second_test(tmp_path):
    from kernelbench_runner.timed_generation import guard_verification
    original = Mock(return_value=(False, '', 'rank mismatch', None))
    worker = SimpleNamespace(_single_verification_pass=original)
    guard_verification(worker, tmp_path / 'passes.json', max_passes=1)
    worker._single_verification_pass(CODE)
    with pytest.raises(ValueError, match='reservation exhausted'):
        worker._single_verification_pass(CODE)
    original.assert_called_once()


@pytest.mark.parametrize('mode', ['pass', 'held', 'all_failed'])
def test_parent_runner_transports_opt_in_config_and_stops_on_hold(tmp_path, monkeypatch, mode):
    from pathlib import Path
    from kernelbench_runner import runner
    c = config(tmp_path, output_root=str(tmp_path / 'runs'), experiment_name='timed-test', task_ids=[1, 2])
    tasks = {}
    for task in (1, 2):
        path = tmp_path / f'{task}_task.py'
        path.write_text('class Model: pass\n')
        tasks[task] = path
    monkeypatch.setattr(runner, '_l1_task_map', lambda root: tasks)
    monkeypatch.setattr(runner, '_prepare_environment', lambda config: {})
    commands = []
    def child(command, **kwargs):
        commands.append(command)
        if 'kernelbench_runner.generate_one' in command:
            assert int(command[command.index('--task-id') + 1]) == len([x for x in commands if 'kernelbench_runner.generate_one' in x])
            config_path = Path(command[command.index('--timed-generation-config') + 1])
            transported = RunnerConfig.from_json(config_path)
            assert transported.generation_selection_protocol == SELECTION
            assert transported.memory_initial_source_protocol == 'off'
            output = Path(command[command.index('--kernel-output') + 1])
            if mode == 'pass':
                output.write_text(CODE)
            meta = Path(command[command.index('--metadata-output') + 1])
            meta.write_text(json.dumps({'success': mode == 'pass', 'route': 'kernelagent_timed_all',
                                        'infrastructure_error': mode == 'held',
                                        'details': {'status': 'held' if mode == 'held' else 'completed'},
                                        'candidate_count': c.candidate_count}))
            return (0 if mode == 'pass' else 1), False
        assert 'kernelbench_runner.evaluate_one' in command
        candidate = Path(command[command.index('--modelnew') + 1])
        problem = Path(command[command.index('--problem') + 1])
        output = Path(command[command.index('--output') + 1])
        output.write_text(json.dumps(complete_payload(c, problem, candidate)))
        return 0, False
    monkeypatch.setattr(runner, '_run_child', child)
    if mode == 'held':
        with pytest.raises(RuntimeError, match='Timed generation held'):
            runner.run_experiment(c)
        assert len(commands) == 1
        assert list((tmp_path / 'runs/timed-test/kernels').glob('*/kernelagent_result.json'))
    else:
        directory = runner.run_experiment(c)
        rows = [json.loads(line) for line in (directory / 'task_results.jsonl').read_text().splitlines()]
        assert [r['task_id'] for r in rows] == [1, 2]
        assert all(r['evaluation_status'] == ('passed' if mode == 'pass' else 'generation_failed') for r in rows)
        assert len(commands) == (4 if mode == 'pass' else 2)


def test_real_deepseek_parameter_and_replay_paths_preserve_independent_slots(tmp_path, monkeypatch):
    from kernelbench_runner.timed_generation import candidate_cache
    from utils.providers.openai_provider import OpenAIProvider
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    monkeypatch.setenv('KERNELAGENT_LLM_POLICY', 'phase-v2')
    monkeypatch.setenv('KERNELAGENT_RESPONSE_CACHE_EVENTS', str(tmp_path / 'cache_events.jsonl'))
    monkeypatch.setenv('KERNELAGENT_RESPONSE_CACHE_DIR', str(tmp_path / 'original'))
    monkeypatch.setenv('KERNELAGENT_LLM_EVENTS', str(tmp_path / 'llm_events.jsonl'))
    provider = OpenAIProvider.__new__(OpenAIProvider)
    provider.base_url = 'https://api.deepseek.com'
    provider.client = SimpleNamespace(base_url=provider.base_url)
    http_params = []
    def request(params, phase):
        http_params.append(copy.deepcopy(params))
        response = SimpleNamespace(id=f'fake_{len(http_params)}',
            choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content=CODE + f'# draw {len(http_params)}'))],
            usage=SimpleNamespace(dict=lambda: {'total_tokens': 10}))
        return response, .01, {'phase': phase}
    provider._request = request
    c = config(tmp_path, model='deepseek-flash')
    replies = []
    packets = []
    for index in (0, 1):
        with candidate_cache(c, 2, index):
            recorder = RecordedProvider(provider, tmp_path / f'records_{index}')
            replies.append(recorder.get_response(c.model, [{'role': 'user', 'content': 'same prompt'}],
                phase='generation', temperature=.8 + index * .1, max_tokens=20000))
        packets.append(json.loads((tmp_path / f'records_{index}/request_0.json').read_text())['request'])
    assert http_params[0] == http_params[1]  # DeepSeek strips temperature.
    assert 'temperature' not in http_params[0]
    assert http_params[0]['max_tokens'] == 65536
    assert http_params[0]['messages'][0]['role'] == 'system'
    assert replies[0].content != replies[1].content and len(http_params) == 2
    assert packets[0]['effective_api_params'] == packets[1]['effective_api_params'] == http_params[0]
    assert packets[0]['cache_directory'] != packets[1]['cache_directory']
    assert __import__('os').environ['KERNELAGENT_RESPONSE_CACHE_DIR'] == str(tmp_path / 'original')
    events = [json.loads(line) for line in (tmp_path / 'cache_events.jsonl').read_text().splitlines()]
    assert [event['cache_hit'] for event in events] == [False, False]


def test_single_attempt_config_changes_identity_and_effective_contract(tmp_path):
    from utils.timeout_contract import effective
    c = config(tmp_path, api_base_url='https://api.deepseek.com')
    old = prefix_identity(c)
    c.llm_retry_policy = 'single-attempt-v1'
    c.validate()
    assert prefix_identity(c) != old
    assert effective(c)['llm_retry_attempts'] == 1
    c.memory_mode = 'continual'
    c.memory_protocol = 'quality-v5'
    c.memory_dir = str(tmp_path / 'memory')
    memory = c.memory_config()
    assert memory.extra['request_retry_policy'] == 'single-attempt-v1'
    from kernelbench_runner.runner import _child_memory_payload
    assert _child_memory_payload(memory)['semantic_request_retry_policy'] == 'single-attempt-v1'


def test_single_attempt_rejects_uncalibrated_config_and_provider_before_call(tmp_path, monkeypatch):
    c = config(tmp_path, llm_retry_policy='single-attempt-v1')
    with pytest.raises(ValueError, match='official DeepSeek'):
        c.validate()
    monkeypatch.setenv('KERNELAGENT_REQUEST_RETRY_POLICY', 'single-attempt-v1')
    provider = Mock()
    recorder = RecordedProvider(provider, tmp_path / 'records')
    with pytest.raises(ValueError, match='calibrated provider'):
        recorder.get_response('m', [])
    provider.get_response.assert_not_called()


def test_memory_anchor_removes_source_and_adaptation_from_only_fixed_slot():
    from types import SimpleNamespace
    from kernelbench_runner.timed_generation import generation_context
    from triton_kernel_agent.prompt_manager import PromptManager
    config = SimpleNamespace(memory_generation_anchor_protocol='slot-zero-v1')
    memory = 'HISTORICAL_SOURCE_AND_ADAPTATION_SENTINEL'
    manager = PromptManager()
    def render(index, context):
        return manager.render_kernel_generation_prompt(
            problem_description='TARGET_CONTRACT', test_code='TARGET_TEST',
            no_cusolver=False, retrieval_context=generation_context(config, index, context))
    anchor = render(0, memory)
    assert anchor == render(0, None)
    assert memory not in anchor and memory in render(1, memory)
    assert 'TARGET_TEST' in anchor
    config.memory_generation_anchor_protocol = 'off'
    assert memory in render(0, memory)


def test_analysis_prompt_projection_drops_run_ids_preserves_measured_difference():
    import copy
    from triton_kernel_agent.opt_worker_component.prescribing.bottleneck_analyzer import analysis_metrics
    raw = {'_kernel': {'Process ID': 100, 'Stream': 7, 'gpu__time_duration.sum': 159339648.0},
           '__profile_attribution__': {'capture_complete': True, 'status': 'dominant_component_observed',
                                       'selected_kernel': '_kernel', 'launches': [{'Process ID': 100}]}}
    before = copy.deepcopy(raw)
    other = copy.deepcopy(raw)
    other['_kernel']['Process ID'] = 200
    other['__profile_attribution__']['launches'][0]['Process ID'] = 200
    assert analysis_metrics(raw) == analysis_metrics(other)
    assert analysis_metrics(raw) == {'gpu__time_duration.sum': 159339648.0}
    other['_kernel']['gpu__time_duration.sum'] += 100
    assert analysis_metrics(raw) != analysis_metrics(other)
    assert raw == before


def test_local_candidate_timeout_reaps_descendants_before_fail_slot(tmp_path, monkeypatch):
    import logging
    import sys
    from pathlib import Path
    import triton_kernel_agent.worker as worker_module
    from kernelbench_runner.timed_generation import guard_verification, CandidateVerificationTimeout
    from tests.test_owned_subprocess import tree
    root, pid_file = tree(tmp_path, timeout=True)
    (tmp_path / 'kernel.py').write_text(CODE)
    worker = worker_module.VerificationWorker.__new__(worker_module.VerificationWorker)
    worker.workdir = tmp_path
    worker.test_files = [root]
    worker.test_timeout_s = 1
    worker.logger = logging.getLogger('candidate-timeout')
    worker._detect_pytorch_compute = lambda source: None
    monkeypatch.setattr(worker_module, 'test_subprocess_command', lambda p: [sys.executable, str(p)])
    observations = guard_verification(worker, tmp_path / 'passes.json', max_passes=1)
    with pytest.raises(CandidateVerificationTimeout):
        worker._single_verification_pass(CODE)
    observation = observations[0]
    assert observation['failure_scope'] == 'candidate' and observation['timed_out']
    assert observation['owned_cleanup']['report']['status'] == 'cleaned'
    assert not observation['owned_cleanup']['report']['remaining']
    assert not (Path('/proc') / pid_file.read_text()).exists()


def test_all_candidate_verification_timeouts_are_terminal_negative_not_hold(tmp_path):
    plan = build_plan(None, 3, protocol='off')
    calls = adapters()
    calls['verify'] = Mock(side_effect=lambda i, source, budget: {
        'success': False, 'source': source, 'candidate_timeout': True,
        'error': 'Test execution timed out after 300 seconds'})
    result = execute(plan, tmp_path / 'negative', search_budget=1, **calls)
    assert result['status'] == 'completed' and not result['success']
    assert result['selected_index'] is None
    assert [s['status'] for s in result['slots']] == ['target_verification_timeout'] * 3
    calls['measure'].assert_not_called()
