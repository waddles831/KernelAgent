"""Actual worker/orchestrator/verifier/benchmark/profile flow, local boundaries.

Only model transport, target test execution, timings and NCU data are synthetic.
No GPU/network/efficacy claims. Paired arms retain actual request provenance.
"""
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from kernelbench_runner.generation_control import OPTIMIZATION_VERSION, PATH_ENV, SHA_ENV, audit
from kernelbench_runner import optimization_process
from kernelbench_runner.optimization_pairing import install
from kernelbench_runner.optimization_pair_audit import audit as audit_requests
from kernelbench_runner.transport_reconciliation import reconcile
from tests.test_generation_control import fixture, admitted, state
from tests.test_optimization_pairing import setup
from tests.test_optimization_process_control import attach_owned

PARENT = 'def kernel_function(x):\n    return x\n# parent identity kernel\n'
CANDIDATE = 'def kernel_function(x):\n    return x\n# independently sampled candidate ' + 'detail ' * 25 + '\n'
METRICS = {'kernel': {'fixture': 42}}


def run_arm(tmp_path, monkeypatch, provider, arm, name, mode):
    import triton_kernel_agent.worker as verify_module
    from triton_kernel_agent.opt_worker import OptimizationWorker
    from triton_kernel_agent.opt_worker_component.benchmarking.benchmark import Benchmark
    from triton_kernel_agent.opt_worker_component.profiling.kernel_profiler import KernelProfiler, ProfilerResults, ProfilerMetadata
    from triton_kernel_agent.opt_worker_component.prescribing.bottleneck_analyzer import BottleneckResult
    from kernelbench_runner.project_test import build_kernelagent_test_source
    c, template = arm(name)
    root = tmp_path / name
    control, _ = fixture(root, protocol=OPTIMIZATION_VERSION, cap=300000, batch_timeout_s=3000, max_model_input_bytes=120000,
        extra_actions={'model': {'cap': 6, 'wall_s': 100, 'gpu': False},
                       'optimization_verification': {'cap': 4, 'wall_s': 100, 'gpu': True},
                       'optimization_benchmark': {'cap': 4, 'wall_s': 100, 'gpu': True},
                       'optimization_profile': {'cap': 4, 'wall_s': 100, 'gpu': True}})
    path = control.path;admitted(control)
    monkeypatch.setenv(PATH_ENV, str(path));monkeypatch.setenv(SHA_ENV, control.expected_sha)
    monkeypatch.setattr('kernelbench_runner.generation_control.from_environment', lambda: control)
    monkeypatch.setattr(optimization_process, 'control', lambda: control)
    monkeypatch.setenv('KERNELAGENT_EVALUATION_PROTOCOL', 'semantic-v3')
    monkeypatch.setenv('KERNELAGENT_INVOCATION_PROTOCOL', 'explicit-state-v1')
    monkeypatch.setenv('KERNELAGENT_TEST_TIMEOUT_S', '5')
    monkeypatch.setenv('KERNELAGENT_OPTIMIZATION_BENCHMARK_TIMEOUT_S', '5')
    work = root / 'actual_worker';work.mkdir()
    artifacts, output = work / 'artifacts', work / 'output';artifacts.mkdir();output.mkdir()
    problem = root / 'problem.py';problem.write_text('class Model: pass\n')
    target_test = build_kernelagent_test_source(problem.read_text(), evaluation_protocol='semantic-v3',
        invocation_protocol='explicit-state-v1', seed=c.random_seed, num_correct_trials=c.num_correct_trials)
    monkeypatch.setattr(verify_module, 'get_model_provider', lambda model: provider)
    verifier = verify_module.VerificationWorker(0, work, root, openai_model=c.model, test_timeout_s=5)
    test_calls = []
    def owned(command, *, report_path, **kwargs):
        if '--json' in command:
            result_path = Path(command[command.index('--json') + 1])
            kernel = Path(command[command.index('--kernel') + 1])
            result_path.write_text(json.dumps({'kernels': {kernel.stem: {'time_ms': 20. if mode == 'reject' else 5.}}}))
            code = 0
        else:
            test_calls.append(1)
            code = int(mode == 'verify_fail' or (mode == 'repair' and len(test_calls) == 1))
        return attach_owned(SimpleNamespace(returncode=code, stdout='', stderr='candidate mismatch' if code else ''), report_path)
    monkeypatch.setattr('utils.owned_subprocess.run', owned)
    lock = Mock();lock.acquire.return_value = True
    benchmark = Benchmark(logging.getLogger('flow-bench'), artifacts, lock)
    profiler = KernelProfiler(logging.getLogger('flow-profile'), artifacts, root)
    profiler.ncu_version = 'local';profiler.ncu_timeout_seconds = 5
    def ncu(wrapper, kernel, problem, round_num, retries):
        if mode == 'profile_fail':raise RuntimeError('local NCU failure')
        meta = ProfilerMetadata(str(kernel), str(problem), round_num, 'local', 'local')
        meta.owned_process = attach_owned(SimpleNamespace(returncode=0), root / f'profile_owned_{round_num}.json').owned_process
        return ProfilerResults(pd.DataFrame(), METRICS, meta)
    profiler._profile_kernel_impl = Mock(side_effect=ncu)
    roof = SimpleNamespace(efficiency_pct=10., compute_sol_pct=10., memory_sol_pct=10., bottleneck='compute', at_roofline=False)
    roof.to_dict = lambda: {'efficiency_pct': 10., 'compute_sol_pct': 10., 'memory_sol_pct': 10., 'bottleneck': 'compute',
        'headroom_pct': 90., 'at_roofline': False, 'uses_tensor_cores': False, 'warnings': []}
    roofline = SimpleNamespace(reset_history=Mock(), analyze=lambda *a, **kw: roof,
        should_stop=lambda *a: (False, ''), config=SimpleNamespace(early_stop=False))
    class Analyzer:
        def __init__(self):self.provider = provider;self.roofline = roofline
        def analyze(self, *args):
            self.provider.get_response(c.model, [{'role': 'user', 'content': 'analysis'}], phase='analysis')
            return [BottleneckResult(category='compute', summary='local', reasoning='local',
                root_causes=[{'cause': 'local'}], recommended_fixes=[{'fix': 'local'}])]
    worker = OptimizationWorker.__new__(OptimizationWorker)
    worker.worker_id = 0;worker.workdir = work;worker.use_rag = False
    worker.profiler = profiler;worker.benchmarker = benchmark;worker.bottleneck_analyzer = Analyzer()
    worker.verification_worker = verifier;worker.provider = provider
    from triton_kernel_agent.prompt_manager import PromptManager
    worker.prompt_manager = PromptManager()
    worker.prompt_manager.render_kernel_optimization_prompt = Mock(wraps=worker.prompt_manager.render_kernel_optimization_prompt)
    worker.openai_model = c.model;worker.high_reasoning_effort = False;worker.kernel_file = work / 'kernel.py'
    worker.gpu_specs = None;worker.pytorch_baseline_time = 30.;worker.artifact_dir = artifacts;worker.output_dir = output
    worker.logger = logging.getLogger('flow');worker.roofline_analyzer = roofline
    worker.divergence_threshold = 50.;worker.sol_improvement_threshold = 5.
    worker.bottleneck_id = None;worker.bottleneck_override = None
    worker.rag_prescriber = worker.memory_bridge = worker.memory_config = None
    if name == 'plus':
        from kernel_memory.integration import MemoryBridge
        from kernel_memory.ownership import create_owner
        from kernel_memory.features import extract_task_features
        memory = root / 'memory';memory.mkdir()
        namespace = 'flow_plus'
        create_owner(memory, namespace, name)
        monkeypatch.setenv('KERNELAGENT_RUN_DIR', str(root))
        monkeypatch.setenv('KERNELAGENT_MEMORY_NAMESPACE_ID', namespace)
        payload = dict(protocol='quality-v5', mode='continual', namespace_id=namespace,
            store_dir=str(memory), run_id=name, task_id=1, task_name='local', phase='optimization',
            task_features=extract_task_features(problem), compatibility={'compatibility_key': 'local'})
        worker.memory_config = payload;worker.memory_bridge = MemoryBridge(payload)
    worker.prior_history = worker.prior_reflexions = []
    worker.pairing_state = install(worker, template.value)
    baseline = dict(efficiency_pct=10., compute_sol_pct=10., memory_sol_pct=10., bottleneck='compute', ncu_metrics=METRICS)
    if mode == 'profile_fail':
        with pytest.raises(RuntimeError):
            worker.optimize_kernel(PARENT, problem, [target_test], known_kernel_time=10., max_opt_rounds=1, baseline_metrics=baseline)
        assert state(control)['status'] == 'held'
        assert [r['phase'] for r in worker.pairing_state.data['requests']] == ['analysis', 'optimization']
        return None
    result = worker.optimize_kernel(PARENT, problem, [target_test], known_kernel_time=10., max_opt_rounds=1, baseline_metrics=baseline)
    if name == 'plus':
        assert worker.memory_bridge.retrieval_records
        assert not worker.prompt_manager.render_kernel_optimization_prompt.call_args.kwargs['experience_context']
    control.complete()
    assert audit(path, control.expected_sha)['complete']
    report = audit_requests(work / 'paired_requests', expected_position=template.value,
        parent_source=PARENT, returned_source=result[1], cache_events=root / 'llm_response_cache_events.jsonl',
        transport_events=root / 'llm_request_events_transport.jsonl')
    transport = reconcile(path, control.expected_sha, root)
    assert report['request_records'] == transport['model_actions']
    return result, transport


@pytest.mark.parametrize('mode', ['accept', 'reject', 'repair', 'verify_fail', 'malformed', 'profile_fail'])
def test_real_worker_loop_and_lease_guards(tmp_path, monkeypatch, mode):
    provider, calls, arm = setup(tmp_path, monkeypatch)
    original = provider._request
    def local(params, phase):
        from kernelbench_runner.generation_control import from_environment
        from_environment().authorize_transport(params)
        response, elapsed, metadata = original(params, phase)
        response.choices[0].message.content = ('{}' if phase in ('analysis', 'reflexion') else
            'malformed' if mode == 'malformed' else '```python\n' + CANDIDATE + '```')
        return response, elapsed, metadata
    provider._request = local
    first = run_arm(tmp_path, monkeypatch, provider, arm, 'minus', mode)
    if mode == 'profile_fail':return
    result, transport = first
    assert result[1] == (PARENT if mode in ('reject', 'verify_fail', 'malformed') else CANDIDATE.strip())
    assert bool(result[0]) is (mode not in ('verify_fail', 'malformed'))
    assert transport['new_local_http_requests'] == len(calls)
    assert len(calls) == {'accept': 3, 'reject': 3, 'repair': 4, 'verify_fail': 5, 'malformed': 2}[mode]
    second = run_arm(tmp_path, monkeypatch, provider, arm, 'plus', mode)
    assert second[0][1] == result[1] and second[1]['new_local_http_requests'] == 0
