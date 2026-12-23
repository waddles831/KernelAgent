"""Exercise real CLI validation, scheduler target and lazy analyzer boundaries.

Process launch and GPU/LLM components are local substitutes; no external work.
"""
import copy
from dataclasses import asdict
import json
import queue
from types import SimpleNamespace

import pytest

from kernelbench_runner.optimize_one import _pairing_payload
from kernelbench_runner.optimization_pairing import install
from tests.test_optimization_pairing import setup
from tests.test_timed_generation import CODE


def cli_args(config, path):
    path.write_text(json.dumps(asdict(config)))
    return SimpleNamespace(pair_config=path, model=config.model,
        rounds=config.optimization_rounds, strategy=config.optimization_strategy,
        top_kernels=config.optimization_top_kernels, bottlenecks=config.optimization_bottlenecks,
        max_no_improvement=config.optimization_max_no_improvement, gpu_id=config.gpu_id,
        seed=config.random_seed, gpu_arch=config.gpu_arch, task_id=17)


def test_cli_config_through_real_scheduler_and_worker_target_without_memory(tmp_path, monkeypatch):
    from triton_kernel_agent.platform import nvidia
    import triton_kernel_agent.opt_worker as worker_module
    _, _, arm = setup(tmp_path, monkeypatch)
    config, _ = arm('config')
    config.memory_mode = 'off'
    args = cli_args(config, tmp_path / 'pair.json')
    value = _pairing_payload(args)
    seen = []
    class Worker:
        def __init__(self, **kwargs):seen.append(kwargs)
        def optimize_kernel(self, **kwargs):
            assert kwargs['max_opt_rounds'] == 1
            return True, CODE, {'best_time_ms': 1.0}
    monkeypatch.setattr(worker_module, 'OptimizationWorker', Worker)
    class LocalQueue(queue.Queue):
        def close(self):pass
        def join_thread(self):pass
    class LocalProcess:
        def __init__(self, target, args):self.target, self.args = target, args
        def start(self):self.target(*self.args)
        def join(self, timeout=None):pass
        def is_alive(self):return False
        def close(self):pass
    monkeypatch.setattr(nvidia.mp, 'Process', LocalProcess)
    monkeypatch.setattr(nvidia.mp, 'Queue', LocalQueue)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'original')
    problem = tmp_path / 'problem.py';problem.write_text('')
    original = copy.deepcopy(value)
    from triton_kernel_agent.opt_manager import OptimizationManager
    manager = OptimizationManager(strategy='greedy', num_workers=1, max_rounds=3,
        log_dir=tmp_path / 'manager', openai_model=config.model,
        gpu_ids=[config.gpu_id], gpu_name='local-test', pairing_config=value)
    runner = manager.worker_runner
    assert isinstance(runner, nvidia.NvidiaWorkerRunner)
    parent = SimpleNamespace(kernel_code=CODE, metrics=SimpleNamespace(time_ms=2.), program_id='parent')
    result = runner.run_workers([{'parent': parent, 'bottleneck_id': 1}] * 2,
        3, problem, [], 4., [], [])
    assert len(result) == 2 and all(r['success'] for r in result)
    assert runner.worker_kwargs['pairing_config'] == original
    assert [w['pairing_config']['worker_index'] for w in seen] == [0, 1]
    assert all(w['pairing_config']['global_round'] == 3 and
               w['pairing_config']['task_id'] == 17 and 'memory_config' not in w for w in seen)
    for index in (0, 1):
        saved = json.loads((runner.log_dir / f'workers/w{index}/r3/scheduled_input.json').read_text())
        assert saved['parent_source'] == CODE and saved['position']['task_id'] == 17
        assert saved['worker_id'] == index and saved['global_round'] == 3
    with pytest.raises(FileExistsError):
        runner.run_workers([{'parent': parent, 'bottleneck_id': 1}], 3, problem, [], 4., [], [])
    assert len(seen) == 2


@pytest.mark.parametrize('field,value', [('model', 'wrong'), ('rounds', 999), ('task_id', -1),
                                       ('gpu_id', 999), ('seed', 999)])
def test_cli_rejects_wrong_actual_command_before_worker(tmp_path, monkeypatch, field, value):
    _, _, arm = setup(tmp_path, monkeypatch)
    config, _ = arm('config')
    args = cli_args(config, tmp_path / 'pair.json');setattr(args, field, value)
    with pytest.raises(ValueError):_pairing_payload(args)


def test_real_lazy_analyzer_installs_once_and_records_analysis(tmp_path, monkeypatch):
    from triton_kernel_agent.platform.nvidia import NvidiaBottleneckAnalyzer
    import utils.providers
    from kernel_perf_agent.kernel_opt.diagnose_prompt import gpu_specs
    from triton_kernel_agent.opt_worker_component.prescribing import bottleneck_analyzer
    provider, calls, arm = setup(tmp_path, monkeypatch)
    config, state_template = arm('config')
    analyzer = NvidiaBottleneckAnalyzer(openai_model=config.model, gpu_name='local-test')
    monkeypatch.setattr(utils.providers, 'get_model_provider', lambda model: provider)
    monkeypatch.setattr(gpu_specs, 'get_gpu_specs', lambda name: {})
    class Delegate:
        def __init__(self, **kwargs):self.provider = kwargs['provider']
    monkeypatch.setattr(bottleneck_analyzer, 'BottleneckAnalyzer', Delegate)
    work = tmp_path / 'lazy';work.mkdir()
    worker = SimpleNamespace(use_rag=False, worker_id=0, workdir=work, provider=provider,
        verification_worker=SimpleNamespace(provider=provider), bottleneck_analyzer=analyzer)
    state = install(worker, state_template.value)
    assert analyzer._delegate is None
    delegate = analyzer._get_delegate()
    assert analyzer._get_delegate() is delegate and delegate.provider.state is state
    state.begin(CODE, 1);state.local_round(1)
    delegate.provider.get_response(config.model, [], phase='analysis')
    assert len(calls) == 1 and state.data['counts'] == {'analysis/analysis': 1}
    with pytest.raises(ValueError, match='before bottleneck'):
        analyzer.set_provider_transform(lambda p: p)


def test_real_worker_outer_wrapper_rejects_swallowed_provider_failure(tmp_path, monkeypatch):
    import logging
    import triton_kernel_agent.opt_worker as module
    provider, calls, arm = setup(tmp_path, monkeypatch, failure='optimization')
    config, state = arm('config')
    # The actual outer method owns begin(), so use an unstarted fresh state.
    from kernelbench_runner.optimization_pairing import State
    work = tmp_path / 'outer';work.mkdir()
    state = State(state.value, 0, work)
    class SwallowingOrchestrator:
        def __init__(self, **kwargs):self.provider = kwargs['provider']
        def optimize_kernel(self, **kwargs):
            self.pairing_state.local_round(1)
            try:self.provider.get_response(config.model, [], phase='optimization')
            except RuntimeError:pass
            return True, CODE, {}
    monkeypatch.setattr(module, 'OptimizationOrchestrator', SwallowingOrchestrator)
    worker = module.OptimizationWorker.__new__(module.OptimizationWorker)
    for name in ('profiler benchmarker bottleneck_analyzer verification_worker prompt_manager '
                 'kernel_file gpu_specs pytorch_baseline_time artifact_dir output_dir '
                 'roofline_analyzer divergence_threshold sol_improvement_threshold bottleneck_id '
                 'bottleneck_override rag_prescriber memory_bridge memory_config '
                 'prior_history prior_reflexions').split():
        setattr(worker, name, None)
    worker.worker_id = 0;worker.logger = logging.getLogger('outer')
    worker.provider = state.provider(provider, 'candidate')
    worker.openai_model = config.model;worker.high_reasoning_effort = False
    worker.pairing_state = state
    with pytest.raises(RuntimeError, match='no valid fallback'):
        worker.optimize_kernel(CODE, tmp_path / 'problem.py', [], max_opt_rounds=1)
    assert len(calls) == 1 and state.data['status'] == 'held'
