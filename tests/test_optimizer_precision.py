from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from kernelbench_runner.optimize_one import optimization_effect
from triton_kernel_agent.opt_worker_component.benchmarking import timing


def fair(monkeypatch):
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    monkeypatch.setattr('kernelbench_runner.fairness.enforce_runtime', lambda: None)


def test_optimizer_reference_model_and_inputs_are_fp32_on_cpu(monkeypatch):
    fair(monkeypatch)
    class Model(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.weight = torch.nn.Parameter(weight)
    get_inputs = lambda: [torch.ones(2, dtype=torch.float64), torch.tensor([1, 2]),
                          {'mask': torch.tensor([True]), 'value': torch.ones(1, dtype=torch.bfloat16)}]
    monkeypatch.setattr(timing, 'load_problem_interface', lambda _: (
        Model, get_inputs, lambda: [torch.ones(2, dtype=torch.bfloat16)]))
    model, inputs = timing.prepare_pytorch_model(Path('unused'), device='cpu', dtype=torch.bfloat16)
    assert model.weight.dtype == torch.float32
    assert model.training is False
    assert inputs[0].dtype == torch.float32
    assert inputs[1].dtype == torch.int64
    assert inputs[2]['mask'].dtype == torch.bool
    assert inputs[2]['value'].dtype == torch.float32


def test_candidate_input_preparation_ignores_legacy_bf16_default(monkeypatch):
    fair(monkeypatch)
    values = timing.prepare_inputs(lambda: [torch.ones(2, dtype=torch.bfloat16)], device='cpu')
    assert values[0].dtype == torch.float32


def test_optimizer_uses_same_cpu_compare_contract_as_generation():
    from kernelbench_runner.optimize_one import build_test_source
    from kernelbench_runner.project_test import build_kernelagent_test_source
    problem = 'class Model: pass\n'
    source = build_test_source(problem, seed=17)
    assert source == build_kernelagent_test_source(problem, seed=17)
    assert '_SEED = 17' in source
    assert 'expected_cpu = _to_cpu(expected)' in source
    assert 'del expected' in source
    assert '_compare(expected_cpu, actual_cpu)' in source
    compile(source, 'optimizer_contract.py', 'exec')


def test_optimizer_worker_inherits_configured_timeout(monkeypatch, tmp_path):
    from triton_kernel_agent import worker as module
    monkeypatch.setattr(module, 'get_model_provider', lambda _: object())
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    monkeypatch.setenv('KERNELAGENT_TEST_TIMEOUT_S', '300')
    args = dict(worker_id=0,workdir=tmp_path,log_dir=tmp_path,test_timeout_s=30)
    assert module.VerificationWorker(**args).test_timeout_s == 300
    monkeypatch.delenv('KERNELAGENT_FAIR_COMPARISON')
    assert module.VerificationWorker(**args).test_timeout_s == 30


def test_fallback_correctness_is_not_a_completed_optimization_arm():
    from kernelbench_runner.runner import optimization_stage_status
    assert optimization_stage_status(True, True, {}) == {
        'requested': True, 'status': 'failed', 'valid_for_effect_comparison': False}
    assert optimization_stage_status(True, True, {}, timed_out=True)['status'] == 'timed_out'
    assert optimization_stage_status(True, True, {'success': True, 'optimized': True})['valid_for_effect_comparison']
    assert optimization_stage_status(False, True, {})['status'] == 'not_requested'


def test_initial_verifier_retains_resource_failure_kind(monkeypatch, tmp_path):
    from triton_kernel_agent.platform.nvidia import NvidiaVerifier
    from triton_kernel_agent import worker as module
    outcomes = iter([(False, '', 'torch.OutOfMemoryError: CUDA out of memory'), (True, 'kernel', '')])
    class Worker:
        def __init__(self, **kwargs): pass
        def verify_with_refinement(self, **kwargs): return next(outcomes)
    monkeypatch.setattr(module, 'VerificationWorker', Worker)
    problem = tmp_path / 'source.py'
    problem.write_text('class Model: pass\n')
    verifier = NvidiaVerifier(tmp_path / 'logs', Mock())
    assert verifier.verify('kernel', problem, ['test']) is False
    assert verifier.last_failure_kind == 'oom'
    assert 'OutOfMemoryError' in verifier.last_error
    assert verifier.verify('kernel', problem, ['test']) is True
    assert verifier.last_error is None and verifier.last_failure_kind is None


def test_candidate_dtype_inference_cannot_override_fair_policy(monkeypatch, tmp_path):
    fair(monkeypatch)
    from triton_kernel_agent.opt_worker_component.benchmarking.kernel_subprocess import resolve_benchmark_dtype
    kernel = tmp_path / 'kernel.py'
    kernel.write_text('"""Do not use bfloat16."""\ndef kernel_function(x): return x\n')
    assert resolve_benchmark_dtype(kernel, torch.bfloat16) == torch.float32
    monkeypatch.delenv('KERNELAGENT_FAIR_COMPARISON')
    assert resolve_benchmark_dtype(kernel, torch.float32) == torch.bfloat16


def test_ncu_wrapper_overrides_docstring_dtype_inference(monkeypatch, tmp_path):
    from triton_kernel_agent.opt_worker_component.profiling.ncu_wrapper_factory import NCUWrapperFactory
    import inspect
    kernel, problem = tmp_path / 'kernel.py', tmp_path / 'problem.py'
    kernel.write_text('def kernel_function(x): return x\n')
    problem.write_text('def get_inputs(): return []\ndef get_init_inputs(): return []\n')
    wrapper = NCUWrapperFactory(logger=Mock()).create_ncu_wrapper(kernel, problem, tmp_path / 'output')
    source = wrapper.read_text()
    compile(source, 'wrapper.py', 'exec')
    monkeypatch.setattr(inspect, 'getsource', lambda _: 'bfloat16 mentioned only in a comment')
    namespace = dict(torch=torch, inspect=inspect, kernel_function=lambda x: x, _fair_precision=True)
    segment = source[source.index('# Infer required dtype'):source.index('# Prepare inputs:')]
    exec(segment, namespace)
    assert namespace['required_dtype'] == torch.float32


@pytest.mark.parametrize('initial,best,changed,improved,ratio', [
    (20.0, 15.0, True, True, 20 / 15),
    (20.0, 15.0, False, False, 20 / 15),
    (15.0, 20.0, True, False, 0.75),
    (float('inf'), 15.0, True, False, None),
])
def test_stage_success_is_not_improvement(initial, best, changed, improved, ratio):
    result = optimization_effect('original', 'new' if changed else 'original', initial, best)
    assert result['kernel_changed'] is changed
    assert result['runtime_improved'] is improved
    assert result['optimizer_speedup_vs_initial'] == ratio


@pytest.mark.parametrize('compiled', [False, True])
def test_optimizer_reference_releases_tensor_cache_before_child(monkeypatch, tmp_path, compiled):
    import weakref
    from contextlib import nullcontext
    from triton_kernel_agent.opt_worker_component.benchmarking import benchmark as module
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    tensors = []
    def prepare(**kwargs):
        value = torch.ones(2)
        tensors.append(weakref.ref(value))
        return lambda x: x, (value,)
    monkeypatch.setattr(module, 'prepare_pytorch_model', prepare)
    monkeypatch.setattr(module, 'time_with_triton_do_bench', lambda *a, **k: [1.0, 1.0])
    monkeypatch.setattr(module.torch, 'compile', lambda model: model)
    monkeypatch.setattr(module.torch.cuda, 'synchronize', lambda: None)
    cleared = []
    monkeypatch.setattr(module.torch.cuda, 'empty_cache', lambda: cleared.append(tensors[0]() is None))
    bench = module.Benchmark.__new__(module.Benchmark)
    bench.lock_manager = nullcontext()
    bench.logger = Mock()
    bench.timing_method, bench.warmup, bench.repeat = 'do_bench', 1, 1
    method = bench.benchmark_pytorch_compile if compiled else bench.benchmark_pytorch
    result = method(tmp_path / 'unused.py')
    assert result['time_ms'] == 1.0
    assert cleared == [True]
