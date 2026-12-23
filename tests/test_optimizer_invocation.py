import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from kernelbench_runner.adapter import bind_kernel_to_model
from triton_kernel_agent.opt_worker_component.benchmarking import kernel_subprocess as module


def test_constructor_scalar_is_not_a_runtime_argument(monkeypatch, tmp_path):
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    class Model(torch.nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.dim = dim
    kernel = tmp_path / 'kernel.py'
    kernel.write_text('def kernel_function(x): return x.max(dim=1).values\n')
    fn, extra = module._prepare_kernel(kernel, Model, None, [1], 'cpu', torch.float32)
    x = torch.tensor([[1., 3.], [2., 0.]])
    assert extra == []
    assert torch.equal(fn(x), x.max(dim=1).values)


def test_state_forwarding_uses_required_signature_not_parameter_names():
    model = torch.nn.Linear(2, 2, bias=False)
    def kernel(x, arbitrary_filter_name, option=7):
        assert not torch.is_grad_enabled()
        assert option == 7
        assert arbitrary_filter_name is model.weight
        return x @ arbitrary_filter_name.T
    x = torch.ones(1, 2)
    assert torch.equal(bind_kernel_to_model(kernel, model)(x), model(x))


def test_probe_output_is_released_before_timing(monkeypatch, tmp_path):
    monkeypatch.delenv('KERNELAGENT_FAIR_COMPARISON', raising=False)
    (tmp_path / 'kernel.py').write_text('def kernel():\n    pass\n')
    args = SimpleNamespace(device='cpu', dtype='float32', quiet=True,
                           kernel=tmp_path/'kernel.py', problem=tmp_path/'problem.py',
                           size=1, warmup=1, repeat=1, baseline=False, json=None)
    monkeypatch.setattr(module, '_parse_args', lambda: args)
    monkeypatch.setattr(module, '_load_problem', lambda *a: (object, (), [], None))
    monkeypatch.setattr(module, '_prepare_kernel', lambda *a: (lambda: None, []))
    refs = []
    class LargeOutput: pass
    def probe(*a):
        output = LargeOutput()
        refs.append(weakref.ref(output))
        return output
    def benchmark(*a):
        assert refs[0]() is None, 'probe output remains resident during timing'
        return 1.0
    monkeypatch.setattr(module, '_run_once', probe)
    monkeypatch.setattr(module, '_benchmark', benchmark)
    module.main()


def test_fair_benchmark_error_is_not_silenced_as_infinite_success(monkeypatch):
    import pytest
    monkeypatch.setenv('KERNELAGENT_FAIR_COMPARISON', '1')
    monkeypatch.setattr(module.tt, 'do_bench', Mock(side_effect=RuntimeError('CUDA out of memory')))
    with pytest.raises(RuntimeError, match='out of memory'):
        module._benchmark(lambda: None, (), [], 'candidate')


def test_worker_retains_provider_error_chain(monkeypatch, tmp_path):
    import queue
    from triton_kernel_agent.platform.nvidia import _nvidia_worker_process
    import triton_kernel_agent.opt_worker as worker_module
    APITimeoutError = type('APITimeoutError', (Exception,), {})
    class Worker:
        def __init__(self, **kwargs): pass
        def optimize_kernel(self, **kwargs): raise APITimeoutError('request timed out')
    monkeypatch.setattr(worker_module, 'OptimizationWorker', Worker)
    problem = tmp_path/'problem.py'
    problem.write_text('')
    results = queue.Queue()
    _nvidia_worker_process(
        worker_id=0, kernel_code='initial', known_time=1.0, parent_id='initial',
        problem_file=problem, test_code=[], workdir=tmp_path/'worker',
        log_dir=tmp_path/'logs', result_queue=results, benchmark_lock=None,
        profiling_semaphore=None, pytorch_baseline=1.0, bottleneck_id=1,
        openai_model='test', high_reasoning_effort=False, bottleneck_override=None,
        worker_kwargs={}, prior_history=[], prior_reflexions=[], baseline_metrics=None,
        gpu_id=0,
    )
    result = results.get_nowait()
    assert result['infrastructure_error']
    assert result['error_chain'] == ['APITimeoutError']
    assert 'APITimeoutError' in result['traceback']


def test_bound_callable_keeps_initialized_model_owner_alive():
    import gc
    import weakref
    model = torch.nn.Linear(3, 2)
    owner = weakref.ref(model)
    def kernel(x, weight, bias):
        return torch.nn.functional.linear(x, weight, bias)
    bound = bind_kernel_to_model(kernel, model)
    del model
    gc.collect()
    assert owner() is not None
    assert bound._kernelbench_reference_model is owner()
    assert bound(torch.ones(1, 3)).shape == (1, 2)
    del bound
    gc.collect()
    assert owner() is None


def test_benchmark_reports_structured_error_instead_of_stderr_warning(monkeypatch,tmp_path):
    import json
    import threading
    from triton_kernel_agent.opt_worker_component.benchmarking.benchmark import Benchmark
    from triton_kernel_agent.opt_worker_component.benchmarking import benchmark as b
    def child(cmd,**kwargs):
        result=tmp_path/'benchmark_results.json'
        result.write_text(json.dumps({'kernels':{'initial_kernel':{'error':'could not resolve model .gn'}}}))
        return SimpleNamespace(returncode=1,stderr='FutureWarning: deprecated',stdout='execution failed')
    monkeypatch.setattr(b.subprocess,'run',child)
    logger=Mock();bench=Benchmark(logger,tmp_path,threading.Lock())
    result=bench.benchmark_kernel(tmp_path/'initial_kernel.py',tmp_path/'problem.py')
    assert result['time_ms']==float('inf')
    assert 'could not resolve model .gn' in logger.error.call_args[0][0]
    failure=json.loads((tmp_path/'initial_kernel_benchmark_failure.json').read_text())
    assert failure['stderr']=='FutureWarning: deprecated' and failure['returncode']==1
