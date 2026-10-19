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
