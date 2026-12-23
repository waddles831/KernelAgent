import pytest
from kernelbench_runner.evaluate_one import _measure_pair


def test_interleaved_median_preserves_outlier_without_claiming_gain():
    reference, candidate = object(), object()
    sequence = iter([30, 15, 15, 15, 15, 15])
    calls = []
    def bench(fn, **kwargs):
        calls.append(fn)
        return next(sequence)
    baseline, measured, meta = _measure_pair(reference, candidate, bench, warmup=1000, rep=100, repeats=3)
    assert baseline == measured == 15
    assert calls == [reference, candidate, candidate, reference, reference, candidate]
    assert meta['baseline_samples_ms'] == [30, 15, 15]
    assert meta['candidate_samples_ms'] == [15, 15, 15]


@pytest.mark.parametrize('value', [0, -1, float('inf'), float('nan')])
def test_invalid_samples_cannot_hide_in_median(value):
    with pytest.raises(ValueError, match='Invalid baseline'):
        _measure_pair(object(), object(), lambda *a, **kw: value, warmup=0, rep=1, repeats=3)


def test_runner_ms_windows_reach_reference_as_durations(monkeypatch,tmp_path):
    import logging
    import threading
    import triton_kernel_agent.opt_worker_component.benchmarking.benchmark as module
    monkeypatch.setenv('KERNELAGENT_BENCHMARK_WARMUP_MS','1000.5')
    monkeypatch.setenv('KERNELAGENT_BENCHMARK_REP_MS','100.25')
    monkeypatch.setattr('kernelbench_runner.optimization_process.control',lambda:None)
    monkeypatch.setattr(module,'prepare_pytorch_model',lambda **kw:(object(),[]))
    monkeypatch.setattr(module,'compute_timing_stats',lambda times:{'mean':times[0]})
    calls=[]
    def bench(fn,args,**kw):
        calls.append(kw)
        return [1.0]
    monkeypatch.setattr(module,'time_with_triton_do_bench',bench)
    def forbidden(*a,**kw):raise AssertionError('Millisecond windows must not become iteration counts')
    monkeypatch.setattr(module,'time_with_cuda_events',forbidden)
    b=module.Benchmark(logging.getLogger(__name__),tmp_path,threading.Lock())
    assert b.benchmark_pytorch(tmp_path/'problem.py')['time_ms']==1.0
    assert calls[0]['warmup']==1000.5 and calls[0]['rep']==100.25


def test_standalone_iteration_counts_and_partial_runner_windows(monkeypatch,tmp_path):
    import logging
    import threading
    from triton_kernel_agent.opt_worker_component.benchmarking.benchmark import Benchmark
    for name in ['KERNELAGENT_BENCHMARK_WARMUP_MS','KERNELAGENT_BENCHMARK_REP_MS']:
        monkeypatch.delenv(name,raising=False)
    b=Benchmark(logging.getLogger(__name__),tmp_path,threading.Lock(),warmup=3,repeat=7)
    assert (b.timing_method,b.warmup,b.repeat)==('cuda_event',3,7)
    monkeypatch.setenv('KERNELAGENT_BENCHMARK_WARMUP_MS','1000')
    with pytest.raises(ValueError,match='Both runner'):Benchmark(logging.getLogger(__name__),tmp_path,threading.Lock())
