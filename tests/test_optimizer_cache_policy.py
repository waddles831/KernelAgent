from contextlib import contextmanager


def test_optimizer_subprocess_uses_explicit_cache_policy(monkeypatch):
    from kernelbench_runner import benchmark_memory
    from triton_kernel_agent.opt_worker_component.benchmarking import kernel_subprocess
    events=[]
    @contextmanager
    def scope(policy):
        events.append(('enter',policy))
        yield
        events.append(('exit',policy))
    def bench(fn,**kwargs):
        assert events[-1]==('enter','preallocate')
        fn()
        return 2.0
    monkeypatch.setenv('KERNELAGENT_BENCHMARK_CACHE_POLICY','preallocate')
    monkeypatch.setattr(benchmark_memory,'benchmark_cache_scope',scope)
    monkeypatch.setattr(kernel_subprocess.tt,'do_bench',bench)
    assert kernel_subprocess._benchmark(lambda:events.append(('kernel',None)),(),[],'saved')==2.0
    assert events==[('enter','preallocate'),('kernel',None),('exit','preallocate')]
