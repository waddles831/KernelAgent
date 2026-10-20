import pytest

from kernelbench_runner.benchmark_memory import benchmark_cache_scope


def test_preallocation_precedes_warmup_and_reuses_one_buffer():
    events = []
    class Driver:
        def get_empty_cache_for_benchmark(self):
            events.append('allocate')
            return object()
    driver = Driver()
    original = driver.get_empty_cache_for_benchmark
    with benchmark_cache_scope('preallocate', driver):
        events.append('warmup')
        buffers = [driver.get_empty_cache_for_benchmark() for _ in range(6)]
        assert all(buffer is buffers[0] for buffer in buffers)
    assert events == ['allocate', 'warmup']
    assert driver.get_empty_cache_for_benchmark == original


def test_driver_is_restored_after_benchmark_exception():
    class Driver:
        def get_empty_cache_for_benchmark(self):
            return object()
    driver = Driver()
    original = driver.get_empty_cache_for_benchmark
    with pytest.raises(RuntimeError):
        with benchmark_cache_scope('preallocate', driver):
            raise RuntimeError('candidate failed')
    assert driver.get_empty_cache_for_benchmark == original


def test_legacy_does_not_allocate_or_require_a_gpu():
    class Driver:
        def get_empty_cache_for_benchmark(self):
            raise AssertionError('Legacy scope must leave the benchmark unchanged')
    with benchmark_cache_scope('legacy', Driver()):
        pass
    with pytest.raises(ValueError):
        with benchmark_cache_scope('unknown'):
            pass
