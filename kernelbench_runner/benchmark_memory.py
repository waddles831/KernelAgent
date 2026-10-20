"""Cache allocation policy for an isolated, single-threaded evaluator."""
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def benchmark_cache_scope(policy, driver=None):
    """Keep Triton's flush buffer outside freed multi-GiB output segments.

    Legacy mode does not touch the driver. The opt-in policy allocates one
    normal Triton flush buffer before any timing warmup, then reuses it for
    both functions and all repeats. Triton's timing and flushing code stays
    unchanged. This scope must only run in an isolated evaluator process.
    """
    if policy == 'legacy':
        yield
        return
    if policy != 'preallocate':
        raise ValueError(f'Unknown benchmark cache policy: {policy}')
    if driver is None:
        from triton import runtime
        driver = runtime.driver.active
    cache = driver.get_empty_cache_for_benchmark()
    with patch.object(driver, 'get_empty_cache_for_benchmark', return_value=cache):
        yield
