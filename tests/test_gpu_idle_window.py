import pytest

from scripts.wait_for_idle_gpu import GPUState, next_streak, wait_for_idle


QUIET = GPUState(147, 0, ())


@pytest.mark.parametrize('state', [GPUState(147, 1, ()), GPUState(147, 0, (123,)),
                                  GPUState(513, 0, ()), None])
def test_any_busy_or_unknown_sample_resets_streak(state):
    assert next_streak(3, state, 512) == 0


def test_small_idle_driver_allocation_does_not_block():
    assert next_streak(2, QUIET, 512) == 3


def test_requires_four_consecutive_samples_and_resets_after_activity():
    samples = iter([QUIET, QUIET, GPUState(147, 1, ()), QUIET, QUIET, QUIET, QUIET])
    now = [0]
    sleeps = []
    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds
    wait_for_idle(1, 600, read=lambda _: next(samples), clock=lambda: now[0], sleep=sleep)
    assert sleeps == [60] * 6
    assert now[0] == 360


def test_timeout_does_not_accept_partial_quiet_window():
    now = [0]
    def sleep(seconds): now[0] += seconds
    with pytest.raises(TimeoutError):
        wait_for_idle(1, 120, read=lambda _: QUIET, clock=lambda: now[0], sleep=sleep)
    assert now[0] == 120


def test_query_failure_resets_confirmation():
    samples = iter([QUIET, OSError('query failed'), QUIET, QUIET, QUIET, QUIET])
    now = [0]
    def read(_):
        state = next(samples)
        if isinstance(state, Exception): raise state
        return state
    def sleep(seconds): now[0] += seconds
    wait_for_idle(1, 600, read=read, clock=lambda: now[0], sleep=sleep)
    assert now[0] == 300
