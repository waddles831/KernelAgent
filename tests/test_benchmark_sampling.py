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
