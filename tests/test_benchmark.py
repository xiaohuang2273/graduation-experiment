import pytest

from exp_sim.benchmark import _percentile, _summarize


def test_latency_summary_uses_interpolated_p95() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert _percentile(values, 0.95) == pytest.approx(4.8)
    summary = _summarize(values)
    assert summary.mean_ms == 3.0
    assert summary.median_ms == 3.0
