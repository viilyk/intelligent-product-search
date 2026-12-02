import numpy as np
import pytest

from intelligent_product_search.benchmarking import latency


@pytest.mark.parametrize("warmup", [0, 5])
def test_latency_preserves_input_order_after_shuffled_execution(monkeypatch, warmup):
    inputs = [1, 2, 3]
    calls = []
    tick = 0

    def operation(item):
        nonlocal tick
        calls.append(item)
        tick += item * 1_000_000 + len(calls)

    monkeypatch.setattr(latency, "perf_counter_ns", lambda: tick)
    result = latency.measure_latency(operation, inputs, n_warmup=warmup, n_passes=2, seed=7)

    assert result.shape == (2, 3)
    assert result.dtype == np.float64
    assert len(calls) == warmup + 6
    measured = calls[warmup:]
    assert measured != inputs * 2
    for pass_idx, execution_order in enumerate((measured[:3], measured[3:])):
        assert sorted(execution_order) == inputs
        expected = [
            item + (warmup + 3 * pass_idx + execution_order.index(item) + 1) / 1_000_000
            for item in inputs
        ]
        np.testing.assert_allclose(result[pass_idx], expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "inputs,options,message",
    [
        ([], {}, "inputs must not be empty"),
        ([1], {"n_warmup": -1}, "n_warmup"),
        ([1], {"n_warmup": True}, "n_warmup"),
        ([1], {"n_passes": 0}, "n_passes"),
        ([1], {"n_passes": 1.5}, "n_passes"),
        ([1], {"n_passes": True}, "n_passes"),
    ],
)
def test_latency_rejects_invalid_inputs_before_running(inputs, options, message):
    with pytest.raises(ValueError, match=message):
        latency.measure_latency(lambda _: pytest.fail("operation ran"), inputs, **options)


def test_latency_summary_uses_all_observations_and_accepts_zero():
    stats = latency.summarize_latency(np.array([[0, 2], [4, 10]], dtype=np.float64))
    assert stats == pytest.approx(
        {"n_measurements": 4, "mean_ms": 4, "p50_ms": 3, "p95_ms": 9.1, "min_ms": 0, "max_ms": 10}
    )


@pytest.mark.parametrize("values", [[], [-1], [float("inf")], [float("nan")]])
def test_latency_summary_rejects_invalid_samples(values):
    with pytest.raises(ValueError):
        latency.summarize_latency(np.array(values))
