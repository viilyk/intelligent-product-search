from collections.abc import Callable, Sequence
from numbers import Integral
from time import perf_counter_ns
from typing import TypeVar

import numpy as np


T = TypeVar("T")

def measure_latency(
    operation: Callable[[T], object],
    inputs: Sequence[T],
    n_warmup: int = 10,
    n_passes: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Measure sequential operation latency in milliseconds."""

    n_inputs = len(inputs)

    if n_inputs == 0:
        raise ValueError("Benchmark inputs must not be empty.")

    if (
        isinstance(n_warmup, bool)
        or not isinstance(n_warmup, Integral)
        or n_warmup < 0
    ):
        raise ValueError(
            "n_warmup must be a non-negative integer."
        )

    if (
        isinstance(n_passes, bool)
        or not isinstance(n_passes, Integral)
        or n_passes <= 0
    ):
        raise ValueError(
            "n_passes must be a positive integer."
        )

    rng = np.random.default_rng(seed)

    for idx in rng.choice(
        n_inputs,
        size=n_warmup,
        replace=n_warmup > n_inputs,
    ):
        operation(inputs[idx])

    latencies = np.empty(
        (n_passes, n_inputs),
        dtype=np.float64,
    )

    for pass_idx in range(n_passes):
        for input_idx in rng.permutation(n_inputs):
            item = inputs[input_idx]

            start = perf_counter_ns()
            result = operation(item)
            elapsed = perf_counter_ns() - start

            latencies[pass_idx, input_idx] = (
                elapsed / 1_000_000
            )

            del result

    return latencies


def summarize_latency(
    latencies: np.ndarray,
) -> dict[str, int | float]:

    if latencies.size == 0:
        raise ValueError("Latency measurements are empty.")

    if (
        not np.all(np.isfinite(latencies))
        or np.any(latencies < 0)
    ):
        raise ValueError("Invalid latency measurements.")

    return {
        "n_measurements": int(latencies.size),
        "mean_ms": float(np.mean(latencies)),
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "min_ms": float(np.min(latencies)),
        "max_ms": float(np.max(latencies)),
    }