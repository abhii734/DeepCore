from __future__ import annotations

import json

import pytest

from deepcore.benchmark import benchmark_pair, measure


def test_measure_runs_warmup_and_requested_samples():
    calls = []
    result = measure(lambda: calls.append(1), warmup=2, repeats=5)
    assert len(calls) == 7
    assert len(result.samples_ms) == 5
    assert result.median_ms >= 0
    assert result.p95_ms >= result.min_ms


def test_measure_invokes_synchronization_hook():
    events = []
    measure(
        lambda: events.append("run"), warmup=1, repeats=2, synchronize=lambda: events.append("sync")
    )
    assert events == ["run", "sync", "run", "sync", "run", "sync"]


@pytest.mark.parametrize(("warmup", "repeats"), [(-1, 1), (0, 0), (0, -2)])
def test_measure_rejects_invalid_sample_counts(warmup, repeats):
    with pytest.raises(ValueError):
        measure(lambda: None, warmup=warmup, repeats=repeats)


def test_pair_comparison_is_json_serializable():
    result = benchmark_pair(lambda: sum(range(10)), lambda: sum(range(5)), warmup=1, repeats=3)
    payload = result.to_dict()
    assert payload["baseline"]["samples_ms"]
    assert payload["optimized"]["samples_ms"]
    assert payload["speedup"] is None or payload["speedup"] > 0
    json.dumps(payload, allow_nan=False)


def test_measure_and_pair_accept_custom_timer():
    calls = []
    stats = measure(
        lambda: calls.append("run"),
        warmup=1,
        repeats=3,
        synchronize=lambda: calls.append("sync"),
        timer=lambda fn: (fn(), 1.25)[1],
    )
    assert stats.samples_ms == (1.25, 1.25, 1.25)
    assert calls == ["run", "sync", "run", "run", "run"]

    pair = benchmark_pair(
        lambda: "base",
        lambda: "opt",
        warmup=1,
        repeats=2,
        timer=lambda fn: 2.0 if fn() == "base" else 1.0,
    )
    assert pair.baseline.median_ms == 2.0
    assert pair.optimized.median_ms == 1.0
    assert pair.speedup == 2.0
