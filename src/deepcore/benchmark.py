"""Synchronized, raw-sample-preserving latency measurements."""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class TimingStats:
    samples_ms: tuple[float, ...]
    warmup: int

    def __post_init__(self) -> None:
        if not self.samples_ms:
            raise ValueError("At least one timing sample is required")

    @property
    def median_ms(self) -> float:
        return statistics.median(self.samples_ms)

    @property
    def mean_ms(self) -> float:
        return statistics.fmean(self.samples_ms)

    @property
    def stdev_ms(self) -> float:
        return statistics.stdev(self.samples_ms) if len(self.samples_ms) > 1 else 0.0

    @property
    def min_ms(self) -> float:
        return min(self.samples_ms)

    @property
    def max_ms(self) -> float:
        return max(self.samples_ms)

    @property
    def p95_ms(self) -> float:
        ordered = sorted(self.samples_ms)
        position = 0.95 * (len(ordered) - 1)
        lower = math.floor(position)
        fraction = position - lower
        if lower == len(ordered) - 1:
            return ordered[-1]
        return ordered[lower] + fraction * (ordered[lower + 1] - ordered[lower])

    def to_dict(self) -> dict[str, Any]:
        return {
            "warmup": self.warmup,
            "repeats": len(self.samples_ms),
            "median_ms": self.median_ms,
            "mean_ms": self.mean_ms,
            "stdev_ms": self.stdev_ms,
            "p95_ms": self.p95_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
            "samples_ms": list(self.samples_ms),
        }


@dataclass(frozen=True, slots=True)
class BenchmarkComparison:
    baseline: TimingStats
    optimized: TimingStats

    @property
    def speedup(self) -> float | None:
        if self.optimized.median_ms == 0:
            return None
        return self.baseline.median_ms / self.optimized.median_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline.to_dict(),
            "optimized": self.optimized.to_dict(),
            "speedup": self.speedup,
        }


def _validate_counts(warmup: int, repeats: int) -> None:
    if warmup < 0:
        raise ValueError("warmup cannot be negative")
    if repeats <= 0:
        raise ValueError("repeats must be positive")


def _time_call(
    call: Callable[[], Any],
    sync: Callable[[], None],
    timer: Callable[[Callable[[], Any]], float] | None,
) -> float:
    if timer is not None:
        return float(timer(call))
    started = time.perf_counter()
    call()
    sync()
    return (time.perf_counter() - started) * 1_000


def measure(
    call: Callable[[], Any],
    *,
    warmup: int = 10,
    repeats: int = 50,
    synchronize: Callable[[], None] | None = None,
    timer: Callable[[Callable[[], Any]], float] | None = None,
) -> TimingStats:
    """Measure one callable, synchronizing asynchronous work inside the timed region."""

    _validate_counts(warmup, repeats)
    sync = synchronize or (lambda: None)
    for _ in range(warmup):
        call()
        sync()
    samples: list[float] = [_time_call(call, sync, timer) for _ in range(repeats)]
    return TimingStats(tuple(samples), warmup)


def benchmark_pair(
    baseline: Callable[[], Any],
    optimized: Callable[[], Any],
    *,
    warmup: int = 10,
    repeats: int = 50,
    synchronize: Callable[[], None] | None = None,
    timer: Callable[[Callable[[], Any]], float] | None = None,
) -> BenchmarkComparison:
    """Measure two callables with interleaved samples and alternating order."""

    _validate_counts(warmup, repeats)
    sync = synchronize or (lambda: None)
    for _ in range(warmup):
        baseline()
        sync()
        optimized()
        sync()

    baseline_samples: list[float] = []
    optimized_samples: list[float] = []
    for index in range(repeats):
        calls = ((baseline, baseline_samples), (optimized, optimized_samples))
        if index % 2:
            calls = tuple(reversed(calls))
        for call, samples in calls:
            samples.append(_time_call(call, sync, timer))
    return BenchmarkComparison(
        TimingStats(tuple(baseline_samples), warmup),
        TimingStats(tuple(optimized_samples), warmup),
    )
