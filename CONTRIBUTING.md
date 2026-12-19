# Contributing to DeepCore

## Development Loop

```bash
uv sync
uv run python scripts/check.py
```

Write a failing test demonstrating the required behavior, implement the smallest change, then run all quality gates:

```bash
uv run ruff format --check
uv run ruff check
uv run ty check
uv run pytest
```

For CUDA and C++20 work (see [`docs/INSTALL.md`](docs/INSTALL.md) for toolchain prerequisites):

```bash
uv sync --extra gpu
uv run python scripts/check.py --cuda
```

## Adding an Operator

An operator is not complete when its Python evaluation works. Update all applicable layers:

1. `Op` and static type/shape inference (`src/deepcore/ir.py`).
2. `GraphBuilder` and validation (`src/deepcore/builder.py`).
3. NumPy reference and planned execution (`src/deepcore/evaluate.py`, `src/deepcore/backends/numpy.py`).
4. Serialization round-trips.
5. Fusion eligibility and CUDA code generation, or an explicit non-fused fallback.
6. Registry / dispatch rules and C++20 `.dplan` execution if supported.
7. Unit, edge-case, adversarial, and differential tests.
8. Architecture, limitations, and index documentation (using relative links only — no local `file:///` paths).

## Optimization Rules

- Preserve every graph output and explicit precision contract.
- Materialize shared intermediates.
- Bound constant-folding work.
- Never overlap live buffer or workspace allocations.
- Compare against the unoptimized graph / FP64 reference on the same inputs.
- Keep transformations deterministic and idempotent.

## Benchmarks

Commit methodology and raw result JSON/CSV, not cherry-picked summaries. Record hardware, software, shapes, dtype, warmup, repeats, synchronization, and confidence intervals. A regression or a result below `1.0×` is valid data; do not delete it.

See [`docs/TESTING.md`](docs/TESTING.md), [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md), and [`docs/RESULTS_INDEX.md`](docs/RESULTS_INDEX.md).
