# Contributing to DeepCore

## Development loop

```bash
uv sync
uv run pytest
```

Write a failing test that demonstrates the required behavior, implement the smallest change, then run all quality gates:

```bash
uv run ruff format
uv run ruff check
uv run ty check
uv run pytest
```

For CUDA work, install the CuPy build that matches the machine's CUDA driver and run the hardware-marked tests:

```bash
uv sync --extra gpu
uv run pytest -m cuda --no-cov
uv run deepcore demo --backend cuda
```

## Adding an operator

An operator is not complete when its Python evaluation works. Update all applicable layers:

1. `Op` and static type/shape inference.
2. `GraphBuilder` and validation.
3. NumPy reference and planned execution.
4. Serialization round trips.
5. Fusion eligibility and CUDA code generation, or an explicit non-fused fallback.
6. CUDA execution if supported.
7. Unit, edge-case, and differential tests.
8. Architecture and limitations documentation.

## Optimization rules

- Preserve every graph output.
- Materialize shared intermediates.
- Bound constant-folding work.
- Never overlap live allocations.
- Compare against the unoptimized graph on the same inputs.
- Keep transformations deterministic and idempotent.

## Benchmarks

Commit methodology and raw result JSON, not cherry-picked summaries. Record hardware, software, shapes, dtype, warmup, repeats, and synchronization. A regression or a result below 1.0× is valid data; do not delete it.

See `docs/TESTING.md` and `docs/BENCHMARKING.md` for the project contract.
