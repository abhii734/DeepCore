# Testing and TDD contract

## Red, green, refactor

1. **Red:** add a focused test that fails because the behavior is absent or wrong.
2. **Green:** implement the smallest correct change.
3. **Refactor:** remove duplication only while the complete suite remains green.
4. **Verify:** run formatting, lint, static types, and the full test suite.

```bash
uv run ruff format
uv run ruff check
uv run ty check
uv run pytest
```

Do not mark work verified from inspection alone. Record actual command output, including skips and failures.

## Test layers

| Layer | Examples | Primary files |
|---|---|---|
| IR invariants | Duplicate IDs, forward references, bad types, invalid axes | `tests/test_ir.py` |
| Numerical execution | Broadcasting, scalars, matmul, reductions, empty tensors | `tests/test_numpy_backend.py` |
| Pass correctness | DCE, folding budget, shared values, visible outputs, idempotence | `tests/test_passes.py` |
| Memory safety | Reuse after last use, non-overlap, pinned outputs | `tests/test_memory.py` |
| CUDA generation | Determinism, grid stride, broadcast indexing, NaN guard | `tests/test_cuda_codegen.py` |
| CUDA execution | CPU/GPU differential results on real hardware | `tests/test_cuda_backend.py` |
| Measurement | Warmup, repeat counts, synchronization, JSON output | `tests/test_benchmark.py` |
| User workflow | Demo correctness, source export, result JSON | `tests/test_cli.py` |

## Differential oracle

For a graph `G`, static inputs `x`, and optimization pipeline `P`:

```text
NumPyBackend(P(G)).run(x) ~= NumPyBackend(G).run(x)
CudaBackend(P(G)).run(x)  ~= NumPyBackend(G).run(x)
```

The CPU comparison should normally be exact or near machine precision because the operation order is preserved. GPU transcendental functions and reduction libraries require explicit tolerances. Tests must not hide a mismatch by increasing tolerance without investigation.

## Required adversarial cases for new transformations

- scalar input and scalar output;
- zero-sized dimensions;
- singleton leading/trailing broadcast dimensions;
- a shared intermediate;
- an intermediate that is also a graph output;
- multiple graph outputs;
- NaN, infinity, and signed zero where relevant;
- an optimization applied twice;
- serialization before and after optimization;
- values with identical shapes but overlapping lifetimes.

## Coverage policy

CPU CI enforces at least 90% branch coverage for measured modules. `backends/cuda.py` is excluded from CPU coverage because importing or initializing it requires optional CUDA hardware. Its tests remain in the repository under the `cuda` marker and are expected to run on a CUDA machine:

```bash
uv sync --extra gpu
uv run pytest -m cuda --no-cov
```

A skip caused by missing CUDA is an environment result, not proof of GPU correctness. GPU verification reports should include device, driver, CuPy, and CUDA runtime details.

## CI

GitHub Actions runs Python 3.11 and 3.13 on Ubuntu with:

1. `uv sync`
2. `uv run ruff format --check`
3. `uv run ruff check`
4. `uv run ty check`
5. `uv run pytest`

A red check blocks merging. Do not bypass hooks or lower coverage to conceal untested implementation.
