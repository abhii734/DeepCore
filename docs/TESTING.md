# Testing and Verification Contract

## 1. Development Loop

1. Write a failing test demonstrating the required behavior.
2. Implement the smallest correct change.
3. Refactor only while all tests stay green.
4. Run formatting, linting, static type checks, and the relevant test suite.

```bash
# Full local check gate (CPU only)
uv run python scripts/check.py

# Full local check gate (CPU + CUDA + C++20 + both demos)
uv run python scripts/check.py --cuda
```

*(Note: `scripts/check.py` runs `ruff format` in-place locally. CI uses `ruff format --check`.)*

## 2. Test Suite Map (13 Files)

| File | Coverage |
| --- | --- |
| `tests/test_ir.py` | SSA invariants, duplicate IDs, forward references, shapes/dtypes, JSON round-trips. |
| `tests/test_numpy_backend.py` | Broadcasting, scalars, matmul, reductions, empty tensors, planned NumPy execution. |
| `tests/test_passes.py` | DCE, bounded constant folding, CSE, private-edge fusion, shared intermediates, idempotence. |
| `tests/test_memory.py` | Live intervals, `death < birth` reuse, pinned outputs, workspace sizing & overlap guards. |
| `tests/test_adversarial.py` | Random multi-branch DAG fuzzing, NaN/Inf/signed-zero, extreme shapes, edge cases. |
| `tests/test_onnx_import.py` | Static-shape ONNX import and differential comparison against ONNX Runtime. |
| `tests/test_cuda_codegen.py` | Codegen determinism, grid-stride loops, broadcast indexing, NaN-safe ReLU, GEMM/attention emitters. |
| `tests/test_cuda_backend.py` | Live CUDA execution vs NumPy oracle (`FUSED`, reductions, GEMM, Stage 1F/1G attention, misaligned `+4` B slices). |
| `tests/test_attention_dispatch.py` | Stage 1F/1G/1H registry invariants, frozen source hashes, precision/device gating, dynamic-SMEM exclusion. |
| `tests/test_decode_splitk.py` | Stage 1I split-K registry, workspace alignment/overflow, FP64 correctness, FP16 `65,520` overflow, `bh=1` 32/64 splits, `vec_h4_4k_sw8_w4` alignment offsets `0/1/2/3/4`, `SPLITK_PROD_FALLBACK`, Python/C++20 parity, and executable-level `.dplan` negative tests. |
| `tests/test_cpp_runner.py` | `.dplan` export, standalone C++20 compilation/execution, Python/C++ parity, malformed metadata rejection. |
| `tests/test_benchmark.py` | Warmup, repeat counts, synchronization, stats, JSON serialization. |
| `tests/test_cli.py` | CLI subcommands (`demo`, `benchmark`, `gemm-benchmark`, `cuda-source`, `cpp-run`, `--version`). |

Latest full hardware verification (commit `24b856a`, `NVIDIA GeForce RTX 2050`, Windows 11, Python `3.14.4`):
- `ruff format` / `ruff check` / `ty check`: pass
- `pytest`: **`195 passed`**, **`92.32%` branch coverage** (gate: `90%`)
- `pytest -m cuda --no-cov`: **`79 passed`**
- `deepcore demo` & `deepcore demo --backend cuda`: `max_abs_error=0`, `correct=yes`

*(Commit `028666a` subsequently updated only `scripts/exp_stage1i5_decode.py` for lint/type hygiene and was verified with `ruff check`, `ty check`, and `--help`.)*

## 3. Differential Oracles & Coverage Policy

- **CPU & general CUDA:** Compare against unoptimized `NumPyBackend` / `evaluate_graph` (`rtol=2e-5, atol=2e-5` elementwise/GEMM edge cases; `1e-4` large chains; `1e-10` FP64 GEMM).
- **Attention & split-K FlashDecoding:** Compare against FP64 NumPy scaled dot-product attention (`2e-4` FP32 SIMT, `1e-3` TF32 / FP16-in32, `3e-3` FP16-in16). Never widen tolerances to hide a mismatch.
- **Branch coverage:** `pytest` enforces `--cov-fail-under=90` with branch coverage enabled. `src/deepcore/backends/cuda.py` is excluded from CPU-only coverage because importing/running it requires CUDA hardware; its tests carry `@pytest.mark.cuda` and run via `uv run pytest -m cuda --no-cov`.

## 4. CI Matrix

GitHub Actions (`.github/workflows/tests.yml`) runs on Ubuntu CPU for Python `3.11` and `3.13`:
1. `uv sync`
2. `uv run ruff format --check`
3. `uv run ruff check`
4. `uv run ty check`
5. `uv run pytest`

Note: Windows, Python `3.12`/`3.14`, live CUDA tests, and C++20 compilation are verified locally on GPU hardware rather than in GitHub Actions CPU CI.
