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

Latest full hardware verification (release commit `b061d5d` / `v0.1.0`, `NVIDIA GeForce RTX 2050`, Windows 11, Python `3.14.4`):
- `ruff format` / `ruff check` / `ty check`: pass (`84` files)
- **Complete Python test run (`uv run pytest`):** **`196` total tests passed** (includes all `@pytest.mark.cuda` tests when CUDA/CuPy is installed), **`92.33%` measured Python branch coverage** (gate: `90%`).
- **Separately repeated CUDA subset (`uv run pytest -m cuda --no-cov`):** **`79` CUDA-marked tests passed** — this is a **subset of the `196` total tests rerun independently**, not `79` additional unique tests.
- `deepcore demo` & `deepcore demo --backend cuda`: `max_abs_error=0`, `correct=yes`

*(Subsequent CI commit `547b8a8` adjusted only `.github/workflows/tests.yml` for CPU-only `ty check`.)*

## 3. Differential Oracles & Coverage Scope

- **CPU & general CUDA:** Compare against unoptimized `NumPyBackend` / `evaluate_graph` (`rtol=2e-5, atol=2e-5` elementwise/GEMM edge cases; `1e-4` large chains; `1e-10` FP64 GEMM).
- **Attention & split-K FlashDecoding:** Compare against FP64 NumPy scaled dot-product attention (`2e-4` FP32 SIMT, `1e-3` TF32 / FP16-in32, `3e-3` FP16-in16). Never widen tolerances to hide a mismatch.
- **What `92.33%` branch coverage measures — and what it excludes:**
  - `pytest` enforces `--cov-fail-under=90` with branch coverage enabled across **measured Python modules only**.
  - `src/deepcore/backends/cuda.py` is explicitly omitted (`[tool.coverage.run].omit`) because importing/running it requires CUDA hardware.
  - The separate `pytest -m cuda --no-cov` rerun disables coverage collection.
  - **`cpp/deepcore_runner.cpp` and generated CUDA kernels have no code-coverage measurement** (their behavior is checked via differential tests, parity tests, and executable-level negative tests).

## 4. Local GPU/C++ Verification vs. Automated CPU-Only CI

GitHub Actions (`.github/workflows/tests.yml`) runs **CPU-only** checks on Ubuntu for Python `3.11` and `3.13` (no `gpu` extra / no `cupy`):
1. `uv sync`
2. `uv run ruff format --check`
3. `uv run ruff check`
4. `uv run ty check --ignore import-not-found` *(ignores optional `cupy` absent in CPU-only CI; local GPU checks run strict `ty check`)*
5. `uv run pytest` *(runs CPU tests and skips `@pytest.mark.cuda` tests cleanly when `cupy` is absent)*

Automated CI does **not** run on Windows, Python `3.12`/`3.14`, live CUDA hardware, or C++20 compilation; those paths are verified locally on the RTX 2050 machine via `uv run python scripts/check.py --cuda`.
