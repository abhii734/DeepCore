# Benchmarking Methodology

DeepCore separates measurement layers strictly so launch overhead, host-to-device staging, allocator overhead, and GPU kernel latency are never mixed into a single headline number.

## 1. Measurement Layers

| Layer | Boundary | Primary Tool |
| --- | --- | --- |
| **Isolated kernel (`ncu`)** | Single kernel launch counters (duration, DRAM throughput/bytes, L2 hit rate, registers, SMEM, occupancy, warp issue). | Nsight Compute (`ncu`) |
| **CUDA Graph replay (CG)** | `k_reps` identical ops captured into a non-blocking CUDA stream after GPU boost warmup, replayed in randomized paired blocks, normalized per op. | `scripts/calibrate_stage1i_splits.py`, `validate_stage1i_holdout.py`, `validate_stage1i5c_holdout.py` |
| **Pre-allocated dispatch (`kernel_only`)** | CUDA events around `run_allocated(..., copy_outputs=False)` (excludes allocation, output copy, H2D). | `deepcore gemm-benchmark` |
| **Device execution (`run_device`)** | CUDA events around `run_device()` (includes per-call allocation and output `.copy()`, excludes H2D). | `deepcore benchmark --backend cuda`, `gemm-benchmark` |
| **End-to-end host (`run`)** | Wall-clock `perf_counter()` around `run()` plus stream synchronization (includes H2D, execution, sync). | `deepcore benchmark`, `gemm-benchmark` |
| **Standalone C++20 (`cpp_cuda_events`)** | CUDA events inside `deepcore_runner` with pre-allocated static pool and zero Python dispatch inside the timed loop. | `deepcore cpp-run`, `run_cpp_plan()` |

*(Note: CuPy's `cp.matmul` raises `NotImplementedError` under CUDA stream capture in `CuPy 14.2.0`, so CUDA Graph cuBLAS baselines invoke `cublasSgemm_v2` / `cublasHgemm` directly via `cublas64_12.dll` bound to the capture stream prior to capture.)*

## 2. Paired Trials & Statistical Reporting

Stage 1D–1I comparisons follow these rules:
- **Warmup & boost:** Execute warmup iterations (and GPU spin-up on laptop GPUs where clocks scale aggressively) before timed capture/replay. Record `nvidia-smi` telemetry (`tel_start` / `tel_end`) when available.
- **Randomized paired blocks:** Shuffle candidate execution order inside every block (typically `40–100` blocks per workload; `k_reps=20` for attention FlashDecoding, `50`/`20` for GEMM) to cancel thermal and clock drift.
- **Bootstrap confidence intervals:** Compute paired median latency differences (`candidate - baseline`) and 95% percentile bootstrap CIs (`5,000` resamples, fixed seed). Classify a result as a **win** (`CI_hi < 0`), **loss** (`CI_lo > 0`), or **tie** (CI spans `0`).
- **Retain every regression:** Speedups `< 1.0×` and ties are preserved in raw JSONs and audit docs without cherry-picking.
- **Disjoint holdouts:** Calibration and holdout datasets are generated and fingerprinted before timing with programmatic overlap checks (`S_k` and complete shape-tuple disjointness). Holdout results are never used to retune frozen policies.

## 3. Nsight Compute Profiling Modes

Two distinct NCU modes appear across DeepCore's reports — do not compare durations across modes:
- **Cold-cache boosted replay** (`--set full --cache-control all --clock-control boost`): used for controlled kernel-architecture comparisons (e.g., Stage 1D/1F cold-cache diagnosis).
- **Cache-preserving / unboosted replay** (`--clock-control none --cache-control none`): used when measuring steady-state DRAM/L2 behavior matching CUDA Graph conditions (e.g., Stage 1E P0 warm, Stage 1I-4, Stage 1I-5C).
- **Spill metric distinction:** Always report NVRTC `local_size_bytes` separately from NCU `launch__local_mem_per_thread`. When NCU reports `n/a`, it is **not** treated as an independent hardware zero-spill proof.

## 4. Standard CLI Commands

```bash
# MLP CPU / CUDA benchmark (end-to-end host + CUDA events on GPU)
uv run deepcore benchmark --backend numpy --width 64 --batch 256 --warmup 20 --repeat 100 --output benchmarks/results/numpy-mlp.json
uv run deepcore benchmark --backend cuda --width 256 --batch 256 --warmup 20 --repeat 100 --output benchmarks/results/cuda-mlp.json

# GEMM benchmark (naive, tiled, tiled_reg, auto, cublas)
uv run deepcore gemm-benchmark --shapes 128x128x128,256x256x256,512x512x512,1024x1024x1024 --warmup 10 --repeat 30

# Standalone C++20 runner timing
uv run deepcore cpp-run --width 256 --batch 256 --matmul-mode tiled_reg --warmup 20 --repeat 100

# Nsight Compute helper (requires ncu installed)
uv run python scripts/profile_ncu.py --width 256 --batch 256 --warmup 1 --repeat 1
```

## 5. Evidence Ladder & Artifact Index

1. **Correctness:** Differential pass against unoptimized NumPy / FP64 reference.
2. **End-to-end wall clock:** Synchronized CLI A/B timing.
3. **Kernel / CUDA Graph timing:** Paired events with bootstrap CIs.
4. **Hardware counters:** Nsight Compute captures (raw `.csv` / `.json`).
5. **Generality:** Disjoint holdout suites; note that all GPU evidence in v0.1.0 is scoped to **`NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs)**.

See [`RESULTS_INDEX.md`](RESULTS_INDEX.md) for every Stage 1A–1I report, raw artifact path, and reproduction script.
