# DeepCore

**A correctness-first static neural-network inference compiler with a NumPy differential oracle, NVRTC CUDA kernel generation, profile-guided GEMM optimization, and a standalone C++20 GPU runner.**

[![CPU tests](https://github.com/abhii734/DeepCore/actions/workflows/tests.yml/badge.svg)](https://github.com/abhii734/DeepCore/actions/workflows/tests.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![CUDA NVRTC](https://img.shields.io/badge/CUDA-NVRTC%20%2B%20CuPy-76B900?logo=nvidia&logoColor=white)
![C++20 Runner](https://img.shields.io/badge/C%2B%2B20-CUDA%20Driver%20%2B%20NVRTC-00599C?logo=cplusplus&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

DeepCore lowers static tensor graphs (Python DSL, versioned JSON IR, or ONNX) through verified optimization passes into executable CPU/GPU plans and native CUDA kernels. Rather than wrapping a large framework runtime, every layer—IR validation, algebraic/fusion passes, buffer reuse, CUDA C++ codegen, C++20 driver execution, and GPU kernel profiling—is small enough to audit end-to-end.

---

## 1. The Problem DeepCore Solves

Standard eager tensor execution launches separate kernels and allocates full DRAM buffers between every elementwise operation. On memory-bound workloads, DRAM round-trips dominate compute latency. At the same time, handwritten GPU kernels often fail silently on non-aligned shapes, broadcast edges, unaligned pointers, NaN semantics, or uncalibrated timing harnesses.

DeepCore addresses both problems together:
1. **Eliminates intermediate DRAM round-trips** via single-consumer (private-edge) elementwise fusion and last-use buffer reuse while preserving exact IEEE-754 NaN/signed-zero behavior.
2. **Demonstrates hardware-driven CUDA kernel engineering** with separated kernel-only vs. end-to-end timing, CUDA Graph replay comparisons, and Nsight Compute (`ncu`) counter analysis—without hidden approximations or cherry-picked baselines.

---

## 2. Compiler Architecture & Optimization Passes

![DeepCore Compiler and Execution Architecture](docs/images/architecture.png)

Graphs are represented as topologically ordered typed SSA IR ([`src/deepcore/ir.py`](src/deepcore/ir.py)) enforcing static shapes and dtypes at construction time. Optimization passes ([`src/deepcore/passes.py`](src/deepcore/passes.py)) run in order:

```text
input graph
  -> dead-code elimination (DCE)
  -> bounded constant folding (<= 65,536 elements)
  -> common subexpression elimination (CSE)
  -> dead-code elimination
  -> private-edge elementwise fusion
```

### Key Compiler Invariants
- **Private-edge fusion:** An intermediate fuses into registers **only when its producer is elementwise, has a single consumer, and is not a graph output**. Shared intermediates remain materialized.
- **No unsafe arithmetic rewrites:** Fast-math, algebraic reassociation, and `x + 0 -> x` are intentionally excluded so NaN payloads and signed zeros match the differential oracle.
- **Last-use liveness buffer reuse ([`memory.py`](src/deepcore/memory.py)):** Intermediate buffers join same-`(shape, dtype)` reuse pools only at `death + 1` (`previous.death < next.birth`); graph outputs remain pinned.

---

## 3. CUDA Code Generation & Execution

[`src/deepcore/backends/cuda_codegen.py`](src/deepcore/backends/cuda_codegen.py) generates deterministic CUDA C++ kernels compiled via NVRTC:
- **`FUSED` elementwise regions:** Bounded grid-stride loops with trailing-axis broadcast stride indexing and explicit NaN-preserving ReLU (`isnan(x) ? x : fmaxf(x, 0.0f)`).
- **Reductions (`sum`, `softmax`, `layernorm`):** Warp-shuffle (`__shfl_down_sync`) and block shared-memory reductions.
- **Rank-2 `matmul` (`naive`, `tiled`, `tiled_reg`, `auto`, `cublas`):**
  - `naive`: Reference unblocked kernel (`16×16` blocks).
  - `tiled`: `16×16` shared-memory blocked baseline (`tile_a[16][16]`, `tile_b[16][16]`).
  - `tiled_reg` (Stage 1D): `64×64` output tile (`BM=64, BN=64, BK=16`, `16×16` threads, `4×4` register blocking/thread), XOR-swizzled + 4-float-padded shared tiles, 16-byte-aligned `float4` global/shared transfers (`LDG.E.128`, `STS.128`, `LDS.128`, `STG.E.128`) with scalar fallbacks for misaligned pointers or unaligned shapes, and **2-stage software-pipelined shared double buffering** (`tile_a[2][16][68]`, `tile_b[2][16][68]`).
  - `auto` (frozen `select_matmul_mode` on commit `bfb023b`): Shape/dtype selector across DeepCore's three custom kernels (`cublas` remains an explicit reference mode).

Execution runs through either:
1. **`CudaBackend` ([`src/deepcore/backends/cuda.py`](src/deepcore/backends/cuda.py)):** CuPy buffers, NVRTC `RawModule`, explicit `run_allocated(..., copy_outputs=False)` vs. `run_device()` vs. `run()`.
2. **Standalone C++20 Runner ([`cpp/deepcore_runner.cpp`](cpp/deepcore_runner.cpp), [`src/deepcore/cpp_runner.py`](src/deepcore/cpp_runner.py)):** Loads exported `.dplan` manifests, compiles kernels with NVRTC, allocates the static `MemoryPlan` buffer pool, and runs CUDA-event timing loops via the CUDA Driver API without Python host overhead.

---

## 4. Numerical Correctness Validation

Correctness is enforced via differential testing ([`docs/TESTING.md`](docs/TESTING.md)):
- **NumPy Differential Oracle ([`evaluate.py`](src/deepcore/evaluate.py)):** Every CPU/GPU optimization and backend is checked against unoptimized NumPy execution (`rtol=2e-5, atol=2e-5` for FP32 elementwise/GEMM edge cases, `rtol=1e-4` for large reduction/GEMM chains, `rtol=1e-10, atol=1e-10` for FP64 GEMM).
- **Adversarial & Fuzz Coverage:** Scalar/empty tensors, `K=0` GEMMs, non-square & prime dimensions (`1×1×1`, `17×19×13`, `31×37×41`, `127×65×255`), intentionally misaligned (`+4` byte offset) device slice views, shared intermediates, multi-output graphs, NaN/Inf/signed-zero propagation, pass idempotence, JSON round-trips, random multi-branch DAG fuzzing, and ONNX Runtime equivalence.
- **Verified Suite (`scripts/check.py --cuda`):** `ruff format`, `ruff check`, `ty check`, **`138` CPU+GPU tests** (**`94.03%`** branch coverage), **`45` CUDA hardware tests**, and CPU/CUDA CLI demos all pass.

---

## 5. Benchmarking & Profiling Methodology

DeepCore enforces explicit separation across four measurement layers ([`docs/BENCHMARKING.md`](docs/BENCHMARKING.md)):
1. **Isolated Kernel Time (CUDA Graph Replay / `ncu`):** Batched identical GEMM ops captured inside a non-blocking CUDA stream after GPU boost warmup, replayed inside randomized paired trials with `5000`-resample bootstrap 95% CIs and `nvidia-smi` telemetry; supplemented with Nsight Compute (`ncu --set full`) hardware counters.
2. **Pre-Allocated Kernel Dispatch (`kernel_only`):** CUDA events around `run_allocated(..., copy_outputs=False)`.
3. **Device Execution (`run_device`):** CUDA events including per-call buffer allocation and output `.copy()`, excluding H2D transfer.
4. **End-to-End Host (`run`):** Wall-clock `perf_counter()` including H2D copy, execution, and stream synchronization.

*(Note: CuPy's `cp.matmul` raises `NotImplementedError` under CUDA stream capture in `CuPy 14.2.0`, so CUDA Graph comparisons invoke `cublasSgemm_v2` directly via `cublas64_12.dll` bound to the capture stream ahead of capture.)*

---

## 6. Hardware Results (NVIDIA GeForce RTX 2050)

**Environment:** `NVIDIA GeForce RTX 2050` Laptop GPU (`CC 8.6`, `16` SMs), Driver `581.83` (`CUDA Driver API 13000`, `CUDA Runtime 12090` / `12.9`), `Windows 11`, `CuPy 14.2.0`, `Python 3.14.4`. Detailed logs and counters live in [`docs/PERFORMANCE_REPORT.md`](docs/PERFORMANCE_REPORT.md) and [`docs/PHASE1_FROZEN_BASELINE.md`](docs/PHASE1_FROZEN_BASELINE.md).

### A. MLP Elementwise Fusion & Runtime Overhead (`width=256`, `batch=256`, FP32)

![RTX 2050 MLP Latency and Nsight Compute Breakdown](docs/images/rtx2050_mlp_ncu.png)

| Measurement Scope | Baseline | Optimized / Fused | Speedup | Source |
|---|---:|---:|---:|---|
| End-to-end host wall-clock (`run()`, incl. H2D, 100 repeats) | `0.201 ms` | `0.171 ms` | **1.18×** | [`cuda-mlp.json`](benchmarks/results/cuda-mlp.json) |
| Device CUDA events (`run_device()`, 100 repeats) | `0.111 ms` | `0.082 ms` | **1.35×** | [`cuda-mlp.json`](benchmarks/results/cuda-mlp.json) |
| Standalone C++20 NVRTC runner (`tiled` GEMM + fused) | — | `0.087 ms` (`0.031 ms` w/ `tiled_reg`) | — | `deepcore cpp-run` |
| **Nsight Compute (`ncu`)** elementwise stage only | `24.97 µs` (`4` launches) | `6.82 µs` (`1` launch) | **3.66×** | `scripts/profile_ncu.py` |

Eliminating 3 intermediate DRAM round-trips drops modeled graph-visible activation memory from `1,310,720` to `524,288` bytes; `cupy_add`/`relu`/`mul`/`tanh` were DRAM-bound (`71.7%–72.7%`), while the fused kernel keeps intermediates in registers (`16` regs/thread, `100%` theoretical occupancy).

### B. Custom CUDA GEMM Optimization Progression & Paired CUDA Graph Comparison

![RTX 2050 Custom GEMM Progression](docs/images/rtx2050_stage1d_gemm.png)

#### Nsight Compute Kernel Progression (`512×512×512` & `1024×1024×1024` FP32)

| Kernel Version | `512³` Duration | `512³` Active IPC / `long_scoreboard` | `1024³` Duration | `1024³` Active IPC / `long_scoreboard` | Primary Hardware Finding |
| --- | ---: | --- | ---: | --- | --- |
| Stage 1A `naive` (`16×16`) | `743.74 µs` | `1.15` IPC / — | — | — | Uncached global loads (`97.6%` L1) |
| Stage 1A `16×16 tiled` | `562.14 µs` | `1.25` IPC / `18.7` cyc `mio_throttle` | — | — | `0.5` FMA/LDS saturates shared pipe |
| Stage 1B `tiled_reg` (`4×4`) | `225.34 µs` | `1.44` IPC / `6.2` cyc `mio_throttle` | — | — | `4×` arithmetic reuse (`2.0` FMA/LDS) |
| Stage 1C `+float4 + XOR swizzle` (Frozen `bfb023b`) | `108.93 µs` | `2.16` IPC / `2.68` warps stalled | `809.82 µs` | `2.25` IPC / `3.88` warps stalled | `LDS.128` exposes sync `LDG` (`22,542` stall samp) |
| **Stage 1D `+2-stage software pipeline`** | **`100.90 µs`** | **`2.45` IPC / `0.23` warps stalled** | **`759.81 µs`** | **`2.53` IPC / `0.40` warps stalled** | `-90%` `long_scoreboard`; hits `4×4` MIO (`86.7%`) |
| `cuBLAS` reference (`ampere_sgemm`) | **`96.77 µs`** | `2.41` IPC / `0.40` (`64×64_nn`) | **`589.60 µs`** | `2.92` IPC / `0.10` (`128×64_nn`) | `8×8` reg tile (`2.6×` fewer shared wavefronts) |

#### Paired Randomized CUDA Graph Replay (`N = 100` trials/shape, FP32, `cublasSgemm_v2` reference)

From [`benchmarks/results/stage1d-cuda-graph.json`](benchmarks/results/stage1d-cuda-graph.json):

| Shape (`M×K×N`) | Frozen Stage 1C Med (`95% CI`) | Stage 1D Med (`95% CI`) | `cuBLAS` Med (`95% CI`) | Paired `s1d − frozen` (`s1d` wins) | Paired `s1d − cublas` (`s1d` wins) |
| --- | ---: | ---: | ---: | --- | --- |
| `256×256×256` (`50`-op) | `16.34 µs` `[16.31, 16.34]` | **`12.80 µs`** `[12.78, 12.82]` | `19.38 µs` `[18.79, 20.40]` | **`-3.54 µs`** (`100/100`) | `-6.62 µs` (`100/100`) |
| `512×512×512` (`50`-op) | `97.79 µs` `[97.71, 97.96]` | **`90.02 µs`** `[89.87, 90.08]` | `93.31 µs` `[93.12, 93.68]` | **`-7.86 µs`** (`100/100`) | `-3.13 µs` (`100/100`) |
| `1024×1024×1024` (`20`-op) | `790.04 µs` `[787.92, 791.68]` | `735.62 µs` `[733.84, 736.61]` | **`572.70 µs`** `[570.70, 574.41]` | **`-54.07 µs`** (`100/100`) | **`+162.19 µs`** (`0/100`) |

In an **independent 14-shape validation suite** (`384³`, `768³`, `512×768×384`, `256×768×256`, `67×179×97`, `293×181×311`, `128×16×256`, etc., `60` paired trials/shape, [`stage1d-cuda-graph.json`](benchmarks/results/stage1d-cuda-graph.json)), Stage 1D improved **14/14 unseen shapes** (e.g., `256×768×256` accelerated **`1.909×`**, `68.43 -> 35.85 µs`) with `0.0` numerical drift relative to frozen Stage 1C. A dedicated `512³` controlled follow-up ([`stage1d-512-controlled.json`](benchmarks/results/stage1d-512-controlled.json), `N=200` 3-way randomized CUDA Graph trials + application-replay NCU with `--cache-control none --clock-control none`) reconciles both harnesses under warm L2 steady state: `stage1d` `89.97 µs` (`81.60 µs` NCU / `147.6k` cycles) < `cuBLAS` `93.45 µs` (`83.68 µs` NCU / `151.7k` cycles) < `frozen` `98.45 µs` (`89.12 µs` NCU / `162.9k` cycles), while cold-cache NCU and `1024³` (`572.7 vs 735.6 µs`) stay `cuBLAS`-led. Separate `kernel_only`, `run_device`, and `end_to_end_host` runs are preserved in [`benchmarks/results/stage1d-gemm.json`](benchmarks/results/stage1d-gemm.json) and [`stage1d-gemm-fp64.json`](benchmarks/results/stage1d-gemm-fp64.json).

---

## 7. Where DeepCore Performs Well, Where It Doesn't, and Why

- **Where it performs well:**
  - **Elementwise fusion & C++20 dispatch:** Fusing elementwise chains cuts intermediate DRAM bandwidth and kernel launches cleanly (`3.66×` on the fused stage in `ncu`).
  - **Small/medium FP32 custom GEMMs (`256³`, `512³`, deep-`K` `256×768×256`):** Vectorized `float4` transfers + 2-stage software pipelining yield consistent gains (`-6.9%` to `-47.6%` across tested shapes) over the non-pipelined baseline without sacrificing non-aligned/prime/unaligned-pointer safety.
- **Where it does not perform as well (and why):**
  - **Large matrices vs. `cuBLAS` (`1024×1024` FP32):** **`cuBLAS` beats Stage 1D in `100/100` CUDA Graph trials (`572.7 vs 735.6 µs`) and in Nsight Compute (`589.6 vs 759.8 µs`)**. With global latency hidden, our `4×4` thread tile remains limited by `LDS.128` instruction volume (`86.7%` memory throughput, `13.67M` shared wavefronts vs `5.28M` in `ampere_sgemm_128x64_nn`) and lower L2 reuse (`51.2%` vs `84.7%` L2 hit rate). DeepCore is **not faster than cuBLAS overall**.
  - **Adaptive dispatcher (`auto`, frozen Phase 1):** Selects among DeepCore's three kernels calibrated against an **empirical oracle** (the fastest of `naive`, `tiled`, `tiled_reg`—not a theoretically optimal kernel). It avoids major regressions (`+24.4%` on FP64 if always `tiled_reg`; `+89%` on FP32 holdout if always `tiled`), yet misclassified `3/12` FP32 (`7.7%` aggregate regret) and `4/6` FP64 (`0.85%` regret) shapes on the frozen 18-shape holdout because tile utilization and medium-`K` boundaries vary with alignment ([`docs/PHASE1_FROZEN_BASELINE.md`](docs/PHASE1_FROZEN_BASELINE.md)).
  - **FP64 (`float64`) on consumer Ampere:** Hardware `1:64` DP throughput saturates ALU pipelines near `~0.11 TFLOP/s` (`~2.4 ms` at `512³`); `tiled_reg` stays unvectorized for FP64 and regresses on small/medium grids.
  - **Scope boundaries:** Static shapes, inference-only (no autograd/optimizers), rank-2 matmul, no convolution/attention, single GPU only.

---

## 8. Quick Start & Commands

```bash
# CPU install, demo, and test suite
uv sync
uv run deepcore demo
uv run pytest

# GPU install, CUDA/C++20 runner, and full gate
uv sync --extra gpu
uv run python scripts/check.py --cuda
uv run deepcore cpp-run --width 256 --batch 256 --matmul-mode tiled_reg --warmup 20 --repeat 100

# Separate kernel / run_device / end-to-end GEMM benchmark
uv run deepcore gemm-benchmark --shapes 128x128x128,256x256x256,512x512x512,1024x1024x1024 --output benchmarks/results/stage1d-gemm.json

# Nsight Compute capture
uv run python scripts/profile_ncu.py --width 256 --batch 256 --warmup 1 --repeat 1
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/TESTING.md`](docs/TESTING.md), [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md), [`docs/PHASE1_FROZEN_BASELINE.md`](docs/PHASE1_FROZEN_BASELINE.md), and [`docs/PERFORMANCE_REPORT.md`](docs/PERFORMANCE_REPORT.md).

## License

MIT — see [LICENSE](LICENSE).
