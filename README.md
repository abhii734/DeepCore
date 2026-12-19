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
  - `tiled_reg` (Stage 1D + Stage 1E): Adaptive dual-tile FP32 emitter with two verified register-blocked paths:
    - **`64×64` CTA / `4×4` register tile (`16×16` threads):** XOR-swizzled + 4-float-padded 2-stage software-pipelined shared double buffering (`tile_a[2][16][68]`, `tile_b[2][16][68]`), `float4` (`LDG.E.128`/`STS.128`/`LDS.128`/`STG.E.128`) transfers with scalar edge/unaligned fallbacks for arbitrary small, irregular, or shallow-`K` matrices.
    - **`128×64` CTA / `8×8` register tile (`8×16` threads + `GROUP_M = 4` CTA L2 swizzling):** Activated for `M >= 512, N >= 256, K >= 256, grid_128x64 >= 32` (`tile_a[2][16][132]`, `tile_b[2][16][68]`), halving shared wavefronts and cutting `1024³` DRAM read traffic by `3.41×` over Stage 1D.
  - `auto` (Candidate B FP32 + frozen FP64 `select_matmul_mode`): Shape/dtype selector across `naive`, `tiled`, and `tiled_reg` (`cublas` remains an explicit reference mode), calibrated on a `32`-shape calibration dataset and frozen (`0e8d0c91...`) prior to untouched holdout validation.
- **Rank-4 `attention` (`Op.ATTENTION`, `d ∈ {32, 64, 128}`, causal & non-causal):**
  - **`precision="fp32"` (default, Stage 1F):** Tiled online-softmax FP32 SIMT kernel with warp-shuffle reductions and static `< 48 KB` SMEM (`0 B` temporary `O(B·H·S²)` score/probability allocations).
  - **Opt-in Ampere+ Tensor Core paths (Stage 1G, `SM 8.0+` per configuration):** Explicit `precision="tf32"` (`mma.sync.aligned.m16n8k8`, preserves FP32 exponent range), `precision="fp16"` (`FP16-in32`: `FP32` I/O quantized to `FP16` in SMEM, `mma.sync.aligned.m16n8k16`, `FP32` accumulation — max finite FP16 is `65,504`, round-to-nearest-even overflows at `~65,520` to `Inf`/`NaN`; smallest normal is `~6.10e-5`, subnormals span `[~5.96e-8, 6.0976e-5]`), and native `DType.FLOAT16` (`FP16-in16`: `FP16` I/O with `FP32` accumulation). Pre-Ampere GPUs retain `FP32` SIMT availability. All frozen configs fit within `<= 42,240 B` static SMEM and run identically across Python CUDA and standalone C++20.

Execution runs through either:
1. **`CudaBackend` ([`src/deepcore/backends/cuda.py`](src/deepcore/backends/cuda.py)):** CuPy buffers, NVRTC `RawModule`, explicit `run_allocated(..., copy_outputs=False)` vs. `run_device()` vs. `run()`.
2. **Standalone C++20 Runner ([`cpp/deepcore_runner.cpp`](cpp/deepcore_runner.cpp), [`src/deepcore/cpp_runner.py`](src/deepcore/cpp_runner.py)):** Loads exported `.dplan` manifests, compiles kernels with NVRTC, allocates the static `MemoryPlan` buffer pool, and runs CUDA-event timing loops via the CUDA Driver API without Python host overhead.

---

## 4. Numerical Correctness Validation

Correctness is enforced via differential testing ([`docs/TESTING.md`](docs/TESTING.md)):
- **NumPy Differential Oracle ([`evaluate.py`](src/deepcore/evaluate.py)):** Every CPU/GPU optimization and backend is checked against unoptimized NumPy execution (`rtol=2e-5, atol=2e-5` for FP32 elementwise/GEMM edge cases, `rtol=1e-4` for large reduction/GEMM chains, `rtol=1e-10, atol=1e-10` for FP64 GEMM).
- **Adversarial & Fuzz Coverage:** Scalar/empty tensors, `K=0` GEMMs, non-square & prime dimensions (`1×1×1`, `17×19×13`, `31×37×41`, `127×65×255`), intentionally misaligned (`+4` byte offset) device slice views, shared intermediates, multi-output graphs, NaN/Inf/signed-zero propagation, pass idempotence, JSON round-trips, random multi-branch DAG fuzzing, and ONNX Runtime equivalence.
- **Verified Suite (`scripts/check.py --cuda`):** `ruff format`, `ruff check`, `ty check`, **`163` CPU+GPU tests** (**`94.30%`** branch coverage), **`66` CUDA hardware tests**, and CPU/CUDA CLI demos all pass.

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
| Standalone C++20 NVRTC runner (`tiled` GEMM + fused) | — | `0.085 ms` (`0.026 ms` w/ `tiled_reg`) | — | `deepcore cpp-run` |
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
| `Stage 1D +2-stage software pipeline` | **`100.90 µs`** | **`2.49` IPC / `0.23` warps stalled** | **`759.81 µs`** | **`2.59` IPC / `0.40` warps stalled** | `-90%` `long_scoreboard`; hits `4×4` MIO & `64×64` DRAM limit |
| `Stage 1E +128×64 8×8 + GROUP_M=4` *(P0 warm)* | **`65.44 µs`** | **`2.69` IPC / `0.14` `long_sb`** (`inst`) | **`470.59 µs`** | **`2.89` IPC / `0.24` `long_sb`** (`inst`) | **`3.41×` less DRAM read (`19.58` MB), `80.1%` L2 hit, `63.0%` FMA** |
| `cuBLAS` reference *(cold / P0 warm)* | `96.54 / 83.62 µs` | `64×64_nn` (`126` reg) | `591.04 / 483.58 µs` | `128×64_nn` (`122` reg) | Higher SM occupancy (`31.2%` vs. `23.4%`) & lower reg/smem limit |

#### Paired Randomized CUDA Graph Replay (`N = 100` trials/shape, FP32, `cublasSgemm_v2` reference, normalized per GEMM over `50`/`20` ops)

From [`benchmarks/results/stage1d-cuda-graph.json`](benchmarks/results/stage1d-cuda-graph.json) (`k_reps = 50` at `256³`/`512³`, `20` at `1024³`):

| Shape (`M×K×N`) | Frozen Stage 1C Med (`95% CI`) | Stage 1D Med (`95% CI`) | `cuBLAS` Med (`95% CI`) | Paired `s1d − frozen` (`s1d` wins) | Paired `s1d − cublas` (`s1d` wins) |
| --- | ---: | ---: | ---: | --- | --- |
| `256×256×256` (`50`-op) | `16.34 µs` `[16.31, 16.34]` | **`12.80 µs`** `[12.78, 12.82]` | `19.38 µs` `[18.79, 20.40]` | **`-3.54 µs`** (`100/100`) | `-6.62 µs` (`100/100`) |
| `512×512×512` (`50`-op) | `97.79 µs` `[97.71, 97.96]` | **`90.02 µs`** `[89.87, 90.08]` | `93.31 µs` `[93.12, 93.68]` | **`-7.86 µs`** (`100/100`) | `-3.13 µs` (`100/100`) |
| `1024×1024×1024` (`20`-op) | `790.04 µs` `[787.92, 791.68]` | `735.62 µs` `[733.84, 736.61]` | **`572.70 µs`** `[570.70, 574.41]` | **`-54.07 µs`** (`100/100`) | **`+162.19 µs`** (`0/100`) |

- **Stage 1E (`Exp 9`) vs. frozen Stage 1D & `cuBLAS` (`N=80` paired CUDA Graph + P0 NCU, [`STAGE1E_EXPERIMENT_LOG.md`](docs/STAGE1E_EXPERIMENT_LOG.md)):** Adding `128×64` CTA / `8×8` register blocking with `GROUP_M = 4` L2 CTA swizzling (`_use_large_fp32_tiled_reg`: `M >= 512, N >= 256, K >= 256, grid_128x64 >= 32`) cut `512³` from `93.05` to `76.14 µs` (`1.222×` vs. Stage 1D, `96.36 µs` `cuBLAS`), `1024³` from `750.71` to `576.84 µs` (`1.301×` vs. Stage 1D, `592.79 µs` `cuBLAS`), and `768×512×1024` from `279.86` to `216.75 µs` (`1.291×`). On the 8-shape unseen validation suite ([`stage1e-exp9-unseen.json`](benchmarks/results/stage1e-exp9-unseen.json)), all `5/5` shapes activating `Exp 9` improved (`1.049×–1.253×`, e.g. `1152³`: `1093.60 -> 872.86 µs`), while the `3/8` inactive `M < 512` shapes executed bit-identical Stage 1D `64×64_4×4` code (`0.996×–1.001×`, including `+0.23 µs [+0.04, +0.57]` thermal measurement offset on `448×256×1024`). Non-graph CUDA-event kernel-only `1024³`: `0.7495 -> 0.5769 ms`.

![RTX 2050 Stage 1E GEMM Optimization and Unseen Validation](docs/images/rtx2050_stage1e_gemm.png)

- **Stage 1D-aware FP32 dispatcher & post-Stage-1E integrated audit (`Candidate B`, [`FP32_DISPATCHER_HOLDOUT.md`](docs/FP32_DISPATCHER_HOLDOUT.md), [`STAGE1E_DISPATCHER_AUDIT.md`](docs/STAGE1E_DISPATCHER_AUDIT.md)):** Replacing stale Phase 1 FP32 rules eliminated **`81.2%`** of empirical-oracle CUDA Graph regret on the Phase B Stage 1D holdout (`+22.05` -> `+4.14 µs` selected, `0/20` `Exp 9` active). A post-Stage-1E audit keeping Candidate B unchanged on a fresh `20`-shape disjoint suite (`benchmarks/results/stage1e-dispatcher-audit.json`) achieved **`18/20` (`90%`)** exact matches and **`+0.25%` (`+1.39 µs`)** CUDA Graph regret (`6/6` exact on `Exp 9` active shapes), while preserving conservative FP64 rules.

### C. Fused & Tensor Core Attention (`Op.ATTENTION`, Stages 1F & 1G)

![RTX 2050 Stage 1F Fused Attention Memory and Speedup](docs/images/rtx2050_stage1f_attention.png)

- **Stage 1F (`FP32 SIMT`, default, [`STAGE1F_PERFORMANCE.md`](docs/STAGE1F_PERFORMANCE.md)):** Eliminates `100%` of `O(B·H·S²)` score/probability device allocations (`0 B` temporary allocation vs. `512 MiB` `S+P` at `B=2, H=8, S=2048`, up to **`33.25×`** lower peak CuPy pool usage at `d=32, S=2048` and **`17.25×`** at `d=64, S=2048`; **`17.5×`** less DRAM traffic in NCU at `d=64, S=1024`), accelerating `d=32` (`1.42×–1.94×` CG) and `d=64` (`1.09×–1.47×` CG; causal up to `2.49×`), while disclosing losses at `d=128` (`0.57×–0.86×` non-causal vs. `cuBLAS` due to `48 KB` SMEM forcing `(32,32)` SIMT tiles).

![RTX 2050 Stage 1G Tensor Core Attention Audit, Holdout, and P0 NCU](docs/images/rtx2050_stage1g_tensor_attention.png)

#### Stage 1G Same-Process Paired CUDA Graph Audit (`B=2, H=8, S=1024`, `N = 50` trials/shape, [`stage1g-audit.json`](benchmarks/results/stage1g-audit.json))

| Head Dim | `Exp 0` (`cuBLAS`) CG (`ev`) | `FP32 SIMT` (1F) CG (`ev`) | `TF32 mma` CG (`vs SIMT / Exp0`) | `FP16-in32 mma` CG (`vs SIMT / Exp0`) | `FP16-in16 mma` CG (`vs SIMT / Exp0`) | Paired Wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d = 32` | `2,979.8 µs` (`3,080.2`) | `2,097.9 µs` (`2,164.1`) | `528.2 µs` (`3.97× / 5.64×`) | **`383.4 µs`** (`5.47× / 7.77×`) | **`377.6 µs`** (`5.56× / 7.89×`) | `50/50` |
| `d = 64` | `3,150.0 µs` (`3,339.2`) | `2,850.4 µs` (`2,913.7`) | `1,133.9 µs` (`2.51× / 2.78×`) | **`601.1 µs`** (`4.74× / 5.24×`) | **`604.6 µs`** (`4.71× / 5.21×`) | `50/50` |
| `d = 128` | `3,915.8 µs` (`4,094.4`) | `6,404.6 µs` (`6,444.5`) | `2,146.4 µs` (`2.98× / 1.82×`) | **`1,197.7 µs`** (`5.35× / 3.27×`) | **`1,169.3 µs`** (`5.48× / 3.35×`) | `50/50` |

- **Why `(64, 16, ovl)` unlocked `d = 128`:** Shrinking `Bc` from `64` to `16` dropped registers from `168` to **`128`** (`0 B` spills) and SMEM to **`21,760 B`** (`FP16`) / **`42,240 B`** (`TF32`), doubling `FP16` GA107 occupancy to `33.3%` (`31.1–31.3%` achieved in P0 NCU), cutting GPC elapsed cycles **`5.52×`** (`11.584M -> 2.100M`) and shared-memory wavefronts **`9.0×`** (`96.58M -> 10.71M`). Across all `8/8` unseen holdout shapes (`S ∈ {313..1289}`, odd `H`, rectangular & causal `751²`, [`stage1g-holdout.json`](benchmarks/results/stage1g-holdout.json)), `TF32` won `1.44×–4.45×` and `FP16-in32`/`FP16-in16` won **`2.25×–5.55×`** over materialized `cuBLAS` (`25/25` paired trials each; `0.985×–1.023×` non-regression on Stage 1F `d=32/64` SIMT).
- **Numerical safety & Python/C++20 parity ([`STAGE1G_AUDIT.md`](docs/STAGE1G_AUDIT.md)):** `FP32 SIMT` stays default (`~1e-7` max error on unit-scale inputs, `5.96e-8` at `S=4096` causal, `0.00` at `[66k, 70k]`). Because `TF32`/`FP16` use 10-bit significands, high-variance logits (`std=50`) flip softmax argmax winners (`34.4–34.5` abs err), and magnitudes `> 65,504` saturate `FP16` to `NaN/Inf` while `TF32` preserves FP32 exponent range (`4.69e-4` rel err). Python CUDA and standalone C++20 `deepcore_runner` emit identical `.cu` source and bitwise-identical outputs (`6/6` audited cases).

---

## 7. Where DeepCore Performs Well, Where It Doesn't, and Why

- **Where it performs well:**
  - **Elementwise fusion & C++20 dispatch:** Fusing elementwise chains cuts intermediate DRAM bandwidth and kernel launches cleanly (`3.66×` on the fused stage in `ncu`).
  - **Small, medium, and large aligned/rectangular FP32 custom GEMMs (`256³`, `512³`, `1024³`, `1152³`, `768×512×1024`):** Stage 1D pipelined `64×64_4×4` (`-6.9%` to `-47.6%` over frozen Phase 1 across 14 unseen shapes) combined with Stage 1E `128×64_8×8 + GROUP_M=4` on large deep-`K` grids (`1.22×–1.30×` over Stage 1D) without compromising non-aligned/prime/misaligned-pointer correctness.
- **Where it does not perform as well (and why):**
  - **Large non-power-of-two/unaligned FP32 grids & SM occupancy limits vs. `cuBLAS`:** While Stage 1E (`128×64_8×8 + GROUP_M=4`) substantially reduced `1024³` DRAM reads (`dram__bytes_read.sum`: `66.71 -> 19.58 Mbyte`, `-70.7%`) and improved L2 reuse (`lts__t_sector_hit_rate.pct`: `52.46% -> 80.12%`), closing the Stage 1D `1024³` warm-cache gap (`576.84` vs. `592.79 µs` CUDA Graph; `470.59` vs. `483.58 µs` NCU), `cuBLAS` still leads on non-power-of-two large primes/squares (`896³`: `432.9` vs. `402.4 µs`, `1280³`: `1172.8` vs. `1127.3 µs`, `1025×513×773`: `336.0` vs. `287.8 µs`), shallow-`K` workloads, and unaligned `(K & 3) || (N & 3)` shapes. Shifting out of DRAM saturation exposes Stage 1E's coupled occupancy ceiling (`159` `launch__registers_per_thread` -> `launch__occupancy_limit_registers = 3` AND `26.624` KB `launch__shared_mem_per_block` -> `launch__occupancy_limit_shared_mem = 3`, capping `sm__maximum_warps_per_active_cycle_pct` at `25%` vs. `33.3%` in `cuBLAS`) alongside `3.00` wavefronts per `smsp__sass_inst_executed_op_shared_ld.sum` (vs. `1.97` in `cuBLAS`). DeepCore's custom GEMMs are **not faster than cuBLAS generally** and do not implement GEMM `WMMA` or split-K; Tensor Core (`mma.sync`) acceleration is exposed explicitly on `Op.ATTENTION` (`precision="tf32"|"fp16"` or `DType.FLOAT16`).
  - **Adaptive dispatcher (`auto`, Candidate B):** Calibrated against an empirical oracle (`min(naive, tiled, tiled_reg)`) on RTX 2050 ([`FP32_DISPATCHER_CALIBRATION.md`](docs/FP32_DISPATCHER_CALIBRATION.md), [`STAGE1E_DISPATCHER_AUDIT.md`](docs/STAGE1E_DISPATCHER_AUDIT.md)); misses remain near small transition boundaries (`22×224×320`: `+0.96 µs`), Python `resolve_matmul_mode` dispatch adds `~0.6–0.9 µs`/op overhead in non-graph CUDA events, and thresholds are not claimed portable to other GPU architectures.
  - **FP64 (`float64`) on consumer Ampere:** Hardware `1:64` DP throughput saturates ALU pipelines near `~0.11 TFLOP/s` (`~2.4 ms` at `512³`); `tiled_reg` stays unvectorized for FP64 and regresses on small/medium grids.
  - **Scope boundaries:** Static shapes, inference-only (no autograd/optimizers), rank-2 matmul, rank-4 C-contiguous FP32/FP16 attention (`d ∈ {32, 64, 128}`), no convolution, single GPU only.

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

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/TESTING.md`](docs/TESTING.md), [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md), [`docs/PHASE1_FROZEN_BASELINE.md`](docs/PHASE1_FROZEN_BASELINE.md), [`docs/PERFORMANCE_REPORT.md`](docs/PERFORMANCE_REPORT.md), [`docs/DISPATCHER_REEVAL_STAGE1D.md`](docs/DISPATCHER_REEVAL_STAGE1D.md), [`docs/FP32_DISPATCHER_CALIBRATION.md`](docs/FP32_DISPATCHER_CALIBRATION.md), [`docs/FP32_DISPATCHER_CANDIDATE_FROZEN.md`](docs/FP32_DISPATCHER_CANDIDATE_FROZEN.md), [`docs/FP32_DISPATCHER_HOLDOUT.md`](docs/FP32_DISPATCHER_HOLDOUT.md), [`docs/STAGE1E_PROFILING.md`](docs/STAGE1E_PROFILING.md), [`docs/STAGE1E_EXPERIMENT_LOG.md`](docs/STAGE1E_EXPERIMENT_LOG.md), [`docs/STAGE1E_DISPATCHER_AUDIT.md`](docs/STAGE1E_DISPATCHER_AUDIT.md), [`docs/STAGE1F_ATTENTION_DESIGN.md`](docs/STAGE1F_ATTENTION_DESIGN.md), [`docs/STAGE1F_EXPERIMENT_LOG.md`](docs/STAGE1F_EXPERIMENT_LOG.md), [`docs/STAGE1F_PROFILING.md`](docs/STAGE1F_PROFILING.md), [`docs/STAGE1F_PERFORMANCE.md`](docs/STAGE1F_PERFORMANCE.md), [`docs/STAGE1G_TENSOR_CORE_ATTENTION.md`](docs/STAGE1G_TENSOR_CORE_ATTENTION.md), and [`docs/STAGE1G_AUDIT.md`](docs/STAGE1G_AUDIT.md).

## License

MIT — see [LICENSE](LICENSE).
