# Phase 1 Frozen Baseline (Dispatcher + Stage 1C GEMM)

This document preserves the frozen Phase 1 implementation, hardware metadata, Nsight Compute (`ncu`) baseline, CUDA Graph validation, 18-shape holdout results, and test results prior to Stage 1D kernel optimization.

## 1. Frozen Code & Environment Identity

- **Phase 1 Freeze Commit (`main`):** `bfb023b54347d36adb6a7bfb75b62674dfccaaee9ab3c0ee8fc40317555f8405` (`bfb023b`)
- **Phase 1 Dispatcher Code Commit:** `228043777dfa80b7fcf42ea29e84a15a673d55ab54cd191bb0460dc9c312ee66` (`2280437`, same `cuda_codegen.py` blob SHA-256 as `bfb023b`; note `phase-1-dispatcher-frozen` is not present as a git tag ref in this clone)
- **Frozen `src/deepcore/backends/cuda_codegen.py` SHA-256:** `4274293f115e68779aeffc82aee0b90b372ff4da8618136166e6e1f4e6628a16`
- **Hardware:** `NVIDIA GeForce RTX 2050` (Compute Capability `8.6`, `16` SMs)
- **Software Stack:** Windows 11 (`10.0.26300`), Driver `581.83` (`CUDA Driver API 13000`, `CUDA Runtime 12090` / `12.9`), `Python 3.14.4`, `CuPy 14.2.0`, `NumPy 2.5.5`

## 2. Frozen Dispatch Rules (`select_matmul_mode`)

With `blk64 = ceil(M / 64) * ceil(N / 64)`:

- **Empty / zero-K (all dtypes):** `naive` if `k == 0 or m == 0 or n == 0`
- **FP32 (`float32`):**
  1. `naive` if `k <= 16 or min(m, n) < 16 or m * k * n <= 32**3`
  2. `tiled_reg` if `min(m, n) > 32 and (blk64 >= 9 or (blk64 >= 4 and k >= 192))`
  3. `tiled` otherwise
- **FP64 (`float64`):**
  1. `naive` if `k <= 16 or min(m, n) < 16`
  2. `tiled_reg` if `blk64 >= 64 and min(m, n) > 32 and k >= 512`
  3. `tiled` otherwise

## 3. Terminology Note: Empirical Oracle

In all dispatcher evaluations, **"oracle"** denotes the **empirical oracle**: the fastest of the three measured custom DeepCore implementations (`naive`, `tiled`, `tiled_reg`) on that shape, not a theoretically optimal hardware kernel. In paired-block bootstrapping, complete `(naive, tiled, tiled_reg, auto)` blocks are resampled and the empirical oracle `min(med(naive), med(tiled), med(tiled_reg))` is recomputed inside every bootstrap replicate.

## 4. Verification Results at Freeze

Command: `uv run --no-sync python scripts/check.py --cuda`

- `ruff format` / `ruff check`: passed
- `ty check`: passed
- `pytest`: **138 passed** (`94.02%` total branch coverage, `>= 90%` threshold met)
- `pytest -m cuda --no-cov`: **45 passed** (`93` deselected)
- `deepcore demo` & `deepcore demo --backend cuda`: passed (`max_abs_error=0`, `correct=yes`)

## 5. Preserved Nsight Compute (`512×512×512` FP32) Baseline

Captured via `ncu.exe --set full --target-processes all` on `NVIDIA GeForce RTX 2050` (CC `8.6`):

| Metric | `16×16 tiled` | `tiled_reg` Stage 1B | `tiled_reg` Stage 1C-A (`+2` pad) | `tiled_reg` Stage 1C-C (`float4`) | `cuBLAS` (`ampere_sgemm_64x64_nn`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Duration (`µs`) | `562.14` | `225.34` | `224.93` | **`109.06`** | **`97.70`** |
| Shared Store Bank Conflicts | `0` | `65,536` (`33.3%` excess) | `0` | `0` | — |
| Executed Instructions | `16,285,696` | `7,536,640` | `7,536,640` | `5,332,480` | `5,280,128` |
| Executed IPC Active | `1.25` | `1.44` | `1.46` | `2.15` | `2.42` |
| Warp Cycles / Issued Inst | `37.07` | `16.25` | `16.21` | `11.64` | `5.05` |
| L1/TEX Throughput (`%`) | `96.87` | `90.74` | `91.69` | `77.73` | `53.83` |
| DRAM Throughput (`%`) | `33.26` | `18.43` | `18.50` | `33.39` | `51.46` |
| L2 Hit Rate (`%`) | `63.11` | `79.23` | — | `80.17` | `83.84` |
| Registers / Thread | `38` | `40` | `40` | `55` | `126` |
| Static Shared Mem / Block | `2.05 KB` | `8.32 KB` | `8.38 KB` | `8.70 KB` | `8.45 KB` |
| Achieved Occupancy (`%`) | `96.64` | `48.99` | `49.45` | `52.48` | `25.61` |

## 6. Preserved CUDA Graph Replay Comparison (`DeepCore tiled_reg` vs `cublasSgemm_v2`)

Saved raw samples in [`benchmarks/results/phase1-cuda-graph.json`](../benchmarks/results/phase1-cuda-graph.json) (`100` randomized paired trials/shape, `50` ops/graph for `256³` & `512³`, `20` ops/graph for `1024³`):

| Shape | `tiled_reg` med (`95% CI`) | `cuBLAS` med (`95% CI`) | `delta (reg − cublas)` (`95% CI`) | `p10` / `p90` (`reg` vs `cublas`) | Pairs `reg < cublas` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `256³` (`55°C, 922 MHz`) | `27.07 µs` (`[25.96, 27.50]`) | `27.42 µs` (`[26.96, 28.07]`) | `+0.24 µs` (`[-0.66, +0.63]`) | `24.55/29.15` vs `24.84/33.22` | `47/100` |
| `512³` (`56–57°C, 390–922 MHz`) | `379.96 µs` (`[323.43, 430.00]`) | **`320.11 µs`** (`[273.37, 372.41]`) | **`+58.81 µs`** (`[+49.20, +71.22]`) | `196.13/549.18` vs `171.37/455.43` | `1/100` |
| `1024³` (`57–58°C, 607–1072 MHz`) | `1548.11 µs` (`[1507.69, 1594.60]`) | **`1171.58 µs`** (`[1132.57, 1202.10]`) | **`+381.93 µs`** (`[+373.09, +395.32]`) | `1144.03/1863.79` vs `850.42/1408.48` | `0/100` |

Note: CuPy's `cp.matmul` is unsupported during CUDA stream capture (`NotImplementedError: calling cuBLAS API during stream capture is currently unsupported` in `CuPy 14.2.0`), so the validation benchmark invokes `cublasSgemm_v2` via `cublas64_12.dll` bound to the capture stream ahead of capture.

## 7. Preserved 18-Shape Final Holdout Evaluation (`warmup=15`, `repeats=40`)

Saved raw paired samples and `5000`-resample bootstrap CIs in [`benchmarks/results/phase1-holdout.json`](../benchmarks/results/phase1-holdout.json). The frozen dispatcher rules were **not** modified using these results.

- **FP32 (`12` unseen shapes):** Empirical oracle exact match **`9/12`** (`75.0%`); aggregate sum of medians `oracle = 0.4276 ms [0.4204, 0.4446]` vs `auto = 0.4604 ms [0.4502, 0.4759]` (regret `+0.0328 ms [+0.0212, +0.0455]`), vs `tiled = 0.8194 ms`, `tiled_reg = 0.4421 ms`. Misses: `192×160×128` (`k=160 < 192`), `256×160×128` (`k=160 < 192`), and prime unaligned `73×199×139` (`41%` `64×64` tile utilization).
- **FP64 (`6` unseen shapes):** Empirical oracle exact match **`2/6`** (`33.3%`, near-ties between `naive` and `tiled` except `640×256×512`); aggregate sum of medians `oracle = 3.9324 ms [3.9177, 3.9551]` vs `auto = 3.9659 ms [3.9422, 3.9854]` (`+0.85%` regret), avoiding `+24.4%` regression (`4.8929 ms`) from always choosing `tiled_reg`.

### Preserved Artifact Index

- [`benchmarks/results/cuda-gemm-stage1a.json`](../benchmarks/results/cuda-gemm-stage1a.json) & [`cuda-gemm-stage1a-fp64.json`](../benchmarks/results/cuda-gemm-stage1a-fp64.json)
- [`benchmarks/results/cuda-gemm-stage1b.json`](../benchmarks/results/cuda-gemm-stage1b.json) & [`cuda-gemm-stage1b-fp64.json`](../benchmarks/results/cuda-gemm-stage1b-fp64.json)
- [`benchmarks/results/cuda-gemm-stage1c.json`](../benchmarks/results/cuda-gemm-stage1c.json) & [`cuda-gemm-stage1c-fp64.json`](../benchmarks/results/cuda-gemm-stage1c-fp64.json)
- [`benchmarks/results/phase1-holdout.json`](../benchmarks/results/phase1-holdout.json)
- [`benchmarks/results/phase1-cuda-graph.json`](../benchmarks/results/phase1-cuda-graph.json)
