# Frozen Phase 1 Dispatcher Re-Evaluation Under Stage 1D Kernels

This experiment is **strictly separate from Stage 1D kernel validation** ([`PERFORMANCE_REPORT.md`](PERFORMANCE_REPORT.md)). Its sole purpose is to measure whether the frozen Phase 1 [`select_matmul_mode`](../src/deepcore/backends/cuda_codegen.py) heuristics—calibrated against pre-Stage-1D kernels—remain sensible once FP32 `tiled_reg` uses the Stage 1D software pipeline.

- **Dispatcher status:** **Frozen and unmodified** (identical to Phase 1 commit `bfb023b`, verified programmatically before benchmarking). No thresholds were retuned here.
- **Raw dataset:** [`benchmarks/results/stage1d-dispatcher-reeval.json`](../benchmarks/results/stage1d-dispatcher-reeval.json)
- **Hardware / Telemetry:** `NVIDIA GeForce RTX 2050` (CC `8.6`, `16` SMs), Driver `581.83` (`CUDA 13.0` driver / `12.9` runtime), `P0`, SM `1852–1860 MHz`, Mem `7001 MHz`, `56–65 °C`, `23.6–46.3 W`.
- **Terminology:** *"Oracle"* means the **empirical oracle** (`min(naive, tiled, tiled_reg)`) recomputed inside each of the `5000` paired-block bootstrap resamples.

---

## 1. Phase 1 18-Shape Holdout Re-Evaluation (Paired CUDA Events, `warmup=15, repeats=40`)

Evaluated with the same `be.run_allocated(..., copy_outputs=False)` paired CUDA-event protocol used in [`phase1-holdout.json`](../benchmarks/results/phase1-holdout.json).

### FP32 Holdout (`12` Shapes): Before vs. After Stage 1D

| Configuration | Exact Empirical Oracle Match | Empirical Oracle Sum (`ms`) | Frozen `auto` Sum (`ms`) | Always `tiled_reg` Sum (`ms`) | `regret(auto)` (`ms`) |
|---|---:|---:|---:|---:|---:|
| Phase 1 Frozen Kernels (`phase1-holdout.json`) | **`9/12`** (`75.0%`) | `0.4276` `[0.4204, 0.4446]` | `0.4604` `[0.4502, 0.4759]` | `0.4421` `[0.4343, 0.4591]` | `+0.0328` `[+0.0212, +0.0455]` |
| **Stage 1D Kernels** (`stage1d-dispatcher-reeval.json`) | **`6/12`** (`50.0%`) | `0.3783` `[0.3744, 0.3906]` | `0.4203` `[0.4158, 0.4368]` | **`0.3832`** `[0.3797, 0.3956]` | **`+0.0420`** `[+0.0356, +0.0529]` |

- **Key shift:** With Stage 1D FP32 `tiled_reg`, exact empirical-oracle agreement on the 12 FP32 holdout shapes dropped from **`9/12` to `6/12`**, and unconditionally selecting **`tiled_reg` (`0.3832 ms`) now outperforms the frozen `auto` dispatcher (`0.4203 ms`)** by `0.0371 ms` across this suite.

### FP64 Holdout (`6` Shapes): Unchanged Behavior

| Configuration | Exact Empirical Oracle Match | Empirical Oracle Sum (`ms`) | Frozen `auto` Sum (`ms`) | Always `tiled_reg` Sum (`ms`) | `regret(auto)` (`ms`) |
|---|---:|---:|---:|---:|---:|
| **Stage 1D Kernels** (`stage1d-dispatcher-reeval.json`) | **`2/6`** (`33.3%`) | `3.9011` `[3.8848, 3.9266]` | `3.9508` `[3.9323, 3.9707]` | `4.8775` `[4.8629, 4.8949]` | `+0.0497` `[+0.0178, +0.0738]` |

Because Stage 1D did not alter the FP64 kernel, FP64 `auto` still behaves identically (`+1.27%` regret vs. avoiding the `+25.0%` `always tiled_reg` penalty).

---

## 2. Kernel-Only CUDA Graph Replay on the 12 FP32 Holdout Shapes (`k_reps=50, n_pairs=40`)

To eliminate Python submission overhead (~`12–20 µs` on small kernels), all four modes (`naive`, `tiled`, `tiled_reg`, compiled `auto`) were also benchmarked via randomized 4-way CUDA Graph replay (`50` launches/graph):

- **Exact empirical-oracle match:** **`6/12` (`50.0%`)**
- **Aggregate sums (`µs`):** Empirical oracle `220.54` `[220.34, 220.87]`, always `tiled_reg` `227.29` `[227.08, 227.62]`, frozen `auto` **`248.83`** `[248.42, 249.35]`, regret **`+28.28 µs`** (`[+27.83, +28.78]`, `+12.8%`).

### Per-Shape FP32 Holdout Misses (CUDA Graph)

| Shape (`M×K×N`) | `blk64` | Frozen `auto` | Empirical Oracle | `tiled` (`µs`) | Stage 1D `tiled_reg` (`µs`) | `naive` (`µs`) | `regret(auto)` (`µs`, 95% CI) | Diagnosis |
|---|---:|---|---|---:|---:|---:|---:|---|
| `192×160×128` | `6` | `tiled` | `tiled_reg` | `15.17` | **`8.17`** | `18.25` | **`+7.05`** `[+7.00, +7.25]` | Stale `k >= 192` gate when `4 <= blk64 <= 8` |
| `256×160×128` | `8` | `tiled` | `tiled_reg` | `19.52` | **`8.30`** | `24.61` | **`+11.25`** `[+11.15, +11.42]` | Stale `k >= 192` gate when `4 <= blk64 <= 8` |
| `20×400×320` | `5` | `tiled` | `tiled_reg` | `20.00` | **`18.17`** | `21.69` | **`+1.82`** `[+1.79, +1.84]` | Flipped: narrow `M=20`, long `N=320` now favors `tiled_reg` |
| `400×400×20` | `7` | `tiled` | `tiled_reg` | `25.13` | **`19.43`** | `29.13` | **`+5.69`** `[+5.63, +5.78]` | Flipped: narrow `N=20`, tall `M=400` now favors `tiled_reg` |
| `73×199×139` | `6` | `tiled_reg` | `tiled` | **`11.22`** | `12.94` | `12.76` | `+1.76` `[+1.68, +1.85]` | Prime unaligned low tile utilization still favors `tiled` |
| `15×256×128` | `2` | `naive` | `tiled` | **`7.15`** | `12.18` | `7.41` | `+0.27` `[+0.25, +0.28]` | Narrow `M=15`: near-tie slightly favoring `tiled` |

All six larger/medium aligned or regular shapes (`128×224×192`, `44×300×280`, `448×96×320`, `320×448×256`, `600×256×480`, `293×181×311`) matched `tiled_reg` cleanly (`[OK]`).

---

## 3. Targeted 16-Shape FP32 Threshold-Boundary Probe (`cuda_codegen.py` Clause Edges)

To probe every decision edge of FP32 `select_matmul_mode`, 16 boundary shapes were tested with both paired CUDA events (`5/16` exact match; aggregate `auto = 0.4443 ms` vs. `oracle = 0.4068 ms`, regret `+0.0375 ms`) and CUDA Graph replay (`9/16` exact match; aggregate `auto = 181.88 µs [181.77, 182.20]` vs. `oracle = 159.22 µs`, regret `+22.66 µs [+22.41, +22.95]`).

| Shape (`M×K×N`) | Boundary Probed | Frozen `auto` | Empirical Oracle (CG) | `naive` (`µs`) | `tiled` (`µs`) | Stage 1D `tiled_reg` (`µs`) | `regret(auto)` (`µs`) | Rule Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| `128×16×256` | `k = 16` (`blk64=8`) | `naive` | **`tiled_reg`** | `3.56` | `3.17` | **`2.11`** | **`+1.43`** | **Stale** |
| `128×17×256` | `k = 17` (`blk64=8`) | `tiled` | **`tiled_reg`** | `3.79` | `4.98` | **`2.85`** | **`+2.13`** | **Stale** |
| `256×16×256` | `k = 16` (`blk64=16`) | `naive` | **`tiled_reg`** | `6.12` | `5.28` | **`2.58`** | **`+3.51`** | **Stale** |
| `32×256×256` | `min(m,n) = 32` | `tiled` | **`tiled`** | `10.40` | **`9.99`** | `11.98` | `-0.02` | Still sensible |
| `256×256×32` | `min(m,n) = 32` | `tiled` | **`tiled`** | `10.38` | **`9.99`** | `13.09` | `+0.00` | Still sensible |
| `33×256×256` | `min(m,n) = 33` | `tiled_reg` | **`tiled_reg`** | `14.46` | `13.16` | **`12.10`** | `-0.01` | Still sensible |
| `64×64×64` | `blk64 = 1` | `tiled` | **`tiled`** | `2.70` | **`2.60`** | `4.10` | `+0.00` | Still sensible |
| `64×256×64` | `blk64 = 1, K=256` | `tiled` | **`tiled`** | `7.45` | **`7.24`** | `12.20` | `-0.01` | Still sensible |
| `128×256×64` | `blk64 = 2, K=256` | `tiled` | **`tiled`** | `10.39` | **`9.98`** | `12.21` | `-0.01` | Still sensible |
| `64×512×192` | `blk64 = 3, K=512` | `tiled` | **`tiled_reg`** | `31.04` | `25.54` | **`22.96`** | **`+2.56`** | **Stale at deep K** |
| `128×128×128` | `blk64 = 4, K=128` | `tiled` | **`tiled_reg`** | `10.38` | `9.00` | **`6.84`** | **`+2.15`** | **Stale** |
| `128×128×256` | `blk64 = 8, K=128` | `tiled` | **`tiled_reg`** | `19.92` | `15.90` | **`6.95`** | **`+8.97`** | **Stale** |
| `128×191×128` | `blk64 = 4, K=191` | `tiled` | **`tiled_reg`** | `15.13` | `12.82` | **`10.73`** | **`+2.07`** | **Stale** |
| `128×192×128` | `blk64 = 4, K=192` | `tiled_reg` | **`tiled_reg`** | `14.89` | `12.80` | **`9.50`** | `-0.02` | Still sensible |
| `192×128×192` | `blk64 = 9, K=128` | `tiled_reg` | **`tiled_reg`** | `22.38` | `17.67` | **`7.20`** | `-0.02` | Still sensible |
| `256×768×256` | `blk64 = 16, K=768` | `tiled_reg` | **`tiled_reg`** | `221.04` | `173.55` | **`35.59`** | `-0.07` | Still sensible |

---

## 4. Summary Diagnosis (Without Retuning Yet)

1. **Why the frozen dispatcher degraded on FP32 (`9/12 -> 6/12` on Phase 1 holdout):** Stage 1D materially accelerated `tiled_reg` across smaller `K` (`16`, `17`, `128`, `160`, `191`) and elongated `400`-element grids (`20×400×320`, `400×400×20`), so the old Phase 1 cutoffs (`k <= 16 -> naive` and `blk64 >= 4 and k >= 192 -> tiled_reg`) now misroute fast `tiled_reg` shapes into `tiled` or `naive` with `+2.07` to `+11.25 µs` regret per shape.
2. **What still holds:** `blk64 <= 2` (`64×64×64`, `64×256×64`, `128×256×64`), balanced `min(m, n) <= 32` at moderate grid count (`32×256×256`, `256×256×32`), prime low-tile-utilization (`73×199×139`), and the entire FP64 branch (`naive`/`tiled` vs. `+25%` slower FP64 `tiled_reg`) remain directionally sound.
3. **Next step when revising dispatch:** Any future `select_matmul_mode` update should be fitted on a new calibration design covering `blk64 in [3, 8]`, shallow `K <= 16`, and extreme aspect ratios (`20×400`), then verified once on a fresh unseen holdout split.
