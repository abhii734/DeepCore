# FP32 Dispatcher Calibration Under Stage 1D Kernels (Phase B1–B5)

This document covers the Stage 1D-aware FP32 calibration of [`select_matmul_mode`](../src/deepcore/backends/cuda_codegen.py) on an independent 32-shape calibration dataset ([`benchmarks/results/stage1d-fp32-calibration.json`](../benchmarks/results/stage1d-fp32-calibration.json)), **disjoint from all prior repository and scratch datasets** (`0/32` overlap across `103` previously exposed shapes).

- **Kernel status:** All CUDA GEMM kernels (`naive`, `tiled`, Stage 1D `tiled_reg`, `cublas`) and the **FP64 branch of `select_matmul_mode` remain unchanged**.
- **Shape notation (`M×K×N`):** Verified against `src/deepcore/backends/cuda.py` and `src/deepcore/backends/cuda_codegen.py`: input `A` has shape `(M, K)`, input `B` has shape `(K, N)`, output `C` has shape `(M, N)`, where `K` is the reduction dimension and `blk64 = ceil(M / 64) * ceil(N / 64)` is the number of `64×64` output CTAs launched by `tiled_reg`.

---

## 1. Phase B1: Frozen Phase 1 Dispatcher Model & Stale Conditions

Frozen Phase 1 [`select_matmul_mode`](../src/deepcore/backends/cuda_codegen.py) evaluates FP32 inputs in strict order:
1. **Zero-dim guard:** `naive` if `k == 0 or m == 0 or n == 0`
2. **Small / shallow / tiny-volume guard:** `naive` if `k <= 16 or min(m, n) < 16 or m * k * n <= 32**3`
3. **Register-tiled path:** `tiled_reg` if `min(m, n) > 32 and (blk64 >= 9 or (blk64 >= 4 and k >= 192))`
4. **Default shared-tiled path:** `tiled` otherwise

**Audit after Stage 1D (Phase B2 summary across prior audits):**
- Across `phase1-holdout.json` -> `stage1d-dispatcher-reeval.json`, FP32 exact empirical-oracle agreement fell from `9/12` to `6/12` (`0/12` within 1% in CUDA events; `5/12` `auto` / `6/12` `selected_mode` within 1% in CUDA Graph), raising CUDA Graph regret to `+28.28 µs` (`+12.8%`).
- `CudaBackend._execute` currently calls `matmul_launch_dims(self.graph, node, self.matmul_mode)` (which calls `resolve_matmul_mode`) dynamically per launch rather than caching static compile-time dispatch choices, explaining why complete CUDA-event `auto` latency trailed explicit `selected_mode` by `+0.0142 ms` (`+1.2 µs`/launch) across the 12 FP32 holdout shapes and `+0.0459 ms` across the 32 calibration shapes.
- The `k <= 16 -> naive` clause, the `blk64 in [4, 8], k >= 192` clause, the `blk64 >= 4` CTA floor for full-edge shapes, and the `min(m, n) > 32` cutoff for wide grids became stale once Stage 1D pipelining accelerated short-`K` and partial-edge FP32 `tiled_reg`.

---

## 2. Phase B3–B4: Deterministic 32-Shape Calibration Benchmark (`seed = 2026121701`)

All `32` calibration shapes were executed in randomized 4-way paired blocks (`naive`, `tiled`, `tiled_reg`, `auto`, `warmup = 15`, `repeats = 40`, `5000` paired-block bootstrap resamples with `min(naive, tiled, tiled_reg)` recomputed inside each replicate) on `NVIDIA GeForce RTX 2050` (`SM 1852–1860 MHz`, `Mem 7001 MHz`, `P0`, `62–72 °C`). Both isolated CUDA Graph replay (`k_reps = 50` for `M×K×N < 256³`, `k_reps = 20` for `>= 256³`, normalized per GEMM with unnormalized medians preserved in JSON) and production `run_allocated` CUDA-event execution passed NumPy correctness (`max_abs_error <= 5.25e-06`).

### What Each Regime Shows Physically on Calibration

- **`blk64 <= 2` (`8/8` calibration shapes):** On a `16`-SM GPU, `1–2` `64×64` CTAs leave `88–94%` of SMs idle; `tiled` (`16×16` CTAs, `16×` finer grid parallelism) beats `tiled_reg` on every shape (`1.38–10.34 µs` vs. `2.09–17.51 µs`).
- **`min(m, n) < 16` or `min(m, n) <= 24` (`6/6` narrow calibration shapes):** At `min(m, n) <= 24` (`<= 37.5%` CTA row/column utilization), `tiled_reg` wastes most threads inside `64×64` tiles and loses (`12.10–13.09 µs` vs. `6.37–10.40 µs` for `naive`/`tiled`).
- **`min(m, n) >= 28` and `blk64 >= 3` (`18/18` calibration shapes):** **Stage 1D `tiled_reg` is the empirical oracle on all `18/18` shapes**, including small `K` (`192×12×192`: `2.37` vs. `3.30 µs`; `384×16×384`: `3.85` vs. `12.20 µs` `naive`), `k < 192` (`128×96×256`: `5.73` vs. `12.35 µs`), `blk64 = 3` (`192×160×64`: `8.15` vs. `8.79 µs`), narrow-elongated `min = 28, blk64 = 8` (`28×256×512`: `12.43` vs. `16.65 µs`; `512×256×28`: `13.14` vs. `16.61 µs`), and primes (`101×211×137`: `13.68` vs. `14.87 µs`).

---

## 3. Phase B5: Candidate FP32 Policy Comparison (Calibration Only)

All candidates preserve FP64 unchanged (`naive` if `k <= 16 or min(m, n) < 16`; `tiled_reg` if `blk64 >= 64 and min(m, n) > 32 and k >= 512`; `tiled` otherwise) and zero-dim handling (`naive` if `k == 0 or m == 0 or n == 0`):

- **Frozen Phase 1 (`baseline`):** Exact current rules.
- **Candidate `D` (Minimal cleanup):** `naive` if `min(m, n) < 16`; `tiled_reg` if `blk64 >= 3 and min(m, n) > 32`; `tiled` otherwise.
- **Candidate `A` (Unconditional narrow lower to `24`):** `naive` if `min(m, n) < 16`; `tiled_reg` if `blk64 >= 3 and min(m, n) > 24`; `tiled` otherwise.
- **Candidate `B` (Selected candidate):** `naive` if `min(m, n) < 16`; `tiled_reg` if `blk64 >= 3 and (min(m, n) > 32 or (blk64 >= 6 and min(m, n) > 24))`; `tiled` otherwise.

### Aggregate Calibration Comparison (All `32` Shapes, `selected_mode` vs. Empirical Oracle)

| Harness | Policy | Exact Matches | Within 1% of Oracle | Oracle Sum | Policy Sum (`95% CI`) | Empirical-Oracle Regret (`95% CI`) | Worst Single-Shape Miss |
|---|---|---:|---:|---:|---:|---:|---|
| CUDA Graph (`µs`) | Frozen Phase 1 | `15/32` (`46.9%`) | `15/32` (`46.9%`) | `285.53` | `326.14` `[325.92, 327.00]` | `+40.61` `[+40.31, +41.03]` (`14.22%`) | `384×16×384`: `+8.35 µs` |
| CUDA Graph (`µs`) | Candidate `D` | `26/32` (`81.3%`) | `26/32` (`81.3%`) | `285.53` | `294.91` `[294.64, 295.76]` | `+9.38` `[+9.23, +9.62]` (`3.28%`) | `28×256×512`: `+4.22 µs` |
| CUDA Graph (`µs`) | **`Candidate B` (`= A`)** | **`28/32` (`87.5%`)** | **`28/32` (`87.5%`)** | `285.53` | **`287.22`** `[286.94, 288.06]` | **`+1.68`** `[+1.58, +1.89]` (**`0.59%`**) | `24×256×256`: `+1.31 µs` |
| CUDA Events (`ms`) | Frozen Phase 1 (`sel`) | `14/32` (`43.8%`) | `16/32` (`50.0%`) | `0.8609` | `0.9019` `[0.8817, 0.9285]` | `+0.0410` `[+0.0356, +0.0704]` (`4.76%`) | `384×16×384`: `+0.0062 ms` |
| CUDA Events (`ms`) | **`Candidate B` (`sel`)** | **`20/32` (`62.5%`)** | **`22/32` (`68.8%`)** | `0.8609` | **`0.8743`** `[0.8519, 0.8992]` | **`+0.0133`** `[+0.0091, +0.0380]` (**`1.55%`**) | `40×192×256`: `+0.0035 ms` |

*(Note: Full runtime `auto` in CUDA Events measured `+0.0459 ms` higher than `selected_mode` (`0.9478` vs. `0.9019 ms` on baseline) because `CudaBackend._execute_node` currently calls `resolve_matmul_mode` per launch; candidate `selected_mode` avoids kernel-selection regret while keeping the runtime wrapper untouched.)*

### Candidate `B` Remaining Calibration Misses (CUDA Graph) & Rationale for Selection

| Shape | `blk64` | Candidate `B` | Empirical Oracle | Regret (`µs`) | Explanation |
|---|---:|---|---|---:|---|
| `24×256×256` | `4` | `tiled` (`9.87`) | `naive` (`8.56`) | `+1.31` | `24×256` boundary: `tiled` matches `naive` within ~`1 µs` on `256×256×24` (`9.99` vs `10.40`) |
| `256×256×12` | `4` | `naive` (`7.50`) | `tiled` (`7.28`) | `+0.22` | Near-tie opposite `12×256×256` (`naive 6.37 < tiled 7.19`) — asymmetry too small to specialize |
| `32×36×32` | `1` | `tiled` (`2.14`) | `naive` (`2.05`) | `+0.09` | Tiny `blk64=1` shape (`0.09 µs` gap) |
| `64×48×128` | `2` | `tiled` (`2.97`) | `naive` (`2.90`) | `+0.07` | Near-tie (`2.4%` gap on a `2.9 µs` kernel) |

**Selection decision (`Candidate B`):** Candidate `B` reduces CUDA Graph empirical-oracle regret by **`95.9%`** (`+40.61 -> +1.68 µs`, `0.59%` aggregate regret) with only two readable FP32 conditions. Compared to Candidate `A`, Candidate `B` restricts the partial-tile narrow band (`24 < min(m, n) <= 32`) to grids with at least `6` CTAs (`blk64 >= 6`), avoiding extrapolating `tiled_reg` onto low-CTA-count partial slabs (`blk64 in [3, 5]` with `<= 50%` row/column utilization).
