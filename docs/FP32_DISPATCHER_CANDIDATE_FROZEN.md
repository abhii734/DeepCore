# Frozen Candidate FP32 Dispatcher Record (Phase B6 Pre-Holdout)

This document freezes Candidate `B` of [`select_matmul_mode`](../src/deepcore/backends/cuda_codegen.py) **prior to running the one-shot fresh untouched holdout evaluation** ([`FP32_DISPATCHER_HOLDOUT.md`](FP32_DISPATCHER_HOLDOUT.md)). The candidate rules will not be tuned after inspecting holdout results.

---

## 1. Frozen Candidate Identity & Verification Status

- **Base Stage 1D Commit:** `b113ce471cc9874f62dd4db451cdf3dad852fb4ecb565ef27362db5b122332c9` (`b113ce4`, `stage-1d-gemm-opt`)
- **Frozen Candidate `src/deepcore/backends/cuda_codegen.py` SHA-256 (at Phase B6 pre-Stage-1E freeze):** `0e8d0c918554ae4869c64375ab65c316749c36afb266fd2db3b75ef887e1c2d9` (`b113ce4` + Candidate B `select_matmul_mode`, whose function SHA-256 `516eb079c652d2b09bdea7b26741ecf8f32e3a96745e3d0b050578e4120e0380` remains unmodified after Stage 1E kernel edits `ed7d3bfa...`)
- **Verification Gate (`scripts/check.py --cuda`):** `ruff format`, `ruff check`, `ty check`, **`138 passed`** (`94.03%` branch coverage), **`45 CUDA tests passed`**, CPU & CUDA CLI demos passed.
- **Calibration Record:** [`FP32_DISPATCHER_CALIBRATION.md`](FP32_DISPATCHER_CALIBRATION.md) + [`benchmarks/results/stage1d-fp32-calibration.json`](../benchmarks/results/stage1d-fp32-calibration.json) (`32` shapes, `28/32` [`87.5%`] exact match & within 1% in CUDA Graph, `+1.68 µs` regret [`0.59%`], `-95.9%` vs. frozen Phase 1 `+40.61 µs`).

---

## 2. Complete Frozen Candidate Rules (`select_matmul_mode`)

With `block_count_reg = ceil(M / 64) * ceil(N / 64)` (`M×K×N` where `A` is `(M, K)`, `B` is `(K, N)`, and `K` is the reduction axis):

1. **Zero / empty dimensions (all dtypes):** `"naive"` if `k == 0 or m == 0 or n == 0`
2. **FP64 (`DType.FLOAT64`) — UNCHANGED from Phase 1:**
   - `"naive"` if `k <= 16 or min(m, n) < 16`
   - `"tiled_reg"` if `block_count_reg >= 64 and min(m, n) > 32 and k >= 512`
   - `"tiled"` otherwise
3. **FP32 (`DType.FLOAT32`) — Candidate `B`:**
   - `"naive"` if `min(m, n) < 16`
   - `"tiled_reg"` if `block_count_reg >= 3 and (min(m, n) > 32 or (block_count_reg >= 6 and min(m, n) > 24))`
   - `"tiled"` otherwise

---

## 3. Untouched 20-Shape FP32 Final Holdout Manifest (`seed = 2026121702`)

Verified `0/20` overlap against all `135` shapes present across repository and scratch JSON datasets (`phase1-*`, `stage1d-*`, `cuda-gemm*`, `stage1d-fp32-calibration.json`):

1. Narrow `min < 16`: `(10, 192, 320)`, `(320, 192, 10)`
2. Tiny volume / `blk64 <= 2`: `(20, 24, 40)`, `(56, 128, 56)`, `(80, 256, 48)`
3. Partial narrow band `min in [22, 30]`: `(22, 192, 384)`, `(26, 256, 256)`, `(26, 192, 448)`, `(30, 160, 448)`
4. Narrow threshold `min = 36 > 32`: `(36, 160, 256)`, `(256, 160, 36)`
5. Small `K <= 16` & `blk64 = 3`: `(160, 8, 256)`, `(224, 16, 288)`, `(160, 224, 48)`
6. Medium grids `k < 192`: `(160, 80, 160)`, `(120, 144, 240)`
7. Large, non-aligned, & prime shapes: `(288, 288, 288)`, `(448, 384, 320)`, `(79, 173, 149)`, `(139, 197, 227)`

---

## 4. Pre-Registered Acceptance Criteria

1. Candidate reduces empirical-oracle regret (`regret_auto` and `regret_selected`) vs. the Phase 1 baseline (`bfb023b`) across both CUDA Graph replay and CUDA-event execution on the untouched 20-shape holdout, with non-overlapping or clearly smaller 95% bootstrap CIs.
2. Candidate improves both exact empirical-oracle match rate and within-1% oracle rate over Phase 1 baseline.
3. All `4` modes (`naive`, `tiled`, `tiled_reg`, `auto`) pass NumPy differential correctness across all `20` holdout shapes (`rtol=1e-4, atol=1e-5`).
4. `select_matmul_mode` source SHA-256 equals `0e8d0c918554ae4869c64375ab65c316749c36afb266fd2db3b75ef887e1c2d9` before and after the holdout run.
