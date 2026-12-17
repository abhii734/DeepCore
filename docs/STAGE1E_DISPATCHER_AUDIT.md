# Post-Stage-1E Integrated Dispatcher Audit (Candidate B Unchanged)

**Audit Scope:** Evaluates the frozen Phase B FP32 dispatcher (`Candidate B` `select_matmul_mode`, unchanged function SHA-256 `516eb079c652d2b09bdea7b26741ecf8f32e3a96745e3d0b050578e4120e0380`) operating as part of the complete Stage 1E system (`cuda_codegen.py` SHA-256 `ed7d3bfa229b5ef78194e89cebd9bcc77052f36d9d5fd4ada098ebe474a8690a`, which adds `_use_large_fp32_tiled_reg` for `128×64_8×8 + GROUP_M = 4`).  
**Hardware / Software:** `NVIDIA GeForce RTX 2050` (CC `8.6`, `16` SMs), Driver `581.83`, CUDA Driver `13000` / Runtime `12090` (`12.9`), `CuPy 14.2.0`, `Windows 11`.  
**Raw Data:** [`benchmarks/results/stage1e-dispatcher-audit.json`](../benchmarks/results/stage1e-dispatcher-audit.json) (`seed = 2026121709`, `40` randomized paired blocks × `4` modes, `15` warmups, `5000`-resample bootstrap 95% CIs, separating `candidate_selected_mode` kernel execution from the full runtime `auto` dispatch path).

---

## 1. Why a Post-Stage-1E Audit Was Needed

The prior Phase B holdout ([`FP32_DISPATCHER_HOLDOUT.md`](FP32_DISPATCHER_HOLDOUT.md), `stage1d-fp32-holdout.json`) evaluated Candidate B against Stage 1D `64×64_4×4` kernels. Checking `_use_large_fp32_tiled_reg(m, k, n)` across all 20 shapes in that prior holdout confirms that **`0/20` shapes activate Stage 1E `Exp 9`** (even `448×384×320` has `M = 448 < 512`):

- Because `Exp 9` alters the runtime and tile geometry of `tiled_reg` inside `M >= 512, N >= 256, K >= 256, grid_128x64 >= 32`, Phase B's holdout could only characterize Candidate B + Stage 1D, not the integrated Candidate B + Stage 1E runtime.
- Following the two-part protocol below, the **Candidate B thresholds were kept completely unmodified** while measuring `naive`, `tiled`, `tiled_reg`, and `auto` across both CUDA Graph replay (using `matmul_launch_dims` directly) and production `run_allocated` CUDA events.

---

## 2. Part 1 — Diagnostic Continuity Re-Run (Prior 20 Holdout Shapes on Stage 1E, Not Fresh)

> [!NOTE]
> The 20 shapes below reuse the [`stage1d-fp32-holdout.json`](../benchmarks/results/stage1d-fp32-holdout.json) manifest (`0/20` `Exp 9` active) strictly for diagnostic continuity against Stage 1E binaries; **they are not counted as a fresh holdout validation**.

- **Telemetry:** `49 °C -> 55 °C`, `P0`, SM `1860 MHz`, Mem `7001 MHz`, `31.09 W`.
- **CUDA Graph (`40` paired blocks, normalized over `50` ops/replay for `vol < 256³` else `20`):**
  - `oracle`: `202.94 µs` `[202.45, 203.31]`
  - `candidate_selected`: `206.99 µs` `[206.50, 207.37]` -> regret **`+4.06 µs`** (`+2.00%`, CI `[+4.01, +4.10]`), **`15/20`** exact & within `1%`
  - `auto` (graph replay): `206.59 µs` `[206.12, 207.37]` -> regret **`+3.65 µs`** (`+1.80%`, CI `[+3.21, +4.50]`), `auto - selected = -0.40 µs [-0.85, +0.45]`
  - Fixed modes: always-`tiled_reg = 224.26 µs`, always-`tiled = 442.47 µs`, always-`naive = 540.99 µs`.
- **Production Runtime `run_allocated` CUDA Events (`40` paired blocks):**
  - `oracle`: `0.4835 ms`, `candidate_selected`: `0.4900 ms` (**`14/20`** exact, **`17/20`** within `1%`, regret `+0.0065 ms` = **`+1.34%`** `[+0.0048, +0.0226]`).
  - Full `auto` runtime path: `0.5070 ms` (**`5/20`** within `1%`, regret `+0.0236 ms` = **`+4.87%`** `[+0.0152, +0.0486]`), exposing **`+0.0171 ms [95% CI +0.0023, +0.0380]`** (`~0.85 µs/call` Python `resolve_matmul_mode` dispatch cost on small `14–31 µs` launches).

---

## 3. Part 2 — Fresh Post-Stage-1E Validation Suite (`20` Brand-New Disjoint Shapes)

Evaluated on `20` newly generated FP32 shapes verified to have **`0` overlap with all `192` previously used `(M, K, N)` triples** across calibration, holdout, Stage 1D, and Stage 1E development/unseen datasets. The suite intentionally spans:
- `12` small/narrow/irregular non-Exp-9 Candidate B boundary shapes (`Exp 9 = False`),
- `2` `Exp 9` negative gate boundaries (`512×240×640` where `K < 256`; `640×256×384` where `grid_128x64 = 30 < 32`), and
- `6` `Exp 9` active shapes covering gate-on boundaries, aligned rectangles, and large primes (`512×272×576`, `640×256×448`, `576×320×576`, `768×384×512`, `521×271×521`, `1009×257×257`).

**Telemetry:** `52 °C -> 59 °C`, `P0`, SM `1860 MHz`, Mem `7001 MHz`, `30.73 W`.

### Aggregate Results by Regime (`benchmarks/results/stage1e-dispatcher-audit.json`)

| Harness / Subset (`N=40`) | Shapes | Exact Matches | `<=1%` Selected / `auto` | Empirical Oracle | `candidate_selected` | `auto` Path | Always-`tiled_reg` | Regret `selected` (`95% CI`) | Dispatch Delta `auto - selected` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CUDA Graph — All** (`µs`) | `20` | **`18/20`** (`90%`) | `18/20` / `18/20` | `548.66` | `550.05` | `549.46` | `561.46` | **`+1.39` (`+0.25%`)** `[+1.34, +1.45]` | `-0.59` `[-2.02, +1.03]` |
| CUDA Graph — `Exp 9 = False` (`µs`) | `14` | **`12/14`** (`86%`) | `12/14` / `12/14` | `183.44` | `184.83` | `184.64` | `196.24` | **`+1.39` (`+0.76%`)** `[+1.34, +1.45]` | `-0.19` `[-1.22, +0.28]` |
| CUDA Graph — `Exp 9 = True` (`µs`) | `6` | **`6/6`** (`100%`) | `6/6` / `6/6` | `365.22` | `365.22` | `364.82` | `365.22` | **`0.00` (`0.00%`)** `[0.00, 0.00]` | `-0.40` `[-1.39, +1.22]` |
| **Runtime `run_allocated` — All** (`ms`) | `20` | `15/20` (`75%`) | `16/20` / `7/20` | `0.8436` | `0.8549` | `0.8566` | `0.8588` | `+0.0113` (`+1.34%`) `[+0.0025, +0.0252]` | `+0.0017` `[-0.0134, +0.0284]` |
| Runtime — `Exp 9 = False` (`ms`) | `14` | `9/14` (`64%`) | `10/14` / `3/14` | `0.3833` | `0.3946` | `0.3925` | `0.3985` | `+0.0113` (`+2.95%`) `[+0.0025, +0.0252]` | `-0.0021` `[-0.0147, +0.0162]` |
| Runtime — `Exp 9 = True` (`ms`) | `6` | **`6/6`** (`100%`) | `6/6` / `4/6` | `0.4603` | `0.4603` | `0.4641` | `0.4603` | **`0.0000` (`0.00%`)** `[0.00, 0.00]` | `+0.0038` `[-0.0076, +0.0221]` |

*(On all `20` fresh shapes, always-`naive` sums to `3150.18 µs` CUDA Graph / `3.4521 ms` `run_allocated`, and always-`tiled` sums to `2438.79 µs` CUDA Graph / `2.7383 ms` `run_allocated`.)*

### Per-Shape Fresh Suite Breakdown

| Shape (`M×K×N`) | Category | `_use_large_fp32_tiled_reg` | `cand` / `oracle` | CG `naive` / `tiled` / `tiled_reg` / `auto` (`µs`) | CG Regret `sel` (`µs`) | EV `cand_sel` / `auto` (`ms`) |
| --- | --- | :---: | --- | --- | ---: | ---: |
| `12×224×352` | `narrow_m_lt16` | `False` | `naive` / `naive` | `7.86 / 8.78 / 11.61 / 7.84` | `0.00` | `0.023 / 0.024` |
| `352×224×12` | `narrow_n_lt16` | `False` | `naive` / `tiled` | `9.17 / 8.74 / 11.57 / 9.18` | `+0.43` | `0.024 / 0.024` |
| `24×32×48` | `tiny_volume_blk1` | `False` | `tiled` / `tiled` | `1.86 / 1.74 / 2.85 / 1.74` | `0.00` | `0.017 / 0.016` |
| `60×96×60` | `small_blk1` | `False` | `tiled` / `tiled` | `3.52 / 3.46 / 5.88 / 3.44` | `0.00` | `0.027 / 0.018` |
| `96×224×52` | `small_blk2` | `False` | `tiled` / `tiled` | `9.18 / 8.87 / 11.57 / 8.86` | `0.00` | `0.022 / 0.024` |
| `22×224×320` | `narrow_m22_blk5` | `False` | `tiled` / `tiled_reg` | `12.82 / 11.73 / 10.77 / 11.71` | `+0.96` | `0.025 / 0.025` |
| `28×224×448` | `narrow_m28_blk7` | `False` | `tiled_reg` / `tiled_reg` | `15.69 / 14.66 / 11.03 / 11.02` | `0.00` | `0.025 / 0.026` |
| `34×192×288` | `above32_m34_blk5` | `False` | `tiled_reg` / `tiled_reg` | `14.51 / 12.76 / 10.03 / 9.99` | `0.00` | `0.023 / 0.024` |
| `288×192×34` | `above32_n34_blk5` | `False` | `tiled_reg` / `tiled_reg` | `15.93 / 12.88 / 10.22 / 10.23` | `0.00` | `0.022 / 0.023` |
| `192×12×288` | `tiny_k12_blk15` | `False` | `tiled_reg` / `tiled_reg` | `4.49 / 4.61 / 2.46 / 2.42` | `0.00` | `0.015 / 0.016` |
| `144×224×56` | `small_blk3_min56` | `False` | `tiled_reg` / `tiled_reg` | `13.09 / 11.67 / 11.59 / 11.57` | `0.00` | `0.026 / 0.027` |
| `176×96×176` | `medium_blk9_k96` | `False` | `tiled_reg` / `tiled_reg` | `15.46 / 12.22 / 5.88 / 5.87` | `0.00` | `0.020 / 0.019` |
| `512×240×640` | `exp9_gate_k240_off` | `False` | `tiled_reg` / `tiled_reg` | `337.87 / 258.96 / 48.27 / 48.32` | `0.00` | `0.069 / 0.070` |
| `640×256×384` | `exp9_gate_grid30_off` | `False` | `tiled_reg` / `tiled_reg` | `274.89 / 209.53 / 42.51 / 42.44` | `0.00` | `0.057 / 0.058` |
| `512×272×576` | `exp9_gate_k272_on` | **`True`** | `tiled_reg` / `tiled_reg` | `344.37 / 264.09 / 49.20 / 49.29` | `0.00` | `0.066 / 0.066` |
| `640×256×448` | `exp9_gate_grid35_on` | **`True`** | `tiled_reg` / `tiled_reg` | `320.91 / 243.76 / 47.46 / 46.85` | `0.00` | `0.063 / 0.064` |
| `576×320×576` | `exp9_aligned_576` | **`True`** | `tiled_reg` / `tiled_reg` | `463.10 / 349.53 / 62.67 / 63.28` | `0.00` | `0.079 / 0.081` |
| `768×384×512` | `exp9_rect_768x384x512` | **`True`** | `tiled_reg` / `tiled_reg` | `656.69 / 496.17 / 75.70 / 75.67` | `0.00` | `0.092 / 0.092` |
| `521×271×521` | `exp9_prime_521` | **`True`** | `tiled_reg` / `tiled_reg` | `322.76 / 253.34 / 66.71 / 66.60` | `0.00` | `0.082 / 0.081` |
| `1009×257×257` | `exp9_tall_prime_1009` | **`True`** | `tiled_reg` / `tiled_reg` | `306.01 / 251.28 / 63.49 / 63.12` | `0.00` | `0.078 / 0.080` |

---

## 4. Audit Verdict: Does Candidate B Need Recalibration?

**No — Candidate B remains sound without recalibration on the tested RTX 2050:**

1. **Architectural orthogonality:** `_use_large_fp32_tiled_reg(m, k, n)` activates only when `M >= 512`, `N >= 256`, `K >= 256`, and `grid_128x64 >= 32`. Every shape satisfying those inequalities already has `blk64 >= 32 >= 3` and `min(M, N) >= 256 > 32`, placing it well inside Candidate B's unconditional `tiled_reg` interior. Substituting `128×64_8×8` inside `tiled_reg` increases its speedup margin over `tiled` (`5.09×`) and `naive` (`6.61×`) without shifting any `naive` <-> `tiled` <-> `tiled_reg` crossover.
2. **Fresh validation accuracy:** Across the `20`-shape disjoint suite, unchanged Candidate B achieved **`18/20` (`90%`)** exact matches and **`+0.25%` (`+1.39 µs`)** CUDA Graph regret (`6/6` exact, `0.00%` regret on `Exp 9` active shapes; `12/14` exact, `0.76%` regret on non-Exp-9 shapes), compared to `+2.33%` for always-`tiled_reg`, `+344.5%` for always-`tiled`, and `+474.2%` for always-`naive`.
3. **Runtime dispatch overhead vs. rule quality:** In production `run_allocated` execution (`0.015–0.092 ms` launches), `auto` pays roughly `0.6–0.9 µs` per call in Python `resolve_matmul_mode` / `_use_large_fp32_tiled_reg` overhead (visible in Part 1 where `auto - selected = +0.0171 ms` [`+0.85 µs`/shape] reduced `auto_within_1pct` from `17/20` to `5/20`, and `+0.0038 ms` [`+0.63 µs`/shape] on the `6` `Exp 9` shapes). Caching the resolved launch dims in `CUDABackend` at compile time—not changing Candidate B's thresholds—would remove that Python overhead if tiny GEMM runtime latency is targeted later.
