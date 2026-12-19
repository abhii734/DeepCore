# DeepCore Stage 1H-3 — Offline Attention Autotuning & Experimental Dynamic-SMEM Report

## 1. Executive Summary

Stage 1H-3 built and executed a reproducible offline autotuning harness ([autotune_attention.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/scripts/autotune_attention.py)) on the frozen Stage 1G/1H-2 production attention registry without modifying any production kernel, dispatcher threshold, precision default, or GEMM path.

Key outcomes on `NVIDIA GeForce RTX 2050` (`sm_86`, Driver `581.83`, CUDA Driver `13000`, CUDA Runtime `12090`, CuPy `14.2.0`):

- **Disjoint manifests generated before timing:**
  - Tuning manifest: `21` shapes × `4` isolated families = `84` workloads ([stage1h-tuning-manifest.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1h-tuning-manifest.json), SHA-256 `64a2c28058ac680b0a442ab7629368f4e557ecf91d0d6f1538b280ee620ea17b`).
  - Holdout manifest: `11` shapes × `4` families = `44` workloads ([stage1h-holdout-manifest.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1h-holdout-manifest.json)), verified **`0` overlapping `(B, H, S_q, S_k, d, causal)` shapes**, untouched during tuning.
- **Main production-enabled track (`84/84` workloads):**
  - `84/84` passed the precision-specific FP64 NumPy correctness gate.
  - `84/84` compiled with `local_bytes = 0` (zero local-memory spills).
  - Same-dtype materialized baselines were strictly separated: `fp32_simt`, `tf32_tc`, and `fp16_in32_tc` compare against FP32 `cublasSgemmStridedBatched`; `fp16_in16_tc` compares against FP16 `cublasGemmStridedBatchedEx` (`CUBLAS_COMPUTE_32F`). Input dtypes are never mixed.
  - Across `40` randomized paired CUDA Graph blocks per workload (`5,000`-resample paired bootstrap, seed `19001`):
    - `fp32_simt`: `10` wins, `10` losses, `1` tie (`0.42x–1.93x` vs FP32 cuBLAS).
    - `tf32_tc`: `18` wins, `3` losses, `0` ties (`0.40x–6.10x` vs FP32 cuBLAS).
    - `fp16_in32_tc`: `18` wins, `3` losses, `0` ties (`0.66x–8.40x` vs FP32 cuBLAS).
    - `fp16_in16_tc`: `16` wins, `5` losses, `0` ties (`0.48x–4.19x` vs FP16 cuBLAS).
- **Experimental `>48 KB` dynamic-SMEM track (`fp32_simt_d128_br64_bc64_w8_ovl_dynsmem_exp`):**
  - Kept strictly outside production dispatch ([stage1h-experimental-dynsmem.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1h-experimental-dynsmem.json)).
  - Passed correctness (`11/11`, `max_abs_error <= 2.38e-7`), **but spilled `64 B/thread` to local memory** (`regs_per_thread = 121`, `requested_dyn_smem_bytes = 67,584 B`) and **regressed on `11/11` `d=128` tuning shapes by `+43.1%` to `+109.7%`** (95% paired bootstrap CIs all strictly above `0`).
  - **Decision: `KEEP_EXPERIMENTAL_DO_NOT_PROMOTE`.** Do not add `>48 KB` dynamic-SMEM support to Python CUDA or the standalone C++20 runner.
- **Proposed policy only:** [stage1h-policy.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1h-policy.json) records `"status": "PROPOSED_ONLY_NOT_APPLIED_TO_PRODUCTION"` and `"production_dispatch_changes": []`.

> **Scope note:** All performance numbers apply solely to the measured `NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs, 4 GB VRAM, 1 MiB L2) under the recorded CUDA/CuPy environment. Do not generalize to other GPUs or architectures.

---

## 2. Environment & Methodology

| Parameter | Recorded Value |
| --- | --- |
| Source commit (`HEAD`) | `f560894f819fd073cbbcfa4e40ab576b31711bba89218a04e7a690d0525526fe` |
| Frozen Stage 1G tag | `stage-1g-tensor-core-frozen` (`46b3a74baa3e31cdab4183aac47bc58b06a9e444cbc28b92d15fb38165e0c639`) |
| GPU / Architecture | `NVIDIA GeForce RTX 2050` (`sm_86`, CC `8.6`) |
| Driver / CUDA Driver / Runtime | `581.83` / `13000` / `12090` |
| Python / CuPy / OS | `3.14.4` / `14.2.0` / `Windows-11-10.0.26300-SP0` |
| Manifest seed / Bootstrap seed | `20261219` / `19001` (`5,000` resamples) |
| Paired CUDA Graph blocks | `40` per workload, randomized execution order (`[mat, fus]` or `[base, exp]`) |
| Main-track telemetry (start → end) | `61°C, 1455 MHz, 8.97 W, P0` → `67°C, 1852 MHz, 19.15 W, P0` |
| Dynamic-SMEM telemetry (start → end) | `66°C, 1852 MHz, 17.25 W, P0` → `68°C, 1852 MHz, 16.81 W, P0` |

Separate measurement channels retained in raw JSON without conflation:

1. Normalized CUDA Graph replay (`k_reps = 10` for `S_q * S_k <= 512²`, `5` for `<= 1024²`, `3` otherwise) and unnormalized replay durations.
2. CUDA-event `run_allocated` (`4` warmup, `15` repeats).
3. CUDA-event `run_device` (`3` warmup, `10` repeats).
4. End-to-end host wall-clock `run()` (`5` repeats, includes H2D/D2H copies).
5. Python `dispatch_attention()` overhead (measured per workload via `perf_counter_ns`: ~`24–162 µs`).
6. Memory accounting (`scores + probs` materialized bytes vs `be.memory_plan.planned_bytes` vs CuPy pool used/reserved bytes).

---

## 3. Production Kernel Resource Summary (Measured via NVRTC)

All `12` production-enabled configs recorded `arch_performance_validated = true` on `sm_86` and `local_bytes = 0`:

| Config ID | Regs/Thread | Static SMEM (B) | Local Spill (B) |
| --- | ---: | ---: | ---: |
| `fp32_simt_d32_br32_bc64_w4_sep` | `128` | `22,528` | `0` |
| `fp32_simt_d64_br64_bc64_w8_ovl_swz` | `128` | `34,816` | `0` |
| `fp32_simt_d128_br32_bc32_w8_ovl_swz` | `80` | `33,792` | `0` |
| `tf32_tc_d32_br64_bc64_w4_ovl` | `102` | `18,432` | `0` |
| `tf32_tc_d64_br64_bc16_w4_ovl` | `80` | `21,760` | `0` |
| `tf32_tc_d128_br64_bc16_w4_ovl` | `130` | `42,240` | `0` |
| `fp16_in32_tc_d32_br64_bc64_w4_sep` | `96` | `15,360` | `0` |
| `fp16_in32_tc_d64_br64_bc64_w4_ovl` | `128` | `18,432` | `0` |
| `fp16_in32_tc_d128_br64_bc16_w4_ovl` | `128` | `21,760` | `0` |
| `fp16_in16_tc_d32_br64_bc64_w4_sep` | `96` | `15,360` | `0` |
| `fp16_in16_tc_d64_br64_bc64_w4_ovl` | `127` | `18,432` | `0` |
| `fp16_in16_tc_d128_br64_bc16_w4_ovl` | `127` | `21,760` | `0` |

Note that `fp32_simt_d32_br32_bc64_w4_sep` confirmed `22,528 B` static SMEM (matching the Stage 1H-1 reconciliation against the earlier Phase 0 `22,016 B` typo).

---

## 4. Main Track Results — Wins and Losses by Family

Speedup is defined as `baseline_median_us / candidate_median_us` (so `> 1.00x` means fused beats same-dtype materialized cuBLAS; `< 1.00x` means materialized cuBLAS is faster). `delta_i = fused_i - materialized_i`.

| Family (Baseline) | Workloads | Wins (CI < 0) | Losses (CI > 0) | Ties (CI spans 0) | Speedup Range |
| --- | ---: | ---: | ---: | ---: | --- |
| `fp32_simt` (`FP32` cuBLAS) | `21` | `10` | `10` | `1` | `0.42x–1.93x` |
| `tf32_tc` (`FP32` cuBLAS) | `21` | `18` | `3` | `0` | `0.40x–6.10x` |
| `fp16_in32_tc` (`FP32` cuBLAS) | `21` | `18` | `3` | `0` | `0.66x–8.40x` |
| `fp16_in16_tc` (`FP16` cuBLAS) | `21` | `16` | `5` | `0` | `0.48x–4.19x` |

### Representative Highlights (Wins)

| Workload | Family | Fused CG (µs) | Materialized CG (µs) | Speedup | 95% CI on `Δ` (µs) | `S+P` (MiB) → Planned (MiB) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `short_low_cta_1x4x64x64_d32_f_a0` | `fp32_simt` | `16.0` | `30.8` | `1.93x` | `[-15.4, -14.0]` | `0.125` → `0.031` |
| `long_2x8x1024x1024_d32_f_a0` | `tf32_tc` | `532.9` | `3251.3` | `6.10x` | `[-2721.9, -2707.4]` | `128.0` → `2.0` |
| `long_2x8x1024x1024_d32_f_a0` | `fp16_in32_tc` | `387.3` | `3252.8` | `8.40x` | `[-2889.2, -2847.9]` | `128.0` → `2.0` |
| `medium_2x8x256x256_d32_f_a0` | `fp16_in16_tc` | `30.8` | `129.1` | `4.19x` | `[-98.5, -98.1]` | `4.0` → `0.25` |
| `long_2x8x1024x1024_d64_f_a0` | `fp16_in32_tc` | `612.6` | `3457.7` | `5.64x` | `[-2884.5, -2821.0]` | `128.0` → `4.0` |
| `long_causal_2x8x1024x1024_d128_c_a0` | `fp16_in32_tc` | `756.1` | `3823.0` | `5.06x` | `[-3088.9, -2867.5]` | `128.0` → `8.0` |
| `very_long_1x4x2048x2048_d128_f_a0` | `fp16_in32_tc` | `1173.3` | `4644.5` | `3.96x` | `[-3479.7, -3458.4]` | `128.0` → `4.0` |
| `very_long_1x4x2048x2048_d128_f_a0` | `fp16_in16_tc` | `1147.5` | `1470.4` | `1.28x` | `[-335.5, -320.3]` | `64.0` → `2.0` |

### All Losses and Ties (21 Losses + 1 Tie)

| Workload | Fused CG (µs) | Materialized CG (µs) | Speedup | Δ% | 95% CI on `Δ` (µs) |
| --- | ---: | ---: | ---: | ---: | --- |
| `fp32_simt_decode_2x8x1x512_d32_f_a0` | `61.68` | `26.20` | `0.42x` | `+135.2%` | `[+35.23, +35.67]` |
| `tf32_tc_decode_2x8x1x512_d32_f_a0` | `50.32` | `26.61` | `0.53x` | `+89.6%` | `[+23.50, +24.06]` |
| `fp16_in32_tc_decode_2x8x1x512_d32_f_a0` | `39.73` | `26.32` | `0.66x` | `+51.0%` | `[+12.96, +13.56]` |
| `fp16_in16_tc_decode_2x8x1x512_d32_f_a0` | `33.74` | `16.08` | `0.48x` | `+114.9%` | `[+17.72, +18.68]` |
| `fp32_simt_decode_2x8x1x1024_d64_f_a0` | `198.81` | `85.15` | `0.43x` | `+133.3%` | `[+113.01, +114.80]` |
| `tf32_tc_decode_2x8x1x1024_d64_f_a0` | `210.98` | `84.88` | `0.40x` | `+148.0%` | `[+125.39, +126.31]` |
| `fp16_in32_tc_decode_2x8x1x1024_d64_f_a0` | `106.12` | `84.88` | `0.80x` | `+25.6%` | `[+20.99, +22.42]` |
| `fp16_in16_tc_decode_2x8x1x1024_d64_f_a0` | `103.22` | `49.46` | `0.48x` | `+108.6%` | `[+53.26, +53.92]` |
| `fp32_simt_decode_2x8x1x512_d128_f_a0` | `144.18` | `82.64` | `0.57x` | `+74.3%` | `[+60.92, +61.75]` |
| `tf32_tc_decode_2x8x1x512_d128_f_a0` | `112.12` | `82.68` | `0.74x` | `+35.4%` | `[+29.07, +29.74]` |
| `fp16_in32_tc_decode_2x8x1x512_d128_f_a0` | `91.75` | `82.52` | `0.90x` | `+11.3%` | `[+9.12, +9.61]` |
| `fp16_in16_tc_decode_2x8x1x512_d128_f_a0` | `84.02` | `45.76` | `0.54x` | `+83.6%` | `[+38.14, +38.40]` |
| `fp16_in16_tc_short_low_cta_1x4x64x64_d128_f_a0` | `26.88` | `19.15` | `0.71x` | `+40.1%` | `[+7.68, +7.78]` |
| `fp16_in16_tc_rectangular_2x4x128x1024_d128_f_a0` | `178.18` | `163.70` | `0.92x` | `+8.8%` | `[+13.7, +14.5]` |
| `fp32_simt_medium_2x8x256x256_d128_f_a0` | `548.92` | `329.57` | `0.60x` | `+69.1%` | `[+162.65, +292.09]` |
| `fp32_simt_medium_2x8x512x512_d128_f_a0` | `1772.78` | `1096.80` | `0.62x` | `+62.6%` | `[+673.08, +701.79]` |
| `fp32_simt_medium_causal_2x8x512x512_d128_c_a0` *(tie)* | `1027.02` | `1017.24` | `0.99x` | `+1.0%` | `[-76.38, +56.83]` |
| `fp32_simt_long_2x8x1024x1024_d128_f_a0` | `6891.91` | `4205.88` | `0.61x` | `+63.7%` | `[+2583.14, +2723.84]` |
| `fp32_simt_very_long_1x4x2048x2048_d128_f_a0` | `6286.85` | `4636.50` | `0.74x` | `+35.5%` | `[+1630.87, +1665.71]` |
| `fp32_simt_rectangular_2x4x128x1024_d128_f_a0` | `414.62` | `331.93` | `0.80x` | `+25.0%` | `[+82.34, +83.61]` |
| `fp32_simt_rectangular_2x4x1024x128_d128_f_a0` | `461.41` | `363.20` | `0.79x` | `+27.2%` | `[+97.59, +99.84]` |
| `fp32_simt_prime_misaligned_2x4x131x97_d128_f_a1` | `85.69` | `57.34` | `0.67x` | `+49.3%` | `[+28.15, +28.40]` |

Key structural takeaways:

- **Every `S_q = 1` decode workload loses across all four families** (`0.40x–0.90x`). Tiled `B_r >= 32` kernels waste 97%–98.4% of query rows and launch only `B*H` CTAs while running full `K/V` tile loads without split-K.
- **Same-dtype `FP16` vs `FP16` cuBLAS exposes the true fused-vs-materialized trade-off:** `fp16_in16_tc` stays `1.28x–4.19x` faster on medium/long sequences (while cutting `S+P` memory from `64 MiB` to `2–4 MiB`), but drops below `1.0x` on `short_low_cta_d128` (`0.71x`) and `rectangular_128x1024_d128` (`0.92x`) in addition to decode.
- **Production `fp32_simt` at `d=128` remains slower than materialized FP32 cuBLAS on non-causal, rectangular, and misaligned prime shapes** (`0.60x–0.80x`), even though it eliminates up to `120–124 MiB` of intermediate `S+P` buffers.

Full per-workload CUDA Graph, CUDA-event, `run_device`, end-to-end host, dispatch overhead, and memory values live in [stage1h-tuning.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1h-tuning.json).

---

## 5. Experimental `>48 KB` Dynamic-SMEM Evaluation

Candidate: `fp32_simt_d128_br64_bc64_w8_ovl_dynsmem_exp` (`production_enabled = false`) vs production `fp32_simt_d128_br32_bc32_w8_ovl_swz` (`33,792 B` static SMEM, `80 reg`, `local_bytes = 0`).

- **One-time `max_dynamic_shared_size_bytes` attribute setup:** `6.9 µs` (`non_causal`), `8.4 µs` (`causal`).
- **Measured resources (`sm_86`):** `requested_dyn_smem_bytes = 67,584 B`, `driver_reserved_smem_bytes = 1,024 B`, `max_optin_smem_bytes = 101,376 B`, `max_usable_dyn_smem_bytes = 100,352 B`, `regs_per_thread = 121`, **`local_bytes = 64` (register spill)**.

| Workload (`d=128`, `fp32_simt`) | Exp CG (µs) | Base CG (µs) | Δ% | 95% CI on `Δ` (µs) | Pass | Max Err |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| `short_low_cta_1x4x64x64_d128_f_a0` | `39.4` | `19.6` | `+101.8%` | `[+19.7, +20.1]` | `True` | `7.45e-08` |
| `medium_2x8x256x256_d128_f_a0` | `629.4` | `420.2` | `+49.8%` | `[+208.3, +210.0]` | `True` | `9.69e-08` |
| `medium_2x8x512x512_d128_f_a0` | `2457.5` | `1640.5` | `+49.9%` | `[+815.1, +823.9]` | `True` | `1.04e-07` |
| `medium_causal_2x8x512x512_d128_c_a0` | `1629.3` | `978.7` | `+67.3%` | `[+601.9, +688.7]` | `True` | `1.79e-07` |
| `long_2x8x1024x1024_d128_f_a0` | `10490.3` | `6803.4` | `+52.5%` | `[+3499.6, +3692.3]` | `True` | `1.08e-07` |
| `long_causal_2x8x1024x1024_d128_c_a0` | `5698.7` | `3544.2` | `+60.9%` | `[+2131.8, +2194.0]` | `True` | `2.38e-07` |
| `very_long_1x4x2048x2048_d128_f_a0` | `10451.5` | `6848.0` | `+51.7%` | `[+3493.5, +3651.8]` | `True` | `1.02e-07` |
| `rectangular_2x4x128x1024_d128_f_a0` | `658.2` | `449.3` | `+46.2%` | `[+190.2, +227.0]` | `True` | `9.31e-08` |
| `rectangular_2x4x1024x128_d128_f_a0` | `742.7` | `518.8` | `+43.1%` | `[+218.3, +246.0]` | `True` | `1.04e-07` |
| `decode_2x8x1x512_d128_f_a0` | `305.6` | `146.1` | `+109.7%` | `[+158.1, +195.1]` | `True` | `5.22e-08` |
| `prime_misaligned_2x4x131x97_d128_f_a1` | `151.3` | `87.7` | `+74.1%` | `[+62.0, +85.7]` | `True` | `8.94e-08` |

**Why it lost:** The `Br=64, Bc=64, W=8` overlaid dynamic-SMEM tile increases per-thread register demand enough to spill `64 B/thread` into local memory while also consuming `67,584 B` SMEM (restricting `sm_86` to `1` CTA/SM vs `2` CTAs/SM for `33,792 B`). It fails both the zero-spill gate and the `>=5%` improvement / `<=2%` regression gates.

**Verdict:** Reject promotion; do **not** add `>48 KB` dynamic-SMEM support to Python CUDA or C++20 `.dplan`/runner infrastructure.

---

## 6. Numerical Stress Suite — Supported Domain vs Low-Precision Limits

| Stress Case | `fp32_simt` (`2e-4`) | `tf32_tc` (`1e-3`) | `fp16_in32_tc` (`1e-3`) | `fp16_in16_tc` (`3e-3`) | Interpretation |
| --- | --- | --- | --- | --- | --- |
| `fp16_overflow_65500_finite` | `PASS` (`0.00`) | `FAIL` (`rel=1.37e-3`, `409/4224`) | `FAIL` (`rel=1.37e-3`, `395/4224`) | `PASS` (`rel=1.37e-3`, `0/4224`) | All finite; identical `89.93` abs error passes `3e-3` FP16 tol, fails `1e-3` tol |
| `fp16_overflow_65518_rounds_finite` | `PASS` (`0.00`) | `PASS` (`abs=14.0`) | `PASS` (`abs=14.0`) | `PASS` (`abs=14.0`) | `65,518` rounds to `65,504` (max finite FP16) |
| `fp16_overflow_65520_saturates_inf` | `PASS` (`0.00`) | `PASS` (`abs=16.0`) | `FAIL` (`4224/4224` non-finite) | `FAIL` (`4224/4224` non-finite) | Confirms FP16 round-to-nearest-even overflow boundary at `65,520` |
| `fp16_underflow_1e-5_subnormal` | `PASS` (`7.96e-13`) | `PASS` (`8.62e-10`) | `PASS` (`7.45e-09`) | `PASS` (`3.26e-08`) | Clean subnormal handling |
| `fp16_underflow_2e-8_ftz` | `PASS` (`8.88e-16`) | `PASS` (`1.92e-12`) | `PASS` (`7.69e-09`) | `PASS` (`9.62e-09`) | Below `2^-24` rounds toward zero without NaN |
| `high_variance_qk_std50` | `PASS` (`8.77e-05`) | `FAIL` (`abs=6.21e-2`, `8/33280`) | `FAIL` (`abs=6.21e-2`, `8/33280`) | `FAIL` (`abs=6.21e-2`, `1/33280`) | Finite, but 10-bit mantissa quantization shifts sharp softmax peaks |
| `extreme_dynamic_range_1e-4_1e4` | `PASS` (`0.00`) | `PASS` (`abs=3.95`, `rel=4.67e-4`) | `PASS` (`abs=3.95`, `rel=4.67e-4`) | `PASS` (`abs=3.95`, `rel=4.67e-4`) | Finite and within relative tolerances |
| `long_causal_s4096` | `PASS` (`6.15e-08`) | `PASS` (`1.32e-04`) | `PASS` (`1.32e-04`) | `PASS` (`1.74e-04`) | Stable online softmax over 4096 tokens |
| `empty_keys_sk0` | `PASS` (`0.00`) | `PASS` (`0.00`) | `PASS` (`0.00`) | `PASS` (`0.00`) | Zero-output edge case preserved |
| `misaligned_prime_131x97` (`a=1`) | `PASS` (`1.19e-07`) | `PASS` (`4.63e-04`) | `PASS` (`4.63e-04`) | `PASS` (`4.63e-04`) | Scalar unaligned fallback validated for both 4B and 2B offsets |

---

## 7. Proposed Policy (Not Applied to Production) & Unresolved Issues

From [stage1h-policy.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1h-policy.json):

- `status`: `PROPOSED_ONLY_NOT_APPLIED_TO_PRODUCTION`
- `production_dispatch_changes`: `[]` (Stage 1H-2 deterministic registry dispatch remains unchanged)
- `experimental_dynsmem_recommendation.decision`: `KEEP_EXPERIMENTAL_DO_NOT_PROMOTE`

Unresolved bottlenecks / candidate work for future stages (outside Stage 1H-3):

1. **Decode (`S_q = 1`) lacks a dedicated kernel:** Split-K / FlashDecoding-style execution is required before fused attention beats cuBLAS on single-query decode.
2. **FP32 SIMT `d=128` trails cuBLAS (`0.60x–0.80x`):** Any future `Br=64, Bc=64` attempt must first eliminate the `64 B/thread` register spill (e.g., smaller register footprint / `d`-split accumulator) before re-evaluating dynamic SMEM.
3. **Host-side `dispatch_attention()` latency (`24–162 µs`):** Already cached at compile time in `CudaBackend.__init__` and `export_execution_plan`, so it is NOT on the per-call execution path.
4. **Holdout manifest (`44` workloads) remains untouched:** Ready for Stage 1H-4 independent holdout evaluation whenever a new candidate configuration actually warrants promotion.
5. **Minor GPU clock drift during tuning start:** `tel_start` captured `1455 MHz / 61°C` before reaching `1852 MHz / 67°C` at `tel_end`; randomized paired blocks within each workload mitigate cross-block drift, but future sweeps can extend `_spin_boost` slightly before the first workload.
