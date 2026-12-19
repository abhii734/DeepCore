# DeepCore Stage 1H-4 — Independent Holdout & Dispatch Policy Validation Audit

## 1. Executive Summary

Stage 1H-4 independently evaluated the **frozen Stage 1H-3 dispatch policy** ([stage1h-policy.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1h-policy.json), SHA-256 `10fd2278f81ad17647f7fcfd7c8927d742dec977cfc64059f3c4a4e7a2f44017`) against the **previously untouched 44-workload Stage 1H-3 holdout** ([stage1h-holdout-manifest.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1h-holdout-manifest.json)) using [validate_stage1h_holdout.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/scripts/validate_stage1h_holdout.py).

Because Stage 1H-3 recommended `"production_dispatch_changes": []` and `"KEEP_EXPERIMENTAL_DO_NOT_PROMOTE"` for the `>48 KB` dynamic-SMEM SIMT candidate, the frozen Stage 1H-3 policy is **identical to Stage 1H-2 deterministic registry dispatch** (`1` production-enabled configuration per `(precision, io_dtype, head_dim)` cell; `12` production configs total).

Key outcomes on `NVIDIA GeForce RTX 2050` (`sm_86`, CC `8.6`, Driver `581.83`, CUDA Driver `13000`, CUDA Runtime `12090`, CuPy `14.2.0`):

- **Holdout independence verified:** `21` tuning shapes (`84` workloads) vs `11` prime/irregular holdout shapes (`44` workloads), **`0` overlapping `(B, H, S_q, S_k, d, causal)` tuples**, identical 4 isolated precision/input families (`fp32_simt`, `tf32_tc`, `fp16_in32_tc`, `fp16_in16_tc`).
- **Correctness & spills:** **`44/44` holdout workloads passed** the precision-specific FP64 NumPy correctness gate (`0` failures), **`44/44` compiled with `local_bytes = 0`**, and the Stage 1G/1H numerical stress suite recorded **`33` passed within declared domain, `7` expected low-precision limitations, `0` unexpected numerical failures**.
- **Does the Stage 1H-3 tuning behavior generalize to the untouched prime/irregular holdout?** **Yes:**
  - `tf32_tc` vs FP32 cuBLAS: **`9/11` wins, `2/11` losses, `0` ties** (`0.16x–5.69x`; wins every non-decode prime shape).
  - `fp16_in32_tc` vs FP32 cuBLAS: **`9/11` wins, `2/11` losses, `0` ties** (`0.34x–6.99x`; wins every non-decode prime shape).
  - `fp16_in16_tc` vs same-dtype **FP16** cuBLAS: **`9/11` wins, `2/11` losses, `0` ties** (`0.22x–4.06x`; wins every non-decode prime shape).
  - `fp32_simt` vs FP32 cuBLAS: **`3/11` wins, `6/11` losses, `2` ties** (`0.17x–1.86x`).
  - Across **every** family, `S_q = 1` prime decode (`decode_prime`) lost (`0/8` wins, `8/8` losses).
- **Policy regret:**
  - `within_registry_regret = 0 (single_candidate_per_cell; no alternative available)` on all `44` workloads because each `(precision, io_dtype, d)` cell has **exactly `1`** production-enabled validated configuration. This validates the deterministic mapping; it does **not** establish multi-candidate selection accuracy or global optimality.
  - **Diagnostic regret vs matching I/O-dtype materialized cuBLAS:** Aggregate sum-of-medians regret is `+2,277.9 µs` (`+36.2%`) for `fp32_simt`, `+284.1 µs` (`+8.7%`) for `tf32_tc`, `+145.6 µs` (`+7.1%`) for `fp16_in32_tc`, and `+193.2 µs` (`+10.8%`) for `fp16_in16_tc` — dominated by `decode_prime` and non-causal/rectangular `fp32_simt d=128`.
  - **I/O dtype vs computation precision distinction:** `tf32_tc` and `fp16_in32_tc` share **FP32 input/output dtype** with `cublasSgemmStridedBatched`, **not** FP32 SIMT computation precision (both quantize matmul operands to 10-bit mantissas). `fp16_in16_tc` matches **FP16 input/output dtype** with `cublasGemmStridedBatchedEx` (`CUBLAS_COMPUTE_32F`). Do not treat matching-I/O comparisons for Tensor Core modes as equal-precision kernel comparisons.
- **Promotion decision:** **`KEEP_STAGE_1H2_DETERMINISTIC_DISPATCH_NO_PROMOTION`**. Do **not** promote new dispatch rules or dynamic SMEM. Wait for explicit review before making any production dispatch changes.

> **Branch note:** When Stage 1H-4 began, the working tree was on clean `main` (`bfb023b`). We checked out `stage-1h-attention-dispatch` (`e80bbd2`, matching `origin/stage-1h-attention-dispatch`) to access the committed Stage 1H-3 artifacts. No commits, tags, pushes, resets, or rebases were executed.

> **Scope note:** All performance evidence applies strictly to `NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs, 4 GB VRAM, 1 MiB L2) under the recorded environment. Do not generalize to other GPUs or architectures.

---

## 2. Artifact Freeze & SHA-256 Hashes

Recorded prior to loading holdout workloads (also stored in [stage1h-holdout-audit.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1h-holdout-audit.json)):

- Branch / `HEAD`: `stage-1h-attention-dispatch` / `e80bbd23e704014d41f1375ebae1c76f0e4b97346e3be0eb74d7361aafea2f70`
- Stage 1G frozen tag (`stage-1g-tensor-core-frozen`): `46b3a74baa3e31cdab4183aac47bc58b06a9e444cbc28b92d15fb38165e0c639`

| File | SHA-256 |
| --- | --- |
| `benchmarks/results/stage1h-tuning-manifest.json` | `64a2c28058ac680b0a442ab7629368f4e557ecf91d0d6f1538b280ee620ea17b` |
| `benchmarks/results/stage1h-holdout-manifest.json` | `01a1615bc16c7048f6ae7912f09c615526681c1f39c5071a0cae2d6975b14842` |
| `benchmarks/results/stage1h-policy.json` *(frozen)* | `10fd2278f81ad17647f7fcfd7c8927d742dec977cfc64059f3c4a4e7a2f44017` |
| `benchmarks/results/stage1h-tuning.json` | `d694cbe648f8021361a00739733f1a5d5a4f20a4fc4472ddcae69084b7342c08` |
| `benchmarks/results/stage1h-experimental-dynsmem.json` | `8a18b3704c8375ba69ce91f4697acb2bb9ca3d28a5a73ec3b1ebd4119fbdff3c` |
| `scripts/autotune_attention.py` | `db801c69dd1fca863804ab51811e3d564753e069a81d4fd6a127fb43afd769fd` |
| `src/deepcore/backends/attention_registry.py` | `8352719783fbd5ba633a06e1d7f04d8a25fd8bc466e680214eefed26b1ab46ee` |
| `src/deepcore/backends/cuda_codegen.py` | `8e3905c30324bef7491c5c28e990b4adf852db812d158500cb69a56f108c7b61` |
| `src/deepcore/backends/cuda.py` | `190b010c23682c8c95143447ba3fe481b3ab77fe781349075696150ad5ed28ce` |
| `src/deepcore/cpp_runner.py` | `1cc7431ab3acff8e72c7ebc5b858dc4a1f9b3aaab84c0ab52880f20b4c1afd45` |
| `cpp/deepcore_runner.cpp` | `e5d2eb2cbd6918f8423a61838b497409980bd0f0403b954b4cdf566269bf97b8` |

---

## 3. Holdout Independence & Measurement Protocol

- Tuning manifest: `21` shapes, `84` workloads, seed `20261219`, `split = "tuning"`.
- Holdout manifest: `11` shapes, `44` workloads, seed `20261219`, `split = "holdout"`.
- Overlapping `(B, H, S_q, S_k, d, causal)` tuples: **`0`**.
- Families in both manifests: `["fp16_in16_tc", "fp16_in32_tc", "fp32_simt", "tf32_tc"]`.
- Holdout shapes (all irregular/prime, odd/non-power-of-two head counts, including `align=1` misaligned causal prime):
  - `(1, 7, 193, 193, 32, False)` (`prime_odd_h`), `(2, 5, 613, 613, 32, True)` (`prime_causal`)
  - `(1, 9, 353, 499, 64, False)` (`rect_prime`), `(2, 6, 733, 733, 64, True)` (`prime_causal`), `(1, 5, 1, 769, 64, False)` (`decode_prime`)
  - `(1, 11, 281, 281, 128, False)` (`prime_odd_h`), `(2, 5, 643, 419, 128, False)` (`rect_prime`), `(1, 7, 991, 991, 128, False)` (`long_prime`), `(2, 5, 823, 823, 128, True)` (`long_prime_causal`), `(1, 9, 1, 1291, 128, False)` (`decode_prime`), `(1, 7, 379, 251, 128, True, align=1)` (`prime_misaligned_causal`)
- Randomization / bootstrap: `40` randomized paired CUDA Graph blocks per workload, `order_seed = 20261221`, `bootstrap_seed = 19002`, `5,000` paired-block resamples.
- Telemetry (start → end, after `600 ms` spin-boost settle):
  - Start: `58°C, 1455 MHz SM, 7001 MHz mem, P0, 7% util, 13.74 W`
  - End: `62°C, 1852 MHz SM, 7001 MHz mem, P0, 77% util, 17.68 W`
- Dispatch overhead (`dispatch_attention()`): `min = 32.2 µs`, `median = 56.6 µs`, `max = 97.8 µs` (cached at compile time, not on the per-call execution path).
- Separate channels retained in [stage1h-holdout-results.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1h-holdout-results.json): normalized CUDA Graph, unnormalized replay duration, CUDA-event `run_allocated`, `run_device`, end-to-end host `run()`, dispatch overhead, and memory accounting. Note that `pool_used_bytes` reflects **both** fused buffers and materialized `scores`/`probs`/`mat_out` tensors allocated concurrently in the benchmark harness, whereas `planned_fused_bytes` vs `score_plus_probs_bytes` isolates the buffer-size reduction (e.g., `long_prime_1x7x991x991_d128`: `S+P = 52.45 MiB` → `planned = 3.39 MiB` in FP32, `26.22 MiB` → `1.69 MiB` in FP16).

---

## 4. Results by Family & Regime (Matching I/O-Dtype Baselines)

Speedup = `baseline_median_us / fused_median_us`. Regret below is `fused_median_us - min(fused_median_us, matching_io_dtype_cublas_median_us)`.

> **Precision caveat:** `tf32_tc` and `fp16_in32_tc` match the **FP32 I/O dtype** of `cublasSgemmStridedBatched`, not its FP32 SIMT computation precision. `fp16_in16_tc` matches the **FP16 I/O dtype** of `cublasGemmStridedBatchedEx` (`CUBLAS_COMPUTE_32F`).

| Family (Matching I/O-Dtype Baseline) | Wins | Losses | Ties | Speedup Range | Sum Fused (µs) | Sum Mat (µs) | Sum Oracle (µs) | Regret vs cuBLAS | `within_registry_regret`* |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `fp32_simt` (`FP32` I/O & SIMT) | `3` | `6` | `2` | `0.17x–1.86x` | `8,568.5` | `7,440.3` | `6,290.6` | `+2,277.9 µs (+36.2%)` | `0 (single_candidate_per_cell)` |
| `tf32_tc` (`FP32` I/O; TC MMA) | `9` | `2` | `0` | `0.16x–5.69x` | `3,560.6` | `7,740.3` | `3,276.5` | `+284.1 µs (+8.7%)` | `0 (single_candidate_per_cell)` |
| `fp16_in32_tc` (`FP32` I/O; TC MMA) | `9` | `2` | `0` | `0.34x–6.99x` | `2,208.0` | `7,810.7` | `2,062.4` | `+145.6 µs (+7.1%)` | `0 (single_candidate_per_cell)` |
| `fp16_in16_tc` (`FP16` I/O; FP32 accum) | `9` | `2` | `0` | `0.22x–4.06x` | `1,986.0` | `3,899.7` | `1,792.8` | `+193.2 µs (+10.8%)` | `0 (single_candidate_per_cell)` |

\*`within_registry_regret = 0 (single_candidate_per_cell; no alternative available)`.

| Regime | Workloads | Wins | Losses | Ties | Max Regret vs Same-Dtype cuBLAS (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `decode_prime` | `8` | `0` | `8` | `0` | `226.5` |
| `long_prime` | `4` | `3` | `1` | `0` | `1,150.5` |
| `long_prime_causal` | `4` | `3` | `0` | `1` | `0.0` |
| `prime_causal` | `8` | `8` | `0` | `0` | `0.0` |
| `prime_misaligned_causal` (`a=1`) | `4` | `3` | `1` | `0` | `26.7` |
| `prime_odd_h` | `8` | `7` | `1` | `0` | `202.2` |
| `rect_prime` | `8` | `6` | `1` | `1` | `439.8` |

### All 12 Losses (CI Strictly Above 0) + 2 Ties

| Workload | Fused (µs) | Mat (µs) | Speedup | Δ% | 95% CI on `Δ` (µs) | Regret vs cuBLAS |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `fp32_simt_decode_prime_1x5x1x769_d64_f_a0` | `152.7` | `26.2` | `0.17x` | `+484.0%` | `[+126.3, +127.0]` | `+126.5 µs (+483.5%)` |
| `tf32_tc_decode_prime_1x5x1x769_d64_f_a0` | `160.6` | `26.1` | `0.16x` | `+515.5%` | `[+134.1, +134.9]` | `+134.5 µs (+514.9%)` |
| `fp16_in32_tc_decode_prime_1x5x1x769_d64_f_a0` | `77.8` | `26.7` | `0.34x` | `+191.6%` | `[+50.7, +51.4]` | `+51.0 µs (+191.0%)` |
| `fp16_in16_tc_decode_prime_1x5x1x769_d64_f_a0` | `69.8` | `15.6` | `0.22x` | `+347.6%` | `[+53.9, +54.6]` | `+54.3 µs (+348.6%)` |
| `fp32_simt_decode_prime_1x9x1x1291_d128_f_a0` | `351.2` | `124.7` | `0.36x` | `+181.6%` | `[+223.8, +229.3]` | `+226.5 µs (+181.6%)` |
| `tf32_tc_decode_prime_1x9x1x1291_d128_f_a0` | `275.7` | `126.1` | `0.46x` | `+118.0%` | `[+147.2, +151.0]` | `+149.6 µs (+118.7%)` |
| `fp16_in32_tc_decode_prime_1x9x1x1291_d128_f_a0` | `219.3` | `124.8` | `0.57x` | `+75.5%` | `[+93.1, +95.9]` | `+94.5 µs (+75.8%)` |
| `fp16_in16_tc_decode_prime_1x9x1x1291_d128_f_a0` | `209.2` | `70.2` | `0.34x` | `+197.2%` | `[+137.5, +139.7]` | `+139.0 µs (+197.9%)` |
| `fp32_simt_prime_odd_h_1x11x281x281_d128_f_a0` | `522.0` | `319.9` | `0.61x` | `+32.7%` | `[+95.1, +198.0]` | `+202.2 µs (+63.2%)` |
| `fp32_simt_rect_prime_2x5x643x419_d128_f_a0` | `1162.7` | `722.9` | `0.62x` | `+61.7%` | `[+434.3, +655.7]` | `+439.8 µs (+60.8%)` |
| `fp32_simt_long_prime_1x7x991x991_d128_f_a0` | `2903.7` | `1753.3` | `0.60x` | `+65.4%` | `[+1007.2, +1240.0]` | `+1150.5 µs (+65.6%)` |
| `fp32_simt_prime_misaligned_causal_1x7x379x251_d128_c_a1` | `238.1` | `211.4` | `0.89x` | `+12.8%` | `[+20.5, +29.1]` | `+26.7 µs (+12.6%)` |
| `fp32_simt_rect_prime_1x9x353x499_d64_f_a0` *(tie)* | `478.9` | `373.1` | `0.78x` | — | `[-0.9, +72.2]` | `+105.8 µs` |
| `fp32_simt_long_prime_causal_2x5x823x823_d128_c_a0` *(tie)* | `1485.8` | `1746.7` | `1.18x` | — | `[-299.3, +153.2]` | `0.0 µs` |

### Resource Observations (Holdout NVRTC Attributes)
All `12` production configs retained `local_bytes = 0` and `arch_performance_validated = true` on `sm_86`. On causal variants (`tf32_tc_d32` and `tf32_tc_d128`), slight register variations were observed relative to Stage 1H-3 non-causal variants (`96` vs `102` regs for `d=32`; `132` vs `130` regs for `d=128`; same static SMEM `18,432 B` and `42,240 B`).

---

## 5. Classified Numerical Stress Results

- `PASSED_WITHIN_DECLARED_DOMAIN`: **`33`** (all `10` `fp32_simt` cases, `empty_keys_sk0`, `fp16_underflow_1e-5_subnormal`, `fp16_underflow_2e-8_ftz`, `extreme_dynamic_range_1e-4_1e4`, `long_causal_s4096`, `misaligned_prime_131x97`, `fp16_overflow_65518_rounds_finite`, and `fp16_overflow_65500_finite` for `fp16_in16_tc`).
- `EXPECTED_LOW_PRECISION_LIMITATION`: **`7`**:
  - `fp16_overflow_65520_saturates_inf` (`fp16_in32_tc`, `fp16_in16_tc`): `4224/4224` non-finite (exact IEEE-754 FP16 round-to-nearest-even overflow boundary at `65,520`).
  - `fp16_overflow_65500_finite` (`tf32_tc`, `fp16_in32_tc`): finite, `max_rel_error = 1.37e-3 > 1e-3` tolerance (`max_abs_error = 89.93`).
  - `high_variance_qk_std50` (`tf32_tc`, `fp16_in32_tc`, `fp16_in16_tc`): finite, `max_rel_error = 5.20e-2` (`max_abs_error = 0.0621`) due to 10-bit mantissa rounding prior to softmax exponentiation.
- `UNEXPECTED_NUMERICAL_FAILURE`: **`0`**.

---

## 6. Promotion Decision & Unresolved Limitations

- **Decision:** `KEEP_STAGE_1H2_DETERMINISTIC_DISPATCH_NO_PROMOTION`. The frozen Stage 1H-3 policy (`production_dispatch_changes: []`) generalizes cleanly on correctness (`44/44`), zero spills (`44/44`), and regime performance structure (Tensor Core attention wins `27/27` non-decode holdout workloads; `S_q = 1` decode loses `8/8` across all families; `fp32_simt d=128` loses non-causal/rectangular/prime shapes).
- **Unresolved limitations (future work, outside Stage 1H-4):**
  1. Single-query decode (`S_q = 1`) still lacks a split-K / FlashDecoding kernel and loses `0.16x–0.57x` on holdout `decode_prime`.
  2. `fp32_simt d=128` non-causal/rectangular/prime shapes remain slower than materialized FP32 cuBLAS (`0.60x–0.89x`).
  3. Only `1` production-enabled candidate exists per `(precision, io_dtype, head_dim)` cell; multi-candidate empirical dispatch only becomes meaningful once additional zero-spill validated kernels (e.g., decode or improved `d=128` SIMT) are added.
  4. Experimental `>48 KB` dynamic-SMEM SIMT stays excluded (`64 B/thread` spill, `11/11` regressions in Stage 1H-3).
  5. Clock ramp from `1455 MHz` (`tel_start`) to `1852 MHz` (`tel_end`) persisted even with `600 ms` warmup because RTX 2050 laptop GPU throttles back down briefly during the Python compile/reference step before the timing loop; randomized paired blocks within each workload remain the primary drift mitigation.
  6. Results are scoped solely to `NVIDIA GeForce RTX 2050` (`sm_86`).
