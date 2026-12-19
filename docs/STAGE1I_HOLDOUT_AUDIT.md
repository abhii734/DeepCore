# DeepCore Stage 1I-4 — Independent FlashDecoding Runtime Validation & Holdout Audit

Read-only independent validation of the frozen Stage 1I-3C split-K FlashDecoding runtime (`CudaBackend`, `MemoryPlan`, standalone C++20 `deepcore_runner`, and `.dplan` exporter) on **14 brand-new disjoint workload shapes** (`28` total workloads across `fp32_simt` and `fp16_in16`) plus edge/overflow/isolation/reuse/negative tests on `NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs).

**No source file, policy parameter, precision rule, or production dispatcher was modified.** All six split-K configurations remain `production_enabled = False` and `holdout_validated = False`. No commits, tags, pushes, resets, rebases, or promotions were performed.

---

## 1. Frozen Source & Policy Fingerprints

Verified identical before and after holdout execution (and again after `scripts/check.py --cuda`):

- Base branch / commit: `stage-1i-decode-attention` / `040d9fcc10ee33f4f6cc0bd14d3f1ebfa7ec4ef636a660e7396d7976bc2be834`
- Stage 1G frozen tag commit: `46b3a74baa3e31cdab4183aac47bc58b06a9e444cbc28b92d15fb38165e0c639`
- Working-tree diff SHA-256 (`git diff 040d9fc`, `123,669 B`): `e6cae490c076392e54f69f9abeb5d1be9918fb1cd9d33a81f7ad2ce7fe904533`
- Frozen policy: `{"max_splits":16,"min_keys_per_split":32,"rounding":"ceil","target_ctas_per_sm":5}`
- Frozen policy SHA-256: **`555eef01a7c84677d714b3f666d8ccd145656cbde6dd226661d1accc7ed224aa`**

| Artifact / File | SHA-256 |
| --- | --- |
| `src/deepcore/backends/attention_registry.py` | `7f1181db56aa72766ee099fed35212cc4822201f25001f2fa12239b245fde2f4` |
| `src/deepcore/backends/cuda_codegen.py` | `5fae78922df0411c81e476e487f4df7efe837cbe61e87f08b4611ae2c85f0d54` |
| `src/deepcore/backends/cuda.py` | `bd37bc3a79857f7af0c7c0da908cd26d59ba2c0e7f2f01f16deda0d91aafc311` |
| `src/deepcore/memory.py` | `593388cb63d8c8e0411bd879158ca90c18e06a27e0326f04d54ff330fdbe6e70` |
| `src/deepcore/cpp_runner.py` | `154a820cab8c9a8e1999fd26847f942f64d49cd28016c707deeb29de833e0b1e` |
| `cpp/deepcore_runner.cpp` | `04ced32af677753922f97c1995a48580e5fad97cf3d1171251a2939e6b402285` |
| `src/deepcore/ir.py` | `140ce8a2b375bc6e073ffd049a32b781b505d91b801e24ecd9645f5c0fdc4c2c` |
| `src/deepcore/builder.py` | `9553e68da8c8eeee6e5c3338d7e85bb13246463485d36f0a0f29df0bcf49b4ba` |
| `src/deepcore/evaluate.py` | `db485042639490de54f3e2ca806e37faadd45363fa315eb3dae6983319ec1563` |
| `benchmarks/results/stage1i-splitk.json` | `a691e3f10327646a34937454b8fb6a699abe6790eacd337150563b3708b60364` |
| `benchmarks/results/stage1i-split-calibration.json` | `2448032a44d703961629059f31ec94090e03c30f57f1db171a975f9b68b21dc9` |
| `benchmarks/results/stage1i-runtime-integration.json` | `1ef0203fcbb1e39750ee081b24be3a212cf3874b4e2bc02c607a1f420725142c` |
| `benchmarks/results/stage1i-runtime-ncu.json` | `712dc471c421e49d0608c58480d1875d869d2c32523f8a5e7cd6678b8d9de9da` |

---

## 2. Independent Holdout Manifest & Disjointness Proof

Script: [validate_stage1i_holdout.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/scripts/validate_stage1i_holdout.py) · Manifest (created prior to timing): [stage1i-holdout-manifest.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i-holdout-manifest.json) · Raw results: [stage1i-holdout-results.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i-holdout-results.json) · Audit summary: [stage1i-holdout-audit.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i-holdout-audit.json).

Seeds: `manifest_seed=20261240`, `data_seed=20261241`, `order_seed=20261242`, `bootstrap_seed=19040`, `bootstrap_resamples=5000`.

- **`14` new `(B, H, S_k, d)` shapes**, **`0` tuple overlaps** and **`0` `S_k` overlaps** against all prior Stage 1I-2, Stage 1I-3B, and Stage 1I-3C benchmark/correctness lengths (`{0, 1, 5, 17, 33, 37, 64, 65, 97, 128, 129, 193, 256, 257, 512, 517, 521, 769, 1024, 1291, 2048, 4096, 4099}`).
- Coverage: `d ∈ {32, 64, 128}`, `B*H ∈ {1, 3, 6, 7, 10, 11, 12, 13, 20, 24}` (deliberately extending outside calibration range `{4, 5, 8, 9, 16}`), prime/irregular/medium/long `S_k ∈ [199, 6143]`, non-causal, full KV-cache causal decode (`offset = S_k - 1`), and partial positive causal decode (`offset = 600` on `997`, `offset = 1200` on `1777`).

---

## 3. Correctness, Parity, Workspace Reuse & Negative Tests

### Summary

- **Holdout workloads (`28/28`):** `0` FP64 reference failures (`max_abs_err`: `4.66e-09`–`1.49e-08` FP32; `6.15e-06`–`2.98e-05` FP16-in16), `0` Python/C++20 parity failures (matching `config_id`, `num_splits`, `workspace_bytes`, `causal_offset`, output dtype, and numerical values), `0` workspace allocation violations (`allocs=1` before and after all warmup/graph/event/host calls).
- **Precision & causal isolation:** `causal_omit_none_stays_stage1f = True`, `tf32_stays_stage1g = True`, `fp16_in32_stays_stage1g = True`.
- **Workspace reuse & aliasing:** Multi-node sequential decode graph (`d=32 → 128 → 64`) shared a single `buffer_id=0` at peak aligned size (`allocs=1`, pointer unchanged across 5 repeats, zero corruption). Cross-graph `workspace_pool` (`3x311 d32 → 10x1777 d128 → 6x1483 d64`) allocated `[1, 1, 0]` buffers cleanly.
- **Standalone C++20 executable negative tests against fresh holdout `.dplan`:** `8/8` rejected (`ws_bad_dtype`, `ws_raw_gt_aligned`, `ws_bad_align`, `sm_tf32_rejected`, `sm_fp16_in32_rejected`, `sm_overlap_po_pm`, `sm_oob_pl`, `sm_bad_offset`).

### Edge & Numerical Stress Classification (`0` unexpected failures)

| Case | `s` | WS (B) | `s=1` Direct OK | C++ Parity | Classification | `max_abs_err` vs FP64 |
| --- | ---: | ---: | --- | --- | --- | ---: |
| `edge_bh0_sk137_d64` | `1` | `0` | `True` | `True` | `passed_within_domain` | `0.0` |
| `edge_sk0_d128` | `1` | `0` | `True` | `True` | `passed_within_domain` | `0.0` |
| `edge_sk1_d32_cv_off0` | `1` | `0` | `True` | `True` | `passed_within_domain` | `0.0` |
| `edge_sk31_d64_nc` | `1` | `0` | `True` | `True` | `passed_within_domain` | `5.96e-08` |
| `edge_cv_explicit_zero_d64` | `1` | `0` | `True` | `True` | `passed_within_domain` | `0.0` |
| `edge_fp16_subnormal_1e5` | `4` | `3,584` | `True` | `True` | `passed_within_domain` | `2.97e-08` |
| `edge_fp16_ftz_2e8` | `4` | `3,584` | `True` | `True` | `passed_within_domain` | `4.80e-09` |
| `edge_fp16_dyn_range` | `4` | `3,584` | `True` | `True` | `passed_within_domain` | `0.0` |
| `edge_fp16_highvar_std50` | `4` | `3,584` | `True` | `True` | `expected_low_precision_limit` | `0.0` |
| `edge_fp16_65518` | `2` | `1,280` | `True` | `True` | `passed_within_domain` | `0.0` |
| `edge_fp16_65520_ovf` | `2` | `1,280` | `True` | `True` | `expected_fp16_overflow` | `n/a` (non-finite preserved) |
| `edge_fp32_extreme_logits` | `4` | `6,656` | `True` | `True` | `passed_within_domain` | `0.0` |

Note: `edge_fp16_highvar_std50` remained finite and exact on this seed/shape (`0.0` max abs err), while remaining classified under the declared FP16 high-variance precision caveat. `edge_fp16_65520_ovf` preserved non-finite output in both Python and C++.

---

## 4. Holdout Performance Results (`40` Paired CUDA Graph Blocks, `k_reps=20`, 5,000-Resample Bootstrap)

### Family Aggregates

| Family | vs Stage 1F/1G Baseline (W/T/L) | Geomean vs Baseline (Range) | vs Matching-I/O cuBLAS (W/T/L) | Geomean vs cuBLAS (Range) | Correctness / Parity / WS Failures |
| --- | --- | --- | --- | --- | --- |
| **`fp32_simt`** (`14`) | **`14/0/0`** | **`4.53×`** (`1.99×–16.74×`) | **`13/0/1`** | **`1.17×`** (`0.94×–2.20×`) | `0 / 0 / 0` |
| **`fp16_in16`** (`14`) | **`14/0/0`** | **`3.82×`** (`1.84×–13.11×`) | **`12/0/2`** | **`1.10×`** (`0.59×–1.54×`) | `0 / 0 / 0` |

### Complete Per-Workload Results

Materialized cuBLAS uses exact `valid_k = min(S_k, causal_offset + 1)` softmax masking for causal workloads while preserving the same I/O dtype (`float32` vs `float16`). All `ws_alloc_count` values were `1` before and after execution.

| Family | Shape (`S_q=1`) | `s` | CTAs | Tot (µs) | Part (µs) | Mrg (µs) | Base (µs) | cuBLAS (µs) | vs Base | vs cuBLAS | 95% CI `Δ_mat` (µs) | WS (B) | `ev_pre` (ms) | `ev_dev` (ms) | `e2e` (ms) | C++ (ms) | Setup (ms) | `max_abs` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32_simt` | `ho_1x3x1x311_d32_nc` | `8` | `24` | `6.9` | `5.2` | `2.4` | `34.3` | `8.6` | `5.01×` (W) | `1.25×` (W) | `[-1.8, -1.3]` | `3,584` | `0.068` | `0.153` | `0.563` | `0.0127` | `0.5` | `1.12e-08` |
| `fp32_simt` | `ho_1x7x1x613_d32_cv` | `16` | `112` | `14.4` | `11.4` | `4.4` | `88.9` | `18.9` | `6.18×` (W) | `1.31×` (W) | `[-4.6, -4.2]` | `15,360` | `0.084` | `0.342` | `1.032` | `0.0261` | `488.4` | `1.12e-08` |
| `fp32_simt` | `ho_3x4x1x1531_d32_nc` | `8` | `96` | `49.8` | `48.0` | `3.0` | `179.1` | `52.3` | `3.59×` (W) | `1.05×` (W) | `[-2.5, -2.3]` | `13,312` | `0.128` | `0.136` | `1.608` | `0.0553` | `0.6` | `7.45e-09` |
| `fp32_simt` | `ho_1x11x1x199_d64_nc` | `4` | `44` | `14.9` | `12.8` | `3.1` | `58.1` | `18.4` | `3.89×` (W) | `1.23×` (W) | `[-3.6, -3.3]` | `11,776` | `0.137` | `0.237` | `1.041` | `0.0224` | `0.7` | `1.49e-08` |
| `fp32_simt` | `ho_1x3x1x997_d64_cv_mid` | `16` | `48` | `10.8` | `7.9` | `4.4` | `151.8` | `23.8` | `14.05×` (W) | `2.20×` (W) | `[-13.1, -12.9]` | `12,800` | `0.128` | `0.182` | `1.115` | `0.0168` | `0.4` | `1.12e-08` |
| `fp32_simt` | `ho_1x13x1x1601_d64_nc` | `8` | `104` | `104.0` | `102.6` | `3.6` | `312.3` | `106.7` | `3.00×` (W) | `1.03×` (W) | `[-3.0, -2.4]` | `27,648` | `0.165` | `0.156` | `3.383` | `0.1092` | `0.5` | `9.31e-09` |
| `fp32_simt` | `ho_2x6x1x3001_d64_cv` | `8` | `96` | `175.3` | `173.9` | `3.6` | `575.3` | `185.3` | `3.28×` (W) | `1.06×` (W) | `[-10.2, -9.4]` | `25,600` | `0.252` | `0.224` | `5.665` | `0.1823` | `0.3` | `5.82e-09` |
| `fp32_simt` | `ho_3x8x1x384_d64_nc` | `4` | `96` | `48.5` | `47.0` | `2.7` | `128.0` | `50.0` | `2.64×` (W) | `1.03×` (W) | `[-1.6, -1.4]` | `25,600` | `0.127` | `0.131` | `1.414` | `0.0532` | `0.4` | `1.49e-08` |
| `fp32_simt` | `ho_1x6x1x1483_d128_cv` | `16` | `96` | `90.6` | `88.1` | `4.4` | `337.1` | `96.3` | `3.72×` (W) | `1.06×` (W) | `[-5.9, -5.1]` | `50,176` | `0.126` | `0.123` | `2.546` | `0.0973` | `547.8` | `9.31e-09` |
| `fp32_simt` | `ho_1x7x1x2503_d128_nc` | `16` | `112` | `172.1` | `169.0` | `4.5` | `664.6` | `181.1` | `3.86×` (W) | `1.05×` (W) | `[-9.8, -8.6]` | `58,368` | `0.234` | `0.259` | `4.997` | `0.1761` | `0.3` | `7.45e-09` |
| `fp32_simt` | `ho_2x5x1x1777_d128_cv_mid` | `8` | `80` | `118.5` | `116.7` | `3.7` | `279.3` | `181.2` | `2.36×` (W) | `1.53×` (W) | `[-63.0, -62.4]` | `41,984` | `0.179` | `0.251` | `5.430` | `0.1243` | `0.5` | `1.12e-08` |
| `fp32_simt` | `ho_1x3x1x3571_d128_nc` | `16` | `48` | `108.0` | `104.9` | `3.9` | `933.5` | `116.0` | `8.65×` (W) | `1.07×` (W) | `[-8.9, -7.6]` | `25,088` | `0.167` | `0.234` | `3.031` | `0.1116` | `0.5` | `7.45e-09` |
| `fp32_simt` | `ho_2x10x1x750_d128_nc` | `4` | `80` | `146.5` | `144.6` | `3.5` | `291.3` | `150.9` | `1.99×` (W) | `1.03×` (W) | `[-4.6, -3.9]` | `41,984` | `0.178` | `0.241` | `4.146` | `0.1516` | `0.5` | `1.49e-08` |
| `fp32_simt` | **`ho_1x1x1x6143_d128_cv`** *(loss)* | `16` | `16` | `79.6` | `77.5` | `4.1` | `1332.1` | `74.9` | `16.74×` (W) | **`0.94×` (L)** | `[+4.3, +4.9]` | `8,704` | `0.144` | `0.246` | `2.057` | `0.0860` | `0.5` | `4.66e-09` |
| `fp16_in16` | `ho_1x3x1x311_d32_nc` | `8` | `24` | `7.3` | `5.5` | `2.8` | `20.6` | `8.4` | `2.83×` (W) | `1.16×` (W) | `[-1.2, -1.0]` | `3,584` | `0.063` | `0.273` | `0.855` | `0.0120` | `0.6` | `1.50e-05` |
| `fp16_in16` | `ho_1x7x1x613_d32_cv` | `16` | `112` | `10.7` | `7.7` | `4.1` | `52.0` | `14.8` | `4.84×` (W) | `1.38×` (W) | `[-4.1, -4.0]` | `15,360` | `0.031` | `0.141` | `0.819` | `0.0162` | `0.4` | `1.73e-05` |
| `fp16_in16` | **`ho_3x4x1x1531_d32_nc`** *(loss)* | `8` | `96` | `38.0` | `35.9` | `3.3` | `121.4` | `34.5` | `3.20×` (W) | **`0.91×` (L)** | `[+3.2, +3.7]` | `13,312` | `0.046` | `0.063` | `0.828` | `0.0440` | `0.4` | `1.52e-05` |
| `fp16_in16` | `ho_1x11x1x199_d64_nc` | `4` | `44` | `12.7` | `10.9` | `4.9` | `28.7` | `13.7` | `2.25×` (W) | `1.08×` (W) | `[-1.5, -0.6]` | `11,776` | `0.081` | `0.317` | `2.436` | `0.0174` | `0.5` | `2.98e-05` |
| `fp16_in16` | `ho_1x3x1x997_d64_cv_mid` | `16` | `48` | `12.5` | `9.5` | `5.5` | `68.7` | `16.6` | `5.47×` (W) | `1.32×` (W) | `[-4.7, -3.8]` | `12,800` | `0.106` | `0.252` | `2.786` | `0.0292` | `4.2` | `1.39e-05` |
| `fp16_in16` | `ho_1x13x1x1601_d64_nc` | `8` | `104` | `59.3` | `59.0` | `6.4` | `171.5` | `69.5` | `2.89×` (W) | `1.17×` (W) | `[-10.8, -7.4]` | `27,648` | `0.113` | `0.194` | `6.707` | `0.0732` | `4.8` | `1.16e-05` |
| `fp16_in16` | `ho_2x6x1x3001_d64_cv` | `8` | `96` | `98.9` | `97.4` | `8.5` | `283.8` | `111.8` | `2.87×` (W) | `1.13×` (W) | `[-14.5, -11.0]` | `25,600` | `0.148` | `0.207` | `10.723` | `0.1116` | `0.6` | `1.09e-05` |
| `fp16_in16` | `ho_3x8x1x384_d64_nc` | `4` | `96` | `30.4` | `28.3` | `4.0` | `57.5` | `33.5` | `1.89×` (W) | `1.10×` (W) | `[-3.6, -2.7]` | `25,600` | `0.111` | `0.353` | `4.287` | `0.0430` | `1.3` | `2.97e-05` |
| `fp16_in16` | `ho_1x6x1x1483_d128_cv` | `16` | `96` | `48.5` | `46.3` | `3.6` | `241.8` | `52.2` | `4.98×` (W) | `1.08×` (W) | `[-4.0, -3.3]` | `50,176` | `0.061` | `0.075` | `0.807` | `0.0543` | `1.8` | `1.44e-05` |
| `fp16_in16` | `ho_1x7x1x2503_d128_nc` | `16` | `112` | `88.7` | `86.2` | `3.1` | `393.2` | `96.0` | `4.43×` (W) | `1.08×` (W) | `[-7.4, -6.9]` | `58,368` | `0.123` | `0.115` | `1.401` | `0.0951` | `0.2` | `9.55e-06` |
| `fp16_in16` | `ho_2x5x1x1777_d128_cv_mid` | `8` | `80` | `62.1` | `60.1` | `2.7` | `198.6` | `95.4` | `3.20×` (W) | `1.54×` (W) | `[-33.6, -33.4]` | `41,984` | `0.075` | `0.091` | `1.433` | `0.0686` | `0.2` | `1.51e-05` |
| `fp16_in16` | `ho_1x3x1x3571_d128_nc` | `16` | `48` | `58.1` | `55.7` | `3.0` | `557.7` | `63.7` | `9.59×` (W) | `1.10×` (W) | `[-5.7, -5.2]` | `25,088` | `0.094` | `0.088` | `0.983` | `0.0635` | `0.2` | `7.57e-06` |
| `fp16_in16` | `ho_2x10x1x750_d128_nc` | `4` | `80` | `75.7` | `74.1` | `1.8` | `139.6` | `80.7` | `1.84×` (W) | `1.07×` (W) | `[-5.2, -5.0]` | `41,984` | `0.092` | `0.094` | `1.322` | `0.0819` | `0.2` | `2.06e-05` |
| `fp16_in16` | **`ho_1x1x1x6143_d128_cv`** *(loss)* | `16` | `16` | `74.9` | `72.1` | `3.0` | `982.6` | `44.0` | `13.11×` (W) | **`0.59×` (L)** | `[+30.6, +31.3]` | `8,704` | `0.093` | `0.265` | `0.713` | `0.0819` | `0.2` | `6.15e-06` |

### Every Regression vs Matching-I/O cuBLAS Analyzed (Exact Paired 95% CIs)

All three cases used `40` randomized paired CUDA Graph blocks (`k_reps=20`, 5,000-resample bootstrap, `bootstrap_seed=19040`). Measurements are unmodified from `stage1i-holdout-results.json` (`0a9cde622dea9cd675969f84cbb1cbee9fec9c27c051b5bf5ab9b14bbf89c076`).

| Family & Shape | `bh` / `S_k` / `d` / `s` / CTAs | Cand (µs) | cuBLAS (µs) | Ratio vs cuBLAS | `Δ_med` vs cuBLAS (µs, %) | Exact 95% CI vs cuBLAS (µs) | Pairs (W/L/T) | Base (µs) | Ratio vs Base | Exact 95% CI vs Base (µs) | Root Cause |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | --- | --- |
| `fp32_simt` · `ho_1x1x1x6143_d128_cv` | `1` / `6143` / `128` / `16` / `16` | `79.564798` | `74.931198` | `0.941763×` | `+4.659203` (`+6.2180%`) | `[+4.300797, +4.941604]` | `0/40/0` | `1332.070446` | `16.741957×` | `[-1252.691224, -1251.948810]` | `max_splits=16` caps `bh=1` to `1 CTA/SM` (`8.30%` active warps) |
| `fp16_in16` · `ho_3x4x1x1531_d32_nc` | `12` / `1531` / `32` / `8` / `96` | `37.987199` | `34.454399` | `0.907000×` | `+3.480001` (`+10.1003%`) | `[+3.174400, +3.683999]` | `2/38/0` | `121.445596` | `3.197014×` | `[-83.458400, -83.193605]` | Scalar 16-bit per-key loop overhead (`63.49%` DRAM, `32.82%` issue active) |
| `fp16_in16` · `ho_1x1x1x6143_d128_cv` | `1` / `6143` / `128` / `16` / `16` | `74.924800` | `43.971200` | `0.586871×` | `+30.918398` (`+70.3151%`) | `[+30.622400, +31.284799]` | `0/40/0` | `982.628012` | `13.114857×` | `[-908.022422, -907.500795]` | `max_splits=16` caps `bh=1` to `1 CTA/SM` (`8.29%` active warps) |

Stage 1I-4 JSON artifact SHA-256 digests (preserved unmodified):
- `stage1i-holdout-manifest.json`: `3341dfe2e405400df973941b55c6d0577b5894ff3d5670ab11d02dca51be2057`
- `stage1i-holdout-results.json`: `0a9cde622dea9cd675969f84cbb1cbee9fec9c27c051b5bf5ab9b14bbf89c076`
- `stage1i-holdout-audit.json`: `be78e054bdf8724a235ffb8305cc5c783ad541663604e4bf9e80f84211864cde`
- `stage1i-holdout-ncu.json`: `d8a4ef6444ee7c34fb5d1e692d5db7603e9aba20c39d5fbda69a5d3ed8ee1649`

---

## 5. Nsight Compute Diagnostic Profiles (`ncu` 2026.4.1, `--clock-control none --cache-control none`)

Summary: [stage1i-holdout-ncu.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i-holdout-ncu.json) · [stage1i-holdout-ncu.csv](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i-holdout-ncu.csv) (all 6 raw `ncu_1i4_*.csv` files preserved under `benchmarks/results/`).

| Target | Kernel | Grid / Block | Dur (µs) | `dram__throughput` | `dram__bytes_read` | `dram__bytes_write` | Regs / SMEM / NCU Local | Active Warps | Eligible/cyc | Issue Active | Stalls (`lsb`/`bar`/`mio`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `fp32_ho_1x1x1x6143_d128_cv` | `splitk` | `(16, 1, 1)` / `(128, 1, 1)` | `93.8` | `64.76%` | `6,303,488 B` | `486,912 B` | `40` / `2,080 B` / `n/a` | `8.30%` | `0.07` | `6.80%` | `10.25` / `0.08` / `0` |
| `fp32_ho_1x1x1x6143_d128_cv` | `merge` | `(1, 1, 1)` / `(128, 1, 1)` | `3.8` | `5.26%` | `7,680 B` | `14,720 B` | `36` / `0 B` / `n/a` | `8.32%` | `0.17` | `16.97%` | `2.04` / `0` / `0` |
| `fp16_ho_1x1x1x6143_d128_cv` | `splitk` | `(16, 1, 1)` / `(128, 1, 1)` | `87.1` | `37.45%` | `3,158,656 B` | `485,632 B` | `40` / `2,080 B` / `n/a` | `8.29%` | `0.08` | `8.17%` | `8.39` / `0.04` / `0` |
| `fp16_ho_1x1x1x6143_d128_cv` | `merge` | `(1, 1, 1)` / `(128, 1, 1)` | `4.7` | `3.76%` | `16,000 B` | `3,712 B` | `36` / `0 B` / `n/a` | `8.29%` | `0.17` | `16.96%` | `2.05` / `0` / `0` |
| `fp16_ho_3x4x1x1531_d32_nc` | `splitk` | `(8, 12, 1)` / `(128, 1, 1)` | `39.4` | `63.49%` | `2,331,520 B` | `466,560 B` | `33` / `544 B` / `n/a` | `48.13%` | `0.41` | `32.82%` | `11.83` / `0.13` / `0.02` |
| `fp16_ho_3x4x1x1531_d32_nc` | `merge` | `(12, 1, 1)` / `(32, 1, 1)` | `3.5` | `10.31%` | `20,736 B` | `18,944 B` | `36` / `0 B` / `n/a` | `2.08%` | `0.16` | `15.96%` | `1.52` / `0` / `0` |
| `fp16_ho_2x6x1x3001_d64_cv` | `splitk` | `(8, 12, 1)` / `(128, 1, 1)` | `100.4` | `86.72%` | `9,220,352 B` | `512,384 B` | `40` / `1,056 B` / `n/a` | `48.98%` | `0.42` | `33.48%` | `12.79` / `0.12` / `0.00` |
| `fp16_ho_2x6x1x3001_d64_cv` | `merge` | `(12, 1, 1)` / `(64, 1, 1)` | `2.8` | `6.17%` | `7,680 B` | `11,520 B` | `36` / `0 B` / `n/a` | `4.16%` | `0.16` | `15.81%` | `1.59` / `0` / `0` |
| `fp16_ho_2x5x1x1777_d128_cv_mid` | `splitk` | `(8, 10, 1)` / `(128, 1, 1)` | `65.5` | `91.10%` | `6,159,616 B` | `505,088 B` | `40` / `2,080 B` / `n/a` | `40.93%` | `0.27` | `22.70%` | `17.31` / `0.22` / `0.00` |
| `fp16_ho_2x5x1x1777_d128_cv_mid` | `merge` | `(10, 1, 1)` / `(128, 1, 1)` | `2.9` | `14.94%` | `7,680 B` | `40,064 B` | `36` / `0 B` / `n/a` | `8.25%` | `0.15` | `15.09%` | `1.92` / `0` / `0` |
| `fp32_ho_1x7x1x2503_d128_nc` | `splitk` | `(16, 7, 1)` / `(128, 1, 1)` | `173.3` | `95.13%` | `17,953,664 B` | `468,864 B` | `40` / `2,080 B` / `n/a` | `57.75%` | `0.12` | `10.36%` | `61.86` / `0.53` / `0.01` |
| `fp32_ho_1x7x1x2503_d128_nc` | `merge` | `(7, 1, 1)` / `(128, 1, 1)` | `3.8` | `5.67%` | `7,680 B` | `16,000 B` | `36` / `0 B` / `n/a` | `8.29%` | `0.17` | `16.80%` | `2.09` / `0` / `0` |

**Local-memory / spill reporting distinction:** NVRTC reports `local_size_bytes = 0` for all 28 benchmarked partial kernels and all 28 merge kernels in `stage1i-holdout-results.json`. Separately, Nsight Compute reports `launch__local_mem_per_thread = n/a` under `--clock-control none --cache-control none`; `n/a` is **not** counted as an independent hardware zero-spill confirmation.

---

## 6. Final Verification & Frozen Invariants

`uv run --no-sync python scripts/check.py --cuda` exited `0`:
- `ruff format` (reformatted new script `validate_stage1i_holdout.py` only; zero runtime files touched), `ruff check`, and `ty check`: `All checks passed!`
- `pytest`: **`187 passed`** (`93.53%` total coverage)
- `pytest -m cuda --no-cov`: **`75 passed`**
- `deepcore demo` & `deepcore demo --backend cuda`: `max_abs_error=0`, `correct=yes`

Re-verified post-`check.py`:
- All 13 frozen source/artifact SHA-256 hashes and `git diff 040d9fc` SHA-256: **zero drift**.
- `6/6` Stage 1F/1G FP32 `generate_cuda_source` hashes: **match**.
- `6/6` Stage 1G GEMM & dispatcher functions vs `stage-1g-tensor-core-frozen`: **AST-identical**.
- `12/12` Stage 1H production attention configs enabled; dynamic-SMEM experimental kernel: **disabled**.
- `6/6` `DECODE_SPLITK_CONFIG_REGISTRY` configs: **`production_enabled=False`, `holdout_validated=False`**.

---

## 7. Architecture Limitations & Final Promotion Recommendation

### Hardware Scope
All timing, calibration, and Nsight Compute results apply strictly to **`NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs)**. Cross-architecture performance (`sm_80`, `sm_89`, `sm_90`, etc.) remains unvalidated (`arch_performance_validated = False`).

### Promotion Gate Evaluation

| Gate | Status | Evidence |
| --- | --- | --- |
| Independent numerical correctness | **PASS** | `28/28` holdout + `12/12` edge/stress (`0` unexpected failures) |
| Python / C++20 runtime parity | **PASS** | `28/28` holdout + `12/12` edge cases, `8/8` tampered `.dplan` rejected |
| Workspace safety & reuse | **PASS** | `allocs=1`, `0` violations, multi-node + cross-graph pool verified |
| vs Existing DeepCore baseline | **PASS** | `28/28` wins (`4.53×` FP32 GM, `3.82×` FP16-in16 GM) |
| vs Matching-I/O cuBLAS | **CONDITIONAL** | `25/28` wins (`1.17×` FP32 GM, `1.10×` FP16-in16 GM); `3` losses in two specific regimes |
| Production status during audit | **PASS** | All `6` split-K configs remain `production_enabled=False` |

### Recommendation for Independent Review (**No Automatic Promotion Performed**)

1. **Recommend for conditional promotion (RTX 2050 `sm_86`, `Sq=1`, non-causal or explicit `causal_offset`):**
   - **`decode_splitk_fp32_d32_w4_exp`, `decode_splitk_fp32_d64_w4_exp`, `decode_splitk_fp32_d128_w4_exp` (FP32 SIMT):** `14/14` wins vs DeepCore baseline (`1.99×–16.74×`), `13/14` wins vs FP32 cuBLAS (`1.17×` GM). Strong candidate for promotion on `Sq=1` decode (noting `bh=1, sk=6143` still wins `16.74×` vs DeepCore baseline despite trailing cuBLAS by `4.7 µs` due to `max_splits=16`).
   - **`decode_splitk_fp16_in16_d64_w4_exp`, `decode_splitk_fp16_in16_d128_w4_exp` (FP16-in16 `d=64, 128`):** `11/11` wins vs DeepCore baseline (`1.84×–9.59×`) and `10/11` wins vs FP16 cuBLAS (only loss is `bh=1, sk=6143` capped at `16` CTAs by `max_splits=16`). Strong candidate for promotion for `B*H >= 2`.
2. **Defer / optimize before claiming cuBLAS dominance:**
   - **`decode_splitk_fp16_in16_d32_w4_exp` (FP16-in16 `d=32`):** Wins `3/3` vs DeepCore baseline (`2.83×–4.84×`), but lost `ho_3x4x1x1531_d32_nc` (`0.91×`, `+3.5 µs`) to FP16 cuBLAS due to scalar 16-bit per-key loop overhead (`dram__throughput=63.49%`, `issue_active=32.82%`). Worth a future vectorized/multi-key kernel pass (or promoting only vs DeepCore baseline with the long-`S_k` `d=32` caveat documented).
   - **Tiny `B*H=1` long-context decode (`bh=1, sk >= ~4096`):** Future stage can evaluate raising `max_splits` (e.g., `32/64/128`) on a **new** disjoint holdout so `bh=1` isn't restricted to `1 CTA/SM` (`8.3%` active warps).
3. **Keep unchanged:** `TF32`, `FP16-in32`, `causal=True` with omitted `causal_offset=None`, `Sq != 1`, and the disabled dynamic-SMEM experiment.
