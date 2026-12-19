# DeepCore Stage 1I-5C — Independent Holdout Audit (Candidates A & B)

Independent validation of frozen **Candidate A** (`B×H=1` long-context split-K: FP32 `max_splits=32`, FP16-in16 `max_splits=64`) and frozen **Candidate B** (`vec_h4_4k_sw8_w4`, FP16-in16 `d=32`, `uint2` vectorized loads + scalar fallback) on branch `stage-1i5-decode-optimization` at commit **`26ede58`**.

**Hardware scope:** **`NVIDIA GeForce RTX 2050`** (`sm_86`, 16 SMs). All experimental flags remained `production_enabled=False` and `holdout_validated=False` throughout the audit.

---

## 1. Frozen Source & Policy Fingerprints

Manifest: [stage1i5c-manifest.json](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i5c-manifest.json) · Results: [stage1i5c-results.json](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i5c-results.json) · Audit: [stage1i5c-audit.json](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i5c-audit.json).

`fingerprints_verified_equal = True` before timing, during execution, and during audit.

| File / Policy | SHA-256 |
| --- | --- |
| Policy (`target_ctas_per_sm=5, min_keys=32, ceil, base=16, bh1_fp32=32, bh1_fp16=64`) | `32cb8369327cc280553fed211929f4176431b90575104a4f8b7112d973ef9ca3` |
| `src/deepcore/backends/attention_registry.py` | `7fa99c01363998078320ad05fd9d2147768a149c24a2a5c21d7f918f64d30eb3` |
| `src/deepcore/backends/cuda_codegen.py` | `9ca8e8dbbb9a211289899f104e3fa95fd08a0bc27c8e38d8b9a90ad0aaeac6e0` |
| `src/deepcore/backends/cuda.py` | `8fa24f06ecb1d8f4e832104c2e02ab7dd675865eb3a953d7fda49c3c3f05ede5` |
| `src/deepcore/memory.py` | `593388cb63d8c8e0411bd879158ca90c18e06a27e0326f04d54ff330fdbe6e70` |
| `src/deepcore/cpp_runner.py` | `8b65d61b8594fa928f643b9cb42dbc38715643cc711124d59a6d0a4a55769c4c` |
| `cpp/deepcore_runner.cpp` | `0df6560d912b5c4f32c0f744820339d497a8582379aa5ccc9907fc836a7b5a7f` |

---

## 2. Disjointness Proof

Verified programmatically before timing inside `validate_stage1i5c_holdout.py manifest`:

- **Prior `S_k` values excluded:** `53` (covering Stages 1I-2, 1I-3B, 1I-3C, 1I-4, 1I-5A, 1I-5B).
- **New unique `S_k` values:** `16` (`677, 1217, 1543, 1873, 2311, 2389, 2903, 3331, 3467, 4517, 5107, 5387, 5807, 7919, 11113, 14327`).
- **`S_k` overlap count:** **`0`** · **Complete shape-tuple overlap count:** **`0`**.

---

## 3. Summary Results (`40` Paired CUDA Graph Blocks, `k_reps=20`, 5,000-resample Bootstrap)

| Comparison | Count | W / T / L | Geomean Speedup | Regressions |
| --- | ---: | --- | ---: | --- |
| **Candidate A FP32 vs cuBLAS** | `8` | **`7 / 0 / 1`** | **`1.197×`** | `c5a_1x1x1x5387_d32_cv` (`0.823×`, CI `[+6.04, +6.20] µs`) |
| **Candidate A FP32 vs existing DeepCore** | `8` | **`8 / 0 / 0`** | **`5.654×`** | None |
| **Candidate A FP16-in16 vs cuBLAS** | `8` | **`6 / 1 / 1`** | **`1.159×`** | `c5a_1x1x1x7919_d64_nc` (`0.966×`, CI `[+0.54, +1.49] µs`) |
| **Candidate A FP16-in16 vs existing DeepCore** | `8` | **`8 / 0 / 0`** | **`19.584×`** | None |
| **Candidate B (`vec_h4_4k_sw8_w4`) vs cuBLAS** | `8` | **`8 / 0 / 0`** | **`1.315×`** | **None** |
| **Candidate B (`vec_h4_4k_sw8_w4`) vs scalar `d=32`** | `8` | **`8 / 0 / 0`** | **`1.184×`** | **None** |
| **Candidate B (`vec_h4_4k_sw8_w4`) vs Stage 1G** | `8` | **`8 / 0 / 0`** | **`4.835×`** | **None** |
| Candidate B misaligned fallback vs scalar `d=32` | `2` | `0 / 2 / 0` | `1.001×` | None (exact parity) |
| Candidate B misaligned fallback vs Stage 1G | `2` | `2 / 0 / 0` | `3.816×` | None |

- **Edge/stress suite:** **`17/17` passed** (empty `bh=0`, `sk=0/1`, empty partitions `s=16/32/64`, `align=1/3`, `1e-5`, `2e-8`, `65,518`, `65,520` overflow non-finite propagated in Python & C++20, `std=50` finite low-precision limit, multi-node shared-workspace CUDA Graph replay).
- **Python/C++20 parity:** **`24/24` aligned workloads** matched on `config_id`, `num_splits`, `workspace_bytes`, `workspaces_allocated=1`, `causal_offset`, output dtype, and FP64 reference.
- **Workspace reuse:** **`workspace_alloc_count == 1`** on **`26/26`** benchmarked workloads.
- **NVRTC spills:** **`local_size_bytes == 0`** for all partial and merge kernels on **`26/26`** workloads (distinct from NCU `n/a`).

---

## 4. Per-Workload Measurements (µs)

| Group | Family | Shape | `s` | Base | cuBLAS | CG (`part + mrg`) | Event | Py E2E | C++20 | vs cuBLAS (95% CI µs) | vs Base | vs Sc | Max Abs Err | WS (B) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `cand_a` | `fp32` | `1543 d32 nc` | `32` | `11.7` | `11.6` | `9.9` (`6.1 + 4.7`) | `144.4` | `769.1` | `14.3` | `1.16× W` (`[-1.67, -1.51]`) | `1.18×` | `-` | `5.59e-09` | `4,608` |
| `cand_a` | `fp32` | `5387 d32 cv` | `32` | `56.8` | `28.4` | **`34.5`** (`29.7 + 5.9`) | `155.6` | `1004.4` | `35.8` | **`0.82× L` (`[+6.04, +6.20]`)** | `1.65×` | `-` | `5.12e-09` | `4,608` |
| `cand_a` | `fp32` | `2311 d64 cv_mid` | `32` | `13.5` | `20.8` | `11.2` (`7.5 + 5.4`) | `66.7` | `1264.8` | `16.4` | `1.85× W` (`[-9.59, -9.39]`) | `1.20×` | `-` | `7.45e-09` | `8,704` |
| `cand_a` | `fp32` | `7919 d64 nc` | `32` | `83.7` | `55.6` | `51.8` (`46.9 + 6.3`) | `134.1` | `1877.3` | `67.6` | `1.07× W` (`[-4.20, -3.48]`) | `1.62×` | `-` | `3.03e-09` | `8,704` |
| `cand_a` | `fp32` | `3331 d128 cv` | `32` | `754.7` | `43.1` | `39.8` (`35.7 + 6.0`) | `89.1` | `1444.4` | `46.1` | `1.08× W` (`[-3.74, -3.12]`) | `18.97×` | `-` | `6.52e-09` | `16,896` |
| `cand_a` | `fp32` | `5807 d128 nc` | `32` | `1535.7` | `71.2` | `62.9` (`58.6 + 5.6`) | `146.4` | `2017.6` | `67.6` | `1.13× W` (`[-8.88, -7.91]`) | `24.41×` | `-` | `4.66e-09` | `16,896` |
| `cand_a` | `fp32` | `11113 d128 cv_mid` | `32` | `1948.5` | `129.3` | `88.1` (`84.7 + 5.5`) | `156.7` | `4407.8` | `96.3` | `1.47× W` (`[-43.52, -39.14]`) | `22.11×` | `-` | `3.73e-09` | `16,896` |
| `cand_a` | `fp32` | `14327 d128 nc` | `32` | `3898.9` | `177.4` | `144.0` (`139.5 + 5.6`) | `211.5` | `4655.8` | `147.5` | `1.23× W` (`[-36.30, -23.87]`) | `27.08×` | `-` | `2.79e-09` | `16,896` |
| `cand_a` | `fp16` | `1543 d32 nc` | `32` | `93.3` | `10.4` | `10.2` (`6.4 + 4.8`) | `145.9` | `545.0` | `14.3` | `1.02× T` (`[-0.31, 0.00]`) | `9.16×` | `-` | `1.22e-05` | `4,608` |
| `cand_a` | `fp16` | `5387 d32 cv` | `64` | `358.3` | `21.1` | `16.5` (`9.9 + 8.9`) | `136.1` | `905.3` | `24.6` | `1.28× W` (`[-4.94, -4.07]`) | `21.77×` | `-` | `3.81e-06` | `8,704` |
| `cand_a` | `fp16` | `2311 d64 cv_mid` | `32` | `141.2` | `14.2` | `12.3` (`8.4 + 5.0`) | `125.5` | `1070.2` | `17.4` | `1.15× W` (`[-1.93, -1.53]`) | `11.47×` | `-` | `6.78e-06` | `8,704` |
| `cand_a` | `fp16` | `7919 d64 nc` | `64` | `787.8` | `33.3` | **`34.4`** (`27.6 + 8.0`) | `123.4` | `1118.6` | `38.9` | **`0.97× L` (`[+0.54, +1.49]`)** | `22.88×` | `-` | `3.76e-06` | `16,896` |
| `cand_a` | `fp16` | `3331 d128 cv` | `64` | `573.5` | `28.4` | `27.6` (`20.1 + 8.1`) | `115.8` | `1136.0` | `48.1` | `1.03× W` (`[-1.38, -0.42]`) | `20.77×` | `-` | `7.15e-06` | `33,280` |
| `cand_a` | `fp16` | `5807 d128 nc` | `64` | `964.3` | `42.8` | `39.1` (`32.5 + 8.0`) | `79.2` | `1358.8` | `55.3` | `1.10× W` (`[-4.43, -3.20]`) | `24.67×` | `-` | `3.73e-06` | `33,280` |
| `cand_a` | `fp16` | `11113 d128 cv_mid` | `64` | `1438.7` | `78.6` | `51.0` (`44.3 + 8.5`) | `112.6` | `1699.6` | `58.4` | `1.54× W` (`[-28.31, -26.68]`) | `28.21×` | `-` | `3.60e-06` | `33,280` |
| `cand_a` | `fp16` | `14327 d128 nc` | `64` | `2246.0` | `101.3` | `78.6` (`71.9 + 8.4`) | `141.3` | `2148.5` | `84.0` | `1.29× W` (`[-23.14, -22.14]`) | `28.59×` | `-` | `3.67e-06` | `33,280` |
| `cand_b` | `fp16` | `1×3×677 d32 nc` | `16` | `42.4` | `10.1` | `7.4` (`5.0 + 3.4`) | `138.8` | `720.6` | `31.7` | `1.37× W` (`[-2.76, -2.71]`) | `5.71×` | `1.12×` | `1.44e-05` | `6,656` |
| `cand_b` | `fp16` | `2×3×1217 d32 cv` | `16` | `101.2` | `18.1` | `11.4` (`8.4 + 4.0`) | `154.0` | `993.5` | `17.4` | `1.59× W` (`[-6.79, -6.71]`) | `8.91×` | `1.26×` | `1.51e-05` | `13,312` |
| `cand_b` | `fp16` | `1×11×1873 d32 nc` | `8` | `154.2` | `37.4` | `32.3` (`30.1 + 3.2`) | `134.1` | `1396.3` | `38.7` | `1.16× W` (`[-5.18, -4.82]`) | `4.77×` | `1.41×` | `1.46e-05` | `12,288` |
| `cand_b` | `fp16` | `3×5×2389 d32 cv_mid` | `8` | `114.6` | `54.6` | `35.6` (`33.9 + 2.8`) | `128.1` | `1477.7` | `41.8` | `1.53× W` (`[-19.01, -18.84]`) | `3.22×` | `1.16×` | `7.63e-06` | `16,384` |
| `cand_b` | `fp16` | `2×6×2903 d32 nc` | `8` | `188.1` | `55.9` | `47.4` (`45.7 + 2.9`) | `139.8` | `1525.4` | `55.1` | `1.18× W` (`[-8.60, -8.34]`) | `3.96×` | `1.30×` | `7.42e-06` | `13,312` |
| `cand_b` | `fp16` | `1×16×3467 d32 cv` | `8` | `238.6` | `83.7` | `74.7` (`72.7 + 3.3`) | `141.3` | `2294.1` | `78.2` | `1.12× W` (`[-10.14, -9.04]`) | `3.19×` | `1.07×` | `7.37e-06` | `17,408` |
| `cand_b` | `fp16` | `3×3×4517 d32 nc` | `16` | `287.5` | `65.7` | `55.5` (`53.1 + 3.6`) | `105.4` | `1616.4` | `61.4` | `1.18× W` (`[-10.34, -10.09]`) | `5.18×` | `1.07×` | `7.47e-06` | `19,968` |
| `cand_b` | `fp16` | `2×4×5107 d32 cv_mid` | `16` | `255.9` | `65.3` | `43.9` (`41.6 + 3.5`) | `89.1` | `1804.8` | `50.2` | `1.49× W` (`[-21.59, -21.25]`) | `5.83×` | `1.12×` | `6.81e-06` | `17,408` |
| `fb` | `fp16` | `1×11×1873 d32 k=1` | `8` | `125.8` | `34.8` | `41.1` (`39.4 + 2.8`) | `75.7` | `n/a` | `n/a` | `0.85× L` (`[+6.24, +6.46]`) | `3.06×` | `1.00×` | `1.46e-05` | `12,288` |
| `fb` | `fp16` | `3×3×4517 d32 k=3` | `16` | `293.4` | `65.8` | `61.7` (`59.3 + 3.6`) | `131.1` | `n/a` | `n/a` | `1.07× W` (`[-4.33, -3.99]`) | `4.75×` | `1.00×` | `7.47e-06` | `19,968` |

---

## 5. Nsight Compute (`--clock-control none --cache-control none`)

Summary: [stage1i5c-ncu.json](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i5c-ncu.json) · [stage1i5c-ncu.csv](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i5c-ncu.csv) (7 raw `ncu_1i5c_*.csv` captures preserved).

| Target | Kernel | Grid | `dram__throughput` | Read / Write (B) | Regs / SMEM | Active Warps | Issue Active | Global LD Req / Sectors | NCU Local |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | --- | --- |
| `ca_fp32_14327_d128_s32` | `splitk_fp32_d128` | `(32, 1, 1)` | **`94.77%`** | `14,683,776` / `479,232` | `40` / `2,080` | `16.59%` | `9.76%` | `28,782` / `460,512` | `n/a` |
| `ca_fp16_14327_d128_s64` | `splitk_fp16_d128` | `(64, 1, 1)` | **`90.74%`** | `7,350,144` / `447,616` | `40` / `2,080` | `32.85%` | `21.19%` | `29,678` / `237,424` | `n/a` |
| `ca_fp32_7919_d64_s16_prod` | `splitk_fp32_d64` | `(16, 1, 1)` | `49.09%` | `4,062,336` / `518,528` | `36` / `1,056` | `8.29%` | `6.82%` | `15,966` / `127,728` | `n/a` |
| `ca_fp32_7919_d64_s32_exp` | `splitk_fp32_d64` | `(32, 1, 1)` | **`80.47%`** | `4,072,448` / `416,896` | `36` / `1,056` | `16.42%` | `11.82%` | `16,094` / `128,752` | `n/a` |
| `cb_vec_4517_d32_aligned` | `..._vec_h4_4k_sw8_w4` | `(16, 9, 1)` | **`87.98%`** | `5,223,296` / `477,568` | **`48` / `2,176`** | `72.04%` | `21.95%` | **`22,698` / `152,366`** | `n/a` |
| `cb_vec_4517_d32_misaligned_k1` | `..._fp16_d32_w4_full` | `(16, 9, 1)` | `77.78%` | `5,227,648` / `392,448` | `33` / `544` | `71.78%` | `38.73%` | `81,882` / `199,405` | `n/a` |
| `cb_base_4517_d32_stage1g` | `deepcore_attn` | `(1, 9, 1)` | `21.45%` | `7,088,256` / `1,723,136` | `96` / `15,360` | `8.33%` | `19.49%` | `10,179` / `160,312` | `n/a` |

- Against misaligned `k=1` scalar fallback, `cb_vec_4517_d32_aligned` cuts global load requests by **`72.28%`** (`81,882 → 22,698`) and sectors by **`23.59%`** (`199,405 → 152,366`, where misaligned scalar incurs unaligned sector splits). Note that aligned-vs-aligned sector reduction was `7.07%` in Stage 1I-5B.
- **Spill note:** NVRTC reports `local_size_bytes = 0` for all partial and merge kernels; NCU separately reports `launch__local_mem_per_thread = n/a` (not treated as independent zero-spill confirmation).

---

## 6. Regressions & Root-Cause Notes (No Tuning Applied)

1. **`c5a_1x1x1x5387_d32_cv` (Candidate A FP32 `d=32`, `s=32`):** `34.5` vs `28.4 µs` cuBLAS (`0.823× L`, CI `[+6.04, +6.20] µs`), still `1.65×` faster than promoted `s=16` (`56.8 µs`). Note that FP32 `d=32` currently uses scalar 4-byte loads (`c_per_lane=1`), not sub-warp vectorized loads — analogous to the FP16 `d=32` bottleneck solved by Candidate B.
2. **`c5a_1x1x1x7919_d64_nc` (Candidate A FP16-in16 `d=64`, `s=64`):** `34.4` vs `33.3 µs` cuBLAS (`0.966× L`, CI `[+0.54, +1.49] µs`), `22.88×` faster than Stage 1G (`787.8 µs`). The `1.1 µs` gap is dwarfed by the **`8.0 µs` serial single-CTA merge loop** at `s=64`.
3. **`c5a_1x1x1x1543_d32_nc` (Candidate A FP16-in16 `d=32`, `s=32`):** statistical tie vs cuBLAS (`1.02× T`, CI `[-0.31, 0.00] µs`), `9.16×` faster than Stage 1G (`93.3 µs`).
4. **`c5b_fb_1x11x1x1873_d32_k1` (misaligned scalar fallback):** `41.1` vs `34.8 µs` cuBLAS (`0.85× L`, CI `[+6.24, +6.46] µs`), exact `1.00×` parity with explicit scalar (demonstrating safe fallback cost when `K` is misaligned).

---

## 7. Promotion Recommendation for Stage 1I-6 (Nothing Enabled Yet)

| Configuration | Recommendation | Rationale |
| --- | --- | --- |
| **`decode_splitk_fp16_in16_d32_vec_h4_4k_sw8_w4_exp`** *(Candidate B, `B×H ≥ 2`, aligned + scalar fallback)* | **RECOMMEND FOR PROMOTION** *(RTX 2050 `sm_86`, 16 SMs only)* | `8/8` wins vs cuBLAS (`1.315×`), `8/8` vs scalar (`1.184×`), `8/8` vs Stage 1G (`4.835×`), `0` regressions, safe fallback verified. |
| **`decode_splitk_fp32_d128_w4_bh1_s32_exp`** *(Candidate A)* | **RECOMMEND FOR PROMOTION** *(RTX 2050 `sm_86`, 16 SMs only)* | `4/4` wins vs cuBLAS (`1.08×–1.47×`), `18.97×–27.08×` vs Stage 1F, `94.77%` DRAM; closes Stage 1I-4's `bh=1 d=128` loss. |
| **`decode_splitk_fp16_in16_d128_w4_bh1_s64_exp`** *(Candidate A)* | **RECOMMEND FOR PROMOTION** *(RTX 2050 `sm_86`, 16 SMs only)* | `4/4` wins vs cuBLAS (`1.03×–1.54×`), `20.77×–28.59×` vs Stage 1G, `90.74%` DRAM; closes Stage 1I-4's `0.59×` loss. |
| **`decode_splitk_fp32_d64_w4_bh1_s32_exp`** *(Candidate A)* | **RECOMMEND FOR PROMOTION** *(RTX 2050 `sm_86`, 16 SMs only)* | `2/2` wins vs cuBLAS (`1.07×–1.85×`), `1.20×–1.62×` faster than promoted `s=16`, DRAM jumps `49.09% → 80.47%`. |
| `decode_splitk_fp32_d32_w4_bh1_s32_exp` *(Candidate A)* | **CONDITIONAL / KEEP EXPERIMENTAL** | Beats promoted `s=16` `2/2` (`1.18×–1.65×`), but `0.823×` vs cuBLAS at `S_k=5387` due to scalar `d=32` loads; good target for FP32 `d=32` sub-warp vectorization. |
| `decode_splitk_fp16_in16_d64_w4_bh1_s64_exp` *(Candidate A)* | **CONDITIONAL / KEEP EXPERIMENTAL** | `22.88×` vs Stage 1G, but `0.966×` vs cuBLAS at `S_k=7919` (`1.1 µs` gap behind `8.0 µs` serial merge); parallel/tree merge should resolve cleanly. |
| `decode_splitk_fp16_in16_d32_w4_bh1_s64_exp` *(Candidate A)* | **CONDITIONAL / KEEP EXPERIMENTAL** | `1W / 1T` vs cuBLAS, `9.16×–21.77×` vs Stage 1G; consider applying `vec_h4_4k_sw8_w4` at `bh=1` in a future experiment. |

---

## 8. Repository-Wide Verification (`scripts/check.py --cuda`)

After applying the semantics-preserving lint/type fix to `scripts/exp_stage1i5_decode.py` (removing unused imports, moving `k_reps` above the loop, and extracting `_run_inv_a_case` / `_run_inv_b_case` to eliminate `B023` closures; historical commit `5f51763` untouched):

- **`uv run --no-sync python scripts/check.py --cuda`** — **EXIT `0` (`All requested checks passed.`)**
  - `ruff format`: `76 files left unchanged`
  - `ruff check`: `All checks passed!`
  - `ty check`: `All checks passed!`
  - `pytest`: **`193 passed`**, **`92.50%` coverage** (gate: 90%)
  - `deepcore demo`: `max_abs_error=0`, `correct=yes`
  - `pytest -m cuda --no-cov`: **`78 passed`**
  - `deepcore demo --backend cuda`: `max_abs_error=0`, `correct=yes`
- **Production & candidate isolation:** `git diff 26ede58 -- src/ cpp/` is empty. No flags were promoted, and no Stage 1I-5C commit/tag/push was made.
