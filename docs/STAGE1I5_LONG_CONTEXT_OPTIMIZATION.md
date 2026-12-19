# DeepCore Stage 1I-5 — Single-Head Long-Context FlashDecoding & FP16 d=32 Vectorization

Isolated experimental investigation on branch `stage-1i5-decode-optimization`, branched from the local production-promotion checkpoint commit **`4769b3e`** (`feat(attention): promote validated split-k decode paths`, not pushed).

**Baseline isolation verified:** `git diff 4769b3e -- src/ cpp/ tests/` is empty. No production file, registry flag, precision default, split-selection policy, or GEMM code was modified. All Stage 1I-5 scripts, manifests, raw measurements, and Nsight Compute profiles remain experimental pending review.

---

## 1. Disjoint Manifest & Experimental Scope

Script: [exp_stage1i5_decode.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/scripts/exp_stage1i5_decode.py) · Manifest: [stage1i5-manifest.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i5-manifest.json).

- **`16` brand-new `S_k` lengths**, programmatically verified **zero overlap** with all `37` prior `S_k` values consumed in Stages 1I-2, 1I-3B, 1I-3C, and 1I-4.
- Split cleanly into disjoint `tune` and `holdout` subsets for both investigations (`40` randomized paired CUDA Graph blocks per workload, `k_reps=20`, 5,000-resample bootstrap 95% CIs on `NVIDIA GeForce RTX 2050`, `sm_86`, 16 SMs).

---

## 2. Investigation A — `B×H = 1` Long-Context Split-K (`s ∈ {16, 32, 64, 128}`)

Raw data: [stage1i5-inv-a-results.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i5-inv-a-results.json).

### Tuning Summary (`4` shapes × `{fp32_simt, fp16_in16}`)

| Family | Shape (`B×H=1`) | Base (µs) | cuBLAS (µs) | `s=16` | `s=32` | `s=64` | `s=128` |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| `fp32_simt` | `ia_tune_1x1x1x4321_d128_nc` | `1124.1` | `54.1` | `58.0` (`0.93×` L) | **`47.5` (`1.14×` W)** | `50.6` (`1.07×` W) | `56.7` (`0.95×` L) |
| `fp32_simt` | `ia_tune_1x1x1x6551_d128_cv` | `1433.0` | `79.4` | `85.6` (`0.93×` L) | **`69.0` (`1.15×` W)** | `72.3` (`1.10×` W) | `78.0` (`1.02×` W) |
| `fp32_simt` | `ia_tune_1x1x1x8191_d128_nc` | `2120.2` | `97.1` | `104.2` (`0.93×` L) | **`84.2` (`1.15×` W)** | `86.9` (`1.12×` W) | `92.9` (`1.05×` W) |
| `fp32_simt` | `ia_tune_1x1x1x10247_d64_cv` * | `91.6` | `65.5` | `91.5` (`0.72×` L) | **`57.3` (`1.14×` W)** | `58.2` (`1.12×` W) | `63.6` (`1.03×` W) |
| `fp16_in16` | `ia_tune_1x1x1x4321_d128_nc` | `677.6` | `34.6` | `54.5` (`0.63×` L) | `32.8` (`1.06×` W) | **`30.4` (`1.14×` W)** | `36.6` (`0.94×` L) |
| `fp16_in16` | `ia_tune_1x1x1x6551_d128_cv` | `1055.5` | `46.6` | `80.2` (`0.58×` L) | `46.3` (`1.01×` T) | **`41.8` (`1.11×` W)** | `47.4` (`0.98×` L) |
| `fp16_in16` | `ia_tune_1x1x1x8191_d128_nc` | `1278.9` | `57.9` | `98.5` (`0.59×` L) | `55.4` (`1.04×` W) | **`49.0` (`1.18×` W)** | `54.5` (`1.06×` W) |
| `fp16_in16` | `ia_tune_1x1x1x10247_d64_cv` | `930.6` | `45.1` | `117.0` (`0.39×` L) | `63.8` (`0.71×` L) | `40.4` (`1.12×` W) | **`40.2` (`1.12×` W)** |

*\* `ia_tune_1x1x1x10247_d64_cv` FP32 `base=91.6 µs` confirms that the promoted baseline `4769b3e` automatically routes `fp32 d=64 bh=1` to `decode_splitk_fp32_d64_w4_exp` at `s=16`, which loses to cuBLAS at `S_k=10247` (`0.72×`) while flipping to `1.14× W` at `s=32`! All other shapes stayed on Stage 1F/1G fallback (`677–2120 µs`).*

### Independent Holdout (`4` disjoint shapes × `{fp32_simt, fp16_in16}`)

| Family | Shape (`B×H=1`) | Base (µs) | cuBLAS (µs) | `s=16` (Tot, Mrg) | `s=32` (Tot, Mrg) | `s=64` (Tot, Mrg) | `s=128` (Tot, Mrg) | `s=64` WS (B) |
| --- | --- | ---: | ---: | --- | --- | --- | --- | ---: |
| `fp32_simt` | `ia_ho_1x1x1x4999_d128_cv` | `1095.9` | `60.6` | `66.5` (`0.91×`, m=`3.5`) | **`54.1` (`1.12×`, m=`4.9`)** | `57.5` (`1.05×`, m=`7.4`) | `63.2` (`0.96×`, m=`13.7`) | `33,280` |
| `fp32_simt` | `ia_ho_1x1x1x7177_d128_nc` | `1861.2` | `86.0` | `92.8` (`0.93×`, m=`3.4`) | **`75.4` (`1.14×`, m=`4.8`)** | `78.2` (`1.10×`, m=`7.6`) | `83.8` (`1.03×`, m=`13.6`) | `33,280` |
| `fp32_simt` | `ia_ho_1x1x1x9203_d128_cv_mid` | `1531.5` | `106.8` | `91.8` (`1.16×`, m=`3.6`) | **`73.2` (`1.46×`, m=`5.0`)** | `76.4` (`1.40×`, m=`8.0`) | `82.1` (`1.30×`, m=`14.1`) | `33,280` |
| `fp32_simt` | `ia_ho_1x1x1x12289_d128_nc` | `3184.2` | `142.3` | `154.9` (`0.92×`, m=`3.8`) | **`123.9` (`1.15×`, m=`5.3`)** | `126.4` (`1.13×`, m=`8.1`) | `132.4` (`1.07×`, m=`14.4`) | `33,280` |
| `fp16_in16` | `ia_ho_1x1x1x4999_d128_cv` | `805.9` | `35.5` | `63.0` (`0.56×`, m=`2.8`) | `37.3` (`0.95×`, m=`4.4`) | **`34.1` (`1.04×`, m=`7.4`)** | `39.7` (`0.89×`, m=`13.7`) | `33,280` |
| `fp16_in16` | `ia_ho_1x1x1x7177_d128_nc` | `1119.6` | `48.7` | `87.2` (`0.56×`, m=`3.1`) | `50.5` (`0.97×`, m=`4.8`) | **`45.0` (`1.08×`, m=`7.5`)** | `50.3` (`0.97×`, m=`13.4`) | `33,280` |
| `fp16_in16` | `ia_ho_1x1x1x9203_d128_cv_mid` | `1126.9` | `61.1` | `85.4` (`0.72×`, m=`3.0`) | `49.4` (`1.24×`, m=`5.1`) | **`44.0` (`1.39×`, m=`7.9`)** | `49.6` (`1.23×`, m=`13.7`) | `33,280` |
| `fp16_in16` | `ia_ho_1x1x1x12289_d128_nc` | `1914.9` | `87.7` | `145.7` (`0.60×`, m=`3.4`) | `80.8` (`1.08×`, m=`4.4`) | **`69.3` (`1.26×`, m=`7.9`)** | `74.6` (`1.17×`, m=`14.0`) | `33,280` |

**Key findings (Investigation A):**
1. **`max_splits=64` wins `16/16` (`8/8` FP32 + `8/8` FP16-in16)** across tune + holdout (`33,280 B` aligned workspace — only `32.5 KB`!).
2. **FP32 saturates at `s=32`** (`93.37%` DRAM throughput vs `94.57%` at `s=64`), beating cuBLAS **`1.12×–1.46×`** on holdout (`20.3×–25.7×` vs Stage 1F/1G baseline). `s=64` still wins `8/8`, trailing `s=32` by `~3 µs` solely due to merge latency (`4.9 → 7.6 µs`).
3. **FP16-in16 requires `s=64`** (`90.15%` DRAM throughput vs `66.52%` at `s=32` and `35.98%` at `s=16`), beating cuBLAS **`1.04×–1.39×`** on holdout (`22.6×–27.6×` vs Stage 1G baseline).
4. **Serial merge bottleneck:** The single-CTA merge loop (`for p = 0..num_splits-1`) scales linearly: `~3.2 µs` (`s16`) → `~4.8 µs` (`s32`) → `~7.7 µs` (`s64`) → **`~13.8 µs` (`s128`)**. A parallel/tree reduction merge kernel would reduce `s=64` merge overhead materially.

---

## 3. Investigation B — `FP16-in16 d=32` Vectorized Sub-Warp Multi-Key Loads

Raw data: [stage1i5-inv-b-results.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i5-inv-b-results.json).

Correctness: **`300/300`** sub-warp variant checks passed vs FP64 NumPy (`sk ∈ {0,1,3,5,7,17,63,509}`, causal omitted/zero/mid, misaligned `align=1/3`, `65,518`, `65,520` overflow propagation, `splits ∈ {1,2,4,8,16}`), **`0` NVRTC `local_size_bytes` spills**. Every variant uses a uniform `j_base` loop so `__shfl_xor_sync(0xffffffffu, ...)` never diverges on uneven tails.

| Variant | Lanes/Key | Keys/Warp | Load Width | Regs / SMEM / NVRTC Local | Win/Tie/Loss vs FP16 cuBLAS (8 shapes) |
| --- | ---: | ---: | --- | --- | --- |
| `scalar_1k_w4` *(current)* | `32` | `1` | `2 B` scalar (`64 B`/warp) | `33` / `544 B` / `0` | `3/0/5` |
| `scalar_1k_w8` *(ablation)* | `32` | `1` | `2 B` scalar (`64 B`/warp) | `29` / `1,088 B` / `0` | `3/1/4` |
| `vec_h2_2k_sw16_w4` | `16` | `2` | `4 B` `uint` (`128 B`/warp) | `40` / `1,088 B` / `0` | `7/0/1` |
| **`vec_h4_4k_sw8_w4`** *(winner)* | **`8`** | **`4`** | **`8 B` `uint2` (`256 B`/warp)** | **`48` / `2,176 B` / `0`** | **`8/0/0`** |
| `vec_h4_4k_sw8_w8` | `8` | `4` | `8 B` `uint2` (`256 B`/warp) | `48` / `4,352 B` / `0` | `3/1/4` |
| `vec_h8_8k_sw4_w4` | `4` | `8` | `16 B` `uint4` (`512 B`/warp) | `48` / `4,352 B` / `0` | `6/1/1` |

### `scalar_1k_w4` vs `vec_h4_4k_sw8_w4` (Disjoint Tune & Holdout, 40 Paired Blocks)

| Group | Shape | `s` | Base (µs) | cuBLAS (µs) | `scalar_1k_w4` | **`vec_h4_4k_sw8_w4`** | Exact 95% CI vs cuBLAS (µs) | vs `scalar` | vs Base |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| `tune` | `ib_tune_2x5x1x887_d32_nc` | `8` | `58.2` | `15.6` | `20.1` (`0.78×` L) | **`13.4` (`1.16×` W)** | `[-2.31, -2.10]` | `1.49×` | `4.33×` |
| `tune` | `ib_tune_3x4x1x1409_d32_cv` | `8` | `99.0` | `27.9` | `31.5` (`0.89×` L) | **`26.0` (`1.07×` W)** | `[-2.02, -1.79]` | `1.21×` | `3.81×` |
| `tune` | `ib_tune_1x7x1x2203_d32_nc` | `16` | `141.4` | `25.9` | `29.0` (`0.89×` L) | **`24.3` (`1.06×` W)** | `[-1.57, -1.41]` | `1.19×` | `5.81×` |
| `tune` | `ib_tune_2x8x1x3119_d32_nc` | `8` | `201.1` | `75.6` | `71.0` (`1.06×` W) | **`64.5` (`1.17×` W)** | `[-11.32, -10.88]` | `1.10×` | `3.12×` |
| `holdout` | `ib_ho_1x9x1x1097_d32_cv` | `16` | `77.5` | `17.7` | `18.3` (`0.97×` L) | **`17.6` (`1.01×` W)** | `[-0.46, -0.05]` | `1.04×` | `4.40×` |
| `holdout` | `ib_ho_2x7x1x1699_d32_nc` | `8` | `111.7` | `38.2` | `39.3` (`0.97×` L) | **`33.9` (`1.13×` W)** | `[-4.48, -4.25]` | `1.16×` | `3.30×` |
| `holdout` | `ib_ho_1x12x1x2699_d32_cv_mid` | `8` | `124.9` | `50.6` | `39.6` (`1.28×` W) | **`32.0` (`1.58×` W)** | `[-18.74, -18.56]` | `1.24×` | `3.91×` |
| `holdout` | `ib_ho_2x4x1x4051_d32_nc` | `16` | `257.2` | `53.9` | `49.2` (`1.10×` W) | **`44.6` (`1.21×` W)** | `[-9.22, -9.06]` | `1.10×` | `5.76×` |

**Note on `d=64/128`:** This optimization is specifically scoped to `FP16-in16 d=32`, which currently uses scalar 2-byte loads (`64 B/warp`). `d=64` already uses 4-byte `uint` (`128 B/warp`) and `d=128` already uses 8-byte `uint2` (`256 B/warp`).

---

## 4. Nsight Compute Evidence (`ncu` 2026.4.1, `--clock-control none --cache-control none`)

Summary: [stage1i5-ncu.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i5-ncu.json) · [stage1i5-ncu.csv](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i5-ncu.csv) (all 10 raw `ncu_1i5_*.csv` files preserved under `benchmarks/results/`).

| Target | Kernel | Grid | Dur (µs) | `dram__throughput` | Read (B) | Write (B) | Regs / SMEM / NCU Local | Active Warps | Elig/cyc | Issue Act | LD Req / Sectors (Sec/Req) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `ia_fp32_16` | `splitk` | `(16, 1, 1)` | `178.6` | `65.46%` | `12,596,736` | `471,808` | `40` / `2,080` / `n/a` | `8.31%` | `0.07` | `6.79%` | `24,642` / `394,272` (`16.00`) |
| `ia_fp32_32` | `splitk` | `(32, 1, 1)` | `125.2` | **`93.37%`** | `12,590,848` | `466,048` | `40` / `2,080` / `n/a` | `16.54%` | `0.10` | `10.05%` | `24,706` / `395,296` (`16.00`) |
| `ia_fp32_64` | `splitk` | `(64, 1, 1)` | `124.1` | `94.57%` | `12,597,120` | `518,656` | `40` / `2,080` / `n/a` | `32.97%` | `0.11` | `10.24%` | `24,834` / `397,344` (`16.00`) |
| `ia_fp32_16/32/64` | `merge` | `(1, 1, 1)` | `3.8 / 5.7 / 9.4` | `3.89% / 1.83% / 2.04%` | `7,680` | `8,576 / 3,712 / 13,568` | `36` / `0` / `n/a` | `8.28–8.30%` | `0.17–0.19` | `16.84–19.01%` | `320 / 640 / 1,280` req (`1.60`) |
| `ia_fp16_16` | `splitk` | `(16, 1, 1)` | `168.9` | `35.98%` | `6,312,832` | `480,384` | `40` / `2,080` / `n/a` | `8.31%` | `0.08` | `8.18%` | `24,834` / `198,672` (`8.00`) |
| `ia_fp16_32` | `splitk` | `(32, 1, 1)` | `91.7` | `66.52%` | `6,305,152` | `506,240` | `40` / `2,080` / `n/a` | `16.51%` | `0.17` | `15.68%` | `25,090` / `200,720` (`8.00`) |
| `ia_fp16_64` | `splitk` | `(64, 1, 1)` | `67.0` | **`90.15%`** | `6,306,688` | `443,136` | `40` / `2,080` / `n/a` | `32.77%` | `0.24` | `20.78%` | `25,602` / `204,816` (`8.00`) |
| `ib_scalar_w4` | `splitk` | `(16, 8, 1)` | `54.8` | `75.93%` | `4,144,384` | `502,144` | `33` / `544` / `n/a` | `64.10%` | `0.53` | `39.44%` | `65,328` / `130,656` (`2.00`) |
| `ib_sw16_w4` | `splitk` | `(16, 8, 1)` | `49.6` | `84.15%` | `4,150,400` | `516,480` | `40` / `1,088` / `n/a` | `63.70%` | `0.51` | `36.26%` | `33,440` / `123,646` (`3.70`) |
| **`ib_sw8_w4`** | `splitk` | `(16, 8, 1)` | **`48.1`** | **`86.28%`** | `4,155,776` | `481,024` | `48` / `2,176` / `n/a` | `63.73%` | `0.33` | `24.16%` | **`18,384` / `120,740` (`6.57`)** |
| `ib_sw4_w4` | `splitk` | `(16, 8, 1)` | `50.2` | `83.28%` | `4,162,048` | `504,448` | `48` / `4,352` / `n/a` | `61.59%` | `0.21` | `15.45%` | `12,272` / `135,594` (`11.05`) |

- **`ib_sw8_w4` reduces global load requests by `71.9%`** (`65,328 → 18,384`) **and global load sectors by `7.6%`** (`130,656 → 120,740`), cutting `issue_active` from `39.44%` to `24.16%` and raising `dram__throughput` from `75.93%` to **`86.28%`** while keeping occupancy steady (`63.73%` vs `64.10%`).
- **`ib_sw4_w4` over-vectorizes:** sectors rise `+12.3%` vs `ib_sw8_w4` (`120,740 → 135,594`), confirming `subwarp=8` (`uint2`) is the sweet spot.
- **Spill note:** NVRTC reports `local_size_bytes = 0` for all variants; Nsight Compute separately reports `launch__local_mem_per_thread = n/a` under `--clock-control none --cache-control none` (not treated as independent zero-spill confirmation).

---

## 5. Next-Step Recommendations (Not Yet Applied to Production)

1. **Candidate A — `max_splits=64` for `B×H = 1` long-context decode (plus optional parallel/tree merge):**
   - Raising `max_splits` from `16` to `64` (scoped to `B×H = 1`, or re-evaluated on `B×H ∈ {2, 4}` first on a fresh holdout) resolves both Stage 1I-4 `bh=1` losses AND `fp32 d=64 bh=1` at `S_k=10247`, delivering **`16/16` wins** across tune + holdout (`1.12×–1.46×` FP32 at `s=32`, `1.04×–1.39×` FP16 at `s=64`).
   - Consider a parallel warp-reduction merge kernel to cut `s=64` merge latency (`~7.7 µs`) before lifting `min_bh=2` in production.
2. **Candidate B — `vec_h4_4k_sw8_w4` kernel for `FP16-in16 d=32`:**
   - Replace the experimental scalar `d=32` FP16 partial emitter with the `subwarp=8` (`uint2`, 4 keys/warp) variant (guarded by existing alignment fallback + `any_nan` propagation), keeping `d=64/128` unchanged.
   - Integrate into `cuda_codegen.py` behind `enable_experimental_decode_splitk` first, run Python/C++20 parity + full CUDA test suite, and validate on a fresh Stage 1I-6 holdout before promoting `decode_splitk_fp16_in16_d32_w4_exp`.
3. **Hardware scope:** All findings apply strictly to `NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs).
