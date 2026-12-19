# DeepCore Stage 1I-3B — Split-K FlashDecoding Kernel Implementation

Implements production-quality **experimental** (`production_enabled = False`) split-K FlashDecoding and stable merge CUDA kernels, explicit overflow-safe `MemoryPlan` workspace metadata, a deterministic partition-selection helper, and comprehensive unit/CUDA verification on branch `stage-1i-decode-attention` (base `040d9fc`).

Stage 1F/1G/1H production kernels, `ATTENTION_CONFIG_REGISTRY`, `dispatch_attention()`, `TF32`/`FP16-in32` paths, GEMM kernels, and `select_matmul_mode()` remain completely unchanged.

---

## 1. Architecture & Components Added

1. **Split-K & stable merge emitters ([cuda_codegen.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/src/deepcore/backends/cuda_codegen.py)):** `emit_attention_decode_splitk_source(head_dim, *, fp16_io, num_warps=4, causal=False, has_causal_offset=False)` — separate from `generate_cuda_source()` so all Stage 1G frozen FP32 hashes stay bit-identical.
   - Precision paths: **FP32 SIMT** (`fp16_io=False`) and **FP16 I/O with FP32 accumulation & FP32 merge workspace** (`fp16_io=True`). `TF32` and `FP16-in32` are intentionally excluded.
   - Pure register `Q` (no `sQ` padding), warp-strided streaming KV loop with **zero `__syncthreads()` inside the loop**, runtime-aligned `float4`/`float2` (FP32) or `uint2`/`uint` (FP16) loads with scalar fallbacks.
   - Explicit empty/all-masked partition state: `m_p = -inf, l_p = 0, O_p = 0`. Merge skips `l_p <= 0` so `exp(-inf - -inf)` never occurs; `l == 0` outputs `0.0`.
   - Explicit `NaN` propagation (`any_nan` guard) so FP16 overflow (`>= ~65,520`) surfaces as non-finite rather than silently becoming `0.0`.
   - Respects Stage 1I-3A `causal_offset`: omitted offset preserves local 0-based `valid_k = min(1, sk)`; explicit offset uses 64-bit `min(causal_offset + 1, sk)`.
2. **Overflow-safe workspace metadata ([memory.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/src/deepcore/memory.py)):**
   - `WorkspaceAllocation` and `plan_splitk_decode_workspace(owner_node_id, bh, num_splits, head_dim, *, alignment_bytes=256, max_bytes=INT32_MAX)`.
   - Always `DType.FLOAT32` (minimum raw size `4 * bh * num_splits * (d + 2)` bytes), 256-byte aligned disjoint `(po, pm, pl)` offsets, `0 B` for `bh == 0` or `num_splits == 1`, raises `OverflowError` on `int32` element or `max_bytes` overflow.
   - Attached optionally via `MemoryPlan.workspaces` without altering existing `plan_memory()` output.
3. **Experimental registry & split selector ([attention_registry.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/src/deepcore/backends/attention_registry.py)):**
   - `DECODE_SPLITK_CONFIG_REGISTRY` (6 entries: `fp32` / `fp16_in16` × `d ∈ {32, 64, 128}`), **all `production_enabled = False`** (enforced in `__post_init__`).
   - `select_decode_splitk_plan(...)`: deterministic, device-aware (`target_ctas = target_ctas_per_sm * device_profile.sm_count`, capped by `valid_k // min_keys_per_split` and `supported_splits=(1,2,4,8,16)`), explicitly rejects `tf32` and `fp16_in32`.

### Measured Live NVRTC Attributes (`NVIDIA GeForce RTX 2050`, `sm_86`)

| Config ID | Regs/Thread | Static SMEM (B) | Local Spill (B) | `production_enabled` |
| --- | ---: | ---: | ---: | --- |
| `decode_splitk_fp32_d32_w4_exp` | `35` | `544` | `0` | `False` |
| `decode_splitk_fp32_d64_w4_exp` | `36` | `1,056` | `0` | `False` |
| `decode_splitk_fp32_d128_w4_exp` | `40` | `2,080` | `0` | `False` |
| `decode_splitk_fp16_in16_d32_w4_exp` | `33` | `544` | `0` | `False` |
| `decode_splitk_fp16_in16_d64_w4_exp` | `40` | `1,056` | `0` | `False` |
| `decode_splitk_fp16_in16_d128_w4_exp` | `40` | `2,080` | `0` | `False` |

---

## 2. Correctness Verification

Suite: [test_decode_splitk.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/tests/test_decode_splitk.py) (vs FP64 NumPy oracle).

- **`540` matrix runs (`d ∈ {32,64,128}` × `{fp32, fp16_in16}` × `18` shapes × `splits ∈ {1,2,4,8,16}`):** `0` unexpected failures, `0` local spills.
- Covers `S_k = 0/1/5/17`, primes (`257, 521`), `causal_offset = None / 0 / mid / end / INT32_MAX`, `align = 1`, `[1e-4, 1e4]`, `1e-5` subnormals, `2e-8` FTZ, `65,518`, and `65,520` overflow (classified separately as expected non-finite output; `std=50` classified separately for FP16 high-variance rounding).
- Direct synthetic merge-kernel test confirms all-empty (`-inf, 0, 0`) → exact `0.0`, single active `+80` logit, and extreme `-1000` vs `+20` gap with zero `NaN`s.

---

## 3. Paired CUDA Graph Benchmark (`stage1i-splitk.json`, 40 Blocks, 5,000-Resample Bootstrap)

Uses the **un-tuned default** `select_decode_splitk_plan()` (`target_ctas_per_sm=4`, `min_keys_per_split=64`, floor power-of-two rounding) so losses are surfaced honestly rather than masked.

| Family | Shape (`S_q=1`) | `s` | Total (µs) | Part (µs) | Merge (µs) | Base (µs) | cuBLAS (µs) | vs Base | vs cuBLAS | 95% CI on `Δ_mat` (µs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `fp32_simt` | `2x8x1x512_d32` | `4` | `24.1` | `22.6` | `1.7` | `59.9` | `24.9` | `2.49×` | `1.03×` | `[-1.0, -0.7]` |
| `fp32_simt` | `1x5x1x769_d64` | `8` | `23.3` | `21.3` | `1.9` | `151.3` | `25.1` | `6.48×` | `1.07×` | `[-1.5, -1.2]` |
| `fp32_simt` | `2x8x1x1024_d64` | `4` | `82.0` | `79.7` | `1.7` | `197.1` | `84.1` | `2.40×` | `1.02×` | `[-2.4, -0.5]` |
| `fp32_simt` | `1x9x1x1291_d128` | `8` | `115.8` | `113.5` | `2.8` | `350.0` | `123.9` | `3.02×` | `1.07×` | `[-8.9, -5.6]` |
| `fp32_simt` | `1x4x1x2048_d128` | `16` | `83.5` | `80.4` | `3.3` | `585.2` | `88.9` | `7.01×` | `1.06×` | `[-6.2, -4.6]` |
| `fp32_simt` | `1x4x1x4096_d128` | `16` | `161.1` | `157.0` | `3.6` | `1119.9` | `170.7` | `6.95×` | `1.06×` | `[-10.8, -8.2]` |
| `fp32_simt` | `2x8x1x2048_d128` *(tie)* | `4` | `338.1` | `337.5` | `2.5` | `612.5` | `335.6` | `1.81×` | `0.99×` | `[-23.4, +14.7]` |
| `fp32_simt` | `1x8x1x128_d64_short` | `2` | `8.9` | `7.4` | `2.4` | `26.0` | `10.2` | `2.92×` | `1.15×` | `[-1.5, -1.3]` |
| `fp16_in16` | `2x8x1x512_d32` *(loss)* | `4` | `20.3` | `17.2` | `2.7` | `33.5` | `16.3` | `1.65×` | `0.80×` | `[+3.8, +4.1]` |
| `fp16_in16` | `1x5x1x769_d64` *(loss)* | `8` | `22.1` | `13.4` | `2.7` | `91.2` | `18.0` | `4.13×` | `0.81×` | `[+4.1, +4.4]` |
| `fp16_in16` | `2x8x1x1024_d64` *(loss)* | `4` | `52.3` | `51.3` | `2.4` | `102.3` | `48.4` | `1.96×` | `0.93×` | `[+3.6, +3.9]` |
| `fp16_in16` | `1x9x1x1291_d128` | `8` | `61.1` | `59.8` | `2.8` | `208.2` | `69.6` | `3.40×` | `1.14×` | `[-8.6, -8.1]` |
| `fp16_in16` | `1x4x1x2048_d128` | `16` | `44.9` | `42.3` | `3.5` | `324.9` | `49.4` | `7.24×` | `1.10×` | `[-4.4, -3.6]` |
| `fp16_in16` | `1x4x1x4096_d128` | `16` | `84.7` | `81.7` | `3.0` | `696.2` | `93.1` | `8.22×` | `1.10×` | `[-9.2, -7.4]` |
| `fp16_in16` | `2x8x1x2048_d128` | `4` | `160.7` | `159.2` | `2.5` | `330.8` | `168.3` | `2.06×` | `1.05×` | `[-15.8, -4.4]` |
| `fp16_in16` | `1x8x1x128_d64_short` *(loss)* | `2` | `10.3` | `9.0` | `2.5` | `12.7` | `7.9` | `1.24×` | `0.77×` | `[+2.4, +2.6]` |

**Key comparison vs Stage 1I-2 scratch sweep:**
- `fp32_simt` matches scratch closely (`115.8` vs `115.8`, `161.1` vs `159.2`, `23.3` vs `24.0`, `82.0` vs `82.1`), beating baseline `8/8` and FP32 cuBLAS `7/8` (1 tie on `2x8x1x2048_d128`).
- `fp16_in16` matches scratch on all four `d=128` shapes (`61.1`, `44.9`, `84.7`, `160.7 µs`; `1.05×–1.14×` vs FP16 cuBLAS).
- The **4 `fp16_in16` losses** (`d=32/64`) come directly from `select_decode_splitk_plan()`'s **conservative floor rounding (`<= desired`) and `min_keys_per_split=64`**, which selected half as many splits as Stage 1I-2's best (`s=4` vs `s=8`, `s=8` vs `s=16`, `s=2` vs `s=8`). This will be tuned cleanly with independent holdout validation in Stage 1I-3C/1I-4.

Raw data (incl. `ev_splitk_prealloc_ms`, `ev_splitk_with_ws_alloc_ms`, `ev_baseline_ms`, and all unnormalized replay samples): [stage1i-splitk.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i-splitk.json).

---

## 4. Nsight Compute Evidence (`dram__throughput.avg.pct_of_peak_sustained_elapsed`, `ncu` 2026.4.1, `--clock-control none --cache-control none`)

| Target | Kernel | Grid / Blk | Duration (µs) | **`dram__throughput`** | `dram__bytes_read` | `dram__bytes_write` | Regs / SMEM / Spill | `sm__warps_active` | Stalls (`long_sb`/`bar`/`mio`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `fp32_1x9x1x1291_d128_s8` | `splitk` | `72` / `128` | `116.9` | **`94.23%`** | `11,941,888 B` | `370,816 B` | `40` / `2,080 B` / `0` | `35.92%` | `38.24` / `0.39` / `0.01` |
| `fp32_1x9x1x1291_d128_s8` | `merge` | `9` / `128` | `4.0` | `16.01%` | `45,824 B` | `23,680 B` | `36` / `0 B` / `0` | `5.06%` | `1.92` / `0.00` / `0.00` |
| `fp16_1x9x1x1291_d128_s8` | `splitk` | `72` / `128` | `64.6` | **`89.50%`** | `5,964,928 B` | `494,336 B` | `40` / `2,080 B` / `0` | `33.78%` | `15.24` / `0.24` / `0.01` |
| `fp16_1x9x1x1291_d128_s8` | `merge` | `9` / `128` | `3.7` | `14.19%` | `45,952 B` | `11,008 B` | `36` / `0 B` / `0` | `5.53%` | `1.95` / `0.00` / `0.00` |
| `fp32_1x4x1x4096_d128_s16` | `splitk` | `64` / `128` | `161.5` | **`95.46%`** | `16,793,344 B` | `442,880 B` | `40` / `2,080 B` / `0` | `32.27%` | `34.35` / `0.05` / `0.00` |
| `fp32_1x4x1x4096_d128_s16` | `merge` | `4` / `128` | `5.2` | `11.55%` | `41,856 B` | `25,344 B` | `36` / `0 B` / `0` | `5.32%` | `4.65` / `0.00` / `0.00` |
| `fp16_1x4x1x4096_d128_s16` | `splitk` | `64` / `128` | `86.0` | **`92.07%`** | `8,403,840 B` | `443,264 B` | `40` / `2,080 B` / `0` | `32.97%` | `17.59` / `0.04` / `0.00` |
| `fp16_1x4x1x4096_d128_s16` | `merge` | `4` / `128` | `5.1` | `11.55%` | `41,600 B` | `23,680 B` | `36` / `0 B` / `0` | `8.19%` | `2.13` / `0.00` / `0.00` |

`dram__throughput.avg.pct_of_peak_sustained_elapsed` of **`89.50%–95.46%`** with `0.00–0.01` MIO throttle and `0` spills directly confirms the `d=128` split-K kernels are genuinely DRAM-bandwidth-bound on RTX 2050 (`sm_86`).

---

## 5. Known Limitations & Unresolved Work for Stage 1I-3C

1. **Runtime integration deferred:** Persistent workspace allocation/reuse in `CudaBackend` and standalone C++20 `deepcore_runner` (`.dplan` multi-kernel decode+merge descriptor + stream/launch optimization) belongs to Stage 1I-3C.
2. **Split-count heuristic (`select_decode_splitk_plan`)** under-splits the 4 `fp16_in16 d=32/64` shapes (`target_ctas_per_sm=4` + floor rounding + `min_keys_per_split=64`); revisit with `target_ctas_per_sm` / ceiling rounding + independent holdout before promotion.
3. **`TF32` and `FP16-in32` decode** remain on existing Stage 1G kernels.
4. **Hardware scope:** All measurements apply strictly to `NVIDIA GeForce RTX 2050` (`sm_86`).
