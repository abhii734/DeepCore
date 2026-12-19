# DeepCore Stage 1I-5B — FP16-in16 `d=32` Vectorized FlashDecoding (`vec_h4_4k_sw8_w4`)

Experimental integration on branch `stage-1i5-decode-optimization`, building on the preserved Stage 1I-5A commit **`8185397`** (`feat(attention): add experimental bh=1 split-k decode paths`).

**Scope:** Candidate B (`decode_splitk_fp16_in16_d32_vec_h4_4k_sw8_w4_exp`) remains experimental (`holdout_validated=False`, `production_enabled=False`, `arch_performance_validated=False`). Hardware measurements are strictly scoped to **`NVIDIA GeForce RTX 2050`** (`sm_86`, 16 SMs).

---

## 1. Design & Isolation

- **New config:** `decode_splitk_fp16_in16_d32_vec_h4_4k_sw8_w4_exp` (`kernel_family="flash_decoding_splitk_vec_h4_4k_sw8_w4"`) in separate `DECODE_SPLITK_VEC_EXPERIMENTAL_REGISTRY` (`src/deepcore/backends/attention_registry.py`), gated behind `enable_experimental_fp16_d32_vec=True` (requires `enable_experimental_decode_splitk=True`).
- **Kernel geometry:** `subwarp=8`, 4 keys/warp, 4 FP16 elements/lane (`uint2` = 8 B/lane, 256 B/warp), `num_warps=4` (128 threads/CTA), uniform `j_base` loop so `__shfl_xor_sync(0xffffffffu, ...)` never diverges on partial tails.
- **Reconfirmed compiler/profiler resources:** `48` registers/thread, `2,176 B` static shared memory (`s_m[16]=64 + s_l[16]=64 + s_o[16][32]=2048`), NVRTC `local_size_bytes=0`.
- **Precision & merge contract:** FP32 accumulation, FP32 partial `(po, pm, pl)` workspace (`256`-byte aligned), unmodified FP32 `d=32` merge kernel, explicit `any_nan` propagation (FP16 `65,520` overflow stays non-finite), zero-workspace `num_splits=1` direct output.
- **Alignment & scalar fallback:**
  - Host dispatch in both Python (`CudaBackend._execute`) and standalone C++20 (`deepcore_runner.cpp`) checks `((q_ptr | k_ptr | v_ptr) & 7) == 0` and falls back to the unmodified scalar `d=32` kernel (`SPLITK_FALLBACK` directive in `.dplan`) whenever any input pointer is misaligned.
  - Inside the vectorized kernel, defense-in-depth `row_stride_ok` and 8-byte `K`/`V` alignment checks guard all `uint2` loads.
- **AST-level isolation vs `8185397`:**
  - `cuda_codegen.py` changed functions: `['generate_cuda_source', 'splitk_kernel_names']` only.
  - `attention_registry.py` changed functions: `['select_decode_splitk_plan_for_node']` only.
  - Candidate A (`bh == 1`, `max_splits=32/64`), `d=64/128` kernels, `emit_attention_decode_splitk_source`, `memory.py`, GEMM, Stage 1F/1G frozen kernels, and dynamic-SMEM disablement are unchanged.

---

## 2. Integrated-Runtime Reproduction (`40` Paired CUDA Graph Blocks, `k_reps=20`)

> Uses the Stage 1I-5 exploration shapes from [stage1i5-manifest.json](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i5-manifest.json). This is reproduction evidence only, **NOT an independent holdout**.

Raw artifacts: [stage1i5b-runtime-repro.json](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i5b-runtime-repro.json) · [verify_stage1i5b_runtime.py](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/scripts/verify_stage1i5b_runtime.py).

- **`8/8` wins vs scalar `d=32`** (`1.02×–1.54×`)
- **`8/8` wins vs Stage 1G baseline** (`3.11×–5.81×`)
- **`7W / 1T / 0L` vs matching-I/O FP16 cuBLAS** (`ib_ho_1x9x1x1097_d32_cv` is a statistical **tie**: `1.01×`, 95% CI `[-0.25, 0.00] µs`, not claimed as a win)
- **`workspace_alloc_count == 1`** on every workload

| Group | Shape | `s` | Base (µs) | cuBLAS (µs) | Scalar (µs) | Vec (`part + mrg`) | vs cuBLAS (95% CI µs) | vs Scalar | vs Base | WS (B) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| `tune` | `ib_tune_2x5x1x887_d32_nc` | `8` | `58.1` | `15.7` | `20.0` | `13.0` (`11.3 + 2.0`) | `1.21× W` (`[-2.79, -2.59]`) | `1.54×` | `4.47×` | `11,264` |
| `tune` | `ib_tune_3x4x1x1409_d32_cv` | `8` | `99.5` | `28.0` | `31.5` | `26.1` (`24.4 + 2.0`) | `1.07× W` (`[-1.96, -1.69]`) | `1.21×` | `3.81×` | `13,312` |
| `tune` | `ib_tune_1x7x1x2203_d32_nc` | `16` | `142.2` | `26.0` | `27.6` | `24.5` (`22.1 + 2.7`) | `1.06× W` (`[-1.74, -1.48]`) | `1.13×` | `5.81×` | `15,360` |
| `tune` | `ib_tune_2x8x1x3119_d32_nc` | `8` | `203.3` | `76.6` | `71.2` | `65.3` (`64.1 + 2.9`) | `1.17× W` (`[-11.67, -10.78]`) | `1.09×` | `3.11×` | `17,408` |
| `ho` | `ib_ho_1x9x1x1097_d32_cv` | `16` | `78.5` | `18.6` | `18.8` | `18.5` (`16.0 + 3.4`) | `1.01× T` (`[-0.25, 0.00]`) | `1.02×` | `4.25×` | `19,968` |
| `ho` | `ib_ho_2x7x1x1699_d32_nc` | `8` | `112.9` | `39.5` | `39.7` | `34.7` (`32.9 + 2.8`) | `1.14× W` (`[-5.02, -4.15]`) | `1.15×` | `3.26×` | `15,360` |
| `ho` | `ib_ho_1x12x1x2699_d32_cv_mid` | `8` | `126.1` | `51.5` | `39.9` | `32.4` (`30.6 + 2.8`) | `1.59× W` (`[-19.20, -18.71]`) | `1.23×` | `3.89×` | `13,312` |
| `ho` | `ib_ho_2x4x1x4051_d32_nc` | `16` | `260.3` | `54.8` | `48.8` | `45.3` (`42.9 + 3.5`) | `1.21× W` (`[-9.55, -9.04]`) | `1.08×` | `5.74×` | `17,408` |

---

## 3. Nsight Compute (`2×4×1×4051 d=32 s=16`, `--clock-control none --cache-control none`)

Summary: [stage1i5b-ncu.json](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i5b-ncu.json) · [stage1i5b-ncu.csv](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i5b-ncu.csv) (raw captures: `ncu_1i5b_vec_4051_aligned.csv`, `ncu_1i5b_scalar_4051_aligned.csv`, `ncu_1i5b_vec_4051_misaligned_k1.csv`).

| Target | Launched Kernel | `dram__throughput` | Read / Write (B) | Regs / SMEM | Active Warps | Issue Active | Global LD Req / Sectors | NCU Local |
| --- | --- | ---: | --- | --- | ---: | ---: | --- | --- |
| `vec_4051_aligned` | `..._vec_h4_4k_sw8_w4_w4_full` | **`85.96%`** | `4,169,472` / `365,696` | **`48` / `2,176`** | `63.85%` | `21.97%` | **`18,384` / `121,418`** | `n/a` |
| `scalar_4051_aligned` | `..._fp16_d32_w4_full` | `79.54%` | `4,701,184` / `687,360` | `33` / `544` | `64.10%` | `32.70%` | `65,328` / `130,656` | `n/a` |
| `vec_4051_misaligned_k1` | **`..._fp16_d32_w4_full`** | `75.51%` | `4,165,376` / `443,264` | `33` / `544` | `64.59%` | `36.17%` | `65,328` / `158,198` | `n/a` |

- **Load-request vs DRAM-traffic distinction:** The **`71.86%`** reduction (`65,328 → 18,384`) is in **global load requests** (`l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`), NOT DRAM traffic. The measured **global load-sector** reduction (`l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`) is **`7.07%`** (`130,656 → 121,418`).
- **Misaligned fallback confirmed:** `vec_4051_misaligned_k1` (`K` offset by 1 FP16 element) dispatched directly to the unmodified scalar kernel `deepcore_attn_splitk_fp16_d32_w4_full`.
- **Spill note:** NVRTC reports `local_size_bytes = 0` for vectorized, scalar fallback, and merge kernels. NCU separately reports `launch__local_mem_per_thread = n/a` under `--clock-control none --cache-control none` (not treated as independent zero-spill confirmation).

---

## 4. Tests & Known Verification Status

- `ruff format --check`, `ruff check`, `ty check` on `src`, `tests`, `scripts/verify_stage1i5b_runtime.py`: **pass**.
- `pytest`: **`193 passed`**, **`92.50%` coverage** (gate: 90%).
- `pytest -m cuda --no-cov`: **`78 passed`**.
- `deepcore demo` & `--backend cuda`: `max_abs_error=0`, `correct=yes`.
- **9/9** executable-level `SPLITK_FALLBACK` / `vec_h4_4k_sw8_w4` negative `.dplan` tests rejected.
- **Pre-existing blocker (addressed separately in Stage 1I-5C maintenance fix):** `scripts/check.py --cuda` was blocked by `F401`/`B023` lint errors and one `ty` diagnostic (`k_reps`) in committed `scripts/exp_stage1i5_decode.py` (`5f51763`).
