# DeepCore Stage 1I-6 — Final FlashDecoding Configuration Promotion Audit

Applied **exactly four** conditional production promotions (`holdout_validated=True`, `production_enabled=True`) based on the frozen Stage 1I-5C independent holdout ([f7a6b7b](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/docs/STAGE1I5C_HOLDOUT_AUDIT.md)) on branch `stage-1i5-decode-optimization`. All other experimental configurations remain `holdout_validated=False`, `production_enabled=False`. No commit, tag, or push was performed.

**Hardware scope:** **`NVIDIA GeForce RTX 2050`** (`sm_86`, 16 SMs), validated strictly via `is_validated_rtx2050_decode_profile(device_profile)`. Other GPUs (including unnamed `DEFAULT_RTX2050_PROFILE`, other `sm_86` SKUs, and `sm_75/80/89/90`) stay on existing attention paths.

---

## 1. Pre-Edit Integrity & Frozen Invariants

Verified against commit `f7a6b7b` and [stage1i5c-manifest.json](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i5c-manifest.json) before modifying production flags:

| Artifact / File | Manifest SHA-256 | Pre-edit Match (`f7a6b7b`) |
| --- | --- | --- |
| Policy (`target_ctas_per_sm=5, min_keys=32, ceil, base=16, bh1_fp32=32, bh1_fp16=64`) | `32cb8369327cc280553fed211929f4176431b90575104a4f8b7112d973ef9ca3` | Unchanged |
| `src/deepcore/backends/attention_registry.py` | `7fa99c01363998078320ad05fd9d2147768a149c24a2a5c21d7f918f64d30eb3` | Exact (CRLF) |
| `src/deepcore/backends/cuda_codegen.py` | `9ca8e8dbbb9a211289899f104e3fa95fd08a0bc27c8e38d8b9a90ad0aaeac6e0` | Exact (CRLF) |
| `src/deepcore/backends/cuda.py` | `8fa24f06ecb1d8f4e832104c2e02ab7dd675865eb3a953d7fda49c3c3f05ede5` | Exact (CRLF) |
| `src/deepcore/memory.py` | `593388cb63d8c8e0411bd879158ca90c18e06a27e0326f04d54ff330fdbe6e70` | Exact (LF, untouched in Stage 1I-6) |
| `src/deepcore/cpp_runner.py` | `8b65d61b8594fa928f643b9cb42dbc38715643cc711124d59a6d0a4a55769c4c` | Exact (CRLF) |
| `cpp/deepcore_runner.cpp` | `0df6560d912b5c4f32c0f744820339d497a8582379aa5ccc9907fc836a7b5a7f` | Exact (CRLF) |

Post-edit AST hashes and file diffs relative to `f7a6b7b`:

- `attention_registry.py:dispatch_attention`: **UNCHANGED** (`62c247cc90f6`)
- `attention_registry.py:select_decode_splitk_plan`: **UNCHANGED** (`3f80a8389886`)
- `cuda_codegen.py:emit_attention_decode_splitk_source`: **UNCHANGED** (`de32085ffbc2`)
- `cuda_codegen.py:_emit_attention_kernel`: **UNCHANGED** (`f46d75351365`)
- `cuda_codegen.py:_emit_attention_helpers`: **UNCHANGED** (`4a1a35c5a149`)
- `cuda_codegen.py:_emit_attention_tc_helpers`: **UNCHANGED** (`0f981f105905`)
- `src/deepcore/memory.py`: **empty diff**
- Historical Stage 1I-4 and Stage 1I-5C result JSON/CSV/report diffs: **all empty**
- Pre-existing maintenance fix `M scripts/exp_stage1i5_decode.py`: **preserved untouched**

---

## 2. Complete Configuration Promotion Matrix (13 Total: 9 Promoted / 4 Experimental)

| Config ID | Stage | Precision / I/O | `d` | `B×H` | Max Splits | Status | Routing / Restriction |
| --- | --- | --- | ---: | --- | ---: | --- | --- |
| `decode_splitk_fp32_d32_w4_exp` | 1I-4 | `fp32` / `float32` | 32 | ≥ 1 | 16 | **Promoted** | Exact RTX 2050 profile; `bh=1` stays here (`s=16`) |
| `decode_splitk_fp32_d64_w4_exp` | 1I-4 | `fp32` / `float32` | 64 | ≥ 2 | 16 | **Promoted** | Exact RTX 2050 profile |
| `decode_splitk_fp32_d128_w4_exp` | 1I-4 | `fp32` / `float32` | 128 | ≥ 2 | 16 | **Promoted** | Exact RTX 2050 profile (`0.941763x` caveat at `bh=1` kept documented) |
| `decode_splitk_fp16_in16_d64_w4_exp` | 1I-4 | `fp16` / `float16` | 64 | ≥ 2 | 16 | **Promoted** | Exact RTX 2050 profile; FP32 accum & merge |
| `decode_splitk_fp16_in16_d128_w4_exp` | 1I-4 | `fp16` / `float16` | 128 | ≥ 2 | 16 | **Promoted** | Exact RTX 2050 profile; FP32 accum & merge |
| **`decode_splitk_fp32_d64_w4_bh1_s32_exp`** | **1I-6** | `fp32` / `float32` | 64 | **= 1** | **32** | **Promoted** | Stage 1I-5C: `2/2` W vs cuBLAS (`1.07×–1.85×`), DRAM `49.09% → 80.47%` |
| **`decode_splitk_fp32_d128_w4_bh1_s32_exp`** | **1I-6** | `fp32` / `float32` | 128 | **= 1** | **32** | **Promoted** | Stage 1I-5C: `4/4` W vs cuBLAS (`1.08×–1.47×`), `94.77%` DRAM |
| **`decode_splitk_fp16_in16_d128_w4_bh1_s64_exp`** | **1I-6** | `fp16` / `float16` | 128 | **= 1** | **64** | **Promoted** | Stage 1I-5C: `4/4` W vs cuBLAS (`1.03×–1.54×`), `90.74%` DRAM; FP32 accum & merge |
| **`decode_splitk_fp16_in16_d32_vec_h4_4k_sw8_w4_exp`** | **1I-6** | `fp16` / `float16` | 32 | **≥ 2** | **16** | **Promoted** | **8-byte-aligned Q/K/V only**; misaligned production inputs fall back to Stage 1G (`deepcore_attn`). Stage 1I-5C: `8/8` W vs cuBLAS (`1.315×`), `8/8` vs scalar (`1.184×`) |
| `decode_splitk_fp16_in16_d32_w4_exp` | 1I-3B | `fp16` / `float16` | 32 | ≥ 2 | 16 | Experimental | Experimental scalar fallback only (`enable_experimental_decode_splitk=True`) |
| `decode_splitk_fp32_d32_w4_bh1_s32_exp` | 1I-5A | `fp32` / `float32` | 32 | = 1 | 32 | Experimental | Excluded (`0.823×` vs cuBLAS at `S_k=5387`, scalar `d=32` loads) |
| `decode_splitk_fp16_in16_d64_w4_bh1_s64_exp` | 1I-5A | `fp16` / `float16` | 64 | = 1 | 64 | Experimental | Excluded (`0.966×` vs cuBLAS at `S_k=7919`, `8.0 µs` serial merge) |
| `decode_splitk_fp16_in16_d32_w4_bh1_s64_exp` | 1I-5A | `fp16` / `float16` | 32 | = 1 | 64 | Experimental | Excluded (`1W / 1T` vs cuBLAS at `S_k=1543`) |

---

## 3. Runtime Eligibility Rules & `SPLITK_PROD_FALLBACK` Contract

Single source of truth: `is_decode_splitk_promotion_eligible(...)` and `select_production_decode_splitk_plan_for_node(...)` in [attention_registry.py](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/src/deepcore/backends/attention_registry.py).

- **Device gate:** `is_validated_rtx2050_decode_profile(device_profile)` must return `True` (`NVIDIA GeForce RTX 2050`, `sm_86`, 16 SMs).
- **Shape / dtype / precision gates:** `Sq == 1`; only explicit `("fp32", "float32")` and `("fp16", "float16")` (`tf32`, `fp16`-in-`float32`, `float64`, `d ∉ {32, 64, 128}` excluded). `DEFAULT_SPLITK_MAX_SPLITS` remains `16`.
- **Causal contract:** `causal=True` requires an explicit non-`None` `causal_offset`; `causal_offset=None` stays on Stage 1F/1G local-index semantics. Explicit `0` and positive offsets preserve exact offset-aware semantics in both backends.
- **Precision & NaN contract:** FP16-in16 partial states, workspace, and merge remain FP32 (`accum_dtype="float32"`, `workspace_dtype="float32"`). Existing `any_nan` / FP16 `65,520` non-finite overflow propagation is preserved on both aligned vectorized and misaligned Stage 1G fallback paths.
- **Candidate B production misaligned fallback (`SPLITK_PROD_FALLBACK`):**
  - In production mode (`enable_experimental_decode_splitk=False`), `generate_cuda_source(..., prod_fallback_dispatches=...)` passes `include_scalar_fallback=False` to `emit_attention_decode_splitk_fp16_d32_vec_h4_4k_sw8_w4_source`, stripping out the experimental scalar `d=32` split-K kernel and emitting the unmodified non-experimental Stage 1G kernel (`deepcore_attn`, `15,360 B` static SMEM, `min_cc=80`).
  - [cuda.py](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/src/deepcore/backends/cuda.py) checks `((int(q.data.ptr) | int(k.data.ptr) | int(v.data.ptr)) & 7) == 0`; when misaligned, it launches `_splitk_prod_fallback_kernels[node.id]` with no workspace or merge launch (and handles `sk == 0 -> out.fill(0)`).
  - [cpp_runner.py](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/src/deepcore/cpp_runner.py) emits `SPLITK_PROD_FALLBACK {node_id} {kernel_name} {gx} {gy} {bx} {by} {static_smem_bytes} {min_cc}` instead of `SPLITK_FALLBACK` in production mode (while preserving `enable_experimental_fp16_d32_vec` forwarding in experimental mode).
  - [deepcore_runner.cpp](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/cpp/deepcore_runner.cpp) enforces mutual exclusion with `SPLITK_FALLBACK`, requires exactly one fallback directive on `vec_d32`, rejects `SPLITK_PROD_FALLBACK` on non-vec configs, validates `min_cc >= 80`, `block == (128, 1)`, `grid == (1, bh)` (for `bh > 0`), rejects duplicates/orphans/trailing tokens/malformed records, checks device CC & static SMEM limits, and applies the identical runtime `((ptrs[0] | ptrs[1] | ptrs[2]) & 7ull) == 0ull` guard.

---

## 4. Modified Files

- [src/deepcore/backends/attention_registry.py](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/src/deepcore/backends/attention_registry.py) — registry flags, `PROMOTED_STAGE1I6_BH1_CONFIG_IDS`, `_STAGE1I5C_PROMOTED_EVIDENCE`, `arch_performance_validated`, `is_decode_splitk_promotion_eligible`, `select_production_decode_splitk_plan_for_node`.
- [src/deepcore/backends/cuda_codegen.py](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/src/deepcore/backends/cuda_codegen.py) — `prod_fallback_dispatches` (`Mapping[str, AttentionDispatchResult] | None`), `include_scalar_fallback` flag on Candidate B emitter, unmodified Stage 1G fallback emission.
- [src/deepcore/backends/cuda.py](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/src/deepcore/backends/cuda.py) — production routing via `select_production_decode_splitk_plan_for_node`, `_splitk_prod_fallback_kernels` loading and misaligned Stage 1G launch path.
- [src/deepcore/cpp_runner.py](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/src/deepcore/cpp_runner.py) — production routing, `SPLITK_PROD_FALLBACK` export, experimental `enable_experimental_fp16_d32_vec` forwarding preserved.
- [cpp/deepcore_runner.cpp](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/cpp/deepcore_runner.cpp) — `SplitKProdFallbackSpec` parsing, validation, function loading, and runtime alignment guard.
- [tests/test_decode_splitk.py](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/tests/test_decode_splitk.py) — updated 5 pre-1I-6 assertions; added `test_stage1i6_promotion_matrix_and_exclusions_cpu` and `test_stage1i6_production_routing_alignment_and_cpp_parity_gpu` (multi-node shared workspace `33,280 B`, `workspace_alloc_count == 1`, Python/C++20 production parity, actual pointer offsets `0/1/2/3/4` with causal `None/0/173`, FP16 `65,520` overflow propagation on aligned and misaligned paths, and 10 executable-level `SPLITK_PROD_FALLBACK` negative tests).
- [scripts/exp_stage1i5_decode.py](file:///C:/Users/visab/OneDrive/Documents/GitHub/DeepCore/scripts/exp_stage1i5_decode.py) — pre-existing maintenance lint/type fix preserved unstaged.

---

## 5. Verification Results

`uv run --no-sync python scripts/check.py --cuda` — **EXIT `0` (`All requested checks passed.`)**:

- `ruff format`: `77 files left unchanged`
- `ruff check`: `All checks passed!`
- `ty check`: `All checks passed!`
- `pytest`: **`195 passed`**, **`92.32%` coverage** (gate: `90%`)
- `deepcore demo`: `max_abs_error=0`, `correct=yes`
- `pytest -m cuda --no-cov`: **`79 passed`** (including all 8 CUDA tests in `test_decode_splitk.py`, Stage 1F/1G hash checks, and C++20 runner tests)
- `deepcore demo --backend cuda`: `max_abs_error=0`, `correct=yes`
- `git diff --check`: clean (no whitespace errors), `git diff --cached --stat`: empty (no staged changes).

---

## 6. Remaining Performance & Validation Limitations

1. **FP32 `d=32`, `B×H=1` (`decode_splitk_fp32_d32_w4_bh1_s32_exp`):** remains experimental on Stage 1I-4 `s=16` in production; scalar 4-byte loads trailed cuBLAS at `S_k=5387` (`0.823×`). Sub-warp vectorized FP32 `d=32` loads are a future optimization candidate.
2. **FP16-in16 `d=64`, `B×H=1` (`decode_splitk_fp16_in16_d64_w4_bh1_s64_exp`):** remains experimental; trailed cuBLAS by `1.1 µs` (`0.966×`) at `S_k=7919` behind the `8.0 µs` serial single-CTA merge loop at `s=64`. A parallel/tree merge could close this gap.
3. **FP16-in16 `d=32`, `B×H=1` (`decode_splitk_fp16_in16_d32_w4_bh1_s64_exp`):** remains experimental (`1W / 1T` vs cuBLAS); extending `vec_h4_4k_sw8_w4` to `bh=1` is untested.
4. **C++20 standalone misaligned execution:** `deepcore_runner.exe` allocates device buffers with `cuMemAlloc` (256-byte aligned), so normal C++20 runs always satisfy the 8-byte alignment guard; actual non-zero pointer offsets (`1, 2, 3, 4` FP16 elements) are exercised directly on the live GPU via `CudaBackend.run_device(...)`, while C++20 validates `SPLITK_PROD_FALLBACK` structure, mutual exclusion, and dispatch code paths.
5. **Hardware & spill reporting scope:** Performance promotion applies solely to `NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs). NVRTC `local_size_bytes = 0` is distinct from Nsight Compute's `launch__local_mem_per_thread = n/a` metric (the latter is not claimed as independent hardware zero-spill proof).
