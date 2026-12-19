# DeepCore Stage 1I-3C — FlashDecoding Runtime Integration & Workspace Reuse

Integrates the experimental (`production_enabled = False`) FP32 SIMT and FP16-in16 split-K FlashDecoding kernels into DeepCore's `MemoryPlan`, Python `CudaBackend`, and standalone C++20 `deepcore_runner`, after calibrating and freezing a deterministic, device-aware split-selection policy on `NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs).

Base branch: `stage-1i-decode-attention` (HEAD `040d9fcc10ee33f4f6cc0bd14d3f1ebfa7ec4ef636a660e7396d7976bc2be834`). No commits, tags, pushes, resets, or rebases were performed. Stage 1F/1G/1H production kernels, `ATTENTION_CONFIG_REGISTRY`, `dispatch_attention()`, `TF32` and `FP16-in32` decode paths, GEMM emitters/dispatcher, and the dynamic-SMEM experimental kernel remain unchanged.

---

## 1. Split-Selection Calibration (Stage 1I-3C-1)

Script: [calibrate_stage1i_splits.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/scripts/calibrate_stage1i_splits.py) · Raw data: [stage1i-split-calibration.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i-split-calibration.json).

Measured every `(family, shape, num_splits)` for `num_splits ∈ {1, 2, 4, 8, 16}` alongside matching-I/O cuBLAS on the 8 validated Stage 1I-3B `BENCH_SHAPES` (`40` randomized paired CUDA Graph blocks, `k_reps=20`, 5,000-resample bootstrap). No Stage 1I-4 holdout manifest was inspected or used.

### Candidate Policy Matrix Summary (`3 × 3 × 3 × 2 = 54` policies)

- `target_ctas_per_sm ∈ {3, 4, 5}`
- `min_keys_per_split ∈ {32, 64, 128}`
- `rounding ∈ {"floor", "ceil", "nearest"}`
- `max_splits ∈ {8, 16}`

| Policy (`t`, `minK`, `rounding`, `maxS`) | All W/T/L | All Geomean vs cuBLAS | All Min | Oracle Gap | FP32 W/T/L (GM) | FP16-in16 W/T/L (GM) | Total WS (16 runs) | Empty Splits |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| **Selected:** `(5, 32, ceil, 16)` | **`16/0/0`** | **`1.111×`** | **`1.009×`** | **`1.019×`** | **`8/0/0` (`1.108×`)** | **`8/0/0` (`1.114×`)** | `566 KB` | `0` |
| `(5, 32, ceil, 8)` | `13/0/3` | `1.070×` | `0.891×` | `1.058×` | `8/0/0` (`1.111×`) | `5/0/3` (`1.030×`) | `408 KB` | `0` |
| `(4, 32, ceil, 16)` | `14/0/2` | `1.073×` | `0.809×` | `1.055×` | `8/0/0` (`1.106×`) | `6/0/2` (`1.041×`) | `378 KB` | `0` |
| `(5, 64, ceil, 16)` | `14/0/2` | `1.047×` | `0.779×` | `1.081×` | `8/0/0` (`1.065×`) | `6/0/2` (`1.030×`) | `537 KB` | `0` |
| **Stage 1I-3B baseline:** `(4, 64, floor, 16)` | `12/0/4` | `1.012×` | `0.779×` | `1.119×` | `8/0/0` (`1.063×`) | `4/0/4` (`0.962×`) | `349 KB` | `0` |

### Root Cause of Stage 1I-3B FP16-in16 Regressions

Every one of the four Stage 1I-3B `fp16_in16` regressions turns into a statistically significant win against FP16 cuBLAS under `(5, 32, ceil, 16)` (`0` empty partitions):

| Shape (`fp16_in16`) | Stage 1I-3B (`s`) | Stage 1I-3B Ratio | Calibrated (`s`) | Calibrated Ratio | CTA Count | Imbalance | Workspace (B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2x8x1x512_d32` | `4` | `0.809×` (L) | `8` | **`1.179×` (W)** | `128` | `1.00` | `17,408` |
| `1x5x1x769_d64` | `8` | `0.891×` (L) | `16` | **`1.137×` (W)** | `80` | `1.44` | `21,504` |
| `2x8x1x1024_d64` | `4` | `0.935×` (L) | `8` | **`1.099×` (W)** | `128` | `1.00` | `33,792` |
| `1x8x1x128_d64_short` | `2` | `0.779×` (L) | `4` | **`1.143×` (W)** | `32` | `1.00` | `8,704` |

**Why the unified policy is appropriate:** Each `num_warps=4` block uses only `33–40` registers/thread and `544–2,080 B` static SMEM (up to `12` resident blocks/SM on Ampere `sm_86`). Because FP16 loads transfer half the bytes per warp-step of FP32, hiding DRAM latency on `bh=16` or `bh=5` requires higher concurrent warp occupancy (`5–8 CTAs/SM`). Ceiling rounding at `target_ctas_per_sm=5` hits `s=8` (`128 CTAs`) for `bh=16` instead of `s=4` (`64 CTAs`), while `min_keys_per_split=32` avoids throttling `sk=128` down to `s=2` and `max_splits=16` prevents starving `bh=4/5`. Merge latency remains modest (`1.6–5.0 µs`), so no dtype branch or shape lookup table is required.

- Note on calibration scope: `(5, 32, ceil, 16)` is frozen against the RTX 2050 (`sm_86`, `sm_count=16`) evidence profile. On `fp32_simt` alone, `(5, 32, ceil, 8)` had a slightly higher geomean (`1.111×` vs `1.108×`) and lower workspace (`204 KB` vs `283 KB`), but `max_splits=8` caused `3/8` losses on `fp16_in16`. The unified `max_splits=16` policy sacrifices only `0.3%` FP32 geomean (`1.3%` on `1x9x1x1291_d128`) to achieve `16/16` wins with one simple rule.

---

## 2. Workspace, Runtime & Dispatch Design

### `MemoryPlan` Workspace Integration ([memory.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/src/deepcore/memory.py))

- `WorkspaceAllocation` adds `buffer_id: int = 0` (`-1` when `bh == 0` or `num_splits == 1`, zero bytes allocated).
- Raw FP32 partial-state minimum remains `4 * bh * num_splits * (head_dim + 2)` bytes with 256-byte aligned, mutually disjoint `(offset_po_bytes, offset_pm_bytes, offset_pl_bytes)` regions and `int32`/byte-cap overflow checks.
- `plan_memory(graph, *, node_workspaces=None)` preserves existing default behavior bit-for-bit when `node_workspaces` is omitted. When provided, each split-K node gets lifetime `birth = death = node_index` and shares dedicated workspace `buffer_id = 0` at peak aligned size (`MemoryPlan.workspace_buffer_sizes()`, `MemoryPlan.workspace_bytes`), completely disjoint from activation/input/output/constant tensor buffer namespaces.

### Experimental Eligibility & Production Separation ([attention_registry.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/src/deepcore/backends/attention_registry.py))

- All 6 entries in `DECODE_SPLITK_CONFIG_REGISTRY` remain `production_enabled = False` and `holdout_validated = False`.
- `is_decode_splitk_eligible(graph, node, device_profile=...)` restricts opt-in experimental routing strictly to:
  - `Sq == 1` and `head_dim ∈ {32, 64, 128}`
  - Explicit `("fp32", "float32")` or `("fp16", "float16")` (never `tf32` or `fp16_in32`)
  - Non-causal, **or** causal with explicit `causal_offset is not None` (`causal=True, causal_offset=None` stays on Stage 1F/1G to preserve original local-index `k_idx <= 0` semantics)
  - Device CC and static SMEM limits satisfied.
- `select_decode_splitk_plan(...)` now defaults to `target_ctas_per_sm=5, min_keys_per_split=32, rounding="ceil", max_splits=16`, with optional `forced_splits` for testing specific split counts. `select_decode_splitk_plan_for_node(...)` is shared by Python and C++20 export.

### CUDA Codegen & Python Runtime ([cuda_codegen.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/src/deepcore/backends/cuda_codegen.py), [cuda.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/src/deepcore/backends/cuda.py))

- `generate_cuda_source(..., splitk_plans=None)` emits zero changed characters when `splitk_plans` is omitted; when provided, emits unique prefixed partial+merge kernels per node and guards `_dc_dec_h2f` / `_dc_dec_f2h` helpers with `include_helpers` so multiple FP16 split-K nodes compile cleanly in one module.
- `CudaBackend(..., enable_experimental_decode_splitk=False, decode_splitk_splits=None, workspace_pool=None)` defaults to `False` (zero change to production `compile_graph()` or `CudaBackend()`). When enabled:
  - Allocates 256-byte-aligned persistent workspace buffers **once** into `self._workspace_pool` (shareable across different `CudaBackend` graphs, growing only if a larger peak size is needed).
  - Precomputes cached FP32 `(po, pm, pl)` slice views once; zero workspace allocation occurs on `run()`, `run_device()`, `run_allocated()`, or CUDA Graph replay.
  - Explicitly handles `num_splits == 1` (and `bh == 0`): allocates `0 B` workspace, does not resolve or launch the merge kernel, passes `np.uint64(0)` (`NULL`) for partial pointers, and writes direct output (including `sk == 0` zeros).
  - Preserves C-contiguity checks, FP32 accumulation and FP32 merge workspace for FP16-in16, and explicit `any_nan` propagation for FP16 overflow (`>= 65,520`).

### C++20 Plan Exporter & Standalone Runner ([cpp_runner.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/src/deepcore/cpp_runner.py), [deepcore_runner.cpp](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/cpp/deepcore_runner.cpp))

- Opt-in `enable_experimental_decode_splitk=False` and `decode_splitk_splits=None` parameters on `export_execution_plan` / `run_cpp_plan`; default exports emit zero `WORKSPACE` or `SPLITK_META` lines.
- New `.dplan` directives:
  - `WORKSPACE <ws_id> float32 <aligned_bytes> <raw_bytes> <alignment_bytes>`
  - `SPLITK_META <node_id> <config_id> <precision> <io_dtype> <num_splits> <bh> <sk> <head_dim> <valid_k> <causal> <has_causal_offset> <causal_offset_or_-1> <ws_id> <offset_po> <offset_pm> <offset_pl> <static_smem_bytes> <min_cc> <target_arch> <merge_kernel_name> <merge_grid_x> <merge_block_x>`
  - `OP <node_id> attention_splitk <part_kernel_name> <gx> <gy> <bx> <by> <out_buf_id> <num_scalars> 3 <scalars...> <q> <k> <v>`
- Standalone `deepcore_runner.cpp` validates all metadata without Python: `WORKSPACE` dtype (`float32`), power-of-two alignment, `raw <= aligned <= INT32_MAX`, divisibility, uniqueness; `SPLITK_META` mutual exclusion with `META`, missing/orphan/duplicate checks, precision/io combinations (rejects `tf32` & `fp16_in32`), `head_dim ∈ {32,64,128}`, `num_splits ∈ {1,2,4,8,16}`, `valid_k` formula, `causal_offset` bounds, exact input/output byte sizes, `int32.max` KV element bounds, partial/merge grid matching, `num_splits==1` zero-workspace & no-merge enforcement, disjoint aligned `(po, pm, pl)` bounds checks, `min_cc`, and `static_smem_bytes`.
- Allocates each `WORKSPACE` once via `cuMemAlloc` (checking `ptr % alignment_bytes == 0`), reuses across all sequential split-K ops and all warmup + repeat iterations, passes `CUdeviceptr(0)` with no merge launch when `num_splits == 1`, and reports `workspaces_allocated=` and `workspace_bytes=`.

---

## 3. Integrated Runtime Benchmark (`stage1i-runtime-integration.json`, 40 Paired Blocks)

Script: [benchmark_stage1i_runtime.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/scripts/benchmark_stage1i_runtime.py) · Raw data: [stage1i-runtime-integration.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i-runtime-integration.json).

Benchmarks `CudaBackend(..., enable_experimental_decode_splitk=True)` with `k_reps=20`, 40 randomized paired CUDA Graph blocks, and 5,000-resample bootstrap 95% CIs on `NVIDIA GeForce RTX 2050` (`sm_86`).

| Family | Shape (`S_q=1`) | `s` | Tot (µs) | Part (µs) | Merge (µs) | Base (µs) | cuBLAS (µs) | vs Base | vs cuBLAS | 95% CI `Δ_mat` (µs) | WS (B) | Allocs | `ev_pre` (ms) | `ev_dev` (ms) | `e2e` (ms) | Setup (ms) | Regs P/M | Spill P/M |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `fp32_simt` | `2x8x1x512_d32` | `8` | `24.8` | `22.9` | `3.4` | `61.0` | `25.8` | `2.46×` | `1.04×` | `[-1.6, -0.8]` | `17,408` | `1` | `0.047` | `0.103` | `1.922` | `1.4` | `35/36` | `0/0` |
| `fp32_simt` | `1x5x1x769_d64` | `16` | `24.1` | `22.2` | `4.3` | `152.3` | `25.5` | `6.31×` | `1.06×` | `[-2.0, -1.0]` | `21,504` | `1` | `0.069` | `0.217` | `1.841` | `1.8` | `36/36` | `0/0` |
| `fp32_simt` | `2x8x1x1024_d64` | `8` | `83.1` | `81.9` | `4.0` | `198.2` | `85.1` | `2.39×` | `1.02×` | `[-2.1, -0.7]` | `33,792` | `1` | `0.138` | `0.345` | `4.000` | `0.7` | `36/36` | `0/0` |
| `fp32_simt` | `1x9x1x1291_d128` | `16` | `117.0` | `114.1` | `5.0` | `347.1` | `123.7` | `2.97×` | `1.06×` | `[-7.3, -6.3]` | `75,264` | `1` | `0.171` | `0.183` | `4.876` | `1.7` | `40/36` | `0/0` |
| `fp32_simt` | `1x4x1x2048_d128` | `16` | `82.3` | `79.7` | `3.5` | `531.7` | `88.0` | `6.46×` | `1.07×` | `[-5.9, -5.4]` | `33,280` | `1` | `0.094` | `0.099` | `1.515` | `0.2` | `40/36` | `0/0` |
| `fp32_simt` | `1x4x1x4096_d128` | `16` | `159.3` | `156.4` | `3.3` | `1059.9` | `169.0` | `6.66×` | `1.06×` | `[-10.1, -9.7]` | `33,280` | `1` | `0.193` | `0.185` | `3.225` | `0.4` | `40/36` | `0/0` |
| `fp32_simt` | `2x8x1x2048_d128` | `8` | `312.4` | `310.3` | `2.7` | `555.5` | `326.8` | `1.78×` | `1.05×` | `[-14.8, -14.3]` | `66,560` | `1` | `0.326` | `0.342` | `6.474` | `1.0` | `40/36` | `0/0` |
| `fp32_simt` | `1x8x1x128_d64_short` | `4` | `5.9` | `4.4` | `1.6` | `25.1` | `9.4` | `4.24×` | `1.58×` | `[-3.6, -3.4]` | `8,704` | `1` | `0.022` | `0.036` | `0.203` | `0.2` | `36/36` | `0/0` |
| `fp16_in16` | `2x8x1x512_d32` | `8` | `12.9` | `11.1` | `2.0` | `32.4` | `15.3` | `2.52×` | `1.19×` | `[-2.6, -2.4]` | `17,408` | `1` | `0.025` | `0.084` | `0.291` | `126.8` | `33/36` | `0/0` |
| `fp16_in16` | `1x5x1x769_d64` | `16` | `12.1` | `8.7` | `2.7` | `69.1` | `14.0` | `5.69×` | `1.16×` | `[-2.0, -1.8]` | `21,504` | `1` | `0.022` | `0.048` | `0.286` | `0.7` | `40/36` | `0/0` |
| `fp16_in16` | `2x8x1x1024_d64` | `8` | `43.2` | `41.5` | `2.2` | `101.5` | `47.6` | `2.35×` | `1.10×` | `[-4.5, -4.3]` | `33,792` | `1` | `0.058` | `0.063` | `0.600` | `0.2` | `40/36` | `0/0` |
| `fp16_in16` | `1x9x1x1291_d128` | `16` | `60.8` | `58.3` | `3.2` | `205.8` | `68.6` | `3.38×` | `1.13×` | `[-7.7, -7.6]` | `75,264` | `1` | `0.075` | `0.087` | `0.988` | `0.8` | `40/36` | `0/0` |
| `fp16_in16` | `1x4x1x2048_d128` | `16` | `44.0` | `41.7` | `3.6` | `321.9` | `48.5` | `7.31×` | `1.10×` | `[-4.4, -4.0]` | `33,280` | `1` | `0.055` | `0.072` | `0.801` | `0.2` | `40/36` | `0/0` |
| `fp16_in16` | `1x4x1x4096_d128` | `16` | `82.9` | `80.7` | `3.5` | `641.1` | `91.5` | `7.73×` | `1.10×` | `[-8.7, -8.2]` | `33,280` | `1` | `0.094` | `0.112` | `1.268` | `0.3` | `40/36` | `0/0` |
| `fp16_in16` | `2x8x1x2048_d128` | `8` | `158.8` | `157.1` | `2.2` | `326.4` | `166.1` | `2.05×` | `1.05×` | `[-7.5, -7.2]` | `66,560` | `1` | `0.195` | `0.200` | `3.259` | `0.3` | `40/36` | `0/0` |
| `fp16_in16` | `1x8x1x128_d64_short` | `4` | `6.5` | `5.1` | `1.6` | `11.9` | `7.4` | `1.83×` | `1.13×` | `[-0.9, -0.8]` | `8,704` | `1` | `0.019` | `0.038` | `0.184` | `0.2` | `40/36` | `0/0` |

- **16/16 wins vs Stage 1F/1G baseline** (`1.78×–7.73×`) and **16/16 wins vs matching-I/O cuBLAS** (`1.02×–1.58×`, zero ties, zero losses).
- **`Allocs = 1` across every workload** before and after all warmup, CUDA Graph, `run_allocated`, `run_device`, and `run` calls — zero per-call workspace allocations.
- **`0 B` local-memory spills** reported by NVRTC `local_size_bytes` for all 16 partial kernels and all 16 merge kernels.
- Setup time is `0.2–1.8 ms` once NVRTC modules are cached (`126.8 ms` cold compile on the first `fp16_in16` module).

---

## 4. Nsight Compute Verification (`ncu` 2026.4.1, `--clock-control none --cache-control none`)

Combined summary: [stage1i-runtime-ncu.json](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i-runtime-ncu.json) and [stage1i-runtime-ncu.csv](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/benchmarks/results/stage1i-runtime-ncu.csv) (all 7 raw per-target `ncu_*.csv` files preserved under `benchmarks/results/`).

| Target | Kernel | Grid / Block | Dur (µs) | `dram__throughput` | `dram__bytes_read` | `dram__bytes_write` | Regs / SMEM / NCU Local | `sm__warps_active` | Stalls (`lsb`/`bar`/`mio`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `fp16_2x8x1x512_d32_s8` | `splitk` | `(8, 16, 1)` / `(128, 1, 1)` | `17.7` | `70.13%` | `1,025,536 B` | `364,672 B` | `33` / `544 B` / `n/a` | `62.09%` | `15.02` / `0.15` / `0.05` |
| `fp16_2x8x1x512_d32_s8` | `merge` | `(16, 1, 1)` / `(32, 1, 1)` | `3.3` | `6.96%` | `25,088 B` | `0 B` | `36` / `0 B` / `n/a` | `2.08%` | `3.66` / `0` / `0` |
| `fp16_1x5x1x769_d64_s16` | `splitk` | `(16, 5, 1)` / `(128, 1, 1)` | `16.5` | `64.28%` | `952,704 B` | `232,192 B` | `40` / `1,056 B` / `n/a` | `38.11%` | `12.26` / `0.90` / `0.02` |
| `fp16_1x5x1x769_d64_s16` | `merge` | `(5, 1, 1)` / `(64, 1, 1)` | `4.6` | `5.58%` | `28,800 B` | `0 B` | `36` / `0 B` / `n/a` | `4.17%` | `3.98` / `0` / `0` |
| `fp16_2x8x1x1024_d64_s8` | `splitk` | `(8, 16, 1)` / `(128, 1, 1)` | `47.4` | `88.95%` | `4,197,888 B` | `509,568 B` | `40` / `1,056 B` / `n/a` | `65.13%` | `19.45` / `0.12` / `0.02` |
| `fp16_2x8x1x1024_d64_s8` | `merge` | `(16, 1, 1)` / `(64, 1, 1)` | `2.8` | `9.38%` | `7,680 B` | `20,736 B` | `36` / `0 B` / `n/a` | `4.16%` | `1.66` / `0` / `0` |
| `fp32_1x9x1x1291_d128_s16` | `splitk` | `(16, 9, 1)` / `(128, 1, 1)` | `118.1` | `94.12%` | `11,910,912 B` | `518,656 B` | `40` / `2,080 B` / `n/a` | `73.79%` | `80.24` / `1.28` / `0.02` |
| `fp32_1x9x1x1291_d128_s16` | `merge` | `(9, 1, 1)` / `(128, 1, 1)` | `3.8` | `8.17%` | `7,680 B` | `27,136 B` | `36` / `0 B` / `n/a` | `8.28%` | `2.08` / `0` / `0` |
| `fp16_1x9x1x1291_d128_s16` | `splitk` | `(16, 9, 1)` / `(128, 1, 1)` | `63.4` | `90.91%` | `5,960,704 B` | `473,856 B` | `40` / `2,080 B` / `n/a` | `73.61%` | `35.56` / `0.67` / `0.03` |
| `fp16_1x9x1x1291_d128_s16` | `merge` | `(9, 1, 1)` / `(128, 1, 1)` | `3.8` | `6.13%` | `7,680 B` | `18,432 B` | `36` / `0 B` / `n/a` | `8.26%` | `2.07` / `0` / `0` |
| `fp32_1x4x1x4096_d128_s16` | `splitk` | `(16, 4, 1)` / `(128, 1, 1)` | `161.5` | `95.74%` | `16,786,688 B` | `499,968 B` | `40` / `2,080 B` / `n/a` | `33.18%` | `35.52` / `0.03` / `0.00` |
| `fp32_1x4x1x4096_d128_s16` | `merge` | `(4, 1, 1)` / `(128, 1, 1)` | `3.9` | `10.82%` | `7,680 B` | `38,400 B` | `36` / `0 B` / `n/a` | `8.30%` | `2.13` / `0` / `0` |
| `fp16_1x4x1x4096_d128_s16` | `splitk` | `(16, 4, 1)` / `(128, 1, 1)` | `86.1` | `92.28%` | `8,401,536 B` | `473,472 B` | `40` / `2,080 B` / `n/a` | `32.96%` | `14.31` / `0.05` / `0.00` |
| `fp16_1x4x1x4096_d128_s16` | `merge` | `(4, 1, 1)` / `(128, 1, 1)` | `3.8` | `10.91%` | `7,680 B` | `38,784 B` | `36` / `0 B` / `n/a` | `8.29%` | `2.10` / `0` / `0` |

Note: `ncu` reports `n/a` for `launch__local_mem_per_thread` under these flags; NVRTC `local_size_bytes` is `0` across all compiled kernels. Raising `1x9x1x1291_d128` from `s8` to `s16` doubled active warp occupancy (`33.78%` → `73.61%` FP16, `35.92%` → `73.79%` FP32) and raised FP16 `dram__throughput` from `89.50%` to `90.91%` with `0.00–0.05` MIO throttle across all profiled kernels. All numbers are strictly scoped to `NVIDIA GeForce RTX 2050` (`sm_86`, `--clock-control none --cache-control none`).

---

## 5. Verification & Frozen Invariants

`uv run --no-sync python scripts/check.py --cuda` exited `0`:
- `ruff format` & `ruff check`: `All checks passed!`
- `ty check`: `All checks passed!`
- `pytest`: **`187 passed`** (`93.53%` total coverage; required `>= 90%`)
- `pytest -m cuda --no-cov`: **`75 passed`**
- `deepcore demo` & `deepcore demo --backend cuda`: `max_abs_error=0`, `correct=yes`

New runtime/parity coverage in [test_decode_splitk.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/tests/test_decode_splitk.py) verifies:
- `540` matrix GPU correctness runs (`d ∈ {32,64,128}`, FP32/FP16-in16, `splits ∈ {1,2,4,8,16}`, empty/1-key/prime lengths, causal omitted/zero/positive/INT32_MAX offsets, misaligned pointers, dynamic range, subnormals, FTZ, `65,518`, and `65,520` overflow).
- Synthetic merge edge cases (all-empty → exact `0.0`, single active `+80`, `-1000` vs `+20`).
- Sequential multi-node `MemoryPlan` workspace sharing (`buffer_id=0`, `birth=death=node_index`, peak sizing, owner mismatch guards).
- Production separation (`enable_experimental_decode_splitk=False` default, `TF32`/`FP16-in32`/`causal_offset=None`/`Sq=2` excluded from experimental routing).
- Mixed-precision multi-attention graph execution, repeated `run_allocated`, CUDA Graph capture/replay, `workspace_alloc_count == 1`, and shared `workspace_pool` across different graphs (`small → large → medium`, allocating `1, 1, 0`).
- Python/C++20 parity across `num_splits=1` direct output (`0 B` workspace, no merge launch), `s=4/8/16`, `sk=0`, `bh=0`, `sk=1`, explicit `causal_offset=0`, positive KV-cache offset, and `65,520` FP16 overflow.
- `28` standalone `deepcore_runner.exe` negative tests for tampered `WORKSPACE`, `SPLITK_META`, `META` conflicts, invalid precision/dtype/`head_dim`/`num_splits`, `num_splits=1` with workspace/merge, misaligned/overlapping/OOB workspace offsets, grid/scalar mismatches, `min_cc`, and `static_smem_bytes`.

Frozen invariants verified directly:
- `6/6` Stage 1F/1G FP32 `generate_cuda_source` SHA-256 hashes: **exact match**.
- `6/6` Stage 1G GEMM emitter & dispatcher functions vs `stage-1g-tensor-core-frozen`: **AST-identical**.
- `12/12` production attention configs enabled; `fp32_simt_d128_br64_bc64_w8_ovl_dynsmem_exp`: **disabled**.
- `6/6` `DECODE_SPLITK_CONFIG_REGISTRY` configs: `production_enabled=False`, `holdout_validated=False`.

---

## 6. Remaining Limitations & Handoff to Stage 1I-4

1. **Not yet holdout-validated or promoted:** All split-K configs remain `production_enabled = False` and opt-in (`enable_experimental_decode_splitk=True`). Stage 1I-4 must evaluate the integrated runtime and frozen `(5, 32, ceil, 16)` policy on a fresh disjoint holdout before any production promotion decision.
2. **Hardware scope:** Calibration, timing, and Nsight Compute results apply strictly to `NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs); `arch_performance_validated` remains `False` on other architectures.
3. **`TF32` and `FP16-in32` decode** remain on existing Stage 1G Tensor Core kernels.
4. **Static-shape `CudaBackend`:** Graphs still fix `(B, H, Sq, D)` at compile time; cross-graph batch/head reuse is handled via the optional shared `workspace_pool`. `run_device()` still allocates activation buffers per call while reusing persistent split-K workspace buffers.
5. **Local JSON artifacts:** `.gitignore` ignores `benchmarks/results/*.json`; `stage1i-split-calibration.json`, `stage1i-runtime-integration.json`, `stage1i-runtime-ncu.json`, and `stage1i-splitk.json` are preserved locally on disk alongside the tracked/untracked CSVs and scripts.
6. **Non-finite merge edge case:** The split-K partial kernel converts `±inf` logits into `NaN` in `l_w` (caught by `any_nan`), and `V` overflow propagates through `partial_o`; however, a synthetic direct call to the merge kernel with `mp = +inf, lp > 0` (and no `NaN`) would currently skip the accumulation loop and write `0.0`.
