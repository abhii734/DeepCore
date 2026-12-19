# DeepCore Architecture

## 1. Design Scope

DeepCore optimizes **static, side-effect-free inference graphs**. Restricting the domain keeps correctness invariants, memory lifetimes, numerical tolerances, and dispatch rules explicit and testable. It is intentionally not a general eager training framework.

## 2. End-to-End Execution Flow

```text
Python API / Graph Builder / Static ONNX
  |
  v
Typed SSA IR & Structural Validation       (src/deepcore/ir.py, builder.py, onnx_import.py)
  |
  v
Graph Optimization Passes                  (src/deepcore/passes.py)
  |
  +---> CPU Reference / Planned NumPy      (src/deepcore/evaluate.py, backends/numpy.py)
  |
  v
CUDA Code Generation (NVRTC kernels)       (src/deepcore/backends/cuda_codegen.py)
  |
  v
Memory Planning (buffers & FP32 workspace) (src/deepcore/memory.py)
  |
  v
Execution Configuration & Dispatch         (src/deepcore/backends/attention_registry.py)
  |
  +---> Python CUDA Backend                (src/deepcore/backends/cuda.py)
  |
  +---> Standalone C++20 Runner (.dplan)   (src/deepcore/cpp_runner.py, cpp/deepcore_runner.cpp)
```

| Stage | Primary File(s) | Responsibility |
| --- | --- | --- |
| Public API & compilation | `src/deepcore/__init__.py`, `src/deepcore/compiler.py`, `src/deepcore/cli.py` | `compile_graph()`, core IR types, CLI (`demo`, `benchmark`, `gemm-benchmark`, `cuda-source`, `cpp-run`). |
| Graph construction & IR | `src/deepcore/ir.py`, `src/deepcore/builder.py` | Topologically ordered SSA `Graph`, `TensorType`, 19 `Op` variants, 3 dtypes (`float16`, `float32`, `float64`), JSON serialization. |
| Static ONNX importer | `src/deepcore/onnx_import.py` | Converts static-shape ONNX models (excluding dynamic shapes and `Attention`) into DeepCore IR. |
| Optimization passes | `src/deepcore/passes.py` | DCE, bounded constant folding, CSE, private-edge elementwise fusion. |
| CPU oracle & backend | `src/deepcore/evaluate.py`, `src/deepcore/backends/numpy.py` | Unplanned reference oracle and planned NumPy executor. |
| Memory & workspace planner | `src/deepcore/memory.py` | Liveness buffer reuse pools and 256-byte-aligned split-K FP32 workspace planning. |
| Registry & dispatch | `src/deepcore/backends/attention_registry.py` | Stage 1F/1G/1H attention configs, device capability gating, Stage 1I split-K selection & promotion eligibility. |
| CUDA code generation | `src/deepcore/backends/cuda_codegen.py` | Elementwise `FUSED`, reductions, FP32/FP64 GEMM (`naive`/`tiled`/`tiled_reg`/`auto`), Stage 1F SIMT attention, Stage 1G Tensor Core attention, Stage 1I split-K & vectorized FP16 `d=32` FlashDecoding. |
| Python CUDA runtime | `src/deepcore/backends/cuda.py` | CuPy buffers, NVRTC compilation, persistent workspace pool, alignment guard, stream sync, `run()` / `run_device()` / `run_allocated()`. |
| C++20 `.dplan` exporter & runner | `src/deepcore/cpp_runner.py`, `cpp/deepcore_runner.cpp` | Serializes `.dplan` manifests, validates metadata (`META`, `WORKSPACE`, `SPLITK_META`, `SPLITK_FALLBACK`, `SPLITK_PROD_FALLBACK`), compiles via NVRTC, executes via CUDA Driver API. |

## 3. Intermediate Representation

A `Graph` is a topologically ordered sequence of SSA `Node` objects plus named outputs. Each node has a unique C-compatible identifier, an `Op`, input value identifiers, immutable attributes, and a `TensorType(shape, dtype)`.

Construction enforces identifier uniqueness, input ordering and existence, arity, dtype agreement, NumPy-compatible broadcasting, matmul dimensions, reduction axes, constant storage, and declared output types. Invalid graphs fail before execution.

`FUSED` is a composite node wrapping two or more primitive elementwise operations. Its identifier and output type match the final nested operation, and its external input list is checked against the nested region. Optimized graphs round-trip through versioned JSON without altering their structure.

The optional ONNX importer (`src/deepcore/onnx_import.py`, `uv sync --extra onnx`) supports static-shape `Add`, `Sub`, `Mul`, `Div`, `Relu`, `Exp`, `Tanh`, `Neg`, `Sqrt`, `Identity`, `Constant`, `MatMul`, `Gemm`, `Reshape`, `Transpose`, `ReduceSum`, `Softmax`, and `LayerNormalization`. Dynamic dimensions and `Attention` are rejected explicitly.

## 4. Optimization Pass Pipeline

```text
input graph
  -> dead-code elimination (DCE)
  -> bounded constant folding (<= 65,536 elements)
  -> common subexpression elimination (CSE)
  -> dead-code elimination
  -> private-edge elementwise fusion
```

An edge is private only when producer and consumer are elementwise, the producer has consumer count 1, and the producer is not a graph output. Private edges are unioned into fused regions; shared intermediates stay materialized.

Fast-math, arithmetic reassociation, `x + 0 -> x`, and symbolic `0 * x -> 0` are intentionally excluded to preserve IEEE-754 NaN payloads and signed-zero semantics.

## 5. Memory Planning & Persistent Split-K Workspace

### Activation Buffers
Inputs and constants are external/pinned. Computed tensors receive:

```text
birth = producer's topological index
death = max(consumer indices), or graph length for graph outputs
```

Buffers return to `(shape, dtype)` reuse pools at `death + 1`, guaranteeing `previous.death < next.birth`. Graph outputs stay pinned. Reported `naive_bytes` and `planned_bytes` are deterministic modeled counts (excluding input/constant storage, returned output copies, library-internal temporaries, and CUDA module memory).

### Split-K FlashDecoding Workspace
For `num_splits > 1` and `B*H > 0`, `plan_splitk_decode_workspace()` allocates a 256-byte-aligned, overflow-safe FP32 partial-state region holding partial `O`, `m`, and `l` buffers (`minimum raw bytes = 4 * B * H * num_splits * (d + 2)`). `num_splits == 1` and `B*H == 0` plan `0` bytes and skip the merge kernel launch entirely. Both `CudaBackend` (via a persistent pool tracked by `workspace_alloc_count`) and `deepcore_runner` allocate and reuse workspace buffers across repeated executions rather than allocating per call.

## 6. CUDA Code Generation & Kernel Strategies

### Elementwise, Reductions, and GEMM
- **`FUSED` elementwise (`float32`, `float64`):** Bounded grid-stride loops with trailing-axis broadcast indexing and NaN-preserving ReLU (`isnan(x) ? x : fmaxf(x, 0.0f)`).
- **Reductions (`sum`, `softmax`, `layernorm`; `float32`, `float64`):** Warp-shuffle (`__shfl_down_sync`) and block shared-memory reductions.
- **Rank-2 `matmul` (`float32`, `float64`):**
  - `naive`: `16×16` unblocked reference.
  - `tiled`: `16×16` shared-memory tiled baseline.
  - `tiled_reg`: FP32 `64×64` CTA / `4×4` register tile with XOR-swizzled 2-stage software pipelining (`float4` + scalar edge/alignment fallback), switching to Stage 1E `128×64` CTA / `8×8` register tile with `GROUP_M = 4` L2 swizzling when `M >= 512, N >= 256, K >= 256, grid_128x64 >= 32`. FP64 remains unvectorized.
  - `auto`: Frozen FP32/FP64 heuristic selecting among `naive`, `tiled`, and `tiled_reg` (`cublas` remains an explicit default in `CudaBackend`).

### Matrix-Tiled Attention (Stages 1F, 1G, 1H)
`ATTENTION_CONFIG_REGISTRY` holds 12 production static-SMEM configurations (`<= 42,240 B`) plus 1 disabled dynamic-SMEM experiment (`fp32_simt_d128_br64_bc64_w8_ovl_dynsmem_exp`, `production_enabled=False`):
- **`precision="fp32"` (Stage 1F default, `min_cc=0`):** Online-softmax FP32 SIMT tiled kernel for `d ∈ {32, 64, 128}` with warp-shuffle reductions.
- **`precision="tf32"` / `"fp16"` (Stage 1G opt-in, `min_cc=80`):** Ampere+ `mma.sync` Tensor Core kernels distinguishing `tf32` (`m16n8k8`), `fp16`-in32 (`float32` I/O quantized to FP16 in SMEM, `m16n8k16`), and `fp16`-in16 (`float16` I/O, `m16n8k16`), all retaining FP32 online-softmax accumulation.

Stage 1H validated the deterministic single-candidate-per-cell dispatch policy across a 44-workload disjoint holdout and left `dispatch_attention()` unchanged.

### Split-K FlashDecoding (`Sq=1`, Stage 1I)
Single-query decoding (`Sq == 1`) exposes parallelism across the key/value sequence dimension via two kernels: a split-K partial-attention kernel producing FP32 `(O_s, m_s, l_s)` and a numerically stable FP32 merge kernel (skipped when `num_splits == 1`).

- **Frozen base partition selector (`select_decode_splitk_plan`):** `target_ctas_per_sm=5`, `min_keys_per_split=32`, `rounding="ceil"`, `max_splits=16`.
- **Single-head (`B×H=1`) long-context promotion (Stage 1I-6):** Separate promoted selector routes `fp32 d=64/128` to max `32` splits and `fp16-in16 d=128` to max `64` splits; `fp32 d=32` stays on Stage 1I-4 `max_splits=16`; `fp16-in16 d=32/64` remain experimental.
- **Vectorized FP16-in16 `d=32` (`vec_h4_4k_sw8_w4`, `B×H ≥ 2`):** Uses `uint2` (8-byte) loads with sub-warp width `8` (4 keys/warp, `48` regs, `2,176 B` static SMEM) when Q, K, and V pointers are all 8-byte aligned.
- **Production fallback separation (`SPLITK_PROD_FALLBACK`):** In production mode, misaligned `fp16 d=32` pointers do **not** run the experimental scalar split-K kernel. `generate_cuda_source(..., include_scalar_fallback=False)` strips the experimental scalar kernel and emits the unmodified Stage 1G kernel (`deepcore_attn`, `15,360 B` SMEM, `min_cc=80`), invoked directly with no workspace or merge launch. Experimental mode retains `SPLITK_FALLBACK` for side-by-side audits.
- **Strict eligibility gate (`is_decode_splitk_promotion_eligible`):** Enforces exact `NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs) profile, `Sq == 1`, explicit `fp32`/`fp16-in16` dtype pairs (excluding `tf32` and `fp16`-in32), and non-`None` `causal_offset` for causal operations.

Total split-K registry state: **13 configs (9 promoted / 4 experimental)** — see [`STAGE1I6_PROMOTION_AUDIT.md`](STAGE1I6_PROMOTION_AUDIT.md). Promoted entries retain their historical `*_exp` `config_id` suffixes to preserve Stage 1I-4/1I-5C audit-manifest identifier compatibility; `production_enabled` and `holdout_validated` (not the ID suffix) define promotion status.

## 7. Python & C++20 Runtime Parity

Both `CudaBackend` and `deepcore_runner` consume the same `select_production_decode_splitk_plan_for_node()`, `MemoryPlan`, and `generate_cuda_source()` outputs. `.dplan` manifests serialize:
- `CUDA_SOURCE`, `BUFFER`, `WORKSPACE` (dtype, aligned/raw bytes, alignment)
- `CONSTANT`, `INPUT`, `OUTPUT`
- `META` (Stage 1F/1G attention metadata) and `SPLITK_META` (config ID, splits, `bh`, `sk`, `d`, `valid_k`, causal flags/offset, workspace offsets, merge kernel & grid/block)
- `SPLITK_FALLBACK` (experimental mode only) or `SPLITK_PROD_FALLBACK` (production mode only; mutually exclusive)

`cpp/deepcore_runner.cpp` validates all metadata before NVRTC compilation and refuses malformed, duplicate, orphan, inconsistent, or capability-violating plans.

## 8. Deliberate Boundaries

See [`LIMITATIONS.md`](LIMITATIONS.md) for the consolidated list of unsupported ops, dtypes, hardware scope, numerical boundaries, and C++20 runner constraints.
