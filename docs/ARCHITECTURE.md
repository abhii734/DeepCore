# DeepCore architecture

## 1. Design constraint

DeepCore optimizes **static, side-effect-free inference graphs**. Restricting the domain makes correctness rules explicit and testable. It is intentionally not a general eager tensor framework.

## 2. Intermediate representation

A `Graph` is a topologically ordered sequence of SSA `Node` objects plus named outputs. Every node has:

- a unique C-compatible identifier;
- an `Op`;
- input value identifiers;
- immutable attributes;
- a `TensorType(shape, dtype)`.

Construction validates identifier uniqueness, input existence and ordering, arity, dtype agreement, broadcasting, matmul dimensions, reduction axes, constant storage, and declared output types. Invalid graphs fail before execution.

`FUSED` is a composite node containing two or more primitive elementwise nodes. Its identifier and output type match the final nested operation. Its external input list is validated against the nested region.

Serialization is versioned JSON-compatible data. Optimized graphs, including nested fusion regions, round trip without changing their representation.

## 3. Pass pipeline

```text
input graph
  -> dead-code elimination
  -> bounded constant folding
  -> common subexpression elimination
  -> dead-code elimination
  -> elementwise fusion
```

All operators are pure, so removing unreachable nodes cannot remove a side effect.

Constant folding evaluates only nodes whose inputs are all constants. It preserves the original node identifier, allowing downstream folding without aliases. Results larger than 65,536 elements are not folded by default; this bounds compiler-time memory growth.

Fusion uses consumer counts and graph-output visibility. An edge is private only when:

```text
producer is elementwise
consumer is elementwise
producer has exactly one consumer
producer is not a graph output
```

Private edges are unioned into regions. Singleton regions remain primitive operations. A region is replaced at its final operation, preserving topological order and output names.

The pipeline does **not** enable fast-math, reassociate arithmetic, or apply `x + 0 -> x`. Such rewrites can alter NaN or signed-zero behavior. Multiplication by zero is also not folded symbolically because `0 * inf` and `0 * NaN` are not zero.

## 4. Memory planning

Inputs and constants are external/pinned. Each computed value receives:

```text
birth = producer's topological index
death = max(consumer indices), or graph length for graph outputs
```

A buffer released at `death + 1`; therefore a node cannot overwrite an input during the same execution step. Reuse pools are keyed by `(shape, dtype)`, which lets the NumPy and CuPy runtimes reuse array objects without unsafe reinterpret casts. Graph outputs never enter a free pool.

Example:

```text
index 1: a = relu(x)    live 1..2
index 2: b = exp(a)     live 2..3
index 3: y = tanh(b)    graph output, pinned
```

At index 3, `a` is dead and its buffer can hold `y`. `b` is still consumed at index 3 and cannot be overwritten. Every pair of allocations sharing a buffer must satisfy `previous.death < next.birth`.

### What the byte counts mean

`naive_bytes` sums storage for every graph-visible computed value. `planned_bytes` sums unique planned buffers. These are deterministic **model counts**, not process RSS, GPU allocator statistics, or Nsight measurements.

The following are outside the model:

- input and constant storage;
- output copies returned to callers;
- library-internal allocations in matmul/reduction;
- short-lived nested temporaries in the interpreted NumPy `FUSED` fallback;
- CUDA module/runtime allocations.

Generated CUDA regions compute nested values in registers, so they do not require graph-visible buffers for fused intermediates.

## 5. NumPy execution

`evaluate_graph` is the unplanned reference oracle. `NumPyBackend` pre-binds constants, validates every input's exact shape and dtype, allocates outputs from the memory plan, and passes `out=` to NumPy operations. Returned outputs are copied so a later invocation cannot mutate an earlier result.

The NumPy `FUSED` fallback executes nested operations in order and writes only the final result into its planned output. Its purpose is correctness, not a claim of native CPU loop fusion.

## 6. CUDA generation and execution

`cuda_codegen.py` emits CUDA C++ kernels for fused elementwise regions, warp-shuffle/shared-memory reductions (`sum`, `softmax`, `layernorm`), tiled online-softmax FP32 forward attention (`attention`, `d ∈ {32, 64, 128}`), and custom rank-2 GEMM (`naive`, `16x16` `tiled`, adaptive Stage 1D `64x64`/`4x4` + Stage 1E `128x64`/`8x8` `GROUP_M = 4` `tiled_reg`, and empirical-oracle shape-aware `auto`). Elementwise fused kernels use a grid-stride loop so any supported output size can be handled with a bounded grid.

For each output coordinate, the generator maps the linear output index back to coordinates. An external input uses trailing-axis broadcasting:

```text
offset = sum(
    output_coordinate(axis) * contiguous_input_stride(axis)
    for each aligned input axis whose dimension != 1
)
```

A dimension of 1 contributes zero. Scalars therefore use offset zero. Nested values are scalar C++ variables evaluated at the current output coordinate.

ReLU is emitted as:

```cpp
isnan(x) ? x : fmaxf(x, 0.0f)
```

for `float32` (and the corresponding double form). A bare `fmaxf` can suppress NaNs, so the explicit guard is intentional.

The CuPy runtime:

1. Loads constants onto the device.
2. Compiles all generated kernels through `RawModule`/NVRTC during initialization.
3. Uses planned device buffers for primitive operations and fused outputs.
4. Launches each fused kernel with 256 threads and a bounded grid.
5. Returns independent device-array copies.
6. Exposes current-stream synchronization for correct timing.

`reshape` and `transpose` delegate to CuPy, while `matmul` defaults to `cublas` (`cp.matmul`) and explicitly exposes `naive`, `tiled`, `tiled_reg`, and `auto` custom CUDA kernels. Unsupported dtypes fail explicitly.

DeepCore also includes a standalone **C++20 CUDA Driver + NVRTC host runner** (`cpp/deepcore_runner.cpp`, wrapped by `src/deepcore/cpp_runner.py`) that executes exported `.dplan` manifests and pre-allocated buffer pools directly with zero Python dispatch inside the timed loop.

## 7. Backend-neutral compilation

`compile_graph(graph, backend="numpy"|"cuda", optimize=True|False)` is the single public entry point. The unoptimized and optimized backends share validation and execution semantics, making them suitable for differential tests and paired benchmarks.

## 8. Deliberate boundaries

The present architecture does not attempt automatic differentiation, dynamic shape symbolic reasoning, Tensor Core (`WMMA`/`MMA`) GEMM, convolution, multi-GPU scheduling, or distributed execution. Attention (`Op.ATTENTION`) supports C-contiguous `(B, H, S, d)` tensors (`d ∈ {32, 64, 128}`, causal/non-causal) with `precision="fp32"` SIMT as the default and explicit opt-in Ampere+ (`SM 8.0+`) `mma.sync` Tensor Core paths (`precision="tf32"`, `precision="fp16"`, and native `DType.FLOAT16`). Capability limits are applied per configuration via `attention_registry.py` so `FP32` SIMT stays available on pre-Ampere GPUs. FP32 GEMM `tiled_reg` uses 2-stage software pipelining with `4×4` register blocking (`64×64` CTA) for general shapes and switches via `_use_large_fp32_tiled_reg` (`M >= 512, N >= 256, K >= 256, grid_128x64 >= 32`) to a `128×64` CTA / `8×8` register-blocked `GROUP_M = 4` swizzled kernel, while FP64 keeps unvectorized `tiled_reg` / `tiled` / `naive`. Adding any new capability without preserving the existing correctness contracts would reduce, rather than increase, the project's technical credibility.
