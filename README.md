# DeepCore

**A correctness-first neural-network inference compiler with a NumPy reference backend and generated CUDA/NVRTC kernels.**

DeepCore turns a static tensor graph into an optimized execution plan. It demonstrates the part of the AI stack below model training: typed IR, shape inference, graph transformations, fusion, activation-liveness analysis, CUDA C++ generation, and synchronized performance measurement.

The goal is **depth over framework breadth**. DeepCore is an educational systems project, not a replacement for PyTorch, TensorRT, TVM, or XLA.

[![CPU tests](https://github.com/abhii734/DeepCore/actions/workflows/tests.yml/badge.svg)](https://github.com/abhii734/DeepCore/actions/workflows/tests.yml)

## What is implemented

- **Typed SSA graph IR** with topological-order, shape, dtype, arity, and output validation.
- **Static NumPy-style broadcasting**, rank-2 matrix multiplication, and reductions.
- **Compiler passes:** bounded constant folding, dead-code elimination, and safety-constrained elementwise fusion.
- **Memory planning:** last-use intervals, same-shape/dtype buffer reuse, and pinned graph outputs.
- **Two execution paths:** a planned NumPy backend and an optional CuPy/NVRTC backend.
- **Generated CUDA C++:** grid-stride kernels, broadcast-aware input indexing, and NaN-safe ReLU.
- **Differential testing:** unoptimized NumPy is the oracle for optimized CPU and GPU execution.
- **Reproducible benchmarks:** warmup, CUDA synchronization, interleaved A/B samples, median/p95 latency, raw JSON, and environment metadata.
- **CLI and CI:** demos, CUDA source export, quality gates, branch coverage, and a CPU test matrix.

## Architecture

```mermaid
flowchart LR
    A[GraphBuilder / JSON IR] --> B[Validation + shape inference]
    B --> C[Dead-code elimination]
    C --> D[Bounded constant folding]
    D --> E[Private-edge elementwise fusion]
    E --> F[Last-use memory plan]
    F --> G[Planned NumPy backend]
    F --> H[CUDA C++ generator]
    H --> I[NVRTC + CuPy runtime]
    G --> J[Differential correctness tests]
    I --> J
    G --> K[Synchronized A/B benchmark]
    I --> K
```

The key fusion rule is simple: **an intermediate can disappear only when it has one consumer and is not a graph output**. Shared or externally visible values remain materialized.

## Quick start

Requirements: Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run deepcore demo
uv run pytest
```

Expected demo properties: the optimized graph has fewer nodes, its modeled graph-visible activation storage is smaller, and `max_abs_error` remains within the numerical tolerance. Exact timings belong to benchmark output, not this README.

### Build a graph

```python
import numpy as np
from deepcore import GraphBuilder, compile_graph

builder = GraphBuilder()
x = builder.input("x", (2, 3))
bias = builder.constant(np.array([1, 2, 3], dtype=np.float32), name="bias")
output = builder.tanh(builder.relu(builder.add(x, bias)), name="output")
graph = builder.build(output)

compiled = compile_graph(graph, backend="numpy", optimize=True)
result = compiled.run({"x": np.arange(6, dtype=np.float32).reshape(2, 3)})
print(result["output"])
```

The three elementwise operations become one `FUSED` IR node. The same graph can be exported as JSON with `graph.to_dict()` and restored with `Graph.from_dict()`.

## CUDA execution

Install the CuPy distribution matching your NVIDIA driver/CUDA runtime. The included `gpu` extra targets CUDA 12:

```bash
uv sync --extra gpu
uv run deepcore demo --backend cuda
uv run pytest -m cuda --no-cov
```

Export and inspect the actual generated C++:

```bash
uv run deepcore cuda-source --width 64 --batch 32 --output kernel.generated.cu
```

Run an interleaved baseline/optimized benchmark:

```bash
uv run deepcore benchmark \
  --backend cuda \
  --width 64 \
  --batch 256 \
  --warmup 20 \
  --repeat 100 \
  --output benchmarks/results/cuda-mlp.json
```

**No speedup is claimed without a generated result file.** NVRTC compilation is initialization cost, not per-inference latency; warmup and synchronization policy are documented in [Benchmarking](docs/BENCHMARKING.md).

## Supported operations

| Operation | Static inference | NumPy | CUDA fallback / kernel | Elementwise fusion |
|---|---:|---:|---:|---:|
| `add`, `sub`, `mul`, `div` with broadcasting | Yes | Yes | Yes | Yes |
| `relu`, `exp`, `tanh`, `neg`, `sqrt` | Yes | Yes | Yes | Yes |
| Rank-2 `matmul` | Yes | Yes | Yes | Region boundary |
| `reshape`, `transpose` | Yes | Yes | Yes | Region boundary |
| Full/one-axis `sum`, `softmax`, `layernorm` | Yes | Yes | Warp/shared-memory kernel | Region boundary |
| `FUSED` region | Nested validation | Interpreted | Generated kernel | — |

CUDA code generation currently supports `float32` and `float64`. NumPy also accepts `float16`; unsupported CUDA dtypes fail explicitly rather than silently casting.

## Testing and quality gates

```bash
uv run ruff format
uv run ruff check
uv run ty check
uv run pytest
```

Or run the complete local gate, including the demo:

```bash
uv run python scripts/check.py
# Add --cuda on a configured NVIDIA GPU machine.
```

The suite covers invalid graphs, broadcasting boundaries, scalar and empty tensors, multiple outputs, fusion visibility, constant-fold budgets, allocation overlap, JSON round trips, deterministic CUDA generation, CLI contracts, and benchmark synchronization. CUDA tests are hardware-marked and skip cleanly when CuPy or a device is unavailable.

See [Testing](docs/TESTING.md) for the TDD contract and coverage policy.

## Repository map

```text
src/deepcore/
  ir.py                    # SSA nodes, types, validation, serialization
  builder.py               # Python graph-construction DSL
  passes.py                # DCE, constant folding, safe fusion
  memory.py                # Last-use activation buffer planning
  evaluate.py              # NumPy correctness oracle
  compiler.py              # Public backend-neutral entry point
  backends/
    numpy.py               # Planned CPU execution
    cuda_codegen.py        # CUDA C++ generation
    cuda.py                # Optional CuPy/NVRTC execution
  benchmark.py             # Synchronized raw-sample measurements
  examples.py              # Deterministic MLP inference graph
  cli.py                   # Demo, source export, benchmark commands
tests/                     # Unit, integration, differential, and CUDA tests
docs/                      # Architecture, testing, benchmarks, competency map
```

## Why this is relevant to GPU/compiler roles

The project provides inspectable evidence for systems-ML competencies: static analysis, compiler correctness, parallel indexing, GPU kernel generation, memory reuse, numerical testing, and performance methodology. [The competency map](docs/NVIDIA_ALIGNMENT.md) links each claim to source files and explicitly lists what remains unproven.

## Current limitations

- Inference only: no autograd, optimizer, or training loop.
- Static shapes and a deliberately small operator set.
- Matmul is rank-2; reductions support all axes or one axis.
- Fusion is limited to pure elementwise regions; matmul/reduction lowering is delegated to NumPy/CuPy.
- CUDA uses Python + NVRTC, not a standalone C++ host runtime.
- No convolution, attention kernel, dynamic shapes, distributed execution, or multi-GPU support.
- Memory figures are **graph-buffer estimates**, not allocator snapshots or Nsight measurements. Output copies and the NumPy fused interpreter's short-lived nested temporaries are outside that model.
- No performance claim substitutes for an Nsight profile or a raw benchmark captured on named hardware.

## Next high-signal milestones

1. CUDA-event kernel timing plus Nsight Compute roofline evidence.
2. Independent adversarial pass testing and broader randomized graph generation.
3. ONNX import for a small, fixed-shape model.
4. A C++ host runtime or a handwritten reference kernel for generated-kernel comparison.
5. Reverse-mode autodiff only after the inference compiler's correctness and benchmarks are solid.

## License

MIT — see [LICENSE](LICENSE).
