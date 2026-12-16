# DeepCore

**A correctness-first neural-network inference compiler with a NumPy differential oracle, generated CUDA/NVRTC kernels, and a standalone C++20 GPU host runner.**

[![CPU tests](https://github.com/abhii734/DeepCore/actions/workflows/tests.yml/badge.svg)](https://github.com/abhii734/DeepCore/actions/workflows/tests.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![CUDA NVRTC](https://img.shields.io/badge/CUDA-NVRTC%20%2B%20CuPy-76B900?logo=nvidia&logoColor=white)
![C++20 Runner](https://img.shields.io/badge/C%2B%2B20-CUDA%20Driver%20%2B%20NVRTC-00599C?logo=cplusplus&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

DeepCore lowers static tensor computation graphs—authored via its Python DSL, JSON IR, or imported ONNX models—into an optimized execution plan and native GPU kernels. It demonstrates the systems stack below training frameworks: typed SSA IR, shape/dtype validation, dead-code elimination, bounded constant folding, common subexpression elimination (CSE), private-edge fusion, last-use memory planning, CUDA C++ kernel generation (grid-stride fused elementwise, warp-shuffle/shared-memory reductions, and shared-memory tiled GEMM), and hardware-verified performance analysis.

The goal is **depth and verifiable correctness over framework breadth**. DeepCore is an educational systems-ML compiler, not a drop-in replacement for PyTorch, TensorRT, TVM, or XLA.

---

## Architecture

![DeepCore Compiler and Execution Architecture](docs/images/architecture.png)

### Key correctness invariants
- **Private-edge fusion:** An intermediate value can be fused and kept in registers **only when it has one consumer and is not a graph output**. Shared or externally visible values remain materialized.
- **No unsafe arithmetic rewrites:** Fast-math, reassociation, and `x + 0 -> x` are intentionally omitted so NaN payloads and signed-zero semantics stay faithful to IEEE-754 / NumPy; emitted CUDA `relu` explicitly guards NaNs (`isnan(x) ? x : fmaxf(x, 0.0f)`).
- **Non-overlapping memory reuse:** Buffers enter same-`(shape, dtype)` free pools only at `death + 1` (`previous.death < next.birth`), while graph outputs remain pinned.

---

## Hardware-Verified Results (NVIDIA GeForce RTX 2050)

All measurements below were captured on an **NVIDIA GeForce RTX 2050 Laptop GPU** (`Compute Capability 8.6`, `Driver 581.83` / `CUDA 13.0`, `CUDA Runtime 12.9`, `CuPy 14.2.0`, `Python 3.14.4`, `Windows 11`). Raw samples and environment metadata are preserved in [`benchmarks/results/cuda-mlp.json`](benchmarks/results/cuda-mlp.json) and [`benchmarks/results/cuda-gemm.json`](benchmarks/results/cuda-gemm.json).

### 1. MLP Fusion, CUDA-Event Timing, C++20 Runner & Nsight Compute (`ncu`)

![RTX 2050 MLP Latency and Nsight Compute Breakdown](docs/images/rtx2050_mlp_ncu.png)

| Measurement (`width=256`, `batch=256`, `float32`) | Baseline | Optimized / Fused | Speedup | Source |
|---|---:|---:|---:|---|
| Host wall-clock (with H2D staging, 100 repeats) | `0.201 ms` | `0.171 ms` | **1.18×** | [`cuda-mlp.json`](benchmarks/results/cuda-mlp.json) |
| Device CUDA events (`run_device`, 100 repeats) | `0.111 ms` | `0.082 ms` | **1.35×** | [`cuda-mlp.json`](benchmarks/results/cuda-mlp.json) |
| Standalone C++20 NVRTC runner (Tiled GEMM + Fused) | — | `0.087 ms` | — | `deepcore cpp-run` |
| **Nsight Compute (`ncu`)** elementwise stage total | `24.97 µs` (4 launches) | `6.82 µs` (1 launch) | **3.66×** | `scripts/profile_ncu.py` |

Nsight Compute hardware counters (`--set full`, 45 replay passes per kernel) explain why:
- The unfused elementwise kernels (`cupy_add` `6.18 µs`, `cupy_maximum` `6.50 µs`, `cupy_multiply` `6.08 µs`, `cupy_tanh` `6.21 µs`) are DRAM-bandwidth bound (`71.69%–72.73%` DRAM throughput, `20.61%–27.03%` SM compute throughput).
- DeepCore's single fused `deepcore_output` kernel executes in `6.82 µs` (`69.09%` DRAM throughput, `100%` theoretical occupancy, `16` registers/thread), eliminating 3 intermediate DRAM round-trips and reducing modeled graph-visible activation memory from `1,310,720` bytes to `524,288` bytes.
- CuPy's `ampere_sgemm_128x32_nn` (`19.33 µs`, `61.32%` compute throughput) dominates the remaining steady-state runtime.

### 2. Custom CUDA GEMM (Naive vs. 16×16 Shared-Memory Tiled vs. cuBLAS)

![RTX 2050 Custom CUDA GEMM vs cuBLAS](docs/images/rtx2050_gemm.png)

| Matrix Size (`FP32`) | Naive CUDA | 16×16 Shared-Memory Tiled | cuBLAS (`cp.matmul`) | Tiled vs. Naive | Tiled TFLOP/s | cuBLAS TFLOP/s | Max Error vs. cuBLAS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `128 × 128` | `0.107 ms` | `0.045 ms` | `0.094 ms` | **2.37×** | `0.093` | `0.045` | `1.19e-6` |
| `256 × 256` | `0.122 ms` | `0.103 ms` | `0.056 ms` | **1.18×** | `0.324` | `0.596` | `2.38e-6` |
| `512 × 512` | `0.788 ms` | `0.630 ms` | `0.160 ms` | **1.25×** | `0.426` | `1.680` | `5.72e-6` |

---

## Supported Operations & Backends

| Operation | Static Shape/DType Inference | NumPy Oracle | CUDA Backend / Generated Kernel | Fusion Role |
|---|---|---|---|---|
| `add`, `sub`, `mul`, `div` (broadcasting) | Yes | Yes | Generated fused kernel / CuPy | Fusable |
| `relu`, `exp`, `tanh`, `neg`, `sqrt` | Yes | Yes | Generated fused kernel / CuPy | Fusable |
| Rank-2 `matmul` | Yes | Yes | `cublas` (`cp.matmul`), `naive`, or `tiled` CUDA | Region boundary |
| `reshape`, `transpose` | Yes | Yes | CuPy | Region boundary |
| Full/single-axis `sum`, `softmax`, `layernorm` | Yes | Yes | Warp-shuffle + `__shared__` CUDA kernel | Region boundary |
| `FUSED` region | Nested validation | Interpreted | Generated grid-stride CUDA kernel | Composite region |

CUDA code generation supports `float32` and `float64`; NumPy also supports `float16`. Unsupported dtypes and invalid graphs fail explicitly at compile/validation time.

---

## Quick Start

Requirements: Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run deepcore demo
uv run pytest
```

### Build and compile a graph in Python

```python
import numpy as np
from deepcore import GraphBuilder, compile_graph

builder = GraphBuilder()
x = builder.input("x", (2, 4))
bias = builder.constant(np.array([1, 2, 3, 4], dtype=np.float32), name="bias")
normed = builder.layernorm(builder.tanh(builder.relu(builder.add(x, bias))))
output = builder.softmax(normed, axis=-1, name="output")
graph = builder.build(output)

compiled = compile_graph(graph, backend="numpy", optimize=True)
result = compiled.run({"x": np.arange(8, dtype=np.float32).reshape(2, 4)})
print(result["output"])
```

### Import a static-shape ONNX model

```python
from deepcore import compile_graph
from deepcore.onnx_import import import_onnx

graph = import_onnx("model.onnx")
compiled = compile_graph(graph, backend="numpy", optimize=True)
```

Supported ONNX operators: `Add`, `Sub`, `Mul`, `Div`, `Relu`, `Exp`, `Tanh`, `Neg`, `Sqrt`, `MatMul`, `Gemm`, `Constant`, `Identity`, `Reshape`, `Transpose`, `ReduceSum`, `Softmax`, and `LayerNormalization`.

---

## GPU Execution, C++20 Runner & Profiling

Install CuPy + CUDA 12 Toolkit headers/NVRTC via the `gpu` extra:

```bash
uv sync --extra gpu
uv run deepcore demo --backend cuda
uv run pytest -m cuda --no-cov
```

Inspect generated CUDA C++ (fused elementwise, warp-reduction, or tiled GEMM):

```bash
uv run deepcore cuda-source --width 64 --batch 32 --matmul-mode tiled --output kernel.generated.cu
```

Run the standalone **C++20 CUDA Driver + NVRTC host runner** (requires `g++`, `clang++`, or `cl` on `PATH` / WinLibs, and executes DeepCore's `MemoryPlan` buffer pool with zero Python dispatch inside the timed loop):

```bash
uv run deepcore cpp-run --width 256 --batch 256 --warmup 20 --repeat 100
```

Run benchmarks and Nsight Compute profiling:

```bash
uv run deepcore benchmark --backend cuda --width 256 --batch 256 --warmup 20 --repeat 100 --output benchmarks/results/cuda-mlp.json
uv run deepcore gemm-benchmark --sizes 128,256,512 --warmup 10 --repeat 30 --output benchmarks/results/cuda-gemm.json
uv run python scripts/profile_ncu.py --width 256 --batch 256 --warmup 1 --repeat 1
```

---

## Quality Gates & Testing

```bash
uv run ruff format --check
uv run ruff check
uv run ty check
uv run pytest
```

Or run the full repository gate script:

```bash
uv run python scripts/check.py          # CPU checks + demo
uv run python scripts/check.py --cuda   # CPU + GPU checks + CUDA demo
```

The test suite (**98 tests**, **93.86%** branch coverage) verifies IR invariants, broadcasting, scalar/empty tensors, DCE, constant folding, CSE, fusion boundaries, multi-branch DAG fuzzing, ONNX Runtime equivalence, non-overlapping memory plans, deterministic CUDA generation, CLI contracts, CUDA-event benchmarking, custom GEMM kernels, and the C++20 NVRTC runner.

See [docs/TESTING.md](docs/TESTING.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/BENCHMARKING.md](docs/BENCHMARKING.md), and [docs/NVIDIA_ALIGNMENT.md](docs/NVIDIA_ALIGNMENT.md).

---

## Repository Map

```text
src/deepcore/
  ir.py                    # Typed SSA nodes, validation, JSON serialization
  builder.py               # Python graph-construction DSL
  passes.py                # DCE, bounded constant folding, CSE, private-edge fusion
  memory.py                # Last-use activation buffer planning
  evaluate.py              # NumPy reference oracle
  compiler.py              # Public backend-neutral entry point
  onnx_import.py           # Static-shape ONNX importer
  cpp_runner.py            # Execution plan exporter & C++20 runner wrapper
  backends/
    numpy.py               # Planned CPU execution
    cuda_codegen.py        # Fused elementwise, warp-reduction, and naive/tiled GEMM CUDA C++
    cuda.py                # CuPy/NVRTC runtime + CUDA-event timing
  benchmark.py             # Synchronized host & CUDA-event measurement statistics
  examples.py              # Deterministic MLP graph generator
  cli.py                   # demo, benchmark, gemm-benchmark, cuda-source, cpp-run
cpp/
  CMakeLists.txt           # C++20 CMake configuration
  deepcore_runner.cpp      # Standalone CUDA Driver + NVRTC host runner
scripts/
  check.py                 # Full local quality gate (--cuda supported)
  profile_ncu.py           # Nsight Compute (ncu) profiler wrapper
  plot_benchmarks.py       # Generates docs/images/ figures from benchmark JSON
tests/                     # Unit, differential, fuzzing, ONNX Runtime, CUDA & C++20 tests
benchmarks/results/        # Raw RTX 2050 JSON measurements
docs/                      # Architecture, testing, benchmarking, competency map & figures
```

---

## Current Limitations

- **Inference only:** No autograd, optimizer, or training loop.
- **Static shapes:** Dynamic/symbolic dimensions are rejected at IR validation and ONNX import time.
- **Bounded operator set:** Matmul is rank-2; no convolution, attention kernel, or multi-GPU/distributed execution.
- **CPU fallback:** `NumPyBackend` interprets `FUSED` regions in Python for correctness equivalence rather than native CPU loop compilation.
- **Tiled GEMM scope:** DeepCore's `16×16` shared-memory tiled GEMM demonstrates shared-memory reuse vs. naive global-memory GEMM and cuBLAS, not Tensor Core / WMMA parity.

## License

MIT — see [LICENSE](LICENSE).
