# DeepCore

**An experimental static neural-network inference compiler and CUDA runtime — featuring graph optimization, NVRTC-compiled CUDA kernel generation, Tensor Core attention, split-K FlashDecoding, persistent workspace planning, and a standalone C++20 GPU runner.**

[![CPU tests](https://github.com/abhii734/DeepCore/actions/workflows/tests.yml/badge.svg)](https://github.com/abhii734/DeepCore/actions/workflows/tests.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![CUDA NVRTC](https://img.shields.io/badge/CUDA-NVRTC%20%2B%20CuPy-76B900?logo=nvidia&logoColor=white)
![C++20 Runner](https://img.shields.io/badge/C%2B%2B20-CUDA%20Driver%20%2B%20NVRTC-00599C?logo=cplusplus&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

DeepCore lowers static tensor graphs (Python DSL, versioned JSON IR, or a restricted static-shape ONNX subset excluding dynamic shapes and `Attention`) through verified graph optimization passes into executable CPU/GPU plans and CUDA C++ kernels compiled to device code by NVRTC. It is **not** a general-purpose deep-learning framework or a replacement for TensorRT, TVM, XLA, or ONNX Runtime—nor does it implement its own PTX/SASS backend, register allocator, or instruction scheduler. Instead, every layer—typed SSA IR, graph passes, liveness buffer and workspace planning, CUDA kernel codegen, configuration dispatch, C++20 driver execution, and profiling scripts—is small enough to read and audit end-to-end.

> **Hardware scope:** All GPU latency, CUDA Graph, and Nsight Compute numbers reported below were measured on a single **`NVIDIA GeForce RTX 2050` Laptop GPU (`sm_86`, 16 SMs)** under Windows 11. Split-K FlashDecoding production routing and `auto` GEMM heuristics are scoped strictly to that validated profile; other GPUs retain existing safe fallbacks.

---

## What DeepCore v0.1.0 Includes

| Area | Implemented Scope |
| --- | --- |
| **Typed SSA IR & Builder** | Static shapes, 3 dtypes (`float16`, `float32`, `float64`), 19 `Op`s, strict construction-time validation, JSON round-trip ([`src/deepcore/ir.py`](src/deepcore/ir.py), [`src/deepcore/builder.py`](src/deepcore/builder.py)). |
| **Graph Optimization** | DCE → bounded constant folding (≤ 65,536 elements) → CSE → DCE → private-edge elementwise fusion; no fast-math or unsafe algebraic rewrites ([`src/deepcore/passes.py`](src/deepcore/passes.py)). |
| **ONNX Importer (Optional)** | Static-shape operator importer (`Add/Sub/Mul/Div/Relu/Exp/Tanh/Neg/Sqrt/Identity/Constant/MatMul/Gemm/Reshape/Transpose/ReduceSum/Softmax/LayerNormalization`); excludes dynamic shapes and `Attention` ([`src/deepcore/onnx_import.py`](src/deepcore/onnx_import.py)). |
| **Memory & Workspace Planning** | Last-use liveness buffer reuse (`previous.death < next.birth`) keyed by `(shape, dtype)`, plus 256-byte-aligned overflow-safe FP32 partial-state workspace reuse for split-K attention ([`src/deepcore/memory.py`](src/deepcore/memory.py)). |
| **Custom CUDA Kernels** | Elementwise `FUSED` (NaN-safe ReLU), warp-shuffle reductions (`sum`, `softmax`, `layernorm`), FP32/FP64 rank-2 `MATMUL` (`naive`, `tiled`, adaptive `tiled_reg`, `auto`, plus `cublas`), FP32 SIMT attention, Ampere+ TF32/FP16 Tensor Core attention, and split-K FlashDecoding ([`src/deepcore/backends/cuda_codegen.py`](src/deepcore/backends/cuda_codegen.py)). |
| **Attention Dispatch & Registry** | Deterministic registry distinguishing `fp32`, `tf32`, `fp16`-in32, and `fp16`-in16; 12 production static-SMEM attention configs (Stages 1F/1G/1H) + 9 promoted / 4 experimental split-K FlashDecoding configs (Stage 1I), with explicit `causal_offset` and `SPLITK_PROD_FALLBACK` 8-byte alignment guards ([`src/deepcore/backends/attention_registry.py`](src/deepcore/backends/attention_registry.py)). |
| **Dual GPU Runtimes** | Python `CudaBackend` ([`src/deepcore/backends/cuda.py`](src/deepcore/backends/cuda.py)) and standalone C++20 CUDA Driver + NVRTC runner executing `.dplan` manifests with zero Python dispatch inside the timed loop ([`src/deepcore/cpp_runner.py`](src/deepcore/cpp_runner.py), [`cpp/deepcore_runner.cpp`](cpp/deepcore_runner.cpp)). |
| **Differential Testing** | NumPy & FP64 reference oracles, fuzz/adversarial DAGs, ONNX Runtime checks, Python/C++20 parity, and executable-level `.dplan` negative tests (`196` total tests passed at `v0.1.0` / `b061d5d`, including `79` CUDA-marked tests rerun separately; `92.33%` measured Python branch coverage, excluding `src/deepcore/backends/cuda.py` and `cpp/deepcore_runner.cpp`). |

---

## Execution Flow

![DeepCore Compiler and Execution Architecture](docs/images/architecture.png)

```text
Python API / Graph Builder / Static ONNX
  -> Typed SSA IR & Structural Validation       (src/deepcore/ir.py, builder.py)
  -> Graph Optimization Passes                  (src/deepcore/passes.py)
  -> CUDA Code Generation (NVRTC kernels)       (src/deepcore/backends/cuda_codegen.py)
  -> Memory Planning (buffers & FP32 workspace) (src/deepcore/memory.py)
  -> Execution Configuration & Dispatch         (src/deepcore/backends/attention_registry.py)
  -> Python CUDA Backend                        (src/deepcore/backends/cuda.py)
     or Standalone C++20 Runner (.dplan)        (src/deepcore/cpp_runner.py, cpp/deepcore_runner.cpp)
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full design and repository component map.

---

## Headline Results (`NVIDIA GeForce RTX 2050`, `sm_86`, 16 SMs)

Environment: Windows 11, Driver `581.83` (`CUDA Driver API 13000`, `CUDA Runtime 12.9`), `CuPy 14.2.0`, `Python 3.14.4`. Complete stage-by-stage links, raw artifacts, and reproduction commands live in [`docs/RESULTS_INDEX.md`](docs/RESULTS_INDEX.md).

### 1. Elementwise Fusion (MLP `width=256`, `batch=256`, FP32)
- **End-to-end host (`run()`):** `0.201 ms -> 0.171 ms` (**1.18×**); **device CUDA events (`run_device()`):** `0.111 ms -> 0.082 ms` (**1.35×**); **Nsight Compute elementwise stage:** `24.97 µs -> 6.82 µs` (**3.66×**, 4 launches → 1 launch; [`benchmarks/results/cuda-mlp.json`](benchmarks/results/cuda-mlp.json)).
- **Modeled graph-visible activation memory:** `1,310,720 B -> 524,288 B`.

### 2. Custom FP32 GEMM Progression (Stages 1A–1E, paired CUDA Graph + NCU)
- `512³` NCU duration progressed from `743.74 µs` (`naive`) → `562.14 µs` (`16×16 tiled`) → `225.34 µs` (`4×4 tiled_reg`) → `108.93 µs` (`+float4 + XOR swizzle`) → `100.90 µs` (Stage 1D 2-stage pipeline) → **`65.44 µs`** (Stage 1E `128×64`/`8×8` + `GROUP_M=4`, P0 warm).
- `1024³` Stage 1E cut DRAM reads `3.41×` (`66.71 -> 19.58 MB`, `80.1%` L2 hit rate) and improved warm CUDA Graph replay from `750.71 -> 576.84 µs` (`592.79 µs` `cuBLAS`). **`cuBLAS` still wins on large non-power-of-two/prime shapes, shallow-`K` grids, unaligned shapes, and FP16/BF16 Tensor Core GEMMs.**

### 3. Attention: FP32 SIMT & Tensor Core (Stages 1F–1H)
- **Stage 1F (`FP32 SIMT`, default):** Eliminates `O(B·H·S²)` score/probability allocations (`0 B` temporary allocation vs `512 MiB` at `B=2, H=8, S=2048`).
- **Stage 1G (`SM 8.0+` `mma.sync` Tensor Cores, `B=2, H=8, S=1024`, paired CG):** `TF32` reaches `2.51×–3.97×` vs Stage 1F SIMT; `FP16-in32` and `FP16-in16` reach `4.71×–5.56×` vs SIMT (`3.27×–7.89×` vs a materialized cuBLAS-backed attention reference).
- **Stage 1H (Independent 11-shape / 44-workload holdout):** Confirmed `44/44` correctness and zero NVRTC spills, while exposing `Sq=1` decode as the primary remaining weakness across all four families ([`docs/STAGE1H_HOLDOUT_AUDIT.md`](docs/STAGE1H_HOLDOUT_AUDIT.md)).

### 4. Split-K FlashDecoding (`Sq=1`, Stage 1I-4 / 1I-5C / 1I-6)
All attention baselines below compare against a **matching-I/O-dtype materialized cuBLAS-backed attention reference** (not FlashAttention, PyTorch SDPA, or a vendor fused-attention stack).

- **Stage 1I-4 independent holdout (`28` workloads, `max_splits=16`, `40` paired CG blocks/workload):** FP32 split-K beat existing DeepCore on **`14/14`** (**4.53×** geomean) and the materialized cuBLAS-backed attention reference on **`13/14`** (**1.17×** geomean); FP16-in16 beat existing DeepCore on **`14/14`** (**3.82×** geomean) and the materialized cuBLAS-backed attention reference on **`12/14`** (**1.10×** geomean) ([`docs/STAGE1I_HOLDOUT_AUDIT.md`](docs/STAGE1I_HOLDOUT_AUDIT.md)).
- **Stage 1I-5C independent holdout (`16` disjoint `S_k`, `40` paired CG blocks/workload, `workspace_alloc_count == 1`):**
  - `B×H=1` FP32 `s=32`: **`7W/0T/1L`** vs the materialized cuBLAS-backed attention reference (**1.197×** geomean), **`8/8`** vs DeepCore (**5.654×**); promoted per-config holdout shape counts are **`2/2`** wins for `fp32 d=64 B×H=1` and **`4/4`** wins for `fp32 d=128 B×H=1` (`d=128` hits `94.77%` NCU DRAM throughput).
  - `B×H=1` FP16-in16 `s=64`: **`6W/1T/1L`** vs the materialized cuBLAS-backed attention reference (**1.159×** geomean), **`8/8`** vs Stage 1G (**19.584×**); promoted `fp16-in16 d=128 B×H=1` has **`4/4`** holdout shape wins (`90.74%` NCU DRAM throughput).
  - `B×H ≥ 2` FP16-in16 `d=32` vectorized `sw8` (`vec_h4_4k_sw8_w4`, 8B-aligned Q/K/V only): **`8/8`** wins vs the materialized cuBLAS-backed attention reference (**1.315×**), **`8/8`** vs scalar (**1.184×**), **`8/8`** vs Stage 1G (**4.835×**); `-72.28%` global load requests vs misaligned `k=1` scalar in NCU (`-7.07%` sectors aligned-vs-aligned in Stage 1I-5B).
  - *Sample-size note:* `40` paired CUDA Graph blocks reduce timing variance per workload; they are **not** `40` distinct shapes. Per-configuration holdout shape counts (`2/2`, `4/4`, `8/8`) are encouraging on the RTX 2050, not broad statistical validation across architectures or arbitrary workloads.
- **Stage 1I-6 production promotion (`24b856a`):** **9 promoted / 4 remaining experimental** split-K configs (`fp16_in16_d32_w4_exp`, `fp32_d32_bh1_s32_exp`, `fp16_d64_bh1_s64_exp`, `fp16_d32_bh1_s64_exp` remain experimental). Misaligned production `fp16 d=32` inputs fall back to the non-experimental Stage 1G kernel via `SPLITK_PROD_FALLBACK` ([`docs/STAGE1I6_PROMOTION_AUDIT.md`](docs/STAGE1I6_PROMOTION_AUDIT.md)).

> *Spill note:* NVRTC reports `local_size_bytes = 0` for all promoted split-K partial and merge kernels. Nsight Compute separately reports `launch__local_mem_per_thread = n/a` on those captures, which is **not** claimed as independent hardware zero-spill proof.

---

## Quick Start

Full prerequisites (CUDA 12.x, CuPy, Windows WinLibs GCC / Linux GCC or Clang for C++20, and Nsight Compute) are documented in [`docs/INSTALL.md`](docs/INSTALL.md).

```bash
# CPU install, demo, runnable example, and test suite
uv sync
uv run deepcore demo
uv run python examples/mlp_fusion.py
uv run pytest

# GPU install, CUDA demo, FlashDecoding + C++20 example, and full check gate
uv sync --extra gpu
uv run python scripts/check.py --cuda
uv run python examples/flash_decode_cpp.py
uv run deepcore cpp-run --width 256 --batch 256 --matmul-mode tiled_reg --warmup 20 --repeat 100

# Optional static-shape ONNX import support
uv sync --extra onnx
```

Note: `deepcore cpp-run` requires a source checkout or editable install and a 64-bit `g++` or `clang++` supporting C++20 (MSVC `cl.exe` is unsupported in v0.1.0; see [`docs/INSTALL.md`](docs/INSTALL.md)).

---

## Documentation Map

- [`docs/INSTALL.md`](docs/INSTALL.md) — Windows/Linux CPU, CUDA 12.x, C++20 compiler, and Nsight Compute setup
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — end-to-end compiler, memory planner, attention dispatch, and dual-runtime design
- [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) — supported ops/dtypes, FP16 overflow/underflow, hardware scope, and C++20 caveats
- [`docs/RESULTS_INDEX.md`](docs/RESULTS_INDEX.md) — complete Stage 1A–1I table linking reports, raw JSON/CSVs, and reproduction commands
- [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md) — timing layers, CUDA Graph replay, bootstrap CIs, and NCU methodology
- [`docs/TESTING.md`](docs/TESTING.md) — test layers (13 files), coverage policy, and CI/local verification commands
- [`docs/NVIDIA_ALIGNMENT.md`](docs/NVIDIA_ALIGNMENT.md) — GPU/compiler competency map and technical walkthrough guide
- [`CHANGELOG.md`](CHANGELOG.md) — DeepCore v0.1.0 release notes
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — development loop, operator checklist, and benchmark rules

## License

MIT — see [LICENSE](LICENSE).
