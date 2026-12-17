# GPU/compiler competency map

This document maps implementation evidence to competencies commonly exercised by GPU, deep-learning systems, and compiler engineering work. It is **not** a claim about a currently open job, an official NVIDIA endorsement, or a guarantee of interview selection. Always tailor the project to the exact current role description.

| Competency | Inspectable project evidence | How to discuss it honestly |
|---|---|---|
| Static analysis and IR design | `src/deepcore/ir.py` | Explain SSA, topological order, static shape/dtype validation, and why invalid programs fail before execution. |
| Graph optimization | `src/deepcore/passes.py` | Explain DCE, bounded folding, consumer counts, output visibility, and why reassociation/fast-math is not enabled casually. |
| Numerical correctness | `tests/test_passes.py`, `tests/test_cuda_backend.py` | Show differential testing against unoptimized NumPy, broadcasting cases, shared intermediates, and the NaN-safe ReLU guard. |
| Parallel programming | `src/deepcore/backends/cuda_codegen.py` | Walk through grid-stride loops, output-to-input coordinate mapping, broadcast strides, and one kernel per fused region. |
| GPU execution | `src/deepcore/backends/cuda.py` | Explain NVRTC initialization, CuPy fallback operators, launch configuration, device buffers, and stream synchronization. |
| Memory optimization | `src/deepcore/memory.py`, `tests/test_memory.py` | Derive live intervals and prove reused buffers do not overlap. Distinguish modeled bytes from measured allocator memory. |
| Performance methodology | `src/deepcore/benchmark.py`, `docs/BENCHMARKING.md` | Explain warmup, interleaving, synchronization, raw samples, p95, and why one timing does not establish a hardware bottleneck. |
| Software engineering | `tests/`, `.github/workflows/tests.yml`, `pyproject.toml` | Show test-first contracts, static checks, CPU version matrix, hardware-marked tests, and reproducible packaging. |
| Technical communication | `README.md`, `docs/ARCHITECTURE.md` | Give a small example, state the exact transformation, and disclose boundaries instead of claiming framework parity. |

## Strong interview walkthrough

1. Start with `matmul -> add -> ReLU -> scale -> tanh`.
2. Show the IR before and after optimization.
3. Explain why `add -> ReLU -> scale -> tanh` can fuse, but a shared intermediate cannot disappear.
4. Export the generated CUDA with `uv run deepcore cuda-source` and trace one output coordinate through a broadcast input.
5. Show a memory interval and explain the `death < birth` reuse condition.
6. Run the differential tests and discuss NaN behavior.
7. Present raw benchmark JSON and identify whether the workload is likely launch-, memory-, or matmul-dominated.
8. State the next experiment before claiming a conclusion. Nsight Compute should test that hypothesis.

## What this project does not prove

- **Production cuBLAS parity across all sizes:** While DeepCore's Stage 1D pipelined `4×4` register-tiled GEMM improves substantially over naive/tiled baselines and is competitive at small/medium sizes (`256³`, `512³`), `cuBLAS` remains clearly ahead at large matrix dimensions (`1024³`: `572.7 µs` vs `735.6 µs` CUDA Graph; `589.6 µs` vs `759.8 µs` Nsight Compute).
- **Optimal dispatch or Tensor Core (`WMMA`) coverage:** `select_matmul_mode` selects across DeepCore's three custom kernels using a frozen heuristic calibrated to an empirical oracle (`min(naive, tiled, tiled_reg)`); FP16 Tensor Cores, split-K, and `8×8` register tiles are not yet implemented.
- **Training/autodiff, conv, or attention:** DeepCore is strictly inference-only with static shapes and rank-2 matmul; no convolution, attention, multi-GPU, or distributed execution.
- **Hardware generality:** All GPU/CUDA Graph/Nsight Compute numbers are measured on a single `NVIDIA GeForce RTX 2050` (Ampere CC `8.6`, `16` SMs) under Windows 11 and do not establish portability of thresholds to datacenter GPUs.

These boundaries are strengths in an interview when paired with a concrete next step; hiding them is not.

## Highest-signal additions

1. **Profile first:** capture baseline and fused kernels with Nsight Compute and explain memory traffic and launch overhead using actual metrics.
2. **Broaden the oracle:** generate random valid DAGs, including shared nodes and broadcasting, rather than only linear chains.
3. **Import a real model:** support a small fixed-shape ONNX graph and compare against ONNX Runtime.
4. **Show host-side systems depth:** add a small C++ runtime if targeting a role that explicitly requires modern C++.
5. **Publish reproducible evidence:** include device/driver/toolkit versions, raw JSON, plots generated from that JSON, and regressions as well as wins.

## Primary references

- [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [NVIDIA Nsight Compute documentation](https://docs.nvidia.com/nsight-compute/)
- [CuPy custom kernel and RawModule documentation](https://docs.cupy.dev/en/stable/user_guide/kernel.html)
- [NVIDIA university recruiting](https://www.nvidia.com/en-us/about-nvidia/careers/university-recruiting/)
- [NVIDIA external career site](https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite)

Use the official posting for the target team as the final authority on education, language, and experience requirements.
