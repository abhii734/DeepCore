# GPU & Compiler Competency Map

This document maps DeepCore's inspectable implementation to competencies commonly exercised in GPU, deep-learning systems, and compiler engineering. It is **not** an official NVIDIA endorsement or a guarantee of interview selection.

| Competency | Inspectable Evidence | Honest Framing |
| --- | --- | --- |
| Static analysis & IR design | `src/deepcore/ir.py`, `src/deepcore/builder.py` | Explain SSA, topological order, static shape/dtype validation, JSON round-tripping, and why invalid graphs fail before execution. |
| Graph optimization | `src/deepcore/passes.py` | Explain DCE, bounded constant folding, CSE, private-edge fusion, shared intermediates, and why fast-math/reassociation stay disabled. |
| Differential correctness & fuzzing | `tests/test_adversarial.py`, `tests/test_passes.py`, `tests/test_onnx_import.py` | Walk through random multi-branch DAG fuzzing, NaN-safe ReLU, FP64 attention oracles, FP16 `65,520` overflow contracts, and ONNX Runtime checks. |
| Static-shape model import | `src/deepcore/onnx_import.py` | Show static-shape operator lowering (18 ONNX ops, excluding dynamic shapes and `Attention`). |
| Register-tiled & pipelined GEMM | `src/deepcore/backends/cuda_codegen.py` | Explain Stage 1A–1E progression (`naive` → `tiled` → `64×64`/`4×4` + XOR swizzle + 2-stage pipeline → `128×64`/`8×8` + `GROUP_M=4`), and honestly explain where `cuBLAS` still wins. |
| Tensor Core & online-softmax attention | `src/deepcore/backends/attention_registry.py`, `cuda_codegen.py` | Explain `FP32 SIMT` (Stage 1F) vs `mma.sync` `TF32` / `FP16-in32` / `FP16-in16` (Stage 1G), static SMEM limits, and explicit precision separation. |
| Split-K FlashDecoding & vector loads | `src/deepcore/backends/attention_registry.py`, `cuda_codegen.py` | Explain why `Sq=1` underutilizes matrix-tiled attention, precision-specific `B×H=1` split caps (`32`/`64`), FP32 partial-state merge stability, `vec_h4_4k_sw8_w4` `uint2` loads, and `SPLITK_PROD_FALLBACK`. |
| Memory & workspace planning | `src/deepcore/memory.py`, `tests/test_memory.py` | Derive `death < birth` reuse intervals and 256-byte-aligned overflow-safe workspace layout; distinguish modeled bytes from measured allocator memory. |
| Host systems & C++20 runtime | `src/deepcore/cpp_runner.py`, `cpp/deepcore_runner.cpp` | Walk through `.dplan` export, metadata validation, negative tests, CUDA Driver + NVRTC execution, and zero-Python timed loops. |
| Performance methodology | `docs/BENCHMARKING.md`, `docs/RESULTS_INDEX.md` | Explain CUDA Graph replay, paired bootstrap CIs, NCU cold vs warm replay, disjoint holdouts, and preserving regressions. |

## Core Engineering Questions DeepCore Answers

1. **How does the compiler represent an attention operation?** As a typed `Op.ATTENTION` node in SSA IR (`(B, H, Sq, d)` inputs, explicit `precision`, `causal`, and optional `causal_offset` attributes) validated before lowering.
2. **Why does GEMM use register tiling?** To raise arithmetic intensity (FMA per shared-memory load) and relieve shared-memory pipe saturation (`mio_throttle`) — progressing from `0.5` FMA/LDS (`16×16 tiled`) to `2.0` (`4×4`) and Stage 1E's `128×64`/`8×8` tile with `GROUP_M=4` L2 swizzling.
3. **Why does split-K help single-query decoding?** With `Sq == 1`, a matrix-tiled kernel launches only `B×H` CTAs and starves SMs; splitting along `S_k` creates parallel CTAs across the KV cache and lifts DRAM throughput on RTX 2050 (`49.09% → 80.47%` on `7919 d=64`, up to `94.77%` on `14327 d=128`).
4. **How does partial softmax merge remain numerically stable?** Each split outputs FP32 `(O_s, m_s, l_s)`. The merge rescales each partition by `exp(m_s - m_global)` in FP32, skipping empty partitions, handling all-masked zero outputs, and preserving legitimate non-finite `Inf`/`NaN` values (`any_nan`).
5. **Why can FP16 be faster yet less numerically reliable?** Half-width memory/Tensor Core throughput halves KV bandwidth and doubles `mma.sync` throughput, but 5-bit exponents overflow around `~65,520` (max finite `65,504`) and 10-bit significands can flip high-variance softmax argmax winners (`std=50`).
6. **How does the runtime choose vectorized vs scalar kernels?** In production mode (`B×H ≥ 2`, `fp16-in16 d=32`), both `CudaBackend` and `deepcore_runner` check `((q | k | v) & 7) == 0`; misaligned pointers route to the non-experimental Stage 1G kernel via `SPLITK_PROD_FALLBACK` (never experimental scalar split-K).
7. **What did Nsight Compute reveal that timing alone could not?** That Stage 1D's `long_scoreboard` stalls dropped `~90%` via 2-stage pipelining; that Stage 1E cut `1024³` DRAM reads `3.41×` while hitting a `159`-reg/`26.6 KB` occupancy ceiling; that `vec_h4_4k_sw8_w4` cut global load **requests** `71.86%` while reducing aligned **sectors** `7.07%`; and why `launch__local_mem_per_thread = n/a` must remain distinct from NVRTC `local_size_bytes = 0`.

## Honest Boundaries (v0.1.0)

- **Not a general `cuBLAS` / Tensor Core GEMM replacement:** Custom GEMMs cover FP32/FP64 only (no GEMM `WMMA`/split-K). `cuBLAS` remains faster on large non-power-of-two/prime shapes, shallow-`K`, unaligned shapes, and FP16/BF16 Tensor Core GEMMs.
- **Single-GPU evidence scope:** All GPU timing, CUDA Graph, and NCU numbers come from **`NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs)** under Windows 11. Split-K production routing is gated strictly to that exact profile.
- **Remaining experimental decode paths:** `fp32 d=32 B×H=1` (scalar loads), `fp16 d=64 B×H=1` (serial `8.0 µs` merge at `s=64`), `fp16 d=32 B×H=1`, and `fp16 d=32` scalar split-K remain experimental (`production_enabled=False`).
- **Deferred features:** Autograd/training, dynamic shapes, convolutions, multi-GPU, MSVC runner support, and non-editable wheel bundling of `cpp/deepcore_runner.cpp`. See [`LIMITATIONS.md`](LIMITATIONS.md).

## Primary References

- [NVIDIA CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [NVIDIA Nsight Compute Documentation](https://docs.nvidia.com/nsight-compute/)
- [CuPy Custom Kernel & RawModule Documentation](https://docs.cupy.dev/en/stable/user_guide/kernel.html)
