# DeepCore v0.1.0 — Known Limitations & Scope Boundaries

This document summarizes every verified technical, numerical, hardware, and tooling limitation of DeepCore v0.1.0 so users can evaluate fit accurately.

## 1. Compiler & Operator Scope

- **Static shapes, inference only:** No autograd, backward kernels, optimizers, or dynamic/symbolic shape reasoning.
- **No convolutions or multi-GPU:** `Op` supports 19 ops (elementwise, rank-2 `MATMUL`, `RESHAPE`, `TRANSPOSE`, `SUM`, `SOFTMAX`, `LAYERNORM`, rank-4 `ATTENTION`, `FUSED`) on a single device.
- **ONNX importer scope:** `src/deepcore/onnx_import.py` handles 18 static-shape operators only; dynamic dimensions and `Attention` are rejected explicitly.
- **No native CPU loop fusion:** `NumPyBackend` executes `FUSED` regions sequentially as a correctness oracle, not as compiled native CPU code.

## 2. Dtype & Kernel Support Matrix

| Operation Family | `float16` | `float32` | `float64` | Caveats |
| --- | --- | --- | --- | --- |
| `FUSED` elementwise (CUDA) | Not supported | Supported | Supported | Raises `NotImplementedError` on `float16`. |
| `SUM`, `SOFTMAX`, `LAYERNORM` (CUDA) | Not supported | Supported | Supported | Raises `NotImplementedError` on `float16`. |
| Rank-2 `MATMUL` custom kernels | Not supported | Supported | Supported | `tiled_reg` is unvectorized on `float64`. No Tensor Core or split-K GEMM. |
| Rank-4 `ATTENTION` (CUDA) | Supported (`fp16`-in16) | Supported (`fp32`, `tf32`, `fp16`-in32) | Not supported | C-contiguous `(B, H, S, d)` with `d ∈ {32, 64, 128}` only. |
| Split-K FlashDecoding (`Sq=1`) | Supported (`fp16`-in16) | Supported (`fp32`) | Not supported | `tf32` and `fp16`-in32 stay on Stage 1G. |

## 3. Numerical Precision & Causal Semantics

| Attention Precision | Tolerance vs FP64 | Key Numerical Limitation |
| --- | --- | --- |
| `fp32` SIMT (1F & split-K) | `rtol=2e-4, atol=2e-4` | FP32 exponent/mantissa range (`~3.4e38` max, `~1.18e-38` min normal). |
| `tf32` Tensor Core (1G) | `rtol=1e-3, atol=1e-3` | 10-bit significand truncation; high-variance logits (`std=50`) can flip softmax argmax winners (`34.4` max abs observed). Preserves FP32 exponent range. |
| `fp16`-in32 Tensor Core (1G) | `rtol=1e-3, atol=1e-3` | **Unsafe for arbitrary finite FP32 > `65,504`:** rounds/overflows near `~65,520` to `±Inf`/`NaN`; subnormals flush below `~2.98e-8`. |
| `fp16`-in16 (1G & split-K) | `rtol=3e-3, atol=3e-3` | FP16 I/O range (`65,504` max finite, overflow near `~65,520` propagates non-finite values). Partial states and merge stay FP32. |

- **Causal offset contract:** `causal=True` with `causal_offset=None` preserves legacy local-index semantics and is **never** routed to split-K FlashDecoding. Explicit non-negative `int32` `causal_offset` enables offset-aware causal decoding in both Python CUDA and C++20.
- **Zero / NaN contract:** Empty partitions contribute zero; all-masked inputs return defined zero output; FP16 overflow remains non-finite (`any_nan` preserved rather than masked).

## 4. Hardware Scope & Performance Caveats

- **Single-GPU evidence:** Every GPU latency, CUDA Graph, and Nsight Compute result in v0.1.0 comes from one **`NVIDIA GeForce RTX 2050` Laptop GPU (`sm_86`, 16 SMs)** running Windows 11, Driver `581.83`, CUDA Runtime `12.9`, `CuPy 14.2.0`. Do **not** assume portability of timings, occupancy, or heuristics to datacenter or other consumer GPUs.
- **Strict split-K production gate:** The 9 promoted split-K FlashDecoding configs activate **only** when `is_validated_rtx2050_decode_profile(device_profile)` returns `True` (exact device name, `sm_86`, 16 SMs). All other GPUs (including unnamed `DeviceProfile` instances and other `sm_86` SKUs) automatically remain on Stage 1F/1G.
- **Where `cuBLAS` still wins on GEMM:** Large non-power-of-two/prime shapes (`896³`, `1280³`, `1025×513×773`), shallow-`K` grids, unaligned `(K & 3) || (N & 3)` shapes, and FP16/BF16 Tensor Core GEMMs.
- **Remaining experimental decode configs (`production_enabled=False`):**
  - `decode_splitk_fp32_d32_w4_bh1_s32_exp` (`0.823×` vs cuBLAS at `S_k=5387`; scalar 4-byte loads; `bh=1` stays on Stage 1I-4 `s=16`).
  - `decode_splitk_fp16_in16_d64_w4_bh1_s64_exp` (`0.966×` vs cuBLAS at `S_k=7919`; `8.0 µs` serial single-CTA merge at `s=64`).
  - `decode_splitk_fp16_in16_d32_w4_bh1_s64_exp` (`1W / 1T` vs cuBLAS; `vec_h4_4k_sw8_w4` not yet extended to `bh=1`).
  - `decode_splitk_fp16_in16_d32_w4_exp` (experimental scalar fallback used only when `enable_experimental_decode_splitk=True`).
- **Spill metric distinction:** NVRTC reports `local_size_bytes == 0` for promoted split-K partial and merge kernels; Nsight Compute separately reports `launch__local_mem_per_thread = n/a` on those captures and is not claimed as independent hardware zero-spill confirmation.

## 5. C++20 Runner & Packaging Caveats

1. **No MSVC support in v0.1.0:** `_supports_cpp20_x64()` in `src/deepcore/cpp_runner.py` probes with GCC/Clang flags (`-std=c++20 -x c++ -E -`), so `cl.exe` is rejected despite an existing MSVC build branch. Use 64-bit WinLibs GCC or LLVM Clang on Windows, or GCC/Clang on Linux.
2. **Windows NVRTC DLL lookup:** `find_nvrtc_library()` checks `nvrtc64_120_0.dll` directly in the venv and `PATH` (globbing `nvrtc64_*.dll` only under `CUDA_PATH\bin`). Broader CUDA major-version compatibility is unverified.
3. **Live misaligned pointers in C++20:** `deepcore_runner` allocates device buffers with `cuMemAlloc` (256-byte aligned), so normal C++20 executions always satisfy the 8-byte alignment guard. Live misaligned pointer offsets (`1, 2, 3, 4` FP16 elements) are tested on GPU via Python `CudaBackend.run_device(...)`; C++20 validates `SPLITK_PROD_FALLBACK` structure, mutual exclusion, and dispatch paths.
4. **Source checkout required:** `cpp/deepcore_runner.cpp` is not packaged into non-editable wheels in v0.1.0; `deepcore cpp-run` requires a source checkout or editable install.
5. **No `cublas` mode in C++20:** `cpp_runner.py` accepts `naive`, `tiled`, `tiled_reg`, and `auto` (not `cublas`).
6. **Build cache uses `mtime` only:** `build_cpp_runner()` skips recompilation based on binary vs source modification time; delete `cpp/build/` when switching compilers or flags.
7. **CI scope:** GitHub Actions runs Ubuntu CPU tests on Python `3.11` and `3.13` only; Windows, Python `3.12`/`3.14`, CUDA tests, and C++20 builds are verified locally.

## 6. Deferred Roadmap Items (Not in v0.1.0)

- Autograd and backward kernels
- Dynamic shapes and convolutions
- Multi-GPU scheduling
- Tensor Core / split-K GEMM
- Generalized multi-GPU autotuning
- FP32 `d=32` sub-warp vectorized decode loads & parallel/tree merge for `s=64`
- MSVC compiler probe, generic NVRTC DLL discovery, and wheel bundling of `cpp/deepcore_runner.cpp`
