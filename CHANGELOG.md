# Changelog

All notable changes to DeepCore are documented here. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] — Release Preparation (Unreleased)

### Added
- **Compiler IR & Passes:** Topologically ordered static-shape SSA IR (`float16`, `float32`, `float64`, 19 `Op`s), JSON round-trip, DCE, bounded constant folding (≤ 65,536 elements), CSE, and private-edge elementwise fusion preserving IEEE-754 NaN/signed-zero semantics.
- **Static-Shape ONNX Importer (optional `onnx` extra):** Supports 18 static-shape ONNX operators (excluding dynamic shapes and `Attention`), tested against ONNX Runtime.
- **Memory & Persistent Workspace Planning:** Liveness activation reuse (`previous.death < next.birth`) plus 256-byte-aligned, overflow-safe FP32 split-K partial-state workspace planning (`0 B` when `num_splits == 1` or `B×H == 0`).
- **Custom CUDA/NVRTC Kernels & Dual Runtimes:**
  - `FUSED` elementwise (NaN-safe ReLU) and warp-shuffle reductions (`sum`, `softmax`, `layernorm`) for `float32` / `float64`.
  - Rank-2 GEMM progression (Stages 1A–1E): `naive`, `tiled`, adaptive `tiled_reg` (`64×64`/`4×4` 2-stage pipelined + `128×64`/`8×8` `GROUP_M=4`), and frozen `auto` selector (`cublas` default).
  - Matrix-tiled attention (Stages 1F–1H): `FP32 SIMT` default (`min_cc=0`) plus Ampere+ (`SM 8.0+`) `mma.sync` `TF32`, `FP16-in32`, and `FP16-in16` configs; frozen 12-config static-SMEM registry validated on a 44-workload disjoint holdout.
  - Split-K FlashDecoding (`Sq=1`, Stage 1I-1 through 1I-6): **9 promoted** and **4 remaining experimental** configs gated strictly to `NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs), explicit `causal_offset` contract, `B×H=1` precision-specific split caps (`32` FP32 `d=64/128`, `64` FP16-in16 `d=128`), `vec_h4_4k_sw8_w4` (`uint2` loads for 8B-aligned `fp16-in16 d=32`, `B×H ≥ 2`), and `SPLITK_PROD_FALLBACK` routing misaligned production pointers to non-experimental Stage 1G.
  - Standalone C++20 CUDA Driver + NVRTC runner (`cpp/deepcore_runner.cpp`) consuming `.dplan` manifests with executable-level negative validation.
- **Release Documentation & Examples:** `docs/INSTALL.md`, `docs/LIMITATIONS.md`, `docs/RESULTS_INDEX.md`, `examples/mlp_fusion.py`, and `examples/flash_decode_cpp.py`.

### Fixed / Improved
- Preserved all 8 previously gitignored Stage 1I-3/1I-4 raw evidence JSONs and added `!benchmarks/results/stage1i*.json` to `.gitignore` (`62f030b`).
- Cleaned up `scripts/exp_stage1i5_decode.py` lint/type diagnostics without altering experiment behavior (`028666a`).
- Converted 68 machine-specific `file:///` links across 10 Stage 1H/1I docs to portable repository-relative paths.
- Updated `README.md`, `docs/ARCHITECTURE.md`, `docs/BENCHMARKING.md`, `docs/TESTING.md`, `docs/NVIDIA_ALIGNMENT.md`, `CONTRIBUTING.md`, and `pyproject.toml` metadata for v0.1.0 accuracy.

### Known Limitations (v0.1.0)
- GPU performance evidence and split-K production routing are scoped strictly to `NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs).
- C++20 runner supports 64-bit GCC/Clang (MSVC `cl.exe` unsupported in v0.1.0) and requires a source checkout or editable install; see `docs/LIMITATIONS.md` and `docs/INSTALL.md`.
