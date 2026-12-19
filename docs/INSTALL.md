# Installation & Environment Guide

DeepCore is tested with Python `3.11+` (`uv` manages virtual environments and lockfiles cleanly). Development and GPU hardware validation for v0.1.0 were performed on **Windows 11, Python `3.14.4`, `CuPy 14.2.0`, CUDA Driver `581.83` (`CUDA Runtime 12.9`), and `NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs)**.

## 1. Prerequisites

| Component | Required For | Notes |
| --- | --- | --- |
| `git` | Source checkout | Required to run examples, benchmarks, and `deepcore cpp-run`. |
| `uv` | Dependency install | [Astral `uv` installation](https://docs.astral.sh/uv/getting-started/installation/). |
| Python `>= 3.11` | Everything | CI tests `3.11` and `3.13` on Ubuntu CPU; GPU validation ran on `3.14.4` (Windows 11). |
| NVIDIA Driver + CUDA 12.x GPU | CUDA backend | Matches `cupy-cuda12x[ctk]>=13.0`. Tensor Core attention requires `SM 8.0+`. |
| NVRTC shared library | CUDA & C++20 runner | Supplied by `cupy-cuda12x[ctk]` or a matching CUDA Toolkit (`CUDA_PATH`). |
| 64-bit C++20 compiler | `deepcore cpp-run` | See toolchain table below. |
| Nsight Compute (`ncu`) | Profiling only | Not required for normal execution or tests. |

## 2. CPU-Only Setup (Any OS)

```bash
git clone https://github.com/abhii734/DeepCore.git
cd DeepCore
uv sync
uv run deepcore demo
uv run pytest
```

### Optional Static-Shape ONNX Importer

```bash
uv sync --extra onnx
```

Supports static-shape ONNX operators listed in [`ARCHITECTURE.md`](ARCHITECTURE.md) (excludes dynamic shapes and `Attention`).

## 3. CUDA Backend Setup (CUDA 12.x)

```bash
uv sync --extra gpu
uv run deepcore demo --backend cuda
uv run pytest -m cuda --no-cov
```

- **CUDA 12.x pairing:** `pyproject.toml` installs `cupy-cuda12x[ctk]>=13.0`. Broader CUDA major-version compatibility (e.g., CUDA 13 wheels) is **unverified** for v0.1.0.
- **`CUDA_PATH` warning on Windows:** CuPy may emit `UserWarning: CUDA path could not be detected` when using bundled toolkit wheels without a global CUDA Toolkit install. Normal execution still succeeds when the driver and bundled DLLs match.
- **Pre-Ampere GPUs:** `FP32 SIMT` attention (`min_cc=0`) and general elementwise/reduction/GEMM kernels compile cleanly; Tensor Core attention (`tf32`, `fp16`) requires `SM 8.0+`. Split-K FlashDecoding production routing is restricted strictly to `NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs); see [`LIMITATIONS.md`](LIMITATIONS.md).

## 4. Standalone C++20 Runner (`deepcore cpp-run`)

### Supported C++20 Toolchains (v0.1.0)

| Platform | Supported Compiler for v0.1.0 | Notes |
| --- | --- | --- |
| **Windows** | **64-bit WinLibs GCC or LLVM Clang** | Auto-discovered on `PATH` or under `%LOCALAPPDATA%\Microsoft\WinGet\Packages\`; linked with `-static`. |
| **Linux** | **64-bit GCC or Clang with C++20** | Auto-discovered on `PATH`; linked with `-ldl`. |
| **MSVC (`cl.exe`)** | **Not verified / unsupported for v0.1.0** | The current compiler probe in `src/deepcore/cpp_runner.py` rejects `cl.exe` flags despite a build branch; do not use MSVC in v0.1.0. |

### Windows Quick Setup (WinLibs GCC via `winget`)

```powershell
winget install BrechtSanders.WinLibs.POSIX.UCRT
```

Open a new terminal, confirm `g++ --version` reports a 64-bit build, then run:

```bash
uv run deepcore cpp-run --width 256 --batch 256 --matmul-mode tiled_reg --warmup 20 --repeat 100
```

### Important v0.1.0 Runner Caveats

1. **Source checkout or editable install required:** `cpp/deepcore_runner.cpp` is resolved relative to the repository root and is not bundled into non-editable wheels in v0.1.0.
2. **Windows NVRTC DLL lookup:** `find_nvrtc_library()` checks the version-specific filename `nvrtc64_120_0.dll` inside the venv and `PATH` (falling back to `nvrtc64_*.dll` only under `CUDA_PATH\bin`). Stick to the tested CUDA 12.x configuration, or set `CUDA_PATH` if using a different CUDA Toolkit install.
3. **Standalone CMake option:** `cpp/CMakeLists.txt` is provided if you want to build `deepcore_runner` directly with CMake ≥ 3.20 and a GCC/Clang C++20 toolchain.

## 5. Optional Nsight Compute (`ncu`) Profiling

Profiling scripts are only needed to reproduce hardware counter captures:
- On Windows, `ncu.exe` is typically not on `PATH` (for example, `C:\Program Files\NVIDIA Corporation\Nsight Compute <version>\target\windows-desktop-win7-x64\ncu.exe`).
- Pass the full path or add the directory to `PATH` before running `uv run python scripts/profile_ncu.py` or stage NCU scripts.
- Note that GPU performance counters may require elevated permissions depending on OS/driver configuration.

## 6. Full Verification Command

```bash
# CPU checks (auto-formats locally via ruff format)
uv run python scripts/check.py

# CPU + CUDA + C++20 + both demos
uv run python scripts/check.py --cuda
```
