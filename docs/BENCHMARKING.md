# Benchmarking contract

## Question being measured

The CLI compares two complete backend invocations on the same static MLP inference graph and inputs:

```text
baseline:  matmul -> add -> ReLU -> scale -> tanh
optimized: matmul -> fused(add, ReLU, scale, tanh)
```

Both paths return independent output copies. Host-to-device input transfer is performed during each input normalization call when host arrays are supplied; device-to-host transfer is not included in `run()`. Consult the code before comparing these numbers with kernel-only benchmarks.

## Method

- Generate inputs and constants with a fixed seed.
- Compile both backends before timing.
- Warm up each callable; CUDA kernel/module loading is not treated as steady-state inference.
- Interleave baseline and optimized samples and alternate their order to reduce thermal/time drift bias.
- Synchronize the current CUDA stream **inside every timed sample**.
- For `--backend cuda`, also record `cuda_events` timings around `run_device()` using `cp.cuda.Event` (separating device execution from host-to-device input staging and Python call setup).
- Preserve all wall-clock samples in milliseconds.
- Report median, mean, standard deviation, minimum, maximum, p95, and median-based speedup.
- Save graph sizes, modeled memory, shapes, dtype, Python, platform, and available CUDA metadata.

Use at least 50 measured samples for a meaningful first comparison; 100+ is preferable. p95 from a handful of samples is descriptive only.

## Commands

CPU:

```bash
uv run deepcore benchmark \
  --backend numpy --width 64 --batch 256 \
  --warmup 20 --repeat 100 \
  --output benchmarks/results/numpy-mlp.json
```

CUDA:

```bash
uv run deepcore benchmark \
  --backend cuda --width 64 --batch 256 \
  --warmup 20 --repeat 100 \
  --output benchmarks/results/cuda-mlp.json
```

GEMM (`naive`, `tiled`, `tiled_reg`, `auto`, `cublas`, supporting `--shapes MxKxN` and `--dtype`):

```bash
uv run deepcore gemm-benchmark \
  --shapes 128x128x128,256x256x256,512x512x512,128x256x64,255x127x65 \
  --warmup 10 --repeat 30 \
  --output benchmarks/results/cuda-gemm-stage1a.json
```

`gemm-benchmark` separates three timing layers for every implementation:
- `kernel_only`: CUDA events around `run_allocated(..., copy_outputs=False)` with pre-allocated buffers (excludes allocation, output `.copy()`, and H2D staging).
- `run_device` (top-level stats): CUDA events around `run_device()` (includes per-call buffer allocation and output `.copy()`, excludes H2D staging).
- `end_to_end_host`: host wall-clock `perf_counter()` around `run()` + stream sync (includes H2D staging, `run_device()`, and sync).

## Interpretation

- `speedup = baseline_median / optimized_median`.
- Values below 1.0 are regressions and must be retained.
- Large matmul workloads can dominate runtime and hide elementwise fusion gains.
- Tiny workloads can be launch- or Python-overhead-bound.
- The NumPy fused region is interpreted and may be slower; it is a correctness fallback, not native CPU codegen.
- Initialization/NVRTC compilation is excluded from steady-state latency. Report it separately if compile latency is the subject of an experiment.
- Graph-buffer byte estimates are not measured peak memory.

## Evidence ladder

1. **Correctness:** optimized output matches the reference.
2. **End-to-end wall clock:** the CLI's synchronized A/B measurement.
3. **Kernel time:** CUDA events around only the kernel region, with a documented boundary.
4. **Hardware evidence:** Nsight Compute metrics such as achieved occupancy, memory throughput, and kernel duration.
5. **Generality:** multiple shapes, dtypes, devices, and repeated independent runs.

Do not turn one end-to-end timing into claims about occupancy, bandwidth, energy, or all-model speedups. No benchmark result should be added to the README without its raw JSON and environment metadata.
