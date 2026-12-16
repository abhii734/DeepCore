# DeepCore engineering instructions

## Goal

Build a small, correct neural-network inference compiler with measurable GPU execution. Do not turn it into a vague framework or claim parity with PyTorch, TensorRT, TVM, or XLA.

## Required workflow

1. Write or update tests before implementation.
2. Run `uv run ruff format`.
3. Run `uv run ruff check`.
4. Run `uv run ty check`.
5. Run `uv run pytest`.
6. For CUDA changes on capable hardware, run `uv run pytest -m cuda --no-cov` and a synchronized benchmark.

Do not add `# type: ignore`, `# ty: ignore`, or coverage suppressions to hide defects. CUDA-runtime coverage is intentionally measured separately from CPU-only CI.

## Correctness invariants

- Graph nodes are SSA values in topological order with statically known shapes and dtypes.
- Every graph transformation must preserve visible outputs, including NaNs and signed-zero behavior where practical.
- Do not fuse through an intermediate with multiple consumers or a graph output.
- Do not reuse a buffer until after its last consumer has executed. Outputs are pinned.
- NumPy is the differential oracle. Add adversarial shapes, broadcasting, empty tensors, and shared intermediates when changing a pass.
- No fast-math flags without explicit numerical-equivalence tests and documentation.

## Performance evidence

Never invent benchmark results. Keep raw samples and environment metadata. Warm up NVRTC and synchronize CUDA inside the timed region. Distinguish host wall-clock latency from CUDA-event kernel time and Nsight profiles.

## Scope

The supported operator set and limitations are in `docs/ARCHITECTURE.md`. A new operator needs IR inference, execution, serialization, fusion/codegen policy, and differential tests in the same change.
