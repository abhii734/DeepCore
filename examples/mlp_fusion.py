"""Beginner example: build, optimize, and verify an MLP graph with DeepCore."""

from __future__ import annotations

import numpy as np

from deepcore import GraphBuilder, compile_graph
from deepcore.passes import optimize_graph


def main() -> None:
    rng = np.random.default_rng(42)
    batch, width = 32, 64

    # 1. Build a static float32 graph: matmul -> add -> relu -> mul -> tanh.
    builder = GraphBuilder()
    x = builder.input("x", (batch, width))
    weights = builder.constant(
        rng.normal(0.0, width**-0.5, (width, width)).astype(np.float32),
        name="weights",
    )
    bias = builder.constant(rng.normal(0.0, 0.05, width).astype(np.float32), name="bias")
    scale = builder.constant(np.array(0.5, dtype=np.float32), name="scale")
    hidden = builder.matmul(x, weights, name="hidden")
    out = builder.tanh(
        builder.mul(builder.relu(builder.add(hidden, bias)), scale),
        name="output",
    )
    graph = builder.build(out)
    inputs = {"x": rng.normal(size=(batch, width)).astype(np.float32)}

    # 2. Inspect optimization and modeled activation memory.
    optimized_graph = optimize_graph(graph)
    baseline = compile_graph(graph, "numpy", optimize=False)
    optimized = compile_graph(graph, "numpy", optimize=True)

    print(f"Nodes: {len(graph)} -> {len(optimized_graph)} (elementwise tail fused)")
    print(
        f"Modeled activation bytes: {baseline.memory_plan.naive_bytes} "
        f"-> {optimized.memory_plan.planned_bytes} (planned)"
    )

    # 3. Differential check against unoptimized NumPy execution.
    ref = baseline.run(inputs)["output"]
    got = optimized.run(inputs)["output"]
    max_err = float(np.max(np.abs(got - ref)))
    print(f"NumPy max_abs_error={max_err:.3e}")

    # 4. Run on CUDA if CuPy and a GPU are available.
    try:
        cuda_opt = compile_graph(graph, "cuda", optimize=True)
        cuda_out = cuda_opt.run(inputs)["output"].get()
        cuda_err = float(np.max(np.abs(cuda_out - ref)))
        print(f"CUDA  max_abs_error={cuda_err:.3e}")
    except Exception as exc:
        print(f"CUDA skipped: {exc}")


if __name__ == "__main__":
    main()
