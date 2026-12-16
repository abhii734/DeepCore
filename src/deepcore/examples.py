"""Deterministic models used by the CLI, tests, and benchmarks."""

from __future__ import annotations

import numpy as np

from .builder import GraphBuilder
from .ir import Graph


def build_mlp(
    width: int = 64, batch: int = 32, seed: int = 7
) -> tuple[Graph, dict[str, np.ndarray]]:
    """Build matmul -> add -> ReLU -> scale -> tanh with static float32 shapes."""

    if width <= 0 or batch <= 0:
        raise ValueError("width and batch must be positive")
    rng = np.random.default_rng(seed)
    builder = GraphBuilder()
    x = builder.input("x", (batch, width))
    weights = builder.constant(
        rng.normal(0, width**-0.5, (width, width)).astype(np.float32),
        name="weights",
    )
    bias = builder.constant(
        rng.normal(0, 0.05, width).astype(np.float32),
        name="bias",
    )
    scale = builder.constant(np.array(0.5, dtype=np.float32), name="scale")
    hidden = builder.matmul(x, weights, name="hidden")
    activated = builder.relu(builder.add(hidden, bias, name="biased"), name="activated")
    output = builder.tanh(builder.mul(activated, scale, name="scaled"), name="output")
    graph = builder.build(output)
    inputs = {"x": rng.normal(size=(batch, width)).astype(np.float32)}
    return graph, inputs
