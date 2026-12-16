from __future__ import annotations

import numpy as np
import pytest

from deepcore import DType, GraphBuilder


@pytest.fixture
def elementwise_graph():
    builder = GraphBuilder()
    x = builder.input("x", (2, 3))
    weights = builder.constant(
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        name="weights",
    )
    product = builder.mul(x, weights)
    activated = builder.relu(product)
    output = builder.tanh(activated)
    return builder.build(output)


@pytest.fixture
def sample_inputs():
    return {"x": np.array([[-2.0, -0.5, 0.0], [0.25, 1.0, 3.0]], dtype=np.float32)}


@pytest.fixture
def broadcast_graph():
    builder = GraphBuilder()
    x = builder.input("x", (2, 1, 3))
    bias = builder.constant(np.array([1.0, 2.0, 3.0], dtype=np.float32), name="bias")
    scale = builder.constant(np.array(2.0, dtype=np.float32), name="scale")
    return builder.build(builder.mul(builder.add(x, bias), scale))


@pytest.fixture
def matmul_graph():
    builder = GraphBuilder()
    x = builder.input("x", (2, 3), dtype=DType.FLOAT64)
    weights = builder.constant(
        np.arange(12, dtype=np.float64).reshape(3, 4) / 10,
        name="weights",
    )
    bias = builder.constant(np.full(4, 0.25, dtype=np.float64), name="bias")
    hidden = builder.matmul(x, weights)
    return builder.build(builder.relu(builder.add(hidden, bias)))
