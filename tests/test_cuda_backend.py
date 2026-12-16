from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from deepcore import compile_graph
from deepcore.evaluate import evaluate_graph

pytestmark = pytest.mark.cuda

cupy_spec = importlib.util.find_spec("cupy")
if cupy_spec is not None:
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device", allow_module_level=True)
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}", allow_module_level=True)
else:
    cp = None
    pytest.skip("CuPy is not installed", allow_module_level=True)


def as_host(outputs):
    return {name: cp.asnumpy(value) for name, value in outputs.items()}


def test_cuda_fused_matches_numpy(elementwise_graph, sample_inputs):
    expected = evaluate_graph(elementwise_graph, sample_inputs)
    backend = compile_graph(elementwise_graph, backend="cuda", optimize=True)
    actual = as_host(backend.run(sample_inputs))
    for name in expected:
        np.testing.assert_allclose(actual[name], expected[name], rtol=2e-5, atol=2e-5)


def test_cuda_broadcast_fusion_matches_numpy(broadcast_graph):
    inputs = {"x": np.arange(18, dtype=np.float32).reshape(2, 1, 3)}
    expected = evaluate_graph(broadcast_graph, inputs)
    actual = as_host(compile_graph(broadcast_graph, backend="cuda", optimize=True).run(inputs))
    for name in expected:
        np.testing.assert_allclose(actual[name], expected[name], rtol=2e-5, atol=2e-5)


def test_cuda_relu_preserves_nan():
    from deepcore import GraphBuilder

    builder = GraphBuilder()
    x = builder.input("x", (3,))
    graph = builder.build(builder.tanh(builder.relu(x)))
    inputs = {"x": np.array([np.nan, -1.0, 2.0], dtype=np.float32)}
    actual = as_host(compile_graph(graph, backend="cuda", optimize=True).run(inputs))
    assert np.isnan(actual[next(iter(actual))][0])
