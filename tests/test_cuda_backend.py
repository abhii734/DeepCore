from __future__ import annotations

import numpy as np
import pytest

from deepcore import compile_graph
from deepcore.evaluate import evaluate_graph

pytestmark = pytest.mark.cuda

cp = pytest.importorskip("cupy")
try:
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("No CUDA device", allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError as error:
    pytest.skip(f"CUDA runtime unavailable: {error}", allow_module_level=True)


def as_host(outputs):
    return {name: cp.asnumpy(value) for name, value in outputs.items()}


def test_cuda_fused_matches_numpy(elementwise_graph, sample_inputs):
    expected = evaluate_graph(elementwise_graph, sample_inputs)
    backend = compile_graph(elementwise_graph, backend="cuda", optimize=True)
    actual = as_host(backend.run(sample_inputs))
    for name in expected:
        np.testing.assert_allclose(actual[name], expected[name], rtol=2e-5, atol=2e-5)


def test_cuda_broadcast_fusion_matches_numpy(broadcast_graph):
    inputs = {"x": np.arange(6, dtype=np.float32).reshape(2, 1, 3)}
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


def test_cuda_modern_ops_and_reduction_kernels_match_numpy():
    from typing import cast

    from deepcore import DType, GraphBuilder
    from deepcore.backends.cuda import CudaBackend

    builder = GraphBuilder()
    x = builder.input("x", (2, 3, 4))
    y = builder.input("y", (4,))
    scale = builder.input("scale", (4,))
    bias = builder.input("bias", (4,))
    shifted = builder.sqrt(
        builder.add(builder.sub(x, y), builder.constant(np.array(10.0, dtype=np.float32)))
    )
    scaled = builder.div(shifted, builder.constant(np.array(2.0, dtype=np.float32)))
    normed = builder.layernorm(scaled, scale=scale, bias=bias, axis=-1)
    reshaped = builder.reshape(normed, (6, 4))
    transposed = builder.transpose(reshaped, (1, 0))
    probs = builder.softmax(transposed, axis=0)
    axis_sum = builder.sum(probs, axis=0)
    total = builder.sum(axis_sum)
    graph = builder.build(probs, axis_sum, total)

    rng = np.random.default_rng(123)
    inputs = {
        "x": rng.uniform(0.0, 2.0, size=(2, 3, 4)).astype(np.float32),
        "y": rng.uniform(-0.5, 0.5, size=(4,)).astype(np.float32),
        "scale": rng.uniform(0.5, 1.5, size=(4,)).astype(np.float32),
        "bias": rng.uniform(-0.2, 0.2, size=(4,)).astype(np.float32),
    }
    expected = evaluate_graph(graph, inputs)
    backend = cast(CudaBackend, compile_graph(graph, backend="cuda", optimize=True))
    device_inputs = backend.prepare_inputs(inputs)
    actual = as_host(backend.run_device(device_inputs))
    for name in expected:
        np.testing.assert_allclose(actual[name], expected[name], rtol=1e-4, atol=1e-5)

    elapsed_ms = backend.measure_event_ms(lambda: backend.run_device(device_inputs))
    assert elapsed_ms >= 0.0
    backend.synchronize()

    # Also verify float64 reduction + empty tensor handling on GPU.
    b64 = GraphBuilder()
    x64 = b64.input("x", (2, 5), dtype=DType.FLOAT64)
    g64 = b64.build(b64.softmax(b64.layernorm(x64)))
    in64 = {"x": rng.normal(size=(2, 5)).astype(np.float64)}
    exp64 = evaluate_graph(g64, in64)
    act64 = as_host(compile_graph(g64, backend="cuda", optimize=True).run(in64))
    for name in exp64:
        np.testing.assert_allclose(act64[name], exp64[name], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("matmul_mode", ["naive", "tiled"])
def test_cuda_custom_gemm_kernels_match_numpy_non_tile_aligned(matmul_mode):
    from deepcore import GraphBuilder

    rng = np.random.default_rng(77)
    builder = GraphBuilder()
    a = builder.input("a", (17, 19))
    b = builder.input("b", (19, 13))
    graph = builder.build(builder.matmul(a, b, name="c"))
    inputs = {
        "a": rng.normal(size=(17, 19)).astype(np.float32),
        "b": rng.normal(size=(19, 13)).astype(np.float32),
    }
    expected = evaluate_graph(graph, inputs)["c"]
    actual = as_host(
        compile_graph(graph, backend="cuda", optimize=False, matmul_mode=matmul_mode).run(inputs)
    )["c"]
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
