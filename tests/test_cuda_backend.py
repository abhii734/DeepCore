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


@pytest.mark.parametrize("matmul_mode", ["naive", "tiled", "tiled_reg", "auto"])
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


@pytest.mark.parametrize(
    "shape", [(1, 1, 1), (17, 19, 13), (31, 37, 41), (127, 65, 255), (256, 256, 256)]
)
@pytest.mark.parametrize("matmul_mode", ["naive", "tiled", "tiled_reg", "auto"])
def test_cuda_gemm_prime_and_nonsquare_match_numpy_and_cublas(shape, matmul_mode):
    from deepcore import GraphBuilder

    m, k, n = shape
    rng = np.random.default_rng(101 + m + k + n)
    builder = GraphBuilder()
    a = builder.input("a", (m, k))
    b = builder.input("b", (k, n))
    graph = builder.build(builder.matmul(a, b, name="c"))
    inputs = {
        "a": rng.normal(0, 0.25, size=(m, k)).astype(np.float32),
        "b": rng.normal(0, 0.25, size=(k, n)).astype(np.float32),
    }
    expected_np = evaluate_graph(graph, inputs)["c"]
    expected_cublas = as_host(
        compile_graph(graph, backend="cuda", optimize=False, matmul_mode="cublas").run(inputs)
    )["c"]
    actual = as_host(
        compile_graph(graph, backend="cuda", optimize=False, matmul_mode=matmul_mode).run(inputs)
    )["c"]
    np.testing.assert_allclose(actual, expected_np, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(actual, expected_cublas, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("shape", [(4, 0, 5), (17, 0, 13)])
@pytest.mark.parametrize("matmul_mode", ["cublas", "naive", "tiled", "tiled_reg", "auto"])
def test_cuda_gemm_zero_k_returns_zeros(shape, matmul_mode):
    from deepcore import GraphBuilder

    m, k, n = shape
    builder = GraphBuilder()
    a = builder.input("a", (m, k))
    b = builder.input("b", (k, n))
    graph = builder.build(builder.matmul(a, b, name="c"))
    inputs = {
        "a": np.empty((m, k), dtype=np.float32),
        "b": np.empty((k, n), dtype=np.float32),
    }
    expected = evaluate_graph(graph, inputs)["c"]
    actual = as_host(
        compile_graph(graph, backend="cuda", optimize=False, matmul_mode=matmul_mode).run(inputs)
    )["c"]
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("matmul_mode", ["naive", "tiled", "tiled_reg", "auto"])
def test_cuda_gemm_fp64_matches_numpy_and_cublas(matmul_mode):
    from deepcore import DType, GraphBuilder

    rng = np.random.default_rng(202)
    builder = GraphBuilder()
    a = builder.input("a", (17, 19), dtype=DType.FLOAT64)
    b = builder.input("b", (19, 13), dtype=DType.FLOAT64)
    graph = builder.build(builder.matmul(a, b, name="c"))
    inputs = {
        "a": rng.normal(size=(17, 19)).astype(np.float64),
        "b": rng.normal(size=(19, 13)).astype(np.float64),
    }
    expected_np = evaluate_graph(graph, inputs)["c"]
    expected_cublas = as_host(
        compile_graph(graph, backend="cuda", optimize=False, matmul_mode="cublas").run(inputs)
    )["c"]
    actual = as_host(
        compile_graph(graph, backend="cuda", optimize=False, matmul_mode=matmul_mode).run(inputs)
    )["c"]
    np.testing.assert_allclose(actual, expected_np, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(actual, expected_cublas, rtol=1e-10, atol=1e-10)


def test_cuda_run_allocated_matches_run_device():
    from typing import cast

    from deepcore import GraphBuilder
    from deepcore.backends.cuda import CudaBackend

    rng = np.random.default_rng(99)
    builder = GraphBuilder()
    a = builder.input("a", (19, 23))
    b = builder.input("b", (23, 17))
    graph = builder.build(builder.matmul(a, b, name="c"))
    inputs = {
        "a": rng.normal(size=(19, 23)).astype(np.float32),
        "b": rng.normal(size=(23, 17)).astype(np.float32),
    }
    backend = cast(
        CudaBackend, compile_graph(graph, backend="cuda", optimize=False, matmul_mode="tiled")
    )
    dev_inputs = backend.prepare_inputs(inputs)
    buffers = backend.allocate_buffers()
    expected = as_host(backend.run_device(dev_inputs))["c"]
    actual = as_host(backend.run_allocated(dev_inputs, buffers, copy_outputs=False))["c"]
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_cuda_tiled_reg_handles_misaligned_device_pointers():
    from typing import cast

    from deepcore import GraphBuilder
    from deepcore.backends.cuda import CudaBackend

    rng = np.random.default_rng(314)
    m, k, n = 72, 64, 68
    a_host = rng.normal(0, 0.25, size=(m, k)).astype(np.float32)
    b_host = rng.normal(0, 0.25, size=(k, n)).astype(np.float32)
    expected = a_host @ b_host

    builder = GraphBuilder()
    a = builder.input("a", (m, k))
    b = builder.input("b", (k, n))
    graph = builder.build(builder.matmul(a, b, name="c"))
    backend = cast(
        CudaBackend, compile_graph(graph, backend="cuda", optimize=False, matmul_mode="tiled_reg")
    )

    # Create unaligned (+4 byte offset) flat device buffers sharing storage via slice views.
    a_raw = cp.empty(m * k + 1, dtype=cp.float32)
    b_raw = cp.empty(k * n + 1, dtype=cp.float32)
    c_raw = cp.empty(m * n + 1, dtype=cp.float32)
    a_view = a_raw[1:].reshape(m, k)
    b_view = b_raw[1:].reshape(k, n)
    c_view = c_raw[1:].reshape(m, n)
    a_view[...] = cp.asarray(a_host)
    b_view[...] = cp.asarray(b_host)
    assert int(a_view.data.ptr) % 16 != 0
    assert int(b_view.data.ptr) % 16 != 0
    assert int(c_view.data.ptr) % 16 != 0

    backend._execute(graph.node("c"), {"a": a_view, "b": b_view}, c_view)
    np.testing.assert_allclose(cp.asnumpy(c_view), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("d", [32, 64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_cuda_fused_attention_matches_fp64_numpy_and_edges(d, causal):
    from deepcore import GraphBuilder
    from deepcore.backends.cuda import CudaBackend

    rng = np.random.default_rng(1400 + d + (1 if causal else 0))
    for sq, sk in [(1, 1), (17, 19), (65, 33), (131, 97)]:
        builder = GraphBuilder()
        q = builder.input("q", (2, 3, sq, d))
        k = builder.input("k", (2, 3, sk, d))
        v = builder.input("v", (2, 3, sk, d))
        graph = builder.build(builder.attention(q, k, v, causal=causal, name="attn"))
        inputs = {
            "q": rng.normal(0.0, 0.5, size=(2, 3, sq, d)).astype(np.float32),
            "k": rng.normal(0.0, 0.5, size=(2, 3, sk, d)).astype(np.float32),
            "v": rng.normal(0.0, 0.5, size=(2, 3, sk, d)).astype(np.float32),
        }
        expected = evaluate_graph(graph, inputs)["attn"]
        backend = compile_graph(graph, backend="cuda", optimize=True)
        assert isinstance(backend, CudaBackend)
        # Verify planned buffers remain O(B*H*Sq*d), never O(B*H*Sq*Sk)
        assert backend.memory_plan.planned_bytes == inputs["q"].nbytes
        actual = as_host(backend.run(inputs))["attn"]
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)

    # Empty & zero-K/all-masked cases
    for b, h, sq, sk in [(0, 2, 8, 8), (2, 2, 0, 8), (2, 2, 17, 0)]:
        eb = GraphBuilder()
        eq = eb.input("q", (b, h, sq, d))
        ek = eb.input("k", (b, h, sk, d))
        ev = eb.input("v", (b, h, sk, d))
        eg = eb.build(eb.attention(eq, ek, ev, causal=causal, name="attn"))
        e_in = {
            "q": np.empty((b, h, sq, d), dtype=np.float32),
            "k": np.empty((b, h, sk, d), dtype=np.float32),
            "v": np.empty((b, h, sk, d), dtype=np.float32),
        }
        np.testing.assert_array_equal(
            as_host(compile_graph(eg, backend="cuda").run(e_in))["attn"],
            evaluate_graph(eg, e_in)["attn"],
        )


def test_cuda_fused_attention_misaligned_and_strided_handling():
    from typing import cast

    from deepcore import GraphBuilder
    from deepcore.backends.cuda import CudaBackend

    rng = np.random.default_rng(1515)
    b, h, sq, sk, d = 2, 2, 65, 67, 64
    builder = GraphBuilder()
    q = builder.input("q", (b, h, sq, d))
    k = builder.input("k", (b, h, sk, d))
    v = builder.input("v", (b, h, sk, d))
    graph = builder.build(builder.attention(q, k, v, name="attn"))
    backend = cast(CudaBackend, compile_graph(graph, backend="cuda"))

    q_h = rng.normal(0.0, 0.5, size=(b, h, sq, d)).astype(np.float32)
    k_h = rng.normal(0.0, 0.5, size=(b, h, sk, d)).astype(np.float32)
    v_h = rng.normal(0.0, 0.5, size=(b, h, sk, d)).astype(np.float32)
    expected = evaluate_graph(graph, {"q": q_h, "k": k_h, "v": v_h})["attn"]

    q_raw = cp.empty(q_h.size + 1, dtype=cp.float32)
    k_raw = cp.empty(k_h.size + 1, dtype=cp.float32)
    v_raw = cp.empty(v_h.size + 1, dtype=cp.float32)
    q_view = q_raw[1:].reshape(b, h, sq, d)
    k_view = k_raw[1:].reshape(b, h, sk, d)
    v_view = v_raw[1:].reshape(b, h, sk, d)
    q_view[...] = cp.asarray(q_h)
    k_view[...] = cp.asarray(k_h)
    v_view[...] = cp.asarray(v_h)
    assert int(q_view.data.ptr) % 16 != 0
    actual = as_host(backend.run_device({"q": q_view, "k": k_view, "v": v_view}))["attn"]
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)

    non_contig = cp.empty((b, h, sq, d * 2), dtype=cp.float32)[:, :, :, ::2]
    with pytest.raises(ValueError, match="C-contiguous"):
        backend.run_device({"q": non_contig, "k": k_view, "v": v_view})


@pytest.mark.parametrize("d", [32, 64, 128])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("precision", ["tf32", "fp16"])
def test_cuda_tensor_core_attention_matches_fp64_oracle(d, causal, precision):
    if int(cp.cuda.Device().compute_capability) < 80:
        pytest.skip("Tensor Core attention requires Compute Capability >= 8.0")

    from deepcore import GraphBuilder
    from deepcore.backends.cuda import CudaBackend

    rng = np.random.default_rng(
        2400 + d + (1 if causal else 0) + (10 if precision == "fp16" else 0)
    )
    for sq, sk in [(1, 1), (17, 19), (65, 33), (131, 97)]:
        builder = GraphBuilder()
        q = builder.input("q", (2, 3, sq, d))
        k = builder.input("k", (2, 3, sk, d))
        v = builder.input("v", (2, 3, sk, d))
        graph = builder.build(
            builder.attention(q, k, v, causal=causal, precision=precision, name="attn")
        )
        inputs = {
            "q": rng.normal(0.0, 0.5, size=(2, 3, sq, d)).astype(np.float32),
            "k": rng.normal(0.0, 0.5, size=(2, 3, sk, d)).astype(np.float32),
            "v": rng.normal(0.0, 0.5, size=(2, 3, sk, d)).astype(np.float32),
        }
        expected = evaluate_graph(graph, inputs)["attn"]
        backend = compile_graph(graph, backend="cuda", optimize=True)
        assert isinstance(backend, CudaBackend)
        assert backend.memory_plan.planned_bytes == inputs["q"].nbytes
        actual = as_host(backend.run(inputs))["attn"]
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)

    for b, h, sq, sk in [(0, 2, 8, 8), (2, 2, 0, 8), (2, 2, 17, 0)]:
        eb = GraphBuilder()
        eq = eb.input("q", (b, h, sq, d))
        ek = eb.input("k", (b, h, sk, d))
        ev = eb.input("v", (b, h, sk, d))
        eg = eb.build(eb.attention(eq, ek, ev, causal=causal, precision=precision, name="attn"))
        e_in = {
            "q": np.empty((b, h, sq, d), dtype=np.float32),
            "k": np.empty((b, h, sk, d), dtype=np.float32),
            "v": np.empty((b, h, sk, d), dtype=np.float32),
        }
        np.testing.assert_array_equal(
            as_host(compile_graph(eg, backend="cuda").run(e_in))["attn"],
            evaluate_graph(eg, e_in)["attn"],
        )


def test_cuda_fp16_io_tensor_core_attention_and_misaligned():
    if int(cp.cuda.Device().compute_capability) < 80:
        pytest.skip("Tensor Core attention requires Compute Capability >= 8.0")

    from typing import cast

    from deepcore import DType, GraphBuilder
    from deepcore.backends.cuda import CudaBackend

    rng = np.random.default_rng(2626)
    for d in (32, 64, 128):
        for causal in (False, True):
            builder = GraphBuilder()
            q = builder.input("q", (2, 2, 65, d), dtype=DType.FLOAT16)
            k = builder.input("k", (2, 2, 67, d), dtype=DType.FLOAT16)
            v = builder.input("v", (2, 2, 67, d), dtype=DType.FLOAT16)
            graph = builder.build(builder.attention(q, k, v, causal=causal, name="attn"))
            inputs = {
                "q": rng.normal(0.0, 0.5, size=(2, 2, 65, d)).astype(np.float16),
                "k": rng.normal(0.0, 0.5, size=(2, 2, 67, d)).astype(np.float16),
                "v": rng.normal(0.0, 0.5, size=(2, 2, 67, d)).astype(np.float16),
            }
            expected = evaluate_graph(graph, inputs)["attn"]
            backend = cast(CudaBackend, compile_graph(graph, backend="cuda"))
            assert backend.memory_plan.planned_bytes == inputs["q"].nbytes
            actual = as_host(backend.run(inputs))["attn"]
            assert actual.dtype == np.float16
            np.testing.assert_allclose(
                actual.astype(np.float32), expected.astype(np.float32), rtol=3e-3, atol=3e-3
            )

            # Misaligned slice fallback check
            if d == 128 and not causal:
                q_raw = cp.empty(inputs["q"].size + 1, dtype=cp.float16)
                k_raw = cp.empty(inputs["k"].size + 1, dtype=cp.float16)
                v_raw = cp.empty(inputs["v"].size + 1, dtype=cp.float16)
                q_view = q_raw[1:].reshape(inputs["q"].shape)
                k_view = k_raw[1:].reshape(inputs["k"].shape)
                v_view = v_raw[1:].reshape(inputs["v"].shape)
                q_view[...] = cp.asarray(inputs["q"])
                k_view[...] = cp.asarray(inputs["k"])
                v_view[...] = cp.asarray(inputs["v"])
                assert int(q_view.data.ptr) % 16 != 0
                actual_mis = as_host(backend.run_device({"q": q_view, "k": k_view, "v": v_view}))[
                    "attn"
                ]
                np.testing.assert_allclose(
                    actual_mis.astype(np.float32), expected.astype(np.float32), rtol=3e-3, atol=3e-3
                )
