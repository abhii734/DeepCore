from __future__ import annotations

import numpy as np
import pytest

from deepcore import DType, GraphBuilder, compile_graph
from deepcore.evaluate import evaluate_graph


def assert_outputs_close(actual, expected):
    assert actual.keys() == expected.keys()
    for name in actual:
        np.testing.assert_allclose(actual[name], expected[name], rtol=1e-6, atol=1e-6)


def test_reference_matches_direct_numpy(elementwise_graph, sample_inputs):
    result = evaluate_graph(elementwise_graph, sample_inputs)["tanh_0"]
    x = sample_inputs["x"]
    weights = elementwise_graph.node("weights")
    values = np.asarray(weights.attrs["data"], dtype=np.float32).reshape(2, 3)
    expected = np.tanh(np.maximum(x * values, 0))
    np.testing.assert_allclose(result, expected)


def test_compiled_numpy_matches_reference(elementwise_graph, sample_inputs):
    expected = evaluate_graph(elementwise_graph, sample_inputs)
    baseline = compile_graph(elementwise_graph, backend="numpy", optimize=False)
    optimized = compile_graph(elementwise_graph, backend="numpy", optimize=True)
    assert_outputs_close(baseline.run(sample_inputs), expected)
    assert_outputs_close(optimized.run(sample_inputs), expected)


def test_broadcasting_and_scalar_constants(broadcast_graph):
    inputs = {"x": np.arange(18, dtype=np.float32).reshape(2, 1, 3)}
    expected = (inputs["x"] + np.array([1, 2, 3], dtype=np.float32)) * 2
    actual = compile_graph(broadcast_graph, optimize=True).run(inputs)
    np.testing.assert_allclose(actual[next(iter(actual))], expected)


def test_matmul_and_bias(matmul_graph):
    inputs = {"x": np.arange(6, dtype=np.float64).reshape(2, 3)}
    actual = compile_graph(matmul_graph, optimize=True).run(inputs)
    weights = np.arange(12, dtype=np.float64).reshape(3, 4) / 10
    expected = np.maximum(inputs["x"] @ weights + 0.25, 0)
    np.testing.assert_allclose(actual[next(iter(actual))], expected)


def test_reduction_variants():
    builder = GraphBuilder()
    x = builder.input("x", (2, 3), dtype=DType.FLOAT64)
    total = builder.sum(x)
    rows = builder.sum(x, axis=1, keepdims=True)
    graph = builder.build(total, rows)
    inputs = {"x": np.arange(6, dtype=np.float64).reshape(2, 3)}
    actual = compile_graph(graph, optimize=True).run(inputs)
    np.testing.assert_allclose(actual[total], np.sum(inputs["x"]))
    np.testing.assert_allclose(actual[rows], np.sum(inputs["x"], axis=1, keepdims=True))


def test_multiple_outputs_remain_independent():
    builder = GraphBuilder()
    x = builder.input("x", (3,))
    first = builder.relu(x)
    second = builder.mul(first, builder.constant(np.array(2, dtype=np.float32)))
    graph = builder.build(first, second)
    result = compile_graph(graph, optimize=True).run(
        {"x": np.array([-1, 2, 3], dtype=np.float32)}
    )
    np.testing.assert_array_equal(result[first], [0, 2, 3])
    np.testing.assert_array_equal(result[second], [0, 4, 6])


def test_input_validation_rejects_missing_extra_wrong_shape_and_dtype(elementwise_graph):
    backend = compile_graph(elementwise_graph, optimize=False)
    valid = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="Missing"):
        backend.run({})
    with pytest.raises(ValueError, match="Unexpected"):
        backend.run({"x": valid, "extra": valid})
    with pytest.raises(ValueError, match="shape"):
        backend.run({"x": np.zeros((3, 2), dtype=np.float32)})
    with pytest.raises(ValueError, match="dtype"):
        backend.run({"x": np.zeros((2, 3), dtype=np.float64)})


def test_input_integer_arrays_are_not_silently_cast(elementwise_graph):
    backend = compile_graph(elementwise_graph, optimize=False)
    with pytest.raises(ValueError, match="dtype"):
        backend.run({"x": np.zeros((2, 3), dtype=np.int32)})


def test_returned_outputs_are_not_modified_by_next_run(elementwise_graph, sample_inputs):
    backend = compile_graph(elementwise_graph, optimize=True)
    first = backend.run(sample_inputs)
    snapshot = first["tanh_0"].copy()
    backend.run({"x": np.ones((2, 3), dtype=np.float32)})
    np.testing.assert_array_equal(first["tanh_0"], snapshot)


def test_zero_sized_tensors_execute():
    builder = GraphBuilder()
    x = builder.input("x", (0, 3))
    graph = builder.build(builder.relu(x))
    result = compile_graph(graph, optimize=True).run({"x": np.empty((0, 3), dtype=np.float32)})
    assert result[next(iter(result))].shape == (0, 3)


def test_unknown_backend_has_actionable_error(elementwise_graph):
    with pytest.raises(ValueError, match="Unknown backend"):
        compile_graph(elementwise_graph, backend="made-up")
