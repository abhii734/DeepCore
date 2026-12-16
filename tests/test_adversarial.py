from __future__ import annotations

import numpy as np
import pytest

from deepcore import (
    DType,
    Graph,
    GraphBuilder,
    GraphValidationError,
    Node,
    Op,
    TensorType,
    compile_graph,
)
from deepcore.backends.cuda_codegen import generate_cuda_source
from deepcore.benchmark import TimingStats, measure
from deepcore.evaluate import evaluate_graph
from deepcore.memory import plan_memory
from deepcore.passes import fold_constants, fuse_elementwise, optimize_graph


def test_duplicate_graph_outputs_are_rejected():
    builder = GraphBuilder()
    x = builder.input("x", (1,))
    with pytest.raises(GraphValidationError, match="unique"):
        builder.build(x, x)


def test_empty_graph_and_unknown_output_are_rejected():
    with pytest.raises(GraphValidationError, match="at least one"):
        Graph((), ())
    builder = GraphBuilder()
    x = builder.input("x", (1,))
    with pytest.raises(GraphValidationError, match="Unknown graph output"):
        Graph((builder.node(x),), ("missing",))


def test_constant_payload_is_validated():
    wrong_size = Node(
        "constant",
        Op.CONSTANT,
        attrs={"data": (1.0,)},
        output_type=TensorType((2,)),
    )
    with pytest.raises(GraphValidationError, match="does not match"):
        Graph((wrong_size,), ("constant",))
    wrong_type = Node(
        "constant",
        Op.CONSTANT,
        attrs={"data": ("not-a-number",)},
        output_type=TensorType((1,)),
    )
    with pytest.raises(GraphValidationError, match="real numbers"):
        Graph((wrong_type,), ("constant",))


def test_scalar_and_constant_only_graphs_execute():
    builder = GraphBuilder()
    constant = builder.constant(np.array(2.0, dtype=np.float32))
    output = builder.tanh(builder.exp(constant), name="output")
    graph = builder.build(output)
    optimized = optimize_graph(graph)
    assert optimized.node("output").op is Op.CONSTANT
    result = compile_graph(optimized, optimize=False).run({})["output"]
    np.testing.assert_allclose(result, np.tanh(np.exp(np.float32(2.0))))


def test_input_can_be_a_graph_output_and_is_copied():
    builder = GraphBuilder()
    x = builder.input("x", (2,))
    backend = compile_graph(builder.build(x))
    source = np.array([1, 2], dtype=np.float32)
    result = backend.run({"x": source})["x"]
    result[0] = 99
    assert source[0] == 1


def test_negative_axis_reduction_matches_numpy():
    builder = GraphBuilder()
    x = builder.input("x", (2, 3), dtype=DType.FLOAT64)
    output = builder.sum(x, axis=-1)
    graph = builder.build(output)
    inputs = {"x": np.arange(6, dtype=np.float64).reshape(2, 3)}
    actual = compile_graph(graph).run(inputs)[output]
    np.testing.assert_allclose(actual, np.sum(inputs["x"], axis=-1))


def test_float16_cpu_and_special_values_are_not_rejected():
    builder = GraphBuilder()
    x = builder.input("x", (4,), dtype=DType.FLOAT16)
    output = builder.tanh(builder.relu(x))
    graph = builder.build(output)
    inputs = {"x": np.array([np.nan, -np.inf, -0.0, 1.0], dtype=np.float16)}
    expected = evaluate_graph(graph, inputs)[output]
    actual = compile_graph(graph).run(inputs)[output]
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3, equal_nan=True)


def test_branching_diamond_fuses_into_one_valid_region():
    builder = GraphBuilder()
    x = builder.input("x", (5,))
    shared = builder.relu(x)
    left = builder.tanh(shared)
    right = builder.exp(shared)
    output = builder.add(left, right)
    graph = builder.build(output)
    fused = fuse_elementwise(graph)
    fused_nodes = [node for node in fused.nodes if node.op is Op.FUSED]
    assert len(fused_nodes) == 1
    assert fused_nodes[0].inputs == (shared,)
    inputs = {"x": np.linspace(-1, 1, 5, dtype=np.float32)}
    np.testing.assert_allclose(
        evaluate_graph(fused, inputs)[output],
        evaluate_graph(graph, inputs)[output],
        rtol=1e-6,
        atol=1e-6,
    )


def test_memory_pools_do_not_mix_dtypes():
    builder = GraphBuilder()
    x32 = builder.input("x32", (3,), dtype=DType.FLOAT32)
    x64 = builder.input("x64", (3,), dtype=DType.FLOAT64)
    first64 = builder.relu(x64)
    middle64 = builder.exp(first64)
    first32 = builder.relu(x32)
    middle32 = builder.exp(first32)
    last32 = builder.tanh(middle32)
    last64 = builder.tanh(middle64)
    plan = plan_memory(builder.build(last32, last64))
    assert plan.assignments[first32].buffer_id == plan.assignments[last32].buffer_id
    assert plan.assignments[first64].buffer_id == plan.assignments[last64].buffer_id
    assert plan.assignments[last32].buffer_id != plan.assignments[last64].buffer_id
    assert plan.to_dict()["saved_bytes"] > 0


def test_constant_fold_rejects_negative_budget(elementwise_graph):
    with pytest.raises(ValueError, match="negative"):
        fold_constants(elementwise_graph, max_elements=-1)


def test_scalar_and_empty_cuda_codegen_are_well_formed():
    scalar_builder = GraphBuilder()
    scalar = scalar_builder.input("scalar", ())
    scalar_graph = fuse_elementwise(
        scalar_builder.build(scalar_builder.tanh(scalar_builder.relu(scalar)))
    )
    scalar_source = generate_cuda_source(scalar_graph)
    assert "int n" in scalar_source
    assert "% 0" not in scalar_source

    empty_builder = GraphBuilder()
    empty = empty_builder.input("empty", (0, 3))
    empty_graph = fuse_elementwise(
        empty_builder.build(empty_builder.tanh(empty_builder.relu(empty)))
    )
    empty_source = generate_cuda_source(empty_graph)
    assert "% 0" not in empty_source


def test_float64_codegen_uses_double_math():
    builder = GraphBuilder()
    x = builder.input("x", (2,), dtype=DType.FLOAT64)
    graph = fuse_elementwise(builder.build(builder.tanh(builder.relu(x))))
    source = generate_cuda_source(graph)
    assert "const double" in source
    assert "fmax(" in source
    assert "tanh(" in source
    assert "fmaxf" not in source


def test_single_timing_sample_has_defined_distribution_statistics():
    result = measure(lambda: None, warmup=0, repeats=1)
    assert result.stdev_ms == 0
    assert result.p95_ms == result.min_ms
    assert result.to_dict()["repeats"] == 1
    with pytest.raises(ValueError, match="At least one"):
        TimingStats((), 0)


def test_invalid_model_dimensions_fail_before_execution():
    from deepcore.examples import build_mlp

    with pytest.raises(ValueError, match="positive"):
        build_mlp(width=0)
    with pytest.raises(ValueError, match="positive"):
        build_mlp(batch=-1)
