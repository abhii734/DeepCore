from __future__ import annotations

import numpy as np

from deepcore import GraphBuilder, Op, compile_graph
from deepcore.evaluate import evaluate_graph
from deepcore.passes import (
    eliminate_dead_code,
    fold_constants,
    fuse_elementwise,
    optimize_graph,
)


def test_dead_code_elimination_keeps_only_output_ancestors():
    builder = GraphBuilder()
    x = builder.input("x", (2,))
    used = builder.relu(x)
    builder.tanh(x, name="unused")
    graph = eliminate_dead_code(builder.build(used))
    assert {node.id for node in graph.nodes} == {"x", used}


def test_constant_folding_collapses_constant_subgraph():
    builder = GraphBuilder()
    x = builder.input("x", (2,))
    two = builder.constant(np.array([2, 2], dtype=np.float32))
    four = builder.constant(np.array([4, 4], dtype=np.float32))
    eight = builder.mul(two, four, name="eight")
    graph = fold_constants(builder.build(builder.add(x, eight)))
    assert graph.node("eight").op is Op.CONSTANT
    result = evaluate_graph(graph, {"x": np.array([1, 2], dtype=np.float32)})
    np.testing.assert_array_equal(result[next(iter(result))], [9, 10])


def test_constant_folding_respects_element_budget():
    builder = GraphBuilder()
    x = builder.constant(np.ones((32, 32), dtype=np.float32))
    y = builder.exp(x, name="large")
    graph = fold_constants(builder.build(y), max_elements=16)
    assert graph.node("large").op is Op.EXP


def test_fusion_combines_elementwise_chain(elementwise_graph):
    fused = fuse_elementwise(elementwise_graph)
    fused_nodes = [node for node in fused.nodes if node.op is Op.FUSED]
    assert len(fused_nodes) == 1
    assert [node.op for node in fused_nodes[0].attrs["operations"]] == [
        Op.MUL,
        Op.RELU,
        Op.TANH,
    ]


def test_fusion_preserves_shared_intermediate():
    builder = GraphBuilder()
    x = builder.input("x", (3,))
    shared = builder.relu(x, name="shared")
    left = builder.neg(builder.tanh(shared))
    right = builder.neg(builder.exp(shared))
    graph = fuse_elementwise(builder.build(left, right))
    assert "shared" in {node.id for node in graph.nodes}
    fused_nodes = [node for node in graph.nodes if node.op is Op.FUSED]
    assert len(fused_nodes) == 2
    assert all(
        "shared" not in {nested.id for nested in node.attrs["operations"]}
        for node in fused_nodes
    )


def test_fusion_does_not_hide_graph_output():
    builder = GraphBuilder()
    x = builder.input("x", (3,))
    intermediate = builder.relu(x)
    output = builder.tanh(intermediate)
    graph = fuse_elementwise(builder.build(intermediate, output))
    assert graph.node(intermediate).op is Op.RELU
    assert graph.node(output).op is Op.TANH
    assert all(node.op is not Op.FUSED for node in graph.nodes)


def test_fusion_can_cross_broadcasting_boundary(broadcast_graph):
    optimized = optimize_graph(broadcast_graph)
    assert any(node.op is Op.FUSED for node in optimized.nodes)
    inputs = {"x": np.arange(18, dtype=np.float32).reshape(2, 1, 3)}
    np.testing.assert_allclose(
        evaluate_graph(optimized, inputs)[next(iter(optimized.outputs))],
        evaluate_graph(broadcast_graph, inputs)[next(iter(broadcast_graph.outputs))],
    )


def test_optimization_is_idempotent(elementwise_graph):
    once = optimize_graph(elementwise_graph)
    twice = optimize_graph(once)
    assert once.to_dict() == twice.to_dict()


def test_optimized_graph_round_trips_through_json(elementwise_graph):
    optimized = optimize_graph(elementwise_graph)
    from deepcore import Graph

    restored = Graph.from_dict(optimized.to_dict())
    assert restored.to_dict() == optimized.to_dict()


def test_random_elementwise_graphs_match_reference():
    rng = np.random.default_rng(42)
    for size in (1, 7, 64):
        builder = GraphBuilder()
        x = builder.input("x", (size,))
        y = builder.input("y", (size,))
        value = builder.add(x, y)
        value = builder.mul(value, value)
        value = builder.neg(value)
        value = builder.exp(value)
        value = builder.tanh(value)
        graph = builder.build(value)
        inputs = {
            "x": rng.normal(0, 0.1, size).astype(np.float32),
            "y": rng.normal(0, 0.1, size).astype(np.float32),
        }
        expected = evaluate_graph(graph, inputs)
        actual = compile_graph(graph, optimize=True).run(inputs)
        np.testing.assert_allclose(
            actual[value], expected[value], rtol=2e-6, atol=2e-6
        )
