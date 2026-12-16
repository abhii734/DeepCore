from __future__ import annotations

import numpy as np

from deepcore import GraphBuilder, Op, compile_graph
from deepcore.evaluate import evaluate_graph
from deepcore.passes import (
    eliminate_common_subexpressions,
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
        "shared" not in {nested.id for nested in node.attrs["operations"]} for node in fused_nodes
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
    inputs = {"x": np.arange(6, dtype=np.float32).reshape(2, 1, 3)}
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
        np.testing.assert_allclose(actual[value], expected[value], rtol=2e-6, atol=2e-6)


def test_random_multibranch_dags_match_reference():
    from deepcore import Graph
    from deepcore.memory import plan_memory

    rng = np.random.default_rng(2026)
    for seed in range(12):
        gen = np.random.default_rng(seed + 100)
        batch, width = (2 + (seed % 3), 4 + (seed % 5))
        builder = GraphBuilder()
        x = builder.input("x", (batch, width))
        y = builder.input("y", (1, width))
        bias = builder.constant(gen.normal(0, 0.2, size=(width,)).astype(np.float32))
        scale = builder.constant(gen.uniform(0.5, 1.5, size=()).astype(np.float32))
        pool: list[str] = [x, y, bias, scale]
        candidates: list[str] = [builder.add(x, y)]
        pool.append(candidates[0])
        builder.tanh(x, name="dead_branch")

        for _step in range(10):
            choice = int(gen.integers(0, 6))
            a = pool[int(gen.integers(0, len(pool)))]
            b = pool[int(gen.integers(0, len(pool)))]
            if choice == 0:
                node = builder.add(a, b)
            elif choice == 1:
                node = builder.sub(a, b)
            elif choice == 2:
                node = builder.mul(a, b)
            elif choice == 3:
                node = builder.relu(a)
            elif choice == 4:
                node = builder.tanh(a)
            else:
                node = builder.neg(a)
            pool.append(node)
            candidates.append(node)

        # Add shape/reduction/normalization boundary ops fed by branches from the DAG.
        branch_a = candidates[-1]
        branch_b = candidates[len(candidates) // 2]
        full_a = builder.add(branch_a, builder.constant(np.zeros((batch, width), dtype=np.float32)))
        normed = builder.layernorm(full_a, axis=-1)
        probs = builder.softmax(normed, axis=-1)
        reduced = builder.sum(builder.transpose(probs), axis=0)
        outputs = [branch_b, probs, reduced]
        graph = builder.build(*dict.fromkeys(outputs))

        optimized = optimize_graph(graph)
        assert optimize_graph(optimized).to_dict() == optimized.to_dict()
        assert Graph.from_dict(optimized.to_dict()).to_dict() == optimized.to_dict()

        plan = plan_memory(optimized)
        by_buffer: dict[int, list] = {}
        for alloc in plan.assignments.values():
            by_buffer.setdefault(alloc.buffer_id, []).append(alloc)
        for allocs in by_buffer.values():
            allocs.sort(key=lambda item: item.birth)
            for idx in range(len(allocs) - 1):
                assert allocs[idx].death < allocs[idx + 1].birth

        inputs = {
            "x": rng.normal(0, 0.5, size=(batch, width)).astype(np.float32),
            "y": rng.normal(0, 0.5, size=(1, width)).astype(np.float32),
        }
        expected = evaluate_graph(graph, inputs)
        opt_inputs = {name: inputs[name] for name in optimized.inputs}
        actual = compile_graph(optimized, optimize=True).run(opt_inputs)
        for out_name in expected:
            np.testing.assert_allclose(actual[out_name], expected[out_name], rtol=1e-5, atol=1e-5)


def test_cse_deduplicates_cascading_subexpressions_and_preserves_outputs():
    builder = GraphBuilder()
    x = builder.input("x", (2, 4))
    a1 = builder.relu(x, name="a1")
    a2 = builder.relu(x, name="a2")
    b1 = builder.tanh(a1, name="b1")
    b2 = builder.tanh(a2, name="b2")
    out = builder.add(b1, b2, name="out")
    graph = builder.build(out)

    cse = eliminate_common_subexpressions(graph)
    assert "a2" not in {node.id for node in cse.nodes}
    assert "b2" not in {node.id for node in cse.nodes}
    assert cse.node("out").inputs == ("b1", "b1")

    inputs = {"x": np.linspace(-1.0, 1.0, 8, dtype=np.float32).reshape(2, 4)}
    np.testing.assert_allclose(
        evaluate_graph(cse, inputs)["out"], evaluate_graph(graph, inputs)["out"]
    )

    # Duplicate nodes exposed as graph outputs must remain materialized.
    b2_builder = GraphBuilder()
    x2 = b2_builder.input("x", (3,))
    r1 = b2_builder.relu(x2, name="r1")
    r2 = b2_builder.relu(x2, name="r2")
    r3 = b2_builder.relu(x2, name="r3")
    s1 = b2_builder.sum(r3, axis=0, keepdims=True, name="s1")
    s2 = b2_builder.sum(r1, axis=0, keepdims=True, name="s2")
    out_graph = b2_builder.build(r2, s1, s2)
    cse_out = eliminate_common_subexpressions(out_graph)
    assert "r2" in {node.id for node in cse_out.nodes}
    assert "r3" not in {node.id for node in cse_out.nodes}
    assert cse_out.node("s1").inputs == ("r1",)
    assert cse_out.node("s2").inputs == ("r1",)
    # After CSE, r1 has multiple consumers so fusion does not duplicate it.
    opt = optimize_graph(out_graph)
    assert "r1" in {node.id for node in opt.nodes}
    res_ref = evaluate_graph(out_graph, {"x": np.array([-1.0, 2.0, 3.0], dtype=np.float32)})
    res_opt = compile_graph(opt, optimize=True).run(
        {"x": np.array([-1.0, 2.0, 3.0], dtype=np.float32)}
    )
    for key in res_ref:
        np.testing.assert_allclose(res_opt[key], res_ref[key])
