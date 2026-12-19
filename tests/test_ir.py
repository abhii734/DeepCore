from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from deepcore import DType, Graph, GraphBuilder, GraphValidationError, Node, Op, TensorType
from deepcore.ir import broadcast_shape, infer_output_type


def test_tensor_type_normalizes_shape_and_computes_size():
    tensor_type = TensorType((2, 3, 4), DType.FLOAT32)
    assert tensor_type.size == 24
    assert tensor_type.nbytes == 96
    assert TensorType(()).size == 1
    assert TensorType((2, 0, 3)).size == 0


@pytest.mark.parametrize("shape", [(-1,), (1.5,), (True,)])
def test_tensor_type_rejects_invalid_dimensions(shape):
    with pytest.raises((TypeError, ValueError)):
        TensorType(cast(Any, shape))


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ((2, 3), (3,), (2, 3)),
        ((2, 1, 3), (4, 3), (2, 4, 3)),
        ((), (2, 2), (2, 2)),
        ((1, 0, 3), (2, 1, 3), (2, 0, 3)),
    ],
)
def test_broadcast_shape(left, right, expected):
    assert broadcast_shape(left, right) == expected
    assert broadcast_shape(right, left) == expected


def test_broadcast_shape_rejects_incompatible_dimensions():
    with pytest.raises(GraphValidationError, match="broadcast"):
        broadcast_shape((2, 3), (4, 3))


def test_infer_matmul_and_reduction_shapes():
    matrix = TensorType((2, 3))
    weights = TensorType((3, 4))
    assert infer_output_type(Op.MATMUL, (matrix, weights)).shape == (2, 4)
    assert infer_output_type(Op.SUM, (matrix,), {"axis": 1, "keepdims": False}).shape == (2,)
    assert infer_output_type(Op.SUM, (matrix,), {"axis": None, "keepdims": True}).shape == (1, 1)


def test_graph_rejects_unknown_input():
    value = Node("x", Op.INPUT, (), output_type=TensorType((1,)))
    bad = Node("bad", Op.RELU, ("missing",), output_type=TensorType((1,)))
    with pytest.raises(GraphValidationError, match="unknown"):
        Graph((value, bad), ("bad",))


def test_graph_rejects_duplicate_names():
    value = Node("x", Op.INPUT, (), output_type=TensorType((1,)))
    with pytest.raises(GraphValidationError, match="Duplicate"):
        Graph((value, value), ("x",))


def test_graph_rejects_out_of_order_definitions():
    result = Node(
        "result",
        Op.RELU,
        ("later",),
        output_type=TensorType((1,)),
    )
    later = Node("later", Op.INPUT, (), output_type=TensorType((1,)))
    with pytest.raises(GraphValidationError, match=r"before definition|unknown"):
        Graph((result, later), ("result",))


def test_graph_rejects_incorrect_declared_output_type():
    builder = GraphBuilder()
    x = builder.input("x", (2, 3))
    y = builder.input("y", (2, 3))
    wrong = Node("wrong", Op.ADD, (x, y), output_type=TensorType((3, 2)))
    with pytest.raises(GraphValidationError, match="declared output type"):
        Graph((builder.node(x), builder.node(y), wrong), ("wrong",))


def test_builder_rejects_mixed_dtypes_for_binary_operations():
    builder = GraphBuilder()
    x = builder.input("x", (2,), dtype=DType.FLOAT32)
    y = builder.input("y", (2,), dtype=DType.FLOAT64)
    with pytest.raises(GraphValidationError, match="same dtype"):
        builder.add(x, y)


def test_builder_rejects_invalid_matmul_dimensions():
    builder = GraphBuilder()
    x = builder.input("x", (2, 3))
    y = builder.input("y", (4, 5))
    with pytest.raises(GraphValidationError, match="inner dimensions"):
        builder.matmul(x, y)


def test_sum_rejects_invalid_axis():
    builder = GraphBuilder()
    x = builder.input("x", (2, 3))
    with pytest.raises(GraphValidationError, match="axis"):
        builder.sum(x, axis=2)


def test_graph_is_immutable_to_caller_mutation():
    builder = GraphBuilder()
    x = builder.input("x", (2,))
    graph = builder.build(builder.relu(x))
    nodes = list(graph.nodes)
    nodes.clear()
    assert len(graph.nodes) == 2
    with pytest.raises(AttributeError):
        object.__setattr__(graph, "outputs", ())


def test_scalar_constant_round_trip():
    builder = GraphBuilder()
    value = builder.constant(np.array(3.5, dtype=np.float32), name="value")
    graph = builder.build(value)
    restored = Graph.from_dict(graph.to_dict())
    assert restored.to_dict() == graph.to_dict()
    assert restored.node(value).output_type.shape == ()


def test_modern_ops_validation_and_round_trip():
    builder = GraphBuilder()
    x = builder.input("x", (2, 3, 4))
    scale = builder.input("scale", (4,))
    bias = builder.input("bias", (4,))
    normed = builder.layernorm(x, scale=scale, bias=bias, axis=-1, eps=1e-5)
    reshaped = builder.reshape(normed, (-1, 4))
    transposed = builder.transpose(reshaped)
    probs = builder.softmax(transposed, axis=0)
    graph = builder.build(probs)
    assert graph.node(reshaped).output_type.shape == (6, 4)
    assert graph.node(transposed).output_type.shape == (4, 6)
    restored = Graph.from_dict(graph.to_dict())
    assert restored.to_dict() == graph.to_dict()


def test_modern_ops_reject_invalid_attributes_and_shapes():
    builder = GraphBuilder()
    x = builder.input("x", (2, 3))
    bad_scale = builder.input("bad_scale", (2,))
    with pytest.raises(GraphValidationError, match="reshape"):
        builder.reshape(x, (5,))
    with pytest.raises(GraphValidationError, match="at most one -1"):
        builder.reshape(x, (-1, -1))
    with pytest.raises(GraphValidationError, match="infer -1"):
        builder.reshape(x, (4, -1))
    with pytest.raises(GraphValidationError, match="target shape"):
        Graph((builder.node(x), Node("r", Op.RESHAPE, (x,), {}, TensorType((2, 3)))), ("r",))
    with pytest.raises(GraphValidationError, match="permutation"):
        builder.transpose(x, (0, 0))
    with pytest.raises(GraphValidationError, match="length 2"):
        builder.transpose(x, (0,))
    with pytest.raises(GraphValidationError, match="softmax axis"):
        builder.softmax(x, axis=3)
    with pytest.raises(GraphValidationError, match="layernorm expects 1 to 3"):
        Graph((builder.node(x), Node("ln", Op.LAYERNORM, (), {}, TensorType((2, 3)))), ("ln",))
    with pytest.raises(GraphValidationError, match="parameter shape"):
        builder.layernorm(x, scale=bad_scale)
    with pytest.raises(GraphValidationError, match="positive real"):
        builder.layernorm(x, eps=0.0)
    with pytest.raises(GraphValidationError, match="requires scale"):
        builder.layernorm(x, bias=bad_scale)
    with pytest.raises(GraphValidationError, match="Unknown builder input"):
        builder.reshape("missing", (1,))
    with pytest.raises(GraphValidationError, match="Unknown builder input"):
        builder.transpose("missing")


def test_attention_ir_validation_and_round_trip():
    builder = GraphBuilder()
    q = builder.input("q", (2, 3, 5, 32))
    k = builder.input("k", (2, 3, 7, 32))
    v = builder.input("v", (2, 3, 7, 32))
    attn = builder.attention(q, k, v, causal=True, scale=0.125, name="attn")
    graph = builder.build(attn)
    assert graph.node(attn).output_type.shape == (2, 3, 5, 32)
    restored = Graph.from_dict(graph.to_dict())
    assert restored.to_dict() == graph.to_dict()

    with pytest.raises(GraphValidationError, match="rank-4"):
        builder.attention(builder.input("bad_rank", (2, 5, 32)), k, v)
    with pytest.raises(GraphValidationError, match="batch/head"):
        builder.attention(q, builder.input("bad_h", (2, 4, 7, 32)), v)
    with pytest.raises(GraphValidationError, match="sequence lengths differ"):
        builder.attention(q, k, builder.input("bad_v_seq", (2, 3, 8, 32)))
    with pytest.raises(GraphValidationError, match="head dimension d"):
        builder.attention(
            q, builder.input("bad_k_d", (2, 3, 7, 64)), builder.input("bad_v_d", (2, 3, 7, 64))
        )
    with pytest.raises(GraphValidationError, match="causal"):
        Node("a", Op.ATTENTION, (q, k, v), {"causal": "yes"}, TensorType((2, 3, 5, 32)))
        infer_output_type(
            Op.ATTENTION,
            (TensorType((2, 3, 5, 32)), TensorType((2, 3, 7, 32)), TensorType((2, 3, 7, 32))),
            {"causal": "yes"},
        )
    with pytest.raises(GraphValidationError, match="scale"):
        builder.attention(q, k, v, scale=-1.0)
    with pytest.raises(GraphValidationError, match="precision"):
        builder.attention(q, k, v, precision="bf16")

    for prec in ("fp32", "tf32", "fp16"):
        node_id = builder.attention(q, k, v, precision=prec)
        g_prec = builder.build(node_id)
        assert Graph.from_dict(g_prec.to_dict()).to_dict() == g_prec.to_dict()

    q16 = builder.input("q16", (1, 2, 5, 32), dtype=DType.FLOAT16)
    k16 = builder.input("k16", (1, 2, 7, 32), dtype=DType.FLOAT16)
    v16 = builder.input("v16", (1, 2, 7, 32), dtype=DType.FLOAT16)
    attn16 = builder.attention(q16, k16, v16, name="attn16")
    assert builder.build(attn16).node(attn16).output_type == TensorType(
        (1, 2, 5, 32), DType.FLOAT16
    )
    with pytest.raises(GraphValidationError, match="float16 attention"):
        builder.attention(q16, k16, v16, precision="fp32")
