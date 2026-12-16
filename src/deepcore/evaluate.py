"""NumPy execution primitives shared by the oracle and planned backend."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .ir import Graph, Node, Op


def constant_array(node: Node) -> np.ndarray:
    return np.asarray(node.attrs["data"], dtype=np.dtype(node.output_type.dtype.value)).reshape(
        node.output_type.shape
    )


def normalize_numpy_inputs(graph: Graph, inputs: Mapping[str, Any]) -> dict[str, np.ndarray]:
    expected = set(graph.inputs)
    provided = set(inputs)
    missing = sorted(expected - provided)
    unexpected = sorted(provided - expected)
    if missing:
        raise ValueError(f"Missing graph inputs: {', '.join(missing)}")
    if unexpected:
        raise ValueError(f"Unexpected graph inputs: {', '.join(unexpected)}")
    normalized: dict[str, np.ndarray] = {}
    for name in graph.inputs:
        tensor_type = graph.node(name).output_type
        array = np.asarray(inputs[name])
        if array.shape != tensor_type.shape:
            raise ValueError(
                f"Input {name!r} has shape {array.shape}; expected {tensor_type.shape}"
            )
        if array.dtype != np.dtype(tensor_type.dtype.value):
            raise ValueError(
                f"Input {name!r} has dtype {array.dtype}; expected {tensor_type.dtype.value}"
            )
        normalized[name] = array
    return normalized


def evaluate_node(
    node: Node,
    values: Mapping[str, np.ndarray],
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Execute one non-input node, optionally writing into a planned buffer."""

    if node.op is Op.FUSED:
        return _evaluate_fused(node, values, out)
    operands = [values[input_id] for input_id in node.inputs]
    if node.op is Op.ADD:
        return np.add(operands[0], operands[1], out=out)
    if node.op is Op.MUL:
        return np.multiply(operands[0], operands[1], out=out)
    if node.op is Op.RELU:
        return np.maximum(operands[0], 0, out=out)
    if node.op is Op.EXP:
        return np.exp(operands[0], out=out)
    if node.op is Op.TANH:
        return np.tanh(operands[0], out=out)
    if node.op is Op.NEG:
        return np.negative(operands[0], out=out)
    if node.op is Op.MATMUL:
        return np.matmul(operands[0], operands[1], out=out)
    if node.op is Op.SUM:
        return np.sum(
            operands[0],
            axis=node.attrs.get("axis"),
            keepdims=node.attrs.get("keepdims", False),
            out=out,
        )
    raise ValueError(f"{node.op.value} is evaluated directly and has no execution rule")


def _evaluate_fused(
    node: Node,
    values: Mapping[str, np.ndarray],
    out: np.ndarray | None,
) -> np.ndarray:
    local = {input_id: values[input_id] for input_id in node.inputs}
    operations: tuple[Node, ...] = node.attrs["operations"]
    for index, operation in enumerate(operations):
        destination = out if index == len(operations) - 1 else None
        local[operation.id] = evaluate_node(operation, local, destination)
    return local[node.id]


def evaluate_graph(graph: Graph, inputs: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Unplanned NumPy evaluation used as the differential-testing oracle."""

    values = normalize_numpy_inputs(graph, inputs)
    for node in graph.nodes:
        if node.op is Op.CONSTANT:
            values[node.id] = constant_array(node)
        elif node.op is not Op.INPUT:
            values[node.id] = evaluate_node(node, values)
    return {output: values[output].copy() for output in graph.outputs}
