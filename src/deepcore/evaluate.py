"""NumPy execution primitives shared by the oracle and planned backend."""

from __future__ import annotations

import math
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


def _copy_into(result: np.ndarray, out: np.ndarray | None) -> np.ndarray:
    if out is None:
        return result
    out[...] = result
    return out


_BINARY_UFUNCS: dict[Op, Any] = {
    Op.ADD: np.add,
    Op.SUB: np.subtract,
    Op.MUL: np.multiply,
    Op.DIV: np.divide,
}

_UNARY_UFUNCS: dict[Op, Any] = {
    Op.EXP: np.exp,
    Op.TANH: np.tanh,
    Op.NEG: np.negative,
    Op.SQRT: np.sqrt,
}


def evaluate_node(
    node: Node,
    values: Mapping[str, np.ndarray],
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Execute one non-input node, optionally writing into a planned buffer."""

    if node.op is Op.FUSED:
        return _evaluate_fused(node, values, out)
    operands = [values[input_id] for input_id in node.inputs]
    if node.op in _BINARY_UFUNCS:
        return _BINARY_UFUNCS[node.op](operands[0], operands[1], out=out)
    if node.op is Op.RELU:
        return np.maximum(operands[0], 0, out=out)
    if node.op in _UNARY_UFUNCS:
        return _UNARY_UFUNCS[node.op](operands[0], out=out)
    if node.op is Op.MATMUL:
        return np.matmul(operands[0], operands[1], out=out)
    if node.op is Op.RESHAPE:
        return _copy_into(np.reshape(operands[0], node.output_type.shape), out)
    if node.op is Op.TRANSPOSE:
        return _copy_into(np.transpose(operands[0], axes=node.attrs.get("axes")), out)
    if node.op is Op.SUM:
        return np.sum(
            operands[0],
            axis=node.attrs.get("axis"),
            keepdims=node.attrs.get("keepdims", False),
            out=out,
        )
    if node.op is Op.SOFTMAX:
        if node.output_type.size == 0:
            return (
                out
                if out is not None
                else np.empty(node.output_type.shape, dtype=operands[0].dtype)
            )
        axis = int(node.attrs.get("axis", -1))
        shifted = operands[0] - np.max(operands[0], axis=axis, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=axis, keepdims=True)
        return _copy_into(probs, out)
    if node.op is Op.LAYERNORM:
        x = operands[0]
        if node.output_type.size == 0:
            return out if out is not None else np.empty(node.output_type.shape, dtype=x.dtype)
        norm_axis = int(node.attrs.get("axis", -1)) % len(x.shape)
        eps = np.asarray(node.attrs.get("eps", 1e-5), dtype=x.dtype)
        mean = np.mean(x, axis=norm_axis, keepdims=True)
        centered = x - mean
        var = np.mean(centered * centered, axis=norm_axis, keepdims=True)
        normalized = centered / np.sqrt(var + eps)
        param_shape = tuple(dim if index == norm_axis else 1 for index, dim in enumerate(x.shape))
        if len(operands) >= 2:
            normalized = normalized * operands[1].reshape(param_shape)
        if len(operands) == 3:
            normalized = normalized + operands[2].reshape(param_shape)
        return _copy_into(normalized, out)
    if node.op is Op.ATTENTION:
        q, k, v = operands
        b, h, sq, d = q.shape
        sk = k.shape[2]
        if b == 0 or h == 0 or sq == 0:
            return out if out is not None else np.empty(node.output_type.shape, dtype=q.dtype)
        if sk == 0:
            zeros = np.zeros(node.output_type.shape, dtype=q.dtype)
            return _copy_into(zeros, out)
        causal = bool(node.attrs.get("causal", False))
        raw_offset = node.attrs.get("causal_offset")
        eff_offset = 0 if raw_offset is None else int(raw_offset)
        scale_attr = node.attrs.get("scale")
        scale_val = (1.0 / math.sqrt(d)) if scale_attr is None else float(scale_attr)
        q64 = q.astype(np.float64)
        k64 = k.astype(np.float64)
        v64 = v.astype(np.float64)
        scores = np.matmul(q64, np.swapaxes(k64, -1, -2)) * scale_val
        if causal:
            q_idx = np.arange(sq, dtype=np.int64)[:, None] + np.int64(eff_offset)
            k_idx = np.arange(sk, dtype=np.int64)[None, :]
            valid_mask = k_idx <= q_idx
            masked = np.where(valid_mask, scores, -np.inf)
        else:
            valid_mask = np.ones((sq, sk), dtype=bool)
            masked = scores
        row_max = np.max(masked, axis=-1, keepdims=True)
        all_masked = ~np.isfinite(row_max) & (row_max < 0.0)
        safe_max = np.where(all_masked, 0.0, row_max)
        shifted = np.where(valid_mask, masked - safe_max, -np.inf)
        exps = np.where(valid_mask, np.exp(shifted), 0.0)
        row_sum = np.sum(exps, axis=-1, keepdims=True)
        probs = np.where(row_sum > 0.0, exps / row_sum, 0.0)
        result = np.matmul(probs, v64).astype(q.dtype)
        return _copy_into(result, out)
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
