"""Small Python DSL for constructing validated DeepCore graphs."""

from __future__ import annotations

from typing import Any

import numpy as np

from .ir import DType, Graph, GraphValidationError, Node, Op, TensorType, infer_output_type


class GraphBuilder:
    def __init__(self) -> None:
        self._nodes: list[Node] = []
        self._by_id: dict[str, Node] = {}
        self._name_counts: dict[str, int] = {}

    def node(self, node_id: str) -> Node:
        return self._by_id[node_id]

    def _name(self, op: Op, requested: str | None) -> str:
        if requested is not None:
            return requested
        index = self._name_counts.get(op.value, 0)
        self._name_counts[op.value] = index + 1
        return f"{op.value}_{index}"

    def _insert(
        self,
        op: Op,
        inputs: tuple[str, ...],
        attrs: dict[str, Any] | None,
        name: str | None,
    ) -> str:
        for input_id in inputs:
            if input_id not in self._by_id:
                raise GraphValidationError(f"Unknown builder input {input_id!r}")
        attributes = attrs or {}
        output_type = infer_output_type(
            op,
            tuple(self._by_id[input_id].output_type for input_id in inputs),
            attributes,
        )
        node_id = self._name(op, name)
        node = Node(node_id, op, inputs, attributes, output_type)
        if node_id in self._by_id:
            raise GraphValidationError(f"Duplicate node id {node_id!r}")
        self._nodes.append(node)
        self._by_id[node_id] = node
        return node_id

    def input(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype: DType = DType.FLOAT32,
    ) -> str:
        node = Node(name, Op.INPUT, output_type=TensorType(shape, dtype))
        if name in self._by_id:
            raise GraphValidationError(f"Duplicate node id {name!r}")
        self._nodes.append(node)
        self._by_id[name] = node
        return name

    def constant(
        self,
        value: Any,
        dtype: DType | None = None,
        name: str | None = None,
    ) -> str:
        raw = np.asarray(value)
        if dtype is None:
            dtype = (
                DType(raw.dtype.name)
                if raw.dtype.name in DType._value2member_map_
                else DType.FLOAT32
            )
        array = np.asarray(value, dtype=np.dtype(dtype.value))
        node_id = self._name(Op.CONSTANT, name)
        node = Node(
            node_id,
            Op.CONSTANT,
            attrs={"data": tuple(float(item) for item in array.reshape(-1))},
            output_type=TensorType(array.shape, dtype),
        )
        if node_id in self._by_id:
            raise GraphValidationError(f"Duplicate node id {node_id!r}")
        self._nodes.append(node)
        self._by_id[node_id] = node
        return node_id

    def add(self, left: str, right: str, name: str | None = None) -> str:
        return self._insert(Op.ADD, (left, right), None, name)

    def sub(self, left: str, right: str, name: str | None = None) -> str:
        return self._insert(Op.SUB, (left, right), None, name)

    def mul(self, left: str, right: str, name: str | None = None) -> str:
        return self._insert(Op.MUL, (left, right), None, name)

    def div(self, left: str, right: str, name: str | None = None) -> str:
        return self._insert(Op.DIV, (left, right), None, name)

    def relu(self, value: str, name: str | None = None) -> str:
        return self._insert(Op.RELU, (value,), None, name)

    def exp(self, value: str, name: str | None = None) -> str:
        return self._insert(Op.EXP, (value,), None, name)

    def tanh(self, value: str, name: str | None = None) -> str:
        return self._insert(Op.TANH, (value,), None, name)

    def neg(self, value: str, name: str | None = None) -> str:
        return self._insert(Op.NEG, (value,), None, name)

    def sqrt(self, value: str, name: str | None = None) -> str:
        return self._insert(Op.SQRT, (value,), None, name)

    def matmul(self, left: str, right: str, name: str | None = None) -> str:
        return self._insert(Op.MATMUL, (left, right), None, name)

    def reshape(
        self, value: str, shape: tuple[int, ...] | list[int], name: str | None = None
    ) -> str:
        if value not in self._by_id:
            raise GraphValidationError(f"Unknown builder input {value!r}")
        dims = list(shape)
        if -1 in dims:
            if dims.count(-1) > 1:
                raise GraphValidationError("reshape allows at most one -1 dimension")
            known = 1
            for dim in dims:
                if dim != -1:
                    known *= dim
            total = self._by_id[value].output_type.size
            if known <= 0 or total % known != 0:
                raise GraphValidationError(
                    f"Cannot infer -1 dimension for size {total} and shape {tuple(dims)}"
                )
            dims[dims.index(-1)] = total // known
        return self._insert(Op.RESHAPE, (value,), {"shape": tuple(dims)}, name)

    def transpose(
        self,
        value: str,
        axes: tuple[int, ...] | list[int] | None = None,
        name: str | None = None,
    ) -> str:
        if value not in self._by_id:
            raise GraphValidationError(f"Unknown builder input {value!r}")
        rank = len(self._by_id[value].output_type.shape)
        resolved = tuple(reversed(range(rank))) if axes is None else tuple(axes)
        return self._insert(Op.TRANSPOSE, (value,), {"axes": resolved}, name)

    def sum(
        self,
        value: str,
        axis: int | None = None,
        keepdims: bool = False,
        name: str | None = None,
    ) -> str:
        return self._insert(
            Op.SUM,
            (value,),
            {"axis": axis, "keepdims": keepdims},
            name,
        )

    def softmax(self, value: str, axis: int = -1, name: str | None = None) -> str:
        return self._insert(Op.SOFTMAX, (value,), {"axis": axis}, name)

    def layernorm(
        self,
        value: str,
        scale: str | None = None,
        bias: str | None = None,
        *,
        axis: int = -1,
        eps: float = 1e-5,
        name: str | None = None,
    ) -> str:
        if bias is not None and scale is None:
            raise GraphValidationError("layernorm bias requires scale")
        inputs = tuple(item for item in (value, scale, bias) if item is not None)
        return self._insert(Op.LAYERNORM, inputs, {"axis": axis, "eps": float(eps)}, name)

    def attention(
        self,
        query: str,
        key: str,
        value: str,
        *,
        causal: bool = False,
        causal_offset: int | None = None,
        scale: float | None = None,
        precision: str | None = None,
        name: str | None = None,
    ) -> str:
        attrs: dict[str, Any] = {"causal": causal}
        if causal_offset is not None:
            attrs["causal_offset"] = causal_offset
        if scale is not None:
            attrs["scale"] = float(scale)
        if precision is not None:
            attrs["precision"] = precision
        return self._insert(Op.ATTENTION, (query, key, value), attrs, name)

    def build(self, *outputs: str) -> Graph:
        return Graph(self._nodes, outputs)
