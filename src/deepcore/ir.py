"""Typed tensor intermediate representation and structural validation."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any


class GraphValidationError(ValueError):
    """Raised when a graph violates an IR invariant."""


class DType(StrEnum):
    FLOAT16 = "float16"
    FLOAT32 = "float32"
    FLOAT64 = "float64"

    @property
    def itemsize(self) -> int:
        return {DType.FLOAT16: 2, DType.FLOAT32: 4, DType.FLOAT64: 8}[self]


@dataclass(frozen=True, slots=True)
class TensorType:
    shape: tuple[int, ...]
    dtype: DType = DType.FLOAT32

    def __post_init__(self) -> None:
        dimensions = tuple(self.shape)
        normalized: list[int] = []
        for dimension in dimensions:
            if isinstance(dimension, bool) or not isinstance(dimension, Integral):
                raise TypeError(f"Tensor dimensions must be integers, got {dimension!r}")
            if dimension < 0:
                raise ValueError(f"Tensor dimensions cannot be negative: {dimension}")
            normalized.append(int(dimension))
        object.__setattr__(self, "shape", tuple(normalized))
        object.__setattr__(self, "dtype", DType(self.dtype))

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.size * self.dtype.itemsize


class Op(StrEnum):
    INPUT = "input"
    CONSTANT = "constant"
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    DIV = "div"
    RELU = "relu"
    EXP = "exp"
    TANH = "tanh"
    NEG = "neg"
    SQRT = "sqrt"
    MATMUL = "matmul"
    RESHAPE = "reshape"
    TRANSPOSE = "transpose"
    SUM = "sum"
    SOFTMAX = "softmax"
    LAYERNORM = "layernorm"
    ATTENTION = "attention"
    FUSED = "fused"


ELEMENTWISE_OPS = frozenset(
    {Op.ADD, Op.SUB, Op.MUL, Op.DIV, Op.RELU, Op.EXP, Op.TANH, Op.NEG, Op.SQRT}
)
_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True, slots=True)
class Node:
    id: str
    op: Op
    inputs: tuple[str, ...] = ()
    attrs: Mapping[str, Any] = field(default_factory=dict)
    output_type: TensorType = field(default_factory=lambda: TensorType(()))

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not _NAME_PATTERN.fullmatch(self.id):
            raise GraphValidationError(
                f"Node id {self.id!r} must be a valid alphanumeric identifier"
            )
        object.__setattr__(self, "op", Op(self.op))
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "attrs", MappingProxyType(dict(self.attrs)))


def broadcast_shape(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, ...]:
    """Return NumPy-compatible static broadcast dimensions."""

    result: list[int] = []
    for index in range(1, max(len(left), len(right)) + 1):
        left_dim = left[-index] if index <= len(left) else 1
        right_dim = right[-index] if index <= len(right) else 1
        if left_dim == right_dim or left_dim == 1:
            result.append(right_dim)
        elif right_dim == 1:
            result.append(left_dim)
        else:
            raise GraphValidationError(f"Shapes {left} and {right} cannot broadcast together")
    return tuple(reversed(result))


def _require_arity(op: Op, input_types: tuple[TensorType, ...], arity: int) -> None:
    if len(input_types) != arity:
        raise GraphValidationError(f"{op.value} expects {arity} inputs, got {len(input_types)}")


def _require_same_dtype(op: Op, input_types: tuple[TensorType, ...]) -> DType:
    dtype = input_types[0].dtype
    if any(input_type.dtype is not dtype for input_type in input_types[1:]):
        raise GraphValidationError(f"{op.value} requires all inputs to have the same dtype")
    return dtype


def _validate_axis(op: Op, axis: Any, rank: int) -> int:
    if isinstance(axis, bool) or not isinstance(axis, Integral):
        raise GraphValidationError(f"{op.value} axis must be an integer")
    if rank == 0 or not -rank <= axis < rank:
        raise GraphValidationError(f"{op.value} axis {axis} is invalid for rank {rank}")
    return int(axis) % rank


def _infer_reshape(input_type: TensorType, attributes: Mapping[str, Any]) -> TensorType:
    shape = attributes.get("shape")
    if not isinstance(shape, (tuple, list)):
        raise GraphValidationError("reshape requires a target shape tuple")
    target = TensorType(tuple(shape), input_type.dtype)
    if target.size != input_type.size:
        raise GraphValidationError(
            f"reshape cannot convert shape {input_type.shape} to {target.shape}"
        )
    return target


def _infer_transpose(input_type: TensorType, attributes: Mapping[str, Any]) -> TensorType:
    rank = len(input_type.shape)
    axes = attributes.get("axes")
    if axes is None:
        perm = tuple(reversed(range(rank)))
    else:
        if not isinstance(axes, (tuple, list)) or len(axes) != rank:
            raise GraphValidationError(f"transpose axes must have length {rank}")
        perm = tuple(_validate_axis(Op.TRANSPOSE, axis, rank) for axis in axes)
        if len(set(perm)) != rank:
            raise GraphValidationError(f"transpose axes {axes!r} must be a permutation")
    return TensorType(tuple(input_type.shape[axis] for axis in perm), input_type.dtype)


def _infer_layernorm(
    input_types: tuple[TensorType, ...], attributes: Mapping[str, Any]
) -> TensorType:
    if not 1 <= len(input_types) <= 3:
        raise GraphValidationError(f"layernorm expects 1 to 3 inputs, got {len(input_types)}")
    _require_same_dtype(Op.LAYERNORM, input_types)
    x_type = input_types[0]
    norm_axis = _validate_axis(Op.LAYERNORM, attributes.get("axis", -1), len(x_type.shape))
    norm_dim = x_type.shape[norm_axis]
    for param_type in input_types[1:]:
        if param_type.shape != (norm_dim,):
            raise GraphValidationError(
                f"layernorm parameter shape {param_type.shape} must match ({norm_dim},)"
            )
    eps = attributes.get("eps", 1e-5)
    if isinstance(eps, bool) or not isinstance(eps, Real) or float(eps) <= 0:
        raise GraphValidationError("layernorm eps must be a positive real number")
    return x_type


def _infer_attention(
    input_types: tuple[TensorType, ...], attributes: Mapping[str, Any]
) -> TensorType:
    _require_arity(Op.ATTENTION, input_types, 3)
    _require_same_dtype(Op.ATTENTION, input_types)
    q_type, k_type, v_type = input_types
    if len(q_type.shape) != 4 or len(k_type.shape) != 4 or len(v_type.shape) != 4:
        raise GraphValidationError(
            "attention requires rank-4 Q, K, V tensors of shape (B, H, S, d)"
        )
    b, h, sq, d = q_type.shape
    if k_type.shape[:2] != (b, h) or v_type.shape[:2] != (b, h):
        raise GraphValidationError(
            f"attention batch/head dimensions must match Q={q_type.shape}, K={k_type.shape}, V={v_type.shape}"
        )
    if k_type.shape[2] != v_type.shape[2]:
        raise GraphValidationError(
            f"attention K and V sequence lengths differ: {k_type.shape} and {v_type.shape}"
        )
    if d <= 0 or k_type.shape[3] != d or v_type.shape[3] != d:
        raise GraphValidationError(
            f"attention head dimension d must be positive and identical across Q, K, V: got {q_type.shape}, {k_type.shape}, {v_type.shape}"
        )
    causal = attributes.get("causal", False)
    if not isinstance(causal, bool):
        raise GraphValidationError("attention causal attribute must be a boolean")
    causal_offset = attributes.get("causal_offset")
    if causal_offset is not None:
        if isinstance(causal_offset, bool) or not isinstance(causal_offset, int):
            raise GraphValidationError("attention causal_offset must be an integer or None")
        if causal_offset < 0:
            raise GraphValidationError("attention causal_offset must be non-negative")
        int32_max = 2_147_483_647
        if causal_offset > int32_max:
            raise GraphValidationError("attention causal_offset exceeds int32 maximum (2147483647)")
        if sq > 0 and causal_offset > int32_max - (sq - 1):
            raise GraphValidationError(
                f"attention q_idx + causal_offset overflows int32 for sq={sq}, "
                f"causal_offset={causal_offset}"
            )
    scale = attributes.get("scale")
    if scale is not None and (
        isinstance(scale, bool)
        or not isinstance(scale, Real)
        or not math.isfinite(float(scale))
        or float(scale) <= 0.0
    ):
        raise GraphValidationError("attention scale must be a finite positive real number")
    default_precision = "fp16" if q_type.dtype is DType.FLOAT16 else "fp32"
    precision = attributes.get("precision", default_precision)
    if not isinstance(precision, str) or precision not in {"fp32", "tf32", "fp16"}:
        raise GraphValidationError("attention precision must be 'fp32', 'tf32', or 'fp16'")
    if q_type.dtype is DType.FLOAT16 and precision != "fp16":
        raise GraphValidationError("float16 attention requires precision='fp16'")
    return TensorType((b, h, sq, d), q_type.dtype)


def infer_output_type(
    op: Op,
    input_types: tuple[TensorType, ...],
    attrs: Mapping[str, Any] | None = None,
) -> TensorType:
    """Infer one primitive operation's type without executing it."""

    op = Op(op)
    attributes = attrs or {}
    if op in {Op.ADD, Op.SUB, Op.MUL, Op.DIV}:
        _require_arity(op, input_types, 2)
        dtype = _require_same_dtype(op, input_types)
        shape = broadcast_shape(input_types[0].shape, input_types[1].shape)
        return TensorType(shape, dtype)
    if op in {Op.RELU, Op.EXP, Op.TANH, Op.NEG, Op.SQRT}:
        _require_arity(op, input_types, 1)
        return input_types[0]
    if op is Op.MATMUL:
        _require_arity(op, input_types, 2)
        dtype = _require_same_dtype(op, input_types)
        left, right = input_types
        if len(left.shape) != 2 or len(right.shape) != 2:
            raise GraphValidationError("matmul currently requires two rank-2 tensors")
        if left.shape[1] != right.shape[0]:
            raise GraphValidationError(
                f"matmul inner dimensions differ: {left.shape} and {right.shape}"
            )
        return TensorType((left.shape[0], right.shape[1]), dtype)
    if op is Op.RESHAPE:
        _require_arity(op, input_types, 1)
        return _infer_reshape(input_types[0], attributes)
    if op is Op.TRANSPOSE:
        _require_arity(op, input_types, 1)
        return _infer_transpose(input_types[0], attributes)
    if op is Op.SUM:
        _require_arity(op, input_types, 1)
        input_type = input_types[0]
        axis = attributes.get("axis")
        keepdims = attributes.get("keepdims", False)
        if not isinstance(keepdims, bool):
            raise GraphValidationError("sum keepdims must be a boolean")
        rank = len(input_type.shape)
        if axis is None:
            shape = (1,) * rank if keepdims else ()
        else:
            normalized_axis = _validate_axis(Op.SUM, axis, rank)
            shape = tuple(
                1 if keepdims and index == normalized_axis else dimension
                for index, dimension in enumerate(input_type.shape)
                if keepdims or index != normalized_axis
            )
        return TensorType(shape, input_type.dtype)
    if op is Op.SOFTMAX:
        _require_arity(op, input_types, 1)
        _validate_axis(Op.SOFTMAX, attributes.get("axis", -1), len(input_types[0].shape))
        return input_types[0]
    if op is Op.LAYERNORM:
        return _infer_layernorm(input_types, attributes)
    if op is Op.ATTENTION:
        return _infer_attention(input_types, attributes)
    raise GraphValidationError(f"{op.value} has no standalone type-inference rule")


def _validate_fused_node(node: Node, known_types: dict[str, TensorType]) -> None:
    operations = node.attrs.get("operations")
    if not isinstance(operations, tuple) or len(operations) < 2:
        raise GraphValidationError("A fused node must contain at least two primitive operations")
    if len(set(node.inputs)) != len(node.inputs):
        raise GraphValidationError("Fused node external inputs must be deduplicated")
    local_types = dict(known_types)
    nested_ids: set[str] = set()
    external_inputs: list[str] = []
    for nested in operations:
        if not isinstance(nested, Node) or nested.op not in ELEMENTWISE_OPS:
            raise GraphValidationError("Fused regions may contain only primitive elementwise ops")
        if nested.id in nested_ids or nested.id in known_types:
            raise GraphValidationError(f"Duplicate nested node id {nested.id!r}")
        nested_ids.add(nested.id)
        for input_id in nested.inputs:
            if input_id not in local_types:
                raise GraphValidationError(
                    f"Fused node {node.id!r} references unknown input {input_id!r}"
                )
            if input_id not in nested_ids and input_id not in external_inputs:
                external_inputs.append(input_id)
        inferred = infer_output_type(
            nested.op,
            tuple(local_types[input_id] for input_id in nested.inputs),
            nested.attrs,
        )
        if inferred != nested.output_type:
            raise GraphValidationError(
                f"Nested node {nested.id!r} has an incorrect declared output type"
            )
        local_types[nested.id] = nested.output_type
    if set(external_inputs) != set(node.inputs):
        raise GraphValidationError(
            f"Fused node {node.id!r} inputs do not match its nested operations"
        )
    if operations[-1].id != node.id or operations[-1].output_type != node.output_type:
        raise GraphValidationError(
            "A fused node's identity and type must match its final operation"
        )


class Graph:
    """A topologically ordered SSA tensor graph."""

    __slots__ = ("_by_id", "_nodes", "_outputs")

    def __init__(self, nodes: Iterable[Node], outputs: Iterable[str]) -> None:
        self._nodes = tuple(nodes)
        self._outputs = tuple(outputs)
        self._by_id: dict[str, Node] = {}
        self._validate()

    def _validate(self) -> None:
        if not self._outputs:
            raise GraphValidationError("A graph must expose at least one output")
        if len(set(self._outputs)) != len(self._outputs):
            raise GraphValidationError("Graph output names must be unique")
        known_types: dict[str, TensorType] = {}
        for node in self._nodes:
            if node.id in self._by_id:
                raise GraphValidationError(f"Duplicate node id {node.id!r}")
            self._by_id[node.id] = node
            for input_id in node.inputs:
                if input_id not in known_types:
                    raise GraphValidationError(
                        f"Node {node.id!r} uses unknown input {input_id!r} before definition"
                    )
            if node.op in {Op.INPUT, Op.CONSTANT}:
                if node.inputs:
                    raise GraphValidationError(f"{node.op.value} nodes cannot have inputs")
                inferred = node.output_type
                if node.op is Op.CONSTANT:
                    data = node.attrs.get("data")
                    if not isinstance(data, (tuple, list)) or len(data) != node.output_type.size:
                        raise GraphValidationError(
                            f"Constant {node.id!r} data does not match its shape"
                        )
                    if any(isinstance(item, bool) or not isinstance(item, Real) for item in data):
                        raise GraphValidationError(
                            f"Constant {node.id!r} data must contain only real numbers"
                        )
            elif node.op is Op.FUSED:
                _validate_fused_node(node, known_types)
                inferred = node.output_type
            else:
                inferred = infer_output_type(
                    node.op,
                    tuple(known_types[input_id] for input_id in node.inputs),
                    node.attrs,
                )
            if inferred != node.output_type:
                raise GraphValidationError(
                    f"Node {node.id!r} has declared output type {node.output_type}, "
                    f"but inference produced {inferred}"
                )
            known_types[node.id] = node.output_type
        for output in self._outputs:
            if output not in self._by_id:
                raise GraphValidationError(f"Unknown graph output {output!r}")

    @property
    def nodes(self) -> tuple[Node, ...]:
        return self._nodes

    @property
    def outputs(self) -> tuple[str, ...]:
        return self._outputs

    @property
    def inputs(self) -> tuple[str, ...]:
        return tuple(node.id for node in self._nodes if node.op is Op.INPUT)

    def node(self, node_id: str) -> Node:
        return self._by_id[node_id]

    def __len__(self) -> int:
        return len(self._nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": 1,
            "nodes": [_node_to_dict(node) for node in self._nodes],
            "outputs": list(self._outputs),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Graph:
        if payload.get("format_version") != 1:
            raise GraphValidationError("Unsupported graph format version")
        return cls(
            (_node_from_dict(node) for node in payload["nodes"]),
            tuple(payload["outputs"]),
        )


def _json_attribute(value: Any) -> Any:
    if isinstance(value, Node):
        return _node_to_dict(value)
    if isinstance(value, Mapping):
        return {key: _json_attribute(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_attribute(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    return value


def _node_to_dict(node: Node) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": node.id,
        "op": node.op.value,
        "inputs": list(node.inputs),
        "output_type": {
            "shape": list(node.output_type.shape),
            "dtype": node.output_type.dtype.value,
        },
    }
    if node.attrs:
        payload["attrs"] = _json_attribute(node.attrs)
    return payload


def _node_from_dict(payload: Mapping[str, Any]) -> Node:
    attrs = dict(payload.get("attrs", {}))
    if "data" in attrs:
        attrs["data"] = tuple(attrs["data"])
    if "shape" in attrs:
        attrs["shape"] = tuple(attrs["shape"])
    if "axes" in attrs and attrs["axes"] is not None:
        attrs["axes"] = tuple(attrs["axes"])
    if "operations" in attrs:
        attrs["operations"] = tuple(_node_from_dict(operation) for operation in attrs["operations"])
    output_type = payload["output_type"]
    return Node(
        id=payload["id"],
        op=Op(payload["op"]),
        inputs=tuple(payload.get("inputs", ())),
        attrs=attrs,
        output_type=TensorType(tuple(output_type["shape"]), DType(output_type["dtype"])),
    )
