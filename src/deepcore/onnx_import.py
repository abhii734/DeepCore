"""Import static-shape ONNX inference models into DeepCore IR."""

from __future__ import annotations

import importlib
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from .builder import GraphBuilder
from .ir import DType, Graph, GraphValidationError

_VALID_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_NON_ID_CHAR = re.compile(r"[^A-Za-z0-9_]")


def _load_onnx() -> tuple[Any, Any]:
    try:
        onnx = importlib.import_module("onnx")
        numpy_helper = importlib.import_module("onnx.numpy_helper")
    except ImportError as error:
        raise RuntimeError(
            "The ONNX importer requires onnx. Install it with: uv sync --extra onnx."
        ) from error
    return onnx, numpy_helper


class _NameRegistry:
    """Map arbitrary ONNX tensor names to unique C-compatible DeepCore identifiers."""

    def __init__(self) -> None:
        self._used: set[str] = set()

    def reserve(self, raw_name: str) -> str:
        candidate = raw_name if _VALID_ID.fullmatch(raw_name) else _NON_ID_CHAR.sub("_", raw_name)
        if not candidate or candidate[0].isdigit():
            candidate = f"v_{candidate}"
        unique = candidate
        suffix = 1
        while unique in self._used:
            unique = f"{candidate}_{suffix}"
            suffix += 1
        self._used.add(unique)
        return unique


def _onnx_dtype(elem_type: int, tensor_proto_cls: Any) -> DType:
    mapping = {
        tensor_proto_cls.FLOAT: DType.FLOAT32,
        tensor_proto_cls.DOUBLE: DType.FLOAT64,
        tensor_proto_cls.FLOAT16: DType.FLOAT16,
    }
    if elem_type not in mapping:
        raise NotImplementedError(f"Unsupported ONNX tensor element type {elem_type}")
    return mapping[elem_type]


def _static_shape(value_info: Any) -> tuple[int, ...]:
    if not value_info.type.HasField("tensor_type"):
        raise GraphValidationError(f"ONNX value {value_info.name!r} is not a tensor")
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        raise GraphValidationError(f"ONNX tensor {value_info.name!r} is missing a static shape")
    dims: list[int] = []
    for dim in tensor_type.shape.dim:
        if dim.dim_param or not dim.HasField("dim_value"):
            raise GraphValidationError(
                f"Dynamic dimension in ONNX input {value_info.name!r} is unsupported"
            )
        dims.append(int(dim.dim_value))
    return tuple(dims)


def _node_attr(node: Any, name: str, numpy_helper: Any, default: Any = None) -> Any:
    for attr in node.attribute:
        if attr.name != name:
            continue
        if attr.type == 2:  # INT
            return int(attr.i)
        if attr.type == 1:  # FLOAT
            return float(attr.f)
        if attr.type == 7:  # INTS
            return tuple(int(item) for item in attr.ints)
        if attr.type == 4:  # TENSOR
            return numpy_helper.to_array(attr.t)
    return default


def import_onnx(source: str | os.PathLike[str] | Any) -> Graph:
    """Convert a static-shape ONNX ModelProto or .onnx file into a DeepCore Graph."""

    onnx, numpy_helper = _load_onnx()
    model = onnx.load(str(Path(source))) if isinstance(source, (str, os.PathLike)) else source
    onnx_graph = model.graph
    if not onnx_graph.output:
        raise GraphValidationError("ONNX model has no outputs")

    builder = GraphBuilder()
    registry = _NameRegistry()
    env: dict[str, str] = {}
    const_arrays: dict[str, np.ndarray] = {}

    initializer_names = {init.name for init in onnx_graph.initializer}
    float_dtypes = {
        onnx.TensorProto.FLOAT: DType.FLOAT32,
        onnx.TensorProto.DOUBLE: DType.FLOAT64,
        onnx.TensorProto.FLOAT16: DType.FLOAT16,
    }
    for init in onnx_graph.initializer:
        array = np.asarray(numpy_helper.to_array(init))
        const_arrays[init.name] = array
        if init.data_type in float_dtypes:
            node_id = builder.constant(
                array, dtype=float_dtypes[init.data_type], name=registry.reserve(init.name)
            )
            env[init.name] = node_id

    for value_info in onnx_graph.input:
        if value_info.name in initializer_names:
            continue
        shape = _static_shape(value_info)
        dtype = _onnx_dtype(value_info.type.tensor_type.elem_type, onnx.TensorProto)
        env[value_info.name] = builder.input(registry.reserve(value_info.name), shape, dtype=dtype)

    def resolve(name: str) -> str:
        if name in env:
            return env[name]
        if name in const_arrays:
            raise NotImplementedError(
                f"Integer/non-float constant {name!r} is only supported as shape/axes metadata"
            )
        raise GraphValidationError(f"ONNX node references unknown value {name!r}")

    binary_builders = {
        "Add": builder.add,
        "Sub": builder.sub,
        "Mul": builder.mul,
        "Div": builder.div,
    }
    unary_builders = {
        "Relu": builder.relu,
        "Exp": builder.exp,
        "Tanh": builder.tanh,
        "Neg": builder.neg,
        "Sqrt": builder.sqrt,
    }

    for node in onnx_graph.node:
        if len(node.output) != 1:
            raise NotImplementedError(
                f"ONNX node {node.op_type!r} with {len(node.output)} outputs is unsupported"
            )
        out_name = node.output[0]
        if node.op_type == "Identity":
            env[out_name] = resolve(node.input[0])
            continue
        out_id = registry.reserve(out_name)
        if node.op_type == "Constant":
            array = _node_attr(node, "value", numpy_helper)
            if array is None:
                raise NotImplementedError("Only tensor-valued ONNX Constant nodes are supported")
            arr = np.asarray(array)
            const_arrays[out_name] = arr
            if arr.dtype.name in DType._value2member_map_:
                env[out_name] = builder.constant(arr, name=out_id)
        elif node.op_type in binary_builders:
            env[out_name] = binary_builders[node.op_type](
                resolve(node.input[0]), resolve(node.input[1]), name=out_id
            )
        elif node.op_type in unary_builders:
            env[out_name] = unary_builders[node.op_type](resolve(node.input[0]), name=out_id)
        elif node.op_type == "MatMul":
            env[out_name] = builder.matmul(
                resolve(node.input[0]), resolve(node.input[1]), name=out_id
            )
        elif node.op_type == "Gemm":
            left = resolve(node.input[0])
            right = resolve(node.input[1])
            if _node_attr(node, "transA", numpy_helper, 0):
                left = builder.transpose(left)
            if _node_attr(node, "transB", numpy_helper, 0):
                right = builder.transpose(right)
            alpha = float(_node_attr(node, "alpha", numpy_helper, 1.0))
            beta = float(_node_attr(node, "beta", numpy_helper, 1.0))
            has_bias = len(node.input) >= 3 and bool(node.input[2])
            dtype = builder.node(left).output_type.dtype
            product = builder.matmul(
                left,
                right,
                name=out_id if alpha == 1.0 and not has_bias else None,
            )
            if alpha != 1.0:
                scale = builder.constant(np.array(alpha, dtype=np.dtype(dtype.value)), dtype=dtype)
                product = builder.mul(product, scale, name=out_id if not has_bias else None)
            if has_bias:
                bias = resolve(node.input[2])
                if beta != 1.0:
                    bias_scale = builder.constant(
                        np.array(beta, dtype=np.dtype(dtype.value)), dtype=dtype
                    )
                    bias = builder.mul(bias, bias_scale)
                product = builder.add(product, bias, name=out_id)
            env[out_name] = product
        elif node.op_type == "Reshape":
            shape_input = node.input[1]
            if shape_input not in const_arrays:
                raise GraphValidationError("ONNX Reshape requires a constant target shape")
            target_shape = tuple(int(dim) for dim in const_arrays[shape_input].reshape(-1))
            env[out_name] = builder.reshape(resolve(node.input[0]), target_shape, name=out_id)
        elif node.op_type == "Transpose":
            perm = _node_attr(node, "perm", numpy_helper, None)
            env[out_name] = builder.transpose(resolve(node.input[0]), axes=perm, name=out_id)
        elif node.op_type == "ReduceSum":
            keepdims = bool(_node_attr(node, "keepdims", numpy_helper, 1))
            axes = _node_attr(node, "axes", numpy_helper, None)
            if axes is None and len(node.input) >= 2 and node.input[1]:
                if node.input[1] not in const_arrays:
                    raise GraphValidationError("ONNX ReduceSum requires constant axes")
                axes = tuple(int(dim) for dim in const_arrays[node.input[1]].reshape(-1))
            if axes is None or len(axes) == 0:
                if axes is not None and _node_attr(node, "noop_with_empty_axes", numpy_helper, 0):
                    env[out_name] = resolve(node.input[0])
                else:
                    env[out_name] = builder.sum(
                        resolve(node.input[0]), axis=None, keepdims=keepdims, name=out_id
                    )
            elif len(axes) == 1:
                env[out_name] = builder.sum(
                    resolve(node.input[0]), axis=int(axes[0]), keepdims=keepdims, name=out_id
                )
            else:
                raise NotImplementedError(
                    "ReduceSum currently supports full or single-axis reduction"
                )
        elif node.op_type == "Softmax":
            axis = int(_node_attr(node, "axis", numpy_helper, -1))
            env[out_name] = builder.softmax(resolve(node.input[0]), axis=axis, name=out_id)
        elif node.op_type == "LayerNormalization":
            axis = int(_node_attr(node, "axis", numpy_helper, -1))
            eps = float(_node_attr(node, "epsilon", numpy_helper, 1e-5))
            scale = resolve(node.input[1]) if len(node.input) >= 2 and node.input[1] else None
            bias = resolve(node.input[2]) if len(node.input) >= 3 and node.input[2] else None
            env[out_name] = builder.layernorm(
                resolve(node.input[0]), scale=scale, bias=bias, axis=axis, eps=eps, name=out_id
            )
        else:
            raise NotImplementedError(f"Unsupported ONNX op {node.op_type!r}")

    return builder.build(*(resolve(output.name) for output in onnx_graph.output))
