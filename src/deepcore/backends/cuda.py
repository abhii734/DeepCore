"""Optional CuPy/NVRTC execution backend for generated CUDA kernels."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

import numpy as np

from ..ir import Graph, Op
from ..memory import MemoryPlan, plan_memory
from .cuda_codegen import cuda_kernel_name, generate_cuda_source


def _load_cupy() -> Any:
    try:
        cupy = importlib.import_module("cupy")
    except ImportError as error:
        raise RuntimeError(
            "The CUDA backend requires CuPy. Install the CuPy package matching your CUDA "
            "driver (for example: uv sync --extra gpu)."
        ) from error
    try:
        device_count = cupy.cuda.runtime.getDeviceCount()
    except Exception as error:
        raise RuntimeError(f"CUDA driver/runtime is unavailable: {error}") from error
    if device_count == 0:
        raise RuntimeError("No CUDA-capable GPU was detected")
    return cupy


class CudaBackend:
    def __init__(self, graph: Graph) -> None:
        self.cp = _load_cupy()
        self.graph = graph
        self.memory_plan: MemoryPlan = plan_memory(graph)
        self.source = generate_cuda_source(graph)
        self._constants: dict[str, Any] = {}
        self._kernels: dict[str, Any] = {}
        for node in graph.nodes:
            if node.op is Op.CONSTANT:
                host = np.asarray(
                    node.attrs["data"], dtype=np.dtype(node.output_type.dtype.value)
                ).reshape(node.output_type.shape)
                self._constants[node.id] = self.cp.asarray(host)
        if any(node.op is Op.FUSED for node in graph.nodes):
            self._module = self.cp.RawModule(code=self.source, options=("--std=c++11",))
            self._kernels = {
                node.id: self._module.get_function(cuda_kernel_name(node.id))
                for node in graph.nodes
                if node.op is Op.FUSED
            }

    def _normalize_inputs(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        expected = set(self.graph.inputs)
        provided = set(inputs)
        missing = sorted(expected - provided)
        unexpected = sorted(provided - expected)
        if missing:
            raise ValueError(f"Missing graph inputs: {', '.join(missing)}")
        if unexpected:
            raise ValueError(f"Unexpected graph inputs: {', '.join(unexpected)}")
        normalized: dict[str, Any] = {}
        for name in self.graph.inputs:
            tensor_type = self.graph.node(name).output_type
            array = self.cp.asarray(inputs[name])
            if array.shape != tensor_type.shape:
                raise ValueError(
                    f"Input {name!r} has shape {array.shape}; expected {tensor_type.shape}"
                )
            if array.dtype != self.cp.dtype(tensor_type.dtype.value):
                raise ValueError(
                    f"Input {name!r} has dtype {array.dtype}; expected {tensor_type.dtype.value}"
                )
            normalized[name] = array
        return normalized

    def _execute(self, node: Any, values: Mapping[str, Any], out: Any) -> Any:
        cp = self.cp
        if node.op is Op.FUSED:
            size = node.output_type.size
            if size == 0:
                return out
            if size > np.iinfo(np.int32).max:
                raise OverflowError(
                    "Generated CUDA kernels currently require fewer than 2^31 elements"
                )
            block_size = 256
            grid_size = min((size + block_size - 1) // block_size, 65_535)
            arguments = (
                *(values[input_id] for input_id in node.inputs),
                out,
                np.int32(size),
            )
            self._kernels[node.id]((grid_size,), (block_size,), arguments)
            return out
        operands = [values[input_id] for input_id in node.inputs]
        if node.op is Op.ADD:
            return cp.add(operands[0], operands[1], out=out)
        if node.op is Op.MUL:
            return cp.multiply(operands[0], operands[1], out=out)
        if node.op is Op.RELU:
            return cp.maximum(operands[0], 0, out=out)
        if node.op is Op.EXP:
            return cp.exp(operands[0], out=out)
        if node.op is Op.TANH:
            return cp.tanh(operands[0], out=out)
        if node.op is Op.NEG:
            return cp.negative(operands[0], out=out)
        if node.op is Op.MATMUL:
            return cp.matmul(operands[0], operands[1], out=out)
        if node.op is Op.SUM:
            return cp.sum(
                operands[0],
                axis=node.attrs.get("axis"),
                keepdims=node.attrs.get("keepdims", False),
                out=out,
            )
        raise ValueError(f"Unsupported CUDA operation {node.op.value}")

    def run(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        values = self._normalize_inputs(inputs)
        values.update(self._constants)
        buffers: dict[int, Any] = {}
        for node in self.graph.nodes:
            if node.op in {Op.INPUT, Op.CONSTANT}:
                continue
            allocation = self.memory_plan.assignments[node.id]
            buffer_id = allocation.buffer_id
            if buffer_id not in buffers:
                buffers[buffer_id] = self.cp.empty(
                    allocation.shape, dtype=self.cp.dtype(allocation.dtype.value)
                )
            destination = buffers[buffer_id]
            result = self._execute(node, values, destination)
            if result is not destination:
                destination[...] = result
            values[node.id] = destination
        return {output: values[output].copy() for output in self.graph.outputs}

    def synchronize(self) -> None:
        self.cp.cuda.Stream.current.synchronize()
