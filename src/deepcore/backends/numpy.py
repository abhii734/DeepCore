"""Planned NumPy backend used on CPU and as a GPU differential oracle."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..evaluate import constant_array, evaluate_node, normalize_numpy_inputs
from ..ir import Graph, Op
from ..memory import MemoryPlan, plan_memory


class NumPyBackend:
    def __init__(self, graph: Graph) -> None:
        self.graph = graph
        self.memory_plan: MemoryPlan = plan_memory(graph)
        self._constants: dict[str, np.ndarray] = {}
        for node in graph.nodes:
            if node.op is Op.CONSTANT:
                array = constant_array(node)
                array.setflags(write=False)
                self._constants[node.id] = array

    def run(self, inputs: Mapping[str, Any]) -> dict[str, np.ndarray]:
        values = normalize_numpy_inputs(self.graph, inputs)
        values.update(self._constants)
        buffers: dict[int, np.ndarray] = {}
        for node in self.graph.nodes:
            if node.op in {Op.INPUT, Op.CONSTANT}:
                continue
            allocation = self.memory_plan.assignments[node.id]
            buffer_id = allocation.buffer_id
            if buffer_id not in buffers:
                buffers[buffer_id] = np.empty(
                    allocation.shape, dtype=np.dtype(allocation.dtype.value)
                )
            destination = buffers[buffer_id]
            result = evaluate_node(node, values, out=destination)
            if result is not destination:
                destination[...] = result
            values[node.id] = destination
        return {output: values[output].copy() for output in self.graph.outputs}
