"""Shape-aware activation buffer planning using last-use intervals."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from .ir import DType, Graph, Op


@dataclass(frozen=True, slots=True)
class Allocation:
    value_id: str
    buffer_id: int
    birth: int
    death: int
    shape: tuple[int, ...]
    dtype: DType

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize


@dataclass(frozen=True, slots=True)
class MemoryPlan:
    assignments: dict[str, Allocation]
    naive_bytes: int
    planned_bytes: int

    @property
    def saved_bytes(self) -> int:
        return self.naive_bytes - self.planned_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "naive_bytes": self.naive_bytes,
            "planned_bytes": self.planned_bytes,
            "saved_bytes": self.saved_bytes,
            "assignments": {
                name: {
                    "buffer_id": allocation.buffer_id,
                    "birth": allocation.birth,
                    "death": allocation.death,
                    "shape": list(allocation.shape),
                    "dtype": allocation.dtype.value,
                }
                for name, allocation in self.assignments.items()
            },
        }


def plan_memory(graph: Graph) -> MemoryPlan:
    """Assign buffers without overlap; inputs/constants and outputs stay pinned."""

    consumers: dict[str, list[int]] = defaultdict(list)
    for index, node in enumerate(graph.nodes):
        for input_id in node.inputs:
            consumers[input_id].append(index)

    assignments: dict[str, Allocation] = {}
    releases: dict[int, list[Allocation]] = defaultdict(list)
    free: dict[tuple[tuple[int, ...], DType], list[int]] = defaultdict(list)
    buffers: dict[int, tuple[tuple[int, ...], DType]] = {}
    outputs = set(graph.outputs)
    node_count = len(graph.nodes)

    for index, node in enumerate(graph.nodes):
        for expired in releases.pop(index, []):
            free[(expired.shape, expired.dtype)].append(expired.buffer_id)
        if node.op in {Op.INPUT, Op.CONSTANT}:
            continue
        tensor_type = node.output_type
        key = (tensor_type.shape, tensor_type.dtype)
        if free[key]:
            buffer_id = free[key].pop()
        else:
            buffer_id = len(buffers)
            buffers[buffer_id] = key
        last_use = max(consumers[node.id], default=index)
        death = node_count if node.id in outputs else last_use
        allocation = Allocation(
            value_id=node.id,
            buffer_id=buffer_id,
            birth=index,
            death=death,
            shape=tensor_type.shape,
            dtype=tensor_type.dtype,
        )
        assignments[node.id] = allocation
        if death < node_count:
            releases[death + 1].append(allocation)

    naive_bytes = sum(allocation.nbytes for allocation in assignments.values())
    planned_bytes = sum(
        math.prod(shape) * dtype.itemsize for shape, dtype in buffers.values()
    )
    return MemoryPlan(assignments, naive_bytes, planned_bytes)
