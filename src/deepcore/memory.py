"""Shape-aware activation buffer planning using last-use intervals."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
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


DEFAULT_WORKSPACE_ALIGNMENT_BYTES = 256
MAX_WORKSPACE_BYTES = 2_147_483_647
INT32_MAX_ELEMENTS = 2_147_483_647


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


@dataclass(frozen=True, slots=True)
class WorkspaceAllocation:
    """Explicit non-overlapping scratch workspace metadata attached to a MemoryPlan."""

    owner_node_id: str
    name: str
    dtype: DType
    num_elements: int
    alignment_bytes: int
    raw_bytes: int
    aligned_bytes: int
    offset_po_bytes: int
    offset_pm_bytes: int
    offset_pl_bytes: int
    birth: int
    death: int
    non_overlapping_with_io: bool = True
    buffer_id: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner_node_id": self.owner_node_id,
            "name": self.name,
            "dtype": self.dtype.value,
            "num_elements": self.num_elements,
            "alignment_bytes": self.alignment_bytes,
            "raw_bytes": self.raw_bytes,
            "aligned_bytes": self.aligned_bytes,
            "offset_po_bytes": self.offset_po_bytes,
            "offset_pm_bytes": self.offset_pm_bytes,
            "offset_pl_bytes": self.offset_pl_bytes,
            "birth": self.birth,
            "death": self.death,
            "non_overlapping_with_io": self.non_overlapping_with_io,
            "buffer_id": self.buffer_id,
        }


def plan_splitk_decode_workspace(
    owner_node_id: str,
    bh: int,
    num_splits: int,
    head_dim: int,
    *,
    alignment_bytes: int = DEFAULT_WORKSPACE_ALIGNMENT_BYTES,
    max_bytes: int = MAX_WORKSPACE_BYTES,
    birth: int = 0,
    death: int = 0,
    buffer_id: int | None = None,
) -> WorkspaceAllocation:
    """Compute overflow-safe aligned FP32 partial-state workspace metadata for split-K decode.

    Stores ``partial_o [bh, num_splits, head_dim]``, ``partial_m [bh, num_splits]``, and
    ``partial_l [bh, num_splits]`` in FP32 even when public I/O is FP16 so the merge stays
    in FP32. Minimum raw storage is ``4 * bh * num_splits * (head_dim + 2)`` bytes.
    """

    if isinstance(bh, bool) or not isinstance(bh, int) or bh < 0:
        raise ValueError(f"bh must be a non-negative integer, got {bh!r}")
    if isinstance(num_splits, bool) or not isinstance(num_splits, int) or num_splits < 1:
        raise ValueError(f"num_splits must be a positive integer, got {num_splits!r}")
    if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0:
        raise ValueError(f"head_dim must be a positive integer, got {head_dim!r}")
    if (
        isinstance(alignment_bytes, bool)
        or not isinstance(alignment_bytes, int)
        or alignment_bytes < 4
        or (alignment_bytes & (alignment_bytes - 1)) != 0
    ):
        raise ValueError(f"alignment_bytes must be a power of two >= 4, got {alignment_bytes!r}")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError(f"max_bytes must be a positive integer, got {max_bytes!r}")

    if bh == 0 or num_splits == 1:
        return WorkspaceAllocation(
            owner_node_id=owner_node_id,
            name="splitk_partial_state",
            dtype=DType.FLOAT32,
            num_elements=0,
            alignment_bytes=alignment_bytes,
            raw_bytes=0,
            aligned_bytes=0,
            offset_po_bytes=0,
            offset_pm_bytes=0,
            offset_pl_bytes=0,
            birth=birth,
            death=death,
            non_overlapping_with_io=True,
            buffer_id=-1,
        )

    itemsize = DType.FLOAT32.itemsize
    pm_elems = bh * num_splits
    po_elems = pm_elems * head_dim
    total_elems = po_elems + 2 * pm_elems
    if (
        pm_elems > INT32_MAX_ELEMENTS
        or po_elems > INT32_MAX_ELEMENTS
        or total_elems > INT32_MAX_ELEMENTS
    ):
        raise OverflowError(
            f"split-K workspace element count ({total_elems}) exceeds int32 limit ({INT32_MAX_ELEMENTS})"
        )

    po_bytes = po_elems * itemsize
    pm_bytes = pm_elems * itemsize
    pl_bytes = pm_elems * itemsize
    raw_bytes = itemsize * pm_elems * (head_dim + 2)

    offset_po = 0
    offset_pm = _align_up(po_bytes, alignment_bytes)
    offset_pl = offset_pm + _align_up(pm_bytes, alignment_bytes)
    aligned_bytes = offset_pl + _align_up(pl_bytes, alignment_bytes)
    if aligned_bytes > max_bytes:
        raise OverflowError(
            f"split-K workspace size ({aligned_bytes} B) exceeds max_bytes ({max_bytes} B)"
        )

    return WorkspaceAllocation(
        owner_node_id=owner_node_id,
        name="splitk_partial_state",
        dtype=DType.FLOAT32,
        num_elements=total_elems,
        alignment_bytes=alignment_bytes,
        raw_bytes=raw_bytes,
        aligned_bytes=aligned_bytes,
        offset_po_bytes=offset_po,
        offset_pm_bytes=offset_pm,
        offset_pl_bytes=offset_pl,
        birth=birth,
        death=death,
        non_overlapping_with_io=True,
        buffer_id=0 if buffer_id is None else buffer_id,
    )


@dataclass(frozen=True, slots=True)
class MemoryPlan:
    assignments: dict[str, Allocation]
    naive_bytes: int
    planned_bytes: int
    workspaces: tuple[WorkspaceAllocation, ...] = ()

    @property
    def saved_bytes(self) -> int:
        return self.naive_bytes - self.planned_bytes

    def workspace_buffer_sizes(self) -> dict[int, int]:
        """Return peak aligned byte size per reusable workspace buffer_id (> 0 B only)."""

        peak: dict[int, int] = {}
        for ws in self.workspaces:
            if ws.aligned_bytes > 0 and ws.buffer_id >= 0:
                peak[ws.buffer_id] = max(peak.get(ws.buffer_id, 0), ws.aligned_bytes)
        return dict(sorted(peak.items()))

    def workspace_buffer_alignments(self) -> dict[int, int]:
        """Return maximum required byte alignment per reusable workspace buffer_id (> 0 B only)."""

        align: dict[int, int] = {}
        for ws in self.workspaces:
            if ws.aligned_bytes > 0 and ws.buffer_id >= 0:
                align[ws.buffer_id] = max(align.get(ws.buffer_id, 0), ws.alignment_bytes)
        return dict(sorted(align.items()))

    @property
    def workspace_bytes(self) -> int:
        return sum(self.workspace_buffer_sizes().values())

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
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
        if self.workspaces:
            payload["workspace_bytes"] = self.workspace_bytes
            payload["workspaces"] = [ws.to_dict() for ws in self.workspaces]
        return payload


def plan_memory(
    graph: Graph,
    *,
    node_workspaces: Mapping[str, WorkspaceAllocation] | None = None,
) -> MemoryPlan:
    """Assign buffers without overlap; inputs/constants and outputs stay pinned.

    When ``node_workspaces`` is supplied (e.g. experimental split-K decode scratch state),
    each workspace receives lifetime ``birth = death = node_index`` and is assigned a
    dedicated reusable workspace ``buffer_id`` strictly disjoint from activation buffers so
    sequential split-K operations share a single persistent allocation without aliasing any
    live tensor.
    """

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
    workspaces: list[WorkspaceAllocation] = []
    node_ids = {node.id for node in graph.nodes}
    if node_workspaces:
        unknown = sorted(set(node_workspaces) - node_ids)
        if unknown:
            raise ValueError(f"Unknown workspace owner node(s): {', '.join(unknown)}")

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
        if node_workspaces and node.id in node_workspaces:
            raw_ws = node_workspaces[node.id]
            if raw_ws.owner_node_id != node.id:
                raise ValueError(
                    f"Workspace owner mismatch for node {node.id!r}: got {raw_ws.owner_node_id!r}"
                )
            if not raw_ws.non_overlapping_with_io:
                raise ValueError(f"Workspace for node {node.id!r} must not overlap I/O tensors")
            ws_buf_id = 0 if raw_ws.aligned_bytes > 0 else -1
            # Each op runs strictly sequentially, so birth=death=index lets all split-K ops
            # reuse buffer_id=0 safely at peak aligned size without aliasing any live tensor.
            workspaces.append(
                replace(
                    raw_ws,
                    birth=index,
                    death=index,
                    buffer_id=ws_buf_id,
                    non_overlapping_with_io=True,
                )
            )
        if death < node_count:
            releases[death + 1].append(allocation)

    naive_bytes = sum(allocation.nbytes for allocation in assignments.values())
    planned_bytes = sum(math.prod(shape) * dtype.itemsize for shape, dtype in buffers.values())
    return MemoryPlan(assignments, naive_bytes, planned_bytes, tuple(workspaces))
