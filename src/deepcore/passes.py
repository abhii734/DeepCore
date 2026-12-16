"""Semantics-preserving graph optimization passes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .evaluate import evaluate_node
from .ir import ELEMENTWISE_OPS, Graph, Node, Op


def eliminate_dead_code(graph: Graph) -> Graph:
    required: set[str] = set()
    pending = list(graph.outputs)
    while pending:
        node_id = pending.pop()
        if node_id in required:
            continue
        required.add(node_id)
        pending.extend(graph.node(node_id).inputs)
    return Graph((node for node in graph.nodes if node.id in required), graph.outputs)


def fold_constants(graph: Graph, max_elements: int = 65_536) -> Graph:
    """Fold bounded constant subgraphs while preserving node identities."""

    if max_elements < 0:
        raise ValueError("max_elements cannot be negative")
    nodes: list[Node] = []
    values: dict[str, np.ndarray] = {}
    constant_ids: set[str] = set()
    for node in graph.nodes:
        if node.op is Op.CONSTANT:
            array = np.asarray(
                node.attrs["data"], dtype=np.dtype(node.output_type.dtype.value)
            ).reshape(node.output_type.shape)
            values[node.id] = array
            constant_ids.add(node.id)
            nodes.append(node)
            continue
        if node.op is Op.INPUT:
            nodes.append(node)
            continue
        can_fold = (
            node.op is not Op.FUSED
            and bool(node.inputs)
            and all(input_id in constant_ids for input_id in node.inputs)
            and node.output_type.size <= max_elements
        )
        if not can_fold:
            nodes.append(node)
            continue
        result = evaluate_node(node, values)
        folded = Node(
            node.id,
            Op.CONSTANT,
            attrs={"data": tuple(float(item) for item in result.reshape(-1))},
            output_type=node.output_type,
        )
        values[node.id] = result
        constant_ids.add(node.id)
        nodes.append(folded)
    return Graph(nodes, graph.outputs)


def _canonical_attrs(attrs: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    items: list[tuple[str, Any]] = []
    for key in sorted(attrs):
        value = attrs[key]
        if isinstance(value, tuple):
            items.append((key, tuple(value)))
        else:
            items.append((key, value))
    return tuple(items)


def eliminate_common_subexpressions(graph: Graph) -> Graph:
    """Deduplicate pure non-output subexpressions while preserving semantics."""

    outputs = set(graph.outputs)
    aliases: dict[str, str] = {}
    seen: dict[tuple[Any, ...], str] = {}
    nodes: list[Node] = []

    for node in graph.nodes:
        remapped_inputs = tuple(aliases.get(input_id, input_id) for input_id in node.inputs)
        if node.op in {Op.INPUT, Op.CONSTANT, Op.FUSED}:
            nodes.append(
                Node(node.id, node.op, remapped_inputs, node.attrs, node.output_type)
                if remapped_inputs != node.inputs
                else node
            )
            continue
        key = (node.op, remapped_inputs, _canonical_attrs(node.attrs), node.output_type)
        if key in seen:
            if node.id in outputs:
                nodes.append(
                    Node(node.id, node.op, remapped_inputs, node.attrs, node.output_type)
                    if remapped_inputs != node.inputs
                    else node
                )
            else:
                aliases[node.id] = seen[key]
            continue
        seen[key] = node.id
        nodes.append(
            Node(node.id, node.op, remapped_inputs, node.attrs, node.output_type)
            if remapped_inputs != node.inputs
            else node
        )
    return Graph(nodes, graph.outputs)


def fuse_elementwise(graph: Graph) -> Graph:
    """Fuse only private elementwise edges; shared/visible values stay materialized."""

    consumers: dict[str, int] = dict.fromkeys((node.id for node in graph.nodes), 0)
    for node in graph.nodes:
        for input_id in node.inputs:
            consumers[input_id] += 1
    outputs = set(graph.outputs)
    parents = {node.id: node.id for node in graph.nodes if node.op in ELEMENTWISE_OPS}

    def find(node_id: str) -> str:
        while parents[node_id] != node_id:
            parents[node_id] = parents[parents[node_id]]
            node_id = parents[node_id]
        return node_id

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    for node in graph.nodes:
        if node.op not in ELEMENTWISE_OPS:
            continue
        for input_id in node.inputs:
            producer = graph.node(input_id)
            if (
                producer.op in ELEMENTWISE_OPS
                and consumers[input_id] == 1
                and input_id not in outputs
            ):
                union(input_id, node.id)

    groups: dict[str, list[Node]] = {}
    for node in graph.nodes:
        if node.id not in parents:
            continue
        root = find(node.id)
        groups.setdefault(root, []).append(node)

    replacements: dict[str, Node] = {}
    fused_members: set[str] = set()
    for members in groups.values():
        if len(members) < 2:
            continue
        member_ids = {node.id for node in members}
        external_inputs: list[str] = []
        for member in members:
            for input_id in member.inputs:
                if input_id not in member_ids and input_id not in external_inputs:
                    external_inputs.append(input_id)
        sink = members[-1]
        replacements[sink.id] = Node(
            sink.id,
            Op.FUSED,
            tuple(external_inputs),
            {"operations": tuple(members)},
            sink.output_type,
        )
        fused_members.update(member_ids)

    transformed: list[Node] = []
    for node in graph.nodes:
        if node.id in replacements:
            transformed.append(replacements[node.id])
        elif node.id not in fused_members:
            transformed.append(node)
    return Graph(transformed, graph.outputs)


def optimize_graph(graph: Graph) -> Graph:
    """Run the stable, idempotent inference optimization pipeline."""

    live = eliminate_dead_code(graph)
    folded = fold_constants(live)
    cse = eliminate_common_subexpressions(folded)
    live_folded = eliminate_dead_code(cse)
    return fuse_elementwise(live_folded)
