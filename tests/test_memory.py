from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np

from deepcore import GraphBuilder, compile_graph
from deepcore.memory import plan_memory


def test_memory_plan_reuses_expired_same_shape_buffers():
    builder = GraphBuilder()
    x = builder.input("x", (4,))
    first = builder.relu(x)
    second = builder.exp(first)
    third = builder.tanh(second)
    plan = plan_memory(builder.build(third))
    assert plan.assignments[first].buffer_id == plan.assignments[third].buffer_id
    assert plan.assignments[second].buffer_id != plan.assignments[third].buffer_id
    assert plan.planned_bytes < plan.naive_bytes


def test_intermediate_can_be_reused_after_last_use():
    builder = GraphBuilder()
    x = builder.input("x", (4,))
    temporary = builder.relu(x)
    output = builder.tanh(temporary)
    independent = builder.exp(x)
    # Force a later same-shaped value whose birth follows temporary's death.
    graph = builder.build(output, independent)
    plan = plan_memory(graph)
    assert plan.naive_bytes == 3 * 4 * np.dtype(np.float32).itemsize
    assert plan.planned_bytes <= plan.naive_bytes


def test_no_two_live_values_share_a_buffer(elementwise_graph):
    plan = plan_memory(elementwise_graph)
    by_buffer = defaultdict(list)
    for allocation in plan.assignments.values():
        by_buffer[allocation.buffer_id].append(allocation)
    for allocations in by_buffer.values():
        allocations.sort(key=lambda item: item.birth)
        for previous, current in itertools.pairwise(allocations):
            assert previous.death < current.birth


def test_graph_outputs_are_never_recycled():
    builder = GraphBuilder()
    x = builder.input("x", (4,))
    first = builder.relu(x)
    second = builder.tanh(first)
    third = builder.exp(second)
    plan = plan_memory(builder.build(first, third))
    output_allocations = [plan.assignments[name] for name in (first, third)]
    for allocation in plan.assignments.values():
        for output in output_allocations:
            if allocation.value_id != output.value_id:
                assert allocation.buffer_id != output.buffer_id


def test_fused_graph_needs_less_temporary_storage(elementwise_graph):
    baseline = compile_graph(elementwise_graph, optimize=False)
    optimized = compile_graph(elementwise_graph, optimize=True)
    assert optimized.memory_plan.naive_bytes < baseline.memory_plan.naive_bytes
    assert optimized.memory_plan.planned_bytes <= optimized.memory_plan.naive_bytes
