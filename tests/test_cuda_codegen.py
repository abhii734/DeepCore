from __future__ import annotations

import pytest

from deepcore import DType, GraphBuilder
from deepcore.backends.cuda_codegen import generate_cuda_source
from deepcore.passes import fuse_elementwise


def test_codegen_emits_grid_stride_kernel(elementwise_graph):
    graph = fuse_elementwise(elementwise_graph)
    source = generate_cuda_source(graph)
    assert 'extern "C" __global__ void' in source
    assert "for (int i =" in source
    assert "gridDim.x * blockDim.x" in source
    assert "const float*" in source
    assert "isnan" in source  # fmaxf alone would incorrectly erase NaNs.


def test_codegen_is_deterministic(elementwise_graph):
    graph = fuse_elementwise(elementwise_graph)
    assert generate_cuda_source(graph) == generate_cuda_source(graph)


def test_codegen_handles_broadcast_and_scalar_inputs(broadcast_graph):
    source = generate_cuda_source(fuse_elementwise(broadcast_graph))
    assert "offset" in source
    assert "%" in source
    assert "out[i]" in source


def test_codegen_without_fused_ops_returns_explanatory_comment(elementwise_graph):
    assert "No fused kernels" in generate_cuda_source(elementwise_graph)


def test_codegen_rejects_float16_with_clear_error():
    builder = GraphBuilder()
    x = builder.input("x", (4,), dtype=DType.FLOAT16)
    graph = fuse_elementwise(builder.build(builder.tanh(builder.relu(x))))
    with pytest.raises(NotImplementedError, match="float32 and float64"):
        generate_cuda_source(graph)
