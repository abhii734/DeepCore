from __future__ import annotations

import numpy as np
import pytest

from deepcore import DType, GraphBuilder
from deepcore.backends.cuda_codegen import generate_cuda_source, select_matmul_mode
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


def test_codegen_supports_sub_div_sqrt_and_warp_reductions():
    builder = GraphBuilder()
    x = builder.input("x", (2, 8))
    y = builder.input("y", (8,))
    scale = builder.input("scale", (8,))
    bias = builder.input("bias", (8,))
    elem = builder.sqrt(
        builder.div(builder.sub(x, y), builder.constant(np.array(2.0, dtype=np.float32)))
    )
    normed = builder.layernorm(elem, scale=scale, bias=bias)
    probs = builder.softmax(normed, axis=-1)
    total = builder.sum(probs)
    graph = fuse_elementwise(builder.build(total))
    source = generate_cuda_source(graph)
    assert "__shfl_down_sync" in source
    assert "__shared__" in source
    assert "__syncthreads()" in source
    assert "rsqrtf(" in source
    assert "sqrtf(" in source
    assert "v_sub_0" in source or " - " in source
    assert " / " in source


def test_codegen_handles_empty_softmax_layernorm_and_zero_dim_sum():
    builder = GraphBuilder()
    x = builder.input("x", (2, 0, 3), dtype=DType.FLOAT64)
    s = builder.softmax(x, axis=1)
    ln = builder.layernorm(s, axis=1)
    sm = builder.sum(ln, axis=1)
    source = generate_cuda_source(builder.build(sm))
    assert "% 0" not in source
    assert "return;" in source

    b2 = GraphBuilder()
    z = b2.input("z", (2, 0, 3))
    z_sum = b2.sum(z, axis=1)
    z_src = generate_cuda_source(b2.build(z_sum))
    assert "static_cast<float>(0)" in z_src


def test_codegen_emits_naive_and_tiled_gemm_kernels(matmul_graph):
    naive_src = generate_cuda_source(matmul_graph, matmul_mode="naive")
    tiled_src = generate_cuda_source(matmul_graph, matmul_mode="tiled")
    tiled_reg_src = generate_cuda_source(matmul_graph, matmul_mode="tiled_reg")
    assert "for (int kk = 0; kk < k; ++kk)" in naive_src
    assert "__shared__ double tile_a[16][16]" in tiled_src
    assert "__shared__ double tile_b[16][16]" in tiled_src
    assert "__shared__ double tile_a[16][65]" in tiled_reg_src
    assert "__shared__ double tile_b[16][65]" in tiled_reg_src
    assert "double acc[4][4]" in tiled_reg_src
    with pytest.raises(ValueError, match="Unknown matmul_mode"):
        generate_cuda_source(matmul_graph, matmul_mode="bad")


def test_select_matmul_mode_and_auto_codegen():
    # Zero dimensions & K=0 always dispatch to naive in both dtypes.
    for dtype in (DType.FLOAT32, DType.FLOAT64):
        assert select_matmul_mode(0, 64, 64, dtype) == "naive"
        assert select_matmul_mode(64, 64, 0, dtype) == "naive"
        assert select_matmul_mode(512, 0, 512, dtype) == "naive"

    # FP32 min(M, N) boundaries (15/16, 24/25, 32/33) and blk64 boundaries (2/3, 5/6).
    assert select_matmul_mode(15, 256, 256, DType.FLOAT32) == "naive"
    assert select_matmul_mode(256, 256, 15, DType.FLOAT32) == "naive"
    assert select_matmul_mode(16, 256, 384, DType.FLOAT32) == "tiled"  # blk64 = 6, min = 16
    assert select_matmul_mode(24, 256, 384, DType.FLOAT32) == "tiled"  # blk64 = 6, min = 24
    assert select_matmul_mode(25, 256, 320, DType.FLOAT32) == "tiled"  # blk64 = 5 < 6, min <= 32
    assert select_matmul_mode(25, 256, 321, DType.FLOAT32) == "tiled_reg"  # blk64 = 6, min = 25
    assert select_matmul_mode(32, 256, 256, DType.FLOAT32) == "tiled"  # blk64 = 4 < 6, min = 32
    assert select_matmul_mode(256, 256, 32, DType.FLOAT32) == "tiled"  # blk64 = 4 < 6, min = 32
    assert select_matmul_mode(33, 256, 256, DType.FLOAT32) == "tiled_reg"  # blk64 = 4, min = 33
    assert select_matmul_mode(513, 64, 33, DType.FLOAT32) == "tiled_reg"

    # FP32 blk64=2 vs blk64=3 boundaries (shallow K now eligible on Stage 1D tiled_reg).
    assert select_matmul_mode(32, 32, 32, DType.FLOAT32) == "tiled"
    assert select_matmul_mode(64, 512, 128, DType.FLOAT32) == "tiled"  # blk64 = 2
    assert select_matmul_mode(64, 512, 129, DType.FLOAT32) == "tiled_reg"  # blk64 = 3
    assert select_matmul_mode(512, 16, 512, DType.FLOAT32) == "tiled_reg"  # blk64 = 64, k = 16
    assert select_matmul_mode(64, 17, 64, DType.FLOAT32) == "tiled"  # blk64 = 1
    assert select_matmul_mode(128, 128, 128, DType.FLOAT32) == "tiled_reg"  # blk64 = 4
    assert select_matmul_mode(255, 127, 65, DType.FLOAT32) == "tiled_reg"  # blk64 = 8
    assert select_matmul_mode(512, 512, 512, DType.FLOAT32) == "tiled_reg"

    # FP64 boundaries: K=16/17, min(M,N)=15/16/32/33, blk64=63/64, K=511/512.
    assert select_matmul_mode(512, 16, 512, DType.FLOAT64) == "naive"
    assert select_matmul_mode(64, 17, 64, DType.FLOAT64) == "tiled"
    assert select_matmul_mode(15, 256, 256, DType.FLOAT64) == "naive"
    assert select_matmul_mode(16, 256, 256, DType.FLOAT64) == "tiled"
    assert select_matmul_mode(32, 512, 4096, DType.FLOAT64) == "tiled"  # blk64 = 64, min = 32
    assert select_matmul_mode(33, 512, 4096, DType.FLOAT64) == "tiled_reg"  # blk64 = 64, min = 33
    assert select_matmul_mode(448, 512, 576, DType.FLOAT64) == "tiled"  # blk64 = 63
    assert select_matmul_mode(512, 511, 512, DType.FLOAT64) == "tiled"  # blk64 = 64, k < 512
    assert select_matmul_mode(512, 512, 512, DType.FLOAT64) == "tiled_reg"
    assert select_matmul_mode(255, 127, 65, DType.FLOAT64) == "tiled"

    from deepcore.backends.cuda_codegen import matmul_launch_dims

    builder_small = GraphBuilder()
    a_sm = builder_small.input("a", (256, 256), dtype=DType.FLOAT32)
    b_sm = builder_small.input("b", (256, 256), dtype=DType.FLOAT32)
    g_sm = builder_small.build(builder_small.matmul(a_sm, b_sm, name="c"))
    src_sm = generate_cuda_source(g_sm, matmul_mode="auto")
    assert "__align__(16) __shared__ float tile_a[2][16][68]" in src_sm
    assert "__align__(16) __shared__ float tile_b[2][16][68]" in src_sm
    assert "float acc[4][4]" in src_sm
    assert "make_float4" in src_sm
    assert matmul_launch_dims(g_sm, g_sm.node("c"), "auto") == ((4, 4), (16, 16))

    builder = GraphBuilder()
    a = builder.input("a", (512, 512), dtype=DType.FLOAT32)
    b = builder.input("b", (512, 512), dtype=DType.FLOAT32)
    g_lg = builder.build(builder.matmul(a, b, name="c"))
    auto_src = generate_cuda_source(g_lg, matmul_mode="auto")
    assert "__align__(16) __shared__ float tile_a[2][16][132]" in auto_src
    assert "__align__(16) __shared__ float tile_b[2][16][68]" in auto_src
    assert "float acc[8][8]" in auto_src
    assert "make_float4" in auto_src
    assert matmul_launch_dims(g_lg, g_lg.node("c"), "auto") == ((8, 4), (8, 16))


def test_codegen_emits_fused_attention_and_rejects_unsupported():
    from deepcore.backends.cuda_codegen import attention_launch_params

    for d, expected_thr, expected_gx in ((32, 128, 3), (64, 256, 2), (128, 256, 3)):
        builder = GraphBuilder()
        q = builder.input("q", (2, 3, 65, d))
        k = builder.input("k", (2, 3, 71, d))
        v = builder.input("v", (2, 3, 71, d))
        g = builder.build(builder.attention(q, k, v, causal=True, name="attn"))
        src = generate_cuda_source(g)
        assert "__shfl_xor_sync" in src
        assert "float4" in src
        assert "deepcore_attn" in src
        grid, block, bh, sq, sk, _scale_bits = attention_launch_params(g, g.node("attn"))
        assert (grid, block, bh, sq, sk) == ((expected_gx, 6), (expected_thr, 1), 6, 65, 71)

    b_bad = GraphBuilder()
    with pytest.raises(ValueError, match="d in \\{32, 64, 128\\}"):
        generate_cuda_source(
            b_bad.build(
                b_bad.attention(
                    b_bad.input("q", (1, 1, 8, 48)),
                    b_bad.input("k", (1, 1, 8, 48)),
                    b_bad.input("v", (1, 1, 8, 48)),
                )
            )
        )


def test_codegen_emits_tensor_core_attention_modes():
    from deepcore.backends.cuda_codegen import attention_launch_params

    for d in (32, 64, 128):
        for prec, ptx_inst in (
            ("tf32", "m16n8k8.row.col.f32.tf32"),
            ("fp16", "m16n8k16.row.col.f32.f16"),
        ):
            builder = GraphBuilder()
            q = builder.input("q", (2, 3, 65, d))
            k = builder.input("k", (2, 3, 71, d))
            v = builder.input("v", (2, 3, 71, d))
            g = builder.build(builder.attention(q, k, v, causal=True, precision=prec, name="attn"))
            src = generate_cuda_source(g)
            assert ptx_inst in src
            assert "deepcore_attn" in src
            grid, block, bh, sq, sk, _scale_bits = attention_launch_params(g, g.node("attn"))
            assert (grid, block, bh, sq, sk) == ((2, 6), (128, 1), 6, 65, 71)

    b16 = GraphBuilder()
    q16 = b16.input("q", (1, 2, 131, 128), dtype=DType.FLOAT16)
    k16 = b16.input("k", (1, 2, 97, 128), dtype=DType.FLOAT16)
    v16 = b16.input("v", (1, 2, 97, 128), dtype=DType.FLOAT16)
    g16 = b16.build(b16.attention(q16, k16, v16, name="attn"))
    src16 = generate_cuda_source(g16)
    assert "const unsigned short* Q" in src16
    assert "unsigned short* O" in src16
    assert "m16n8k16.row.col.f32.f16" in src16
