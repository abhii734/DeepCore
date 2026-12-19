"""Deterministic CUDA C++ generation for fused elementwise and reduction kernels."""

from __future__ import annotations

import math
from collections.abc import Mapping

from ..ir import DType, Graph, GraphValidationError, Node, Op, TensorType
from .attention_registry import (
    AttentionDispatchResult,
    AttentionKernelConfig,
    DecodeSplitKPlan,
    DeviceProfile,
    dispatch_attention,
    get_production_attention_config,
)


def cuda_kernel_name(node_id: str) -> str:
    return f"deepcore_{node_id}"


def _cuda_type(dtype: DType) -> str:
    if dtype is DType.FLOAT32:
        return "float"
    if dtype is DType.FLOAT64:
        return "double"
    raise NotImplementedError("CUDA code generation currently supports float32 and float64")


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    for index in range(len(shape) - 2, -1, -1):
        strides[index] = strides[index + 1] * shape[index + 1]
    return tuple(strides)


def _validate_broadcast(input_type: TensorType, output_shape: tuple[int, ...]) -> None:
    input_shape = input_type.shape
    if len(input_shape) > len(output_shape):
        raise GraphValidationError(
            f"Cannot broadcast fused input {input_shape} to output {output_shape}"
        )
    padding = len(output_shape) - len(input_shape)
    for index, input_dim in enumerate(input_shape):
        output_dim = output_shape[padding + index]
        if input_dim not in {1, output_dim}:
            raise GraphValidationError(
                f"Cannot broadcast fused input {input_shape} to output {output_shape}"
            )


def _emit_external_input(
    node: Node,
    input_id: str,
    input_index: int,
    graph: Graph,
) -> list[str]:
    input_type = graph.node(input_id).output_type
    output_shape = node.output_type.shape
    _validate_broadcast(input_type, output_shape)
    strides = _contiguous_strides(input_type.shape)
    padding = len(output_shape) - len(input_type.shape)
    lines = [
        f"int offset_{input_index} = 0;",
        f"int remaining_{input_index} = i;",
    ]
    for output_axis in range(len(output_shape) - 1, -1, -1):
        coordinate = f"coordinate_{input_index}_{output_axis}"
        output_dim = max(output_shape[output_axis], 1)  # Empty kernels are never launched.
        lines.append(f"int {coordinate} = remaining_{input_index} % {output_dim};")
        lines.append(f"remaining_{input_index} /= {output_dim};")
        input_axis = output_axis - padding
        if input_axis >= 0 and input_type.shape[input_axis] != 1:
            lines.append(f"offset_{input_index} += {coordinate} * {strides[input_axis]};")
    cuda_type = _cuda_type(input_type.dtype)
    lines.append(f"const {cuda_type} v_{input_id} = input_{input_index}[offset_{input_index}];")
    return lines


_BINARY_EXPRESSIONS: dict[Op, str] = {
    Op.ADD: "+",
    Op.SUB: "-",
    Op.MUL: "*",
    Op.DIV: "/",
}


def _operation_expression(operation: Node, operands: list[str], dtype: DType) -> str:
    suffix = "f" if dtype is DType.FLOAT32 else ""
    if operation.op in _BINARY_EXPRESSIONS:
        operator = _BINARY_EXPRESSIONS[operation.op]
        return f"{operands[0]} {operator} {operands[1]}"
    if operation.op is Op.RELU:
        value = operands[0]
        return f"isnan({value}) ? {value} : fmax{suffix}({value}, 0.0{suffix})"
    if operation.op is Op.EXP:
        return f"exp{suffix}({operands[0]})"
    if operation.op is Op.TANH:
        return f"tanh{suffix}({operands[0]})"
    if operation.op is Op.NEG:
        return f"-{operands[0]}"
    if operation.op is Op.SQRT:
        return f"sqrt{suffix}({operands[0]})"
    raise GraphValidationError(f"Unsupported fused CUDA operation {operation.op.value}")


def _emit_reduction_helpers() -> list[str]:
    return [
        "template <typename T>",
        "__device__ __forceinline__ T _nan_max(T a, T b) {",
        "  return isnan(a) ? a : (isnan(b) ? b : (a > b ? a : b));",
        "}",
        "",
        "template <typename T>",
        "__device__ __forceinline__ T _warp_reduce_sum(T val) {",
        "  for (int offset = 16; offset > 0; offset >>= 1) {",
        "    val += __shfl_down_sync(0xffffffffu, val, offset);",
        "  }",
        "  return val;",
        "}",
        "",
        "template <typename T>",
        "__device__ __forceinline__ T _warp_reduce_max(T val) {",
        "  for (int offset = 16; offset > 0; offset >>= 1) {",
        "    val = _nan_max(val, __shfl_down_sync(0xffffffffu, val, offset));",
        "  }",
        "  return val;",
        "}",
        "",
        "template <typename T>",
        "__device__ __forceinline__ T _block_reduce_sum(T val) {",
        "  __shared__ T shared[32];",
        "  const int lane = threadIdx.x & 31;",
        "  const int warp_id = threadIdx.x >> 5;",
        "  const int num_warps = (blockDim.x + 31) >> 5;",
        "  val = _warp_reduce_sum(val);",
        "  if (lane == 0) {",
        "    shared[warp_id] = val;",
        "  }",
        "  __syncthreads();",
        "  if (warp_id == 0) {",
        "    T warp_val = (lane < num_warps) ? shared[lane] : static_cast<T>(0);",
        "    warp_val = _warp_reduce_sum(warp_val);",
        "    if (lane == 0) {",
        "      shared[0] = warp_val;",
        "    }",
        "  }",
        "  __syncthreads();",
        "  return shared[0];",
        "}",
        "",
        "template <typename T>",
        "__device__ __forceinline__ T _block_reduce_max(T val) {",
        "  __shared__ T shared[32];",
        "  const int lane = threadIdx.x & 31;",
        "  const int warp_id = threadIdx.x >> 5;",
        "  const int num_warps = (blockDim.x + 31) >> 5;",
        "  val = _warp_reduce_max(val);",
        "  if (lane == 0) {",
        "    shared[warp_id] = val;",
        "  }",
        "  __syncthreads();",
        "  if (warp_id == 0) {",
        "    T warp_val = (lane < num_warps) ? shared[lane] : shared[0];",
        "    warp_val = _warp_reduce_max(warp_val);",
        "    if (lane == 0) {",
        "      shared[0] = warp_val;",
        "    }",
        "  }",
        "  __syncthreads();",
        "  return shared[0];",
        "}",
        "",
    ]


def _emit_fused_kernel(graph: Graph, node: Node) -> list[str]:
    cuda_type = _cuda_type(node.output_type.dtype)
    parameters = [
        f"const {_cuda_type(graph.node(input_id).output_type.dtype)}* input_{index}"
        for index, input_id in enumerate(node.inputs)
    ]
    parameters.extend([f"{cuda_type}* out", "int n"])
    lines = [
        f'extern "C" __global__ void {cuda_kernel_name(node.id)}(',
        "    " + ", ".join(parameters) + ") {",
        "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; "
        "i += gridDim.x * blockDim.x) {",
    ]
    for index, input_id in enumerate(node.inputs):
        lines.extend(f"    {line}" for line in _emit_external_input(node, input_id, index, graph))
    operations: tuple[Node, ...] = node.attrs["operations"]
    for operation in operations:
        operands = [f"v_{input_id}" for input_id in operation.inputs]
        expression = _operation_expression(operation, operands, node.output_type.dtype)
        lines.append(f"    const {cuda_type} v_{operation.id} = {expression};")
    lines.extend([f"    out[i] = v_{node.id};", "  }", "}", ""])
    return lines


def _emit_softmax_kernel(graph: Graph, node: Node) -> list[str]:
    input_type = graph.node(node.inputs[0]).output_type
    cuda_type = _cuda_type(input_type.dtype)
    suffix = "f" if input_type.dtype is DType.FLOAT32 else ""
    norm_axis = int(node.attrs.get("axis", -1)) % len(input_type.shape)
    axis_dim = input_type.shape[norm_axis]
    inner = math.prod(input_type.shape[norm_axis + 1 :])
    lines = [
        f'extern "C" __global__ void {cuda_kernel_name(node.id)}(',
        f"    const {cuda_type}* input_0, {cuda_type}* out, int num_slices) {{",
    ]
    if axis_dim == 0 or input_type.size == 0:
        lines.extend(["  return;", "}", ""])
        return lines
    lines.extend(
        [
            "  for (int slice = blockIdx.x; slice < num_slices; slice += gridDim.x) {",
            f"    const int outer_idx = slice / {inner};",
            f"    const int inner_idx = slice % {inner};",
            f"    const int base = outer_idx * {axis_dim * inner} + inner_idx;",
            f"    {cuda_type} local_max = input_0[base];",
            f"    for (int k = threadIdx.x; k < {axis_dim}; k += blockDim.x) {{",
            f"      local_max = _nan_max(local_max, input_0[base + k * {inner}]);",
            "    }",
            "    const " + cuda_type + " row_max = _block_reduce_max(local_max);",
            f"    {cuda_type} local_sum = static_cast<{cuda_type}>(0);",
            f"    for (int k = threadIdx.x; k < {axis_dim}; k += blockDim.x) {{",
            f"      local_sum += exp{suffix}(input_0[base + k * {inner}] - row_max);",
            "    }",
            "    const " + cuda_type + " row_sum = _block_reduce_sum(local_sum);",
            f"    for (int k = threadIdx.x; k < {axis_dim}; k += blockDim.x) {{",
            f"      out[base + k * {inner}] = exp{suffix}(input_0[base + k * {inner}] - row_max) / row_sum;",
            "    }",
            "  }",
            "}",
            "",
        ]
    )
    return lines


def _emit_layernorm_kernel(graph: Graph, node: Node) -> list[str]:
    x_type = graph.node(node.inputs[0]).output_type
    cuda_type = _cuda_type(x_type.dtype)
    suffix = "f" if x_type.dtype is DType.FLOAT32 else ""
    norm_axis = int(node.attrs.get("axis", -1)) % len(x_type.shape)
    axis_dim = x_type.shape[norm_axis]
    inner = math.prod(x_type.shape[norm_axis + 1 :])
    eps = float(node.attrs.get("eps", 1e-5))
    parameters = [f"const {cuda_type}* input_0"]
    if len(node.inputs) >= 2:
        parameters.append(f"const {cuda_type}* scale")
    if len(node.inputs) == 3:
        parameters.append(f"const {cuda_type}* bias")
    parameters.extend([f"{cuda_type}* out", "int num_slices"])
    lines = [
        f'extern "C" __global__ void {cuda_kernel_name(node.id)}(',
        "    " + ", ".join(parameters) + ") {",
    ]
    if axis_dim == 0 or x_type.size == 0:
        lines.extend(["  return;", "}", ""])
        return lines
    value_expr = f"(input_0[base + k * {inner}] - mean) * inv_std"
    if len(node.inputs) >= 2:
        value_expr = f"({value_expr}) * scale[k]"
    if len(node.inputs) == 3:
        value_expr = f"({value_expr}) + bias[k]"
    lines.extend(
        [
            "  for (int slice = blockIdx.x; slice < num_slices; slice += gridDim.x) {",
            f"    const int outer_idx = slice / {inner};",
            f"    const int inner_idx = slice % {inner};",
            f"    const int base = outer_idx * {axis_dim * inner} + inner_idx;",
            f"    {cuda_type} local_sum = static_cast<{cuda_type}>(0);",
            f"    for (int k = threadIdx.x; k < {axis_dim}; k += blockDim.x) {{",
            f"      local_sum += input_0[base + k * {inner}];",
            "    }",
            f"    const {cuda_type} mean = _block_reduce_sum(local_sum) / static_cast<{cuda_type}>({axis_dim});",
            f"    {cuda_type} local_var = static_cast<{cuda_type}>(0);",
            f"    for (int k = threadIdx.x; k < {axis_dim}; k += blockDim.x) {{",
            f"      const {cuda_type} diff = input_0[base + k * {inner}] - mean;",
            "      local_var += diff * diff;",
            "    }",
            f"    const {cuda_type} var = _block_reduce_sum(local_var) / static_cast<{cuda_type}>({axis_dim});",
            f"    const {cuda_type} inv_std = rsqrt{suffix}(var + static_cast<{cuda_type}>({eps!r}));",
            f"    for (int k = threadIdx.x; k < {axis_dim}; k += blockDim.x) {{",
            f"      out[base + k * {inner}] = {value_expr};",
            "    }",
            "  }",
            "}",
            "",
        ]
    )
    return lines


def _emit_sum_kernel(graph: Graph, node: Node) -> list[str]:
    input_type = graph.node(node.inputs[0]).output_type
    cuda_type = _cuda_type(input_type.dtype)
    axis = node.attrs.get("axis")
    if axis is None:
        lines = [
            f'extern "C" __global__ void {cuda_kernel_name(node.id)}(',
            f"    const {cuda_type}* input_0, {cuda_type}* out, int n) {{",
            f"  {cuda_type} local_sum = static_cast<{cuda_type}>(0);",
            "  for (int i = threadIdx.x; i < n; i += blockDim.x) {",
            "    local_sum += input_0[i];",
            "  }",
            f"  const {cuda_type} total = _block_reduce_sum(local_sum);",
            "  if (threadIdx.x == 0) {",
            "    out[0] = total;",
            "  }",
            "}",
            "",
        ]
        return lines
    norm_axis = int(axis) % len(input_type.shape)
    axis_dim = input_type.shape[norm_axis]
    inner = math.prod(input_type.shape[norm_axis + 1 :])
    lines = [
        f'extern "C" __global__ void {cuda_kernel_name(node.id)}(',
        f"    const {cuda_type}* input_0, {cuda_type}* out, int num_slices) {{",
    ]
    if node.output_type.size == 0:
        lines.extend(["  return;", "}", ""])
        return lines
    if axis_dim == 0:
        lines.extend(
            [
                "  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_slices; "
                "i += gridDim.x * blockDim.x) {",
                f"    out[i] = static_cast<{cuda_type}>(0);",
                "  }",
                "}",
                "",
            ]
        )
        return lines
    lines.extend(
        [
            "  for (int slice = blockIdx.x; slice < num_slices; slice += gridDim.x) {",
            f"    const int outer_idx = slice / {inner};",
            f"    const int inner_idx = slice % {inner};",
            f"    const int base = outer_idx * {axis_dim * inner} + inner_idx;",
            f"    {cuda_type} local_sum = static_cast<{cuda_type}>(0);",
            f"    for (int k = threadIdx.x; k < {axis_dim}; k += blockDim.x) {{",
            f"      local_sum += input_0[base + k * {inner}];",
            "    }",
            f"    const {cuda_type} total = _block_reduce_sum(local_sum);",
            "    if (threadIdx.x == 0) {",
            "      out[slice] = total;",
            "    }",
            "  }",
            "}",
            "",
        ]
    )
    return lines


def attention_kernel_config(d: int) -> tuple[int, int, int, bool]:
    """Return calibrated (Br, Bc, num_warps, use_xor_swizzle) for RTX 2050 Stage 1F attention."""

    cfg = get_production_attention_config("fp32", "float32", d)
    return (cfg.br, cfg.bc, cfg.num_warps, cfg.use_xor_swizzle)


def attention_precision(graph: Graph, node: Node) -> str:
    """Return resolved attention precision mode ('fp32', 'tf32', or 'fp16') for an ATTENTION node."""

    q_dtype = graph.node(node.inputs[0]).output_type.dtype
    default = "fp16" if q_dtype is DType.FLOAT16 else "fp32"
    precision = str(node.attrs.get("precision", default))
    if precision not in {"fp32", "tf32", "fp16"}:
        raise ValueError(f"Unsupported CUDA attention precision {precision!r}")
    if q_dtype is DType.FLOAT16 and precision != "fp16":
        raise ValueError("float16 CUDA attention requires precision='fp16'")
    if q_dtype not in {DType.FLOAT32, DType.FLOAT16}:
        raise NotImplementedError(
            f"CUDA fused attention supports float32/float16 inputs, got {q_dtype.value}"
        )
    return precision


def attention_tc_kernel_config(
    d: int, precision: str, *, io_dtype: str = "float32"
) -> tuple[int, int, int, bool]:
    """Return frozen Stage 1G (Br, Bc, num_warps, separate_kv) for Tensor Core attention on RTX 2050."""

    if precision not in {"tf32", "fp16"}:
        raise ValueError(f"Expected Tensor Core precision 'tf32' or 'fp16', got {precision!r}")
    cfg = get_production_attention_config(precision, io_dtype, d)
    return (cfg.br, cfg.bc, cfg.num_warps, cfg.separate_kv)


def attention_launch_params(
    graph: Graph, node: Node, *, device_profile: DeviceProfile | None = None
) -> tuple[tuple[int, int], tuple[int, int], int, int, int, int]:
    """Return ((grid_x, grid_y), (block_x, 1), bh, sq, sk, scale_bits) for an ATTENTION node."""

    res = dispatch_attention(graph, node, device_profile=device_profile)
    return (res.grid, res.block, res.bh, res.sq, res.sk, res.scale_bits)


def _emit_attention_helpers() -> list[str]:
    return [
        "__device__ __forceinline__ float _attn_warp_sum_all(float val) {",
        "  #pragma unroll",
        "  for (int off = 16; off > 0; off >>= 1) {",
        "    val += __shfl_xor_sync(0xffffffffu, val, off);",
        "  }",
        "  return val;",
        "}",
        "",
        "__device__ __forceinline__ float _attn_warp_max_all(float val) {",
        "  #pragma unroll",
        "  for (int off = 16; off > 0; off >>= 1) {",
        "    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));",
        "  }",
        "  return val;",
        "}",
        "",
    ]


def _emit_attention_tc_helpers() -> list[str]:
    return [
        "__device__ __forceinline__ unsigned int _attn_f2tf32(float x) {",
        "  unsigned int r;",
        '  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));',
        "  return r;",
        "}",
        "",
        "__device__ __forceinline__ unsigned int _attn_pack_f16x2(float lo, float hi) {",
        "  unsigned int out;",
        '  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));',
        "  return out;",
        "}",
        "",
        "__device__ __forceinline__ float _attn_grp4_max(float v) {",
        "  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));",
        "  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));",
        "  return v;",
        "}",
        "",
        "__device__ __forceinline__ float _attn_grp4_sum(float v) {",
        "  v += __shfl_xor_sync(0xffffffffu, v, 1);",
        "  v += __shfl_xor_sync(0xffffffffu, v, 2);",
        "  return v;",
        "}",
        "",
    ]


def _attn_max_k_valid_expr(*, has_offset: bool) -> str:
    if not has_offset:
        return "(q_max_row >= 0) ? (((q_max_row + 1) < sk) ? (q_max_row + 1) : sk) : 0"
    return (
        "static_cast<int>((q_max_row >= 0) ? ((((static_cast<long long>(q_max_row) + "
        "static_cast<long long>(causal_offset) + 1LL) < static_cast<long long>(sk)) ? "
        "(static_cast<long long>(q_max_row) + static_cast<long long>(causal_offset) + 1LL) : "
        "static_cast<long long>(sk))) : 0LL)"
    )


def _attn_causal_mask_expr(gj_var: str, gq_var: str, *, causal: bool, has_offset: bool) -> str:
    if not causal:
        return "true"
    if not has_offset:
        return f"{gj_var} <= {gq_var}"
    return (
        f"(static_cast<long long>({gj_var}) <= "
        f"(static_cast<long long>({gq_var}) + static_cast<long long>(causal_offset)))"
    )


def _emit_attention_tf32_kernel(
    kernel_name: str,
    d: int,
    *,
    causal: bool,
    causal_offset: int | None = None,
    config: AttentionKernelConfig | None = None,
) -> list[str]:
    if config is None:
        br, bc, num_warps, separate_kv = attention_tc_kernel_config(d, "tf32", io_dtype="float32")
    else:
        br, bc, num_warps, separate_kv = (
            config.br,
            config.bc,
            config.num_warps,
            config.separate_kv,
        )
    threads = num_warps * 32
    d_pad = d + 4
    n_k_tiles = bc // 8
    n_v_tiles = d // 8
    sq_words = br * d_pad
    sk_words = bc * d_pad
    sv_words = bc * d_pad
    if separate_kv:
        total_words = sq_words + sk_words + sv_words
        sk_off = sq_words
        sv_off = sq_words + sk_words
    else:
        total_words = sq_words + max(sk_words, sv_words)
        sk_off = sq_words
        sv_off = sq_words
    q_f4_total = (br * d) // 4
    kv_f4_total = (bc * d) // 4
    v_load_lines = [
        f"    for (int idx4 = tid; idx4 < {kv_f4_total}; idx4 += {threads}) {{",
        f"      const int vc = idx4 / {d // 4};",
        f"      const int vd4 = (idx4 % {d // 4}) * 4;",
        "      const int gv = k_start + vc;",
        "      float4 vv;",
        "      if (gv < sk) {",
        f"        const float* vp = &V[kv_base + gv * {d} + vd4];",
        "        vv = v_vec ? *reinterpret_cast<const float4*>(vp) : make_float4(vp[0], vp[1], vp[2], vp[3]);",
        "      } else {",
        "        vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);",
        "      }",
        f"      *reinterpret_cast<uint4*>(&sV[vc * {d_pad} + vd4]) =",
        "          make_uint4(_attn_f2tf32(vv.x), _attn_f2tf32(vv.y), _attn_f2tf32(vv.z), _attn_f2tf32(vv.w));",
        "    }",
    ]
    has_offset = causal_offset is not None
    sig_extra = ", int causal_offset" if has_offset else ""
    causal_limit_lines = (
        [
            f"  const int q_max_row = ((q_start + {br - 1}) < (sq - 1)) ? (q_start + {br - 1}) : (sq - 1);",
            f"  const int max_k_valid = {_attn_max_k_valid_expr(has_offset=has_offset)};",
            f"  const int num_k_tiles = (max_k_valid + {bc - 1}) / {bc};",
        ]
        if causal
        else [f"  const int num_k_tiles = (sk + {bc - 1}) / {bc};"]
    )
    lines = [
        f'extern "C" __global__ void {kernel_name}(',
        "    const float* Q, const float* K, const float* V, float* O,",
        f"    int bh, int sq, int sk, int scale_bits{sig_extra}) {{",
        f"  __align__(16) __shared__ unsigned int smem[{total_words}];",
        "  unsigned int* sQ = smem;",
        f"  unsigned int* sK = smem + {sk_off};",
        f"  unsigned int* sV = smem + {sv_off};",
        "  const int bh_idx = blockIdx.y;",
        f"  const int q_start = blockIdx.x * {br};",
        "  const int tid = threadIdx.x;",
        "  if (bh_idx >= bh) return;",
        "  const float scale = __int_as_float(scale_bits);",
        f"  const int q_base = bh_idx * sq * {d};",
        "  if (sk <= 0) {",
        f"    for (int idx = tid; idx < {br * d}; idx += {threads}) {{",
        f"      const int qr = idx / {d};",
        f"      const int qd = idx % {d};",
        "      const int gq = q_start + qr;",
        "      if (gq < sq) {",
        f"        O[q_base + gq * {d} + qd] = 0.0f;",
        "      }",
        "    }",
        "    return;",
        "  }",
        f"  const int kv_base = bh_idx * sk * {d};",
        "  const bool q_vec = (reinterpret_cast<unsigned long long>(Q + q_base) & 15ULL) == 0ULL;",
        "  const bool k_vec = (reinterpret_cast<unsigned long long>(K + kv_base) & 15ULL) == 0ULL;",
        "  const bool v_vec = (reinterpret_cast<unsigned long long>(V + kv_base) & 15ULL) == 0ULL;",
        f"  for (int idx4 = tid; idx4 < {q_f4_total}; idx4 += {threads}) {{",
        f"    const int qr = idx4 / {d // 4};",
        f"    const int qd4 = (idx4 % {d // 4}) * 4;",
        "    const int gq = q_start + qr;",
        "    float4 qv;",
        "    if (gq < sq) {",
        f"      const float* qp = &Q[q_base + gq * {d} + qd4];",
        "      qv = q_vec ? *reinterpret_cast<const float4*>(qp) : make_float4(qp[0], qp[1], qp[2], qp[3]);",
        "    } else {",
        "      qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);",
        "    }",
        f"    *reinterpret_cast<uint4*>(&sQ[qr * {d_pad} + qd4]) =",
        "        make_uint4(_attn_f2tf32(qv.x), _attn_f2tf32(qv.y), _attn_f2tf32(qv.z), _attn_f2tf32(qv.w));",
        "  }",
        "  __syncthreads();",
        "  const int warp_id = tid >> 5;",
        "  const int lane = tid & 31;",
        "  const int g = lane >> 2;",
        "  const int t = lane & 3;",
        "  const int g_base = lane & ~3;",
        "  const int q_warp_base = warp_id * 16;",
        "  const int gq0 = q_start + q_warp_base + g;",
        "  const int gq1 = gq0 + 8;",
        "  float m0 = __int_as_float(0xff800000);",
        "  float m1 = __int_as_float(0xff800000);",
        "  float l0 = 0.0f;",
        "  float l1 = 0.0f;",
        f"  float o_acc[{n_v_tiles}][4];",
        "  #pragma unroll",
        f"  for (int nt = 0; nt < {n_v_tiles}; ++nt) {{",
        "    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;",
        "  }",
        *causal_limit_lines,
        "  for (int kt = 0; kt < num_k_tiles; ++kt) {",
        f"    const int k_start = kt * {bc};",
        f"    const int tile_k = ((sk - k_start) < {bc}) ? (sk - k_start) : {bc};",
        f"    for (int idx4 = tid; idx4 < {kv_f4_total}; idx4 += {threads}) {{",
        f"      const int kc = idx4 / {d // 4};",
        f"      const int kd4 = (idx4 % {d // 4}) * 4;",
        "      const int gk = k_start + kc;",
        "      float4 kv;",
        "      if (gk < sk) {",
        f"        const float* kp = &K[kv_base + gk * {d} + kd4];",
        "        kv = k_vec ? *reinterpret_cast<const float4*>(kp) : make_float4(kp[0], kp[1], kp[2], kp[3]);",
        "      } else {",
        "        kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);",
        "      }",
        f"      *reinterpret_cast<uint4*>(&sK[kc * {d_pad} + kd4]) =",
        "          make_uint4(_attn_f2tf32(kv.x), _attn_f2tf32(kv.y), _attn_f2tf32(kv.z), _attn_f2tf32(kv.w));",
        "    }",
        *(v_load_lines if separate_kv else []),
        "    __syncthreads();",
        f"    float s0[{n_k_tiles * 2}];",
        f"    float s1[{n_k_tiles * 2}];",
        "    #pragma unroll",
        f"    for (int j = 0; j < {n_k_tiles * 2}; ++j) {{ s0[j] = 0.0f; s1[j] = 0.0f; }}",
        "    #pragma unroll 4",
        f"    for (int kk = 0; kk < {d}; kk += 8) {{",
        f"      const unsigned int a0 = sQ[(q_warp_base + g) * {d_pad} + kk + t];",
        f"      const unsigned int a1 = sQ[(q_warp_base + g + 8) * {d_pad} + kk + t];",
        f"      const unsigned int a2 = sQ[(q_warp_base + g) * {d_pad} + kk + t + 4];",
        f"      const unsigned int a3 = sQ[(q_warp_base + g + 8) * {d_pad} + kk + t + 4];",
        "      #pragma unroll",
        f"      for (int nt = 0; nt < {n_k_tiles}; ++nt) {{",
        "        const int kn = nt * 8 + g;",
        f"        const unsigned int b0 = sK[kn * {d_pad} + kk + t];",
        f"        const unsigned int b1 = sK[kn * {d_pad} + kk + t + 4];",
        "        asm volatile(",
        '          "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "',
        '          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"',
        '          : "+f"(s0[nt * 2 + 0]), "+f"(s0[nt * 2 + 1]), "+f"(s1[nt * 2 + 0]), "+f"(s1[nt * 2 + 1])',
        '          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));',
        "      }",
        "    }",
        "    float rmax0 = __int_as_float(0xff800000);",
        "    float rmax1 = __int_as_float(0xff800000);",
        "    bool any0 = false;",
        "    bool any1 = false;",
        "    #pragma unroll",
        f"    for (int nt = 0; nt < {n_k_tiles}; ++nt) {{",
        "      const int c0_j = nt * 8 + t * 2 + 0;",
        "      const int c1_j = nt * 8 + t * 2 + 1;",
        "      const int gj0 = k_start + c0_j;",
        "      const int gj1 = k_start + c1_j;",
        f"      const bool v0_0 = (gq0 < sq) && (c0_j < tile_k) && ({_attn_causal_mask_expr('gj0', 'gq0', causal=causal, has_offset=has_offset)});",
        f"      const bool v0_1 = (gq0 < sq) && (c1_j < tile_k) && ({_attn_causal_mask_expr('gj1', 'gq0', causal=causal, has_offset=has_offset)});",
        f"      const bool v1_0 = (gq1 < sq) && (c0_j < tile_k) && ({_attn_causal_mask_expr('gj0', 'gq1', causal=causal, has_offset=has_offset)});",
        f"      const bool v1_1 = (gq1 < sq) && (c1_j < tile_k) && ({_attn_causal_mask_expr('gj1', 'gq1', causal=causal, has_offset=has_offset)});",
        "      any0 = any0 || v0_0 || v0_1;",
        "      any1 = any1 || v1_0 || v1_1;",
        "      s0[nt * 2 + 0] = v0_0 ? (s0[nt * 2 + 0] * scale) : __int_as_float(0xff800000);",
        "      s0[nt * 2 + 1] = v0_1 ? (s0[nt * 2 + 1] * scale) : __int_as_float(0xff800000);",
        "      s1[nt * 2 + 0] = v1_0 ? (s1[nt * 2 + 0] * scale) : __int_as_float(0xff800000);",
        "      s1[nt * 2 + 1] = v1_1 ? (s1[nt * 2 + 1] * scale) : __int_as_float(0xff800000);",
        "      rmax0 = fmaxf(rmax0, fmaxf(s0[nt * 2 + 0], s0[nt * 2 + 1]));",
        "      rmax1 = fmaxf(rmax1, fmaxf(s1[nt * 2 + 0], s1[nt * 2 + 1]));",
        "    }",
        "    const bool tile_valid0 = _attn_grp4_sum(any0 ? 1.0f : 0.0f) > 0.0f;",
        "    const bool tile_valid1 = _attn_grp4_sum(any1 ? 1.0f : 0.0f) > 0.0f;",
        "    const float rmax0_grp = _attn_grp4_max(rmax0);",
        "    const float rmax1_grp = _attn_grp4_max(rmax1);",
        "    const float m0_new = tile_valid0 ? fmaxf(m0, rmax0_grp) : m0;",
        "    const float m1_new = tile_valid1 ? fmaxf(m1, rmax1_grp) : m1;",
        "    float psum0 = 0.0f, psum1 = 0.0f;",
        "    #pragma unroll",
        f"    for (int nt = 0; nt < {n_k_tiles}; ++nt) {{",
        "      const int c0_j = nt * 8 + t * 2 + 0;",
        "      const int c1_j = nt * 8 + t * 2 + 1;",
        "      const int gj0 = k_start + c0_j;",
        "      const int gj1 = k_start + c1_j;",
        f"      const bool v0_0 = (gq0 < sq) && (c0_j < tile_k) && ({_attn_causal_mask_expr('gj0', 'gq0', causal=causal, has_offset=has_offset)});",
        f"      const bool v0_1 = (gq0 < sq) && (c1_j < tile_k) && ({_attn_causal_mask_expr('gj1', 'gq0', causal=causal, has_offset=has_offset)});",
        f"      const bool v1_0 = (gq1 < sq) && (c0_j < tile_k) && ({_attn_causal_mask_expr('gj0', 'gq1', causal=causal, has_offset=has_offset)});",
        f"      const bool v1_1 = (gq1 < sq) && (c1_j < tile_k) && ({_attn_causal_mask_expr('gj1', 'gq1', causal=causal, has_offset=has_offset)});",
        "      const float sv00 = s0[nt * 2 + 0];",
        "      const float sv01 = s0[nt * 2 + 1];",
        "      const float sv10 = s1[nt * 2 + 0];",
        "      const float sv11 = s1[nt * 2 + 1];",
        "      const float p00 = (tile_valid0 && v0_0 && isfinite(m0_new) && (isfinite(sv00) || sv00 > 0.0f)) ? expf(sv00 - m0_new) : ((tile_valid0 && v0_0 && sv00 == m0_new) ? 1.0f : 0.0f);",
        "      const float p01 = (tile_valid0 && v0_1 && isfinite(m0_new) && (isfinite(sv01) || sv01 > 0.0f)) ? expf(sv01 - m0_new) : ((tile_valid0 && v0_1 && sv01 == m0_new) ? 1.0f : 0.0f);",
        "      const float p10 = (tile_valid1 && v1_0 && isfinite(m1_new) && (isfinite(sv10) || sv10 > 0.0f)) ? expf(sv10 - m1_new) : ((tile_valid1 && v1_0 && sv10 == m1_new) ? 1.0f : 0.0f);",
        "      const float p11 = (tile_valid1 && v1_1 && isfinite(m1_new) && (isfinite(sv11) || sv11 > 0.0f)) ? expf(sv11 - m1_new) : ((tile_valid1 && v1_1 && sv11 == m1_new) ? 1.0f : 0.0f);",
        "      s0[nt * 2 + 0] = p00; s0[nt * 2 + 1] = p01;",
        "      s1[nt * 2 + 0] = p10; s1[nt * 2 + 1] = p11;",
        "      psum0 += p00 + p01;",
        "      psum1 += p10 + p11;",
        "    }",
        "    psum0 = _attn_grp4_sum(psum0);",
        "    psum1 = _attn_grp4_sum(psum1);",
        *([] if separate_kv else ["    __syncthreads();", *v_load_lines, "    __syncthreads();"]),
        "    if (tile_valid0) {",
        "      const float alpha0 = (l0 > 0.0f && isfinite(m0)) ? expf(m0 - m0_new) : 0.0f;",
        "      if (alpha0 != 1.0f) {",
        "        #pragma unroll",
        f"        for (int nt = 0; nt < {n_v_tiles}; ++nt) {{ o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0; }}",
        "      }",
        "      l0 = l0 * alpha0 + psum0;",
        "      m0 = m0_new;",
        "    }",
        "    if (tile_valid1) {",
        "      const float alpha1 = (l1 > 0.0f && isfinite(m1)) ? expf(m1 - m1_new) : 0.0f;",
        "      if (alpha1 != 1.0f) {",
        "        #pragma unroll",
        f"        for (int nt = 0; nt < {n_v_tiles}; ++nt) {{ o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1; }}",
        "      }",
        "      l1 = l1 * alpha1 + psum1;",
        "      m1 = m1_new;",
        "    }",
        "    const int src_lo = g_base + (t >> 1);",
        "    const int src_hi = g_base + 2 + (t >> 1);",
        "    #pragma unroll",
        f"    for (int k_sl = 0; k_sl < {n_k_tiles}; ++k_sl) {{",
        "      const float p00 = s0[k_sl * 2 + 0], p01 = s0[k_sl * 2 + 1];",
        "      const float p10 = s1[k_sl * 2 + 0], p11 = s1[k_sl * 2 + 1];",
        "      const float sh00_lo = __shfl_sync(0xffffffffu, p00, src_lo);",
        "      const float sh01_lo = __shfl_sync(0xffffffffu, p01, src_lo);",
        "      const float sh00_hi = __shfl_sync(0xffffffffu, p00, src_hi);",
        "      const float sh01_hi = __shfl_sync(0xffffffffu, p01, src_hi);",
        "      const float sh10_lo = __shfl_sync(0xffffffffu, p10, src_lo);",
        "      const float sh11_lo = __shfl_sync(0xffffffffu, p11, src_lo);",
        "      const float sh10_hi = __shfl_sync(0xffffffffu, p10, src_hi);",
        "      const float sh11_hi = __shfl_sync(0xffffffffu, p11, src_hi);",
        "      const float a0_f = (t & 1) ? sh01_lo : sh00_lo;",
        "      const float a2_f = (t & 1) ? sh01_hi : sh00_hi;",
        "      const float a1_f = (t & 1) ? sh11_lo : sh10_lo;",
        "      const float a3_f = (t & 1) ? sh11_hi : sh10_hi;",
        "      const unsigned int pa0 = _attn_f2tf32(a0_f), pa1 = _attn_f2tf32(a1_f);",
        "      const unsigned int pa2 = _attn_f2tf32(a2_f), pa3 = _attn_f2tf32(a3_f);",
        "      const int v_k0 = k_sl * 8 + t;",
        "      const int v_k1 = k_sl * 8 + t + 4;",
        "      #pragma unroll",
        f"      for (int nt = 0; nt < {n_v_tiles}; ++nt) {{",
        "        const int vd = nt * 8 + g;",
        f"        const unsigned int vb0 = sV[v_k0 * {d_pad} + vd];",
        f"        const unsigned int vb1 = sV[v_k1 * {d_pad} + vd];",
        "        asm volatile(",
        '          "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "',
        '          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"',
        '          : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])',
        '          : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1));',
        "      }",
        "    }",
        "    __syncthreads();",
        "  }",
        "  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;",
        "  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;",
        "  #pragma unroll",
        f"  for (int nt = 0; nt < {n_v_tiles}; ++nt) {{",
        "    const int d0 = nt * 8 + t * 2;",
        "    if (gq0 < sq) {",
        f"      O[q_base + gq0 * {d} + d0 + 0] = o_acc[nt][0] * inv0;",
        f"      O[q_base + gq0 * {d} + d0 + 1] = o_acc[nt][1] * inv0;",
        "    }",
        "    if (gq1 < sq) {",
        f"      O[q_base + gq1 * {d} + d0 + 0] = o_acc[nt][2] * inv1;",
        f"      O[q_base + gq1 * {d} + d0 + 1] = o_acc[nt][3] * inv1;",
        "    }",
        "  }",
        "}",
        "",
    ]
    return lines


def _emit_attention_fp16_kernel(
    kernel_name: str,
    d: int,
    *,
    causal: bool,
    fp16_io: bool,
    causal_offset: int | None = None,
    config: AttentionKernelConfig | None = None,
) -> list[str]:
    if config is None:
        io_dt = "float16" if fp16_io else "float32"
        br, bc, num_warps, separate_kv = attention_tc_kernel_config(d, "fp16", io_dtype=io_dt)
    else:
        br, bc, num_warps, separate_kv = (
            config.br,
            config.bc,
            config.num_warps,
            config.separate_kv,
        )
    threads = num_warps * 32
    d_pad = d + 8
    d_u32_stride = d_pad // 2
    n_k16_tiles = bc // 16
    n_s8_tiles = bc // 8
    n_v8_tiles = d // 8
    sq_u16 = br * d_pad
    sk_u16 = bc * d_pad
    sv_u16 = bc * d_pad
    if separate_kv:
        total_u32 = (sq_u16 + sk_u16 + sv_u16) // 2
        sk_off_u32 = sq_u16 // 2
        sv_off_u32 = (sq_u16 + sk_u16) // 2
    else:
        total_u32 = (sq_u16 + max(sk_u16, sv_u16)) // 2
        sk_off_u32 = sq_u16 // 2
        sv_off_u32 = sq_u16 // 2

    in_ptr = "const unsigned short*" if fp16_io else "const float*"
    out_ptr = "unsigned short*" if fp16_io else "float*"
    if fp16_io:
        q_load_lines = [
            f"  for (int idx8 = tid; idx8 < {(br * d) // 8}; idx8 += {threads}) {{",
            f"    const int qr = idx8 / {d // 8};",
            f"    const int qd8 = (idx8 % {d // 8}) * 8;",
            "    const int gq = q_start + qr;",
            f"    uint4 v4 = (gq < sq && q_vec) ? *reinterpret_cast<const uint4*>(&Q[q_base + gq * {d} + qd8])",
            "                                  : make_uint4(0u, 0u, 0u, 0u);",
            "    if (gq < sq && !q_vec) {",
            f"      const unsigned short* qp = &Q[q_base + gq * {d} + qd8];",
            "      v4.x = static_cast<unsigned int>(qp[0]) | (static_cast<unsigned int>(qp[1]) << 16);",
            "      v4.y = static_cast<unsigned int>(qp[2]) | (static_cast<unsigned int>(qp[3]) << 16);",
            "      v4.z = static_cast<unsigned int>(qp[4]) | (static_cast<unsigned int>(qp[5]) << 16);",
            "      v4.w = static_cast<unsigned int>(qp[6]) | (static_cast<unsigned int>(qp[7]) << 16);",
            "    }",
            f"    *reinterpret_cast<uint4*>(&sQ_u32[qr * {d_u32_stride} + (qd8 >> 1)]) = v4;",
            "  }",
        ]
        k_load_lines = [
            f"    for (int idx8 = tid; idx8 < {(bc * d) // 8}; idx8 += {threads}) {{",
            f"      const int kc = idx8 / {d // 8};",
            f"      const int kd8 = (idx8 % {d // 8}) * 8;",
            "      const int gk = k_start + kc;",
            f"      uint4 v4 = (gk < sk && k_vec) ? *reinterpret_cast<const uint4*>(&K[kv_base + gk * {d} + kd8])",
            "                                    : make_uint4(0u, 0u, 0u, 0u);",
            "      if (gk < sk && !k_vec) {",
            f"        const unsigned short* kp = &K[kv_base + gk * {d} + kd8];",
            "        v4.x = static_cast<unsigned int>(kp[0]) | (static_cast<unsigned int>(kp[1]) << 16);",
            "        v4.y = static_cast<unsigned int>(kp[2]) | (static_cast<unsigned int>(kp[3]) << 16);",
            "        v4.z = static_cast<unsigned int>(kp[4]) | (static_cast<unsigned int>(kp[5]) << 16);",
            "        v4.w = static_cast<unsigned int>(kp[6]) | (static_cast<unsigned int>(kp[7]) << 16);",
            "      }",
            f"      *reinterpret_cast<uint4*>(&sK_u32[kc * {d_u32_stride} + (kd8 >> 1)]) = v4;",
            "    }",
        ]
        v_load_lines = [
            f"    for (int idx8 = tid; idx8 < {(bc * d) // 8}; idx8 += {threads}) {{",
            f"      const int vc = idx8 / {d // 8};",
            f"      const int vd8 = (idx8 % {d // 8}) * 8;",
            "      const int gv = k_start + vc;",
            f"      uint4 v4 = (gv < sk && v_vec) ? *reinterpret_cast<const uint4*>(&V[kv_base + gv * {d} + vd8])",
            "                                    : make_uint4(0u, 0u, 0u, 0u);",
            "      if (gv < sk && !v_vec) {",
            f"        const unsigned short* vp = &V[kv_base + gv * {d} + vd8];",
            "        v4.x = static_cast<unsigned int>(vp[0]) | (static_cast<unsigned int>(vp[1]) << 16);",
            "        v4.y = static_cast<unsigned int>(vp[2]) | (static_cast<unsigned int>(vp[3]) << 16);",
            "        v4.z = static_cast<unsigned int>(vp[4]) | (static_cast<unsigned int>(vp[5]) << 16);",
            "        v4.w = static_cast<unsigned int>(vp[6]) | (static_cast<unsigned int>(vp[7]) << 16);",
            "      }",
            f"      *reinterpret_cast<uint4*>(&sV_u32[vc * {d_u32_stride} + (vd8 >> 1)]) = v4;",
            "    }",
        ]
        zero_val = "static_cast<unsigned short>(0u)"
        store_o_lines = [
            "    if (gq0 < sq) {",
            "      const unsigned int packed0 = _attn_pack_f16x2(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);",
            f"      O[q_base + gq0 * {d} + d0 + 0] = static_cast<unsigned short>(packed0 & 0xffffu);",
            f"      O[q_base + gq0 * {d} + d0 + 1] = static_cast<unsigned short>(packed0 >> 16);",
            "    }",
            "    if (gq1 < sq) {",
            "      const unsigned int packed1 = _attn_pack_f16x2(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);",
            f"      O[q_base + gq1 * {d} + d0 + 0] = static_cast<unsigned short>(packed1 & 0xffffu);",
            f"      O[q_base + gq1 * {d} + d0 + 1] = static_cast<unsigned short>(packed1 >> 16);",
            "    }",
        ]
    else:
        q_load_lines = [
            f"  for (int idx4 = tid; idx4 < {(br * d) // 4}; idx4 += {threads}) {{",
            f"    const int qr = idx4 / {d // 4};",
            f"    const int qd4 = (idx4 % {d // 4}) * 4;",
            "    const int gq = q_start + qr;",
            "    float4 qv;",
            "    if (gq < sq) {",
            f"      const float* qp = &Q[q_base + gq * {d} + qd4];",
            "      qv = q_vec ? *reinterpret_cast<const float4*>(qp) : make_float4(qp[0], qp[1], qp[2], qp[3]);",
            "    } else {",
            "      qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);",
            "    }",
            f"    *reinterpret_cast<uint2*>(&sQ_u32[qr * {d_u32_stride} + (qd4 >> 1)]) =",
            "        make_uint2(_attn_pack_f16x2(qv.x, qv.y), _attn_pack_f16x2(qv.z, qv.w));",
            "  }",
        ]
        k_load_lines = [
            f"    for (int idx4 = tid; idx4 < {(bc * d) // 4}; idx4 += {threads}) {{",
            f"      const int kc = idx4 / {d // 4};",
            f"      const int kd4 = (idx4 % {d // 4}) * 4;",
            "      const int gk = k_start + kc;",
            "      float4 kv;",
            "      if (gk < sk) {",
            f"        const float* kp = &K[kv_base + gk * {d} + kd4];",
            "        kv = k_vec ? *reinterpret_cast<const float4*>(kp) : make_float4(kp[0], kp[1], kp[2], kp[3]);",
            "      } else {",
            "        kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);",
            "      }",
            f"      *reinterpret_cast<uint2*>(&sK_u32[kc * {d_u32_stride} + (kd4 >> 1)]) =",
            "          make_uint2(_attn_pack_f16x2(kv.x, kv.y), _attn_pack_f16x2(kv.z, kv.w));",
            "    }",
        ]
        v_load_lines = [
            f"    for (int idx4 = tid; idx4 < {(bc * d) // 4}; idx4 += {threads}) {{",
            f"      const int vc = idx4 / {d // 4};",
            f"      const int vd4 = (idx4 % {d // 4}) * 4;",
            "      const int gv = k_start + vc;",
            "      float4 vv;",
            "      if (gv < sk) {",
            f"        const float* vp = &V[kv_base + gv * {d} + vd4];",
            "        vv = v_vec ? *reinterpret_cast<const float4*>(vp) : make_float4(vp[0], vp[1], vp[2], vp[3]);",
            "      } else {",
            "        vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);",
            "      }",
            f"      *reinterpret_cast<uint2*>(&sV_u32[vc * {d_u32_stride} + (vd4 >> 1)]) =",
            "          make_uint2(_attn_pack_f16x2(vv.x, vv.y), _attn_pack_f16x2(vv.z, vv.w));",
            "    }",
        ]
        zero_val = "0.0f"
        store_o_lines = [
            "    if (gq0 < sq) {",
            f"      O[q_base + gq0 * {d} + d0 + 0] = o_acc[nt][0] * inv0;",
            f"      O[q_base + gq0 * {d} + d0 + 1] = o_acc[nt][1] * inv0;",
            "    }",
            "    if (gq1 < sq) {",
            f"      O[q_base + gq1 * {d} + d0 + 0] = o_acc[nt][2] * inv1;",
            f"      O[q_base + gq1 * {d} + d0 + 1] = o_acc[nt][3] * inv1;",
            "    }",
        ]

    has_offset = causal_offset is not None
    sig_extra = ", int causal_offset" if has_offset else ""
    causal_limit_lines = (
        [
            f"  const int q_max_row = ((q_start + {br - 1}) < (sq - 1)) ? (q_start + {br - 1}) : (sq - 1);",
            f"  const int max_k_valid = {_attn_max_k_valid_expr(has_offset=has_offset)};",
            f"  const int num_k_tiles = (max_k_valid + {bc - 1}) / {bc};",
        ]
        if causal
        else [f"  const int num_k_tiles = (sk + {bc - 1}) / {bc};"]
    )
    lines = [
        f'extern "C" __global__ void {kernel_name}(',
        f"    {in_ptr} Q, {in_ptr} K, {in_ptr} V, {out_ptr} O,",
        f"    int bh, int sq, int sk, int scale_bits{sig_extra}) {{",
        f"  __align__(16) __shared__ unsigned int smem[{total_u32}];",
        "  unsigned int* sQ_u32 = smem;",
        f"  unsigned int* sK_u32 = smem + {sk_off_u32};",
        f"  unsigned int* sV_u32 = smem + {sv_off_u32};",
        "  unsigned short* sV_u16 = reinterpret_cast<unsigned short*>(sV_u32);",
        "  const int bh_idx = blockIdx.y;",
        f"  const int q_start = blockIdx.x * {br};",
        "  const int tid = threadIdx.x;",
        "  if (bh_idx >= bh) return;",
        "  const float scale = __int_as_float(scale_bits);",
        f"  const int q_base = bh_idx * sq * {d};",
        "  if (sk <= 0) {",
        f"    for (int idx = tid; idx < {br * d}; idx += {threads}) {{",
        f"      const int qr = idx / {d};",
        f"      const int qd = idx % {d};",
        "      const int gq = q_start + qr;",
        "      if (gq < sq) {",
        f"        O[q_base + gq * {d} + qd] = {zero_val};",
        "      }",
        "    }",
        "    return;",
        "  }",
        f"  const int kv_base = bh_idx * sk * {d};",
        "  const bool q_vec = (reinterpret_cast<unsigned long long>(Q + q_base) & 15ULL) == 0ULL;",
        "  const bool k_vec = (reinterpret_cast<unsigned long long>(K + kv_base) & 15ULL) == 0ULL;",
        "  const bool v_vec = (reinterpret_cast<unsigned long long>(V + kv_base) & 15ULL) == 0ULL;",
        *q_load_lines,
        "  __syncthreads();",
        "  const int warp_id = tid >> 5;",
        "  const int lane = tid & 31;",
        "  const int g = lane >> 2;",
        "  const int t = lane & 3;",
        "  const int q_warp_base = warp_id * 16;",
        "  const int gq0 = q_start + q_warp_base + g;",
        "  const int gq1 = gq0 + 8;",
        "  float m0 = __int_as_float(0xff800000);",
        "  float m1 = __int_as_float(0xff800000);",
        "  float l0 = 0.0f;",
        "  float l1 = 0.0f;",
        f"  float o_acc[{n_v8_tiles}][4];",
        "  #pragma unroll",
        f"  for (int nt = 0; nt < {n_v8_tiles}; ++nt) {{",
        "    o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;",
        "  }",
        *causal_limit_lines,
        "  for (int kt = 0; kt < num_k_tiles; ++kt) {",
        f"    const int k_start = kt * {bc};",
        f"    const int tile_k = ((sk - k_start) < {bc}) ? (sk - k_start) : {bc};",
        *k_load_lines,
        *(v_load_lines if separate_kv else []),
        "    __syncthreads();",
        f"    float s0[{n_s8_tiles * 2}];",
        f"    float s1[{n_s8_tiles * 2}];",
        "    #pragma unroll",
        f"    for (int j = 0; j < {n_s8_tiles * 2}; ++j) {{ s0[j] = 0.0f; s1[j] = 0.0f; }}",
        "    #pragma unroll 4",
        f"    for (int kk = 0; kk < {d}; kk += 16) {{",
        "      const int ku = kk >> 1;",
        f"      const unsigned int a0 = sQ_u32[(q_warp_base + g) * {d_u32_stride} + ku + t];",
        f"      const unsigned int a1 = sQ_u32[(q_warp_base + g + 8) * {d_u32_stride} + ku + t];",
        f"      const unsigned int a2 = sQ_u32[(q_warp_base + g) * {d_u32_stride} + ku + t + 4];",
        f"      const unsigned int a3 = sQ_u32[(q_warp_base + g + 8) * {d_u32_stride} + ku + t + 4];",
        "      #pragma unroll",
        f"      for (int nt = 0; nt < {n_s8_tiles}; ++nt) {{",
        "        const int kn = nt * 8 + g;",
        f"        const unsigned int b0 = sK_u32[kn * {d_u32_stride} + ku + t];",
        f"        const unsigned int b1 = sK_u32[kn * {d_u32_stride} + ku + t + 4];",
        "        asm volatile(",
        '          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "',
        '          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"',
        '          : "+f"(s0[nt * 2 + 0]), "+f"(s0[nt * 2 + 1]), "+f"(s1[nt * 2 + 0]), "+f"(s1[nt * 2 + 1])',
        '          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));',
        "      }",
        "    }",
        "    float rmax0 = __int_as_float(0xff800000);",
        "    float rmax1 = __int_as_float(0xff800000);",
        "    bool any0 = false;",
        "    bool any1 = false;",
        "    #pragma unroll",
        f"    for (int nt = 0; nt < {n_s8_tiles}; ++nt) {{",
        "      const int c0_j = nt * 8 + t * 2 + 0;",
        "      const int c1_j = nt * 8 + t * 2 + 1;",
        "      const int gj0 = k_start + c0_j;",
        "      const int gj1 = k_start + c1_j;",
        f"      const bool v0_0 = (gq0 < sq) && (c0_j < tile_k) && ({_attn_causal_mask_expr('gj0', 'gq0', causal=causal, has_offset=has_offset)});",
        f"      const bool v0_1 = (gq0 < sq) && (c1_j < tile_k) && ({_attn_causal_mask_expr('gj1', 'gq0', causal=causal, has_offset=has_offset)});",
        f"      const bool v1_0 = (gq1 < sq) && (c0_j < tile_k) && ({_attn_causal_mask_expr('gj0', 'gq1', causal=causal, has_offset=has_offset)});",
        f"      const bool v1_1 = (gq1 < sq) && (c1_j < tile_k) && ({_attn_causal_mask_expr('gj1', 'gq1', causal=causal, has_offset=has_offset)});",
        "      any0 = any0 || v0_0 || v0_1;",
        "      any1 = any1 || v1_0 || v1_1;",
        "      s0[nt * 2 + 0] = v0_0 ? (s0[nt * 2 + 0] * scale) : __int_as_float(0xff800000);",
        "      s0[nt * 2 + 1] = v0_1 ? (s0[nt * 2 + 1] * scale) : __int_as_float(0xff800000);",
        "      s1[nt * 2 + 0] = v1_0 ? (s1[nt * 2 + 0] * scale) : __int_as_float(0xff800000);",
        "      s1[nt * 2 + 1] = v1_1 ? (s1[nt * 2 + 1] * scale) : __int_as_float(0xff800000);",
        "      rmax0 = fmaxf(rmax0, fmaxf(s0[nt * 2 + 0], s0[nt * 2 + 1]));",
        "      rmax1 = fmaxf(rmax1, fmaxf(s1[nt * 2 + 0], s1[nt * 2 + 1]));",
        "    }",
        "    const bool tile_valid0 = _attn_grp4_sum(any0 ? 1.0f : 0.0f) > 0.0f;",
        "    const bool tile_valid1 = _attn_grp4_sum(any1 ? 1.0f : 0.0f) > 0.0f;",
        "    const float rmax0_grp = _attn_grp4_max(rmax0);",
        "    const float rmax1_grp = _attn_grp4_max(rmax1);",
        "    const float m0_new = tile_valid0 ? fmaxf(m0, rmax0_grp) : m0;",
        "    const float m1_new = tile_valid1 ? fmaxf(m1, rmax1_grp) : m1;",
        "    float psum0 = 0.0f, psum1 = 0.0f;",
        "    #pragma unroll",
        f"    for (int nt = 0; nt < {n_s8_tiles}; ++nt) {{",
        "      const int c0_j = nt * 8 + t * 2 + 0;",
        "      const int c1_j = nt * 8 + t * 2 + 1;",
        "      const int gj0 = k_start + c0_j;",
        "      const int gj1 = k_start + c1_j;",
        f"      const bool v0_0 = (gq0 < sq) && (c0_j < tile_k) && ({_attn_causal_mask_expr('gj0', 'gq0', causal=causal, has_offset=has_offset)});",
        f"      const bool v0_1 = (gq0 < sq) && (c1_j < tile_k) && ({_attn_causal_mask_expr('gj1', 'gq0', causal=causal, has_offset=has_offset)});",
        f"      const bool v1_0 = (gq1 < sq) && (c0_j < tile_k) && ({_attn_causal_mask_expr('gj0', 'gq1', causal=causal, has_offset=has_offset)});",
        f"      const bool v1_1 = (gq1 < sq) && (c1_j < tile_k) && ({_attn_causal_mask_expr('gj1', 'gq1', causal=causal, has_offset=has_offset)});",
        "      const float sv00 = s0[nt * 2 + 0];",
        "      const float sv01 = s0[nt * 2 + 1];",
        "      const float sv10 = s1[nt * 2 + 0];",
        "      const float sv11 = s1[nt * 2 + 1];",
        "      const float p00 = (tile_valid0 && v0_0 && isfinite(m0_new) && (isfinite(sv00) || sv00 > 0.0f)) ? expf(sv00 - m0_new) : ((tile_valid0 && v0_0 && sv00 == m0_new) ? 1.0f : 0.0f);",
        "      const float p01 = (tile_valid0 && v0_1 && isfinite(m0_new) && (isfinite(sv01) || sv01 > 0.0f)) ? expf(sv01 - m0_new) : ((tile_valid0 && v0_1 && sv01 == m0_new) ? 1.0f : 0.0f);",
        "      const float p10 = (tile_valid1 && v1_0 && isfinite(m1_new) && (isfinite(sv10) || sv10 > 0.0f)) ? expf(sv10 - m1_new) : ((tile_valid1 && v1_0 && sv10 == m1_new) ? 1.0f : 0.0f);",
        "      const float p11 = (tile_valid1 && v1_1 && isfinite(m1_new) && (isfinite(sv11) || sv11 > 0.0f)) ? expf(sv11 - m1_new) : ((tile_valid1 && v1_1 && sv11 == m1_new) ? 1.0f : 0.0f);",
        "      s0[nt * 2 + 0] = p00; s0[nt * 2 + 1] = p01;",
        "      s1[nt * 2 + 0] = p10; s1[nt * 2 + 1] = p11;",
        "      psum0 += p00 + p01;",
        "      psum1 += p10 + p11;",
        "    }",
        "    psum0 = _attn_grp4_sum(psum0);",
        "    psum1 = _attn_grp4_sum(psum1);",
        *([] if separate_kv else ["    __syncthreads();", *v_load_lines, "    __syncthreads();"]),
        "    if (tile_valid0) {",
        "      const float alpha0 = (l0 > 0.0f && isfinite(m0)) ? expf(m0 - m0_new) : 0.0f;",
        "      if (alpha0 != 1.0f) {",
        "        #pragma unroll",
        f"        for (int nt = 0; nt < {n_v8_tiles}; ++nt) {{ o_acc[nt][0] *= alpha0; o_acc[nt][1] *= alpha0; }}",
        "      }",
        "      l0 = l0 * alpha0 + psum0;",
        "      m0 = m0_new;",
        "    }",
        "    if (tile_valid1) {",
        "      const float alpha1 = (l1 > 0.0f && isfinite(m1)) ? expf(m1 - m1_new) : 0.0f;",
        "      if (alpha1 != 1.0f) {",
        "        #pragma unroll",
        f"        for (int nt = 0; nt < {n_v8_tiles}; ++nt) {{ o_acc[nt][2] *= alpha1; o_acc[nt][3] *= alpha1; }}",
        "      }",
        "      l1 = l1 * alpha1 + psum1;",
        "      m1 = m1_new;",
        "    }",
        "    #pragma unroll",
        f"    for (int k_sl = 0; k_sl < {n_k16_tiles}; ++k_sl) {{",
        "      const int idx0 = (2 * k_sl + 0) * 2;",
        "      const int idx1 = (2 * k_sl + 1) * 2;",
        "      const unsigned int pa0 = _attn_pack_f16x2(s0[idx0 + 0], s0[idx0 + 1]);",
        "      const unsigned int pa1 = _attn_pack_f16x2(s1[idx0 + 0], s1[idx0 + 1]);",
        "      const unsigned int pa2 = _attn_pack_f16x2(s0[idx1 + 0], s0[idx1 + 1]);",
        "      const unsigned int pa3 = _attn_pack_f16x2(s1[idx1 + 0], s1[idx1 + 1]);",
        "      const int vr0 = k_sl * 16 + t * 2;",
        "      const int vr1 = k_sl * 16 + t * 2 + 8;",
        "      #pragma unroll",
        f"      for (int nt = 0; nt < {n_v8_tiles}; ++nt) {{",
        "        const int vd = nt * 8 + g;",
        f"        const unsigned int vb0 = static_cast<unsigned int>(sV_u16[(vr0 + 0) * {d_pad} + vd])",
        f"                               | (static_cast<unsigned int>(sV_u16[(vr0 + 1) * {d_pad} + vd]) << 16);",
        f"        const unsigned int vb1 = static_cast<unsigned int>(sV_u16[(vr1 + 0) * {d_pad} + vd])",
        f"                               | (static_cast<unsigned int>(sV_u16[(vr1 + 1) * {d_pad} + vd]) << 16);",
        "        asm volatile(",
        '          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "',
        '          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"',
        '          : "+f"(o_acc[nt][0]), "+f"(o_acc[nt][1]), "+f"(o_acc[nt][2]), "+f"(o_acc[nt][3])',
        '          : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1));',
        "      }",
        "    }",
        "    __syncthreads();",
        "  }",
        "  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;",
        "  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;",
        "  #pragma unroll",
        f"  for (int nt = 0; nt < {n_v8_tiles}; ++nt) {{",
        "    const int d0 = nt * 8 + t * 2;",
        *store_o_lines,
        "  }",
        "}",
        "",
    ]
    return lines


def _emit_attention_kernel(
    graph: Graph, node: Node, *, device_profile: DeviceProfile | None = None
) -> list[str]:
    res = dispatch_attention(graph, node, device_profile=device_profile)
    cfg = res.config
    d = cfg.head_dim
    causal = res.causal
    causal_offset = res.causal_offset
    if res.precision == "tf32":
        return _emit_attention_tf32_kernel(
            cuda_kernel_name(node.id),
            d,
            causal=causal,
            causal_offset=causal_offset,
            config=cfg,
        )
    if res.precision == "fp16":
        return _emit_attention_fp16_kernel(
            cuda_kernel_name(node.id),
            d,
            causal=causal,
            fp16_io=(res.io_dtype == "float16"),
            causal_offset=causal_offset,
            config=cfg,
        )
    br, bc, num_warps, use_swizzle = (cfg.br, cfg.bc, cfg.num_warps, cfg.use_xor_swizzle)
    rows_per_warp = br // num_warps
    d_per_lane = d // 32
    threads = num_warps * 32
    d_pad = d + 4
    k_cols = bc if use_swizzle else bc + 4
    separate_kv = (br * d_pad + d * k_cols + bc * d_pad) * 4 <= 49_152
    kv_floats_max = max(d * k_cols, bc * d_pad)
    q_f4_total = (br * d) // 4
    kv_f4_total = (bc * d) // 4
    has_offset = causal_offset is not None
    sig_extra = ", int causal_offset" if has_offset else ""

    lines = [
        f'extern "C" __global__ void {cuda_kernel_name(node.id)}(',
        "    const float* Q, const float* K, const float* V, float* O,",
        f"    int bh, int sq, int sk, int scale_bits{sig_extra}) {{",
        "  const int bh_idx = blockIdx.y;",
        f"  const int q_start = blockIdx.x * {br};",
        "  const int tid = threadIdx.x;",
        "  if (bh_idx >= bh) {",
        "    return;",
        "  }",
        "  const float scale = __int_as_float(scale_bits);",
        f"  const int q_base = bh_idx * sq * {d};",
        "  if (sk <= 0) {",
        "    const int warp_id = tid >> 5;",
        "    const int lane = tid & 31;",
        "    #pragma unroll",
        f"    for (int r = 0; r < {rows_per_warp}; ++r) {{",
        f"      const int gq = q_start + warp_id * {rows_per_warp} + r;",
        "      if (gq < sq) {",
        "        #pragma unroll",
        f"        for (int c = 0; c < {d_per_lane}; ++c) {{",
        f"          O[q_base + gq * {d} + lane + c * 32] = 0.0f;",
        "        }",
        "      }",
        "    }",
        "    return;",
        "  }",
    ]
    if separate_kv:
        lines.extend(
            [
                f"  __align__(16) __shared__ float sQ[{br}][{d_pad}];",
                f"  __align__(16) __shared__ float sK_T[{d}][{k_cols}];",
                f"  __align__(16) __shared__ float sV[{bc}][{d_pad}];",
            ]
        )
    else:
        lines.extend(
            [
                f"  __align__(16) __shared__ float sQ[{br}][{d_pad}];",
                f"  __align__(16) __shared__ float sKV_raw[{kv_floats_max}];",
                f"  float (*sK_T)[{k_cols}] = reinterpret_cast<float (*)[{k_cols}]>(sKV_raw);",
                f"  float (*sV)[{d_pad}] = reinterpret_cast<float (*)[{d_pad}]>(sKV_raw);",
            ]
        )

    lines.extend(
        [
            f"  const int kv_base = bh_idx * sk * {d};",
            "  const bool q_vec = (reinterpret_cast<unsigned long long>(Q + q_base) & 15ULL) == 0ULL;",
            "  const bool k_vec = (reinterpret_cast<unsigned long long>(K + kv_base) & 15ULL) == 0ULL;",
            "  const bool v_vec = (reinterpret_cast<unsigned long long>(V + kv_base) & 15ULL) == 0ULL;",
            f"  for (int idx4 = tid; idx4 < {q_f4_total}; idx4 += {threads}) {{",
            f"    const int qr = idx4 / {d // 4};",
            f"    const int qd4 = (idx4 % {d // 4}) * 4;",
            "    const int gq = q_start + qr;",
            "    float4 qv;",
            "    if (gq < sq) {",
            f"      const float* qp = &Q[q_base + gq * {d} + qd4];",
            "      if (q_vec) {",
            "        qv = *reinterpret_cast<const float4*>(qp);",
            "      } else {",
            "        qv = make_float4(qp[0], qp[1], qp[2], qp[3]);",
            "      }",
            "    } else {",
            "      qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);",
            "    }",
            "    *reinterpret_cast<float4*>(&sQ[qr][qd4]) = qv;",
            "  }",
            "  __syncthreads();",
            "  const int warp_id = tid >> 5;",
            "  const int lane = tid & 31;",
            f"  float m_i[{rows_per_warp}];",
            f"  float l_i[{rows_per_warp}];",
            f"  float o_acc[{rows_per_warp}][{d_per_lane}];",
            "  #pragma unroll",
            f"  for (int r = 0; r < {rows_per_warp}; ++r) {{",
            "    m_i[r] = __int_as_float(0xff800000);",
            "    l_i[r] = 0.0f;",
            "    #pragma unroll",
            f"    for (int c = 0; c < {d_per_lane}; ++c) {{",
            "      o_acc[r][c] = 0.0f;",
            "    }",
            "  }",
        ]
    )

    if causal:
        lines.extend(
            [
                f"  const int q_max_row = ((q_start + {br - 1}) < (sq - 1)) ? (q_start + {br - 1}) : (sq - 1);",
                f"  const int max_k_valid = {_attn_max_k_valid_expr(has_offset=has_offset)};",
                f"  const int num_k_tiles = (max_k_valid + {bc - 1}) / {bc};",
            ]
        )
    else:
        lines.append(f"  const int num_k_tiles = (sk + {bc - 1}) / {bc};")

    shift = 2 if d == 32 else (1 if d == 64 else 0)
    k_store_col = f"(kc ^ (((kd4 >> 2) << {shift}) & {bc - 1}))" if use_swizzle else "kc"
    k_read_col0 = f"(jc0 ^ (((kk >> 2) << {shift}) & {bc - 1}))" if use_swizzle else "jc0"
    k_read_col1 = f"(jc1 ^ (((kk >> 2) << {shift}) & {bc - 1}))" if use_swizzle else "jc1"

    v_load_lines = [
        f"    for (int idx4 = tid; idx4 < {kv_f4_total}; idx4 += {threads}) {{",
        f"      const int vc = idx4 / {d // 4};",
        f"      const int vd4 = (idx4 % {d // 4}) * 4;",
        "      const int gv = k_start + vc;",
        "      float4 vv;",
        "      if (gv < sk) {",
        f"        const float* vp = &V[kv_base + gv * {d} + vd4];",
        "        if (v_vec) {",
        "          vv = *reinterpret_cast<const float4*>(vp);",
        "        } else {",
        "          vv = make_float4(vp[0], vp[1], vp[2], vp[3]);",
        "        }",
        "      } else {",
        "        vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);",
        "      }",
        "      *reinterpret_cast<float4*>(&sV[vc][vd4]) = vv;",
        "    }",
    ]

    lines.extend(
        [
            "  for (int kt = 0; kt < num_k_tiles; ++kt) {",
            f"    const int k_start = kt * {bc};",
            f"    const int tile_k = ((sk - k_start) < {bc}) ? (sk - k_start) : {bc};",
            f"    for (int idx4 = tid; idx4 < {kv_f4_total}; idx4 += {threads}) {{",
            f"      const int kc = idx4 / {d // 4};",
            f"      const int kd4 = (idx4 % {d // 4}) * 4;",
            "      const int gk = k_start + kc;",
            "      float4 kv;",
            "      if (gk < sk) {",
            f"        const float* kp = &K[kv_base + gk * {d} + kd4];",
            "        if (k_vec) {",
            "          kv = *reinterpret_cast<const float4*>(kp);",
            "        } else {",
            "          kv = make_float4(kp[0], kp[1], kp[2], kp[3]);",
            "        }",
            "      } else {",
            "        kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);",
            "      }",
            f"      const int col_k = {k_store_col};",
            "      sK_T[kd4 + 0][col_k] = kv.x;",
            "      sK_T[kd4 + 1][col_k] = kv.y;",
            "      sK_T[kd4 + 2][col_k] = kv.z;",
            "      sK_T[kd4 + 3][col_k] = kv.w;",
            "    }",
        ]
    )
    if separate_kv:
        lines.extend(v_load_lines)
    lines.append("    __syncthreads();")

    if bc == 32:
        k_read_32 = f"(lane ^ (((kk >> 2) << {shift}) & 31))" if use_swizzle else "lane"
        lines.extend(
            [
                f"    float s_acc[{rows_per_warp}];",
                "    #pragma unroll",
                f"    for (int r = 0; r < {rows_per_warp}; ++r) {{ s_acc[r] = 0.0f; }}",
                "    if (lane < tile_k) {",
                f"      const int qr_base = warp_id * {rows_per_warp};",
                "      #pragma unroll 4",
                f"      for (int kk = 0; kk < {d}; ++kk) {{",
                f"        const float kv = sK_T[kk][{k_read_32}];",
                "        #pragma unroll",
                f"        for (int r = 0; r < {rows_per_warp}; ++r) {{",
                "          s_acc[r] += sQ[qr_base + r][kk] * kv;",
                "        }",
                "      }",
                "    }",
                f"    float m_new_arr[{rows_per_warp}];",
                f"    float my_p_arr[{rows_per_warp}];",
                f"    float p_sum_arr[{rows_per_warp}];",
                f"    bool has_valid_arr[{rows_per_warp}];",
                "    const int gj = k_start + lane;",
                "    #pragma unroll",
                f"    for (int r = 0; r < {rows_per_warp}; ++r) {{",
                f"      const int gq = q_start + warp_id * {rows_per_warp} + r;",
                f"      const bool key_valid = (gq < sq) && (lane < tile_k) && ({_attn_causal_mask_expr('gj', 'gq', causal=causal, has_offset=has_offset)});",
                "      const float s_val = key_valid ? (s_acc[r] * scale) : __int_as_float(0xff800000);",
                "      const float any_valid = _attn_warp_sum_all(key_valid ? 1.0f : 0.0f);",
                "      has_valid_arr[r] = any_valid > 0.0f;",
                "      if (gq < sq && any_valid > 0.0f) {",
                "        const float block_max = _attn_warp_max_all(s_val);",
                "        const float m_new = fmaxf(m_i[r], block_max);",
                "        m_new_arr[r] = m_new;",
                "        const float p = (key_valid && isfinite(m_new) && (isfinite(s_val) || s_val > 0.0f))",
                "                            ? expf(s_val - m_new)",
                "                            : ((key_valid && s_val == m_new) ? 1.0f : 0.0f);",
                "        my_p_arr[r] = p;",
                "        p_sum_arr[r] = _attn_warp_sum_all(p);",
                "      } else {",
                "        my_p_arr[r] = 0.0f;",
                "      }",
                "    }",
            ]
        )
        if not separate_kv:
            lines.append("    __syncthreads();")
            lines.extend(v_load_lines)
            lines.append("    __syncthreads();")
        lines.extend(
            [
                "    #pragma unroll",
                f"    for (int r = 0; r < {rows_per_warp}; ++r) {{",
                f"      const int gq = q_start + warp_id * {rows_per_warp} + r;",
                "      if (gq < sq && has_valid_arr[r]) {",
                "        const float m_new = m_new_arr[r];",
                "        const float alpha = (l_i[r] > 0.0f && isfinite(m_i[r])) ? expf(m_i[r] - m_new) : 0.0f;",
                "        if (alpha != 1.0f) {",
                "          #pragma unroll",
                f"          for (int c = 0; c < {d_per_lane}; ++c) {{ o_acc[r][c] *= alpha; }}",
                "        }",
                "        l_i[r] = l_i[r] * alpha + p_sum_arr[r];",
                "        m_i[r] = m_new;",
                "      }",
                "    }",
                "    for (int jc = 0; jc < tile_k; ++jc) {",
                f"      float v_reg[{d_per_lane}];",
                "      #pragma unroll",
                f"      for (int c = 0; c < {d_per_lane}; ++c) {{ v_reg[c] = sV[jc][lane + c * 32]; }}",
                "      #pragma unroll",
                f"      for (int r = 0; r < {rows_per_warp}; ++r) {{",
                "        const float pj = __shfl_sync(0xffffffffu, my_p_arr[r], jc);",
                "        if (has_valid_arr[r]) {",
                "          #pragma unroll",
                f"          for (int c = 0; c < {d_per_lane}; ++c) {{ o_acc[r][c] += pj * v_reg[c]; }}",
                "        }",
                "      }",
                "    }",
            ]
        )
    else:  # bc == 64
        lines.extend(
            [
                f"    float s0_acc[{rows_per_warp}];",
                f"    float s1_acc[{rows_per_warp}];",
                "    #pragma unroll",
                f"    for (int r = 0; r < {rows_per_warp}; ++r) {{ s0_acc[r] = 0.0f; s1_acc[r] = 0.0f; }}",
                "    const int jc0 = lane;",
                "    const int jc1 = lane + 32;",
                f"    const int qr_base = warp_id * {rows_per_warp};",
                "    #pragma unroll 4",
                f"    for (int kk = 0; kk < {d}; ++kk) {{",
                f"      const float k0 = (jc0 < tile_k) ? sK_T[kk][{k_read_col0}] : 0.0f;",
                f"      const float k1 = (jc1 < tile_k) ? sK_T[kk][{k_read_col1}] : 0.0f;",
                "      #pragma unroll",
                f"      for (int r = 0; r < {rows_per_warp}; ++r) {{",
                "        const float qv = sQ[qr_base + r][kk];",
                "        s0_acc[r] += qv * k0;",
                "        s1_acc[r] += qv * k1;",
                "      }",
                "    }",
                f"    float m_new_arr[{rows_per_warp}];",
                f"    float my_p0_arr[{rows_per_warp}];",
                f"    float my_p1_arr[{rows_per_warp}];",
                f"    float p_sum_arr[{rows_per_warp}];",
                f"    bool has_valid_arr[{rows_per_warp}];",
                "    const int gj0 = k_start + jc0;",
                "    const int gj1 = k_start + jc1;",
                "    #pragma unroll",
                f"    for (int r = 0; r < {rows_per_warp}; ++r) {{",
                "      const int gq = q_start + qr_base + r;",
                f"      const bool v0 = (gq < sq) && (jc0 < tile_k) && ({_attn_causal_mask_expr('gj0', 'gq', causal=causal, has_offset=has_offset)});",
                f"      const bool v1 = (gq < sq) && (jc1 < tile_k) && ({_attn_causal_mask_expr('gj1', 'gq', causal=causal, has_offset=has_offset)});",
                "      const float sv0 = v0 ? (s0_acc[r] * scale) : __int_as_float(0xff800000);",
                "      const float sv1 = v1 ? (s1_acc[r] * scale) : __int_as_float(0xff800000);",
                "      const float any_valid = _attn_warp_sum_all((v0 ? 1.0f : 0.0f) + (v1 ? 1.0f : 0.0f));",
                "      has_valid_arr[r] = any_valid > 0.0f;",
                "      if (gq < sq && any_valid > 0.0f) {",
                "        const float block_max = _attn_warp_max_all(fmaxf(sv0, sv1));",
                "        const float m_new = fmaxf(m_i[r], block_max);",
                "        m_new_arr[r] = m_new;",
                "        const float p0 = (v0 && isfinite(m_new) && (isfinite(sv0) || sv0 > 0.0f))",
                "                             ? expf(sv0 - m_new)",
                "                             : ((v0 && sv0 == m_new) ? 1.0f : 0.0f);",
                "        const float p1 = (v1 && isfinite(m_new) && (isfinite(sv1) || sv1 > 0.0f))",
                "                             ? expf(sv1 - m_new)",
                "                             : ((v1 && sv1 == m_new) ? 1.0f : 0.0f);",
                "        my_p0_arr[r] = p0;",
                "        my_p1_arr[r] = p1;",
                "        p_sum_arr[r] = _attn_warp_sum_all(p0 + p1);",
                "      } else {",
                "        my_p0_arr[r] = 0.0f;",
                "        my_p1_arr[r] = 0.0f;",
                "      }",
                "    }",
            ]
        )
        if not separate_kv:
            lines.append("    __syncthreads();")
            lines.extend(v_load_lines)
            lines.append("    __syncthreads();")
        lines.extend(
            [
                "    #pragma unroll",
                f"    for (int r = 0; r < {rows_per_warp}; ++r) {{",
                "      const int gq = q_start + qr_base + r;",
                "      if (gq < sq && has_valid_arr[r]) {",
                "        const float m_new = m_new_arr[r];",
                "        const float alpha = (l_i[r] > 0.0f && isfinite(m_i[r])) ? expf(m_i[r] - m_new) : 0.0f;",
                "        if (alpha != 1.0f) {",
                "          #pragma unroll",
                f"          for (int c = 0; c < {d_per_lane}; ++c) {{ o_acc[r][c] *= alpha; }}",
                "        }",
                "        l_i[r] = l_i[r] * alpha + p_sum_arr[r];",
                "        m_i[r] = m_new;",
                "      }",
                "    }",
                "    const int part0 = (tile_k < 32) ? tile_k : 32;",
                "    for (int jc = 0; jc < part0; ++jc) {",
                f"      float v_reg[{d_per_lane}];",
                "      #pragma unroll",
                f"      for (int c = 0; c < {d_per_lane}; ++c) {{ v_reg[c] = sV[jc][lane + c * 32]; }}",
                "      #pragma unroll",
                f"      for (int r = 0; r < {rows_per_warp}; ++r) {{",
                "        const float pj = __shfl_sync(0xffffffffu, my_p0_arr[r], jc);",
                "        if (has_valid_arr[r]) {",
                "          #pragma unroll",
                f"          for (int c = 0; c < {d_per_lane}; ++c) {{ o_acc[r][c] += pj * v_reg[c]; }}",
                "        }",
                "      }",
                "    }",
                "    for (int jc = 32; jc < tile_k; ++jc) {",
                f"      float v_reg[{d_per_lane}];",
                "      #pragma unroll",
                f"      for (int c = 0; c < {d_per_lane}; ++c) {{ v_reg[c] = sV[jc][lane + c * 32]; }}",
                "      #pragma unroll",
                f"      for (int r = 0; r < {rows_per_warp}; ++r) {{",
                "        const float pj = __shfl_sync(0xffffffffu, my_p1_arr[r], jc - 32);",
                "        if (has_valid_arr[r]) {",
                "          #pragma unroll",
                f"          for (int c = 0; c < {d_per_lane}; ++c) {{ o_acc[r][c] += pj * v_reg[c]; }}",
                "        }",
                "      }",
                "    }",
            ]
        )

    lines.extend(
        [
            "    __syncthreads();",
            "  }",
            "  #pragma unroll",
            f"  for (int r = 0; r < {rows_per_warp}; ++r) {{",
            f"    const int gq = q_start + warp_id * {rows_per_warp} + r;",
            "    if (gq < sq) {",
            "      const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;",
            "      #pragma unroll",
            f"      for (int c = 0; c < {d_per_lane}; ++c) {{",
            f"        O[q_base + gq * {d} + lane + c * 32] = o_acc[r][c] * inv_l;",
            "      }",
            "    }",
            "  }",
            "}",
            "",
        ]
    )
    return lines


CUSTOM_KERNEL_OPS = frozenset({Op.FUSED, Op.SOFTMAX, Op.LAYERNORM, Op.SUM, Op.ATTENTION})
GEMM_TILE_SIZE = 16
GEMM_REG_BM = 64
GEMM_REG_BN = 64
GEMM_REG_BK = 16
GEMM_REG_TM = 4
GEMM_REG_TN = 4
GEMM_REG_LARGE_BM = 128
GEMM_REG_LARGE_BN = 64
GEMM_REG_LARGE_TM = 8
GEMM_REG_LARGE_TN = 8
GEMM_REG_LARGE_BX = GEMM_REG_LARGE_BN // GEMM_REG_LARGE_TN
GEMM_REG_LARGE_BY = GEMM_REG_LARGE_BM // GEMM_REG_LARGE_TM


def _use_large_fp32_tiled_reg(m: int, k: int, n: int) -> bool:
    """Use the 128x64 8x8 CTA once M fills a full GROUP_M=4 strip, K >= 256, and grid >= 32."""

    if m < 4 * GEMM_REG_LARGE_BM or n < 4 * GEMM_REG_LARGE_BN or k < 256:
        return False
    return math.ceil(m / GEMM_REG_LARGE_BM) * math.ceil(n / GEMM_REG_LARGE_BN) >= 32


def _emit_matmul_naive_kernel(graph: Graph, node: Node) -> list[str]:
    cuda_type = _cuda_type(graph.node(node.inputs[0]).output_type.dtype)
    return [
        f'extern "C" __global__ void {cuda_kernel_name(node.id)}(',
        f"    const {cuda_type}* a, const {cuda_type}* b, {cuda_type}* c, int m, int k, int n) {{",
        "  const int row = blockIdx.y * blockDim.y + threadIdx.y;",
        "  const int col = blockIdx.x * blockDim.x + threadIdx.x;",
        "  if (row < m && col < n) {",
        f"    {cuda_type} acc = static_cast<{cuda_type}>(0);",
        "    for (int kk = 0; kk < k; ++kk) {",
        "      acc += a[row * k + kk] * b[kk * n + col];",
        "    }",
        "    c[row * n + col] = acc;",
        "  }",
        "}",
        "",
    ]


def _emit_matmul_tiled_kernel(graph: Graph, node: Node) -> list[str]:
    cuda_type = _cuda_type(graph.node(node.inputs[0]).output_type.dtype)
    tile = GEMM_TILE_SIZE
    return [
        f'extern "C" __global__ void {cuda_kernel_name(node.id)}(',
        f"    const {cuda_type}* a, const {cuda_type}* b, {cuda_type}* c, int m, int k, int n) {{",
        f"  __shared__ {cuda_type} tile_a[{tile}][{tile}];",
        f"  __shared__ {cuda_type} tile_b[{tile}][{tile}];",
        f"  const int row = blockIdx.y * {tile} + threadIdx.y;",
        f"  const int col = blockIdx.x * {tile} + threadIdx.x;",
        f"  {cuda_type} acc = static_cast<{cuda_type}>(0);",
        f"  const int num_tiles = (k + {tile - 1}) / {tile};",
        "  for (int t = 0; t < num_tiles; ++t) {",
        f"    const int a_col = t * {tile} + threadIdx.x;",
        f"    const int b_row = t * {tile} + threadIdx.y;",
        f"    tile_a[threadIdx.y][threadIdx.x] = (row < m && a_col < k) ? a[row * k + a_col] : static_cast<{cuda_type}>(0);",
        f"    tile_b[threadIdx.y][threadIdx.x] = (b_row < k && col < n) ? b[b_row * n + col] : static_cast<{cuda_type}>(0);",
        "    __syncthreads();",
        "    #pragma unroll",
        f"    for (int kk = 0; kk < {tile}; ++kk) {{",
        "      acc += tile_a[threadIdx.y][kk] * tile_b[kk][threadIdx.x];",
        "    }",
        "    __syncthreads();",
        "  }",
        "  if (row < m && col < n) {",
        "    c[row * n + col] = acc;",
        "  }",
        "}",
        "",
    ]


def _emit_float4_load_helpers() -> tuple[list[str], list[str]]:
    return (
        [
            "      const int ga_col = k_base + a_col_off;",
            "      if (a_vec && ga_row < m && ga_col + 3 < k) {",
            "        va = *reinterpret_cast<const float4*>(&a[ga_row * k + ga_col]);",
            "      } else {",
            "        va.x = (ga_row < m && ga_col + 0 < k) ? a[ga_row * k + ga_col + 0] : 0.0f;",
            "        va.y = (ga_row < m && ga_col + 1 < k) ? a[ga_row * k + ga_col + 1] : 0.0f;",
            "        va.z = (ga_row < m && ga_col + 2 < k) ? a[ga_row * k + ga_col + 2] : 0.0f;",
            "        va.w = (ga_row < m && ga_col + 3 < k) ? a[ga_row * k + ga_col + 3] : 0.0f;",
            "      }",
            "      const int gb_row = k_base + b_row_off;",
            "      if (b_vec && gb_row < k && gb_col + 3 < n) {",
            "        vb = *reinterpret_cast<const float4*>(&b[gb_row * n + gb_col]);",
            "      } else {",
            "        vb.x = (gb_row < k && gb_col + 0 < n) ? b[gb_row * n + gb_col + 0] : 0.0f;",
            "        vb.y = (gb_row < k && gb_col + 1 < n) ? b[gb_row * n + gb_col + 1] : 0.0f;",
            "        vb.z = (gb_row < k && gb_col + 2 < n) ? b[gb_row * n + gb_col + 2] : 0.0f;",
            "        vb.w = (gb_row < k && gb_col + 3 < n) ? b[gb_row * n + gb_col + 3] : 0.0f;",
            "      }",
        ],
        [
            "      tile_a[{buf}][a_col_off + 0][a_swz] = va.x;",
            "      tile_a[{buf}][a_col_off + 1][a_swz] = va.y;",
            "      tile_a[{buf}][a_col_off + 2][a_swz] = va.z;",
            "      tile_a[{buf}][a_col_off + 3][a_swz] = va.w;",
            "      *reinterpret_cast<float4*>(&tile_b[{buf}][b_row_off][b_col_off]) = vb;",
        ],
    )


def _emit_matmul_fp32_reg_128x64(node: Node) -> list[str]:
    """Emit Stage 1E 128x64 CTA / 8x8 register-blocked FP32 GEMM with GROUP_M=4 L2 swizzle."""

    bm, bn, bk = GEMM_REG_LARGE_BM, GEMM_REG_LARGE_BN, GEMM_REG_BK
    tm, tn = GEMM_REG_LARGE_TM, GEMM_REG_LARGE_TN
    return [
        f'extern "C" __global__ void {cuda_kernel_name(node.id)}(',
        "    const float* a, const float* b, float* c, int m, int k, int n) {",
        f"  __align__(16) __shared__ float tile_a[2][{bk}][{bm + 4}];",
        f"  __align__(16) __shared__ float tile_b[2][{bk}][{bn + 4}];",
        f"  const int tid = threadIdx.y * {GEMM_REG_LARGE_BX} + threadIdx.x;",
        "  const int gid = blockIdx.y * gridDim.x + blockIdx.x;",
        "  const int group_m = 4;",
        "  const int group_width = group_m * gridDim.x;",
        "  const int group_id = gid / group_width;",
        "  const int first_m = group_id * group_m;",
        "  const int rem_m = gridDim.y - first_m;",
        "  const int cur_group_m = rem_m < group_m ? rem_m : group_m;",
        "  const int in_group = gid - group_id * group_width;",
        "  const int tile_y = first_m + (in_group % cur_group_m);",
        "  const int tile_x = in_group / cur_group_m;",
        f"  const int row_base = tile_y * {bm};",
        f"  const int col_base = tile_x * {bn};",
        f"  float acc[{tm}][{tn}];",
        "  #pragma unroll",
        f"  for (int i = 0; i < {tm}; ++i) {{",
        "    #pragma unroll",
        f"    for (int j = 0; j < {tn}; ++j) {{",
        "      acc[i][j] = 0.0f;",
        "    }",
        "  }",
        "  const int a_r0 = tid >> 2;",
        "  const int a_col_off = (tid & 3) * 4;",
        "  const bool a_vec = (k & 3) == 0 && (reinterpret_cast<unsigned long long>(a) & 15ULL) == 0ULL;",
        "  const int b_r0 = tid >> 4;",
        "  const int b_col_off = (tid & 15) * 4;",
        "  const int gb_col = col_base + b_col_off;",
        "  const bool b_vec = (n & 3) == 0 && (reinterpret_cast<unsigned long long>(b) & 15ULL) == 0ULL;",
        "  const bool c_vec = (n & 3) == 0 && (reinterpret_cast<unsigned long long>(c) & 15ULL) == 0ULL;",
        "  const int ty0 = threadIdx.y * 4;",
        "  const int ty1 = ty0 + 64;",
        "  const int tx0 = threadIdx.x * 4;",
        "  const int tx1 = tx0 + 32;",
        "  auto load_tile = [&](float4 va[4], float4 vb[2], int k_base) {",
        "    const int ga_col = k_base + a_col_off;",
        "    #pragma unroll",
        "    for (int s = 0; s < 4; ++s) {",
        "      const int ga_row = row_base + a_r0 + s * 32;",
        "      if (a_vec && ga_row < m && ga_col + 3 < k) {",
        "        va[s] = *reinterpret_cast<const float4*>(&a[ga_row * k + ga_col]);",
        "      } else {",
        "        va[s].x = (ga_row < m && ga_col + 0 < k) ? a[ga_row * k + ga_col + 0] : 0.0f;",
        "        va[s].y = (ga_row < m && ga_col + 1 < k) ? a[ga_row * k + ga_col + 1] : 0.0f;",
        "        va[s].z = (ga_row < m && ga_col + 2 < k) ? a[ga_row * k + ga_col + 2] : 0.0f;",
        "        va[s].w = (ga_row < m && ga_col + 3 < k) ? a[ga_row * k + ga_col + 3] : 0.0f;",
        "      }",
        "    }",
        "    #pragma unroll",
        "    for (int s = 0; s < 2; ++s) {",
        "      const int gb_row = k_base + b_r0 + s * 8;",
        "      if (b_vec && gb_row < k && gb_col + 3 < n) {",
        "        vb[s] = *reinterpret_cast<const float4*>(&b[gb_row * n + gb_col]);",
        "      } else {",
        "        vb[s].x = (gb_row < k && gb_col + 0 < n) ? b[gb_row * n + gb_col + 0] : 0.0f;",
        "        vb[s].y = (gb_row < k && gb_col + 1 < n) ? b[gb_row * n + gb_col + 1] : 0.0f;",
        "        vb[s].z = (gb_row < k && gb_col + 2 < n) ? b[gb_row * n + gb_col + 2] : 0.0f;",
        "        vb[s].w = (gb_row < k && gb_col + 3 < n) ? b[gb_row * n + gb_col + 3] : 0.0f;",
        "      }",
        "    }",
        "  };",
        "  auto store_tile = [&](int buf, const float4 va[4], const float4 vb[2]) {",
        "    #pragma unroll",
        "    for (int s = 0; s < 4; ++s) {",
        "      const int a_row_off = a_r0 + s * 32;",
        "      const int a_swz = a_row_off ^ (a_col_off & 8);",
        "      tile_a[buf][a_col_off + 0][a_swz] = va[s].x;",
        "      tile_a[buf][a_col_off + 1][a_swz] = va[s].y;",
        "      tile_a[buf][a_col_off + 2][a_swz] = va[s].z;",
        "      tile_a[buf][a_col_off + 3][a_swz] = va[s].w;",
        "    }",
        "    #pragma unroll",
        "    for (int s = 0; s < 2; ++s) {",
        "      *reinterpret_cast<float4*>(&tile_b[buf][b_r0 + s * 8][b_col_off]) = vb[s];",
        "    }",
        "  };",
        f"  const int num_tiles = (k + {bk - 1}) / {bk};",
        "  if (num_tiles > 0) {",
        "    {",
        "      float4 va[4];",
        "      float4 vb[2];",
        "      load_tile(va, vb, 0);",
        "      store_tile(0, va, vb);",
        "    }",
        "    __syncthreads();",
        "    for (int t = 0; t < num_tiles; ++t) {",
        "      const int read_buf = t & 1;",
        "      const int write_buf = read_buf ^ 1;",
        "      const bool has_next = (t + 1) < num_tiles;",
        "      float4 va[4];",
        "      float4 vb[2];",
        "      if (has_next) {",
        f"        load_tile(va, vb, (t + 1) * {bk});",
        "      }",
        "      #pragma unroll",
        f"      for (int kk = 0; kk < {bk}; ++kk) {{",
        "        const float4 ra0 = *reinterpret_cast<const float4*>(&tile_a[read_buf][kk][ty0 ^ (kk & 8)]);",
        "        const float4 ra1 = *reinterpret_cast<const float4*>(&tile_a[read_buf][kk][ty1 ^ (kk & 8)]);",
        "        const float4 rb0 = *reinterpret_cast<const float4*>(&tile_b[read_buf][kk][tx0]);",
        "        const float4 rb1 = *reinterpret_cast<const float4*>(&tile_b[read_buf][kk][tx1]);",
        "        const float a_frag[8] = {ra0.x, ra0.y, ra0.z, ra0.w, ra1.x, ra1.y, ra1.z, ra1.w};",
        "        const float b_frag[8] = {rb0.x, rb0.y, rb0.z, rb0.w, rb1.x, rb1.y, rb1.z, rb1.w};",
        "        #pragma unroll",
        "        for (int i = 0; i < 8; ++i) {",
        "          #pragma unroll",
        "          for (int j = 0; j < 8; ++j) {",
        "            acc[i][j] += a_frag[i] * b_frag[j];",
        "          }",
        "        }",
        "      }",
        "      if (has_next) {",
        "        store_tile(write_buf, va, vb);",
        "        __syncthreads();",
        "      }",
        "    }",
        "  }",
        "  #pragma unroll",
        "  for (int mi = 0; mi < 2; ++mi) {",
        "    const int m_off = (mi == 0) ? ty0 : ty1;",
        "    #pragma unroll",
        "    for (int i = 0; i < 4; ++i) {",
        "      const int out_row = row_base + m_off + i;",
        "      if (out_row < m) {",
        "        #pragma unroll",
        "        for (int nj = 0; nj < 2; ++nj) {",
        "          const int n_off = (nj == 0) ? tx0 : tx1;",
        "          const int out_col = col_base + n_off;",
        "          if (c_vec && out_col + 3 < n) {",
        "            *reinterpret_cast<float4*>(&c[out_row * n + out_col]) = make_float4(",
        "                acc[mi * 4 + i][nj * 4 + 0], acc[mi * 4 + i][nj * 4 + 1],",
        "                acc[mi * 4 + i][nj * 4 + 2], acc[mi * 4 + i][nj * 4 + 3]);",
        "          } else {",
        "            #pragma unroll",
        "            for (int j = 0; j < 4; ++j) {",
        "              if (out_col + j < n) {",
        "                c[out_row * n + out_col + j] = acc[mi * 4 + i][nj * 4 + j];",
        "              }",
        "            }",
        "          }",
        "        }",
        "      }",
        "    }",
        "  }",
        "}",
        "",
    ]


def _emit_matmul_fp32_reg_64x64(node: Node) -> list[str]:
    """Emit Stage 1D 64x64 CTA / 4x4 register-blocked FP32 GEMM for smaller or shallow grids."""

    bm, bn, bk = GEMM_REG_BM, GEMM_REG_BN, GEMM_REG_BK
    tm, tn = GEMM_REG_TM, GEMM_REG_TN
    t_dim = GEMM_TILE_SIZE
    load_regs, store_tmpl = _emit_float4_load_helpers()
    store_0 = [line.format(buf="0") for line in store_tmpl]
    store_write = [line.format(buf="write_buf") for line in store_tmpl]
    return [
        f'extern "C" __global__ void {cuda_kernel_name(node.id)}(',
        "    const float* a, const float* b, float* c, int m, int k, int n) {",
        f"  __align__(16) __shared__ float tile_a[2][{bk}][{bm + 4}];",
        f"  __align__(16) __shared__ float tile_b[2][{bk}][{bn + 4}];",
        f"  const int tid = threadIdx.y * {t_dim} + threadIdx.x;",
        f"  const int row_base = blockIdx.y * {bm};",
        f"  const int col_base = blockIdx.x * {bn};",
        f"  float acc[{tm}][{tn}];",
        "  #pragma unroll",
        f"  for (int i = 0; i < {tm}; ++i) {{",
        "    #pragma unroll",
        f"    for (int j = 0; j < {tn}; ++j) {{",
        "      acc[i][j] = 0.0f;",
        "    }",
        "  }",
        "  const int a_row_off = tid >> 2;",
        "  const int a_col_off = (tid & 3) * 4;",
        "  const int ga_row = row_base + a_row_off;",
        "  const bool a_vec = (k & 3) == 0 && (reinterpret_cast<unsigned long long>(a) & 15ULL) == 0ULL;",
        "  const int b_row_off = tid >> 4;",
        "  const int b_col_off = (tid & 15) * 4;",
        "  const int gb_col = col_base + b_col_off;",
        "  const bool b_vec = (n & 3) == 0 && (reinterpret_cast<unsigned long long>(b) & 15ULL) == 0ULL;",
        "  const bool c_vec = (n & 3) == 0 && (reinterpret_cast<unsigned long long>(c) & 15ULL) == 0ULL;",
        f"  const int ty4 = threadIdx.y * {tm};",
        f"  const int tx4 = threadIdx.x * {tn};",
        "  const int a_swz = a_row_off ^ (a_col_off & 8);",
        f"  const int num_tiles = (k + {bk - 1}) / {bk};",
        "  if (num_tiles > 0) {",
        "    {",
        "      const int k_base = 0;",
        "      float4 va;",
        "      float4 vb;",
        *load_regs,
        *store_0,
        "    }",
        "    __syncthreads();",
        "    for (int t = 0; t < num_tiles; ++t) {",
        "      const int read_buf = t & 1;",
        "      const int write_buf = read_buf ^ 1;",
        "      const bool has_next = (t + 1) < num_tiles;",
        "      float4 va;",
        "      float4 vb;",
        "      if (has_next) {",
        f"        const int k_base = (t + 1) * {bk};",
        *[f"  {line}" for line in load_regs],
        "      }",
        "      #pragma unroll",
        f"      for (int kk = 0; kk < {bk}; ++kk) {{",
        "        const float4 ra = *reinterpret_cast<const float4*>(&tile_a[read_buf][kk][ty4 ^ (kk & 8)]);",
        "        const float4 rb = *reinterpret_cast<const float4*>(&tile_b[read_buf][kk][tx4]);",
        "        acc[0][0] += ra.x * rb.x; acc[0][1] += ra.x * rb.y;",
        "        acc[0][2] += ra.x * rb.z; acc[0][3] += ra.x * rb.w;",
        "        acc[1][0] += ra.y * rb.x; acc[1][1] += ra.y * rb.y;",
        "        acc[1][2] += ra.y * rb.z; acc[1][3] += ra.y * rb.w;",
        "        acc[2][0] += ra.z * rb.x; acc[2][1] += ra.z * rb.y;",
        "        acc[2][2] += ra.z * rb.z; acc[2][3] += ra.z * rb.w;",
        "        acc[3][0] += ra.w * rb.x; acc[3][1] += ra.w * rb.y;",
        "        acc[3][2] += ra.w * rb.z; acc[3][3] += ra.w * rb.w;",
        "      }",
        "      if (has_next) {",
        *[f"  {line}" for line in store_write],
        "        __syncthreads();",
        "      }",
        "    }",
        "  }",
        "  const int out_col = col_base + tx4;",
        "  #pragma unroll",
        f"  for (int i = 0; i < {tm}; ++i) {{",
        "    const int out_row = row_base + ty4 + i;",
        "    if (out_row < m) {",
        "      if (c_vec && out_col + 3 < n) {",
        "        *reinterpret_cast<float4*>(&c[out_row * n + out_col]) =",
        "            make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);",
        "      } else {",
        "        #pragma unroll",
        f"        for (int j = 0; j < {tn}; ++j) {{",
        "          if (out_col + j < n) {",
        "            c[out_row * n + out_col + j] = acc[i][j];",
        "          }",
        "        }",
        "      }",
        "    }",
        "  }",
        "}",
        "",
    ]


def _emit_matmul_tiled_reg_kernel(graph: Graph, node: Node) -> list[str]:
    a_type = graph.node(node.inputs[0]).output_type
    cuda_type = _cuda_type(a_type.dtype)
    bk = GEMM_REG_BK
    if cuda_type == "float":
        m, k = a_type.shape
        n = graph.node(node.inputs[1]).output_type.shape[1]
        if _use_large_fp32_tiled_reg(m, k, n):
            return _emit_matmul_fp32_reg_128x64(node)
        return _emit_matmul_fp32_reg_64x64(node)
    tm, tn = 4, 4
    t_dim = GEMM_TILE_SIZE
    bm_d, bn_d = 64, 64
    return [
        f'extern "C" __global__ void {cuda_kernel_name(node.id)}(',
        f"    const {cuda_type}* a, const {cuda_type}* b, {cuda_type}* c, int m, int k, int n) {{",
        f"  __shared__ {cuda_type} tile_a[{bk}][{bm_d + 1}];",
        f"  __shared__ {cuda_type} tile_b[{bk}][{bn_d + 1}];",
        f"  const int tid = threadIdx.y * {t_dim} + threadIdx.x;",
        f"  const int row_base = blockIdx.y * {bm_d};",
        f"  const int col_base = blockIdx.x * {bn_d};",
        f"  {cuda_type} acc[{tm}][{tn}];",
        "  #pragma unroll",
        f"  for (int i = 0; i < {tm}; ++i) {{",
        "    #pragma unroll",
        f"    for (int j = 0; j < {tn}; ++j) {{",
        f"      acc[i][j] = static_cast<{cuda_type}>(0);",
        "    }",
        "  }",
        "  const int a_row_start = tid >> 4;",
        "  const int a_col_off = tid & 15;",
        "  const int b_row_start = tid >> 6;",
        "  const int b_col_off = tid & 63;",
        f"  const int num_tiles = (k + {bk - 1}) / {bk};",
        "  for (int t = 0; t < num_tiles; ++t) {",
        f"    const int k_base = t * {bk};",
        "    #pragma unroll",
        "    for (int s = 0; s < 4; ++s) {",
        f"      const int a_row_off = a_row_start + s * {t_dim};",
        "      const int ga_row = row_base + a_row_off;",
        "      const int ga_col = k_base + a_col_off;",
        f"      tile_a[a_col_off][a_row_off] = (ga_row < m && ga_col < k) ? a[ga_row * k + ga_col] : static_cast<{cuda_type}>(0);",
        "      const int b_row_off = b_row_start + s * 4;",
        "      const int gb_row = k_base + b_row_off;",
        "      const int gb_col = col_base + b_col_off;",
        f"      tile_b[b_row_off][b_col_off] = (gb_row < k && gb_col < n) ? b[gb_row * n + gb_col] : static_cast<{cuda_type}>(0);",
        "    }",
        "    __syncthreads();",
        f"    {cuda_type} reg_a[{tm}];",
        f"    {cuda_type} reg_b[{tn}];",
        "    #pragma unroll",
        f"    for (int kk = 0; kk < {bk}; ++kk) {{",
        "      #pragma unroll",
        f"      for (int i = 0; i < {tm}; ++i) {{",
        f"        reg_a[i] = tile_a[kk][threadIdx.y + i * {t_dim}];",
        "      }",
        "      #pragma unroll",
        f"      for (int j = 0; j < {tn}; ++j) {{",
        f"        reg_b[j] = tile_b[kk][threadIdx.x + j * {t_dim}];",
        "      }",
        "      #pragma unroll",
        f"      for (int i = 0; i < {tm}; ++i) {{",
        "        #pragma unroll",
        f"        for (int j = 0; j < {tn}; ++j) {{",
        "          acc[i][j] += reg_a[i] * reg_b[j];",
        "        }",
        "      }",
        "    }",
        "    __syncthreads();",
        "  }",
        "  #pragma unroll",
        f"  for (int i = 0; i < {tm}; ++i) {{",
        f"    const int out_row = row_base + threadIdx.y + i * {t_dim};",
        "    if (out_row < m) {",
        "      #pragma unroll",
        f"      for (int j = 0; j < {tn}; ++j) {{",
        f"        const int out_col = col_base + threadIdx.x + j * {t_dim};",
        "        if (out_col < n) {",
        "          c[out_row * n + out_col] = acc[i][j];",
        "        }",
        "      }",
        "    }",
        "  }",
        "}",
        "",
    ]


def select_matmul_mode(m: int, k: int, n: int, dtype: DType) -> str:
    """Select naive, tiled, or tiled_reg GEMM based on measured GPU shape regimes."""

    if k == 0 or m == 0 or n == 0:
        return "naive"
    block_count_reg = math.ceil(m / GEMM_REG_BM) * math.ceil(n / GEMM_REG_BN)
    if dtype is DType.FLOAT64:
        if k <= 16 or min(m, n) < 16:
            return "naive"
        if block_count_reg >= 64 and min(m, n) > 32 and k >= 512:
            return "tiled_reg"
        return "tiled"
    if min(m, n) < 16:
        return "naive"
    if block_count_reg >= 3 and (min(m, n) > 32 or (block_count_reg >= 6 and min(m, n) > 24)):
        return "tiled_reg"
    return "tiled"


def resolve_matmul_mode(graph: Graph, node: Node, matmul_mode: str) -> str:
    """Resolve explicit or 'auto' matmul_mode for a specific MATMUL graph node."""

    if matmul_mode != "auto":
        return matmul_mode
    a_type = graph.node(node.inputs[0]).output_type
    b_type = graph.node(node.inputs[1]).output_type
    m, k = a_type.shape
    n = b_type.shape[1]
    return select_matmul_mode(m, k, n, a_type.dtype)


def matmul_launch_dims(
    graph: Graph, node: Node, matmul_mode: str
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return ((grid_x, grid_y), (block_x, block_y)) matching the emitted MATMUL kernel."""

    a_type = graph.node(node.inputs[0]).output_type
    m, k = a_type.shape
    n = graph.node(node.inputs[1]).output_type.shape[1]
    if m == 0 or n == 0:
        return ((0, 0), (GEMM_TILE_SIZE, GEMM_TILE_SIZE))
    resolved_mode = resolve_matmul_mode(graph, node, matmul_mode)
    if resolved_mode == "tiled_reg":
        if a_type.dtype is DType.FLOAT32 and _use_large_fp32_tiled_reg(m, k, n):
            grid = (
                (n + GEMM_REG_LARGE_BN - 1) // GEMM_REG_LARGE_BN,
                (m + GEMM_REG_LARGE_BM - 1) // GEMM_REG_LARGE_BM,
            )
            return (grid, (GEMM_REG_LARGE_BX, GEMM_REG_LARGE_BY))
        grid = ((n + GEMM_REG_BN - 1) // GEMM_REG_BN, (m + GEMM_REG_BM - 1) // GEMM_REG_BM)
        return (grid, (GEMM_TILE_SIZE, GEMM_TILE_SIZE))
    tile = GEMM_TILE_SIZE
    return (((n + tile - 1) // tile, (m + tile - 1) // tile), (tile, tile))


def generate_cuda_source(
    graph: Graph,
    *,
    matmul_mode: str = "cublas",
    device_profile: DeviceProfile | None = None,
    splitk_plans: Mapping[str, DecodeSplitKPlan] | None = None,
    prod_fallback_dispatches: Mapping[str, AttentionDispatchResult] | None = None,
) -> str:
    """Generate CUDA C++ kernels for fused elementwise, reduction, and optional GEMM ops."""

    if matmul_mode not in {"cublas", "naive", "tiled", "tiled_reg", "auto"}:
        raise ValueError(
            "Unknown matmul_mode "
            f"{matmul_mode!r}; expected 'cublas', 'naive', 'tiled', 'tiled_reg', or 'auto'"
        )
    lines = [
        "// Generated by DeepCore. Do not edit.",
        "// Each fused region executes with one logical element per output coordinate.",
        "",
    ]
    custom_ops = set(CUSTOM_KERNEL_OPS)
    if matmul_mode != "cublas":
        custom_ops.add(Op.MATMUL)
    kernel_nodes = [node for node in graph.nodes if node.op in custom_ops]
    if not kernel_nodes:
        lines.append("// No fused kernels were required for this graph.")
        return "\n".join(lines) + "\n"
    if any(node.op in {Op.SOFTMAX, Op.LAYERNORM, Op.SUM} for node in kernel_nodes):
        lines.extend(_emit_reduction_helpers())
    if any(
        node.op is Op.ATTENTION
        and (not splitk_plans or node.id not in splitk_plans)
        and attention_precision(graph, node) == "fp32"
        for node in kernel_nodes
    ):
        lines.extend(_emit_attention_helpers())
    if any(
        node.op is Op.ATTENTION
        and (
            not splitk_plans
            or node.id not in splitk_plans
            or (prod_fallback_dispatches is not None and node.id in prod_fallback_dispatches)
        )
        and attention_precision(graph, node) in {"tf32", "fp16"}
        for node in kernel_nodes
    ):
        lines.extend(_emit_attention_tc_helpers())
    emitted_splitk_fp16_helpers = False
    for node in kernel_nodes:
        if node.op is Op.FUSED:
            lines.extend(_emit_fused_kernel(graph, node))
        elif node.op is Op.SOFTMAX:
            lines.extend(_emit_softmax_kernel(graph, node))
        elif node.op is Op.LAYERNORM:
            lines.extend(_emit_layernorm_kernel(graph, node))
        elif node.op is Op.SUM:
            lines.extend(_emit_sum_kernel(graph, node))
        elif node.op is Op.ATTENTION:
            if splitk_plans and node.id in splitk_plans:
                sk_plan = splitk_plans[node.id]
                fp16_io = sk_plan.config.io_dtype == "float16"
                if is_splitk_fp16_d32_vec_plan(sk_plan):
                    has_prod_fb = (
                        prod_fallback_dispatches is not None and node.id in prod_fallback_dispatches
                    )
                    src, _vpname, _spname, _mname = (
                        emit_attention_decode_splitk_fp16_d32_vec_h4_4k_sw8_w4_source(
                            num_warps=sk_plan.config.num_warps,
                            causal=sk_plan.causal,
                            has_causal_offset=sk_plan.causal_offset is not None,
                            kernel_prefix=cuda_kernel_name(node.id),
                            include_helpers=not emitted_splitk_fp16_helpers,
                            include_scalar_fallback=not has_prod_fb,
                        )
                    )
                    emitted_splitk_fp16_helpers = True
                    lines.append(src)
                    if has_prod_fb:
                        # Non-experimental Stage 1G kernel for misaligned production pointers.
                        lines.extend(
                            _emit_attention_kernel(graph, node, device_profile=device_profile)
                        )
                else:
                    src, _pname, _mname = emit_attention_decode_splitk_source(
                        sk_plan.config.head_dim,
                        fp16_io=fp16_io,
                        num_warps=sk_plan.config.num_warps,
                        causal=sk_plan.causal,
                        has_causal_offset=sk_plan.causal_offset is not None,
                        kernel_prefix=cuda_kernel_name(node.id),
                        include_helpers=(fp16_io and not emitted_splitk_fp16_helpers),
                    )
                    if fp16_io:
                        emitted_splitk_fp16_helpers = True
                    lines.append(src)
            else:
                lines.extend(_emit_attention_kernel(graph, node, device_profile=device_profile))
        elif node.op is Op.MATMUL:
            resolved_mode = resolve_matmul_mode(graph, node, matmul_mode)
            if resolved_mode == "naive":
                lines.extend(_emit_matmul_naive_kernel(graph, node))
            elif resolved_mode == "tiled":
                lines.extend(_emit_matmul_tiled_kernel(graph, node))
            else:
                lines.extend(_emit_matmul_tiled_reg_kernel(graph, node))
    return "\n".join(lines)


DECODE_SPLITK_FP16_D32_VEC_CONFIG_ID = "decode_splitk_fp16_in16_d32_vec_h4_4k_sw8_w4_exp"


def is_splitk_fp16_d32_vec_plan(plan: DecodeSplitKPlan) -> bool:
    """Return True iff ``plan`` targets the Stage 1I-5B vectorized FP16 ``d=32`` kernel."""

    return plan.config.config_id == DECODE_SPLITK_FP16_D32_VEC_CONFIG_ID


def splitk_kernel_names(node_id: str, plan: DecodeSplitKPlan) -> tuple[str, str]:
    """Return ``(partial_kernel_name, merge_kernel_name)`` matching generated CUDA source."""

    prefix = cuda_kernel_name(node_id)
    fp16_io = plan.config.io_dtype == "float16"
    tag = "fp16" if fp16_io else "fp32"
    c_tag = "causal" if plan.causal else "full"
    o_tag = "_off" if plan.causal_offset is not None else ""
    if is_splitk_fp16_d32_vec_plan(plan):
        part_name = (
            f"{prefix}_splitk_fp16_d32_vec_h4_4k_sw8_w4_w{plan.config.num_warps}_{c_tag}{o_tag}"
        )
        return part_name, f"{prefix}_merge_fp16_d32"
    part_name = (
        f"{prefix}_splitk_{tag}_d{plan.config.head_dim}_w{plan.config.num_warps}_{c_tag}{o_tag}"
    )
    merge_name = f"{prefix}_merge_{tag}_d{plan.config.head_dim}"
    return part_name, merge_name


def splitk_fallback_kernel_name(node_id: str, plan: DecodeSplitKPlan) -> str | None:
    """Return the scalar fallback partial kernel name for vectorized ``d=32`` plans."""

    if not is_splitk_fp16_d32_vec_plan(plan):
        return None
    prefix = cuda_kernel_name(node_id)
    c_tag = "causal" if plan.causal else "full"
    o_tag = "_off" if plan.causal_offset is not None else ""
    return f"{prefix}_splitk_fp16_d32_w{plan.config.num_warps}_{c_tag}{o_tag}"


def emit_attention_decode_splitk_source(
    head_dim: int,
    *,
    fp16_io: bool = False,
    num_warps: int = 4,
    causal: bool = False,
    has_causal_offset: bool = False,
    kernel_prefix: str = "deepcore_decode",
    include_helpers: bool = True,
) -> tuple[str, str, str]:
    """Emit experimental Stage 1I-3B split-K FlashDecoding and stable merge CUDA kernels.

    Supports ``head_dim`` in ``{32, 64, 128}`` for FP32 SIMT (``fp16_io=False``) and
    FP16 I/O with FP32 accumulation (``fp16_io=True``). Partial workspace ``(po, pm, pl)``
    is always FP32. Does not alter ``generate_cuda_source()`` or Stage 1F/1G hashes.
    """

    if head_dim not in {32, 64, 128}:
        raise ValueError(f"decode split-K supports head_dim in {{32, 64, 128}}, got {head_dim}")
    if num_warps <= 0 or num_warps * 32 > 1024:
        raise ValueError(f"decode split-K invalid num_warps={num_warps}")

    c_per_lane = head_dim // 32
    tag = "fp16" if fp16_io else "fp32"
    c_tag = "causal" if causal else "full"
    o_tag = "_off" if has_causal_offset else ""
    part_name = f"{kernel_prefix}_splitk_{tag}_d{head_dim}_w{num_warps}_{c_tag}{o_tag}"
    merge_name = f"{kernel_prefix}_merge_{tag}_d{head_dim}"

    io_in = "const unsigned short*" if fp16_io else "const float*"
    io_out = "unsigned short*" if fp16_io else "float*"
    off_param = ", int causal_offset" if has_causal_offset else ""

    if causal and has_causal_offset:
        valid_k_expr = (
            "static_cast<int>(((static_cast<long long>(causal_offset) + 1LL) < "
            "static_cast<long long>(sk)) ? (static_cast<long long>(causal_offset) + 1LL) : "
            "static_cast<long long>(sk))"
        )
    elif causal:
        valid_k_expr = "(1 < sk) ? 1 : sk"
    else:
        valid_k_expr = "sk"

    helpers = ""
    if fp16_io and include_helpers:
        helpers = """
__device__ __forceinline__ float _dc_dec_h2f(unsigned short h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  return f;
}

__device__ __forceinline__ unsigned short _dc_dec_f2h(float f) {
  unsigned short h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
  return h;
}
"""

    if fp16_io:
        q_load = f"""
  const unsigned short* Qp = Q + static_cast<size_t>(bh_idx) * {head_dim};
  #pragma unroll
  for (int c = 0; c < {c_per_lane}; ++c) {{
    q_reg[c] = _dc_dec_h2f(Qp[lane * {c_per_lane} + c]);
  }}
  const bool k_vec = ((reinterpret_cast<unsigned long long>(K + kv_off) & 7ULL) == 0ULL) && ({c_per_lane} == 4 || {c_per_lane} == 2);
  const bool v_vec = ((reinterpret_cast<unsigned long long>(V + kv_off) & 7ULL) == 0ULL) && ({c_per_lane} == 4 || {c_per_lane} == 2);
"""
        k_dot = f"""
    const unsigned short* kp = K + kv_off + static_cast<size_t>(j) * {head_dim} + lane * {c_per_lane};
    if (k_vec && {c_per_lane} == 4) {{
      const uint2 raw = *reinterpret_cast<const uint2*>(kp);
      dot = q_reg[0] * _dc_dec_h2f(static_cast<unsigned short>(raw.x & 0xffffu))
          + q_reg[1] * _dc_dec_h2f(static_cast<unsigned short>(raw.x >> 16))
          + q_reg[2] * _dc_dec_h2f(static_cast<unsigned short>(raw.y & 0xffffu))
          + q_reg[3] * _dc_dec_h2f(static_cast<unsigned short>(raw.y >> 16));
    }} else if (k_vec && {c_per_lane} == 2) {{
      const unsigned int raw = *reinterpret_cast<const unsigned int*>(kp);
      dot = q_reg[0] * _dc_dec_h2f(static_cast<unsigned short>(raw & 0xffffu))
          + q_reg[1] * _dc_dec_h2f(static_cast<unsigned short>(raw >> 16));
    }} else {{
      #pragma unroll
      for (int c = 0; c < {c_per_lane}; ++c) dot += q_reg[c] * _dc_dec_h2f(kp[c]);
    }}
"""
        v_acc = f"""
    const unsigned short* vp = V + kv_off + static_cast<size_t>(j) * {head_dim} + lane * {c_per_lane};
    if (v_vec && {c_per_lane} == 4) {{
      const uint2 raw = *reinterpret_cast<const uint2*>(vp);
      o_w[0] = o_w[0] * alpha + p * _dc_dec_h2f(static_cast<unsigned short>(raw.x & 0xffffu));
      o_w[1] = o_w[1] * alpha + p * _dc_dec_h2f(static_cast<unsigned short>(raw.x >> 16));
      o_w[2] = o_w[2] * alpha + p * _dc_dec_h2f(static_cast<unsigned short>(raw.y & 0xffffu));
      o_w[3] = o_w[3] * alpha + p * _dc_dec_h2f(static_cast<unsigned short>(raw.y >> 16));
    }} else if (v_vec && {c_per_lane} == 2) {{
      const unsigned int raw = *reinterpret_cast<const unsigned int*>(vp);
      o_w[0] = o_w[0] * alpha + p * _dc_dec_h2f(static_cast<unsigned short>(raw & 0xffffu));
      o_w[1] = o_w[1] * alpha + p * _dc_dec_h2f(static_cast<unsigned short>(raw >> 16));
    }} else {{
      #pragma unroll
      for (int c = 0; c < {c_per_lane}; ++c) o_w[c] = o_w[c] * alpha + p * _dc_dec_h2f(vp[c]);
    }}
"""
        zero_out = f"O[static_cast<size_t>(bh_idx) * {head_dim} + lane + c * 32] = 0u;"
        write_out = "_dc_dec_f2h(acc * inv_l)"
        merge_write = "_dc_dec_f2h(out_val)"
    else:
        q_load = f"""
  const float* Qp = Q + static_cast<size_t>(bh_idx) * {head_dim};
  const bool q_aligned = ((reinterpret_cast<unsigned long long>(Qp) & 15ULL) == 0ULL) && ({c_per_lane} == 4);
  if (q_aligned && {c_per_lane} == 4) {{
    const float4 qv = *reinterpret_cast<const float4*>(Qp + lane * 4);
    q_reg[0] = qv.x;
    q_reg[1] = qv.y;
    q_reg[2] = qv.z;
    q_reg[3] = qv.w;
  }} else {{
    #pragma unroll
    for (int c = 0; c < {c_per_lane}; ++c) q_reg[c] = Qp[lane * {c_per_lane} + c];
  }}
  const bool k_vec = ((reinterpret_cast<unsigned long long>(K + kv_off) & 15ULL) == 0ULL) && ({c_per_lane} == 4 || {c_per_lane} == 2);
  const bool v_vec = ((reinterpret_cast<unsigned long long>(V + kv_off) & 15ULL) == 0ULL) && ({c_per_lane} == 4 || {c_per_lane} == 2);
"""
        k_dot = f"""
    const float* kp = K + kv_off + static_cast<size_t>(j) * {head_dim} + lane * {c_per_lane};
    if (k_vec && {c_per_lane} == 4) {{
      const float4 kv = *reinterpret_cast<const float4*>(kp);
      dot = q_reg[0] * kv.x + q_reg[1] * kv.y + q_reg[2] * kv.z + q_reg[3] * kv.w;
    }} else if (k_vec && {c_per_lane} == 2) {{
      const float2 kv = *reinterpret_cast<const float2*>(kp);
      dot = q_reg[0] * kv.x + q_reg[1] * kv.y;
    }} else {{
      #pragma unroll
      for (int c = 0; c < {c_per_lane}; ++c) dot += q_reg[c] * kp[c];
    }}
"""
        v_acc = f"""
    const float* vp = V + kv_off + static_cast<size_t>(j) * {head_dim} + lane * {c_per_lane};
    if (v_vec && {c_per_lane} == 4) {{
      const float4 vv = *reinterpret_cast<const float4*>(vp);
      o_w[0] = o_w[0] * alpha + p * vv.x;
      o_w[1] = o_w[1] * alpha + p * vv.y;
      o_w[2] = o_w[2] * alpha + p * vv.z;
      o_w[3] = o_w[3] * alpha + p * vv.w;
    }} else if (v_vec && {c_per_lane} == 2) {{
      const float2 vv = *reinterpret_cast<const float2*>(vp);
      o_w[0] = o_w[0] * alpha + p * vv.x;
      o_w[1] = o_w[1] * alpha + p * vv.y;
    }} else {{
      #pragma unroll
      for (int c = 0; c < {c_per_lane}; ++c) o_w[c] = o_w[c] * alpha + p * vp[c];
    }}
"""
        zero_out = f"O[static_cast<size_t>(bh_idx) * {head_dim} + lane + c * 32] = 0.0f;"
        write_out = "acc * inv_l"
        merge_write = "out_val"

    # Guard q_reg indexing in FP32 when C < 4 so NVRTC never warns or reads out of bounds.
    if not fp16_io and c_per_lane == 1:
        q_load = f"""
  const float* Qp = Q + static_cast<size_t>(bh_idx) * {head_dim};
  q_reg[0] = Qp[lane];
  const bool k_vec = false;
  const bool v_vec = false;
"""
        k_dot = f"""
    const float* kp = K + kv_off + static_cast<size_t>(j) * {head_dim} + lane;
    dot = q_reg[0] * kp[0];
"""
        v_acc = f"""
    const float* vp = V + kv_off + static_cast<size_t>(j) * {head_dim} + lane;
    o_w[0] = o_w[0] * alpha + p * vp[0];
"""
    elif not fp16_io and c_per_lane == 2:
        q_load = f"""
  const float* Qp = Q + static_cast<size_t>(bh_idx) * {head_dim};
  q_reg[0] = Qp[lane * 2 + 0];
  q_reg[1] = Qp[lane * 2 + 1];
  const bool k_vec = ((reinterpret_cast<unsigned long long>(K + kv_off) & 7ULL) == 0ULL);
  const bool v_vec = ((reinterpret_cast<unsigned long long>(V + kv_off) & 7ULL) == 0ULL);
"""
        k_dot = f"""
    const float* kp = K + kv_off + static_cast<size_t>(j) * {head_dim} + lane * 2;
    if (k_vec) {{
      const float2 kv = *reinterpret_cast<const float2*>(kp);
      dot = q_reg[0] * kv.x + q_reg[1] * kv.y;
    }} else {{
      dot = q_reg[0] * kp[0] + q_reg[1] * kp[1];
    }}
"""
        v_acc = f"""
    const float* vp = V + kv_off + static_cast<size_t>(j) * {head_dim} + lane * 2;
    if (v_vec) {{
      const float2 vv = *reinterpret_cast<const float2*>(vp);
      o_w[0] = o_w[0] * alpha + p * vv.x;
      o_w[1] = o_w[1] * alpha + p * vv.y;
    }} else {{
      o_w[0] = o_w[0] * alpha + p * vp[0];
      o_w[1] = o_w[1] * alpha + p * vp[1];
    }}
"""
    elif fp16_io and c_per_lane == 1:
        q_load = f"""
  const unsigned short* Qp = Q + static_cast<size_t>(bh_idx) * {head_dim};
  q_reg[0] = _dc_dec_h2f(Qp[lane]);
  const bool k_vec = false;
  const bool v_vec = false;
"""
        k_dot = f"""
    const unsigned short* kp = K + kv_off + static_cast<size_t>(j) * {head_dim} + lane;
    dot = q_reg[0] * _dc_dec_h2f(kp[0]);
"""
        v_acc = f"""
    const unsigned short* vp = V + kv_off + static_cast<size_t>(j) * {head_dim} + lane;
    o_w[0] = o_w[0] * alpha + p * _dc_dec_h2f(vp[0]);
"""
    elif fp16_io and c_per_lane == 2:
        q_load = f"""
  const unsigned short* Qp = Q + static_cast<size_t>(bh_idx) * {head_dim};
  q_reg[0] = _dc_dec_h2f(Qp[lane * 2 + 0]);
  q_reg[1] = _dc_dec_h2f(Qp[lane * 2 + 1]);
  const bool k_vec = ((reinterpret_cast<unsigned long long>(K + kv_off) & 3ULL) == 0ULL);
  const bool v_vec = ((reinterpret_cast<unsigned long long>(V + kv_off) & 3ULL) == 0ULL);
"""
        k_dot = f"""
    const unsigned short* kp = K + kv_off + static_cast<size_t>(j) * {head_dim} + lane * 2;
    if (k_vec) {{
      const unsigned int raw = *reinterpret_cast<const unsigned int*>(kp);
      dot = q_reg[0] * _dc_dec_h2f(static_cast<unsigned short>(raw & 0xffffu))
          + q_reg[1] * _dc_dec_h2f(static_cast<unsigned short>(raw >> 16));
    }} else {{
      dot = q_reg[0] * _dc_dec_h2f(kp[0]) + q_reg[1] * _dc_dec_h2f(kp[1]);
    }}
"""
        v_acc = f"""
    const unsigned short* vp = V + kv_off + static_cast<size_t>(j) * {head_dim} + lane * 2;
    if (v_vec) {{
      const unsigned int raw = *reinterpret_cast<const unsigned int*>(vp);
      o_w[0] = o_w[0] * alpha + p * _dc_dec_h2f(static_cast<unsigned short>(raw & 0xffffu));
      o_w[1] = o_w[1] * alpha + p * _dc_dec_h2f(static_cast<unsigned short>(raw >> 16));
    }} else {{
      o_w[0] = o_w[0] * alpha + p * _dc_dec_h2f(vp[0]);
      o_w[1] = o_w[1] * alpha + p * _dc_dec_h2f(vp[1]);
    }}
"""

    src = f"""{helpers}
extern "C" __global__ void {part_name}(
    {io_in} Q, {io_in} K, {io_in} V, {io_out} O,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int bh, int sk, int scale_bits, int num_splits{off_param}) {{
  const int split_idx = blockIdx.x;
  const int bh_idx = blockIdx.y;
  if (bh_idx >= bh || split_idx >= num_splits) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const float scale = __int_as_float(scale_bits);
  const int valid_k = {valid_k_expr};

  if (valid_k <= 0) {{
    if (warp_id == 0) {{
      if (num_splits == 1) {{
        #pragma unroll
        for (int c = 0; c < {c_per_lane}; ++c) {{
          {zero_out}
        }}
      }} else {{
        const int p_idx = bh_idx * num_splits + split_idx;
        if (lane == 0) {{
          partial_m[p_idx] = __int_as_float(0xff800000);
          partial_l[p_idx] = 0.0f;
        }}
        #pragma unroll
        for (int c = 0; c < {c_per_lane}; ++c) {{
          partial_o[static_cast<size_t>(p_idx) * {head_dim} + lane + c * 32] = 0.0f;
        }}
      }}
    }}
    return;
  }}

  const int chunk = (valid_k + num_splits - 1) / num_splits;
  const int k_begin = split_idx * chunk;
  int k_end = k_begin + chunk;
  if (k_end > valid_k) k_end = valid_k;

  if (k_begin >= k_end) {{
    if (num_splits > 1 && warp_id == 0) {{
      const int p_idx = bh_idx * num_splits + split_idx;
      if (lane == 0) {{
        partial_m[p_idx] = __int_as_float(0xff800000);
        partial_l[p_idx] = 0.0f;
      }}
      #pragma unroll
      for (int c = 0; c < {c_per_lane}; ++c) {{
        partial_o[static_cast<size_t>(p_idx) * {head_dim} + lane + c * 32] = 0.0f;
      }}
    }}
    return;
  }}

  const size_t kv_off = static_cast<size_t>(bh_idx) * static_cast<size_t>(sk) * {head_dim};
  float q_reg[{c_per_lane}];
{q_load}
  float m_w = __int_as_float(0xff800000);
  float l_w = 0.0f;
  float o_w[{c_per_lane}];
  #pragma unroll
  for (int c = 0; c < {c_per_lane}; ++c) o_w[c] = 0.0f;

  // Warp-strided streaming KV loop: zero __syncthreads() inside loop.
  for (int j = k_begin + warp_id; j < k_end; j += {num_warps}) {{
    float dot = 0.0f;
{k_dot}
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      dot += __shfl_xor_sync(0xffffffffu, dot, off);
    }}
    const float s = dot * scale;
    const float m_new = fmaxf(m_w, s);
    const float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
    const float p = expf(s - m_new);
    l_w = l_w * alpha + p;
    m_w = m_new;
{v_acc}
  }}

  __shared__ float s_m[{num_warps}];
  __shared__ float s_l[{num_warps}];
  __shared__ float s_o[{num_warps}][{head_dim}];
  if (lane == 0) {{
    s_m[warp_id] = m_w;
    s_l[warp_id] = l_w;
  }}
  #pragma unroll
  for (int c = 0; c < {c_per_lane}; ++c) s_o[warp_id][lane * {c_per_lane} + c] = o_w[c];
  __syncthreads();

  if (warp_id == 0) {{
    float g_m = __int_as_float(0xff800000);
    bool any_nan = false;
    #pragma unroll
    for (int w = 0; w < {num_warps}; ++w) {{
      if (isnan(s_l[w]) || isnan(s_m[w])) {{
        any_nan = true;
      }} else if (s_l[w] > 0.0f) {{
        g_m = fmaxf(g_m, s_m[w]);
      }}
    }}
    float g_l = 0.0f;
    float alphas[{num_warps}];
    #pragma unroll
    for (int w = 0; w < {num_warps}; ++w) {{
      const float a = (!any_nan && s_l[w] > 0.0f && isfinite(g_m)) ? expf(s_m[w] - g_m) : 0.0f;
      alphas[w] = a;
      g_l += a * s_l[w];
    }}
    if (any_nan) {{
      g_m = __int_as_float(0x7fc00000);
      g_l = __int_as_float(0x7fc00000);
    }}
    if (num_splits == 1) {{
      const float inv_l = any_nan ? __int_as_float(0x7fc00000) : ((g_l > 0.0f) ? (1.0f / g_l) : 0.0f);
      #pragma unroll
      for (int c = 0; c < {c_per_lane}; ++c) {{
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < {num_warps}; ++w) acc += alphas[w] * s_o[w][lane * {c_per_lane} + c];
        O[static_cast<size_t>(bh_idx) * {head_dim} + lane * {c_per_lane} + c] = {write_out};
      }}
    }} else {{
      const int p_idx = bh_idx * num_splits + split_idx;
      if (lane == 0) {{
        partial_m[p_idx] = g_m;
        partial_l[p_idx] = g_l;
      }}
      #pragma unroll
      for (int c = 0; c < {c_per_lane}; ++c) {{
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < {num_warps}; ++w) acc += alphas[w] * s_o[w][lane * {c_per_lane} + c];
        partial_o[static_cast<size_t>(p_idx) * {head_dim} + lane * {c_per_lane} + c] = acc;
      }}
    }}
  }}
}}

extern "C" __global__ void {merge_name}(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    {io_out} O,
    int bh, int num_splits) {{
  const int bh_idx = blockIdx.x;
  if (bh_idx >= bh) return;
  const int tid = threadIdx.x;
  if (tid >= {head_dim}) return;

  const int base_p = bh_idx * num_splits;
  float g_m = __int_as_float(0xff800000);
  bool any_nan = false;
  for (int p = 0; p < num_splits; ++p) {{
    const float mp = partial_m[base_p + p];
    const float lp = partial_l[base_p + p];
    if (isnan(mp) || isnan(lp)) {{
      any_nan = true;
    }} else if (lp > 0.0f) {{
      g_m = fmaxf(g_m, mp);
    }}
  }}
  float g_l = 0.0f;
  float acc = 0.0f;
  if (!any_nan && isfinite(g_m)) {{
    for (int p = 0; p < num_splits; ++p) {{
      const float lp = partial_l[base_p + p];
      if (lp > 0.0f) {{
        const float a = expf(partial_m[base_p + p] - g_m);
        g_l += a * lp;
        acc += a * partial_o[static_cast<size_t>(base_p + p) * {head_dim} + tid];
      }}
    }}
  }}
  const float out_val = any_nan ? __int_as_float(0x7fc00000) : ((g_l > 0.0f) ? (acc / g_l) : 0.0f);
  O[static_cast<size_t>(bh_idx) * {head_dim} + tid] = {merge_write};
}}
"""
    return src, part_name, merge_name


def emit_attention_decode_splitk_fp16_d32_vec_h4_4k_sw8_w4_source(
    *,
    num_warps: int = 4,
    causal: bool = False,
    has_causal_offset: bool = False,
    kernel_prefix: str = "deepcore_decode",
    include_helpers: bool = True,
    include_scalar_fallback: bool = True,
) -> tuple[str, str, str, str]:
    """Emit experimental Stage 1I-5B FP16-in16 ``d=32`` ``vec_h4_4k_sw8_w4`` kernel.

    Uses ``subwarp=8`` (4 keys/warp, 4 halfs/lane, ``uint2`` 8B/lane = 256B/warp) with
    FP32 accumulation, uniform ``j_base`` loop so ``__shfl_xor_sync`` never diverges on
    partial tail groups, explicit ``any_nan`` propagation, and defense-in-depth 8-byte
    alignment + stride guards. Also emits the unmodified scalar ``d=32`` kernel as the
    alignment fallback and reuses the unmodified FP32 ``d=32`` merge kernel.
    """

    if num_warps != 4:
        raise ValueError(f"vec_h4_4k_sw8_w4 requires num_warps=4, got {num_warps}")

    subwarp = 8
    g_per_warp = 32 // subwarp  # 4 keys/warp
    c_per_lane = 32 // subwarp  # 4 halfs/lane (uint2 = 8B/lane)
    total_slots = num_warps * g_per_warp  # 16
    c_tag = "causal" if causal else "full"
    o_tag = "_off" if has_causal_offset else ""
    vec_part_name = f"{kernel_prefix}_splitk_fp16_d32_vec_h4_4k_sw8_w4_w{num_warps}_{c_tag}{o_tag}"
    off_param = ", int causal_offset" if has_causal_offset else ""

    if causal and has_causal_offset:
        valid_k_expr = (
            "static_cast<int>(((static_cast<long long>(causal_offset) + 1LL) < "
            "static_cast<long long>(sk)) ? (static_cast<long long>(causal_offset) + 1LL) : "
            "static_cast<long long>(sk))"
        )
    elif causal:
        valid_k_expr = "(1 < sk) ? 1 : sk"
    else:
        valid_k_expr = "sk"

    scalar_src, scalar_part_name, merge_name = emit_attention_decode_splitk_source(
        32,
        fp16_io=True,
        num_warps=num_warps,
        causal=causal,
        has_causal_offset=has_causal_offset,
        kernel_prefix=kernel_prefix,
        include_helpers=include_helpers,
    )

    vec_src = f"""
extern "C" __global__ void {vec_part_name}(
    const unsigned short* Q, const unsigned short* K, const unsigned short* V, unsigned short* O,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int bh, int sk, int scale_bits, int num_splits{off_param}) {{
  const int split_idx = blockIdx.x;
  const int bh_idx = blockIdx.y;
  if (bh_idx >= bh || split_idx >= num_splits) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane / {subwarp};
  const int sub_lane = lane & {subwarp - 1};
  const int d_base = sub_lane * {c_per_lane};
  const int slot = warp_id * {g_per_warp} + group_id;
  const float scale = __int_as_float(scale_bits);
  const int valid_k = {valid_k_expr};

  if (valid_k <= 0) {{
    if (warp_id == 0) {{
      if (num_splits == 1) {{
        O[static_cast<size_t>(bh_idx) * 32 + lane] = 0u;
      }} else {{
        const int p_idx = bh_idx * num_splits + split_idx;
        if (lane == 0) {{
          partial_m[p_idx] = __int_as_float(0xff800000);
          partial_l[p_idx] = 0.0f;
        }}
        partial_o[static_cast<size_t>(p_idx) * 32 + lane] = 0.0f;
      }}
    }}
    return;
  }}

  const int chunk = (valid_k + num_splits - 1) / num_splits;
  const int k_begin = split_idx * chunk;
  int k_end = k_begin + chunk;
  if (k_end > valid_k) k_end = valid_k;

  if (k_begin >= k_end) {{
    if (num_splits > 1 && warp_id == 0) {{
      const int p_idx = bh_idx * num_splits + split_idx;
      if (lane == 0) {{
        partial_m[p_idx] = __int_as_float(0xff800000);
        partial_l[p_idx] = 0.0f;
      }}
      partial_o[static_cast<size_t>(p_idx) * 32 + lane] = 0.0f;
    }}
    return;
  }}

  const size_t kv_off = static_cast<size_t>(bh_idx) * static_cast<size_t>(sk) * 32;
  const unsigned short* Qp = Q + static_cast<size_t>(bh_idx) * 32;
  float q_reg[{c_per_lane}];
  #pragma unroll
  for (int c = 0; c < {c_per_lane}; ++c) q_reg[c] = _dc_dec_h2f(Qp[d_base + c]);

  // Defense-in-depth 8-byte alignment & row-stride guards for uint2 loads (d=32 => 64B row stride).
  const bool row_stride_ok = ((32u * sizeof(unsigned short)) & 7u) == 0u;
  const bool k_vec = row_stride_ok && ((reinterpret_cast<unsigned long long>(K + kv_off) & 7ULL) == 0ULL);
  const bool v_vec = row_stride_ok && ((reinterpret_cast<unsigned long long>(V + kv_off) & 7ULL) == 0ULL);

  float m_g = __int_as_float(0xff800000);
  float l_g = 0.0f;
  float o_g[{c_per_lane}];
  #pragma unroll
  for (int c = 0; c < {c_per_lane}; ++c) o_g[c] = 0.0f;

  // Uniform j_base loop: every lane participates in __shfl_xor_sync unconditionally.
  for (int j_base = k_begin + warp_id * {g_per_warp}; j_base < k_end; j_base += {num_warps * g_per_warp}) {{
    const int j = j_base + group_id;
    const bool active = (j < k_end);
    float dot = 0.0f;
    if (active) {{
      const unsigned short* kp = K + kv_off + static_cast<size_t>(j) * 32 + d_base;
      if (k_vec) {{
        const uint2 raw = *reinterpret_cast<const uint2*>(kp);
        dot = q_reg[0] * _dc_dec_h2f(static_cast<unsigned short>(raw.x & 0xffffu))
            + q_reg[1] * _dc_dec_h2f(static_cast<unsigned short>(raw.x >> 16))
            + q_reg[2] * _dc_dec_h2f(static_cast<unsigned short>(raw.y & 0xffffu))
            + q_reg[3] * _dc_dec_h2f(static_cast<unsigned short>(raw.y >> 16));
      }} else {{
        #pragma unroll
        for (int c = 0; c < {c_per_lane}; ++c) dot += q_reg[c] * _dc_dec_h2f(kp[c]);
      }}
    }}
    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
    if (active) {{
      const float s = dot * scale;
      const float m_new = fmaxf(m_g, s);
      const float alpha = (l_g > 0.0f) ? expf(m_g - m_new) : 0.0f;
      const float p = expf(s - m_new);
      l_g = l_g * alpha + p;
      m_g = m_new;
      const unsigned short* vp = V + kv_off + static_cast<size_t>(j) * 32 + d_base;
      if (v_vec) {{
        const uint2 raw = *reinterpret_cast<const uint2*>(vp);
        o_g[0] = o_g[0] * alpha + p * _dc_dec_h2f(static_cast<unsigned short>(raw.x & 0xffffu));
        o_g[1] = o_g[1] * alpha + p * _dc_dec_h2f(static_cast<unsigned short>(raw.x >> 16));
        o_g[2] = o_g[2] * alpha + p * _dc_dec_h2f(static_cast<unsigned short>(raw.y & 0xffffu));
        o_g[3] = o_g[3] * alpha + p * _dc_dec_h2f(static_cast<unsigned short>(raw.y >> 16));
      }} else {{
        #pragma unroll
        for (int c = 0; c < {c_per_lane}; ++c) o_g[c] = o_g[c] * alpha + p * _dc_dec_h2f(vp[c]);
      }}
    }}
  }}

  __shared__ float s_m[{total_slots}];
  __shared__ float s_l[{total_slots}];
  __shared__ float s_o[{total_slots}][32];
  if (sub_lane == 0) {{
    s_m[slot] = m_g;
    s_l[slot] = l_g;
  }}
  #pragma unroll
  for (int c = 0; c < {c_per_lane}; ++c) s_o[slot][d_base + c] = o_g[c];
  __syncthreads();

  if (warp_id == 0) {{
    float g_m = __int_as_float(0xff800000);
    bool any_nan = false;
    #pragma unroll
    for (int w = 0; w < {total_slots}; ++w) {{
      if (isnan(s_l[w]) || isnan(s_m[w])) {{
        any_nan = true;
      }} else if (s_l[w] > 0.0f) {{
        g_m = fmaxf(g_m, s_m[w]);
      }}
    }}
    float g_l = 0.0f;
    float alphas[{total_slots}];
    #pragma unroll
    for (int w = 0; w < {total_slots}; ++w) {{
      const float a = (!any_nan && s_l[w] > 0.0f && isfinite(g_m)) ? expf(s_m[w] - g_m) : 0.0f;
      alphas[w] = a;
      g_l += a * s_l[w];
    }}
    if (any_nan) {{
      g_m = __int_as_float(0x7fc00000);
      g_l = __int_as_float(0x7fc00000);
    }}
    float acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < {total_slots}; ++w) acc += alphas[w] * s_o[w][lane];
    if (num_splits == 1) {{
      const float inv_l = any_nan ? __int_as_float(0x7fc00000) : ((g_l > 0.0f) ? (1.0f / g_l) : 0.0f);
      O[static_cast<size_t>(bh_idx) * 32 + lane] = _dc_dec_f2h(acc * inv_l);
    }} else {{
      const int p_idx = bh_idx * num_splits + split_idx;
      if (lane == 0) {{
        partial_m[p_idx] = g_m;
        partial_l[p_idx] = g_l;
      }}
      partial_o[static_cast<size_t>(p_idx) * 32 + lane] = acc;
    }}
  }}
}}
"""
    if not include_scalar_fallback:
        part_marker = f'extern "C" __global__ void {scalar_part_name}('
        merge_marker = f'extern "C" __global__ void {merge_name}('
        helpers_only = scalar_src.split(part_marker, 1)[0]
        merge_only = merge_marker + scalar_src.split(merge_marker, 1)[1]
        return (
            helpers_only + "\n" + vec_src + "\n" + merge_only,
            vec_part_name,
            scalar_part_name,
            merge_name,
        )
    return scalar_src + "\n" + vec_src, vec_part_name, scalar_part_name, merge_name
