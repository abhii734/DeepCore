"""Deterministic CUDA C++ generation for fused elementwise and reduction kernels."""

from __future__ import annotations

import math

from ..ir import DType, Graph, GraphValidationError, Node, Op, TensorType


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


CUSTOM_KERNEL_OPS = frozenset({Op.FUSED, Op.SOFTMAX, Op.LAYERNORM, Op.SUM})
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


def generate_cuda_source(graph: Graph, *, matmul_mode: str = "cublas") -> str:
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
    for node in kernel_nodes:
        if node.op is Op.FUSED:
            lines.extend(_emit_fused_kernel(graph, node))
        elif node.op is Op.SOFTMAX:
            lines.extend(_emit_softmax_kernel(graph, node))
        elif node.op is Op.LAYERNORM:
            lines.extend(_emit_layernorm_kernel(graph, node))
        elif node.op is Op.SUM:
            lines.extend(_emit_sum_kernel(graph, node))
        elif node.op is Op.MATMUL:
            resolved_mode = resolve_matmul_mode(graph, node, matmul_mode)
            if resolved_mode == "naive":
                lines.extend(_emit_matmul_naive_kernel(graph, node))
            elif resolved_mode == "tiled":
                lines.extend(_emit_matmul_tiled_kernel(graph, node))
            else:
                lines.extend(_emit_matmul_tiled_reg_kernel(graph, node))
    return "\n".join(lines)
