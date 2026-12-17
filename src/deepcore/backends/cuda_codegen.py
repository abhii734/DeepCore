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


def _emit_matmul_tiled_reg_kernel(graph: Graph, node: Node) -> list[str]:
    cuda_type = _cuda_type(graph.node(node.inputs[0]).output_type.dtype)
    bm, bn, bk = GEMM_REG_BM, GEMM_REG_BN, GEMM_REG_BK
    tm, tn = GEMM_REG_TM, GEMM_REG_TN
    t_dim = GEMM_TILE_SIZE
    return [
        f'extern "C" __global__ void {cuda_kernel_name(node.id)}(',
        f"    const {cuda_type}* a, const {cuda_type}* b, {cuda_type}* c, int m, int k, int n) {{",
        f"  __shared__ {cuda_type} tile_a[{bk}][{bm + 1}];",
        f"  __shared__ {cuda_type} tile_b[{bk}][{bn + 1}];",
        f"  const int tid = threadIdx.y * {t_dim} + threadIdx.x;",
        f"  const int row_base = blockIdx.y * {bm};",
        f"  const int col_base = blockIdx.x * {bn};",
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


def generate_cuda_source(graph: Graph, *, matmul_mode: str = "cublas") -> str:
    """Generate CUDA C++ kernels for fused elementwise, reduction, and optional GEMM ops."""

    if matmul_mode not in {"cublas", "naive", "tiled", "tiled_reg"}:
        raise ValueError(
            f"Unknown matmul_mode {matmul_mode!r}; expected 'cublas', 'naive', 'tiled', or 'tiled_reg'"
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
            if matmul_mode == "naive":
                lines.extend(_emit_matmul_naive_kernel(graph, node))
            elif matmul_mode == "tiled":
                lines.extend(_emit_matmul_tiled_kernel(graph, node))
            else:
                lines.extend(_emit_matmul_tiled_reg_kernel(graph, node))
    return "\n".join(lines)
