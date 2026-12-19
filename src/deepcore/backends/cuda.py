"""Optional CuPy/NVRTC execution backend for generated CUDA kernels."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from ..ir import Graph, Op
from ..memory import MemoryPlan, plan_memory
from .attention_registry import (
    AttentionDispatchResult,
    DecodeSplitKPlan,
    DeviceProfile,
    dispatch_attention,
    is_decode_splitk_eligible,
    is_decode_splitk_promotion_eligible,
    select_decode_splitk_plan_for_node,
    select_production_decode_splitk_plan_for_node,
)
from .cuda_codegen import (
    CUSTOM_KERNEL_OPS,
    cuda_kernel_name,
    generate_cuda_source,
    is_splitk_fp16_d32_vec_plan,
    matmul_launch_dims,
    splitk_fallback_kernel_name,
    splitk_kernel_names,
)


def _load_cupy() -> Any:
    try:
        cupy = importlib.import_module("cupy")
    except ImportError as error:
        raise RuntimeError(
            "The CUDA backend requires CuPy. Install the CuPy package matching your CUDA "
            "driver (for example: uv sync --extra gpu)."
        ) from error
    try:
        device_count = cupy.cuda.runtime.getDeviceCount()
    except Exception as error:
        raise RuntimeError(f"CUDA driver/runtime is unavailable: {error}") from error
    if device_count == 0:
        raise RuntimeError("No CUDA-capable GPU was detected")
    return cupy


class CudaBackend:
    """Compiled CUDA execution backend using NVRTC kernels and CuPy buffers."""

    def __init__(
        self,
        graph: Graph,
        *,
        matmul_mode: str = "cublas",
        enable_experimental_decode_splitk: bool = False,
        enable_experimental_fp16_d32_vec: bool = False,
        decode_splitk_splits: int | None = None,
        workspace_pool: dict[int, Any] | None = None,
    ) -> None:
        if enable_experimental_fp16_d32_vec and not enable_experimental_decode_splitk:
            raise ValueError(
                "enable_experimental_fp16_d32_vec=True requires "
                "enable_experimental_decode_splitk=True"
            )
        self.cp = _load_cupy()
        self.graph = graph
        self.matmul_mode = matmul_mode
        self.enable_experimental_decode_splitk = enable_experimental_decode_splitk
        self.enable_experimental_fp16_d32_vec = enable_experimental_fp16_d32_vec
        self.device_profile: DeviceProfile = DeviceProfile.from_cupy_device()
        self.decode_splitk_plans: dict[str, DecodeSplitKPlan] = {}
        for index, node in enumerate(graph.nodes):
            eligible = (
                is_decode_splitk_eligible(graph, node, device_profile=self.device_profile)
                if enable_experimental_decode_splitk
                else is_decode_splitk_promotion_eligible(
                    graph, node, device_profile=self.device_profile
                )[0]
            )
            if eligible:
                if enable_experimental_decode_splitk:
                    self.decode_splitk_plans[node.id] = select_decode_splitk_plan_for_node(
                        graph,
                        node,
                        device_profile=self.device_profile,
                        forced_splits=decode_splitk_splits,
                        experimental_bh1_long_context=True,
                        experimental_fp16_d32_vec=enable_experimental_fp16_d32_vec,
                        birth=index,
                        death=index,
                    )
                else:
                    self.decode_splitk_plans[node.id] = (
                        select_production_decode_splitk_plan_for_node(
                            graph,
                            node,
                            device_profile=self.device_profile,
                            forced_splits=decode_splitk_splits,
                            birth=index,
                            death=index,
                        )
                    )
        # Dispatch production configs for all non-split-K ATTENTION nodes; opt-in
        # experimental split-K plans are tracked separately so production defaults stay untouched.
        self.attention_dispatches: dict[str, AttentionDispatchResult] = {
            node.id: dispatch_attention(graph, node, device_profile=self.device_profile)
            for node in graph.nodes
            if node.op is Op.ATTENTION and node.id not in self.decode_splitk_plans
        }
        # In production mode, misaligned FP16 d=32 inputs must fall back to the
        # non-experimental Stage 1G kernel rather than experimental scalar split-K.
        self._prod_fallback_dispatches: dict[str, AttentionDispatchResult] = {}
        if not enable_experimental_decode_splitk:
            for node in graph.nodes:
                if node.id in self.decode_splitk_plans and is_splitk_fp16_d32_vec_plan(
                    self.decode_splitk_plans[node.id]
                ):
                    self._prod_fallback_dispatches[node.id] = dispatch_attention(
                        graph, node, device_profile=self.device_profile
                    )
        node_workspaces = (
            {nid: plan.workspace for nid, plan in self.decode_splitk_plans.items()}
            if self.decode_splitk_plans
            else None
        )
        self.memory_plan: MemoryPlan = plan_memory(graph, node_workspaces=node_workspaces)
        self.source = generate_cuda_source(
            graph,
            matmul_mode=matmul_mode,
            device_profile=self.device_profile,
            splitk_plans=self.decode_splitk_plans or None,
            prod_fallback_dispatches=self._prod_fallback_dispatches or None,
        )
        self._constants: dict[str, Any] = {}
        self._kernels: dict[str, Any] = {}
        self._splitk_kernels: dict[str, tuple[Any, Any | None]] = {}
        self._splitk_fallback_kernels: dict[str, Any | None] = {}
        self._splitk_prod_fallback_kernels: dict[str, Any | None] = {}
        self._splitk_ws_views: dict[str, tuple[Any, Any, Any]] = {}
        self._workspace_pool: dict[int, Any] = {} if workspace_pool is None else workspace_pool
        self.workspace_alloc_count: int = 0
        self._ensure_persistent_workspaces()
        for node in graph.nodes:
            if node.op is Op.CONSTANT:
                host = np.asarray(
                    node.attrs["data"], dtype=np.dtype(node.output_type.dtype.value)
                ).reshape(node.output_type.shape)
                self._constants[node.id] = self.cp.asarray(host)
        custom_ops = set(CUSTOM_KERNEL_OPS)
        if matmul_mode != "cublas":
            custom_ops.add(Op.MATMUL)
        if any(node.op in custom_ops for node in graph.nodes):
            self._module = self.cp.RawModule(code=self.source, options=("--std=c++11",))
            for node in graph.nodes:
                if node.op not in custom_ops:
                    continue
                if node.id in self.decode_splitk_plans:
                    sk_plan = self.decode_splitk_plans[node.id]
                    part_name, merge_name = splitk_kernel_names(node.id, sk_plan)
                    fn_part = self._module.get_function(part_name)
                    fn_merge = (
                        self._module.get_function(merge_name)
                        if sk_plan.num_splits > 1 and sk_plan.bh > 0
                        else None
                    )
                    self._splitk_kernels[node.id] = (fn_part, fn_merge)
                    if node.id in self._prod_fallback_dispatches:
                        self._splitk_fallback_kernels[node.id] = None
                        self._splitk_prod_fallback_kernels[node.id] = self._module.get_function(
                            cuda_kernel_name(node.id)
                        )
                    else:
                        fb_name = splitk_fallback_kernel_name(node.id, sk_plan)
                        self._splitk_fallback_kernels[node.id] = (
                            self._module.get_function(fb_name) if fb_name is not None else None
                        )
                        self._splitk_prod_fallback_kernels[node.id] = None
                    self._kernels[node.id] = fn_part
                else:
                    self._kernels[node.id] = self._module.get_function(cuda_kernel_name(node.id))

    def _allocate_aligned_workspace(self, nbytes: int, alignment: int) -> Any:
        raw = self.cp.empty(nbytes, dtype=self.cp.uint8)
        ptr = int(raw.data.ptr)
        if ptr % alignment == 0:
            self.workspace_alloc_count += 1
            return raw
        padded = self.cp.empty(nbytes + alignment, dtype=self.cp.uint8)
        pad_ptr = int(padded.data.ptr)
        shift = (alignment - (pad_ptr % alignment)) % alignment
        self.workspace_alloc_count += 1
        return padded[shift : shift + nbytes]

    def _ensure_persistent_workspaces(self) -> None:
        sizes = self.memory_plan.workspace_buffer_sizes()
        aligns = self.memory_plan.workspace_buffer_alignments()
        for ws_id, req_bytes in sizes.items():
            align = aligns.get(ws_id, 256)
            existing = self._workspace_pool.get(ws_id)
            if (
                existing is None
                or int(existing.nbytes) < req_bytes
                or (int(existing.data.ptr) % align) != 0
            ):
                self._workspace_pool[ws_id] = self._allocate_aligned_workspace(req_bytes, align)
        # Map each node's WorkspaceAllocation (with assigned buffer_id) to precomputed FP32 views.
        ws_by_node = {ws.owner_node_id: ws for ws in self.memory_plan.workspaces}
        null_ptr = np.uint64(0)
        for node_id, sk_plan in self.decode_splitk_plans.items():
            ws = ws_by_node[node_id]
            if sk_plan.num_splits == 1 or sk_plan.bh == 0 or ws.aligned_bytes == 0:
                self._splitk_ws_views[node_id] = (null_ptr, null_ptr, null_ptr)
            else:
                buf = self._workspace_pool[ws.buffer_id]
                pm_elems = sk_plan.bh * sk_plan.num_splits
                po_elems = pm_elems * sk_plan.config.head_dim
                po = buf[ws.offset_po_bytes : ws.offset_po_bytes + po_elems * 4].view(
                    self.cp.float32
                )
                pm = buf[ws.offset_pm_bytes : ws.offset_pm_bytes + pm_elems * 4].view(
                    self.cp.float32
                )
                pl = buf[ws.offset_pl_bytes : ws.offset_pl_bytes + pm_elems * 4].view(
                    self.cp.float32
                )
                self._splitk_ws_views[node_id] = (po, pm, pl)

    def prepare_inputs(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """Validate inputs and stage them onto the current CUDA device."""

        expected = set(self.graph.inputs)
        provided = set(inputs)
        missing = sorted(expected - provided)
        unexpected = sorted(provided - expected)
        if missing:
            raise ValueError(f"Missing graph inputs: {', '.join(missing)}")
        if unexpected:
            raise ValueError(f"Unexpected graph inputs: {', '.join(unexpected)}")
        normalized: dict[str, Any] = {}
        for name in self.graph.inputs:
            tensor_type = self.graph.node(name).output_type
            array = self.cp.asarray(inputs[name])
            if array.shape != tensor_type.shape:
                raise ValueError(
                    f"Input {name!r} has shape {array.shape}; expected {tensor_type.shape}"
                )
            if array.dtype != self.cp.dtype(tensor_type.dtype.value):
                raise ValueError(
                    f"Input {name!r} has dtype {array.dtype}; expected {tensor_type.dtype.value}"
                )
            normalized[name] = array
        return normalized

    def _launch_slice_kernel(self, node: Any, values: Mapping[str, Any], out: Any) -> Any:
        x_type = self.graph.node(node.inputs[0]).output_type
        if x_type.size == 0:
            return out
        if x_type.size > np.iinfo(np.int32).max:
            raise OverflowError("Generated CUDA kernels currently require fewer than 2^31 elements")
        norm_axis = int(node.attrs.get("axis", -1)) % len(x_type.shape)
        outer = math.prod(x_type.shape[:norm_axis])
        inner = math.prod(x_type.shape[norm_axis + 1 :])
        num_slices = outer * inner
        grid_size = min(num_slices, 65_535)
        arguments = (*(values[input_id] for input_id in node.inputs), out, np.int32(num_slices))
        self._kernels[node.id]((grid_size,), (256,), arguments)
        return out

    def _launch_sum_kernel(self, node: Any, values: Mapping[str, Any], out: Any) -> Any:
        x_type = self.graph.node(node.inputs[0]).output_type
        if x_type.size > np.iinfo(np.int32).max:
            raise OverflowError("Generated CUDA kernels currently require fewer than 2^31 elements")
        axis = node.attrs.get("axis")
        if axis is None:
            if x_type.size == 0:
                out.fill(0)
                return out
            self._kernels[node.id](
                (1,), (256,), (values[node.inputs[0]], out, np.int32(x_type.size))
            )
            return out
        if node.output_type.size == 0:
            return out
        norm_axis = int(axis) % len(x_type.shape)
        num_slices = math.prod(x_type.shape[:norm_axis]) * math.prod(x_type.shape[norm_axis + 1 :])
        block_size = 256
        grid_size = min(
            (num_slices + block_size - 1) // block_size
            if x_type.shape[norm_axis] == 0
            else num_slices,
            65_535,
        )
        self._kernels[node.id](
            (grid_size,), (block_size,), (values[node.inputs[0]], out, np.int32(num_slices))
        )
        return out

    def _execute(self, node: Any, values: Mapping[str, Any], out: Any) -> Any:
        cp = self.cp
        if node.op is Op.FUSED:
            size = node.output_type.size
            if size == 0:
                return out
            if size > np.iinfo(np.int32).max:
                raise OverflowError(
                    "Generated CUDA kernels currently require fewer than 2^31 elements"
                )
            block_size = 256
            grid_size = min((size + block_size - 1) // block_size, 65_535)
            arguments = (
                *(values[input_id] for input_id in node.inputs),
                out,
                np.int32(size),
            )
            self._kernels[node.id]((grid_size,), (block_size,), arguments)
            return out
        if node.op in {Op.SOFTMAX, Op.LAYERNORM}:
            return self._launch_slice_kernel(node, values, out)
        if node.op is Op.SUM:
            return self._launch_sum_kernel(node, values, out)
        if node.op is Op.ATTENTION:
            q, k, v = values[node.inputs[0]], values[node.inputs[1]], values[node.inputs[2]]
            for tensor_name, arr in (("q", q), ("k", k), ("v", v)):
                if not arr.flags.c_contiguous:
                    raise ValueError(f"CUDA attention requires C-contiguous {tensor_name} tensor")
            if node.id in self.decode_splitk_plans:
                sk_plan = self.decode_splitk_plans[node.id]
                if sk_plan.bh == 0:
                    return out
                fn_part, fn_merge = self._splitk_kernels[node.id]
                fn_prod_fb = self._splitk_prod_fallback_kernels.get(node.id)
                fn_fallback = self._splitk_fallback_kernels.get(node.id)
                if fn_prod_fb is not None:
                    aligned_u2 = ((int(q.data.ptr) | int(k.data.ptr) | int(v.data.ptr)) & 7) == 0
                    if not aligned_u2:
                        dispatch = self._prod_fallback_dispatches[node.id]
                        if dispatch.grid[0] == 0 or dispatch.grid[1] == 0:
                            return out
                        if dispatch.sk == 0:
                            out.fill(0)
                            return out
                        if dispatch.causal_offset is None:
                            fb_args: tuple[Any, ...] = (
                                q,
                                k,
                                v,
                                out,
                                np.int32(dispatch.bh),
                                np.int32(dispatch.sq),
                                np.int32(dispatch.sk),
                                np.int32(dispatch.scale_bits),
                            )
                        else:
                            fb_args = (
                                q,
                                k,
                                v,
                                out,
                                np.int32(dispatch.bh),
                                np.int32(dispatch.sq),
                                np.int32(dispatch.sk),
                                np.int32(dispatch.scale_bits),
                                np.int32(dispatch.causal_offset),
                            )
                        fn_prod_fb(dispatch.grid, dispatch.block, fb_args)
                        return out
                    launch_part = fn_part
                elif fn_fallback is not None:
                    aligned_u2 = ((int(q.data.ptr) | int(k.data.ptr) | int(v.data.ptr)) & 7) == 0
                    launch_part = fn_part if aligned_u2 else fn_fallback
                else:
                    launch_part = fn_part
                po, pm, pl = self._splitk_ws_views[node.id]
                if sk_plan.causal_offset is None:
                    part_args: tuple[Any, ...] = (
                        q,
                        k,
                        v,
                        out,
                        po,
                        pm,
                        pl,
                        np.int32(sk_plan.bh),
                        np.int32(sk_plan.sk),
                        np.int32(sk_plan.scale_bits),
                        np.int32(sk_plan.num_splits),
                    )
                else:
                    part_args = (
                        q,
                        k,
                        v,
                        out,
                        po,
                        pm,
                        pl,
                        np.int32(sk_plan.bh),
                        np.int32(sk_plan.sk),
                        np.int32(sk_plan.scale_bits),
                        np.int32(sk_plan.num_splits),
                        np.int32(sk_plan.causal_offset),
                    )
                launch_part(sk_plan.grid_partial, sk_plan.block_partial, part_args)
                if sk_plan.num_splits > 1 and fn_merge is not None:
                    fn_merge(
                        sk_plan.grid_merge,
                        sk_plan.block_merge,
                        (
                            po,
                            pm,
                            pl,
                            out,
                            np.int32(sk_plan.bh),
                            np.int32(sk_plan.num_splits),
                        ),
                    )
                return out
            dispatch = self.attention_dispatches[node.id]
            if dispatch.grid[0] == 0 or dispatch.grid[1] == 0:
                return out
            if dispatch.sk == 0:
                out.fill(0)
                return out
            if dispatch.causal_offset is None:
                attn_args: tuple[Any, ...] = (
                    q,
                    k,
                    v,
                    out,
                    np.int32(dispatch.bh),
                    np.int32(dispatch.sq),
                    np.int32(dispatch.sk),
                    np.int32(dispatch.scale_bits),
                )
            else:
                attn_args = (
                    q,
                    k,
                    v,
                    out,
                    np.int32(dispatch.bh),
                    np.int32(dispatch.sq),
                    np.int32(dispatch.sk),
                    np.int32(dispatch.scale_bits),
                    np.int32(dispatch.causal_offset),
                )
            self._kernels[node.id](dispatch.grid, dispatch.block, attn_args)
            return out
        operands = [values[input_id] for input_id in node.inputs]
        binary_ops = {
            Op.ADD: cp.add,
            Op.SUB: cp.subtract,
            Op.MUL: cp.multiply,
            Op.DIV: cp.divide,
        }
        if node.op in binary_ops:
            return binary_ops[node.op](operands[0], operands[1], out=out)
        if node.op is Op.RELU:
            return cp.maximum(operands[0], 0, out=out)
        unary_ops = {
            Op.EXP: cp.exp,
            Op.TANH: cp.tanh,
            Op.NEG: cp.negative,
            Op.SQRT: cp.sqrt,
        }
        if node.op in unary_ops:
            return unary_ops[node.op](operands[0], out=out)
        if node.op is Op.MATMUL:
            if self.matmul_mode == "cublas":
                return cp.matmul(operands[0], operands[1], out=out)
            m, k = self.graph.node(node.inputs[0]).output_type.shape
            n = self.graph.node(node.inputs[1]).output_type.shape[1]
            if m == 0 or n == 0:
                return out
            if max(m, k, n) > np.iinfo(np.int32).max:
                raise OverflowError("Generated GEMM kernels require dimensions < 2^31")
            grid, block = matmul_launch_dims(self.graph, node, self.matmul_mode)
            self._kernels[node.id](
                grid,
                block,
                (operands[0], operands[1], out, np.int32(m), np.int32(k), np.int32(n)),
            )
            return out
        if node.op is Op.RESHAPE:
            return cp.reshape(operands[0], node.output_type.shape)
        if node.op is Op.TRANSPOSE:
            return cp.transpose(operands[0], axes=node.attrs.get("axes"))
        raise ValueError(f"Unsupported CUDA operation {node.op.value}")

    def allocate_buffers(self) -> dict[int, Any]:
        """Pre-allocate device activation buffers for reuse across timed iterations."""

        buffers: dict[int, Any] = {}
        for allocation in self.memory_plan.assignments.values():
            if allocation.buffer_id not in buffers:
                buffers[allocation.buffer_id] = self.cp.empty(
                    allocation.shape, dtype=self.cp.dtype(allocation.dtype.value)
                )
        return buffers

    def run_allocated(
        self,
        device_inputs: Mapping[str, Any],
        buffers: Mapping[int, Any],
        *,
        copy_outputs: bool = False,
    ) -> dict[str, Any]:
        """Execute into pre-allocated device buffers, optionally isolating outputs."""

        values = dict(device_inputs)
        values.update(self._constants)
        for node in self.graph.nodes:
            if node.op in {Op.INPUT, Op.CONSTANT}:
                continue
            destination = buffers[self.memory_plan.assignments[node.id].buffer_id]
            result = self._execute(node, values, destination)
            if result is not destination:
                destination[...] = result
            values[node.id] = destination
        if copy_outputs:
            return {output: values[output].copy() for output in self.graph.outputs}
        return {output: values[output] for output in self.graph.outputs}

    def run_device(self, device_inputs: Mapping[str, Any]) -> dict[str, Any]:
        """Execute using already-staged device inputs without host-to-device copies."""

        return self.run_allocated(device_inputs, self.allocate_buffers(), copy_outputs=True)

    def run(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        return self.run_device(self.prepare_inputs(inputs))

    def measure_event_ms(self, call: Callable[[], Any]) -> float:
        """Measure one GPU invocation in milliseconds using CUDA stream events."""

        start = self.cp.cuda.Event()
        end = self.cp.cuda.Event()
        start.record()
        call()
        end.record()
        end.synchronize()
        return float(self.cp.cuda.get_elapsed_time(start, end))

    def synchronize(self) -> None:
        self.cp.cuda.get_current_stream().synchronize()
