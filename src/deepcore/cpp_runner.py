"""Export DeepCore execution plans and run them via the standalone C++20 NVRTC runner."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .backends.attention_registry import (
    AttentionDispatchResult,
    DecodeSplitKPlan,
    DeviceProfile,
    dispatch_attention,
    is_decode_splitk_eligible,
    is_decode_splitk_promotion_eligible,
    select_decode_splitk_plan_for_node,
    select_production_decode_splitk_plan_for_node,
)
from .backends.cuda_codegen import (
    cuda_kernel_name,
    generate_cuda_source,
    is_splitk_fp16_d32_vec_plan,
    matmul_launch_dims,
    splitk_fallback_kernel_name,
    splitk_kernel_names,
)
from .evaluate import constant_array, normalize_numpy_inputs
from .ir import Graph, Op
from .memory import MemoryPlan, plan_memory

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CPP_SOURCE = _REPO_ROOT / "cpp" / "deepcore_runner.cpp"
_DEFAULT_BUILD_DIR = _REPO_ROOT / "cpp" / "build"


@dataclass(frozen=True, slots=True)
class CppRunResult:
    outputs: dict[str, np.ndarray]
    device: str
    buffers_allocated: int
    ops_executed: int
    cpp_cuda_events_median_ms: float
    stdout: str
    workspaces_allocated: int = 0
    workspace_bytes: int = 0


def _op_launch_spec(
    graph: Graph,
    node: Any,
    memory_plan: MemoryPlan,
    *,
    matmul_mode: str = "tiled",
    attention_dispatch: AttentionDispatchResult | None = None,
    splitk_plan: DecodeSplitKPlan | None = None,
    prod_fallback_dispatch: AttentionDispatchResult | None = None,
    ws_by_node: Mapping[str, Any] | None = None,
) -> str:
    out_buf_id = memory_plan.assignments[node.id].buffer_id
    kernel_name = cuda_kernel_name(node.id)
    if node.op is Op.FUSED:
        size = node.output_type.size
        grid_x = min((size + 255) // 256, 65_535) if size > 0 else 0
        scalars = [size]
        in_ids = list(node.inputs)
        return (
            f"OP {node.id} elementwise {kernel_name} {grid_x} 1 256 1 "
            f"{out_buf_id} {len(scalars)} {len(in_ids)} "
            f"{' '.join(str(s) for s in scalars)} {' '.join(in_ids)}"
        )
    if node.op is Op.MATMUL:
        m, k = graph.node(node.inputs[0]).output_type.shape
        n = graph.node(node.inputs[1]).output_type.shape[1]
        (grid_x, grid_y), (block_x, block_y) = matmul_launch_dims(graph, node, matmul_mode)
        scalars = [m, k, n]
        in_ids = list(node.inputs)
        return (
            f"OP {node.id} gemm {kernel_name} {grid_x} {grid_y} {block_x} {block_y} "
            f"{out_buf_id} {len(scalars)} {len(in_ids)} "
            f"{' '.join(str(s) for s in scalars)} {' '.join(in_ids)}"
        )
    if node.op in {Op.SOFTMAX, Op.LAYERNORM}:
        x_type = graph.node(node.inputs[0]).output_type
        norm_axis = int(node.attrs.get("axis", -1)) % len(x_type.shape)
        num_slices = math.prod(x_type.shape[:norm_axis]) * math.prod(x_type.shape[norm_axis + 1 :])
        grid_x = min(num_slices, 65_535) if x_type.size > 0 else 0
        scalars = [num_slices]
        in_ids = list(node.inputs)
        return (
            f"OP {node.id} slice {kernel_name} {grid_x} 1 256 1 "
            f"{out_buf_id} {len(scalars)} {len(in_ids)} "
            f"{' '.join(str(s) for s in scalars)} {' '.join(in_ids)}"
        )
    if node.op is Op.SUM:
        x_type = graph.node(node.inputs[0]).output_type
        axis = node.attrs.get("axis")
        if axis is None:
            grid_x = 1 if x_type.size > 0 else 0
            scalars = [x_type.size]
        else:
            norm_axis = int(axis) % len(x_type.shape)
            num_slices = math.prod(x_type.shape[:norm_axis]) * math.prod(
                x_type.shape[norm_axis + 1 :]
            )
            grid_x = (
                min(
                    (num_slices + 255) // 256 if x_type.shape[norm_axis] == 0 else num_slices,
                    65_535,
                )
                if node.output_type.size > 0
                else 0
            )
            scalars = [num_slices]
        in_ids = list(node.inputs)
        return (
            f"OP {node.id} sum {kernel_name} {grid_x} 1 256 1 "
            f"{out_buf_id} {len(scalars)} {len(in_ids)} "
            f"{' '.join(str(s) for s in scalars)} {' '.join(in_ids)}"
        )
    if node.op is Op.ATTENTION:
        if splitk_plan is not None:
            part_name, merge_name = splitk_kernel_names(node.id, splitk_plan)
            cfg = splitk_plan.config
            ws = ws_by_node[node.id] if ws_by_node is not None else splitk_plan.workspace
            grid_x, grid_y = splitk_plan.grid_partial
            block_x, block_y = splitk_plan.block_partial
            scalars = [
                splitk_plan.bh,
                splitk_plan.sk,
                splitk_plan.scale_bits,
                splitk_plan.num_splits,
            ]
            has_off = 1 if splitk_plan.causal_offset is not None else 0
            off_val = splitk_plan.causal_offset if splitk_plan.causal_offset is not None else -1
            if has_off:
                assert splitk_plan.causal_offset is not None
                scalars.append(splitk_plan.causal_offset)
            use_merge = splitk_plan.num_splits > 1 and splitk_plan.bh > 0
            ws_id = ws.buffer_id if use_merge else -1
            off_po = ws.offset_po_bytes if use_merge else 0
            off_pm = ws.offset_pm_bytes if use_merge else 0
            off_pl = ws.offset_pl_bytes if use_merge else 0
            m_name = merge_name if use_merge else "none"
            m_gx = splitk_plan.grid_merge[0] if use_merge else 0
            m_bx = splitk_plan.block_merge[0] if use_merge else 0
            in_ids = list(node.inputs)
            meta_line = (
                f"SPLITK_META {node.id} {cfg.config_id} {cfg.precision} {cfg.io_dtype} "
                f"{splitk_plan.num_splits} {splitk_plan.bh} {splitk_plan.sk} {cfg.head_dim} "
                f"{splitk_plan.valid_k} {1 if splitk_plan.causal else 0} {has_off} {off_val} "
                f"{ws_id} {off_po} {off_pm} {off_pl} {cfg.static_smem_bytes} "
                f"{cfg.min_compute_capability} {cfg.target_arch} {m_name} {m_gx} {m_bx}\n"
            )
            if prod_fallback_dispatch is not None:
                fb_cfg = prod_fallback_dispatch.config
                fb_line = (
                    f"SPLITK_PROD_FALLBACK {node.id} {kernel_name} "
                    f"{prod_fallback_dispatch.grid[0]} {prod_fallback_dispatch.grid[1]} "
                    f"{prod_fallback_dispatch.block[0]} {prod_fallback_dispatch.block[1]} "
                    f"{fb_cfg.static_smem_bytes} {fb_cfg.min_compute_capability}\n"
                )
            else:
                fb_name = splitk_fallback_kernel_name(node.id, splitk_plan)
                fb_line = f"SPLITK_FALLBACK {node.id} {fb_name}\n" if fb_name is not None else ""
            return (
                meta_line
                + fb_line
                + f"OP {node.id} attention_splitk {part_name} {grid_x} {grid_y} {block_x} {block_y} "
                f"{out_buf_id} {len(scalars)} {len(in_ids)} "
                f"{' '.join(str(s) for s in scalars)} {' '.join(in_ids)}"
            )
        res = dispatch_attention(graph, node) if attention_dispatch is None else attention_dispatch
        grid_x, grid_y = res.grid
        block_x, block_y = res.block
        scalars = [res.bh, res.sq, res.sk, res.scale_bits]
        if res.causal_offset is not None:
            scalars.append(res.causal_offset)
        in_ids = list(node.inputs)
        cfg = res.config
        meta_line = (
            f"META {node.id} {cfg.config_id} {res.precision} {res.io_dtype} "
            f"{cfg.static_smem_bytes} {cfg.dynamic_smem_bytes} {cfg.min_compute_capability} "
            f"{cfg.target_arch}\n"
        )
        return (
            meta_line
            + f"OP {node.id} attention {kernel_name} {grid_x} {grid_y} {block_x} {block_y} "
            f"{out_buf_id} {len(scalars)} {len(in_ids)} "
            f"{' '.join(str(s) for s in scalars)} {' '.join(in_ids)}"
        )
    raise ValueError(
        "C++ runner currently supports FUSED, MATMUL, SOFTMAX, LAYERNORM, SUM, and ATTENTION; "
        f"got {node.op.value}"
    )


def export_execution_plan(
    graph: Graph,
    inputs: Mapping[str, Any],
    destination: str | os.PathLike[str],
    *,
    matmul_mode: str = "tiled",
    device_profile: DeviceProfile | None = None,
    enable_experimental_decode_splitk: bool = False,
    enable_experimental_fp16_d32_vec: bool = False,
    decode_splitk_splits: int | None = None,
) -> Path:
    """Write CUDA source, planned buffers, constants, inputs, and a .dplan manifest."""

    if matmul_mode not in {"naive", "tiled", "tiled_reg", "auto"}:
        raise ValueError("C++ runner requires matmul_mode 'naive', 'tiled', 'tiled_reg', or 'auto'")
    if enable_experimental_fp16_d32_vec and not enable_experimental_decode_splitk:
        raise ValueError(
            "enable_experimental_fp16_d32_vec=True requires enable_experimental_decode_splitk=True"
        )
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    normalized = normalize_numpy_inputs(graph, inputs)
    splitk_plans: dict[str, DecodeSplitKPlan] = {}
    for index, node in enumerate(graph.nodes):
        eligible = (
            is_decode_splitk_eligible(graph, node, device_profile=device_profile)
            if enable_experimental_decode_splitk
            else is_decode_splitk_promotion_eligible(graph, node, device_profile=device_profile)[0]
        )
        if eligible:
            if enable_experimental_decode_splitk:
                splitk_plans[node.id] = select_decode_splitk_plan_for_node(
                    graph,
                    node,
                    device_profile=device_profile,
                    forced_splits=decode_splitk_splits,
                    experimental_bh1_long_context=True,
                    experimental_fp16_d32_vec=enable_experimental_fp16_d32_vec,
                    birth=index,
                    death=index,
                )
            else:
                splitk_plans[node.id] = select_production_decode_splitk_plan_for_node(
                    graph,
                    node,
                    device_profile=device_profile,
                    forced_splits=decode_splitk_splits,
                    birth=index,
                    death=index,
                )
    node_workspaces = (
        {nid: plan.workspace for nid, plan in splitk_plans.items()} if splitk_plans else None
    )
    memory_plan = plan_memory(graph, node_workspaces=node_workspaces)
    ws_by_node = {ws.owner_node_id: ws for ws in memory_plan.workspaces}
    attention_dispatches = {
        node.id: dispatch_attention(graph, node, device_profile=device_profile)
        for node in graph.nodes
        if node.op is Op.ATTENTION and node.id not in splitk_plans
    }
    prod_fallback_dispatches: dict[str, AttentionDispatchResult] = {}
    if not enable_experimental_decode_splitk:
        for node in graph.nodes:
            if node.id in splitk_plans and is_splitk_fp16_d32_vec_plan(splitk_plans[node.id]):
                prod_fallback_dispatches[node.id] = dispatch_attention(
                    graph, node, device_profile=device_profile
                )

    cu_path = dest / "kernels.cu"
    cu_path.write_text(
        generate_cuda_source(
            graph,
            matmul_mode=matmul_mode,
            device_profile=device_profile,
            splitk_plans=splitk_plans or None,
            prod_fallback_dispatches=prod_fallback_dispatches or None,
        ),
        encoding="utf-8",
    )

    lines = [f"CUDA_SOURCE {cu_path.resolve()}"]

    unique_buffers: dict[int, int] = {}
    for alloc in memory_plan.assignments.values():
        unique_buffers[alloc.buffer_id] = alloc.nbytes
    for buffer_id in sorted(unique_buffers):
        lines.append(f"BUFFER {buffer_id} {unique_buffers[buffer_id]}")

    ws_sizes = memory_plan.workspace_buffer_sizes()
    ws_aligns = memory_plan.workspace_buffer_alignments()
    ws_raw: dict[int, int] = {}
    for ws in memory_plan.workspaces:
        if ws.aligned_bytes > 0 and ws.buffer_id >= 0:
            ws_raw[ws.buffer_id] = max(ws_raw.get(ws.buffer_id, 0), ws.raw_bytes)
    for ws_id, aligned_bytes in ws_sizes.items():
        lines.append(
            f"WORKSPACE {ws_id} float32 {aligned_bytes} {ws_raw[ws_id]} {ws_aligns[ws_id]}"
        )

    for node in graph.nodes:
        if node.op is Op.CONSTANT:
            arr = np.ascontiguousarray(constant_array(node))
            blob_path = (dest / f"const_{node.id}.bin").resolve()
            blob_path.write_bytes(arr.tobytes())
            lines.append(f"CONSTANT {node.id} {arr.nbytes} {blob_path}")
        elif node.op is Op.INPUT:
            arr = np.ascontiguousarray(normalized[node.id])
            blob_path = (dest / f"input_{node.id}.bin").resolve()
            blob_path.write_bytes(arr.tobytes())
            lines.append(f"INPUT {node.id} {arr.nbytes} {blob_path}")

    for node in graph.nodes:
        if node.op in {Op.INPUT, Op.CONSTANT}:
            continue
        lines.append(
            _op_launch_spec(
                graph,
                node,
                memory_plan,
                matmul_mode=matmul_mode,
                attention_dispatch=attention_dispatches.get(node.id),
                splitk_plan=splitk_plans.get(node.id),
                prod_fallback_dispatch=prod_fallback_dispatches.get(node.id),
                ws_by_node=ws_by_node,
            )
        )

    for out_name in graph.outputs:
        alloc = memory_plan.assignments[out_name]
        out_path = (dest / f"out_{out_name}.bin").resolve()
        lines.append(f"OUTPUT {out_name} {alloc.buffer_id} {alloc.nbytes} {out_path}")

    plan_path = dest / "plan.dplan"
    plan_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return plan_path


def _supports_cpp20_x64(compiler: str) -> bool:
    """Verify a compiler executes cleanly, targets 64-bit, and accepts C++20."""

    name = Path(compiler).name.lower()
    if "cl" in name and "clang" not in name:
        try:
            proc = subprocess.run([compiler], capture_output=True, text=True, check=False)
            return proc.returncode == 0
        except OSError:
            return False
    try:
        machine = subprocess.run(
            [compiler, "-dumpmachine"], capture_output=True, text=True, check=False
        )
        if machine.returncode != 0 or "64" not in machine.stdout:
            return False
        probe = subprocess.run(
            [compiler, "-std=c++20", "-x", "c++", "-E", "-"],
            input="int main() { return 0; }\n",
            capture_output=True,
            text=True,
            check=False,
        )
        return probe.returncode == 0
    except OSError:
        return False


def find_cxx_compiler() -> str | None:
    """Locate a 64-bit C++20-capable compiler on PATH or standard WinLibs/LLVM locations."""

    candidates: list[str] = []
    for candidate in ("g++", "clang++", "cl"):
        found = shutil.which(candidate)
        if found is not None:
            candidates.append(found)
    if sys.platform == "win32":
        winget_pkgs = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.exists():
            for exe_name in ("g++.exe", "clang++.exe"):
                candidates.extend(str(p) for p in sorted(winget_pkgs.glob(f"*/**/bin/{exe_name}")))
    for path in dict.fromkeys(candidates):
        if _supports_cpp20_x64(path):
            return path
    return None


def find_nvrtc_library() -> Path | None:
    """Locate the NVRTC shared library inside the active Python environment, CUDA_PATH, or PATH."""

    if sys.platform == "win32":
        lib_name = "nvrtc64_120_0.dll"
        venv_candidate = (
            Path(sys.prefix) / "Lib" / "site-packages" / "nvidia" / "cuda_nvrtc" / "bin" / lib_name
        )
        if venv_candidate.is_file():
            return venv_candidate
        cuda_path = os.environ.get("CUDA_PATH")
        if cuda_path:
            matches = sorted((Path(cuda_path) / "bin").glob("nvrtc64_*.dll"))
            if matches:
                return matches[-1]
    else:
        lib_name = "libnvrtc.so"
        matches = sorted(
            Path(sys.prefix).glob("lib/python*/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so*")
        )
        if matches:
            return matches[0]
        cuda_path = os.environ.get("CUDA_PATH")
        if cuda_path:
            matches = sorted((Path(cuda_path) / "lib64").glob("libnvrtc.so*"))
            if matches:
                return matches[0]
    found = shutil.which(lib_name)
    return Path(found) if found is not None else None


def build_cpp_runner(build_dir: str | os.PathLike[str] = _DEFAULT_BUILD_DIR) -> Path:
    """Compile cpp/deepcore_runner.cpp with C++20 optimization enabled."""

    if not _CPP_SOURCE.is_file():
        raise RuntimeError(
            "deepcore_runner.cpp was not found; deepcore cpp-run requires a source checkout "
            "or editable installation."
        )
    compiler = find_cxx_compiler()
    if compiler is None:
        raise RuntimeError("No C++20 compiler (g++, clang++, or cl) was found on PATH.")
    out_dir = Path(build_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "deepcore_runner.exe" if sys.platform == "win32" else "deepcore_runner"
    binary = out_dir / exe_name
    if binary.exists() and binary.stat().st_mtime >= _CPP_SOURCE.stat().st_mtime:
        return binary

    compiler_name = Path(compiler).name.lower()
    if "cl" in compiler_name and "clang" not in compiler_name:
        cmd = [compiler, "/std:c++20", "/O2", "/EHsc", str(_CPP_SOURCE), f"/Fe:{binary}"]
    else:
        cmd = [compiler, "-std=c++20", "-O2", str(_CPP_SOURCE), "-o", str(binary)]
        if sys.platform == "win32":
            cmd.append("-static")
        else:
            cmd.append("-ldl")
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Failed compiling C++20 runner:\n{result.stdout}\n{result.stderr}")
    return binary


def run_cpp_plan(
    graph: Graph,
    inputs: Mapping[str, Any],
    work_dir: str | os.PathLike[str],
    *,
    matmul_mode: str = "tiled",
    warmup: int = 10,
    repeat: int = 50,
    build_dir: str | os.PathLike[str] = _DEFAULT_BUILD_DIR,
    device_profile: DeviceProfile | None = None,
    enable_experimental_decode_splitk: bool = False,
    enable_experimental_fp16_d32_vec: bool = False,
    decode_splitk_splits: int | None = None,
) -> CppRunResult:
    """Compile and execute a DeepCore graph via the standalone C++20 CUDA/NVRTC runner."""

    plan_path = export_execution_plan(
        graph,
        inputs,
        work_dir,
        matmul_mode=matmul_mode,
        device_profile=device_profile,
        enable_experimental_decode_splitk=enable_experimental_decode_splitk,
        enable_experimental_fp16_d32_vec=enable_experimental_fp16_d32_vec,
        decode_splitk_splits=decode_splitk_splits,
    )
    binary = build_cpp_runner(build_dir=build_dir)
    nvrtc_path = find_nvrtc_library()
    cmd = [str(binary), str(plan_path), "--warmup", str(warmup), "--repeat", str(repeat)]
    if nvrtc_path is not None:
        cmd.extend(["--nvrtc", str(nvrtc_path)])
    env = os.environ.copy()
    if nvrtc_path is not None:
        env["PATH"] = f"{nvrtc_path.parent}{os.pathsep}{env.get('PATH', '')}"
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"C++20 runner failed:\n{proc.stdout}\n{proc.stderr}")

    parsed: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            key, val = line.split("=", 1)
            parsed[key.strip()] = val.strip()

    dest = Path(work_dir)
    outputs: dict[str, np.ndarray] = {}
    for out_name in graph.outputs:
        tensor_type = graph.node(out_name).output_type
        raw = (dest / f"out_{out_name}.bin").read_bytes()
        outputs[out_name] = (
            np.frombuffer(raw, dtype=np.dtype(tensor_type.dtype.value))
            .reshape(tensor_type.shape)
            .copy()
        )

    return CppRunResult(
        outputs=outputs,
        device=parsed["device"],
        buffers_allocated=int(parsed["buffers_allocated"]),
        ops_executed=int(parsed["ops_executed"]),
        cpp_cuda_events_median_ms=float(parsed["cpp_cuda_events_median_ms"]),
        stdout=proc.stdout,
        workspaces_allocated=int(parsed.get("workspaces_allocated", "0")),
        workspace_bytes=int(parsed.get("workspace_bytes", "0")),
    )
