"""Command-line demo, differential check, code generation, and benchmarks."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any, cast

import numpy as np

from . import __version__
from .benchmark import benchmark_pair
from .compiler import Backend, compile_graph
from .examples import build_mlp
from .passes import optimize_graph


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--width", type=int, default=64, help="input and hidden width")
    parser.add_argument("--batch", type=int, default=32, help="batch size")


def _write_text(destination: str | None, content: str) -> None:
    if destination is None:
        print(content, end="")
        return
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _host_arrays(outputs: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        name: value.get() if hasattr(value, "get") else np.asarray(value)
        for name, value in outputs.items()
    }


def _demo(args: argparse.Namespace) -> int:
    graph, inputs = build_mlp(args.width, args.batch)
    baseline = compile_graph(graph, args.backend, optimize=False)
    optimized = compile_graph(graph, args.backend, optimize=True)
    expected = _host_arrays(baseline.run(inputs))
    actual = _host_arrays(optimized.run(inputs))
    errors = {name: float(np.max(np.abs(actual[name] - expected[name]))) for name in expected}
    max_error = max(errors.values())
    correct = all(
        np.allclose(actual[name], expected[name], rtol=2e-5, atol=2e-6) for name in expected
    )
    print(f"backend={args.backend}")
    print(f"baseline_nodes={len(baseline.graph)} optimized_nodes={len(optimized.graph)}")
    print(f"baseline_modeled_activation_bytes={baseline.memory_plan.naive_bytes}")
    print(
        f"optimized_modeled_activation_bytes={optimized.memory_plan.naive_bytes} "
        f"planned_graph_buffer_bytes={optimized.memory_plan.planned_bytes}"
    )
    print(f"max_abs_error={max_error:.9g}")
    print(f"correct={'yes' if correct else 'no'}")
    return 0 if correct else 1


def _metadata(
    backend_name: str,
    width: int,
    batch: int,
    baseline: Backend,
    optimized: Backend,
    *,
    dtype: str = "float32",
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "backend": backend_name,
        "width": width,
        "batch": batch,
        "dtype": dtype,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "baseline_nodes": len(baseline.graph),
        "optimized_nodes": len(optimized.graph),
        "baseline_memory": baseline.memory_plan.to_dict(),
        "optimized_memory": optimized.memory_plan.to_dict(),
    }
    if backend_name == "cuda":
        cp = cast(Any, optimized).cp
        properties = cp.cuda.runtime.getDeviceProperties(0)
        device_name = properties["name"]
        if isinstance(device_name, bytes):
            device_name = device_name.decode("utf-8")
        metadata.update(
            {
                "device": device_name,
                "cupy": cp.__version__,
                "cuda_driver": cp.cuda.runtime.driverGetVersion(),
                "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
            }
        )
    return metadata


def _benchmark(args: argparse.Namespace) -> int:
    graph, inputs = build_mlp(args.width, args.batch)
    baseline = compile_graph(graph, args.backend, optimize=False)
    optimized = compile_graph(graph, args.backend, optimize=True)
    synchronize = getattr(optimized, "synchronize", None)
    result = benchmark_pair(
        lambda: baseline.run(inputs),
        lambda: optimized.run(inputs),
        warmup=args.warmup,
        repeats=args.repeat,
        synchronize=synchronize,
    )
    payload = result.to_dict()
    event_result = None
    if args.backend == "cuda":
        cuda_baseline = cast(Any, baseline)
        cuda_optimized = cast(Any, optimized)
        device_inputs = cuda_optimized.prepare_inputs(inputs)
        event_result = benchmark_pair(
            lambda: cuda_baseline.run_device(device_inputs),
            lambda: cuda_optimized.run_device(device_inputs),
            warmup=args.warmup,
            repeats=args.repeat,
            synchronize=synchronize,
            timer=cuda_optimized.measure_event_ms,
        )
        payload["cuda_events"] = event_result.to_dict()
    payload["metadata"] = _metadata(args.backend, args.width, args.batch, baseline, optimized)
    content = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    _write_text(args.output, content)
    if args.output:
        print(f"wrote={args.output}")
    print(
        f"baseline_median_ms={result.baseline.median_ms:.6f} "
        f"optimized_median_ms={result.optimized.median_ms:.6f}"
    )
    print(f"speedup={result.speedup:.3f}x" if result.speedup is not None else "speedup=n/a")
    if event_result is not None:
        print(
            f"cuda_events_baseline_median_ms={event_result.baseline.median_ms:.6f} "
            f"cuda_events_optimized_median_ms={event_result.optimized.median_ms:.6f}"
        )
        print(
            f"cuda_events_speedup={event_result.speedup:.3f}x"
            if event_result.speedup is not None
            else "cuda_events_speedup=n/a"
        )
    return 0


def _cuda_source(args: argparse.Namespace) -> int:
    from .backends.cuda_codegen import generate_cuda_source

    graph, _ = build_mlp(args.width, args.batch)
    source = generate_cuda_source(optimize_graph(graph), matmul_mode=args.matmul_mode)
    _write_text(args.output, source)
    if args.output:
        print(f"wrote={args.output}")
    return 0


def _parse_gemm_shapes(sizes_arg: str, shapes_arg: str | None) -> list[tuple[int, int, int]]:
    if shapes_arg is not None:
        parsed: list[tuple[int, int, int]] = []
        for token in shapes_arg.split(","):
            item = token.strip().lower()
            if not item:
                continue
            parts = item.split("x")
            if len(parts) != 3:
                raise ValueError(f"Invalid GEMM shape {token!r}; expected MxKxN")
            m, k, n = (int(part) for part in parts)
            if m <= 0 or k < 0 or n <= 0:
                raise ValueError(f"GEMM dimensions must satisfy M>0, K>=0, N>0; got {token!r}")
            parsed.append((m, k, n))
        if not parsed:
            raise ValueError("At least one matrix shape is required")
        return parsed
    sizes = [int(item.strip()) for item in sizes_arg.split(",") if item.strip()]
    if not sizes:
        raise ValueError("At least one matrix size is required")
    return [(dim, dim, dim) for dim in sizes]


def _measure_gemm_variant(
    backend: Any,
    inputs: dict[str, np.ndarray],
    device_inputs: dict[str, Any],
    *,
    warmup: int,
    repeats: int,
    flops: float,
) -> dict[str, Any]:
    from .benchmark import measure

    buffers = backend.allocate_buffers()
    kernel_only = measure(
        lambda: backend.run_allocated(device_inputs, buffers, copy_outputs=False),
        warmup=warmup,
        repeats=repeats,
        synchronize=backend.synchronize,
        timer=backend.measure_event_ms,
    )
    run_dev = measure(
        lambda: backend.run_device(device_inputs),
        warmup=warmup,
        repeats=repeats,
        synchronize=backend.synchronize,
        timer=backend.measure_event_ms,
    )
    end_to_end = measure(
        lambda: backend.run(inputs),
        warmup=warmup,
        repeats=repeats,
        synchronize=backend.synchronize,
    )
    return {
        **run_dev.to_dict(),
        "tflops": flops / (run_dev.median_ms * 1e9) if run_dev.median_ms > 0 else 0.0,
        "kernel_only": {
            **kernel_only.to_dict(),
            "tflops": flops / (kernel_only.median_ms * 1e9) if kernel_only.median_ms > 0 else 0.0,
        },
        "end_to_end_host": end_to_end.to_dict(),
    }


def _gemm_benchmark(args: argparse.Namespace) -> int:
    from .builder import GraphBuilder
    from .evaluate import evaluate_graph
    from .ir import DType

    rng = np.random.default_rng(7)
    shapes = _parse_gemm_shapes(args.sizes, args.shapes)
    dtype = DType(args.dtype)
    np_dtype = np.dtype(dtype.value)
    results: list[dict[str, Any]] = []
    last_cublas: Any = None
    last_tiled: Any = None
    for m, k, n in shapes:
        builder = GraphBuilder()
        a = builder.input("a", (m, k), dtype=dtype)
        b = builder.input("b", (k, n), dtype=dtype)
        graph = builder.build(builder.matmul(a, b, name="c"))
        inputs = {
            "a": rng.normal(0, 0.25, size=(m, k)).astype(np_dtype),
            "b": rng.normal(0, 0.25, size=(k, n)).astype(np_dtype),
        }
        expected_np = evaluate_graph(graph, inputs)["c"]
        cublas = cast(Any, compile_graph(graph, "cuda", optimize=False, matmul_mode="cublas"))
        naive = cast(Any, compile_graph(graph, "cuda", optimize=False, matmul_mode="naive"))
        tiled = cast(Any, compile_graph(graph, "cuda", optimize=False, matmul_mode="tiled"))
        tiled_reg = cast(Any, compile_graph(graph, "cuda", optimize=False, matmul_mode="tiled_reg"))
        last_cublas, last_tiled = cublas, tiled

        device_inputs = cublas.prepare_inputs(inputs)
        ref_cublas = cublas.run_device(device_inputs)["c"].get()
        naive_out = naive.run_device(device_inputs)["c"].get()
        tiled_out = tiled.run_device(device_inputs)["c"].get()
        tiled_reg_out = tiled_reg.run_device(device_inputs)["c"].get()

        flops = 2.0 * m * k * n
        cublas_stats = _measure_gemm_variant(
            cublas, inputs, device_inputs, warmup=args.warmup, repeats=args.repeat, flops=flops
        )
        naive_stats = _measure_gemm_variant(
            naive, inputs, device_inputs, warmup=args.warmup, repeats=args.repeat, flops=flops
        )
        tiled_stats = _measure_gemm_variant(
            tiled, inputs, device_inputs, warmup=args.warmup, repeats=args.repeat, flops=flops
        )
        tiled_reg_stats = _measure_gemm_variant(
            tiled_reg, inputs, device_inputs, warmup=args.warmup, repeats=args.repeat, flops=flops
        )

        naive_stats["max_abs_error_vs_cublas"] = float(np.max(np.abs(naive_out - ref_cublas)))
        naive_stats["max_abs_error_vs_numpy"] = float(np.max(np.abs(naive_out - expected_np)))
        tiled_stats["max_abs_error_vs_cublas"] = float(np.max(np.abs(tiled_out - ref_cublas)))
        tiled_stats["max_abs_error_vs_numpy"] = float(np.max(np.abs(tiled_out - expected_np)))
        tiled_stats["speedup_vs_naive"] = (
            naive_stats["median_ms"] / tiled_stats["median_ms"]
            if tiled_stats["median_ms"] > 0
            else None
        )
        tiled_stats["kernel_only"]["speedup_vs_naive"] = (
            naive_stats["kernel_only"]["median_ms"] / tiled_stats["kernel_only"]["median_ms"]
            if tiled_stats["kernel_only"]["median_ms"] > 0
            else None
        )
        tiled_reg_stats["max_abs_error_vs_cublas"] = float(
            np.max(np.abs(tiled_reg_out - ref_cublas))
        )
        tiled_reg_stats["max_abs_error_vs_numpy"] = float(
            np.max(np.abs(tiled_reg_out - expected_np))
        )
        tiled_reg_stats["speedup_vs_naive"] = (
            naive_stats["median_ms"] / tiled_reg_stats["median_ms"]
            if tiled_reg_stats["median_ms"] > 0
            else None
        )
        tiled_reg_stats["kernel_only"]["speedup_vs_naive"] = (
            naive_stats["kernel_only"]["median_ms"] / tiled_reg_stats["kernel_only"]["median_ms"]
            if tiled_reg_stats["kernel_only"]["median_ms"] > 0
            else None
        )
        tiled_reg_stats["speedup_vs_tiled"] = (
            tiled_stats["median_ms"] / tiled_reg_stats["median_ms"]
            if tiled_reg_stats["median_ms"] > 0
            else None
        )
        tiled_reg_stats["kernel_only"]["speedup_vs_tiled"] = (
            tiled_stats["kernel_only"]["median_ms"] / tiled_reg_stats["kernel_only"]["median_ms"]
            if tiled_reg_stats["kernel_only"]["median_ms"] > 0
            else None
        )
        cublas_stats["max_abs_error_vs_numpy"] = float(np.max(np.abs(ref_cublas - expected_np)))
        cublas_stats["speedup_vs_tiled"] = (
            tiled_stats["median_ms"] / cublas_stats["median_ms"]
            if cublas_stats["median_ms"] > 0
            else None
        )
        cublas_stats["kernel_only"]["speedup_vs_tiled"] = (
            tiled_stats["kernel_only"]["median_ms"] / cublas_stats["kernel_only"]["median_ms"]
            if cublas_stats["kernel_only"]["median_ms"] > 0
            else None
        )

        entry: dict[str, Any] = {
            "m": m,
            "k": k,
            "n": n,
            "dtype": dtype.value,
            "flops": flops,
            "naive": naive_stats,
            "tiled": tiled_stats,
            "tiled_reg": tiled_reg_stats,
            "cublas": cublas_stats,
        }
        if m == k == n:
            entry["size"] = m
        results.append(entry)
        print(
            f"shape={m}x{k}x{n} dtype={dtype.value} "
            f"kernel_ms=(naive={naive_stats['kernel_only']['median_ms']:.4f}, "
            f"tiled={tiled_stats['kernel_only']['median_ms']:.4f}, "
            f"tiled_reg={tiled_reg_stats['kernel_only']['median_ms']:.4f}, "
            f"cublas={cublas_stats['kernel_only']['median_ms']:.4f}) "
            f"run_device_ms=(naive={naive_stats['median_ms']:.4f}, "
            f"tiled={tiled_stats['median_ms']:.4f}, "
            f"tiled_reg={tiled_reg_stats['median_ms']:.4f}, "
            f"cublas={cublas_stats['median_ms']:.4f})"
        )

    last_m, _last_k, last_n = shapes[-1]
    metadata = _metadata("cuda", last_n, last_m, last_cublas, last_tiled, dtype=dtype.value)
    metadata["timing_methodology"] = {
        "kernel_only": "CUDA events around run_allocated(..., copy_outputs=False) with pre-allocated device buffers (excludes allocation, output copy, and H2D transfer)",
        "run_device": "CUDA events around run_device() (includes per-call buffer allocation and output .copy(), excludes H2D transfer)",
        "end_to_end_host": "Host wall-clock perf_counter around run() + stream synchronize (includes H2D input transfer, run_device, and sync)",
    }
    payload = {"results": results, "metadata": metadata}
    content = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    _write_text(args.output, content)
    if args.output:
        print(f"wrote={args.output}")
    return 0


def _cpp_run(args: argparse.Namespace) -> int:
    import tempfile

    from .cpp_runner import run_cpp_plan
    from .evaluate import evaluate_graph

    graph, inputs = build_mlp(args.width, args.batch)
    optimized = optimize_graph(graph)
    expected = evaluate_graph(graph, inputs)
    with tempfile.TemporaryDirectory(prefix="deepcore_cpp_") as tmpdir:
        res = run_cpp_plan(
            optimized,
            inputs,
            tmpdir,
            matmul_mode=args.matmul_mode,
            warmup=args.warmup,
            repeat=args.repeat,
        )
    max_error = max(float(np.max(np.abs(res.outputs[k] - expected[k]))) for k in expected)
    correct = all(np.allclose(res.outputs[k], expected[k], rtol=2e-5, atol=2e-5) for k in expected)
    print(f"device={res.device}")
    print(f"buffers_allocated={res.buffers_allocated} ops_executed={res.ops_executed}")
    print(f"cpp_cuda_events_median_ms={res.cpp_cuda_events_median_ms:.6f}")
    print(f"max_abs_error={max_error:.9g}")
    print(f"correct={'yes' if correct else 'no'}")
    return 0 if correct else 1


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="deepcore", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="compare baseline and optimized outputs")
    _add_model_arguments(demo)
    demo.add_argument("--backend", choices=("numpy", "cuda"), default="numpy")
    demo.set_defaults(handler=_demo)

    benchmark = subparsers.add_parser("benchmark", help="measure baseline vs optimized execution")
    _add_model_arguments(benchmark)
    benchmark.add_argument("--backend", choices=("numpy", "cuda"), default="numpy")
    benchmark.add_argument("--warmup", type=int, default=10)
    benchmark.add_argument("--repeat", type=int, default=50)
    benchmark.add_argument("--output", help="optional JSON destination")
    benchmark.set_defaults(handler=_benchmark)

    gemm_bench = subparsers.add_parser(
        "gemm-benchmark",
        help="compare naive, tiled, register-blocked tiled, and cuBLAS GEMM",
    )
    gemm_bench.add_argument("--sizes", default="128,256,512", help="comma-separated square sizes")
    gemm_bench.add_argument(
        "--shapes",
        help="comma-separated MxKxN shapes (overrides --sizes, e.g. 128x128x128,128x256x64)",
    )
    gemm_bench.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    gemm_bench.add_argument("--warmup", type=int, default=10)
    gemm_bench.add_argument("--repeat", type=int, default=30)
    gemm_bench.add_argument("--output", help="optional JSON destination")
    gemm_bench.set_defaults(handler=_gemm_benchmark)

    source = subparsers.add_parser("cuda-source", help="generate fused CUDA C++ source")
    _add_model_arguments(source)
    source.add_argument(
        "--matmul-mode", choices=("cublas", "naive", "tiled", "tiled_reg"), default="cublas"
    )
    source.add_argument("--output", help="optional .cu destination; stdout by default")
    source.set_defaults(handler=_cuda_source)

    cpp_cmd = subparsers.add_parser(
        "cpp-run", help="compile and run the standalone C++20 CUDA/NVRTC host runner"
    )
    _add_model_arguments(cpp_cmd)
    cpp_cmd.add_argument("--matmul-mode", choices=("naive", "tiled", "tiled_reg"), default="tiled")
    cpp_cmd.add_argument("--warmup", type=int, default=10)
    cpp_cmd.add_argument("--repeat", type=int, default=50)
    cpp_cmd.set_defaults(handler=_cpp_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = create_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
