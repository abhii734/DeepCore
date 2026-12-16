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
) -> dict[str, Any]:
    metadata = {
        "backend": backend_name,
        "width": width,
        "batch": batch,
        "dtype": "float32",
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


def _gemm_benchmark(args: argparse.Namespace) -> int:
    from .benchmark import measure
    from .builder import GraphBuilder

    rng = np.random.default_rng(7)
    sizes = [int(item.strip()) for item in args.sizes.split(",") if item.strip()]
    if not sizes:
        raise ValueError("At least one matrix size is required")
    results: list[dict[str, Any]] = []
    last_cublas: Any = None
    last_tiled: Any = None
    for dim in sizes:
        builder = GraphBuilder()
        a = builder.input("a", (dim, dim))
        b = builder.input("b", (dim, dim))
        graph = builder.build(builder.matmul(a, b, name="c"))
        inputs = {
            "a": rng.normal(0, 0.25, size=(dim, dim)).astype(np.float32),
            "b": rng.normal(0, 0.25, size=(dim, dim)).astype(np.float32),
        }
        cublas = cast(Any, compile_graph(graph, "cuda", optimize=False, matmul_mode="cublas"))
        naive = cast(Any, compile_graph(graph, "cuda", optimize=False, matmul_mode="naive"))
        tiled = cast(Any, compile_graph(graph, "cuda", optimize=False, matmul_mode="tiled"))
        last_cublas, last_tiled = cublas, tiled

        device_inputs = cublas.prepare_inputs(inputs)
        ref = cublas.run_device(device_inputs)["c"].get()
        naive_out = naive.run_device(device_inputs)["c"].get()
        tiled_out = tiled.run_device(device_inputs)["c"].get()

        cublas_stats = measure(
            lambda backend=cublas, dev=device_inputs: backend.run_device(dev),
            warmup=args.warmup,
            repeats=args.repeat,
            synchronize=cublas.synchronize,
            timer=cublas.measure_event_ms,
        )
        naive_stats = measure(
            lambda backend=naive, dev=device_inputs: backend.run_device(dev),
            warmup=args.warmup,
            repeats=args.repeat,
            synchronize=naive.synchronize,
            timer=naive.measure_event_ms,
        )
        tiled_stats = measure(
            lambda backend=tiled, dev=device_inputs: backend.run_device(dev),
            warmup=args.warmup,
            repeats=args.repeat,
            synchronize=tiled.synchronize,
            timer=tiled.measure_event_ms,
        )
        flops = 2.0 * (dim**3)
        entry = {
            "size": dim,
            "flops": flops,
            "naive": {
                **naive_stats.to_dict(),
                "tflops": flops / (naive_stats.median_ms * 1e9),
                "max_abs_error_vs_cublas": float(np.max(np.abs(naive_out - ref))),
            },
            "tiled": {
                **tiled_stats.to_dict(),
                "tflops": flops / (tiled_stats.median_ms * 1e9),
                "max_abs_error_vs_cublas": float(np.max(np.abs(tiled_out - ref))),
                "speedup_vs_naive": naive_stats.median_ms / tiled_stats.median_ms,
            },
            "cublas": {
                **cublas_stats.to_dict(),
                "tflops": flops / (cublas_stats.median_ms * 1e9),
                "speedup_vs_tiled": tiled_stats.median_ms / cublas_stats.median_ms,
            },
        }
        results.append(entry)
        print(
            f"size={dim} naive_ms={naive_stats.median_ms:.4f} "
            f"tiled_ms={tiled_stats.median_ms:.4f} cublas_ms={cublas_stats.median_ms:.4f} "
            f"tiled_vs_naive={entry['tiled']['speedup_vs_naive']:.2f}x"
        )
    payload = {
        "results": results,
        "metadata": _metadata("cuda", sizes[-1], sizes[-1], last_cublas, last_tiled),
    }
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
        "gemm-benchmark", help="compare naive, shared-memory tiled, and cuBLAS GEMM"
    )
    gemm_bench.add_argument("--sizes", default="128,256,512", help="comma-separated square sizes")
    gemm_bench.add_argument("--warmup", type=int, default=10)
    gemm_bench.add_argument("--repeat", type=int, default=30)
    gemm_bench.add_argument("--output", help="optional JSON destination")
    gemm_bench.set_defaults(handler=_gemm_benchmark)

    source = subparsers.add_parser("cuda-source", help="generate fused CUDA C++ source")
    _add_model_arguments(source)
    source.add_argument("--matmul-mode", choices=("cublas", "naive", "tiled"), default="cublas")
    source.add_argument("--output", help="optional .cu destination; stdout by default")
    source.set_defaults(handler=_cuda_source)

    cpp_cmd = subparsers.add_parser(
        "cpp-run", help="compile and run the standalone C++20 CUDA/NVRTC host runner"
    )
    _add_model_arguments(cpp_cmd)
    cpp_cmd.add_argument("--matmul-mode", choices=("naive", "tiled"), default="tiled")
    cpp_cmd.add_argument("--warmup", type=int, default=10)
    cpp_cmd.add_argument("--repeat", type=int, default=50)
    cpp_cmd.set_defaults(handler=_cpp_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = create_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
