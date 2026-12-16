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
    source = generate_cuda_source(optimize_graph(graph))
    _write_text(args.output, source)
    if args.output:
        print(f"wrote={args.output}")
    return 0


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

    source = subparsers.add_parser("cuda-source", help="generate fused CUDA C++ source")
    _add_model_arguments(source)
    source.add_argument("--output", help="optional .cu destination; stdout by default")
    source.set_defaults(handler=_cuda_source)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = create_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
