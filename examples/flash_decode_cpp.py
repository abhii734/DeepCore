"""Example: FlashDecoding (Sq=1) attention via Python CUDA and the standalone C++20 runner."""

from __future__ import annotations

import math
import tempfile

import numpy as np

from deepcore import DType, GraphBuilder


def _ref_decode_fp64(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, *, causal: bool, causal_offset: int
) -> np.ndarray:
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    sk = k64.shape[2]
    scores = np.matmul(q64, np.swapaxes(k64, -1, -2)) / math.sqrt(q64.shape[-1])
    if causal:
        mask = np.arange(sk)[None, None, None, :] <= causal_offset
        scores = np.where(mask, scores, -np.inf)
    max_s = np.max(scores, axis=-1, keepdims=True)
    exps = np.where(np.isfinite(scores), np.exp(scores - max_s), 0.0)
    probs = exps / np.sum(exps, axis=-1, keepdims=True)
    return np.matmul(probs, v64)


def main() -> None:
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() == 0:
            print("No CUDA device available; skipping GPU example.")
            return
    except Exception as exc:
        print(f"CuPy CUDA runtime unavailable ({exc}); install with: uv sync --extra gpu")
        return

    from deepcore.backends.cuda import CudaBackend
    from deepcore.cpp_runner import find_cxx_compiler, find_nvrtc_library, run_cpp_plan

    # Single-query causal KV-cache decode (Sq=1, explicit causal_offset=2048).
    b, h, sk, d = 1, 1, 4096, 128
    causal_offset = 2048
    rng = np.random.default_rng(7)
    inputs = {
        "q": rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np.float16),
        "k": rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np.float16),
        "v": rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np.float16),
    }

    builder = GraphBuilder()
    graph = builder.build(
        builder.attention(
            builder.input("q", (b, h, 1, d), dtype=DType.FLOAT16),
            builder.input("k", (b, h, sk, d), dtype=DType.FLOAT16),
            builder.input("v", (b, h, sk, d), dtype=DType.FLOAT16),
            causal=True,
            causal_offset=causal_offset,
            name="decode_attn",
        )
    )

    backend = CudaBackend(graph)
    if "decode_attn" in backend.decode_splitk_plans:
        plan = backend.decode_splitk_plans["decode_attn"]
        # Note: promoted Stage 1I-4/1I-6 configs retain historical *_exp ID suffixes;
        # production_enabled reflects actual promotion status.
        print(
            f"Device={backend.device_profile.device_name} | "
            f"config={plan.config.config_id} (production_enabled={plan.config.production_enabled}) "
            f"| num_splits={plan.num_splits} | "
            f"workspace_bytes={backend.memory_plan.workspace_bytes}"
        )
    else:
        disp = backend.attention_dispatches["decode_attn"]
        print(f"Device={backend.device_profile.device_name} | fallback_config={disp.config_id}")

    # Run twice to demonstrate persistent workspace reuse (workspace_alloc_count stays 1).
    out1 = cp.asnumpy(backend.run(inputs)["decode_attn"])
    _ = backend.run(inputs)
    print(f"Python CUDA workspace_alloc_count={backend.workspace_alloc_count}")

    ref = _ref_decode_fp64(
        inputs["q"], inputs["k"], inputs["v"], causal=True, causal_offset=causal_offset
    )
    py_err = float(np.max(np.abs(out1.astype(np.float64) - ref)))
    print(f"Python CUDA max_abs_error_vs_fp64={py_err:.3e}")

    if find_cxx_compiler() is None or find_nvrtc_library() is None:
        print("C++20 compiler or NVRTC library not found; see docs/INSTALL.md.")
        return

    with tempfile.TemporaryDirectory(prefix="deepcore_ex_") as tmpdir:
        cpp_res = run_cpp_plan(
            graph,
            inputs,
            tmpdir,
            warmup=5,
            repeat=20,
            device_profile=backend.device_profile,
        )
    cpp_err = float(np.max(np.abs(cpp_res.outputs["decode_attn"].astype(np.float64) - ref)))
    print(
        f"C++20 runner: workspaces_allocated={cpp_res.workspaces_allocated} | "
        f"median_ms={cpp_res.cpp_cuda_events_median_ms:.4f} | "
        f"max_abs_error_vs_fp64={cpp_err:.3e}"
    )


if __name__ == "__main__":
    main()
