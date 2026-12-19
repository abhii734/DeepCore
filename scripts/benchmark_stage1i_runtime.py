"""Stage 1I-3C integrated runtime benchmark & Nsight Compute target script.

Benchmarks the integrated ``CudaBackend(..., enable_experimental_decode_splitk=True)``
execution path with persistent workspace reuse and the calibrated Stage 1I-3C-1 policy
(target_ctas_per_sm=5, min_keys_per_split=32, rounding="ceil", max_splits=16).
Preserves Stage 1I-3B's ``benchmarks/results/stage1i-splitk.json`` untouched and writes
new raw measurements to ``benchmarks/results/stage1i-runtime-integration.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "benchmarks" / "results"
sys.path.insert(0, str(ROOT / "scripts"))

import autotune_attention as at  # noqa: E402
from benchmark_stage1i_splitk import BENCH_SHAPES  # noqa: E402

ORDER_SEED = 20261233
BOOTSTRAP_SEED = 19033
BOOTSTRAP_RESAMPLES = 5000


def _git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _bench_one(
    cp: Any,
    cublas: Any,
    sm_f32: Any,
    sm_f16: Any,
    rng_order: random.Random,
    sname: str,
    b: int,
    h: int,
    sk: int,
    d: int,
    fp16_io: bool,
    blocks: int,
) -> dict[str, Any]:
    from deepcore import DType, GraphBuilder
    from deepcore.backends.cuda import CudaBackend

    dt = DType.FLOAT16 if fp16_io else DType.FLOAT32
    np_dt = np.float16 if fp16_io else np.float32
    cp_dt = cp.float16 if fp16_io else cp.float32
    bh = b * h
    scale_f32 = np.float32(1.0 / math.sqrt(d))

    rng = np.random.default_rng(777)
    qh = rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np_dt)
    kh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)
    vh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)
    qd, kd, vd = cp.asarray(qh), cp.asarray(kh), cp.asarray(vh)
    host_inputs = {"q": qh, "k": kh, "v": vh}

    gb = GraphBuilder()
    g = gb.build(
        gb.attention(
            gb.input("q", (b, h, 1, d), dtype=dt),
            gb.input("k", (b, h, sk, d), dtype=dt),
            gb.input("v", (b, h, sk, d), dtype=dt),
            causal=False,
            name="attn",
        )
    )

    be_base = CudaBackend(g, enable_experimental_decode_splitk=False)
    bufs_base = be_base.allocate_buffers()

    t0_setup = time.perf_counter()
    be_sk = CudaBackend(g, enable_experimental_decode_splitk=True)
    cp.cuda.get_current_stream().synchronize()
    setup_compile_ms = (time.perf_counter() - t0_setup) * 1000.0
    bufs_sk = be_sk.allocate_buffers()
    allocs_after_init = be_sk.workspace_alloc_count

    sk_plan = be_sk.decode_splitk_plans["attn"]
    sp = sk_plan.num_splits
    fn_part, fn_merge = be_sk._splitk_kernels["attn"]
    po, pm, pl = be_sk._splitk_ws_views["attn"]
    out_sk = bufs_sk[be_sk.memory_plan.assignments["attn"].buffer_id]

    scores = cp.empty((b, h, 1, sk), dtype=cp_dt)
    probs = cp.empty((b, h, 1, sk), dtype=cp_dt)
    mat_out = cp.empty((b, h, 1, d), dtype=cp_dt)

    def run_base() -> None:
        be_base.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_base, copy_outputs=False)

    def run_mat() -> None:
        if fp16_io:
            cublas.hgemm_qk_t(
                int(qd.data.ptr), int(kd.data.ptr), int(scores.data.ptr), b, h, 1, sk, d
            )
            sm_f16(
                (1, bh),
                (256,),
                (scores, probs, np.int32(bh), np.int32(1), np.int32(sk), scale_f32, np.int32(0)),
            )
            cublas.hgemm_pv(
                int(probs.data.ptr), int(vd.data.ptr), int(mat_out.data.ptr), b, h, 1, sk, d
            )
        else:
            cublas.sgemm_qk_t(
                int(qd.data.ptr), int(kd.data.ptr), int(scores.data.ptr), b, h, 1, sk, d
            )
            sm_f32(
                (1, bh),
                (256,),
                (scores, probs, np.int32(bh), np.int32(1), np.int32(sk), scale_f32, np.int32(0)),
            )
            cublas.sgemm_pv(
                int(probs.data.ptr), int(vd.data.ptr), int(mat_out.data.ptr), b, h, 1, sk, d
            )

    def run_tot() -> None:
        be_sk.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_sk, copy_outputs=False)

    def run_part() -> None:
        fn_part(
            sk_plan.grid_partial,
            sk_plan.block_partial,
            (
                qd,
                kd,
                vd,
                out_sk,
                po,
                pm,
                pl,
                np.int32(bh),
                np.int32(sk),
                np.int32(sk_plan.scale_bits),
                np.int32(sp),
            ),
        )

    def run_merge() -> None:
        assert fn_merge is not None
        fn_merge(
            sk_plan.grid_merge,
            sk_plan.block_merge,
            (po, pm, pl, out_sk, np.int32(bh), np.int32(sp)),
        )

    k_reps = 20
    st_b, gr_b = at._capture_cg(cp, run_base, k_reps)
    st_m, gr_m = at._capture_cg(cp, run_mat, k_reps, on_stream=lambda st: cublas.set_stream(st.ptr))
    st_t, gr_t = at._capture_cg(cp, run_tot, k_reps)
    st_p, gr_p = at._capture_cg(cp, run_part, k_reps)
    st_mg, gr_mg = (
        at._capture_cg(cp, run_merge, k_reps) if (sp > 1 and fn_merge is not None) else (None, None)
    )

    for _ in range(3):
        at._time_cg_replay_us(cp, st_b, gr_b)
        at._time_cg_replay_us(cp, st_m, gr_m)
        at._time_cg_replay_us(cp, st_t, gr_t)
        at._time_cg_replay_us(cp, st_p, gr_p)
        if st_mg is not None and gr_mg is not None:
            at._time_cg_replay_us(cp, st_mg, gr_mg)

    raw_base: list[float] = []
    raw_mat: list[float] = []
    raw_tot: list[float] = []
    raw_part: list[float] = []
    raw_merge: list[float] = []
    keys = ["base", "mat", "tot", "part"] + (["merge"] if st_mg is not None else [])
    for _ in range(blocks):
        rng_order.shuffle(keys)
        for k in keys:
            if k == "base":
                raw_base.append(at._time_cg_replay_us(cp, st_b, gr_b))
            elif k == "mat":
                raw_mat.append(at._time_cg_replay_us(cp, st_m, gr_m))
            elif k == "tot":
                raw_tot.append(at._time_cg_replay_us(cp, st_t, gr_t))
            elif k == "part":
                raw_part.append(at._time_cg_replay_us(cp, st_p, gr_p))
            else:
                assert st_mg is not None and gr_mg is not None
                raw_merge.append(at._time_cg_replay_us(cp, st_mg, gr_mg))

    cublas.set_stream(cp.cuda.get_current_stream().ptr)
    ev_prealloc_ms = at._time_ev_ms(cp, run_tot, 5, 25)["median_ms"]
    ev_run_device_ms = at._time_ev_ms(
        cp, lambda: be_sk.run_device({"q": qd, "k": kd, "v": vd}), 5, 25
    )["median_ms"]
    ev_base_ms = at._time_ev_ms(cp, run_base, 5, 25)["median_ms"]

    # End-to-end host wall latency (H2D + execution + D2H).
    e2e_samples_ms: list[float] = []
    for _ in range(5):
        _ = cp.asnumpy(be_sk.run(host_inputs)["attn"])
    cp.cuda.get_current_stream().synchronize()
    for _ in range(15):
        t0 = time.perf_counter()
        _ = cp.asnumpy(be_sk.run(host_inputs)["attn"])
        cp.cuda.get_current_stream().synchronize()
        e2e_samples_ms.append((time.perf_counter() - t0) * 1000.0)
    e2e_host_ms = float(np.median(e2e_samples_ms))

    allocs_after_all = be_sk.workspace_alloc_count
    expected_allocs = 1 if be_sk.memory_plan.workspace_bytes > 0 else 0
    assert allocs_after_init == expected_allocs
    assert allocs_after_all == expected_allocs

    norm_b = [x / k_reps for x in raw_base]
    norm_m = [x / k_reps for x in raw_mat]
    norm_t = [x / k_reps for x in raw_tot]
    norm_p = [x / k_reps for x in raw_part]
    norm_mg = [x / k_reps for x in raw_merge] if raw_merge else [0.0] * blocks
    bs_vs_base = at._bootstrap_paired(
        norm_t, norm_b, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    bs_vs_mat = at._bootstrap_paired(
        norm_t, norm_m, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )

    fam = "fp16_in16" if fp16_io else "fp32_simt"
    part_us = float(np.median(norm_p))
    merge_us = float(np.median(norm_mg))
    m_attrs = dict(fn_merge.attributes) if fn_merge is not None else {}
    print(
        f"[{fam}] {sname:20s} s={sp:2d} tot={bs_vs_mat['candidate_median_us']:5.1f}us "
        f"(p={part_us:5.1f} m={merge_us:3.1f}) base={bs_vs_base['baseline_median_us']:6.1f} "
        f"mat={bs_vs_mat['baseline_median_us']:5.1f} | vs_base={bs_vs_base['speedup_baseline_over_cand']:.2f}x "
        f"vs_mat={bs_vs_mat['speedup_baseline_over_cand']:.2f}x "
        f"ci_mat=[{bs_vs_mat['delta_ci95_us'][0]:+.1f},{bs_vs_mat['delta_ci95_us'][1]:+.1f}]us "
        f"ws={be_sk.memory_plan.workspace_bytes}B allocs={allocs_after_all} "
        f"setup={setup_compile_ms:.1f}ms e2e={e2e_host_ms:.3f}ms",
        flush=True,
    )
    return {
        "shape_name": sname,
        "family": fam,
        "b": b,
        "h": h,
        "bh": bh,
        "sk": sk,
        "d": d,
        "config_id": sk_plan.config.config_id,
        "selected_splits": sp,
        "selection_reason": sk_plan.reason,
        "workspace_raw_bytes": int(sk_plan.workspace.raw_bytes),
        "workspace_aligned_bytes": int(be_sk.memory_plan.workspace_bytes),
        "workspace_alloc_count_init": allocs_after_init,
        "workspace_alloc_count_after_runs": allocs_after_all,
        "regs_per_thread_partial": int(fn_part.attributes["num_regs"]),
        "static_smem_bytes_partial": int(fn_part.attributes["shared_size_bytes"]),
        "local_bytes_partial": int(fn_part.attributes["local_size_bytes"]),
        "regs_per_thread_merge": int(m_attrs.get("num_regs", 0)),
        "static_smem_bytes_merge": int(m_attrs.get("shared_size_bytes", 0)),
        "local_bytes_merge": int(m_attrs.get("local_size_bytes", 0)),
        "k_reps": k_reps,
        "cg_part_only_us": part_us,
        "cg_merge_only_us": merge_us,
        "raw_replay_us": {
            "splitk_total": raw_tot,
            "baseline": raw_base,
            "materialized": raw_mat,
            "part_only": raw_part,
            "merge_only": raw_merge,
        },
        "paired_vs_baseline": bs_vs_base,
        "paired_vs_materialized_io_dtype": bs_vs_mat,
        "setup_compile_ms": setup_compile_ms,
        "ev_prealloc_ms": ev_prealloc_ms,
        "ev_run_device_ms": ev_run_device_ms,
        "ev_baseline_ms": ev_base_ms,
        "end_to_end_host_ms": e2e_host_ms,
    }


def _run_ncu_target(target: str) -> None:
    import cupy as cp

    from deepcore import DType, GraphBuilder
    from deepcore.backends.cuda import CudaBackend

    configs = {
        "fp16_2x8x1x512_d32_s8": (True, 2, 8, 512, 32),
        "fp16_1x5x1x769_d64_s16": (True, 1, 5, 769, 64),
        "fp16_2x8x1x1024_d64_s8": (True, 2, 8, 1024, 64),
        "fp32_1x9x1x1291_d128_s16": (False, 1, 9, 1291, 128),
        "fp16_1x9x1x1291_d128_s16": (True, 1, 9, 1291, 128),
        "fp32_1x4x1x4096_d128_s16": (False, 1, 4, 4096, 128),
        "fp16_1x4x1x4096_d128_s16": (True, 1, 4, 4096, 128),
    }
    fp16_io, b, h, sk, d = configs[target]
    dt = DType.FLOAT16 if fp16_io else DType.FLOAT32
    np_dt = np.float16 if fp16_io else np.float32
    rng = np.random.default_rng(777)
    gb = GraphBuilder()
    g = gb.build(
        gb.attention(
            gb.input("q", (b, h, 1, d), dtype=dt),
            gb.input("k", (b, h, sk, d), dtype=dt),
            gb.input("v", (b, h, sk, d), dtype=dt),
            name="attn",
        )
    )
    be = CudaBackend(g, enable_experimental_decode_splitk=True)
    dev_in = be.prepare_inputs(
        {
            "q": rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np_dt),
            "k": rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt),
            "v": rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt),
        }
    )
    bufs = be.allocate_buffers()
    for _ in range(3):
        be.run_allocated(dev_in, bufs, copy_outputs=False)
    cp.cuda.get_current_stream().synchronize()
    cp.cuda.profiler.start()
    be.run_allocated(dev_in, bufs, copy_outputs=False)
    cp.cuda.profiler.stop()
    cp.cuda.get_current_stream().synchronize()


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1I-3C integrated runtime benchmark")
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--ncu-target", default="")
    args = p.parse_args()

    if args.ncu_target:
        _run_ncu_target(args.ncu_target)
        return

    import cupy as cp

    from deepcore.backends.attention_registry import (
        DEFAULT_SPLITK_MAX_SPLITS,
        DEFAULT_SPLITK_MIN_KEYS_PER_SPLIT,
        DEFAULT_SPLITK_ROUNDING,
        DEFAULT_SPLITK_TARGET_CTAS_PER_SM,
        DeviceProfile,
    )

    profile = DeviceProfile.from_cupy_device()
    sm_mod = cp.RawModule(code=at._MAT_SOFTMAX_SRC, options=("--std=c++11",))
    sm_f32 = sm_mod.get_function("deepcore_mat_scale_softmax_fp32")
    sm_f16 = sm_mod.get_function("deepcore_mat_scale_softmax_fp16")
    cublas = at._CublasBatched()
    rng_order = random.Random(ORDER_SEED)

    at._spin_boost(cp, 600)
    tel_start = at._telemetry()
    rows: list[dict[str, Any]] = []
    for fp16_io in (False, True):
        for sname, b, h, sk, d in BENCH_SHAPES:
            rows.append(
                _bench_one(
                    cp,
                    cublas,
                    sm_f32,
                    sm_f16,
                    rng_order,
                    sname,
                    b,
                    h,
                    sk,
                    d,
                    fp16_io,
                    args.blocks,
                )
            )
            cp.get_default_memory_pool().free_all_blocks()
    tel_end = at._telemetry()
    cublas.close()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "stage1i-runtime-integration.json"
    payload = {
        "schema_version": 1,
        "stage": "1I-3C",
        "track": "integrated_runtime_experimental_splitk_not_production",
        "production_enabled": False,
        "policy": {
            "target_ctas_per_sm": DEFAULT_SPLITK_TARGET_CTAS_PER_SM,
            "min_keys_per_split": DEFAULT_SPLITK_MIN_KEYS_PER_SPLIT,
            "rounding": DEFAULT_SPLITK_ROUNDING,
            "max_splits": DEFAULT_SPLITK_MAX_SPLITS,
        },
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commit": _git_output("rev-parse", "HEAD"),
        "stage1g_frozen_tag_commit": _git_output(
            "rev-parse", "stage-1g-tensor-core-frozen^{commit}"
        ),
        "target_arch": profile.arch_name,
        "measured_cc": profile.compute_capability,
        "sm_count": profile.sm_count,
        "order_seed": ORDER_SEED,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "paired_blocks": args.blocks,
        "cuda_driver_version": int(cp.cuda.runtime.driverGetVersion()),
        "cuda_runtime_version": int(cp.cuda.runtime.runtimeGetVersion()),
        "cupy_version": cp.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "telemetry_start": tel_start,
        "telemetry_end": tel_end,
        "results": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
