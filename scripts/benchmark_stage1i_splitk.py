"""Stage 1I-3B reproducible split-K FlashDecoding benchmark & NCU target script."""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import struct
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

ORDER_SEED = 20261227
BOOTSTRAP_SEED = 19003
BOOTSTRAP_RESAMPLES = 5000

BENCH_SHAPES: tuple[tuple[str, int, int, int, int], ...] = (
    ("2x8x1x512_d32", 2, 8, 512, 32),
    ("1x5x1x769_d64", 1, 5, 769, 64),
    ("2x8x1x1024_d64", 2, 8, 1024, 64),
    ("1x9x1x1291_d128", 1, 9, 1291, 128),
    ("1x4x1x2048_d128", 1, 4, 2048, 128),
    ("1x4x1x4096_d128", 1, 4, 4096, 128),
    ("2x8x1x2048_d128", 2, 8, 2048, 128),
    ("1x8x1x128_d64_short", 1, 8, 128, 64),
)


def _git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _bench_one(
    cp: Any,
    profile: Any,
    cublas: Any,
    sm_f32: Any,
    sm_f16: Any,
    mod_cache: dict[tuple[int, bool], tuple[Any, Any]],
    rng_order: random.Random,
    sname: str,
    b: int,
    h: int,
    sk: int,
    d: int,
    fp16_io: bool,
    blocks: int,
) -> dict[str, Any]:
    from deepcore import DType, GraphBuilder, compile_graph
    from deepcore.backends.attention_registry import select_decode_splitk_plan
    from deepcore.backends.cuda_codegen import emit_attention_decode_splitk_source

    dt = DType.FLOAT16 if fp16_io else DType.FLOAT32
    np_dt = np.float16 if fp16_io else np.float32
    cp_dt = cp.float16 if fp16_io else cp.float32
    bh = b * h
    scale_f32 = np.float32(1.0 / math.sqrt(d))
    scale_bits = struct.unpack("<i", struct.pack("<f", 1.0 / math.sqrt(d)))[0]

    rng = np.random.default_rng(777)
    qh = rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np_dt)
    kh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)
    vh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)
    qd, kd, vd = cp.asarray(qh), cp.asarray(kh), cp.asarray(vh)
    od = cp.empty((b, h, 1, d), dtype=cp_dt)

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
    be: Any = compile_graph(g, backend="cuda", optimize=True)
    bufs = be.allocate_buffers()

    scores = cp.empty((b, h, 1, sk), dtype=cp_dt)
    probs = cp.empty((b, h, 1, sk), dtype=cp_dt)
    mat_out = cp.empty((b, h, 1, d), dtype=cp_dt)

    key = (d, fp16_io)
    if key not in mod_cache:
        src, pname, mname = emit_attention_decode_splitk_source(d, fp16_io=fp16_io, num_warps=4)
        mod = cp.RawModule(code=src, options=("--std=c++11",))
        mod_cache[key] = (mod.get_function(pname), mod.get_function(mname))
    fn_p, fn_m = mod_cache[key]

    plan = select_decode_splitk_plan(
        bh,
        sk,
        d,
        precision="fp16" if fp16_io else "fp32",
        io_dtype=dt.value,
        device_profile=profile,
    )
    sp = plan.num_splits
    po = cp.empty((bh, sp, d), dtype=cp.float32)
    pm = cp.empty((bh, sp), dtype=cp.float32)
    pl = cp.empty((bh, sp), dtype=cp.float32)

    def run_base(_be: Any = be, _q: Any = qd, _k: Any = kd, _v: Any = vd, _bf: Any = bufs) -> None:
        _be.run_allocated({"q": _q, "k": _k, "v": _v}, _bf, copy_outputs=False)

    def run_mat(
        _f16: bool = fp16_io,
        _q: Any = qd,
        _k: Any = kd,
        _v: Any = vd,
        _s: Any = scores,
        _p: Any = probs,
        _o: Any = mat_out,
    ) -> None:
        if _f16:
            cublas.hgemm_qk_t(int(_q.data.ptr), int(_k.data.ptr), int(_s.data.ptr), b, h, 1, sk, d)
            sm_f16(
                (1, bh),
                (256,),
                (_s, _p, np.int32(bh), np.int32(1), np.int32(sk), scale_f32, np.int32(0)),
            )
            cublas.hgemm_pv(int(_p.data.ptr), int(_v.data.ptr), int(_o.data.ptr), b, h, 1, sk, d)
        else:
            cublas.sgemm_qk_t(int(_q.data.ptr), int(_k.data.ptr), int(_s.data.ptr), b, h, 1, sk, d)
            sm_f32(
                (1, bh),
                (256,),
                (_s, _p, np.int32(bh), np.int32(1), np.int32(sk), scale_f32, np.int32(0)),
            )
            cublas.sgemm_pv(int(_p.data.ptr), int(_v.data.ptr), int(_o.data.ptr), b, h, 1, sk, d)

    def run_part() -> None:
        fn_p(
            (sp, bh),
            (128,),
            (
                qd,
                kd,
                vd,
                od,
                po,
                pm,
                pl,
                np.int32(bh),
                np.int32(sk),
                np.int32(scale_bits),
                np.int32(sp),
            ),
        )

    def run_merge() -> None:
        fn_m((bh,), (d,), (po, pm, pl, od, np.int32(bh), np.int32(sp)))

    def run_tot() -> None:
        run_part()
        if sp > 1:
            run_merge()

    k_reps = 20
    st_b, gr_b = at._capture_cg(cp, run_base, k_reps)
    st_m, gr_m = at._capture_cg(cp, run_mat, k_reps, on_stream=lambda st: cublas.set_stream(st.ptr))
    st_t, gr_t = at._capture_cg(cp, run_tot, k_reps)
    st_p, gr_p = at._capture_cg(cp, run_part, k_reps)
    st_mg, gr_mg = at._capture_cg(cp, run_merge, k_reps) if sp > 1 else (None, None)

    for _ in range(3):
        at._time_cg_replay_us(cp, st_b, gr_b)
        at._time_cg_replay_us(cp, st_m, gr_m)
        at._time_cg_replay_us(cp, st_t, gr_t)

    # Randomized paired blocks for total split-K vs base and vs matching-I/O cuBLAS.
    raw_base: list[float] = []
    raw_mat: list[float] = []
    raw_tot: list[float] = []
    keys = ["base", "mat", "tot"]
    for _ in range(blocks):
        rng_order.shuffle(keys)
        for k in keys:
            if k == "base":
                raw_base.append(at._time_cg_replay_us(cp, st_b, gr_b))
            elif k == "mat":
                raw_mat.append(at._time_cg_replay_us(cp, st_m, gr_m))
            else:
                raw_tot.append(at._time_cg_replay_us(cp, st_t, gr_t))

    part_us = float(np.median([at._time_cg_replay_us(cp, st_p, gr_p) / k_reps for _ in range(25)]))
    merge_us = (
        float(np.median([at._time_cg_replay_us(cp, st_mg, gr_mg) / k_reps for _ in range(25)]))
        if sp > 1 and st_mg is not None and gr_mg is not None
        else 0.0
    )

    norm_b = [x / k_reps for x in raw_base]
    norm_m = [x / k_reps for x in raw_mat]
    norm_t = [x / k_reps for x in raw_tot]
    bs_vs_base = at._bootstrap_paired(
        norm_t, norm_b, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    bs_vs_mat = at._bootstrap_paired(
        norm_t, norm_m, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )

    cublas.set_stream(cp.cuda.get_current_stream().ptr)
    ev_tot_ms = at._time_ev_ms(cp, run_tot, 5, 25)["median_ms"]
    ev_base_ms = at._time_ev_ms(cp, run_base, 5, 25)["median_ms"]

    # Measure workspace allocation + launch overhead separately (non-CG normal execution).
    def run_tot_with_ws_alloc() -> None:
        _po = cp.empty((bh, sp, d), dtype=cp.float32)
        _pm = cp.empty((bh, sp), dtype=cp.float32)
        _pl = cp.empty((bh, sp), dtype=cp.float32)
        fn_p(
            (sp, bh),
            (128,),
            (
                qd,
                kd,
                vd,
                od,
                _po,
                _pm,
                _pl,
                np.int32(bh),
                np.int32(sk),
                np.int32(scale_bits),
                np.int32(sp),
            ),
        )
        if sp > 1:
            fn_m((bh,), (d,), (_po, _pm, _pl, od, np.int32(bh), np.int32(sp)))

    ev_ws_alloc_ms = at._time_ev_ms(cp, run_tot_with_ws_alloc, 5, 25)["median_ms"]

    elem_b = 2 if fp16_io else 4
    kv_bytes = 2 * bh * sk * d * elem_b
    fam = "fp16_in16" if fp16_io else "fp32_simt"
    print(
        f"[{fam}] {sname:20s} s={sp:2d} tot={bs_vs_mat['candidate_median_us']:5.1f}us "
        f"(part={part_us:5.1f} mrg={merge_us:3.1f}) base={bs_vs_base['baseline_median_us']:6.1f} "
        f"mat={bs_vs_mat['baseline_median_us']:5.1f} | vs_base={bs_vs_base['speedup_baseline_over_cand']:.2f}x "
        f"vs_mat={bs_vs_mat['speedup_baseline_over_cand']:.2f}x ci_mat=[{bs_vs_mat['delta_ci95_us'][0]:+.1f},{bs_vs_mat['delta_ci95_us'][1]:+.1f}]us "
        f"regs={int(fn_p.attributes['num_regs'])} smem={int(fn_p.attributes['shared_size_bytes'])} spill={int(fn_p.attributes['local_size_bytes'])}",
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
        "config_id": plan.config.config_id,
        "selected_splits": sp,
        "selection_reason": plan.reason,
        "workspace_raw_bytes": int(plan.workspace.raw_bytes),
        "workspace_aligned_bytes": int(plan.workspace.aligned_bytes),
        "kv_bytes": int(kv_bytes),
        "regs_per_thread_partial": int(fn_p.attributes["num_regs"]),
        "static_smem_bytes_partial": int(fn_p.attributes["shared_size_bytes"]),
        "local_bytes_partial": int(fn_p.attributes["local_size_bytes"]),
        "regs_per_thread_merge": int(fn_m.attributes["num_regs"]),
        "static_smem_bytes_merge": int(fn_m.attributes["shared_size_bytes"]),
        "local_bytes_merge": int(fn_m.attributes["local_size_bytes"]),
        "k_reps": k_reps,
        "cg_part_only_us": part_us,
        "cg_merge_only_us": merge_us,
        "raw_replay_us": {"splitk_total": raw_tot, "baseline": raw_base, "materialized": raw_mat},
        "paired_vs_baseline": bs_vs_base,
        "paired_vs_materialized_io_dtype": bs_vs_mat,
        "ev_splitk_prealloc_ms": ev_tot_ms,
        "ev_splitk_with_ws_alloc_ms": ev_ws_alloc_ms,
        "ev_baseline_ms": ev_base_ms,
    }


def _run_ncu_target(target: str) -> None:
    import cupy as cp

    from deepcore.backends.cuda_codegen import emit_attention_decode_splitk_source

    configs = {
        "fp32_1x9x1x1291_d128_s8": (False, 1, 9, 1291, 128, 8),
        "fp16_1x9x1x1291_d128_s8": (True, 1, 9, 1291, 128, 8),
        "fp32_1x4x1x4096_d128_s16": (False, 1, 4, 4096, 128, 16),
        "fp16_1x4x1x4096_d128_s16": (True, 1, 4, 4096, 128, 16),
    }
    fp16_io, b, h, sk, d, sp = configs[target]
    np_dt = np.float16 if fp16_io else np.float32
    cp_dt = cp.float16 if fp16_io else cp.float32
    rng = np.random.default_rng(777)
    qd = cp.asarray(rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np_dt))
    kd = cp.asarray(rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt))
    vd = cp.asarray(rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt))
    od = cp.empty((b, h, 1, d), dtype=cp_dt)
    bh = b * h
    po = cp.empty((bh, sp, d), dtype=cp.float32)
    pm = cp.empty((bh, sp), dtype=cp.float32)
    pl = cp.empty((bh, sp), dtype=cp.float32)
    sb = struct.unpack("<i", struct.pack("<f", 1.0 / math.sqrt(d)))[0]
    src, pname, mname = emit_attention_decode_splitk_source(d, fp16_io=fp16_io, num_warps=4)
    mod = cp.RawModule(code=src, options=("--std=c++11",))
    fn_p, fn_m = mod.get_function(pname), mod.get_function(mname)
    for _ in range(3):
        fn_p(
            (sp, bh),
            (128,),
            (qd, kd, vd, od, po, pm, pl, np.int32(bh), np.int32(sk), np.int32(sb), np.int32(sp)),
        )
        fn_m((bh,), (d,), (po, pm, pl, od, np.int32(bh), np.int32(sp)))
    cp.cuda.get_current_stream().synchronize()
    cp.cuda.profiler.start()
    fn_p(
        (sp, bh),
        (128,),
        (qd, kd, vd, od, po, pm, pl, np.int32(bh), np.int32(sk), np.int32(sb), np.int32(sp)),
    )
    fn_m((bh,), (d,), (po, pm, pl, od, np.int32(bh), np.int32(sp)))
    cp.cuda.profiler.stop()
    cp.cuda.get_current_stream().synchronize()


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1I-3B split-K benchmark")
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--ncu-target", default="")
    args = p.parse_args()

    if args.ncu_target:
        _run_ncu_target(args.ncu_target)
        return

    import cupy as cp

    from deepcore.backends.attention_registry import DeviceProfile

    profile = DeviceProfile.from_cupy_device()
    sm_mod = cp.RawModule(code=at._MAT_SOFTMAX_SRC, options=("--std=c++11",))
    sm_f32 = sm_mod.get_function("deepcore_mat_scale_softmax_fp32")
    sm_f16 = sm_mod.get_function("deepcore_mat_scale_softmax_fp16")
    cublas = at._CublasBatched()
    mod_cache: dict[tuple[int, bool], tuple[Any, Any]] = {}
    rng_order = random.Random(ORDER_SEED)

    at._spin_boost(cp, 600)
    tel_start = at._telemetry()
    rows: list[dict[str, Any]] = []
    for fp16_io in (False, True):
        for sname, b, h, sk, d in BENCH_SHAPES:
            rows.append(
                _bench_one(
                    cp,
                    profile,
                    cublas,
                    sm_f32,
                    sm_f16,
                    mod_cache,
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
    out_path = RESULTS_DIR / "stage1i-splitk.json"
    payload = {
        "schema_version": 1,
        "stage": "1I-3B",
        "track": "experimental_splitk_flash_decoding_not_production",
        "production_enabled": False,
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
    print(f"wrote {out_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
