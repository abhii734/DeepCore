"""Stage 1I-5A integrated-runtime reproduction & Nsight Compute verification.

Reproduces the Stage 1I-5 Investigation A B*H=1 long-context workloads through the
actual integrated ``CudaBackend(..., enable_experimental_decode_splitk=True)`` runtime
(NOT raw scratch launches) and compares against:
  1. Default ``CudaBackend(g)`` (promoted production baseline: Stage 1F/1G fallback
     for d=128/FP16 bh=1, or s=16 for FP32 d=64 bh=1).
  2. Matching-I/O-dtype materialized cuBLAS reference.

NOTE: These workloads are the Stage 1I-5 exploration shapes from
``benchmarks/results/stage1i5-manifest.json``. They verify integrated-runtime
reproduction only and are NOT an independent holdout.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "benchmarks" / "results"
MANIFEST_PATH = RESULTS_DIR / "stage1i5-manifest.json"
OUT_JSON_PATH = RESULTS_DIR / "stage1i5a-runtime-repro.json"
NCU_JSON_PATH = RESULTS_DIR / "stage1i5a-ncu.json"
NCU_CSV_PATH = RESULTS_DIR / "stage1i5a-ncu.csv"
sys.path.insert(0, str(ROOT / "scripts"))

import autotune_attention as at  # noqa: E402
from validate_stage1i_holdout import _MAT_SOFTMAX_LIMIT_SRC, _ref_attention_fp64  # noqa: E402

ORDER_SEED = 20261510
DATA_SEED = 20261251
BOOTSTRAP_SEED = 19051
BOOTSTRAP_RESAMPLES = 5000
K_REPS = 20

NCU_METRICS = (
    "dram__throughput.avg.pct_of_peak_sustained_elapsed,"
    "dram__bytes_read.sum,"
    "dram__bytes_write.sum,"
    "launch__registers_per_thread,"
    "launch__shared_mem_per_block_static,"
    "sm__warps_active.avg.pct_of_peak_sustained_active,"
    "launch__local_mem_per_thread"
)


def _git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _bench_one_case(
    cp: Any,
    cublas: Any,
    sm_f32: Any,
    sm_f16: Any,
    rng_order: random.Random,
    blocks: int,
    split_group: str,
    fp16_io: bool,
    spec: dict[str, Any],
) -> dict[str, Any]:
    from deepcore import DType, GraphBuilder
    from deepcore.backends.cuda import CudaBackend

    dt = DType.FLOAT16 if fp16_io else DType.FLOAT32
    np_dt = np.float16 if fp16_io else np.float32
    cp_dt = cp.float16 if fp16_io else cp.float32
    fam = "fp16_in16" if fp16_io else "fp32_simt"
    tol = 3e-3 if fp16_io else 2e-4
    b, h, sk, d = spec["b"], spec["h"], spec["sk"], spec["d"]
    causal, off = spec["causal"], spec["causal_offset"]
    has_off = off is not None
    bh = b * h
    valid_k = min(sk, off + 1) if (causal and has_off) else sk
    scale_f32 = np.float32(1.0 / math.sqrt(d))

    rng = np.random.default_rng(DATA_SEED + sk + d + (1000 if fp16_io else 0))
    qh = rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np_dt)
    kh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)
    vh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)
    ref = _ref_attention_fp64(
        qh.astype(np.float32),
        kh.astype(np.float32),
        vh.astype(np.float32),
        causal=causal,
        causal_offset=off,
    )
    qd, kd, vd = cp.asarray(qh), cp.asarray(kh), cp.asarray(vh)
    scores = cp.empty((b, h, 1, sk), dtype=cp_dt)
    probs = cp.empty((b, h, 1, sk), dtype=cp_dt)
    mat_out = cp.empty((b, h, 1, d), dtype=cp_dt)

    gb = GraphBuilder()
    g = gb.build(
        gb.attention(
            gb.input("q", (b, h, 1, d), dtype=dt),
            gb.input("k", (b, h, sk, d), dtype=dt),
            gb.input("v", (b, h, sk, d), dtype=dt),
            causal=causal,
            causal_offset=off,
            name="attn",
        )
    )
    be_base = CudaBackend(g)
    bufs_base = be_base.allocate_buffers()
    be_exp = CudaBackend(g, enable_experimental_decode_splitk=True)
    bufs_exp = be_exp.allocate_buffers()
    sk_plan = be_exp.decode_splitk_plans["attn"]
    fn_part, fn_merge = be_exp._splitk_kernels["attn"]
    po, pm, pl = be_exp._splitk_ws_views["attn"]
    out_exp = bufs_exp[be_exp.memory_plan.assignments["attn"].buffer_id]
    assert fn_merge is not None

    # Verify correctness and persistent workspace allocation count = 1.
    got = cp.asnumpy(
        be_exp.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_exp, copy_outputs=True)["attn"]
    )
    assert np.allclose(got.astype(np.float32), ref.astype(np.float32), rtol=tol, atol=tol), (
        f"Mismatch in {fam} {spec['name']}"
    )
    assert be_exp.workspace_alloc_count == 1
    ws_ptr_before = int(be_exp._workspace_pool[0].data.ptr)

    def run_base() -> None:
        be_base.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_base, copy_outputs=False)

    def run_exp_tot() -> None:
        be_exp.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_exp, copy_outputs=False)

    def run_exp_part() -> None:
        args_p: tuple[Any, ...] = (
            qd,
            kd,
            vd,
            out_exp,
            po,
            pm,
            pl,
            np.int32(sk_plan.bh),
            np.int32(sk_plan.sk),
            np.int32(sk_plan.scale_bits),
            np.int32(sk_plan.num_splits),
        )
        if has_off:
            args_p = (*args_p, np.int32(off))
        fn_part(sk_plan.grid_partial, sk_plan.block_partial, args_p)

    def run_exp_merge() -> None:
        fn_merge(
            sk_plan.grid_merge,
            sk_plan.block_merge,
            (
                po,
                pm,
                pl,
                out_exp,
                np.int32(sk_plan.bh),
                np.int32(sk_plan.num_splits),
            ),
        )

    def run_mat() -> None:
        if fp16_io:
            cublas.hgemm_qk_t(
                int(qd.data.ptr),
                int(kd.data.ptr),
                int(scores.data.ptr),
                b,
                h,
                1,
                sk,
                d,
            )
            sm_f16(
                (1, bh),
                (256,),
                (scores, probs, np.int32(bh), np.int32(sk), np.int32(valid_k), scale_f32),
            )
            cublas.hgemm_pv(
                int(probs.data.ptr),
                int(vd.data.ptr),
                int(mat_out.data.ptr),
                b,
                h,
                1,
                sk,
                d,
            )
        else:
            cublas.sgemm_qk_t(
                int(qd.data.ptr),
                int(kd.data.ptr),
                int(scores.data.ptr),
                b,
                h,
                1,
                sk,
                d,
            )
            sm_f32(
                (1, bh),
                (256,),
                (scores, probs, np.int32(bh), np.int32(sk), np.int32(valid_k), scale_f32),
            )
            cublas.sgemm_pv(
                int(probs.data.ptr),
                int(vd.data.ptr),
                int(mat_out.data.ptr),
                b,
                h,
                1,
                sk,
                d,
            )

    st_b, gr_b = at._capture_cg(cp, run_base, K_REPS)
    st_t, gr_t = at._capture_cg(cp, run_exp_tot, K_REPS)
    st_p, gr_p = at._capture_cg(cp, run_exp_part, K_REPS)
    st_mg, gr_mg = at._capture_cg(cp, run_exp_merge, K_REPS)
    st_m, gr_m = at._capture_cg(cp, run_mat, K_REPS, on_stream=lambda st: cublas.set_stream(st.ptr))

    for _ in range(3):
        at._time_cg_replay_us(cp, st_b, gr_b)
        at._time_cg_replay_us(cp, st_t, gr_t)
        at._time_cg_replay_us(cp, st_p, gr_p)
        at._time_cg_replay_us(cp, st_mg, gr_mg)
        at._time_cg_replay_us(cp, st_m, gr_m)

    raw_b: list[float] = []
    raw_t: list[float] = []
    raw_p: list[float] = []
    raw_mg: list[float] = []
    raw_m: list[float] = []
    slots = ["base", "exp_tot", "exp_part", "exp_merge", "cublas"]
    for _ in range(blocks):
        rng_order.shuffle(slots)
        for slot in slots:
            if slot == "base":
                raw_b.append(at._time_cg_replay_us(cp, st_b, gr_b))
            elif slot == "exp_tot":
                raw_t.append(at._time_cg_replay_us(cp, st_t, gr_t))
            elif slot == "exp_part":
                raw_p.append(at._time_cg_replay_us(cp, st_p, gr_p))
            elif slot == "exp_merge":
                raw_mg.append(at._time_cg_replay_us(cp, st_mg, gr_mg))
            else:
                raw_m.append(at._time_cg_replay_us(cp, st_m, gr_m))

    assert be_exp.workspace_alloc_count == 1
    assert int(be_exp._workspace_pool[0].data.ptr) == ws_ptr_before

    norm_b = [x / K_REPS for x in raw_b]
    norm_t = [x / K_REPS for x in raw_t]
    norm_p = [x / K_REPS for x in raw_p]
    norm_mg = [x / K_REPS for x in raw_mg]
    norm_m = [x / K_REPS for x in raw_m]
    bs_mat = at._bootstrap_paired(
        norm_t, norm_m, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    bs_base = at._bootstrap_paired(
        norm_t, norm_b, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    ci_lo, ci_hi = bs_mat["delta_ci95_us"]
    tag = "W" if ci_hi < 0 else ("L" if ci_lo > 0 else "T")
    prod_cfg = (
        be_base.decode_splitk_plans["attn"].config.config_id
        if "attn" in be_base.decode_splitk_plans
        else be_base.attention_dispatches["attn"].config_id
    )
    prod_splits = (
        be_base.decode_splitk_plans["attn"].num_splits
        if "attn" in be_base.decode_splitk_plans
        else None
    )
    print(
        f"[1I-5A:{split_group:7s}:{fam}] {spec['name']:28s} "
        f"cfg={sk_plan.config.config_id} s={sk_plan.num_splits:2d} "
        f"base={np.median(norm_b):6.1f} cublas={np.median(norm_m):5.1f} "
        f"tot={bs_mat['candidate_median_us']:5.1f} "
        f"(p={np.median(norm_p):5.1f}+m={np.median(norm_mg):4.1f}) "
        f"vs_cu={bs_mat['speedup_baseline_over_cand']:.2f}x{tag} "
        f"vs_base={bs_base['speedup_baseline_over_cand']:.2f}x "
        f"ws={be_exp.memory_plan.workspace_bytes}B",
        flush=True,
    )
    row = {
        "group": split_group,
        "family": fam,
        **spec,
        "valid_k": valid_k,
        "prod_config_id": prod_cfg,
        "prod_num_splits": prod_splits,
        "exp_config_id": sk_plan.config.config_id,
        "exp_num_splits": sk_plan.num_splits,
        "workspace_raw_bytes": sk_plan.workspace.raw_bytes,
        "workspace_aligned_bytes": be_exp.memory_plan.workspace_bytes,
        "workspace_alloc_count": be_exp.workspace_alloc_count,
        "nvrtc_part_attrs": {
            "num_regs": int(fn_part.attributes["num_regs"]),
            "shared_size_bytes": int(fn_part.attributes["shared_size_bytes"]),
            "local_size_bytes": int(fn_part.attributes["local_size_bytes"]),
        },
        "nvrtc_merge_attrs": {
            "num_regs": int(fn_merge.attributes["num_regs"]),
            "shared_size_bytes": int(fn_merge.attributes["shared_size_bytes"]),
            "local_size_bytes": int(fn_merge.attributes["local_size_bytes"]),
        },
        "baseline_median_us": float(np.median(norm_b)),
        "cublas_median_us": float(np.median(norm_m)),
        "exp_total_median_us": bs_mat["candidate_median_us"],
        "exp_part_median_us": float(np.median(norm_p)),
        "exp_merge_median_us": float(np.median(norm_mg)),
        "paired_vs_cublas": bs_mat,
        "paired_vs_baseline": bs_base,
        "raw_replay_us": {
            "baseline": raw_b,
            "cublas": raw_m,
            "exp_total": raw_t,
            "exp_part": raw_p,
            "exp_merge": raw_mg,
        },
    }
    cp.get_default_memory_pool().free_all_blocks()
    return row


def _phase_bench(blocks: int) -> None:
    import cupy as cp

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    sm_mod = cp.RawModule(code=_MAT_SOFTMAX_LIMIT_SRC, options=("--std=c++11",))
    sm_f32 = sm_mod.get_function("deepcore_mat_scale_softmax_limit_fp32")
    sm_f16 = sm_mod.get_function("deepcore_mat_scale_softmax_limit_fp16")
    cublas = at._CublasBatched()
    rng_order = random.Random(ORDER_SEED)

    at._spin_boost(cp, 600)
    tel_start = at._telemetry()
    rows: list[dict[str, Any]] = []
    for split_group, specs in [
        ("tune", manifest["inv_a_tune"]),
        ("holdout", manifest["inv_a_holdout"]),
    ]:
        for fp16_io in (False, True):
            for spec in specs:
                rows.append(
                    _bench_one_case(
                        cp, cublas, sm_f32, sm_f16, rng_order, blocks, split_group, fp16_io, spec
                    )
                )

    tel_end = at._telemetry()
    cublas.close()
    OUT_JSON_PATH.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage": "1I-5A",
                "purpose": "integrated_runtime_reproduction_NOT_independent_holdout",
                "git_head": _git_output("rev-parse", "HEAD"),
                "paired_blocks": blocks,
                "k_reps": K_REPS,
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "telemetry_start": tel_start,
                "telemetry_end": tel_end,
                "results": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT_JSON_PATH} ({len(rows)} rows)", flush=True)


def _phase_ncu_worker(target: str) -> None:
    import cupy as cp

    from deepcore import DType, GraphBuilder
    from deepcore.backends.cuda import CudaBackend

    targets = {
        "fp32_12289_d128_s32": (DType.FLOAT32, 12289, 128, False, None, True),
        "fp16_12289_d128_s64": (DType.FLOAT16, 12289, 128, False, None, True),
        "fp32_10247_d64_s16_prod": (DType.FLOAT32, 10247, 64, True, 10246, False),
        "fp32_10247_d64_s32_exp": (DType.FLOAT32, 10247, 64, True, 10246, True),
    }
    dt, sk, d, causal, off, exp_flag = targets[target]
    np_dt = np.float16 if dt is DType.FLOAT16 else np.float32
    rng = np.random.default_rng(DATA_SEED + sk + d)
    gb = GraphBuilder()
    g = gb.build(
        gb.attention(
            gb.input("q", (1, 1, 1, d), dtype=dt),
            gb.input("k", (1, 1, sk, d), dtype=dt),
            gb.input("v", (1, 1, sk, d), dtype=dt),
            causal=causal,
            causal_offset=off,
            name="attn",
        )
    )
    be = CudaBackend(g, enable_experimental_decode_splitk=exp_flag)
    dev_in = be.prepare_inputs(
        {
            "q": rng.normal(0.0, 0.5, (1, 1, 1, d)).astype(np_dt),
            "k": rng.normal(0.0, 0.5, (1, 1, sk, d)).astype(np_dt),
            "v": rng.normal(0.0, 0.5, (1, 1, sk, d)).astype(np_dt),
        }
    )
    bufs = be.allocate_buffers()
    be.run_allocated(dev_in, bufs, copy_outputs=False)
    cp.cuda.get_current_stream().synchronize()


def _phase_ncu() -> None:
    targets = [
        "fp32_12289_d128_s32",
        "fp16_12289_d128_s64",
        "fp32_10247_d64_s16_prod",
        "fp32_10247_d64_s32_exp",
    ]
    import shutil

    ncu_exe = shutil.which("ncu")
    if ncu_exe is None:
        matches = sorted(
            Path(r"C:\Program Files\NVIDIA Corporation").glob("Nsight Compute */**/ncu.exe")
        )
        if not matches:
            raise RuntimeError("ncu executable not found")
        ncu_exe = str(matches[-1])
    combined_rows: list[dict[str, str]] = []
    parsed: dict[str, list[dict[str, Any]]] = {}
    for tgt in targets:
        raw_csv = RESULTS_DIR / f"ncu_1i5a_{tgt}.csv"
        cmd = [
            ncu_exe,
            "--csv",
            "--clock-control",
            "none",
            "--cache-control",
            "none",
            "--metrics",
            NCU_METRICS,
            sys.executable,
            str(Path(__file__).resolve()),
            "ncu-worker",
            "--target",
            tgt,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        raw_csv.write_text(proc.stdout, encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"ncu failed for {tgt}:\n{proc.stderr}\n{proc.stdout}")
        csv_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith('"')]
        reader = csv.DictReader(io.StringIO("\n".join(csv_lines)))
        by_kernel: dict[tuple[str, str, str], dict[str, str]] = {}
        for row in reader:
            combined_rows.append({"target": tgt, **row})
            key = (row.get("Kernel Name", ""), row.get("Grid Size", ""), row.get("Block Size", ""))
            by_kernel.setdefault(key, {})[row.get("Metric Name", "")] = row.get("Metric Value", "")
        parsed[tgt] = [
            {"kernel": k[0], "grid": k[1], "block": k[2], "metrics": vals}
            for k, vals in by_kernel.items()
        ]
        print(f"[NCU 1I-5A] {tgt}: {len(parsed[tgt])} kernels captured", flush=True)

    if combined_rows:
        fieldnames = list(combined_rows[0].keys())
        with NCU_CSV_PATH.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(combined_rows)
    NCU_JSON_PATH.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage": "1I-5A",
                "clock_control": "none",
                "cache_control": "none",
                "metrics": NCU_METRICS.split(","),
                "targets": parsed,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {NCU_JSON_PATH} and {NCU_CSV_PATH}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["bench", "ncu", "ncu-worker"])
    ap.add_argument("--blocks", type=int, default=40)
    ap.add_argument("--target", type=str, default="")
    args = ap.parse_args()
    if args.phase == "bench":
        _phase_bench(args.blocks)
    elif args.phase == "ncu":
        _phase_ncu()
    else:
        _phase_ncu_worker(args.target)


if __name__ == "__main__":
    main()
