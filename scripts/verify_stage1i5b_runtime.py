"""Stage 1I-5B integrated-runtime reproduction & Nsight Compute verification.

Reproduces the Stage 1I-5 Investigation B FP16-in16 d=32 workloads through the
actual integrated ``CudaBackend`` runtime, comparing:
  1. Experimental vectorized d=32 (``vec_h4_4k_sw8_w4``)
  2. Experimental scalar d=32 (``decode_splitk_fp16_in16_d32_w4_exp``)
  3. Matching-I/O-dtype FP16 materialized cuBLAS reference
  4. Default DeepCore baseline (Stage 1G ``fp16_in16_tc_d32_br64_bc64_w4_sep``)

NOTE: Uses the Stage 1I-5 exploration shapes from
``benchmarks/results/stage1i5-manifest.json``. This verifies integrated-runtime
reproduction only and is NOT an independent holdout.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "benchmarks" / "results"
MANIFEST_PATH = RESULTS_DIR / "stage1i5-manifest.json"
OUT_JSON_PATH = RESULTS_DIR / "stage1i5b-runtime-repro.json"
NCU_JSON_PATH = RESULTS_DIR / "stage1i5b-ncu.json"
NCU_CSV_PATH = RESULTS_DIR / "stage1i5b-ncu.csv"
sys.path.insert(0, str(ROOT / "scripts"))

import autotune_attention as at  # noqa: E402
from validate_stage1i_holdout import _MAT_SOFTMAX_LIMIT_SRC, _ref_attention_fp64  # noqa: E402

ORDER_SEED = 20261520
DATA_SEED = 20261251
BOOTSTRAP_SEED = 19052
BOOTSTRAP_RESAMPLES = 5000
K_REPS = 20

NCU_METRICS = (
    "dram__throughput.avg.pct_of_peak_sustained_elapsed,"
    "dram__bytes_read.sum,"
    "dram__bytes_write.sum,"
    "launch__registers_per_thread,"
    "launch__shared_mem_per_block_static,"
    "sm__warps_active.avg.pct_of_peak_sustained_active,"
    "sm__issue_active.avg.pct_of_peak_sustained_active,"
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,"
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,"
    "launch__local_mem_per_thread"
)


def _git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _bench_one_case(
    cp: Any,
    cublas: Any,
    sm_f16: Any,
    rng_order: random.Random,
    blocks: int,
    split_group: str,
    spec: dict[str, Any],
) -> dict[str, Any]:
    from deepcore import DType, GraphBuilder
    from deepcore.backends.cuda import CudaBackend

    b, h, sk, d = spec["b"], spec["h"], spec["sk"], spec["d"]
    causal, off = spec["causal"], spec["causal_offset"]
    has_off = off is not None
    bh = b * h
    valid_k = min(sk, off + 1) if (causal and has_off) else sk
    scale_f32 = np.float32(1.0 / math.sqrt(d))

    rng = np.random.default_rng(DATA_SEED + sk + d + 1000)
    qh = rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np.float16)
    kh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np.float16)
    vh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np.float16)
    ref = _ref_attention_fp64(
        qh.astype(np.float32),
        kh.astype(np.float32),
        vh.astype(np.float32),
        causal=causal,
        causal_offset=off,
    )
    qd, kd, vd = cp.asarray(qh), cp.asarray(kh), cp.asarray(vh)
    scores = cp.empty((b, h, 1, sk), dtype=cp.float16)
    probs = cp.empty((b, h, 1, sk), dtype=cp.float16)
    mat_out = cp.empty((b, h, 1, d), dtype=cp.float16)

    gb = GraphBuilder()
    g = gb.build(
        gb.attention(
            gb.input("q", (b, h, 1, d), dtype=DType.FLOAT16),
            gb.input("k", (b, h, sk, d), dtype=DType.FLOAT16),
            gb.input("v", (b, h, sk, d), dtype=DType.FLOAT16),
            causal=causal,
            causal_offset=off,
            name="attn",
        )
    )
    be_base = CudaBackend(g)
    bufs_base = be_base.allocate_buffers()
    be_sc = CudaBackend(g, enable_experimental_decode_splitk=True)
    bufs_sc = be_sc.allocate_buffers()
    be_vec = CudaBackend(
        g, enable_experimental_decode_splitk=True, enable_experimental_fp16_d32_vec=True
    )
    bufs_vec = be_vec.allocate_buffers()

    pl_sc = be_sc.decode_splitk_plans["attn"]
    pl_vec = be_vec.decode_splitk_plans["attn"]
    fn_sc_p, fn_sc_m = be_sc._splitk_kernels["attn"]
    fn_vec_p, fn_vec_m = be_vec._splitk_kernels["attn"]
    assert fn_sc_m is not None and fn_vec_m is not None
    po_s, pm_s, pl_s_ws = be_sc._splitk_ws_views["attn"]
    po_v, pm_v, pl_v_ws = be_vec._splitk_ws_views["attn"]
    out_sc = bufs_sc[be_sc.memory_plan.assignments["attn"].buffer_id]
    out_vec = bufs_vec[be_vec.memory_plan.assignments["attn"].buffer_id]

    for label, be, bufs in [("scalar", be_sc, bufs_sc), ("vec", be_vec, bufs_vec)]:
        got = cp.asnumpy(
            be.run_allocated({"q": qd, "k": kd, "v": vd}, bufs, copy_outputs=True)["attn"]
        )
        assert np.allclose(got.astype(np.float32), ref.astype(np.float32), rtol=3e-3, atol=3e-3), (
            f"Mismatch in {label} {spec['name']}"
        )
        assert be.workspace_alloc_count == 1
    ws_ptr_sc = int(be_sc._workspace_pool[0].data.ptr)
    ws_ptr_vec = int(be_vec._workspace_pool[0].data.ptr)

    def run_base() -> None:
        be_base.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_base, copy_outputs=False)

    def run_sc_tot() -> None:
        be_sc.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_sc, copy_outputs=False)

    def run_vec_tot() -> None:
        be_vec.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_vec, copy_outputs=False)

    def run_sc_part() -> None:
        args_p: tuple[Any, ...] = (
            qd,
            kd,
            vd,
            out_sc,
            po_s,
            pm_s,
            pl_s_ws,
            np.int32(pl_sc.bh),
            np.int32(pl_sc.sk),
            np.int32(pl_sc.scale_bits),
            np.int32(pl_sc.num_splits),
        )
        if has_off:
            args_p = (*args_p, np.int32(off))
        fn_sc_p(pl_sc.grid_partial, pl_sc.block_partial, args_p)

    def run_vec_part() -> None:
        args_p: tuple[Any, ...] = (
            qd,
            kd,
            vd,
            out_vec,
            po_v,
            pm_v,
            pl_v_ws,
            np.int32(pl_vec.bh),
            np.int32(pl_vec.sk),
            np.int32(pl_vec.scale_bits),
            np.int32(pl_vec.num_splits),
        )
        if has_off:
            args_p = (*args_p, np.int32(off))
        fn_vec_p(pl_vec.grid_partial, pl_vec.block_partial, args_p)

    def run_vec_merge() -> None:
        fn_vec_m(
            pl_vec.grid_merge,
            pl_vec.block_merge,
            (po_v, pm_v, pl_v_ws, out_vec, np.int32(pl_vec.bh), np.int32(pl_vec.num_splits)),
        )

    def run_mat() -> None:
        cublas.hgemm_qk_t(int(qd.data.ptr), int(kd.data.ptr), int(scores.data.ptr), b, h, 1, sk, d)
        sm_f16(
            (1, bh),
            (256,),
            (scores, probs, np.int32(bh), np.int32(sk), np.int32(valid_k), scale_f32),
        )
        cublas.hgemm_pv(
            int(probs.data.ptr), int(vd.data.ptr), int(mat_out.data.ptr), b, h, 1, sk, d
        )

    graphs = {
        "base": at._capture_cg(cp, run_base, K_REPS),
        "cublas": at._capture_cg(
            cp, run_mat, K_REPS, on_stream=lambda st: cublas.set_stream(st.ptr)
        ),
        "sc_tot": at._capture_cg(cp, run_sc_tot, K_REPS),
        "sc_part": at._capture_cg(cp, run_sc_part, K_REPS),
        "vec_tot": at._capture_cg(cp, run_vec_tot, K_REPS),
        "vec_part": at._capture_cg(cp, run_vec_part, K_REPS),
        "vec_merge": at._capture_cg(cp, run_vec_merge, K_REPS),
    }
    for _ in range(3):
        for st, gr in graphs.values():
            at._time_cg_replay_us(cp, st, gr)

    raw: dict[str, list[float]] = {k: [] for k in graphs}
    slots = list(graphs.keys())
    for _ in range(blocks):
        rng_order.shuffle(slots)
        for slot in slots:
            raw[slot].append(at._time_cg_replay_us(cp, *graphs[slot]))

    assert be_sc.workspace_alloc_count == 1 and int(be_sc._workspace_pool[0].data.ptr) == ws_ptr_sc
    assert (
        be_vec.workspace_alloc_count == 1 and int(be_vec._workspace_pool[0].data.ptr) == ws_ptr_vec
    )

    norm = {k: [x / K_REPS for x in vals] for k, vals in raw.items()}
    bs_vs_cu = at._bootstrap_paired(
        norm["vec_tot"], norm["cublas"], n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    bs_vs_sc = at._bootstrap_paired(
        norm["vec_tot"], norm["sc_tot"], n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    bs_vs_base = at._bootstrap_paired(
        norm["vec_tot"], norm["base"], n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    ci_lo, ci_hi = bs_vs_cu["delta_ci95_us"]
    tag = "W" if ci_hi < 0 else ("L" if ci_lo > 0 else "T")
    print(
        f"[1I-5B:{split_group:7s}] {spec['name']:28s} s={pl_vec.num_splits:2d} "
        f"base={np.median(norm['base']):5.1f} cu={np.median(norm['cublas']):4.1f} "
        f"sc={np.median(norm['sc_tot']):4.1f} "
        f"vec={bs_vs_cu['candidate_median_us']:4.1f} "
        f"(p={np.median(norm['vec_part']):4.1f}+m={np.median(norm['vec_merge']):3.1f}) "
        f"vs_cu={bs_vs_cu['speedup_baseline_over_cand']:.2f}x{tag} "
        f"vs_sc={bs_vs_sc['speedup_baseline_over_cand']:.2f}x "
        f"vs_base={bs_vs_base['speedup_baseline_over_cand']:.2f}x "
        f"ws={be_vec.memory_plan.workspace_bytes}B",
        flush=True,
    )
    row = {
        "group": split_group,
        **spec,
        "valid_k": valid_k,
        "base_config_id": be_base.attention_dispatches["attn"].config_id,
        "scalar_config_id": pl_sc.config.config_id,
        "vec_config_id": pl_vec.config.config_id,
        "num_splits": pl_vec.num_splits,
        "workspace_raw_bytes": pl_vec.workspace.raw_bytes,
        "workspace_aligned_bytes": be_vec.memory_plan.workspace_bytes,
        "workspace_alloc_count_vec": be_vec.workspace_alloc_count,
        "workspace_alloc_count_scalar": be_sc.workspace_alloc_count,
        "nvrtc_vec_attrs": {
            "num_regs": int(fn_vec_p.attributes["num_regs"]),
            "shared_size_bytes": int(fn_vec_p.attributes["shared_size_bytes"]),
            "local_size_bytes": int(fn_vec_p.attributes["local_size_bytes"]),
        },
        "nvrtc_scalar_attrs": {
            "num_regs": int(fn_sc_p.attributes["num_regs"]),
            "shared_size_bytes": int(fn_sc_p.attributes["shared_size_bytes"]),
            "local_size_bytes": int(fn_sc_p.attributes["local_size_bytes"]),
        },
        "nvrtc_merge_attrs": {
            "num_regs": int(fn_vec_m.attributes["num_regs"]),
            "shared_size_bytes": int(fn_vec_m.attributes["shared_size_bytes"]),
            "local_size_bytes": int(fn_vec_m.attributes["local_size_bytes"]),
        },
        "medians_us": {k: float(np.median(v)) for k, v in norm.items()},
        "paired_vs_cublas": bs_vs_cu,
        "paired_vs_scalar": bs_vs_sc,
        "paired_vs_baseline": bs_vs_base,
        "raw_replay_us": raw,
    }
    cp.get_default_memory_pool().free_all_blocks()
    return row


def _phase_bench(blocks: int) -> None:
    import cupy as cp

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    sm_mod = cp.RawModule(code=_MAT_SOFTMAX_LIMIT_SRC, options=("--std=c++11",))
    sm_f16 = sm_mod.get_function("deepcore_mat_scale_softmax_limit_fp16")
    cublas = at._CublasBatched()
    rng_order = random.Random(ORDER_SEED)

    at._spin_boost(cp, 600)
    tel_start = at._telemetry()
    rows: list[dict[str, Any]] = []
    for split_group, specs in [
        ("tune", manifest["inv_b_tune"]),
        ("holdout", manifest["inv_b_holdout"]),
    ]:
        for spec in specs:
            rows.append(_bench_one_case(cp, cublas, sm_f16, rng_order, blocks, split_group, spec))

    tel_end = at._telemetry()
    cublas.close()
    OUT_JSON_PATH.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage": "1I-5B",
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
        "vec_4051_aligned": (True, 0),
        "scalar_4051_aligned": (False, 0),
        "vec_4051_misaligned_k1": (True, 1),
    }
    use_vec, k_align = targets[target]
    b, h, sk, d = 2, 4, 4051, 32
    rng = np.random.default_rng(DATA_SEED + sk + d + 1000)
    qh = rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np.float16)
    kh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np.float16)
    vh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np.float16)
    gb = GraphBuilder()
    g = gb.build(
        gb.attention(
            gb.input("q", (b, h, 1, d), dtype=DType.FLOAT16),
            gb.input("k", (b, h, sk, d), dtype=DType.FLOAT16),
            gb.input("v", (b, h, sk, d), dtype=DType.FLOAT16),
            name="attn",
        )
    )
    be = CudaBackend(
        g, enable_experimental_decode_splitk=True, enable_experimental_fp16_d32_vec=use_vec
    )
    bufs = be.allocate_buffers()
    qd = cp.asarray(qh)
    vd = cp.asarray(vh)
    if k_align > 0:
        kr = cp.empty(kh.size + k_align, dtype=cp.float16)
        kd = kr[k_align:].reshape(kh.shape)
        kd[...] = cp.asarray(kh)
    else:
        kd = cp.asarray(kh)
    be.run_allocated({"q": qd, "k": kd, "v": vd}, bufs, copy_outputs=False)
    cp.cuda.get_current_stream().synchronize()


def _phase_ncu() -> None:
    ncu_exe = shutil.which("ncu")
    if ncu_exe is None:
        matches = sorted(
            Path(r"C:\Program Files\NVIDIA Corporation").glob("Nsight Compute */**/ncu.exe")
        )
        if not matches:
            raise RuntimeError("ncu executable not found")
        ncu_exe = str(matches[-1])

    targets = ["vec_4051_aligned", "scalar_4051_aligned", "vec_4051_misaligned_k1"]
    combined_rows: list[dict[str, str]] = []
    parsed: dict[str, list[dict[str, Any]]] = {}
    for tgt in targets:
        raw_csv = RESULTS_DIR / f"ncu_1i5b_{tgt}.csv"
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
        print(f"[NCU 1I-5B] {tgt}: {len(parsed[tgt])} kernels captured", flush=True)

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
                "stage": "1I-5B",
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
