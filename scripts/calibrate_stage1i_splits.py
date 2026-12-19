"""Stage 1I-3C-1: Calibrate split-selection heuristic across FP32 and FP16-in16 separately.

Measures every (family, shape, num_splits) for num_splits in (1, 2, 4, 8, 16) plus
matching-I/O cuBLAS using randomized paired CUDA Graph blocks on the validated Stage 1I-3B
benchmark shapes (never touches any Stage 1I-4 holdout manifest), then evaluates the
requested policy matrix:
  - target_ctas_per_sm in {3, 4, 5}
  - min_keys_per_split in {32, 64, 128}
  - rounding in {"floor", "ceil", "nearest"}
  - max_splits in {8, 16}
"""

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
from benchmark_stage1i_splitk import BENCH_SHAPES  # noqa: E402

ALL_SPLITS: tuple[int, ...] = (1, 2, 4, 8, 16)
ORDER_SEED = 20261231
BOOTSTRAP_SEED = 19031
BOOTSTRAP_RESAMPLES = 5000


def _git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _select_splits_policy(
    bh: int,
    valid_k: int,
    sm_count: int,
    *,
    target_ctas_per_sm: int,
    min_keys_per_split: int,
    rounding: str,
    max_splits: int,
) -> int:
    if bh <= 0 or valid_k <= 0:
        return 1
    supported = tuple(s for s in ALL_SPLITS if s <= max_splits)
    target_ctas = target_ctas_per_sm * sm_count
    max_by_keys = max(1, valid_k // min_keys_per_split)
    desired = math.ceil(target_ctas / bh)
    capped = max(1, min(desired, max_by_keys, max_splits))
    if rounding == "floor":
        return max(s for s in supported if s <= capped)
    if rounding == "ceil":
        # Respect key-minimum & max_splits caps; round desired up to smallest supported >= desired,
        # then clamp to the largest supported <= min(max_by_keys, max_splits).
        key_cap = max(s for s in supported if s <= max_by_keys)
        cand_ge = [s for s in supported if s >= desired]
        rounded = cand_ge[0] if cand_ge else supported[-1]
        return min(rounded, key_cap)
    if rounding == "nearest":
        key_cap = max(s for s in supported if s <= max_by_keys)
        legal = [s for s in supported if s <= key_cap]
        return min(legal, key=lambda s: (abs(s - desired), s))
    raise ValueError(f"Unknown rounding mode {rounding!r}")


def _partition_stats(bh: int, valid_k: int, num_splits: int) -> dict[str, int | float]:
    chunk = (valid_k + num_splits - 1) // num_splits if valid_k > 0 else 0
    active_per_head = 0
    empty_per_head = 0
    sizes: list[int] = []
    for sp_idx in range(num_splits):
        k_begin = sp_idx * chunk
        k_end = min(valid_k, k_begin + chunk)
        sz = max(0, k_end - k_begin)
        if sz == 0:
            empty_per_head += 1
        else:
            active_per_head += 1
            sizes.append(sz)
    min_active = min(sizes) if sizes else 0
    max_active = max(sizes) if sizes else 0
    imbalance = (max_active / min_active) if min_active > 0 else 0.0
    return {
        "cta_count": bh * num_splits,
        "chunk_keys": chunk,
        "active_splits_per_head": active_per_head,
        "empty_splits_per_head": empty_per_head,
        "empty_partitions_total": bh * empty_per_head,
        "min_active_keys": min_active,
        "max_active_keys": max_active,
        "partition_imbalance_ratio": imbalance,
    }


def _measure_shape(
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
    k_reps: int,
) -> dict[str, Any]:
    from deepcore.backends.cuda_codegen import emit_attention_decode_splitk_source
    from deepcore.memory import plan_splitk_decode_workspace

    np_dt = np.float16 if fp16_io else np.float32
    cp_dt = cp.float16 if fp16_io else cp.float32
    bh = b * h
    scale_f32 = np.float32(1.0 / math.sqrt(d))
    scale_bits = struct.unpack("<i", struct.pack("<f", 1.0 / math.sqrt(d)))[0]

    rng = np.random.default_rng(777)
    qd = cp.asarray(rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np_dt))
    kd = cp.asarray(rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt))
    vd = cp.asarray(rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt))
    od = cp.empty((b, h, 1, d), dtype=cp_dt)
    scores = cp.empty((b, h, 1, sk), dtype=cp_dt)
    probs = cp.empty((b, h, 1, sk), dtype=cp_dt)
    mat_out = cp.empty((b, h, 1, d), dtype=cp_dt)

    key = (d, fp16_io)
    if key not in mod_cache:
        src, pname, mname = emit_attention_decode_splitk_source(d, fp16_io=fp16_io, num_warps=4)
        mod = cp.RawModule(code=src, options=("--std=c++11",))
        mod_cache[key] = (mod.get_function(pname), mod.get_function(mname))
    fn_p, fn_m = mod_cache[key]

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

    # Pre-allocate max workspace once and slice aligned views, matching runtime reuse.
    max_ws = plan_splitk_decode_workspace("calib", bh, max(ALL_SPLITS), d)
    ws_buf = cp.empty(max_ws.aligned_bytes, dtype=cp.uint8)
    null_ptr = np.uint64(0)

    graphs_tot: dict[int, tuple[Any, Any]] = {}
    graphs_part: dict[int, tuple[Any, Any]] = {}
    graphs_merge: dict[int, tuple[Any, Any]] = {}
    ws_meta: dict[int, dict[str, int]] = {}

    for sp in ALL_SPLITS:
        ws = plan_splitk_decode_workspace("calib", bh, sp, d)
        ws_meta[sp] = {"raw_bytes": int(ws.raw_bytes), "aligned_bytes": int(ws.aligned_bytes)}
        if sp == 1:
            po_arg: Any = null_ptr
            pm_arg: Any = null_ptr
            pl_arg: Any = null_ptr
        else:
            pm_elems = bh * sp
            po_elems = pm_elems * d
            po_arg = ws_buf[ws.offset_po_bytes : ws.offset_po_bytes + po_elems * 4].view(cp.float32)
            pm_arg = ws_buf[ws.offset_pm_bytes : ws.offset_pm_bytes + pm_elems * 4].view(cp.float32)
            pl_arg = ws_buf[ws.offset_pl_bytes : ws.offset_pl_bytes + pm_elems * 4].view(cp.float32)

        def make_fns(
            _sp: int = sp,
            _po: Any = po_arg,
            _pm: Any = pm_arg,
            _pl: Any = pl_arg,
        ) -> tuple[Any, Any, Any]:
            def _part() -> None:
                fn_p(
                    (_sp, bh),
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
                        np.int32(_sp),
                    ),
                )

            def _merge() -> None:
                fn_m((bh,), (d,), (_po, _pm, _pl, od, np.int32(bh), np.int32(_sp)))

            def _tot() -> None:
                _part()
                if _sp > 1:
                    _merge()

            return _part, _merge, _tot

        f_part, f_merge, f_tot = make_fns()
        graphs_tot[sp] = at._capture_cg(cp, f_tot, k_reps)
        graphs_part[sp] = at._capture_cg(cp, f_part, k_reps)
        if sp > 1:
            graphs_merge[sp] = at._capture_cg(cp, f_merge, k_reps)

    st_mat, gr_mat = at._capture_cg(
        cp, run_mat, k_reps, on_stream=lambda st: cublas.set_stream(st.ptr)
    )

    # Warm up all graphs before paired blocks.
    for _ in range(3):
        at._time_cg_replay_us(cp, st_mat, gr_mat)
        for sp in ALL_SPLITS:
            at._time_cg_replay_us(cp, *graphs_tot[sp])
            at._time_cg_replay_us(cp, *graphs_part[sp])
            if sp > 1:
                at._time_cg_replay_us(cp, *graphs_merge[sp])

    # Randomized paired blocks across cublas + all split counts (tot, part, merge together).
    raw_mat: list[float] = []
    raw_tot: dict[int, list[float]] = {sp: [] for sp in ALL_SPLITS}
    raw_part: dict[int, list[float]] = {sp: [] for sp in ALL_SPLITS}
    raw_merge: dict[int, list[float]] = {sp: [] for sp in ALL_SPLITS}

    slot_keys: list[tuple[str, int]] = [("mat", 0)]
    for sp in ALL_SPLITS:
        slot_keys.append(("tot", sp))
        slot_keys.append(("part", sp))
        if sp > 1:
            slot_keys.append(("merge", sp))

    for _ in range(blocks):
        rng_order.shuffle(slot_keys)
        for kind, sp in slot_keys:
            if kind == "mat":
                raw_mat.append(at._time_cg_replay_us(cp, st_mat, gr_mat))
            elif kind == "tot":
                raw_tot[sp].append(at._time_cg_replay_us(cp, *graphs_tot[sp]))
            elif kind == "part":
                raw_part[sp].append(at._time_cg_replay_us(cp, *graphs_part[sp]))
            else:
                raw_merge[sp].append(at._time_cg_replay_us(cp, *graphs_merge[sp]))

    norm_mat = [x / k_reps for x in raw_mat]
    cublas_med = float(np.median(norm_mat))
    fam = "fp16_in16" if fp16_io else "fp32_simt"

    splits_out: dict[str, Any] = {}
    summary_parts: list[str] = []
    for sp in ALL_SPLITS:
        norm_t = [x / k_reps for x in raw_tot[sp]]
        norm_p = [x / k_reps for x in raw_part[sp]]
        norm_m = [x / k_reps for x in raw_merge[sp]] if sp > 1 else [0.0] * blocks
        bs_mat = at._bootstrap_paired(
            norm_t, norm_mat, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
        )
        pstats = _partition_stats(bh, sk, sp)
        splits_out[str(sp)] = {
            "num_splits": sp,
            "cg_total_median_us": bs_mat["candidate_median_us"],
            "cg_part_median_us": float(np.median(norm_p)),
            "cg_merge_median_us": float(np.median(norm_m)),
            "cublas_median_us": bs_mat["baseline_median_us"],
            "paired_vs_cublas": bs_mat,
            "workspace_raw_bytes": ws_meta[sp]["raw_bytes"],
            "workspace_aligned_bytes": ws_meta[sp]["aligned_bytes"],
            **pstats,
            "raw_replay_us": {
                "total": raw_tot[sp],
                "part": raw_part[sp],
                "merge": raw_merge[sp] if sp > 1 else [],
            },
        }
        ci_lo, ci_hi = bs_mat["delta_ci95_us"]
        tag = "W" if ci_hi < 0 else ("L" if ci_lo > 0 else "T")
        summary_parts.append(
            f"s{sp}={bs_mat['candidate_median_us']:.1f}({bs_mat['speedup_baseline_over_cand']:.2f}x{tag},"
            f"p{float(np.median(norm_p)):.1f}+m{float(np.median(norm_m)):.1f})"
        )

    print(
        f"[{fam}] {sname:20s} bh={bh:2d} sk={sk:4d} d={d:3d} cublas={cublas_med:5.1f} | "
        + " ".join(summary_parts),
        flush=True,
    )
    return {
        "family": fam,
        "shape_name": sname,
        "b": b,
        "h": h,
        "bh": bh,
        "sk": sk,
        "d": d,
        "k_reps": k_reps,
        "cublas_median_us": cublas_med,
        "raw_cublas_replay_us": raw_mat,
        "splits": splits_out,
    }


def _evaluate_policy_matrix(rows: list[dict[str, Any]], sm_count: int) -> list[dict[str, Any]]:
    policies: list[dict[str, Any]] = []
    by_family: dict[str, list[dict[str, Any]]] = {"fp32_simt": [], "fp16_in16": []}
    for row in rows:
        by_family[row["family"]].append(row)

    for target_ctas_per_sm in (3, 4, 5):
        for min_keys_per_split in (32, 64, 128):
            for rounding in ("floor", "ceil", "nearest"):
                for max_splits in (8, 16):
                    entry: dict[str, Any] = {
                        "target_ctas_per_sm": target_ctas_per_sm,
                        "min_keys_per_split": min_keys_per_split,
                        "rounding": rounding,
                        "max_splits": max_splits,
                        "families": {},
                    }
                    all_ratios: list[float] = []
                    all_oracle_gaps: list[float] = []
                    for fam in ("fp32_simt", "fp16_in16"):
                        f_rows = by_family[fam]
                        wins = ties = losses = 0
                        ratios: list[float] = []
                        oracle_gaps: list[float] = []
                        total_ws = 0
                        total_empty = 0
                        total_ctas = 0
                        choices: dict[str, int] = {}
                        for r in f_rows:
                            sp = _select_splits_policy(
                                r["bh"],
                                r["sk"],
                                sm_count,
                                target_ctas_per_sm=target_ctas_per_sm,
                                min_keys_per_split=min_keys_per_split,
                                rounding=rounding,
                                max_splits=max_splits,
                            )
                            choices[r["shape_name"]] = sp
                            sd = r["splits"][str(sp)]
                            best_tot = min(
                                r["splits"][str(s)]["cg_total_median_us"] for s in ALL_SPLITS
                            )
                            ratio = sd["paired_vs_cublas"]["speedup_baseline_over_cand"]
                            ratios.append(ratio)
                            all_ratios.append(ratio)
                            gap = sd["cg_total_median_us"] / best_tot
                            oracle_gaps.append(gap)
                            all_oracle_gaps.append(gap)
                            ci_lo, ci_hi = sd["paired_vs_cublas"]["delta_ci95_us"]
                            if ci_hi < 0:
                                wins += 1
                            elif ci_lo > 0:
                                losses += 1
                            else:
                                ties += 1
                            total_ws += sd["workspace_aligned_bytes"]
                            total_empty += sd["empty_partitions_total"]
                            total_ctas += sd["cta_count"]
                        geomean = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
                        geomean_gap = math.exp(
                            sum(math.log(x) for x in oracle_gaps) / len(oracle_gaps)
                        )
                        entry["families"][fam] = {
                            "wins": wins,
                            "ties": ties,
                            "losses": losses,
                            "geomean_speedup_vs_cublas": geomean,
                            "min_speedup_vs_cublas": min(ratios),
                            "geomean_ratio_to_oracle_best": geomean_gap,
                            "max_ratio_to_oracle_best": max(oracle_gaps),
                            "total_workspace_aligned_bytes": total_ws,
                            "total_empty_partitions": total_empty,
                            "total_ctas": total_ctas,
                            "selected_splits": choices,
                        }
                    entry["combined_geomean_speedup"] = math.exp(
                        sum(math.log(x) for x in all_ratios) / len(all_ratios)
                    )
                    entry["combined_min_speedup"] = min(all_ratios)
                    entry["combined_geomean_oracle_gap"] = math.exp(
                        sum(math.log(x) for x in all_oracle_gaps) / len(all_oracle_gaps)
                    )
                    entry["combined_wins"] = (
                        entry["families"]["fp32_simt"]["wins"]
                        + entry["families"]["fp16_in16"]["wins"]
                    )
                    entry["combined_ties"] = (
                        entry["families"]["fp32_simt"]["ties"]
                        + entry["families"]["fp16_in16"]["ties"]
                    )
                    entry["combined_losses"] = (
                        entry["families"]["fp32_simt"]["losses"]
                        + entry["families"]["fp16_in16"]["losses"]
                    )
                    entry["combined_workspace_aligned_bytes"] = (
                        entry["families"]["fp32_simt"]["total_workspace_aligned_bytes"]
                        + entry["families"]["fp16_in16"]["total_workspace_aligned_bytes"]
                    )
                    policies.append(entry)
    policies.sort(
        key=lambda e: (
            e["combined_losses"],
            -e["combined_wins"],
            -round(e["combined_geomean_speedup"], 4),
            e["combined_workspace_aligned_bytes"],
        )
    )
    return policies


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1I-3C-1 split-selection calibration")
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--k-reps", type=int, default=20)
    args = p.parse_args()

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
                _measure_shape(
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
                    args.k_reps,
                )
            )
            cp.get_default_memory_pool().free_all_blocks()
    tel_end = at._telemetry()
    cublas.close()

    policies = _evaluate_policy_matrix(rows, profile.sm_count)
    print(
        "\n=== TOP 12 POLICIES (ranked by losses, wins, geomean speedup, workspace) ===", flush=True
    )
    for pol in policies[:12]:
        f32 = pol["families"]["fp32_simt"]
        f16 = pol["families"]["fp16_in16"]
        print(
            f"t={pol['target_ctas_per_sm']} minK={pol['min_keys_per_split']:3d} "
            f"rnd={pol['rounding']:7s} maxS={pol['max_splits']:2d} | "
            f"ALL W/T/L={pol['combined_wins']:2d}/{pol['combined_ties']:2d}/{pol['combined_losses']:2d} "
            f"gm={pol['combined_geomean_speedup']:.3f}x min={pol['combined_min_speedup']:.3f}x "
            f"gap={pol['combined_geomean_oracle_gap']:.3f}x ws={pol['combined_workspace_aligned_bytes'] // 1024}KB | "
            f"F32={f32['wins']}/{f32['ties']}/{f32['losses']}({f32['geomean_speedup_vs_cublas']:.3f}x) "
            f"F16={f16['wins']}/{f16['ties']}/{f16['losses']}({f16['geomean_speedup_vs_cublas']:.3f}x)",
            flush=True,
        )
    print(
        "\n=== CURRENT STAGE 1I-3B BASELINE POLICY (t=4, minK=64, floor, maxS=16) ===", flush=True
    )
    cur = next(
        pol
        for pol in policies
        if pol["target_ctas_per_sm"] == 4
        and pol["min_keys_per_split"] == 64
        and pol["rounding"] == "floor"
        and pol["max_splits"] == 16
    )
    f32 = cur["families"]["fp32_simt"]
    f16 = cur["families"]["fp16_in16"]
    print(
        f"t=4 minK= 64 rnd=floor   maxS=16 | "
        f"ALL W/T/L={cur['combined_wins']:2d}/{cur['combined_ties']:2d}/{cur['combined_losses']:2d} "
        f"gm={cur['combined_geomean_speedup']:.3f}x min={cur['combined_min_speedup']:.3f}x "
        f"gap={cur['combined_geomean_oracle_gap']:.3f}x ws={cur['combined_workspace_aligned_bytes'] // 1024}KB | "
        f"F32={f32['wins']}/{f32['ties']}/{f32['losses']}({f32['geomean_speedup_vs_cublas']:.3f}x) "
        f"F16={f16['wins']}/{f16['ties']}/{f16['losses']}({f16['geomean_speedup_vs_cublas']:.3f}x)",
        flush=True,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "stage1i-split-calibration.json"
    payload = {
        "schema_version": 1,
        "stage": "1I-3C-1",
        "track": "split_selection_calibration_not_holdout",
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
        "k_reps": args.k_reps,
        "cuda_driver_version": int(cp.cuda.runtime.driverGetVersion()),
        "cuda_runtime_version": int(cp.cuda.runtime.runtimeGetVersion()),
        "cupy_version": cp.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "telemetry_start": tel_start,
        "telemetry_end": tel_end,
        "workloads": rows,
        "policy_matrix": policies,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out_path} ({len(rows)} workloads, {len(policies)} policies)", flush=True)


if __name__ == "__main__":
    main()
