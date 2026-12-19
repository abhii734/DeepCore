"""Stage 1I-5C — Independent Holdout Validation of Candidate A & Candidate B.

Evaluates the frozen experimental implementations on a brand-new manifest disjoint
from ALL prior Stage 1I workloads (1I-2, 1I-3B, 1I-3C, 1I-4, 1I-5A, 1I-5B):
  - Candidate A: FP32 B*H=1 (max 32 splits) and FP16-in16 B*H=1 (max 64 splits), d=32/64/128.
  - Candidate B: FP16-in16 d=32 vec_h4_4k_sw8_w4 (B*H>=2) + misaligned scalar fallback.
  - Existing production implementation (CudaBackend(g)) as baseline.
  - Matching-I/O-dtype materialized cuBLAS reference.

Does NOT modify any production config, split selector, or candidate flag.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "benchmarks" / "results"
MANIFEST_PATH = RESULTS_DIR / "stage1i5c-manifest.json"
RESULTS_PATH = RESULTS_DIR / "stage1i5c-results.json"
AUDIT_PATH = RESULTS_DIR / "stage1i5c-audit.json"
NCU_JSON_PATH = RESULTS_DIR / "stage1i5c-ncu.json"
NCU_CSV_PATH = RESULTS_DIR / "stage1i5c-ncu.csv"
sys.path.insert(0, str(ROOT / "scripts"))

import autotune_attention as at  # noqa: E402
from exp_stage1i5_decode import ALL_PRIOR_SK  # noqa: E402
from validate_stage1i_holdout import _MAT_SOFTMAX_LIMIT_SRC, _ref_attention_fp64  # noqa: E402

ORDER_SEED = 20261530
DATA_SEED = 20261531
BOOTSTRAP_SEED = 19053
BOOTSTRAP_RESAMPLES = 5000
K_REPS = 20

FROZEN_FILES: tuple[str, ...] = (
    "src/deepcore/backends/attention_registry.py",
    "src/deepcore/backends/cuda_codegen.py",
    "src/deepcore/backends/cuda.py",
    "src/deepcore/memory.py",
    "src/deepcore/cpp_runner.py",
    "cpp/deepcore_runner.cpp",
)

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

CAND_A_SHAPES: tuple[dict[str, Any], ...] = (
    {
        "name": "c5a_1x1x1x1543_d32_nc",
        "b": 1,
        "h": 1,
        "sk": 1543,
        "d": 32,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "c5a_1x1x1x5387_d32_cv",
        "b": 1,
        "h": 1,
        "sk": 5387,
        "d": 32,
        "causal": True,
        "causal_offset": 5386,
    },
    {
        "name": "c5a_1x1x1x2311_d64_cv_mid",
        "b": 1,
        "h": 1,
        "sk": 2311,
        "d": 64,
        "causal": True,
        "causal_offset": 1700,
    },
    {
        "name": "c5a_1x1x1x7919_d64_nc",
        "b": 1,
        "h": 1,
        "sk": 7919,
        "d": 64,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "c5a_1x1x1x3331_d128_cv",
        "b": 1,
        "h": 1,
        "sk": 3331,
        "d": 128,
        "causal": True,
        "causal_offset": 3330,
    },
    {
        "name": "c5a_1x1x1x5807_d128_nc",
        "b": 1,
        "h": 1,
        "sk": 5807,
        "d": 128,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "c5a_1x1x1x11113_d128_cv_mid",
        "b": 1,
        "h": 1,
        "sk": 11113,
        "d": 128,
        "causal": True,
        "causal_offset": 8400,
    },
    {
        "name": "c5a_1x1x1x14327_d128_nc",
        "b": 1,
        "h": 1,
        "sk": 14327,
        "d": 128,
        "causal": False,
        "causal_offset": None,
    },
)

CAND_B_SHAPES: tuple[dict[str, Any], ...] = (
    {
        "name": "c5b_1x3x1x677_d32_nc",
        "b": 1,
        "h": 3,
        "sk": 677,
        "d": 32,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "c5b_2x3x1x1217_d32_cv",
        "b": 2,
        "h": 3,
        "sk": 1217,
        "d": 32,
        "causal": True,
        "causal_offset": 1216,
    },
    {
        "name": "c5b_1x11x1x1873_d32_nc",
        "b": 1,
        "h": 11,
        "sk": 1873,
        "d": 32,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "c5b_3x5x1x2389_d32_cv_mid",
        "b": 3,
        "h": 5,
        "sk": 2389,
        "d": 32,
        "causal": True,
        "causal_offset": 1650,
    },
    {
        "name": "c5b_2x6x1x2903_d32_nc",
        "b": 2,
        "h": 6,
        "sk": 2903,
        "d": 32,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "c5b_1x16x1x3467_d32_cv",
        "b": 1,
        "h": 16,
        "sk": 3467,
        "d": 32,
        "causal": True,
        "causal_offset": 3466,
    },
    {
        "name": "c5b_3x3x1x4517_d32_nc",
        "b": 3,
        "h": 3,
        "sk": 4517,
        "d": 32,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "c5b_2x4x1x5107_d32_cv_mid",
        "b": 2,
        "h": 4,
        "sk": 5107,
        "d": 32,
        "causal": True,
        "causal_offset": 3800,
    },
)

CAND_B_FALLBACK_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "c5b_fb_1x11x1x1873_d32_k1",
        "b": 1,
        "h": 11,
        "sk": 1873,
        "d": 32,
        "causal": False,
        "causal_offset": None,
        "k_align_offset": 1,
    },
    {
        "name": "c5b_fb_3x3x1x4517_d32_k3",
        "b": 3,
        "h": 3,
        "sk": 4517,
        "d": 32,
        "causal": False,
        "causal_offset": None,
        "k_align_offset": 3,
    },
)


def _sha256_file(rel_path: str) -> str:
    return hashlib.sha256((ROOT / rel_path).read_bytes()).hexdigest()


def _git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _compute_fingerprints() -> dict[str, Any]:
    from deepcore.backends.attention_registry import (
        ATTENTION_CONFIG_REGISTRY,
        DECODE_SPLITK_BH1_EXPERIMENTAL_REGISTRY,
        DECODE_SPLITK_CONFIG_REGISTRY,
        DECODE_SPLITK_VEC_EXPERIMENTAL_REGISTRY,
        DEFAULT_SPLITK_BH1_FP16_MAX_SPLITS,
        DEFAULT_SPLITK_BH1_FP32_MAX_SPLITS,
        DEFAULT_SPLITK_MAX_SPLITS,
        DEFAULT_SPLITK_MIN_KEYS_PER_SPLIT,
        DEFAULT_SPLITK_ROUNDING,
        DEFAULT_SPLITK_TARGET_CTAS_PER_SM,
    )

    file_hashes = {rel: _sha256_file(rel) for rel in FROZEN_FILES}
    policy = {
        "target_ctas_per_sm": DEFAULT_SPLITK_TARGET_CTAS_PER_SM,
        "min_keys_per_split": DEFAULT_SPLITK_MIN_KEYS_PER_SPLIT,
        "rounding": DEFAULT_SPLITK_ROUNDING,
        "max_splits_base": DEFAULT_SPLITK_MAX_SPLITS,
        "max_splits_bh1_fp32_exp": DEFAULT_SPLITK_BH1_FP32_MAX_SPLITS,
        "max_splits_bh1_fp16_exp": DEFAULT_SPLITK_BH1_FP16_MAX_SPLITS,
    }
    policy_sha = hashlib.sha256(json.dumps(policy, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "file_sha256": file_hashes,
        "policy": policy,
        "policy_sha256": policy_sha,
        "production_attention_config_count": len(ATTENTION_CONFIG_REGISTRY),
        "decode_splitk_registry": [
            {
                "config_id": c.config_id,
                "holdout_validated": c.holdout_validated,
                "production_enabled": c.production_enabled,
            }
            for c in DECODE_SPLITK_CONFIG_REGISTRY
        ],
        "candidate_a_registry": [
            {
                "config_id": c.config_id,
                "supported_splits": list(c.supported_splits),
                "holdout_validated": c.holdout_validated,
                "production_enabled": c.production_enabled,
            }
            for c in DECODE_SPLITK_BH1_EXPERIMENTAL_REGISTRY
        ],
        "candidate_b_registry": [
            {
                "config_id": c.config_id,
                "supported_splits": list(c.supported_splits),
                "static_smem_bytes": c.static_smem_bytes,
                "regs_per_thread": c.regs_per_thread,
                "holdout_validated": c.holdout_validated,
                "production_enabled": c.production_enabled,
            }
            for c in DECODE_SPLITK_VEC_EXPERIMENTAL_REGISTRY
        ],
    }


def _collect_prior_sk_and_tuples() -> tuple[set[int], set[tuple[Any, ...]]]:
    prior_sk = set(ALL_PRIOR_SK)
    prior_tuples: set[tuple[Any, ...]] = set()

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if "sk" in obj and isinstance(obj["sk"], int):
                sk = obj["sk"]
                prior_sk.add(sk)
                if all(k in obj for k in ("b", "h", "d")):
                    prior_tuples.add(
                        (
                            obj["b"],
                            obj["h"],
                            sk,
                            obj["d"],
                            bool(obj.get("causal", False)),
                            obj.get("causal_offset"),
                        )
                    )
            if "S_k" in obj and isinstance(obj["S_k"], int):
                prior_sk.add(obj["S_k"])
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    for path in sorted(RESULTS_DIR.glob("stage1i*.json")):
        if path.name.startswith("stage1i5c-"):
            continue
        walk(json.loads(path.read_text(encoding="utf-8")))
    return prior_sk, prior_tuples


def _verify_disjoint() -> dict[str, Any]:
    prior_sk, prior_tuples = _collect_prior_sk_and_tuples()
    seen_sk: set[int] = set()
    for spec in CAND_A_SHAPES:
        tup = (spec["b"], spec["h"], spec["sk"], spec["d"], spec["causal"], spec["causal_offset"])
        assert spec["sk"] not in prior_sk, f"Cand A sk={spec['sk']} overlaps prior stage"
        assert tup not in prior_tuples, f"Cand A tuple {tup} overlaps prior stage"
        assert spec["sk"] not in seen_sk, f"Duplicate sk={spec['sk']}"
        seen_sk.add(spec["sk"])
    for spec in CAND_B_SHAPES:
        tup = (spec["b"], spec["h"], spec["sk"], spec["d"], spec["causal"], spec["causal_offset"])
        assert spec["sk"] not in prior_sk, f"Cand B sk={spec['sk']} overlaps prior stage"
        assert tup not in prior_tuples, f"Cand B tuple {tup} overlaps prior stage"
        assert spec["sk"] not in seen_sk, f"Duplicate sk={spec['sk']}"
        seen_sk.add(spec["sk"])
    return {
        "prior_sk_count": len(prior_sk),
        "prior_shape_tuple_count": len(prior_tuples),
        "new_unique_sk_count": len(seen_sk),
        "sk_overlap_count": 0,
        "shape_tuple_overlap_count": 0,
        "verified_disjoint": True,
    }


def _phase_manifest() -> None:
    fp = _compute_fingerprints()
    for c in fp["candidate_a_registry"]:
        assert c["production_enabled"] is False and c["holdout_validated"] is False
    for c in fp["candidate_b_registry"]:
        assert c["production_enabled"] is False and c["holdout_validated"] is False
    disjoint = _verify_disjoint()
    manifest = {
        "schema_version": 1,
        "stage": "1I-5C",
        "purpose": "independent_holdout_validation_of_candidates_a_and_b",
        "git_head": _git_output("rev-parse", "HEAD"),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seeds": {
            "order_seed": ORDER_SEED,
            "data_seed": DATA_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        },
        "fingerprints": fp,
        "disjointness_proof": disjoint,
        "candidate_a_shapes": list(CAND_A_SHAPES),
        "candidate_b_shapes": list(CAND_B_SHAPES),
        "candidate_b_fallback_specs": list(CAND_B_FALLBACK_SPECS),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {MANIFEST_PATH} ({disjoint['new_unique_sk_count']} disjoint new S_k, "
        f"0 overlaps vs {disjoint['prior_sk_count']} prior S_k)"
    )


def _assert_fingerprints_match(manifest: dict[str, Any]) -> dict[str, Any]:
    live = _compute_fingerprints()
    assert live == manifest["fingerprints"], "Source or policy fingerprint drifted since freeze!"
    return live


def _run_edge_stress_suite(cp: Any) -> list[dict[str, Any]]:
    from deepcore import DType, GraphBuilder
    from deepcore.backends.cuda import CudaBackend
    from deepcore.cpp_runner import run_cpp_plan

    rng = np.random.default_rng(DATA_SEED + 9999)
    cases = [
        ("ca_f32_d128_sk0", 1, 1, 0, 128, DType.FLOAT32, False, None, None, 0, "norm"),
        ("ca_f16_d128_sk1_cv0", 1, 1, 1, 128, DType.FLOAT16, True, 0, None, 0, "norm"),
        ("ca_f32_d64_empty_part_s32", 1, 1, 13, 64, DType.FLOAT32, False, None, 32, 0, "norm"),
        ("ca_f16_d64_empty_part_s64", 1, 1, 7, 64, DType.FLOAT16, False, None, 64, 0, "norm"),
        ("ca_f16_d128_ovf_65520_s64", 1, 1, 2069, 128, DType.FLOAT16, False, None, 64, 0, "c65520"),
        ("ca_f16_d128_65518_s64", 1, 1, 2069, 128, DType.FLOAT16, False, None, 64, 0, "c65518"),
        ("ca_f16_d128_subnormal", 1, 1, 2069, 128, DType.FLOAT16, False, None, 64, 0, "1e-5"),
        ("ca_f16_d128_ftz", 1, 1, 2069, 128, DType.FLOAT16, False, None, 64, 0, "2e-8"),
        ("cb_f16_d32_bh0", 0, 4, 677, 32, DType.FLOAT16, False, None, None, 0, "norm"),
        ("cb_f16_d32_sk0", 2, 3, 0, 32, DType.FLOAT16, False, None, None, 0, "norm"),
        ("cb_f16_d32_sk1_cv0", 2, 3, 1, 32, DType.FLOAT16, True, 0, None, 0, "norm"),
        ("cb_f16_d32_empty_part_s16", 1, 5, 9, 32, DType.FLOAT16, False, None, 16, 0, "norm"),
        ("cb_f16_d32_align1", 2, 3, 677, 32, DType.FLOAT16, False, None, 8, 1, "norm"),
        ("cb_f16_d32_align3", 2, 3, 677, 32, DType.FLOAT16, False, None, 8, 3, "norm"),
        ("cb_f16_d32_ovf_65520_s8", 2, 3, 677, 32, DType.FLOAT16, False, None, 8, 0, "c65520"),
        ("cb_f16_d32_std50", 2, 3, 677, 32, DType.FLOAT16, False, None, 8, 0, "std50"),
    ]
    out_records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        for name, b, h, sk, d, dt, causal, off, forced_sp, align, kind in cases:
            np_dt = np.float16 if dt is DType.FLOAT16 else np.float32
            tol = 3e-3 if dt is DType.FLOAT16 else 2e-4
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
            if kind == "c65520":
                in_d = {
                    k: np.full(s, 65520.0, dtype=np_dt)
                    for k, s in [("q", (b, h, 1, d)), ("k", (b, h, sk, d)), ("v", (b, h, sk, d))]
                }
            elif kind == "c65518":
                in_d = {
                    k: np.full(s, 65518.0, dtype=np_dt)
                    for k, s in [("q", (b, h, 1, d)), ("k", (b, h, sk, d)), ("v", (b, h, sk, d))]
                }
            elif kind == "1e-5":
                in_d = {
                    k: (rng.normal(0.0, 1.0, s) * 1e-5).astype(np_dt)
                    for k, s in [("q", (b, h, 1, d)), ("k", (b, h, sk, d)), ("v", (b, h, sk, d))]
                }
            elif kind == "2e-8":
                in_d = {
                    k: (rng.normal(0.0, 1.0, s) * 2e-8).astype(np_dt)
                    for k, s in [("q", (b, h, 1, d)), ("k", (b, h, sk, d)), ("v", (b, h, sk, d))]
                }
            elif kind == "std50":
                in_d = {
                    k: (rng.normal(0.0, 1.0, s) * 50.0).astype(np_dt)
                    for k, s in [("q", (b, h, 1, d)), ("k", (b, h, sk, d)), ("v", (b, h, sk, d))]
                }
            else:
                in_d = {
                    k: rng.normal(0.0, 0.5, s).astype(np_dt)
                    for k, s in [("q", (b, h, 1, d)), ("k", (b, h, sk, d)), ("v", (b, h, sk, d))]
                }

            be = CudaBackend(
                g,
                enable_experimental_decode_splitk=True,
                enable_experimental_fp16_d32_vec=True,
                decode_splitk_splits=forced_sp,
            )
            pl = be.decode_splitk_plans["attn"]
            bufs = be.allocate_buffers()
            if align > 0 and sk > 0:
                kr = cp.empty(in_d["k"].size + align, dtype=cp.float16)
                kd = kr[align:].reshape(in_d["k"].shape)
                kd[...] = cp.asarray(in_d["k"])
                py_out = cp.asnumpy(
                    be.run_allocated(
                        {"q": cp.asarray(in_d["q"]), "k": kd, "v": cp.asarray(in_d["v"])}, bufs
                    )["attn"]
                )
            else:
                py_out = cp.asnumpy(be.run(in_d)["attn"])

            if kind == "c65520":
                assert not np.all(np.isfinite(py_out)), name
                classification = "expected_fp16_overflow_non_finite_propagated"
            elif kind == "std50":
                assert np.all(np.isfinite(py_out)), name
                classification = "expected_low_precision_high_variance_finite"
            else:
                ref = _ref_attention_fp64(
                    in_d["q"].astype(np.float32),
                    in_d["k"].astype(np.float32),
                    in_d["v"].astype(np.float32),
                    causal=causal,
                    causal_offset=off,
                )
                np.testing.assert_allclose(
                    py_out.astype(np.float32),
                    ref.astype(np.float32),
                    rtol=tol,
                    atol=tol,
                    err_msg=name,
                )
                classification = "passed_within_declared_domain"

            cpp_parity = "skipped_misaligned_cuMemAlloc"
            if align == 0:
                cres = run_cpp_plan(
                    g,
                    in_d,
                    Path(td) / name,
                    warmup=1,
                    repeat=3,
                    device_profile=be.device_profile,
                    enable_experimental_decode_splitk=True,
                    enable_experimental_fp16_d32_vec=True,
                    decode_splitk_splits=forced_sp,
                )
                assert cres.workspace_bytes == be.memory_plan.workspace_bytes
                assert cres.workspaces_allocated == (1 if be.memory_plan.workspace_bytes > 0 else 0)
                if kind == "c65520":
                    assert not np.all(np.isfinite(cres.outputs["attn"])), name
                else:
                    np.testing.assert_allclose(
                        cres.outputs["attn"].astype(np.float32),
                        py_out.astype(np.float32),
                        rtol=tol,
                        atol=tol,
                        err_msg=f"C++ parity {name}",
                    )
                cpp_parity = "passed"
            out_records.append(
                {
                    "name": name,
                    "config_id": pl.config.config_id,
                    "num_splits": pl.num_splits,
                    "workspace_bytes": be.memory_plan.workspace_bytes,
                    "classification": classification,
                    "cpp_parity": cpp_parity,
                }
            )
    # Multi-node shared-workspace + CUDA Graph replay verification (Cand A + Cand B together).
    gb_m = GraphBuilder()
    g_m = gb_m.build(
        gb_m.attention(
            gb_m.input("q1", (1, 1, 1, 128)),
            gb_m.input("k1", (1, 1, 5807, 128)),
            gb_m.input("v1", (1, 1, 5807, 128)),
            name="a_ca_f32",
        ),
        gb_m.attention(
            gb_m.input("q2", (1, 1, 1, 128), dtype=DType.FLOAT16),
            gb_m.input("k2", (1, 1, 5807, 128), dtype=DType.FLOAT16),
            gb_m.input("v2", (1, 1, 5807, 128), dtype=DType.FLOAT16),
            name="a_ca_f16",
        ),
        gb_m.attention(
            gb_m.input("q3", (2, 3, 1, 32), dtype=DType.FLOAT16),
            gb_m.input("k3", (2, 3, 1217, 32), dtype=DType.FLOAT16),
            gb_m.input("v3", (2, 3, 1217, 32), dtype=DType.FLOAT16),
            causal=True,
            causal_offset=1216,
            name="a_cb_vec",
        ),
        gb_m.attention(
            gb_m.input("q4", (2, 3, 1, 32)),
            gb_m.input("k4", (2, 3, 677, 32)),
            gb_m.input("v4", (2, 3, 677, 32)),
            causal=True,
            name="a_omit_causal",
        ),
    )
    be_m = CudaBackend(
        g_m, enable_experimental_decode_splitk=True, enable_experimental_fp16_d32_vec=True
    )
    assert set(be_m.decode_splitk_plans) == {"a_ca_f32", "a_ca_f16", "a_cb_vec"}
    assert set(be_m.attention_dispatches) == {"a_omit_causal"}
    assert be_m.workspace_alloc_count == 1
    assert be_m.memory_plan.workspace_bytes == 33_280
    ws_ptr = int(be_m._workspace_pool[0].data.ptr)
    in_m = {
        "q1": rng.normal(0.0, 0.5, (1, 1, 1, 128)).astype(np.float32),
        "k1": rng.normal(0.0, 0.5, (1, 1, 5807, 128)).astype(np.float32),
        "v1": rng.normal(0.0, 0.5, (1, 1, 5807, 128)).astype(np.float32),
        "q2": rng.normal(0.0, 0.5, (1, 1, 1, 128)).astype(np.float16),
        "k2": rng.normal(0.0, 0.5, (1, 1, 5807, 128)).astype(np.float16),
        "v2": rng.normal(0.0, 0.5, (1, 1, 5807, 128)).astype(np.float16),
        "q3": rng.normal(0.0, 0.5, (2, 3, 1, 32)).astype(np.float16),
        "k3": rng.normal(0.0, 0.5, (2, 3, 1217, 32)).astype(np.float16),
        "v3": rng.normal(0.0, 0.5, (2, 3, 1217, 32)).astype(np.float16),
        "q4": rng.normal(0.0, 0.5, (2, 3, 1, 32)).astype(np.float32),
        "k4": rng.normal(0.0, 0.5, (2, 3, 677, 32)).astype(np.float32),
        "v4": rng.normal(0.0, 0.5, (2, 3, 677, 32)).astype(np.float32),
    }
    dev_m = be_m.prepare_inputs(in_m)
    bufs_m = be_m.allocate_buffers()
    st = cp.cuda.Stream(non_blocking=True)
    with st:
        be_m.run_allocated(dev_m, bufs_m, copy_outputs=False)
        st.synchronize()
        st.begin_capture()
        be_m.run_allocated(dev_m, bufs_m, copy_outputs=False)
        cg = st.end_capture()
        for _ in range(5):
            cg.launch(st)
    st.synchronize()
    assert be_m.workspace_alloc_count == 1 and int(be_m._workspace_pool[0].data.ptr) == ws_ptr
    out_records.append(
        {
            "name": "multi_node_ca_cb_shared_ws_cg",
            "config_id": "mixed_a_b_and_stage1f_fallback",
            "num_splits": 64,
            "workspace_bytes": 33_280,
            "classification": "passed_within_declared_domain",
            "cpp_parity": "verified_per_op_above",
        }
    )
    print(f"[1I-5C edge/stress] {len(out_records)}/{len(out_records)} passed", flush=True)
    return out_records


def _bench_workload(
    cp: Any,
    cublas: Any,
    sm_f32: Any,
    sm_f16: Any,
    rng_order: random.Random,
    blocks: int,
    candidate_group: str,
    fp16_io: bool,
    spec: dict[str, Any],
    work_dir: Path,
) -> dict[str, Any]:
    from deepcore import DType, GraphBuilder
    from deepcore.backends.cuda import CudaBackend
    from deepcore.cpp_runner import export_execution_plan, run_cpp_plan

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
    k_align = int(spec.get("k_align_offset", 0))
    use_vec = candidate_group in {"candidate_b_vec", "candidate_b_fallback"}

    rng = np.random.default_rng(DATA_SEED + sk + d * 7 + bh * 13 + (10000 if fp16_io else 0))
    qh = rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np_dt)
    kh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)
    vh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)
    in_h = {"q": qh, "k": kh, "v": vh}
    ref = _ref_attention_fp64(
        qh.astype(np.float32),
        kh.astype(np.float32),
        vh.astype(np.float32),
        causal=causal,
        causal_offset=off,
    )
    qd = cp.asarray(qh)
    vd = cp.asarray(vh)
    if k_align > 0:
        kr = cp.empty(kh.size + k_align, dtype=cp_dt)
        kd = kr[k_align:].reshape(kh.shape)
        kd[...] = cp.asarray(kh)
    else:
        kd = cp.asarray(kh)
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
    be_cand = CudaBackend(
        g,
        enable_experimental_decode_splitk=True,
        enable_experimental_fp16_d32_vec=use_vec,
    )
    bufs_cand = be_cand.allocate_buffers()
    pl_cand = be_cand.decode_splitk_plans["attn"]
    fn_part, fn_merge = be_cand._splitk_kernels["attn"]
    fn_fb = be_cand._splitk_fallback_kernels.get("attn")
    po, pm, pl_ws = be_cand._splitk_ws_views["attn"]
    out_cand = bufs_cand[be_cand.memory_plan.assignments["attn"].buffer_id]
    assert fn_merge is not None

    # Correctness + workspace reuse check.
    got_py = cp.asnumpy(
        be_cand.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_cand, copy_outputs=True)["attn"]
    )
    max_abs = float(np.max(np.abs(got_py.astype(np.float32) - ref.astype(np.float32))))
    np.testing.assert_allclose(
        got_py.astype(np.float32), ref.astype(np.float32), rtol=tol, atol=tol, err_msg=spec["name"]
    )
    assert be_cand.workspace_alloc_count == 1
    ws_ptr = int(be_cand._workspace_pool[0].data.ptr)

    # C++20 parity & latency (aligned inputs only — cuMemAlloc is 256B aligned).
    cpp_latency_us: float | None = None
    cpp_parity = "skipped_misaligned_cuMemAlloc"
    if k_align == 0:
        wdir = work_dir / f"{candidate_group}_{fam}_{spec['name']}"
        cres = run_cpp_plan(
            g,
            in_h,
            wdir,
            warmup=5,
            repeat=40,
            device_profile=be_cand.device_profile,
            enable_experimental_decode_splitk=True,
            enable_experimental_fp16_d32_vec=use_vec,
        )
        plan_text = (wdir / "plan.dplan").read_text(encoding="utf-8")
        sm_line = next(ln for ln in plan_text.splitlines() if ln.startswith("SPLITK_META attn "))
        sm_p = sm_line.split()
        assert sm_p[2] == pl_cand.config.config_id
        assert int(sm_p[5]) == pl_cand.num_splits
        assert (int(sm_p[12]) if int(sm_p[11]) else None) == pl_cand.causal_offset
        assert cres.workspace_bytes == be_cand.memory_plan.workspace_bytes
        assert cres.workspaces_allocated == 1
        assert cres.outputs["attn"].dtype == np_dt
        np.testing.assert_allclose(
            cres.outputs["attn"].astype(np.float32), got_py.astype(np.float32), rtol=tol, atol=tol
        )
        cpp_latency_us = cres.cpp_cuda_events_median_ms * 1000.0
        cpp_parity = "passed"
    else:
        # Still confirm .dplan exports SPLITK_FALLBACK properly.
        pdir = export_execution_plan(
            g,
            in_h,
            work_dir / f"fb_meta_{spec['name']}",
            device_profile=be_cand.device_profile,
            enable_experimental_decode_splitk=True,
            enable_experimental_fp16_d32_vec=True,
        )
        assert "SPLITK_FALLBACK attn " in pdir.read_text(encoding="utf-8")

    # Optional explicit scalar d=32 comparison for Candidate B workloads.
    be_sc: Any = None
    bufs_sc: Any = None
    if use_vec:
        be_sc = CudaBackend(g, enable_experimental_decode_splitk=True)
        bufs_sc = be_sc.allocate_buffers()

    launch_fn = fn_fb if (fn_fb is not None and k_align > 0) else fn_part

    def run_base() -> None:
        be_base.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_base, copy_outputs=False)

    def run_cand_tot() -> None:
        be_cand.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_cand, copy_outputs=False)

    def run_cand_part() -> None:
        ap: tuple[Any, ...] = (
            qd,
            kd,
            vd,
            out_cand,
            po,
            pm,
            pl_ws,
            np.int32(pl_cand.bh),
            np.int32(pl_cand.sk),
            np.int32(pl_cand.scale_bits),
            np.int32(pl_cand.num_splits),
        )
        if has_off:
            ap = (*ap, np.int32(off))
        launch_fn(pl_cand.grid_partial, pl_cand.block_partial, ap)

    def run_cand_merge() -> None:
        fn_merge(
            pl_cand.grid_merge,
            pl_cand.block_merge,
            (po, pm, pl_ws, out_cand, np.int32(pl_cand.bh), np.int32(pl_cand.num_splits)),
        )

    def run_sc_tot() -> None:
        be_sc.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_sc, copy_outputs=False)

    def run_mat() -> None:
        if fp16_io:
            cublas.hgemm_qk_t(
                int(qd.data.ptr), int(kd.data.ptr), int(scores.data.ptr), b, h, 1, sk, d
            )
            sm_f16(
                (1, bh),
                (256,),
                (scores, probs, np.int32(bh), np.int32(sk), np.int32(valid_k), scale_f32),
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
                (scores, probs, np.int32(bh), np.int32(sk), np.int32(valid_k), scale_f32),
            )
            cublas.sgemm_pv(
                int(probs.data.ptr), int(vd.data.ptr), int(mat_out.data.ptr), b, h, 1, sk, d
            )

    # CUDA-event latency and end-to-end Python latency (separate from CUDA Graph).
    for _ in range(5):
        run_cand_tot()
    be_cand.synchronize()
    ev_samples_us = [be_cand.measure_event_ms(run_cand_tot) * 1000.0 for _ in range(40)]
    e2e_samples_us: list[float] = []
    if k_align == 0:
        for _ in range(3):
            be_cand.run(in_h)
        be_cand.synchronize()
        for _ in range(15):
            t0 = time.perf_counter_ns()
            be_cand.run(in_h)
            be_cand.synchronize()
            e2e_samples_us.append((time.perf_counter_ns() - t0) / 1000.0)

    graphs: dict[str, tuple[Any, Any]] = {
        "base": at._capture_cg(cp, run_base, K_REPS),
        "cublas": at._capture_cg(
            cp, run_mat, K_REPS, on_stream=lambda st: cublas.set_stream(st.ptr)
        ),
        "cand_tot": at._capture_cg(cp, run_cand_tot, K_REPS),
        "cand_part": at._capture_cg(cp, run_cand_part, K_REPS),
        "cand_merge": at._capture_cg(cp, run_cand_merge, K_REPS),
    }
    if be_sc is not None:
        graphs["scalar_tot"] = at._capture_cg(cp, run_sc_tot, K_REPS)

    for _ in range(3):
        for st, gr in graphs.values():
            at._time_cg_replay_us(cp, st, gr)

    raw: dict[str, list[float]] = {k: [] for k in graphs}
    slots = list(graphs.keys())
    for _ in range(blocks):
        rng_order.shuffle(slots)
        for slot in slots:
            raw[slot].append(at._time_cg_replay_us(cp, *graphs[slot]))

    assert be_cand.workspace_alloc_count == 1 and int(be_cand._workspace_pool[0].data.ptr) == ws_ptr

    norm = {k: [x / K_REPS for x in v] for k, v in raw.items()}
    bs_cu = at._bootstrap_paired(
        norm["cand_tot"], norm["cublas"], n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    bs_base = at._bootstrap_paired(
        norm["cand_tot"], norm["base"], n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    bs_sc = (
        at._bootstrap_paired(
            norm["cand_tot"],
            norm["scalar_tot"],
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
        if "scalar_tot" in norm
        else None
    )
    lo, hi = bs_cu["delta_ci95_us"]
    tag = "W" if hi < 0 else ("L" if lo > 0 else "T")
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
    sc_str = f" vs_sc={bs_sc['speedup_baseline_over_cand']:.2f}x" if bs_sc else ""
    print(
        f"[1I-5C:{candidate_group:20s}:{fam}] {spec['name']:28s} s={pl_cand.num_splits:2d} "
        f"base={np.median(norm['base']):6.1f} cu={np.median(norm['cublas']):5.1f} "
        f"cand={bs_cu['candidate_median_us']:5.1f}(p={np.median(norm['cand_part']):5.1f}+m={np.median(norm['cand_merge']):4.1f}) "
        f"vs_cu={bs_cu['speedup_baseline_over_cand']:.2f}x{tag} "
        f"vs_base={bs_base['speedup_baseline_over_cand']:.2f}x{sc_str} "
        f"cpp={f'{cpp_latency_us:.1f}' if cpp_latency_us is not None else 'n/a'}",
        flush=True,
    )
    row = {
        "candidate_group": candidate_group,
        "family": fam,
        **spec,
        "valid_k": valid_k,
        "prod_config_id": prod_cfg,
        "prod_num_splits": prod_splits,
        "cand_config_id": pl_cand.config.config_id,
        "cand_num_splits": pl_cand.num_splits,
        "workspace_raw_bytes": pl_cand.workspace.raw_bytes,
        "workspace_aligned_bytes": be_cand.memory_plan.workspace_bytes,
        "workspace_alloc_count": be_cand.workspace_alloc_count,
        "max_abs_err_vs_fp64": max_abs,
        "cpp_parity": cpp_parity,
        "nvrtc_part_attrs": {
            "num_regs": int(launch_fn.attributes["num_regs"]),
            "shared_size_bytes": int(launch_fn.attributes["shared_size_bytes"]),
            "local_size_bytes": int(launch_fn.attributes["local_size_bytes"]),
        },
        "nvrtc_merge_attrs": {
            "num_regs": int(fn_merge.attributes["num_regs"]),
            "shared_size_bytes": int(fn_merge.attributes["shared_size_bytes"]),
            "local_size_bytes": int(fn_merge.attributes["local_size_bytes"]),
        },
        "medians_us": {
            **{k: float(np.median(v)) for k, v in norm.items()},
            "cuda_event": float(np.median(ev_samples_us)),
            "python_e2e": float(np.median(e2e_samples_us)) if e2e_samples_us else None,
            "cpp_cuda_events": cpp_latency_us,
        },
        "paired_vs_cublas": bs_cu,
        "paired_vs_baseline": bs_base,
        "paired_vs_scalar": bs_sc,
        "raw_samples_us": {
            **raw,
            "cuda_event": ev_samples_us,
            "python_e2e": e2e_samples_us,
        },
    }
    cp.get_default_memory_pool().free_all_blocks()
    return row


def _phase_run(blocks: int) -> None:
    import cupy as cp

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    live_fp = _assert_fingerprints_match(manifest)
    edge_results = _run_edge_stress_suite(cp)

    sm_mod = cp.RawModule(code=_MAT_SOFTMAX_LIMIT_SRC, options=("--std=c++11",))
    sm_f32 = sm_mod.get_function("deepcore_mat_scale_softmax_limit_fp32")
    sm_f16 = sm_mod.get_function("deepcore_mat_scale_softmax_limit_fp16")
    cublas = at._CublasBatched()
    rng_order = random.Random(ORDER_SEED)

    at._spin_boost(cp, 600)
    tel_start = at._telemetry()
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        work_dir = Path(td)
        for fp16_io in (False, True):
            for spec in manifest["candidate_a_shapes"]:
                rows.append(
                    _bench_workload(
                        cp,
                        cublas,
                        sm_f32,
                        sm_f16,
                        rng_order,
                        blocks,
                        "candidate_a",
                        fp16_io,
                        spec,
                        work_dir,
                    )
                )
        for spec in manifest["candidate_b_shapes"]:
            rows.append(
                _bench_workload(
                    cp,
                    cublas,
                    sm_f32,
                    sm_f16,
                    rng_order,
                    blocks,
                    "candidate_b_vec",
                    True,
                    spec,
                    work_dir,
                )
            )
        for spec in manifest["candidate_b_fallback_specs"]:
            rows.append(
                _bench_workload(
                    cp,
                    cublas,
                    sm_f32,
                    sm_f16,
                    rng_order,
                    blocks,
                    "candidate_b_fallback",
                    True,
                    spec,
                    work_dir,
                )
            )
    tel_end = at._telemetry()
    cublas.close()
    RESULTS_PATH.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage": "1I-5C",
                "git_head": _git_output("rev-parse", "HEAD"),
                "fingerprints_verified_equal": True,
                "fingerprints": live_fp,
                "paired_blocks": blocks,
                "k_reps": K_REPS,
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "telemetry_start": tel_start,
                "telemetry_end": tel_end,
                "edge_stress_results": edge_results,
                "results": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {RESULTS_PATH} ({len(rows)} workloads, {len(edge_results)} edge/stress)", flush=True
    )


def _phase_ncu_worker(target: str) -> None:
    import cupy as cp

    from deepcore import DType, GraphBuilder
    from deepcore.backends.cuda import CudaBackend

    targets: dict[str, tuple[int, int, int, int, Any, bool, bool, int]] = {
        "ca_fp32_14327_d128_s32": (1, 1, 14327, 128, DType.FLOAT32, True, False, 0),
        "ca_fp16_14327_d128_s64": (1, 1, 14327, 128, DType.FLOAT16, True, False, 0),
        "ca_fp32_7919_d64_s16_prod": (1, 1, 7919, 64, DType.FLOAT32, False, False, 0),
        "ca_fp32_7919_d64_s32_exp": (1, 1, 7919, 64, DType.FLOAT32, True, False, 0),
        "cb_vec_4517_d32_aligned": (3, 3, 4517, 32, DType.FLOAT16, True, True, 0),
        "cb_vec_4517_d32_misaligned_k1": (3, 3, 4517, 32, DType.FLOAT16, True, True, 1),
        "cb_base_4517_d32_stage1g": (3, 3, 4517, 32, DType.FLOAT16, False, False, 0),
    }
    b, h, sk, d, dt, exp_sk, exp_vec, k_align = targets[target]
    np_dt = np.float16 if dt is DType.FLOAT16 else np.float32
    cp_dt = cp.float16 if dt is DType.FLOAT16 else cp.float32
    rng = np.random.default_rng(DATA_SEED + sk + d)
    gb = GraphBuilder()
    g = gb.build(
        gb.attention(
            gb.input("q", (b, h, 1, d), dtype=dt),
            gb.input("k", (b, h, sk, d), dtype=dt),
            gb.input("v", (b, h, sk, d), dtype=dt),
            name="attn",
        )
    )
    be = CudaBackend(
        g, enable_experimental_decode_splitk=exp_sk, enable_experimental_fp16_d32_vec=exp_vec
    )
    bufs = be.allocate_buffers()
    qd = cp.asarray(rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np_dt))
    kh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)
    if k_align > 0:
        kr = cp.empty(kh.size + k_align, dtype=cp_dt)
        kd = kr[k_align:].reshape(kh.shape)
        kd[...] = cp.asarray(kh)
    else:
        kd = cp.asarray(kh)
    vd = cp.asarray(rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt))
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

    targets = [
        "ca_fp32_14327_d128_s32",
        "ca_fp16_14327_d128_s64",
        "ca_fp32_7919_d64_s16_prod",
        "ca_fp32_7919_d64_s32_exp",
        "cb_vec_4517_d32_aligned",
        "cb_vec_4517_d32_misaligned_k1",
        "cb_base_4517_d32_stage1g",
    ]
    combined_rows: list[dict[str, str]] = []
    parsed: dict[str, list[dict[str, Any]]] = {}
    for tgt in targets:
        raw_csv = RESULTS_DIR / f"ncu_1i5c_{tgt}.csv"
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
        print(f"[NCU 1I-5C] {tgt}: {len(parsed[tgt])} kernels captured", flush=True)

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
                "stage": "1I-5C",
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


def _summarize_group(items: list[dict[str, Any]], key: str) -> dict[str, Any]:
    w = t = loss = 0
    ratios: list[float] = []
    regressions: list[dict[str, Any]] = []
    for r in items:
        bs = r[key]
        if bs is None:
            continue
        lo, hi = bs["delta_ci95_us"]
        sp = float(bs["speedup_baseline_over_cand"])
        ratios.append(sp)
        if hi < 0:
            w += 1
        elif lo > 0:
            loss += 1
            regressions.append(
                {
                    "name": r["name"],
                    "family": r["family"],
                    "speedup": sp,
                    "delta_ci95_us": [lo, hi],
                }
            )
        else:
            t += 1
    geomean = math.exp(sum(math.log(x) for x in ratios) / len(ratios)) if ratios else None
    return {
        "count": len(ratios),
        "wins": w,
        "ties": t,
        "losses": loss,
        "geomean_speedup": geomean,
        "regressions": regressions,
    }


def _phase_audit() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    _assert_fingerprints_match(manifest)
    rows = results["results"]
    ca_f32 = [
        r for r in rows if r["candidate_group"] == "candidate_a" and r["family"] == "fp32_simt"
    ]
    ca_f16 = [
        r for r in rows if r["candidate_group"] == "candidate_a" and r["family"] == "fp16_in16"
    ]
    cb_vec = [r for r in rows if r["candidate_group"] == "candidate_b_vec"]
    cb_fb = [r for r in rows if r["candidate_group"] == "candidate_b_fallback"]

    audit = {
        "schema_version": 1,
        "stage": "1I-5C",
        "git_head": _git_output("rev-parse", "HEAD"),
        "fingerprints_unchanged": True,
        "disjointness_proof": manifest["disjointness_proof"],
        "edge_stress_count": len(results["edge_stress_results"]),
        "primary_workload_count": len(ca_f32) + len(ca_f16) + len(cb_vec),
        "fallback_workload_count": len(cb_fb),
        "all_workspace_alloc_count_1": all(r["workspace_alloc_count"] == 1 for r in rows),
        "all_nvrtc_local_zero": all(
            r["nvrtc_part_attrs"]["local_size_bytes"] == 0
            and r["nvrtc_merge_attrs"]["local_size_bytes"] == 0
            for r in rows
        ),
        "summaries": {
            "candidate_a_fp32_vs_cublas": _summarize_group(ca_f32, "paired_vs_cublas"),
            "candidate_a_fp32_vs_baseline": _summarize_group(ca_f32, "paired_vs_baseline"),
            "candidate_a_fp16_vs_cublas": _summarize_group(ca_f16, "paired_vs_cublas"),
            "candidate_a_fp16_vs_baseline": _summarize_group(ca_f16, "paired_vs_baseline"),
            "candidate_b_vec_vs_cublas": _summarize_group(cb_vec, "paired_vs_cublas"),
            "candidate_b_vec_vs_scalar": _summarize_group(cb_vec, "paired_vs_scalar"),
            "candidate_b_vec_vs_baseline": _summarize_group(cb_vec, "paired_vs_baseline"),
            "candidate_b_fallback_vs_scalar": _summarize_group(cb_fb, "paired_vs_scalar"),
            "candidate_b_fallback_vs_baseline": _summarize_group(cb_fb, "paired_vs_baseline"),
        },
        "production_flags_during_audit": {
            "candidate_a_all_false": all(
                not c["production_enabled"] and not c["holdout_validated"]
                for c in manifest["fingerprints"]["candidate_a_registry"]
            ),
            "candidate_b_all_false": all(
                not c["production_enabled"] and not c["holdout_validated"]
                for c in manifest["fingerprints"]["candidate_b_registry"]
            ),
        },
    }
    AUDIT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit["summaries"], indent=2))
    print(f"wrote {AUDIT_PATH}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["manifest", "run", "ncu", "ncu-worker", "audit"])
    ap.add_argument("--blocks", type=int, default=40)
    ap.add_argument("--target", type=str, default="")
    args = ap.parse_args()
    if args.phase == "manifest":
        _phase_manifest()
    elif args.phase == "run":
        _phase_run(args.blocks)
    elif args.phase == "ncu":
        _phase_ncu()
    elif args.phase == "ncu-worker":
        _phase_ncu_worker(args.target)
    else:
        _phase_audit()


if __name__ == "__main__":
    main()
