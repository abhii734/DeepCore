"""Stage 1I-4 Independent FlashDecoding Runtime Validation Harness.

Strictly read-only audit of the frozen Stage 1I-3C runtime and split-selection policy:
  target_ctas_per_sm = 5, min_keys_per_split = 32, rounding = "ceil", max_splits = 16.
Does not modify any policy parameter, kernel emitter, memory planner, backend, or
dispatcher rule. Generates and fingerprints a disjoint holdout manifest BEFORE any
timing begins, verifies zero overlap with Stage 1I-2 / 1I-3B / 1I-3C workloads, and
records all raw measurements, numerical classifications, Python/C++ parity, workspace
reuse, executable negative tests, and paired bootstrap confidence intervals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "benchmarks" / "results"
MANIFEST_PATH = RESULTS_DIR / "stage1i-holdout-manifest.json"
RESULTS_PATH = RESULTS_DIR / "stage1i-holdout-results.json"
AUDIT_PATH = RESULTS_DIR / "stage1i-holdout-audit.json"
sys.path.insert(0, str(ROOT / "scripts"))

import autotune_attention as at  # noqa: E402
from benchmark_stage1i_splitk import BENCH_SHAPES as PRIOR_BENCH_SHAPES  # noqa: E402

MANIFEST_SEED = 20261240
DATA_SEED = 20261241
ORDER_SEED = 20261242
BOOTSTRAP_SEED = 19040
BOOTSTRAP_RESAMPLES = 5000

FROZEN_FILES: tuple[str, ...] = (
    "src/deepcore/backends/attention_registry.py",
    "src/deepcore/backends/cuda_codegen.py",
    "src/deepcore/backends/cuda.py",
    "src/deepcore/memory.py",
    "src/deepcore/cpp_runner.py",
    "cpp/deepcore_runner.cpp",
    "src/deepcore/ir.py",
    "src/deepcore/builder.py",
    "src/deepcore/evaluate.py",
    "benchmarks/results/stage1i-splitk.json",
    "benchmarks/results/stage1i-split-calibration.json",
    "benchmarks/results/stage1i-runtime-integration.json",
    "benchmarks/results/stage1i-runtime-ncu.json",
)

# All prior (b, h, sk, d) tuples and KV lengths from Stage 1I-2, 1I-3B, and 1I-3C.
PRIOR_SK_LENGTHS: frozenset[int] = frozenset(
    {
        0,
        1,
        5,
        17,
        33,
        37,
        64,
        65,
        97,
        128,
        129,
        193,
        256,
        257,
        512,
        517,
        521,
        769,
        1024,
        1291,
        2048,
        4096,
        4099,
    }
)

# 14 entirely new disjoint performance holdout shapes (Sq=1).
# Intentionally spans d in {32,64,128}, prime/irregular/medium/long KV lengths,
# small/odd/prime/large B*H (including bh=1, 3, 20, 24 outside calibration range 4..16),
# non-causal, full KV-cache causal decode, and partial positive causal_offset decode.
HOLDOUT_SHAPES: tuple[dict[str, Any], ...] = (
    {
        "name": "ho_1x3x1x311_d32_nc",
        "b": 1,
        "h": 3,
        "sk": 311,
        "d": 32,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "ho_1x7x1x613_d32_cv",
        "b": 1,
        "h": 7,
        "sk": 613,
        "d": 32,
        "causal": True,
        "causal_offset": 612,
    },
    {
        "name": "ho_3x4x1x1531_d32_nc",
        "b": 3,
        "h": 4,
        "sk": 1531,
        "d": 32,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "ho_1x11x1x199_d64_nc",
        "b": 1,
        "h": 11,
        "sk": 199,
        "d": 64,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "ho_1x3x1x997_d64_cv_mid",
        "b": 1,
        "h": 3,
        "sk": 997,
        "d": 64,
        "causal": True,
        "causal_offset": 600,
    },
    {
        "name": "ho_1x13x1x1601_d64_nc",
        "b": 1,
        "h": 13,
        "sk": 1601,
        "d": 64,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "ho_2x6x1x3001_d64_cv",
        "b": 2,
        "h": 6,
        "sk": 3001,
        "d": 64,
        "causal": True,
        "causal_offset": 3000,
    },
    {
        "name": "ho_3x8x1x384_d64_nc",
        "b": 3,
        "h": 8,
        "sk": 384,
        "d": 64,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "ho_1x6x1x1483_d128_cv",
        "b": 1,
        "h": 6,
        "sk": 1483,
        "d": 128,
        "causal": True,
        "causal_offset": 1482,
    },
    {
        "name": "ho_1x7x1x2503_d128_nc",
        "b": 1,
        "h": 7,
        "sk": 2503,
        "d": 128,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "ho_2x5x1x1777_d128_cv_mid",
        "b": 2,
        "h": 5,
        "sk": 1777,
        "d": 128,
        "causal": True,
        "causal_offset": 1200,
    },
    {
        "name": "ho_1x3x1x3571_d128_nc",
        "b": 1,
        "h": 3,
        "sk": 3571,
        "d": 128,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "ho_2x10x1x750_d128_nc",
        "b": 2,
        "h": 10,
        "sk": 750,
        "d": 128,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "ho_1x1x1x6143_d128_cv",
        "b": 1,
        "h": 1,
        "sk": 6143,
        "d": 128,
        "causal": True,
        "causal_offset": 6142,
    },
)

# Materialized softmax helper supporting explicit valid_k <= sk for causal_offset decode parity.
_MAT_SOFTMAX_LIMIT_SRC = r"""
extern "C" __global__ void deepcore_mat_scale_softmax_limit_fp32(
    const float* scores, float* probs, int bh, int sk, int valid_k, float scale) {
  const int bh_idx = blockIdx.y;
  if (bh_idx >= bh) return;
  const int tid = threadIdx.x;
  const int base = bh_idx * sk;
  const int limit = (valid_k < sk) ? valid_k : sk;
  float local_max = __int_as_float(0xff800000);
  for (int j = tid; j < limit; j += blockDim.x) {
    local_max = fmaxf(local_max, scores[base + j] * scale);
  }
  __shared__ float smem[32];
  for (int off = 16; off > 0; off >>= 1)
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  if ((tid & 31) == 0) smem[tid >> 5] = local_max;
  __syncthreads();
  float rmax = __int_as_float(0xff800000);
  if (tid < 32) {
    rmax = (tid < (blockDim.x >> 5)) ? smem[tid] : __int_as_float(0xff800000);
    for (int off = 16; off > 0; off >>= 1)
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    if (tid == 0) smem[0] = rmax;
  }
  __syncthreads();
  rmax = smem[0];
  float local_sum = 0.0f;
  for (int j = tid; j < limit; j += blockDim.x) {
    const float e = isfinite(rmax) ? expf(scores[base + j] * scale - rmax) : 0.0f;
    probs[base + j] = e;
    local_sum += e;
  }
  for (int j = limit + tid; j < sk; j += blockDim.x) {
    probs[base + j] = 0.0f;
  }
  for (int off = 16; off > 0; off >>= 1)
    local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
  if ((tid & 31) == 0) smem[tid >> 5] = local_sum;
  __syncthreads();
  float rsum = 0.0f;
  if (tid < 32) {
    rsum = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
    for (int off = 16; off > 0; off >>= 1)
      rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
    if (tid == 0) smem[0] = rsum;
  }
  __syncthreads();
  const float inv = (smem[0] > 0.0f) ? (1.0f / smem[0]) : 0.0f;
  for (int j = tid; j < limit; j += blockDim.x) {
    probs[base + j] *= inv;
  }
}

__device__ __forceinline__ float _ho_h2f(unsigned short h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  return f;
}
__device__ __forceinline__ unsigned short _ho_f2h(float f) {
  unsigned short h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
  return h;
}

extern "C" __global__ void deepcore_mat_scale_softmax_limit_fp16(
    const unsigned short* scores_h, unsigned short* probs_h,
    int bh, int sk, int valid_k, float scale) {
  const int bh_idx = blockIdx.y;
  if (bh_idx >= bh) return;
  const int tid = threadIdx.x;
  const int base = bh_idx * sk;
  const int limit = (valid_k < sk) ? valid_k : sk;
  float local_max = __int_as_float(0xff800000);
  for (int j = tid; j < limit; j += blockDim.x) {
    local_max = fmaxf(local_max, _ho_h2f(scores_h[base + j]) * scale);
  }
  __shared__ float smem[32];
  for (int off = 16; off > 0; off >>= 1)
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  if ((tid & 31) == 0) smem[tid >> 5] = local_max;
  __syncthreads();
  float rmax = __int_as_float(0xff800000);
  if (tid < 32) {
    rmax = (tid < (blockDim.x >> 5)) ? smem[tid] : __int_as_float(0xff800000);
    for (int off = 16; off > 0; off >>= 1)
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    if (tid == 0) smem[0] = rmax;
  }
  __syncthreads();
  rmax = smem[0];
  float local_sum = 0.0f;
  for (int j = tid; j < limit; j += blockDim.x) {
    const float e = isfinite(rmax) ? expf(_ho_h2f(scores_h[base + j]) * scale - rmax) : 0.0f;
    probs_h[base + j] = _ho_f2h(e);
    local_sum += e;
  }
  for (int j = limit + tid; j < sk; j += blockDim.x) {
    probs_h[base + j] = 0u;
  }
  for (int off = 16; off > 0; off >>= 1)
    local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
  if ((tid & 31) == 0) smem[tid >> 5] = local_sum;
  __syncthreads();
  float rsum = 0.0f;
  if (tid < 32) {
    rsum = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
    for (int off = 16; off > 0; off >>= 1)
      rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
    if (tid == 0) smem[0] = rsum;
  }
  __syncthreads();
  const float inv = (smem[0] > 0.0f) ? (1.0f / smem[0]) : 0.0f;
  for (int j = tid; j < limit; j += blockDim.x) {
    probs_h[base + j] = _ho_f2h(_ho_h2f(probs_h[base + j]) * inv);
  }
}
"""


def _git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _sha256_file(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def _current_fingerprints() -> dict[str, Any]:
    from deepcore.backends.attention_registry import (
        DEFAULT_SPLITK_MAX_SPLITS,
        DEFAULT_SPLITK_MIN_KEYS_PER_SPLIT,
        DEFAULT_SPLITK_ROUNDING,
        DEFAULT_SPLITK_TARGET_CTAS_PER_SM,
    )

    policy = {
        "target_ctas_per_sm": DEFAULT_SPLITK_TARGET_CTAS_PER_SM,
        "min_keys_per_split": DEFAULT_SPLITK_MIN_KEYS_PER_SPLIT,
        "rounding": DEFAULT_SPLITK_ROUNDING,
        "max_splits": DEFAULT_SPLITK_MAX_SPLITS,
    }
    policy_json = json.dumps(policy, sort_keys=True, separators=(",", ":"))
    diff_bytes = subprocess.check_output(["git", "diff", "040d9fc"], cwd=ROOT)
    return {
        "source_commit": _git_output("rev-parse", "HEAD"),
        "stage1g_frozen_tag_commit": _git_output(
            "rev-parse", "stage-1g-tensor-core-frozen^{commit}"
        ),
        "working_tree_diff_sha256": hashlib.sha256(diff_bytes).hexdigest(),
        "working_tree_diff_bytes": len(diff_bytes),
        "file_sha256": {rel: _sha256_file(rel) for rel in FROZEN_FILES},
        "frozen_policy": policy,
        "frozen_policy_sha256": hashlib.sha256(policy_json.encode()).hexdigest(),
    }


def _ref_attention_fp64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    causal: bool,
    causal_offset: int | None,
) -> np.ndarray:
    b, h, sq, d = q.shape
    sk = k.shape[2]
    if bh_zero := (b * h == 0 or sq == 0 or sk == 0):
        _ = bh_zero
        return np.zeros((b, h, sq, d), dtype=q.dtype)
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    scores = np.matmul(q64, np.swapaxes(k64, -1, -2)) * (1.0 / math.sqrt(d))
    if causal:
        eff = 0 if causal_offset is None else causal_offset
        qi = np.arange(sq, dtype=np.int64)[:, None] + np.int64(eff)
        ki = np.arange(sk, dtype=np.int64)[None, :]
        mask = ki <= qi
        masked = np.where(mask, scores, -np.inf)
    else:
        mask = np.ones((sq, sk), dtype=bool)
        masked = scores
    rmax = np.max(masked, axis=-1, keepdims=True)
    all_masked = ~np.isfinite(rmax) & (rmax < 0.0)
    safe = np.where(all_masked, 0.0, rmax)
    exps = np.where(mask, np.exp(np.where(mask, masked - safe, -np.inf)), 0.0)
    rsum = np.sum(exps, axis=-1, keepdims=True)
    probs = np.where(rsum > 0.0, exps / rsum, 0.0)
    return np.matmul(probs, v64).astype(q.dtype)


def _verify_disjoint_holdout() -> dict[str, Any]:
    prior_tuples = {(b, h, sk, d) for _, b, h, sk, d in PRIOR_BENCH_SHAPES}
    seen_tuples: set[tuple[int, int, int, int]] = set()
    seen_names: set[str] = set()
    for entry in HOLDOUT_SHAPES:
        t = (entry["b"], entry["h"], entry["sk"], entry["d"])
        assert entry["name"] not in seen_names, f"Duplicate holdout name {entry['name']}"
        assert t not in seen_tuples, f"Duplicate holdout tuple {t}"
        assert t not in prior_tuples, f"Holdout tuple overlaps prior benchmark: {t}"
        assert entry["sk"] not in PRIOR_SK_LENGTHS, f"Holdout sk={entry['sk']} overlaps prior sk"
        seen_names.add(entry["name"])
        seen_tuples.add(t)
    return {
        "holdout_shape_count": len(HOLDOUT_SHAPES),
        "prior_bench_tuples": [list(t) for t in sorted(prior_tuples)],
        "prior_sk_lengths_excluded": sorted(PRIOR_SK_LENGTHS),
        "tuple_overlap_count": 0,
        "sk_overlap_count": 0,
        "verified_disjoint": True,
    }


def _phase_manifest() -> None:
    disjoint = _verify_disjoint_holdout()
    fp = _current_fingerprints()
    manifest = {
        "schema_version": 1,
        "stage": "1I-4",
        "track": "independent_flash_decoding_holdout_manifest",
        "production_enabled": False,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seeds": {
            "manifest_seed": MANIFEST_SEED,
            "data_seed": DATA_SEED,
            "order_seed": ORDER_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        },
        "disjointness_proof": disjoint,
        "fingerprints": fp,
        "families": ["fp32_simt", "fp16_in16"],
        "workloads": list(HOLDOUT_SHAPES),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {MANIFEST_PATH} ({len(HOLDOUT_SHAPES)} disjoint shapes)")
    print(f"policy_sha256={fp['frozen_policy_sha256']}")
    print(f"diff_sha256={fp['working_tree_diff_sha256']}")


def _verify_manifest_integrity() -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cur = _current_fingerprints()
    exp = manifest["fingerprints"]
    assert cur["frozen_policy_sha256"] == exp["frozen_policy_sha256"], "Policy hash drifted!"
    assert cur["working_tree_diff_sha256"] == exp["working_tree_diff_sha256"], (
        "Working tree diff drifted!"
    )
    for rel, h in exp["file_sha256"].items():
        assert cur["file_sha256"][rel] == h, f"Frozen file drifted: {rel}"
    return manifest


def _err_summary(actual: np.ndarray, ref: np.ndarray, tol: float) -> dict[str, Any]:
    a = actual.astype(np.float64)
    r = ref.astype(np.float64)
    finite_a = bool(np.all(np.isfinite(a)))
    finite_r = bool(np.all(np.isfinite(r)))
    if a.size == 0:
        return {"all_finite": True, "max_abs_err": 0.0, "max_rel_err": 0.0, "within_tol": True}
    if not finite_a or not finite_r:
        return {
            "all_finite": finite_a,
            "max_abs_err": None,
            "max_rel_err": None,
            "within_tol": False,
        }
    diff = np.abs(a - r)
    max_abs = float(np.max(diff))
    max_rel = float(np.max(diff / np.maximum(np.abs(r), 1e-12)))
    within = bool(np.allclose(a, r, rtol=tol, atol=tol))
    return {
        "all_finite": True,
        "max_abs_err": max_abs,
        "max_rel_err": max_rel,
        "within_tol": within,
    }


def _run_edge_and_negative_suite(cp: Any, prof: Any, tmp_dir: Path) -> dict[str, Any]:
    from deepcore import DType, GraphBuilder
    from deepcore.backends.attention_registry import DECODE_SPLITK_CONFIG_REGISTRY
    from deepcore.backends.cuda import CudaBackend
    from deepcore.cpp_runner import (
        build_cpp_runner,
        export_execution_plan,
        find_cxx_compiler,
        find_nvrtc_library,
        run_cpp_plan,
    )

    assert all(
        not c.production_enabled and not c.holdout_validated for c in DECODE_SPLITK_CONFIG_REGISTRY
    )
    has_cpp = find_cxx_compiler() is not None and find_nvrtc_library() is not None
    rng = np.random.default_rng(DATA_SEED + 99)
    edge_results: list[dict[str, Any]] = []

    edge_specs = [
        (
            "edge_bh0_sk137_d64",
            0,
            5,
            137,
            64,
            DType.FLOAT32,
            False,
            None,
            "norm",
            "passed_within_domain",
        ),
        ("edge_sk0_d128", 1, 7, 0, 128, DType.FLOAT16, False, None, "norm", "passed_within_domain"),
        (
            "edge_sk1_d32_cv_off0",
            1,
            6,
            1,
            32,
            DType.FLOAT16,
            True,
            0,
            "norm",
            "passed_within_domain",
        ),
        (
            "edge_sk31_d64_nc",
            1,
            5,
            31,
            64,
            DType.FLOAT32,
            False,
            None,
            "norm",
            "passed_within_domain",
        ),
        (
            "edge_cv_explicit_zero_d64",
            1,
            6,
            401,
            64,
            DType.FLOAT32,
            True,
            0,
            "norm",
            "passed_within_domain",
        ),
        (
            "edge_fp16_subnormal_1e5",
            1,
            3,
            211,
            64,
            DType.FLOAT16,
            False,
            None,
            "1e-5",
            "passed_within_domain",
        ),
        (
            "edge_fp16_ftz_2e8",
            1,
            3,
            211,
            64,
            DType.FLOAT16,
            False,
            None,
            "2e-8",
            "passed_within_domain",
        ),
        (
            "edge_fp16_dyn_range",
            1,
            3,
            211,
            64,
            DType.FLOAT16,
            False,
            None,
            "range",
            "passed_within_domain",
        ),
        (
            "edge_fp16_highvar_std50",
            1,
            3,
            211,
            64,
            DType.FLOAT16,
            False,
            None,
            "std50",
            "expected_low_precision_limit",
        ),
        (
            "edge_fp16_65518",
            1,
            3,
            101,
            32,
            DType.FLOAT16,
            False,
            None,
            "c65518",
            "passed_within_domain",
        ),
        (
            "edge_fp16_65520_ovf",
            1,
            3,
            101,
            32,
            DType.FLOAT16,
            False,
            None,
            "c65520",
            "expected_fp16_overflow",
        ),
        (
            "edge_fp32_extreme_logits",
            1,
            3,
            211,
            128,
            DType.FLOAT32,
            False,
            None,
            "std50",
            "passed_within_domain",
        ),
    ]

    for name, b, h, sk, d, dt, causal, off, kind, expected_cls in edge_specs:
        np_dt = np.float16 if dt is DType.FLOAT16 else np.float32
        tol = 3e-3 if dt is DType.FLOAT16 else 2e-4
        if kind == "norm":
            qh = rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np_dt)
            kh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)
            vh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)
        elif kind == "1e-5":
            qh = (rng.normal(0.0, 1.0, (b, h, 1, d)) * 1e-5).astype(np_dt)
            kh = (rng.normal(0.0, 1.0, (b, h, sk, d)) * 1e-5).astype(np_dt)
            vh = (rng.normal(0.0, 1.0, (b, h, sk, d)) * 1e-5).astype(np_dt)
        elif kind == "2e-8":
            qh = (rng.normal(0.0, 1.0, (b, h, 1, d)) * 2e-8).astype(np_dt)
            kh = (rng.normal(0.0, 1.0, (b, h, sk, d)) * 2e-8).astype(np_dt)
            vh = (rng.normal(0.0, 1.0, (b, h, sk, d)) * 2e-8).astype(np_dt)
        elif kind == "range":
            qh = rng.uniform(1e-4, 1e4, (b, h, 1, d)).astype(np_dt)
            kh = rng.uniform(1e-4, 1e4, (b, h, sk, d)).astype(np_dt)
            vh = rng.uniform(1e-4, 1e4, (b, h, sk, d)).astype(np_dt)
        elif kind == "std50":
            qh = (rng.normal(0.0, 1.0, (b, h, 1, d)) * 50.0).astype(np_dt)
            kh = (rng.normal(0.0, 1.0, (b, h, sk, d)) * 50.0).astype(np_dt)
            vh = (rng.normal(0.0, 1.0, (b, h, sk, d)) * 50.0).astype(np_dt)
        elif kind == "c65518":
            qh = np.full((b, h, 1, d), 65518.0, dtype=np_dt)
            kh = np.full((b, h, sk, d), 65518.0, dtype=np_dt)
            vh = np.full((b, h, sk, d), 65518.0, dtype=np_dt)
        else:
            qh = np.full((b, h, 1, d), 65520.0, dtype=np_dt)
            kh = np.full((b, h, sk, d), 65520.0, dtype=np_dt)
            vh = np.full((b, h, sk, d), 65520.0, dtype=np_dt)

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
        be = CudaBackend(g, enable_experimental_decode_splitk=True)
        sk_plan = be.decode_splitk_plans["attn"]
        in_d = {"q": qh, "k": kh, "v": vh}
        py_out = cp.asnumpy(be.run(in_d)["attn"])
        ref = _ref_attention_fp64(
            qh.astype(np.float32),
            kh.astype(np.float32),
            vh.astype(np.float32),
            causal=causal,
            causal_offset=off,
        )
        err = _err_summary(py_out, ref, tol)
        s1_ok = True
        if sk_plan.num_splits == 1 or sk_plan.bh == 0:
            s1_ok = (
                be.memory_plan.workspace_bytes == 0
                and be.workspace_alloc_count == 0
                and be._splitk_kernels["attn"][1] is None
            )

        cpp_parity = None
        if has_cpp:
            cres = run_cpp_plan(
                g,
                in_d,
                tmp_dir / f"edge_{name}",
                warmup=1,
                repeat=3,
                device_profile=prof,
                enable_experimental_decode_splitk=True,
            )
            c_out = cres.outputs["attn"]
            ws_ok = (
                cres.workspace_bytes == be.memory_plan.workspace_bytes
                and cres.workspaces_allocated == (1 if be.memory_plan.workspace_bytes > 0 else 0)
            )
            if expected_cls == "expected_fp16_overflow":
                cpp_ok = (not np.all(np.isfinite(c_out))) and ws_ok
            else:
                cpp_ok = (
                    bool(
                        np.allclose(
                            c_out.astype(np.float32), py_out.astype(np.float32), rtol=tol, atol=tol
                        )
                    )
                    and ws_ok
                )
            cpp_parity = {
                "ok": cpp_ok,
                "workspace_match": ws_ok,
                "workspace_bytes": cres.workspace_bytes,
            }

        if expected_cls == "expected_fp16_overflow":
            cls = (
                "expected_fp16_overflow"
                if (not np.all(np.isfinite(py_out)))
                else "unexpected_failure"
            )
        elif expected_cls == "expected_low_precision_limit":
            cls = "expected_low_precision_limit" if err["all_finite"] else "unexpected_failure"
        else:
            cls = "passed_within_domain" if (err["within_tol"] and s1_ok) else "unexpected_failure"

        edge_results.append(
            {
                "name": name,
                "num_splits": sk_plan.num_splits,
                "workspace_bytes": be.memory_plan.workspace_bytes,
                "s1_direct_ok": s1_ok,
                "err": err,
                "cpp_parity": cpp_parity,
                "classification": cls,
            }
        )

    # Causal omitted (None) vs explicit 0: omitted MUST stay on Stage 1F/1G; outputs match.
    gb_o = GraphBuilder()
    g_o = gb_o.build(
        gb_o.attention(
            gb_o.input("q", (1, 6, 1, 64)),
            gb_o.input("k", (1, 6, 401, 64)),
            gb_o.input("v", (1, 6, 401, 64)),
            causal=True,
            name="attn",
        )
    )
    be_o = CudaBackend(g_o, enable_experimental_decode_splitk=True)
    qh = rng.normal(0.0, 0.5, (1, 6, 1, 64)).astype(np.float32)
    kh = rng.normal(0.0, 0.5, (1, 6, 401, 64)).astype(np.float32)
    vh = rng.normal(0.0, 0.5, (1, 6, 401, 64)).astype(np.float32)
    out_o = cp.asnumpy(be_o.run({"q": qh, "k": kh, "v": vh})["attn"])
    ref_o = _ref_attention_fp64(qh, kh, vh, causal=True, causal_offset=None)
    omit_isolation_ok = (
        "attn" not in be_o.decode_splitk_plans
        and be_o.attention_dispatches["attn"].config_id == "fp32_simt_d64_br64_bc64_w8_ovl_swz"
        and bool(np.allclose(out_o, ref_o, rtol=2e-4, atol=2e-4))
    )

    # TF32 and FP16-in32 isolation checks.
    isolation_checks: dict[str, Any] = {"causal_omit_none_stays_stage1f": omit_isolation_ok}
    for tag, prec, exp_cfg in [
        ("tf32", "tf32", "tf32_tc_d64_br64_bc16_w4_ovl"),
        ("fp16_in32", "fp16", "fp16_in32_tc_d64_br64_bc64_w4_ovl"),
    ]:
        gb_i = GraphBuilder()
        g_i = gb_i.build(
            gb_i.attention(
                gb_i.input("q", (1, 5, 1, 64)),
                gb_i.input("k", (1, 5, 613, 64)),
                gb_i.input("v", (1, 5, 613, 64)),
                precision=prec,
                name="attn",
            )
        )
        be_i = CudaBackend(g_i, enable_experimental_decode_splitk=True)
        isolation_checks[f"{tag}_stays_stage1g"] = (
            "attn" not in be_i.decode_splitk_plans
            and be_i.attention_dispatches["attn"].config_id == exp_cfg
        )

    # Multi-node sequential workspace reuse + cross-graph shared workspace_pool.
    gb_m = GraphBuilder()
    g_m = gb_m.build(
        gb_m.attention(
            gb_m.input("q1", (1, 3, 1, 32)),
            gb_m.input("k1", (1, 3, 311, 32)),
            gb_m.input("v1", (1, 3, 311, 32)),
            name="a1",
        ),
        gb_m.attention(
            gb_m.input("q2", (1, 7, 1, 128)),
            gb_m.input("k2", (1, 7, 2503, 128)),
            gb_m.input("v2", (1, 7, 2503, 128)),
            name="a2",
        ),
        gb_m.attention(
            gb_m.input("q3", (1, 11, 1, 64), dtype=DType.FLOAT16),
            gb_m.input("k3", (1, 11, 199, 64), dtype=DType.FLOAT16),
            gb_m.input("v3", (1, 11, 199, 64), dtype=DType.FLOAT16),
            name="a3",
        ),
    )
    be_m = CudaBackend(g_m, enable_experimental_decode_splitk=True)
    in_m = {
        "q1": rng.normal(0.0, 0.5, (1, 3, 1, 32)).astype(np.float32),
        "k1": rng.normal(0.0, 0.5, (1, 3, 311, 32)).astype(np.float32),
        "v1": rng.normal(0.0, 0.5, (1, 3, 311, 32)).astype(np.float32),
        "q2": rng.normal(0.0, 0.5, (1, 7, 1, 128)).astype(np.float32),
        "k2": rng.normal(0.0, 0.5, (1, 7, 2503, 128)).astype(np.float32),
        "v2": rng.normal(0.0, 0.5, (1, 7, 2503, 128)).astype(np.float32),
        "q3": rng.normal(0.0, 0.5, (1, 11, 1, 64)).astype(np.float16),
        "k3": rng.normal(0.0, 0.5, (1, 11, 199, 64)).astype(np.float16),
        "v3": rng.normal(0.0, 0.5, (1, 11, 199, 64)).astype(np.float16),
    }
    ws_ptr_m = int(be_m._workspace_pool[0].data.ptr)
    for _ in range(5):
        out_m = {k: cp.asnumpy(v) for k, v in be_m.run(in_m).items()}
    multi_ok = (
        be_m.workspace_alloc_count == 1
        and int(be_m._workspace_pool[0].data.ptr) == ws_ptr_m
        and len({ws.buffer_id for ws in be_m.memory_plan.workspaces}) == 1
        and be_m.memory_plan.workspace_bytes
        == max(ws.aligned_bytes for ws in be_m.memory_plan.workspaces)
        and bool(
            np.allclose(
                out_m["a1"],
                _ref_attention_fp64(
                    in_m["q1"], in_m["k1"], in_m["v1"], causal=False, causal_offset=None
                ),
                rtol=2e-4,
                atol=2e-4,
            )
        )
        and bool(
            np.allclose(
                out_m["a2"],
                _ref_attention_fp64(
                    in_m["q2"], in_m["k2"], in_m["v2"], causal=False, causal_offset=None
                ),
                rtol=2e-4,
                atol=2e-4,
            )
        )
        and bool(
            np.allclose(
                out_m["a3"].astype(np.float32),
                _ref_attention_fp64(
                    in_m["q3"].astype(np.float32),
                    in_m["k3"].astype(np.float32),
                    in_m["v3"].astype(np.float32),
                    causal=False,
                    causal_offset=None,
                ),
                rtol=3e-3,
                atol=3e-3,
            )
        )
    )

    pool: dict[int, Any] = {}
    pool_allocs: list[int] = []
    pool_ok = True
    for bh, sk, d in [(3, 311, 32), (10, 1777, 128), (6, 1483, 64)]:
        gb_p = GraphBuilder()
        g_p = gb_p.build(
            gb_p.attention(
                gb_p.input("q", (1, bh, 1, d)),
                gb_p.input("k", (1, bh, sk, d)),
                gb_p.input("v", (1, bh, sk, d)),
                name="attn",
            )
        )
        be_p = CudaBackend(g_p, enable_experimental_decode_splitk=True, workspace_pool=pool)
        pool_allocs.append(be_p.workspace_alloc_count)
        inp_p = {
            "q": rng.normal(0.0, 0.5, (1, bh, 1, d)).astype(np.float32),
            "k": rng.normal(0.0, 0.5, (1, bh, sk, d)).astype(np.float32),
            "v": rng.normal(0.0, 0.5, (1, bh, sk, d)).astype(np.float32),
        }
        got_p = cp.asnumpy(be_p.run(inp_p)["attn"])
        ref_p = _ref_attention_fp64(
            inp_p["q"], inp_p["k"], inp_p["v"], causal=False, causal_offset=None
        )
        pool_ok = pool_ok and bool(np.allclose(got_p, ref_p, rtol=2e-4, atol=2e-4))
    pool_ok = pool_ok and (pool_allocs == [1, 1, 0])

    # Executable-level negative tests against freshly exported holdout .dplan.
    cpp_neg: list[dict[str, Any]] = []
    if has_cpp:
        exe = build_cpp_runner()
        nvrtc = find_nvrtc_library()
        assert nvrtc is not None
        gb_n = GraphBuilder()
        g_n = gb_n.build(
            gb_n.attention(
                gb_n.input("q", (1, 7, 1, 64)),
                gb_n.input("k", (1, 7, 613, 64)),
                gb_n.input("v", (1, 7, 613, 64)),
                causal=True,
                causal_offset=500,
                name="attn",
            )
        )
        base_plan = export_execution_plan(
            g_n,
            {
                "q": np.zeros((1, 7, 1, 64), np.float32),
                "k": np.zeros((1, 7, 613, 64), np.float32),
                "v": np.zeros((1, 7, 613, 64), np.float32),
            },
            tmp_dir / "neg_base",
            device_profile=prof,
            enable_experimental_decode_splitk=True,
        )
        blines = base_plan.read_text(encoding="utf-8").splitlines()
        wi = next(i for i, ln in enumerate(blines) if ln.startswith("WORKSPACE "))
        si = next(i for i, ln in enumerate(blines) if ln.startswith("SPLITK_META "))
        wp = blines[wi].split()
        sp = blines[si].split()
        neg_cases = [
            ("ws_bad_dtype", wi, " ".join([*wp[:2], "float16", *wp[3:]]), "must use float32"),
            (
                "ws_raw_gt_aligned",
                wi,
                " ".join([*wp[:4], str(int(wp[3]) + 4), wp[5]]),
                "size bounds invalid",
            ),
            ("ws_bad_align", wi, " ".join([*wp[:5], "24"]), "power of two >= 4"),
            (
                "sm_tf32_rejected",
                si,
                " ".join([*sp[:3], "tf32", *sp[4:]]),
                "Unsupported split-K precision/io_dtype",
            ),
            (
                "sm_fp16_in32_rejected",
                si,
                " ".join([*sp[:3], "fp16", *sp[4:]]),
                "Unsupported split-K precision/io_dtype",
            ),
            (
                "sm_overlap_po_pm",
                si,
                " ".join([*sp[:15], "0", *sp[16:]]),
                "workspace regions overlap",
            ),
            ("sm_oob_pl", si, " ".join([*sp[:16], wp[3], *sp[17:]]), "exceeds workspace bounds"),
            (
                "sm_bad_offset",
                si,
                " ".join([*sp[:12], "-1", *sp[13:]]),
                "causal_offset out of range",
            ),
        ]
        for cname, idx, newline, expect in neg_cases:
            lines = list(blines)
            lines[idx] = newline
            pfile = tmp_dir / f"ho_neg_{cname}.dplan"
            pfile.write_text("\n".join(lines) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [str(exe), str(pfile), "--nvrtc", str(nvrtc), "--warmup", "0", "--repeat", "1"],
                capture_output=True,
                text=True,
                check=False,
            )
            combined = proc.stdout + "\n" + proc.stderr
            cpp_neg.append({"case": cname, "rejected": proc.returncode != 0 and expect in combined})

    return {
        "edge_cases": edge_results,
        "isolation_checks": isolation_checks,
        "multi_node_reuse_ok": multi_ok,
        "cross_graph_pool_ok": pool_ok,
        "cross_graph_pool_allocs": pool_allocs,
        "cpp_negative_tests": cpp_neg,
    }


def _bench_one_holdout(
    cp: Any,
    prof: Any,
    cublas: Any,
    sm_f32: Any,
    sm_f16: Any,
    rng_order: random.Random,
    spec: dict[str, Any],
    fp16_io: bool,
    blocks: int,
    tmp_dir: Path,
    has_cpp: bool,
) -> dict[str, Any]:
    from deepcore import DType, GraphBuilder
    from deepcore.backends.cuda import CudaBackend
    from deepcore.cpp_runner import run_cpp_plan

    name = spec["name"]
    b, h, sk, d = spec["b"], spec["h"], spec["sk"], spec["d"]
    causal = spec["causal"]
    off = spec["causal_offset"]
    dt = DType.FLOAT16 if fp16_io else DType.FLOAT32
    np_dt = np.float16 if fp16_io else np.float32
    cp_dt = cp.float16 if fp16_io else cp.float32
    tol = 3e-3 if fp16_io else 2e-4
    bh = b * h
    valid_k = min(sk, off + 1) if (causal and off is not None) else (min(sk, 1) if causal else sk)
    scale_f32 = np.float32(1.0 / math.sqrt(d))

    rng = np.random.default_rng(DATA_SEED + (1000 if fp16_io else 0) + sk + bh * 17 + d)
    qh = rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np_dt)
    kh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)
    vh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)
    host_in = {"q": qh, "k": kh, "v": vh}
    qd, kd, vd = cp.asarray(qh), cp.asarray(kh), cp.asarray(vh)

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

    be_base = CudaBackend(g, enable_experimental_decode_splitk=False)
    bufs_base = be_base.allocate_buffers()
    t0_setup = time.perf_counter()
    be_sk = CudaBackend(g, enable_experimental_decode_splitk=True)
    cp.cuda.get_current_stream().synchronize()
    setup_compile_ms = (time.perf_counter() - t0_setup) * 1000.0
    bufs_sk = be_sk.allocate_buffers()
    allocs_init = be_sk.workspace_alloc_count

    sk_plan = be_sk.decode_splitk_plans["attn"]
    sp = sk_plan.num_splits
    fn_part, fn_merge = be_sk._splitk_kernels["attn"]
    po, pm, pl = be_sk._splitk_ws_views["attn"]
    out_sk = bufs_sk[be_sk.memory_plan.assignments["attn"].buffer_id]

    # Independent FP64 correctness check on Python split-K output.
    ref = _ref_attention_fp64(
        qh.astype(np.float32),
        kh.astype(np.float32),
        vh.astype(np.float32),
        causal=causal,
        causal_offset=off,
    )
    py_out = cp.asnumpy(
        be_sk.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_sk, copy_outputs=True)["attn"]
    )
    py_err = _err_summary(py_out, ref, tol)

    # C++20 runtime parity & standalone event latency.
    cpp_info: dict[str, Any] = {"available": False}
    if has_cpp:
        fam_tag = "fp16" if fp16_io else "fp32"
        cres = run_cpp_plan(
            g,
            host_in,
            tmp_dir / f"{fam_tag}_{name}",
            warmup=10,
            repeat=40,
            device_profile=prof,
            enable_experimental_decode_splitk=True,
        )
        c_out = cres.outputs["attn"]
        c_err = _err_summary(c_out, ref, tol)
        py_cpp_match = bool(
            c_out.dtype == py_out.dtype
            and np.allclose(c_out.astype(np.float32), py_out.astype(np.float32), rtol=tol, atol=tol)
            and cres.workspace_bytes == be_sk.memory_plan.workspace_bytes
            and cres.workspaces_allocated == (1 if be_sk.memory_plan.workspace_bytes > 0 else 0)
        )
        plan_lines = (
            (tmp_dir / f"{fam_tag}_{name}" / "plan.dplan").read_text(encoding="utf-8").splitlines()
        )
        sm_line = next(ln for ln in plan_lines if ln.startswith("SPLITK_META attn "))
        sm_parts = sm_line.split()
        meta_parity = (
            sm_parts[2] == sk_plan.config.config_id
            and int(sm_parts[5]) == sk_plan.num_splits
            and int(sm_parts[12]) == (-1 if off is None else off)
        )
        cpp_info = {
            "available": True,
            "cpp_cuda_events_median_ms": cres.cpp_cuda_events_median_ms,
            "workspace_bytes": cres.workspace_bytes,
            "workspaces_allocated": cres.workspaces_allocated,
            "dtype": str(c_out.dtype),
            "fp64_err": c_err,
            "py_cpp_output_and_workspace_match": py_cpp_match,
            "splitk_meta_parity": meta_parity,
        }

    # Materialized cuBLAS with exact valid_k causal limit.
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

    def run_tot() -> None:
        be_sk.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_sk, copy_outputs=False)

    def run_part() -> None:
        if off is None:
            args_p: tuple[Any, ...] = (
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
            )
        else:
            args_p = (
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
                np.int32(off),
            )
        fn_part(sk_plan.grid_partial, sk_plan.block_partial, args_p)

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
    ev_pre_stats = at._time_ev_ms(cp, run_tot, 5, 25)
    ev_dev_stats = at._time_ev_ms(cp, lambda: be_sk.run_device({"q": qd, "k": kd, "v": vd}), 5, 25)
    ev_base_stats = at._time_ev_ms(cp, run_base, 5, 25)

    e2e_samples_ms: list[float] = []
    for _ in range(5):
        _ = cp.asnumpy(be_sk.run(host_in)["attn"])
    cp.cuda.get_current_stream().synchronize()
    for _ in range(15):
        t0 = time.perf_counter()
        _ = cp.asnumpy(be_sk.run(host_in)["attn"])
        cp.cuda.get_current_stream().synchronize()
        e2e_samples_ms.append((time.perf_counter() - t0) * 1000.0)
    e2e_host_ms = float(np.median(e2e_samples_ms))

    allocs_after = be_sk.workspace_alloc_count
    norm_b = [x / k_reps for x in raw_base]
    norm_m = [x / k_reps for x in raw_mat]
    norm_t = [x / k_reps for x in raw_tot]
    norm_p = [x / k_reps for x in raw_part]
    norm_mg = [x / k_reps for x in raw_merge] if raw_merge else [0.0] * blocks
    bs_base = at._bootstrap_paired(
        norm_t, norm_b, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )
    bs_mat = at._bootstrap_paired(
        norm_t, norm_m, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
    )

    ci_lo_m, ci_hi_m = bs_mat["delta_ci95_us"]
    outcome_mat = "win" if ci_hi_m < 0 else ("loss" if ci_lo_m > 0 else "tie")
    ci_lo_b, ci_hi_b = bs_base["delta_ci95_us"]
    outcome_base = "win" if ci_hi_b < 0 else ("loss" if ci_lo_b > 0 else "tie")
    fam = "fp16_in16" if fp16_io else "fp32_simt"
    m_attrs = dict(fn_merge.attributes) if fn_merge is not None else {}
    print(
        f"[{fam}] {name:26s} s={sp:2d} ctas={bh * sp:3d} tot={bs_mat['candidate_median_us']:5.1f}us "
        f"(p={float(np.median(norm_p)):5.1f} m={float(np.median(norm_mg)):3.1f}) "
        f"base={bs_base['baseline_median_us']:6.1f} mat={bs_mat['baseline_median_us']:5.1f} | "
        f"vs_base={bs_base['speedup_baseline_over_cand']:.2f}x({outcome_base[0].upper()}) "
        f"vs_mat={bs_mat['speedup_baseline_over_cand']:.2f}x({outcome_mat[0].upper()}) "
        f"ci=[{ci_lo_m:+.1f},{ci_hi_m:+.1f}] cpp={cpp_info.get('cpp_cuda_events_median_ms', -1):.4f}ms "
        f"ok={py_err['within_tol']}/{cpp_info.get('py_cpp_output_and_workspace_match')}",
        flush=True,
    )
    return {
        "shape_name": name,
        "family": fam,
        "b": b,
        "h": h,
        "bh": bh,
        "sk": sk,
        "valid_k": valid_k,
        "d": d,
        "causal": causal,
        "causal_offset": off,
        "config_id": sk_plan.config.config_id,
        "baseline_config_id": be_base.attention_dispatches["attn"].config_id,
        "selected_splits": sp,
        "cta_count": bh * sp,
        "selection_reason": sk_plan.reason,
        "workspace_raw_bytes": int(sk_plan.workspace.raw_bytes),
        "workspace_aligned_bytes": int(be_sk.memory_plan.workspace_bytes),
        "workspace_alloc_count_init": allocs_init,
        "workspace_alloc_count_after_runs": allocs_after,
        "regs_per_thread_partial": int(fn_part.attributes["num_regs"]),
        "static_smem_bytes_partial": int(fn_part.attributes["shared_size_bytes"]),
        "nvrtc_local_bytes_partial": int(fn_part.attributes["local_size_bytes"]),
        "regs_per_thread_merge": int(m_attrs.get("num_regs", 0)),
        "static_smem_bytes_merge": int(m_attrs.get("shared_size_bytes", 0)),
        "nvrtc_local_bytes_merge": int(m_attrs.get("local_size_bytes", 0)),
        "py_fp64_err": py_err,
        "cpp_parity": cpp_info,
        "k_reps": k_reps,
        "cg_part_only_us": float(np.median(norm_p)),
        "cg_merge_only_us": float(np.median(norm_mg)),
        "outcome_vs_baseline": outcome_base,
        "outcome_vs_cublas": outcome_mat,
        "paired_vs_baseline": bs_base,
        "paired_vs_materialized_io_dtype": bs_mat,
        "setup_compile_ms": setup_compile_ms,
        "ev_prealloc_ms": ev_pre_stats["median_ms"],
        "ev_prealloc_samples_ms": ev_pre_stats["samples_ms"],
        "ev_run_device_ms": ev_dev_stats["median_ms"],
        "ev_run_device_samples_ms": ev_dev_stats["samples_ms"],
        "ev_baseline_ms": ev_base_stats["median_ms"],
        "ev_baseline_samples_ms": ev_base_stats["samples_ms"],
        "end_to_end_host_ms": e2e_host_ms,
        "end_to_end_host_samples_ms": e2e_samples_ms,
        "raw_replay_us": {
            "splitk_total": raw_tot,
            "baseline": raw_base,
            "materialized": raw_mat,
            "part_only": raw_part,
            "merge_only": raw_merge,
        },
    }


def _phase_run(blocks: int) -> None:
    import cupy as cp

    from deepcore.backends.attention_registry import DeviceProfile
    from deepcore.cpp_runner import find_cxx_compiler, find_nvrtc_library

    manifest = _verify_manifest_integrity()
    prof = DeviceProfile.from_cupy_device()
    has_cpp = find_cxx_compiler() is not None and find_nvrtc_library() is not None
    sm_mod = cp.RawModule(code=_MAT_SOFTMAX_LIMIT_SRC, options=("--std=c++11",))
    sm_f32 = sm_mod.get_function("deepcore_mat_scale_softmax_limit_fp32")
    sm_f16 = sm_mod.get_function("deepcore_mat_scale_softmax_limit_fp16")
    cublas = at._CublasBatched()
    rng_order = random.Random(ORDER_SEED)

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="dc_1i4_") as td:
        tmp_dir = Path(td)
        edge_suite = _run_edge_and_negative_suite(cp, prof, tmp_dir)
        at._spin_boost(cp, 600)
        tel_start = at._telemetry()
        for fp16_io in (False, True):
            for spec in manifest["workloads"]:
                rows.append(
                    _bench_one_holdout(
                        cp,
                        prof,
                        cublas,
                        sm_f32,
                        sm_f16,
                        rng_order,
                        spec,
                        fp16_io,
                        blocks,
                        tmp_dir,
                        has_cpp,
                    )
                )
                cp.get_default_memory_pool().free_all_blocks()
        tel_end = at._telemetry()
    cublas.close()

    # Aggregate family summaries honestly (including every win, tie, and loss).
    family_summary: dict[str, Any] = {}
    for fam in ("fp32_simt", "fp16_in16"):
        f_rows = [r for r in rows if r["family"] == fam]
        ratios_mat = [
            r["paired_vs_materialized_io_dtype"]["speedup_baseline_over_cand"] for r in f_rows
        ]
        ratios_base = [r["paired_vs_baseline"]["speedup_baseline_over_cand"] for r in f_rows]
        losses_mat = [
            {
                "shape": r["shape_name"],
                "splits": r["selected_splits"],
                "ctas": r["cta_count"],
                "ratio_vs_cublas": r["paired_vs_materialized_io_dtype"][
                    "speedup_baseline_over_cand"
                ],
                "delta_ci95_us": r["paired_vs_materialized_io_dtype"]["delta_ci95_us"],
                "cand_us": r["paired_vs_materialized_io_dtype"]["candidate_median_us"],
                "cublas_us": r["paired_vs_materialized_io_dtype"]["baseline_median_us"],
            }
            for r in f_rows
            if r["outcome_vs_cublas"] != "win"
        ]
        family_summary[fam] = {
            "count": len(f_rows),
            "vs_baseline": {
                "wins": sum(1 for r in f_rows if r["outcome_vs_baseline"] == "win"),
                "ties": sum(1 for r in f_rows if r["outcome_vs_baseline"] == "tie"),
                "losses": sum(1 for r in f_rows if r["outcome_vs_baseline"] == "loss"),
                "geomean_speedup": math.exp(
                    sum(math.log(x) for x in ratios_base) / len(ratios_base)
                ),
                "min_speedup": min(ratios_base),
                "max_speedup": max(ratios_base),
            },
            "vs_cublas_matching_io": {
                "wins": sum(1 for r in f_rows if r["outcome_vs_cublas"] == "win"),
                "ties": sum(1 for r in f_rows if r["outcome_vs_cublas"] == "tie"),
                "losses": sum(1 for r in f_rows if r["outcome_vs_cublas"] == "loss"),
                "geomean_speedup": math.exp(sum(math.log(x) for x in ratios_mat) / len(ratios_mat)),
                "min_speedup": min(ratios_mat),
                "max_speedup": max(ratios_mat),
                "non_wins": losses_mat,
            },
            "correctness_failures": sum(1 for r in f_rows if not r["py_fp64_err"]["within_tol"]),
            "cpp_parity_failures": sum(
                1
                for r in f_rows
                if r["cpp_parity"]["available"]
                and not (
                    r["cpp_parity"]["py_cpp_output_and_workspace_match"]
                    and r["cpp_parity"]["splitk_meta_parity"]
                )
            ),
            "workspace_alloc_violations": sum(
                1
                for r in f_rows
                if r["workspace_alloc_count_init"] != (1 if r["workspace_aligned_bytes"] > 0 else 0)
                or r["workspace_alloc_count_after_runs"] != r["workspace_alloc_count_init"]
            ),
        }

    # Verify manifest fingerprints stayed unchanged throughout execution.
    _verify_manifest_integrity()

    RESULTS_PATH.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage": "1I-4",
                "track": "independent_holdout_results",
                "production_enabled": False,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "manifest_sha256": hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
                "policy_sha256": manifest["fingerprints"]["frozen_policy_sha256"],
                "target_arch": prof.arch_name,
                "measured_cc": prof.compute_capability,
                "sm_count": prof.sm_count,
                "paired_blocks": blocks,
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "cuda_driver_version": int(cp.cuda.runtime.driverGetVersion()),
                "cuda_runtime_version": int(cp.cuda.runtime.runtimeGetVersion()),
                "cupy_version": cp.__version__,
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "telemetry_start": tel_start,
                "telemetry_end": tel_end,
                "edge_and_negative_suite": edge_suite,
                "results": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    edge_unexpected = sum(
        1 for e in edge_suite["edge_cases"] if e["classification"] == "unexpected_failure"
    )
    cpp_neg_fail = sum(1 for c in edge_suite["cpp_negative_tests"] if not c["rejected"])
    audit = {
        "schema_version": 1,
        "stage": "1I-4",
        "production_enabled": False,
        "holdout_validated_flag_changed": False,
        "policy_modified": False,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest_sha256": hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest(),
        "results_sha256": hashlib.sha256(RESULTS_PATH.read_bytes()).hexdigest(),
        "fingerprints": manifest["fingerprints"],
        "disjointness_proof": manifest["disjointness_proof"],
        "family_summary": family_summary,
        "edge_unexpected_failures": edge_unexpected,
        "isolation_checks": edge_suite["isolation_checks"],
        "multi_node_reuse_ok": edge_suite["multi_node_reuse_ok"],
        "cross_graph_pool_ok": edge_suite["cross_graph_pool_ok"],
        "cross_graph_pool_allocs": edge_suite["cross_graph_pool_allocs"],
        "cpp_negative_total": len(edge_suite["cpp_negative_tests"]),
        "cpp_negative_failures": cpp_neg_fail,
    }
    AUDIT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("\n=== FAMILY SUMMARY ===")
    print(json.dumps(family_summary, indent=2))
    print(
        f"edge_unexpected={edge_unexpected} cpp_neg_fail={cpp_neg_fail} multi={edge_suite['multi_node_reuse_ok']} pool={edge_suite['cross_graph_pool_ok']}"
    )
    print(f"wrote {RESULTS_PATH} and {AUDIT_PATH}")


def _run_ncu_target(target: str) -> None:
    import cupy as cp

    from deepcore import DType, GraphBuilder
    from deepcore.backends.cuda import CudaBackend

    lookup = {s["name"]: s for s in HOLDOUT_SHAPES}
    fp16_io = target.startswith("fp16_")
    sname = target[5:]
    spec = lookup[sname]
    b, h, sk, d = spec["b"], spec["h"], spec["sk"], spec["d"]
    dt = DType.FLOAT16 if fp16_io else DType.FLOAT32
    np_dt = np.float16 if fp16_io else np.float32
    rng = np.random.default_rng(DATA_SEED)
    gb = GraphBuilder()
    g = gb.build(
        gb.attention(
            gb.input("q", (b, h, 1, d), dtype=dt),
            gb.input("k", (b, h, sk, d), dtype=dt),
            gb.input("v", (b, h, sk, d), dtype=dt),
            causal=spec["causal"],
            causal_offset=spec["causal_offset"],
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
    p = argparse.ArgumentParser(description="Stage 1I-4 independent holdout validation")
    p.add_argument("--phase", choices=["manifest", "run"], default="run")
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--ncu-target", default="")
    args = p.parse_args()
    if args.ncu_target:
        _run_ncu_target(args.ncu_target)
    elif args.phase == "manifest":
        _phase_manifest()
    else:
        _phase_run(args.blocks)


if __name__ == "__main__":
    main()
