"""Stage 1I-5 experimental investigations (isolated from promoted production baseline).

Investigation A: B*H=1 long-context FlashDecoding (splits 16, 32, 64, 128) for FP32 & FP16-in16.
Investigation B: FP16-in16 d=32 vectorized sub-warp multi-key loads (16/8/4 lanes per key)
                 with alignment guards, NaN propagation, and w4/w8 ablations.

All tuning and holdout shapes are programmatically verified disjoint from Stages 1I-2,
1I-3B, 1I-3C, and 1I-4. Does NOT modify any production file, registry flag, or policy.
"""

from __future__ import annotations

import argparse
import json
import math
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
MANIFEST_PATH = RESULTS_DIR / "stage1i5-manifest.json"
RES_A_PATH = RESULTS_DIR / "stage1i5-inv-a-results.json"
RES_B_PATH = RESULTS_DIR / "stage1i5-inv-b-results.json"
sys.path.insert(0, str(ROOT / "scripts"))

import autotune_attention as at  # noqa: E402
from validate_stage1i_holdout import _MAT_SOFTMAX_LIMIT_SRC, _ref_attention_fp64  # noqa: E402

ORDER_SEED = 20261250
DATA_SEED = 20261251
BOOTSTRAP_SEED = 19050
BOOTSTRAP_RESAMPLES = 5000

# All S_k lengths consumed in Stages 1I-2, 1I-3B, 1I-3C, and 1I-4.
ALL_PRIOR_SK: frozenset[int] = frozenset(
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
        199,
        256,
        257,
        311,
        384,
        512,
        517,
        521,
        613,
        750,
        769,
        997,
        1024,
        1291,
        1483,
        1531,
        1601,
        1777,
        2048,
        2503,
        3001,
        3571,
        4096,
        4099,
        6143,
    }
)

INV_A_TUNE: tuple[dict[str, Any], ...] = (
    {
        "name": "ia_tune_1x1x1x4321_d128_nc",
        "b": 1,
        "h": 1,
        "sk": 4321,
        "d": 128,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "ia_tune_1x1x1x6551_d128_cv",
        "b": 1,
        "h": 1,
        "sk": 6551,
        "d": 128,
        "causal": True,
        "causal_offset": 6550,
    },
    {
        "name": "ia_tune_1x1x1x8191_d128_nc",
        "b": 1,
        "h": 1,
        "sk": 8191,
        "d": 128,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "ia_tune_1x1x1x10247_d64_cv",
        "b": 1,
        "h": 1,
        "sk": 10247,
        "d": 64,
        "causal": True,
        "causal_offset": 10246,
    },
)

INV_A_HOLDOUT: tuple[dict[str, Any], ...] = (
    {
        "name": "ia_ho_1x1x1x4999_d128_cv",
        "b": 1,
        "h": 1,
        "sk": 4999,
        "d": 128,
        "causal": True,
        "causal_offset": 4998,
    },
    {
        "name": "ia_ho_1x1x1x7177_d128_nc",
        "b": 1,
        "h": 1,
        "sk": 7177,
        "d": 128,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "ia_ho_1x1x1x9203_d128_cv_mid",
        "b": 1,
        "h": 1,
        "sk": 9203,
        "d": 128,
        "causal": True,
        "causal_offset": 7000,
    },
    {
        "name": "ia_ho_1x1x1x12289_d128_nc",
        "b": 1,
        "h": 1,
        "sk": 12289,
        "d": 128,
        "causal": False,
        "causal_offset": None,
    },
)

INV_B_TUNE: tuple[dict[str, Any], ...] = (
    {
        "name": "ib_tune_2x5x1x887_d32_nc",
        "b": 2,
        "h": 5,
        "sk": 887,
        "d": 32,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "ib_tune_3x4x1x1409_d32_cv",
        "b": 3,
        "h": 4,
        "sk": 1409,
        "d": 32,
        "causal": True,
        "causal_offset": 1408,
    },
    {
        "name": "ib_tune_1x7x1x2203_d32_nc",
        "b": 1,
        "h": 7,
        "sk": 2203,
        "d": 32,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "ib_tune_2x8x1x3119_d32_nc",
        "b": 2,
        "h": 8,
        "sk": 3119,
        "d": 32,
        "causal": False,
        "causal_offset": None,
    },
)

INV_B_HOLDOUT: tuple[dict[str, Any], ...] = (
    {
        "name": "ib_ho_1x9x1x1097_d32_cv",
        "b": 1,
        "h": 9,
        "sk": 1097,
        "d": 32,
        "causal": True,
        "causal_offset": 1096,
    },
    {
        "name": "ib_ho_2x7x1x1699_d32_nc",
        "b": 2,
        "h": 7,
        "sk": 1699,
        "d": 32,
        "causal": False,
        "causal_offset": None,
    },
    {
        "name": "ib_ho_1x12x1x2699_d32_cv_mid",
        "b": 1,
        "h": 12,
        "sk": 2699,
        "d": 32,
        "causal": True,
        "causal_offset": 1800,
    },
    {
        "name": "ib_ho_2x4x1x4051_d32_nc",
        "b": 2,
        "h": 4,
        "sk": 4051,
        "d": 32,
        "causal": False,
        "causal_offset": None,
    },
)

INV_A_SPLITS: tuple[int, ...] = (16, 32, 64, 128)


def _git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _verify_disjoint() -> dict[str, Any]:
    groups = {
        "inv_a_tune": INV_A_TUNE,
        "inv_a_holdout": INV_A_HOLDOUT,
        "inv_b_tune": INV_B_TUNE,
        "inv_b_holdout": INV_B_HOLDOUT,
    }
    seen_sk: set[int] = set()
    for gname, items in groups.items():
        for it in items:
            sk = it["sk"]
            assert sk not in ALL_PRIOR_SK, f"{gname} sk={sk} overlaps prior stage"
            assert sk not in seen_sk, f"{gname} sk={sk} duplicates another 1I-5 shape"
            seen_sk.add(sk)
    return {
        "prior_sk_excluded_count": len(ALL_PRIOR_SK),
        "new_sk_count": len(seen_sk),
        "overlap_count": 0,
        "verified_disjoint": True,
    }


def _emit_fp16_d32_subwarp_kernel(
    subwarp: int,
    num_warps: int,
    *,
    causal: bool = False,
    has_causal_offset: bool = False,
) -> tuple[str, str, str]:
    """Emit experimental FP16-in16 d=32 split-K kernel with vectorized sub-warp multi-key loads.

    subwarp=16 -> 2 keys/warp, 2 halfs/lane (uint32 = 4B/lane, 128B/warp coalesced).
    subwarp=8  -> 4 keys/warp, 4 halfs/lane (uint2 = 8B/lane, 256B/warp coalesced).
    subwarp=4  -> 8 keys/warp, 8 halfs/lane (uint4 = 16B/lane, 512B/warp coalesced).
    Every lane executes __shfl_xor_sync unconditionally inside a uniform j_base loop so
    partial tail iterations never diverge on Volta+ Independent Thread Scheduling.
    """
    assert subwarp in {4, 8, 16}
    g_per_warp = 32 // subwarp
    c_per_lane = 32 // subwarp
    total_slots = num_warps * g_per_warp
    off_param = ", int causal_offset" if has_causal_offset else ""
    c_tag = "causal" if causal else "full"
    o_tag = "_off" if has_causal_offset else ""
    pname = f"exp_1i5_fp16_d32_sw{subwarp}_w{num_warps}_{c_tag}{o_tag}"
    mname = f"exp_1i5_merge_fp16_d32_sw{subwarp}_w{num_warps}"

    if causal and has_causal_offset:
        valid_k_expr = (
            "static_cast<int>(((static_cast<long long>(causal_offset) + 1LL) < "
            "static_cast<long long>(sk)) ? (static_cast<long long>(causal_offset) + 1LL) : "
            "static_cast<long long>(sk))"
        )
    elif causal:
        valid_k_expr = "(1 < sk) ? 1 : sk"
    else:
        valid_k_expr = "sk"

    align_mask = (c_per_lane * 2) - 1  # 4B -> 3, 8B -> 7, 16B -> 15
    if c_per_lane == 2:
        k_load_vec = """
        const unsigned int raw = *reinterpret_cast<const unsigned int*>(kp);
        dot = q_reg[0] * _e5_h2f(static_cast<unsigned short>(raw & 0xffffu))
            + q_reg[1] * _e5_h2f(static_cast<unsigned short>(raw >> 16));"""
        v_load_vec = """
          const unsigned int raw = *reinterpret_cast<const unsigned int*>(vp);
          o_g[0] = o_g[0] * alpha + p * _e5_h2f(static_cast<unsigned short>(raw & 0xffffu));
          o_g[1] = o_g[1] * alpha + p * _e5_h2f(static_cast<unsigned short>(raw >> 16));"""
    elif c_per_lane == 4:
        k_load_vec = """
        const uint2 raw = *reinterpret_cast<const uint2*>(kp);
        dot = q_reg[0] * _e5_h2f(static_cast<unsigned short>(raw.x & 0xffffu))
            + q_reg[1] * _e5_h2f(static_cast<unsigned short>(raw.x >> 16))
            + q_reg[2] * _e5_h2f(static_cast<unsigned short>(raw.y & 0xffffu))
            + q_reg[3] * _e5_h2f(static_cast<unsigned short>(raw.y >> 16));"""
        v_load_vec = """
          const uint2 raw = *reinterpret_cast<const uint2*>(vp);
          o_g[0] = o_g[0] * alpha + p * _e5_h2f(static_cast<unsigned short>(raw.x & 0xffffu));
          o_g[1] = o_g[1] * alpha + p * _e5_h2f(static_cast<unsigned short>(raw.x >> 16));
          o_g[2] = o_g[2] * alpha + p * _e5_h2f(static_cast<unsigned short>(raw.y & 0xffffu));
          o_g[3] = o_g[3] * alpha + p * _e5_h2f(static_cast<unsigned short>(raw.y >> 16));"""
    else:  # c_per_lane == 8
        k_load_vec = """
        const uint4 raw = *reinterpret_cast<const uint4*>(kp);
        dot = q_reg[0] * _e5_h2f(static_cast<unsigned short>(raw.x & 0xffffu))
            + q_reg[1] * _e5_h2f(static_cast<unsigned short>(raw.x >> 16))
            + q_reg[2] * _e5_h2f(static_cast<unsigned short>(raw.y & 0xffffu))
            + q_reg[3] * _e5_h2f(static_cast<unsigned short>(raw.y >> 16))
            + q_reg[4] * _e5_h2f(static_cast<unsigned short>(raw.z & 0xffffu))
            + q_reg[5] * _e5_h2f(static_cast<unsigned short>(raw.z >> 16))
            + q_reg[6] * _e5_h2f(static_cast<unsigned short>(raw.w & 0xffffu))
            + q_reg[7] * _e5_h2f(static_cast<unsigned short>(raw.w >> 16));"""
        v_load_vec = """
          const uint4 raw = *reinterpret_cast<const uint4*>(vp);
          o_g[0] = o_g[0] * alpha + p * _e5_h2f(static_cast<unsigned short>(raw.x & 0xffffu));
          o_g[1] = o_g[1] * alpha + p * _e5_h2f(static_cast<unsigned short>(raw.x >> 16));
          o_g[2] = o_g[2] * alpha + p * _e5_h2f(static_cast<unsigned short>(raw.y & 0xffffu));
          o_g[3] = o_g[3] * alpha + p * _e5_h2f(static_cast<unsigned short>(raw.y >> 16));
          o_g[4] = o_g[4] * alpha + p * _e5_h2f(static_cast<unsigned short>(raw.z & 0xffffu));
          o_g[5] = o_g[5] * alpha + p * _e5_h2f(static_cast<unsigned short>(raw.z >> 16));
          o_g[6] = o_g[6] * alpha + p * _e5_h2f(static_cast<unsigned short>(raw.w & 0xffffu));
          o_g[7] = o_g[7] * alpha + p * _e5_h2f(static_cast<unsigned short>(raw.w >> 16));"""

    shfl_steps = "\n".join(
        f"    dot += __shfl_xor_sync(0xffffffffu, dot, {off});"
        for off in [subwarp >> k for k in range(1, 6) if (subwarp >> k) > 0]
    )

    src = f"""
__device__ __forceinline__ float _e5_h2f(unsigned short h) {{
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  return f;
}}
__device__ __forceinline__ unsigned short _e5_f2h(float f) {{
  unsigned short h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
  return h;
}}

extern "C" __global__ void {pname}(
    const unsigned short* Q, const unsigned short* K, const unsigned short* V, unsigned short* O,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int bh, int sk, int scale_bits, int num_splits{off_param}) {{
  const int split_idx = blockIdx.x;
  const int bh_idx = blockIdx.y;
  if (bh_idx >= bh || split_idx >= num_splits) return;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane / {subwarp};
  const int sub_lane = lane & {subwarp - 1};
  const int d_base = sub_lane * {c_per_lane};
  const int slot = warp_id * {g_per_warp} + group_id;
  const float scale = __int_as_float(scale_bits);
  const int valid_k = {valid_k_expr};

  if (valid_k <= 0) {{
    if (warp_id == 0) {{
      if (num_splits == 1) {{
        O[static_cast<size_t>(bh_idx) * 32 + lane] = 0u;
      }} else {{
        const int p_idx = bh_idx * num_splits + split_idx;
        if (lane == 0) {{
          partial_m[p_idx] = __int_as_float(0xff800000);
          partial_l[p_idx] = 0.0f;
        }}
        partial_o[static_cast<size_t>(p_idx) * 32 + lane] = 0.0f;
      }}
    }}
    return;
  }}

  const int chunk = (valid_k + num_splits - 1) / num_splits;
  const int k_begin = split_idx * chunk;
  int k_end = k_begin + chunk;
  if (k_end > valid_k) k_end = valid_k;

  if (k_begin >= k_end) {{
    if (num_splits > 1 && warp_id == 0) {{
      const int p_idx = bh_idx * num_splits + split_idx;
      if (lane == 0) {{
        partial_m[p_idx] = __int_as_float(0xff800000);
        partial_l[p_idx] = 0.0f;
      }}
      partial_o[static_cast<size_t>(p_idx) * 32 + lane] = 0.0f;
    }}
    return;
  }}

  const size_t kv_off = static_cast<size_t>(bh_idx) * static_cast<size_t>(sk) * 32;
  const unsigned short* Qp = Q + static_cast<size_t>(bh_idx) * 32;
  float q_reg[{c_per_lane}];
  #pragma unroll
  for (int c = 0; c < {c_per_lane}; ++c) q_reg[c] = _e5_h2f(Qp[d_base + c]);

  const bool k_vec = ((reinterpret_cast<unsigned long long>(K + kv_off) & {align_mask}ULL) == 0ULL);
  const bool v_vec = ((reinterpret_cast<unsigned long long>(V + kv_off) & {align_mask}ULL) == 0ULL);

  float m_g = __int_as_float(0xff800000);
  float l_g = 0.0f;
  float o_g[{c_per_lane}];
  #pragma unroll
  for (int c = 0; c < {c_per_lane}; ++c) o_g[c] = 0.0f;

  // Uniform j_base loop: every lane participates in __shfl_xor_sync unconditionally.
  for (int j_base = k_begin + warp_id * {g_per_warp}; j_base < k_end; j_base += {num_warps * g_per_warp}) {{
    const int j = j_base + group_id;
    const bool active = (j < k_end);
    float dot = 0.0f;
    if (active) {{
      const unsigned short* kp = K + kv_off + static_cast<size_t>(j) * 32 + d_base;
      if (k_vec) {{
{k_load_vec}
      }} else {{
        #pragma unroll
        for (int c = 0; c < {c_per_lane}; ++c) dot += q_reg[c] * _e5_h2f(kp[c]);
      }}
    }}
{shfl_steps}
    if (active) {{
      const float s = dot * scale;
      const float m_new = fmaxf(m_g, s);
      const float alpha = (l_g > 0.0f) ? expf(m_g - m_new) : 0.0f;
      const float p = expf(s - m_new);
      l_g = l_g * alpha + p;
      m_g = m_new;
      const unsigned short* vp = V + kv_off + static_cast<size_t>(j) * 32 + d_base;
      if (v_vec) {{
{v_load_vec}
      }} else {{
        #pragma unroll
        for (int c = 0; c < {c_per_lane}; ++c) o_g[c] = o_g[c] * alpha + p * _e5_h2f(vp[c]);
      }}
    }}
  }}

  __shared__ float s_m[{total_slots}];
  __shared__ float s_l[{total_slots}];
  __shared__ float s_o[{total_slots}][32];
  if (sub_lane == 0) {{
    s_m[slot] = m_g;
    s_l[slot] = l_g;
  }}
  #pragma unroll
  for (int c = 0; c < {c_per_lane}; ++c) s_o[slot][d_base + c] = o_g[c];
  __syncthreads();

  if (warp_id == 0) {{
    float g_m = __int_as_float(0xff800000);
    bool any_nan = false;
    #pragma unroll
    for (int w = 0; w < {total_slots}; ++w) {{
      if (isnan(s_l[w]) || isnan(s_m[w])) {{
        any_nan = true;
      }} else if (s_l[w] > 0.0f) {{
        g_m = fmaxf(g_m, s_m[w]);
      }}
    }}
    float g_l = 0.0f;
    float alphas[{total_slots}];
    #pragma unroll
    for (int w = 0; w < {total_slots}; ++w) {{
      const float a = (!any_nan && s_l[w] > 0.0f && isfinite(g_m)) ? expf(s_m[w] - g_m) : 0.0f;
      alphas[w] = a;
      g_l += a * s_l[w];
    }}
    if (any_nan) {{
      g_m = __int_as_float(0x7fc00000);
      g_l = __int_as_float(0x7fc00000);
    }}
    float acc = 0.0f;
    #pragma unroll
    for (int w = 0; w < {total_slots}; ++w) acc += alphas[w] * s_o[w][lane];
    if (num_splits == 1) {{
      const float inv_l = any_nan ? __int_as_float(0x7fc00000) : ((g_l > 0.0f) ? (1.0f / g_l) : 0.0f);
      O[static_cast<size_t>(bh_idx) * 32 + lane] = _e5_f2h(acc * inv_l);
    }} else {{
      const int p_idx = bh_idx * num_splits + split_idx;
      if (lane == 0) {{
        partial_m[p_idx] = g_m;
        partial_l[p_idx] = g_l;
      }}
      partial_o[static_cast<size_t>(p_idx) * 32 + lane] = acc;
    }}
  }}
}}

extern "C" __global__ void {mname}(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    unsigned short* O,
    int bh, int num_splits) {{
  const int bh_idx = blockIdx.x;
  if (bh_idx >= bh) return;
  const int tid = threadIdx.x;
  if (tid >= 32) return;
  const int base_p = bh_idx * num_splits;
  float g_m = __int_as_float(0xff800000);
  bool any_nan = false;
  for (int p = 0; p < num_splits; ++p) {{
    const float mp = partial_m[base_p + p];
    const float lp = partial_l[base_p + p];
    if (isnan(mp) || isnan(lp)) any_nan = true;
    else if (lp > 0.0f) g_m = fmaxf(g_m, mp);
  }}
  float g_l = 0.0f;
  float acc = 0.0f;
  if (!any_nan && isfinite(g_m)) {{
    for (int p = 0; p < num_splits; ++p) {{
      const float lp = partial_l[base_p + p];
      if (lp > 0.0f) {{
        const float a = expf(partial_m[base_p + p] - g_m);
        g_l += a * lp;
        acc += a * partial_o[static_cast<size_t>(base_p + p) * 32 + tid];
      }}
    }}
  }}
  const float out_val = any_nan ? __int_as_float(0x7fc00000) : ((g_l > 0.0f) ? (acc / g_l) : 0.0f);
  O[static_cast<size_t>(bh_idx) * 32 + tid] = _e5_f2h(out_val);
}}
"""
    return src, pname, mname


def _phase_manifest() -> None:
    disjoint = _verify_disjoint()
    manifest = {
        "schema_version": 1,
        "stage": "1I-5",
        "track": "experimental_single_head_and_fp16_d32_vectorization",
        "baseline_commit": _git_output("rev-parse", "HEAD"),
        "production_modified": False,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seeds": {
            "order_seed": ORDER_SEED,
            "data_seed": DATA_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        },
        "disjointness_proof": disjoint,
        "inv_a_splits_tested": list(INV_A_SPLITS),
        "inv_a_tune": list(INV_A_TUNE),
        "inv_a_holdout": list(INV_A_HOLDOUT),
        "inv_b_tune": list(INV_B_TUNE),
        "inv_b_holdout": list(INV_B_HOLDOUT),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {MANIFEST_PATH} ({disjoint['new_sk_count']} disjoint new S_k shapes)")


def _run_inv_a_case(
    cp: Any,
    cublas: Any,
    sm_f32: Any,
    sm_f16: Any,
    rng_order: random.Random,
    mod_cache: dict[tuple[int, bool, bool, bool], tuple[Any, Any]],
    blocks: int,
    k_reps: int,
    split_group: str,
    fp16_io: bool,
    spec: dict[str, Any],
) -> dict[str, Any]:
    from deepcore import DType, GraphBuilder
    from deepcore.backends.cuda import CudaBackend
    from deepcore.backends.cuda_codegen import emit_attention_decode_splitk_source
    from deepcore.memory import plan_splitk_decode_workspace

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
    scale_bits = struct.unpack("<i", struct.pack("<f", 1.0 / math.sqrt(d)))[0]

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
    od = cp.empty((b, h, 1, d), dtype=cp_dt)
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
    be_base = CudaBackend(g)  # bh=1 d=128 stays on Stage 1F/1G fallback
    bufs_base = be_base.allocate_buffers()

    key = (d, fp16_io, causal, has_off)
    if key not in mod_cache:
        src, pname, mname = emit_attention_decode_splitk_source(
            d, fp16_io=fp16_io, num_warps=4, causal=causal, has_causal_offset=has_off
        )
        mod = cp.RawModule(code=src, options=("--std=c++11",))
        mod_cache[key] = (mod.get_function(pname), mod.get_function(mname))
    fn_p, fn_m = mod_cache[key]

    max_ws = plan_splitk_decode_workspace("ia", bh, max(INV_A_SPLITS), d)
    ws_buf = cp.empty(max_ws.aligned_bytes, dtype=cp.uint8)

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

    graphs_tot: dict[int, tuple[Any, Any]] = {}
    graphs_part: dict[int, tuple[Any, Any]] = {}
    graphs_mrg: dict[int, tuple[Any, Any]] = {}
    ws_meta: dict[int, dict[str, int]] = {}
    corr_ok: dict[int, bool] = {}

    for sp in INV_A_SPLITS:
        ws = plan_splitk_decode_workspace("ia", bh, sp, d)
        ws_meta[sp] = {"raw_bytes": ws.raw_bytes, "aligned_bytes": ws.aligned_bytes}
        pm_e = bh * sp
        po_e = pm_e * d
        po = ws_buf[ws.offset_po_bytes : ws.offset_po_bytes + po_e * 4].view(cp.float32)
        pm = ws_buf[ws.offset_pm_bytes : ws.offset_pm_bytes + pm_e * 4].view(cp.float32)
        pl = ws_buf[ws.offset_pl_bytes : ws.offset_pl_bytes + pm_e * 4].view(cp.float32)

        def make_f(_sp=sp, _po=po, _pm=pm, _pl=pl):
            def _p():
                args_p: tuple[Any, ...] = (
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
                )
                if has_off:
                    args_p = (*args_p, np.int32(off))
                fn_p((_sp, bh), (128,), args_p)

            def _m():
                fn_m((bh,), (d,), (_po, _pm, _pl, od, np.int32(bh), np.int32(_sp)))

            def _t():
                _p()
                _m()

            return _p, _m, _t

        fp_, fm_, ft_ = make_f()
        ft_()
        cp.cuda.get_current_stream().synchronize()
        got = cp.asnumpy(od)
        assert np.allclose(got.astype(np.float32), ref.astype(np.float32), rtol=tol, atol=tol), (
            f"IA fail {spec['name']} s={sp}"
        )
        corr_ok[sp] = True
        graphs_tot[sp] = at._capture_cg(cp, ft_, k_reps)
        graphs_part[sp] = at._capture_cg(cp, fp_, k_reps)
        graphs_mrg[sp] = at._capture_cg(cp, fm_, k_reps)

    st_b, gr_b = at._capture_cg(cp, run_base, k_reps)
    st_m, gr_m = at._capture_cg(cp, run_mat, k_reps, on_stream=lambda st: cublas.set_stream(st.ptr))

    for _ in range(3):
        at._time_cg_replay_us(cp, st_b, gr_b)
        at._time_cg_replay_us(cp, st_m, gr_m)
        for sp in INV_A_SPLITS:
            at._time_cg_replay_us(cp, *graphs_tot[sp])
            at._time_cg_replay_us(cp, *graphs_part[sp])
            at._time_cg_replay_us(cp, *graphs_mrg[sp])

    raw_b: list[float] = []
    raw_m: list[float] = []
    raw_t: dict[int, list[float]] = {sp: [] for sp in INV_A_SPLITS}
    raw_p: dict[int, list[float]] = {sp: [] for sp in INV_A_SPLITS}
    raw_mg: dict[int, list[float]] = {sp: [] for sp in INV_A_SPLITS}
    slots = [("base", 0), ("mat", 0)]
    for sp in INV_A_SPLITS:
        slots.extend([("tot", sp), ("part", sp), ("mrg", sp)])
    for _ in range(blocks):
        rng_order.shuffle(slots)
        for kind, sp in slots:
            if kind == "base":
                raw_b.append(at._time_cg_replay_us(cp, st_b, gr_b))
            elif kind == "mat":
                raw_m.append(at._time_cg_replay_us(cp, st_m, gr_m))
            elif kind == "tot":
                raw_t[sp].append(at._time_cg_replay_us(cp, *graphs_tot[sp]))
            elif kind == "part":
                raw_p[sp].append(at._time_cg_replay_us(cp, *graphs_part[sp]))
            else:
                raw_mg[sp].append(at._time_cg_replay_us(cp, *graphs_mrg[sp]))

    norm_b = [x / k_reps for x in raw_b]
    norm_m = [x / k_reps for x in raw_m]
    sp_out: dict[str, Any] = {}
    summary = []
    for sp in INV_A_SPLITS:
        nt = [x / k_reps for x in raw_t[sp]]
        np_ = [x / k_reps for x in raw_p[sp]]
        nm = [x / k_reps for x in raw_mg[sp]]
        bs_mat = at._bootstrap_paired(
            nt, norm_m, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
        )
        bs_base = at._bootstrap_paired(
            nt, norm_b, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
        )
        ci_lo, ci_hi = bs_mat["delta_ci95_us"]
        tag = "W" if ci_hi < 0 else ("L" if ci_lo > 0 else "T")
        chunk = (valid_k + sp - 1) // sp
        empty = sum(1 for i in range(sp) if i * chunk >= valid_k)
        sp_out[str(sp)] = {
            "num_splits": sp,
            "cta_count": bh * sp,
            "empty_splits": empty,
            "workspace_raw_bytes": ws_meta[sp]["raw_bytes"],
            "workspace_aligned_bytes": ws_meta[sp]["aligned_bytes"],
            "cg_total_median_us": bs_mat["candidate_median_us"],
            "cg_part_median_us": float(np.median(np_)),
            "cg_merge_median_us": float(np.median(nm)),
            "paired_vs_cublas": bs_mat,
            "paired_vs_baseline": bs_base,
            "raw_replay_us": {"total": raw_t[sp], "part": raw_p[sp], "merge": raw_mg[sp]},
        }
        summary.append(
            f"s{sp}={bs_mat['candidate_median_us']:.1f}({bs_mat['speedup_baseline_over_cand']:.2f}x{tag},p{float(np.median(np_)):.1f}+m{float(np.median(nm)):.1f})"
        )
    print(
        f"[IA:{split_group:7s}:{fam}] {spec['name']:28s} base={np.median(norm_b):6.1f} cublas={np.median(norm_m):5.1f} | "
        + " ".join(summary),
        flush=True,
    )
    row = {
        "group": split_group,
        "family": fam,
        **spec,
        "valid_k": valid_k,
        "cublas_median_us": float(np.median(norm_m)),
        "baseline_median_us": float(np.median(norm_b)),
        "splits": sp_out,
    }
    cp.get_default_memory_pool().free_all_blocks()
    return row


def _phase_inv_a(blocks: int) -> None:
    import cupy as cp

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    sm_mod = cp.RawModule(code=_MAT_SOFTMAX_LIMIT_SRC, options=("--std=c++11",))
    sm_f32 = sm_mod.get_function("deepcore_mat_scale_softmax_limit_fp32")
    sm_f16 = sm_mod.get_function("deepcore_mat_scale_softmax_limit_fp16")
    cublas = at._CublasBatched()
    rng_order = random.Random(ORDER_SEED)
    mod_cache: dict[tuple[int, bool, bool, bool], tuple[Any, Any]] = {}
    k_reps = 20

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
                    _run_inv_a_case(
                        cp,
                        cublas,
                        sm_f32,
                        sm_f16,
                        rng_order,
                        mod_cache,
                        blocks,
                        k_reps,
                        split_group,
                        fp16_io,
                        spec,
                    )
                )
    tel_end = at._telemetry()
    cublas.close()
    RES_A_PATH.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage": "1I-5-A",
                "paired_blocks": blocks,
                "k_reps": k_reps,
                "telemetry_start": tel_start,
                "telemetry_end": tel_end,
                "results": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {RES_A_PATH} ({len(rows)} rows)", flush=True)


def _run_inv_b_case(
    cp: Any,
    cublas: Any,
    sm_f16: Any,
    rng_order: random.Random,
    prof: Any,
    variants: Any,
    get_fns: Any,
    scale_bits_32: int,
    blocks: int,
    k_reps: int,
    split_group: str,
    spec: dict[str, Any],
) -> dict[str, Any]:
    from deepcore import DType, GraphBuilder
    from deepcore.backends.attention_registry import select_decode_splitk_plan
    from deepcore.backends.cuda import CudaBackend
    from deepcore.memory import plan_splitk_decode_workspace

    b, h, sk, d = spec["b"], spec["h"], spec["sk"], spec["d"]
    causal, off = spec["causal"], spec["causal_offset"]
    has_off = off is not None
    bh = b * h
    valid_k = min(sk, off + 1) if (causal and has_off) else sk
    scale_f32 = np.float32(1.0 / math.sqrt(d))
    plan = select_decode_splitk_plan(
        bh,
        sk,
        d,
        precision="fp16",
        io_dtype="float16",
        causal=causal,
        causal_offset=off,
        device_profile=prof,
    )
    sp = plan.num_splits
    ws = plan_splitk_decode_workspace("ib", bh, sp, d)

    rng = np.random.default_rng(DATA_SEED + 5000 + sk + bh)
    qh = rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np.float16)
    kh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np.float16)
    vh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np.float16)
    qd, kd, vd = cp.asarray(qh), cp.asarray(kh), cp.asarray(vh)
    od = cp.empty((b, h, 1, d), dtype=cp.float16)
    scores = cp.empty((b, h, 1, sk), dtype=cp.float16)
    probs = cp.empty((b, h, 1, sk), dtype=cp.float16)
    mat_out = cp.empty((b, h, 1, d), dtype=cp.float16)
    po = cp.empty((bh, sp, d), dtype=cp.float32)
    pm = cp.empty((bh, sp), dtype=cp.float32)
    pl = cp.empty((bh, sp), dtype=cp.float32)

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
    be_base = CudaBackend(g)  # fp16 d=32 remains on Stage 1G baseline
    bufs_base = be_base.allocate_buffers()

    def run_base() -> None:
        be_base.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_base, copy_outputs=False)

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

    graphs_v: dict[str, tuple[Any, Any]] = {}
    attrs_v: dict[str, dict[str, int]] = {}
    for label, kind, sw, nw in variants:
        fn_p, fn_m = get_fns(label, kind, sw, nw, causal, has_off)
        attrs_v[label] = {
            "regs": int(fn_p.attributes["num_regs"]),
            "smem": int(fn_p.attributes["shared_size_bytes"]),
            "nvrtc_local": int(fn_p.attributes["local_size_bytes"]),
        }

        def make_run(_fp=fn_p, _fm=fn_m, _nw=nw):
            def _r():
                ap: tuple[Any, ...] = (
                    qd,
                    kd,
                    vd,
                    od,
                    po,
                    pm,
                    pl,
                    np.int32(bh),
                    np.int32(sk),
                    np.int32(scale_bits_32),
                    np.int32(sp),
                )
                if has_off:
                    ap = (*ap, np.int32(off))
                _fp((sp, bh), (_nw * 32,), ap)
                _fm((bh,), (32,), (po, pm, pl, od, np.int32(bh), np.int32(sp)))

            return _r

        graphs_v[label] = at._capture_cg(cp, make_run(), k_reps)

    st_b, gr_b = at._capture_cg(cp, run_base, k_reps)
    st_m, gr_m = at._capture_cg(cp, run_mat, k_reps, on_stream=lambda st: cublas.set_stream(st.ptr))

    for _ in range(3):
        at._time_cg_replay_us(cp, st_b, gr_b)
        at._time_cg_replay_us(cp, st_m, gr_m)
        for lbl in graphs_v:
            at._time_cg_replay_us(cp, *graphs_v[lbl])

    raw_b: list[float] = []
    raw_m: list[float] = []
    raw_v: dict[str, list[float]] = {lbl: [] for lbl in graphs_v}
    slots = ["base", "mat", *graphs_v.keys()]
    for _ in range(blocks):
        rng_order.shuffle(slots)
        for s in slots:
            if s == "base":
                raw_b.append(at._time_cg_replay_us(cp, st_b, gr_b))
            elif s == "mat":
                raw_m.append(at._time_cg_replay_us(cp, st_m, gr_m))
            else:
                raw_v[s].append(at._time_cg_replay_us(cp, *graphs_v[s]))

    norm_b = [x / k_reps for x in raw_b]
    norm_m = [x / k_reps for x in raw_m]
    v_out: dict[str, Any] = {}
    parts = []
    for label, _kind, _sw, _nw in variants:
        nv = [x / k_reps for x in raw_v[label]]
        bs_m = at._bootstrap_paired(
            nv, norm_m, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
        )
        bs_b = at._bootstrap_paired(
            nv, norm_b, n_resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED
        )
        ci_lo, ci_hi = bs_m["delta_ci95_us"]
        tag = "W" if ci_hi < 0 else ("L" if ci_lo > 0 else "T")
        v_out[label] = {
            "attrs": attrs_v[label],
            "cg_total_median_us": bs_m["candidate_median_us"],
            "paired_vs_cublas": bs_m,
            "paired_vs_baseline": bs_b,
            "raw_replay_us": raw_v[label],
        }
        parts.append(
            f"{label}={bs_m['candidate_median_us']:.1f}({bs_m['speedup_baseline_over_cand']:.2f}x{tag})"
        )
    print(
        f"[IB:{split_group:7s}] {spec['name']:28s} s={sp:2d} base={np.median(norm_b):5.1f} "
        f"cublas={np.median(norm_m):5.1f} | " + " ".join(parts),
        flush=True,
    )
    row = {
        "group": split_group,
        **spec,
        "valid_k": valid_k,
        "num_splits": sp,
        "workspace_aligned_bytes": ws.aligned_bytes,
        "baseline_median_us": float(np.median(norm_b)),
        "cublas_median_us": float(np.median(norm_m)),
        "variants": v_out,
    }
    cp.get_default_memory_pool().free_all_blocks()
    return row


def _phase_inv_b(blocks: int) -> None:
    import cupy as cp

    from deepcore.backends.attention_registry import DeviceProfile
    from deepcore.backends.cuda_codegen import emit_attention_decode_splitk_source

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    prof = DeviceProfile.from_cupy_device()

    # Candidate variants: (label, kind, subwarp, num_warps)
    variants: tuple[tuple[str, str, int, int], ...] = (
        ("scalar_1k_w4", "baseline", 32, 4),
        ("scalar_1k_w8", "baseline", 32, 8),
        ("vec_h2_2k_sw16_w4", "subwarp", 16, 4),
        ("vec_h4_4k_sw8_w4", "subwarp", 8, 4),
        ("vec_h4_4k_sw8_w8", "subwarp", 8, 8),
        ("vec_h8_8k_sw4_w4", "subwarp", 4, 4),
    )

    mod_cache: dict[tuple[str, bool, bool], tuple[Any, Any]] = {}

    def get_fns(label: str, kind: str, sw: int, nw: int, causal: bool, has_off: bool):
        key = (label, causal, has_off)
        if key not in mod_cache:
            if kind == "baseline":
                src, pname, mname = emit_attention_decode_splitk_source(
                    32, fp16_io=True, num_warps=nw, causal=causal, has_causal_offset=has_off
                )
            else:
                src, pname, mname = _emit_fp16_d32_subwarp_kernel(
                    sw, nw, causal=causal, has_causal_offset=has_off
                )
            mod = cp.RawModule(code=src, options=("--std=c++11",))
            fn_p, fn_m = mod.get_function(pname), mod.get_function(mname)
            assert int(fn_p.attributes["local_size_bytes"]) == 0, (
                f"Spill in {label}: {fn_p.attributes['local_size_bytes']}"
            )
            assert int(fn_m.attributes["local_size_bytes"]) == 0, f"Merge spill in {label}"
            mod_cache[key] = (fn_p, fn_m)
        return mod_cache[key]

    # Exhaustive correctness verification for all sub-warp variants BEFORE timing.
    rng_c = np.random.default_rng(DATA_SEED + 777)
    corr_cases = [
        ("sk0", 1, 3, 0, False, None, 0, "norm"),
        ("sk1", 1, 3, 1, False, None, 0, "norm"),
        ("sk3", 1, 2, 3, False, None, 0, "norm"),
        ("sk5", 1, 2, 5, False, None, 0, "norm"),
        ("sk7", 1, 2, 7, False, None, 0, "norm"),
        ("sk17", 1, 3, 17, False, None, 0, "norm"),
        ("sk63", 1, 2, 63, False, None, 0, "norm"),
        ("sk509_nc", 1, 3, 509, False, None, 0, "norm"),
        ("causal_none", 1, 3, 127, True, None, 0, "norm"),
        ("causal_zero", 1, 3, 127, True, 0, 0, "norm"),
        ("causal_mid", 1, 3, 127, True, 73, 0, "norm"),
        ("misalign_a1", 1, 2, 127, True, 126, 1, "norm"),
        ("misalign_a3", 1, 2, 127, False, None, 3, "norm"),
        ("c65518", 1, 2, 31, False, None, 0, "c65518"),
        ("c65520_ovf", 1, 2, 31, False, None, 0, "c65520"),
    ]
    scale_bits_32 = struct.unpack("<i", struct.pack("<f", 1.0 / math.sqrt(32)))[0]
    corr_count = 0
    for label, kind, sw, nw in variants:
        if kind == "baseline":
            continue
        for cname, b, h, sk, causal, off, align, dkind in corr_cases:
            has_off = off is not None
            fn_p, fn_m = get_fns(label, kind, sw, nw, causal, has_off)
            if dkind == "c65518":
                qh = np.full((b, h, 1, 32), 65518.0, np.float16)
                kh = np.full((b, h, sk, 32), 65518.0, np.float16)
                vh = np.full((b, h, sk, 32), 65518.0, np.float16)
            elif dkind == "c65520":
                qh = np.full((b, h, 1, 32), 65520.0, np.float16)
                kh = np.full((b, h, sk, 32), 65520.0, np.float16)
                vh = np.full((b, h, sk, 32), 65520.0, np.float16)
            else:
                qh = rng_c.normal(0.0, 0.5, (b, h, 1, 32)).astype(np.float16)
                kh = rng_c.normal(0.0, 0.5, (b, h, sk, 32)).astype(np.float16)
                vh = rng_c.normal(0.0, 0.5, (b, h, sk, 32)).astype(np.float16)
            ref = _ref_attention_fp64(
                qh.astype(np.float32),
                kh.astype(np.float32),
                vh.astype(np.float32),
                causal=causal,
                causal_offset=off,
            )
            if align > 0 and sk > 0:
                kr = cp.empty(kh.size + align, dtype=cp.float16)
                vr = cp.empty(vh.size + align, dtype=cp.float16)
                kd = kr[align:].reshape(kh.shape)
                kd[...] = cp.asarray(kh)
                vd = vr[align:].reshape(vh.shape)
                vd[...] = cp.asarray(vh)
                qd = cp.asarray(qh)
            else:
                qd, kd, vd = cp.asarray(qh), cp.asarray(kh), cp.asarray(vh)
            od = cp.empty((b, h, 1, 32), dtype=cp.float16)
            bh = b * h
            for sp in (1, 2, 4, 8, 16):
                if sp == 1:
                    po = pm = pl = np.uint64(0)
                else:
                    po = cp.empty((bh, sp, 32), dtype=cp.float32)
                    pm = cp.empty((bh, sp), dtype=cp.float32)
                    pl = cp.empty((bh, sp), dtype=cp.float32)
                args_p: tuple[Any, ...] = (
                    qd,
                    kd,
                    vd,
                    od,
                    po,
                    pm,
                    pl,
                    np.int32(bh),
                    np.int32(sk),
                    np.int32(scale_bits_32),
                    np.int32(sp),
                )
                if has_off:
                    args_p = (*args_p, np.int32(off))
                fn_p((sp, bh), (nw * 32,), args_p)
                if sp > 1:
                    fn_m((bh,), (32,), (po, pm, pl, od, np.int32(bh), np.int32(sp)))
                got = cp.asnumpy(od)
                if dkind == "c65520":
                    assert not np.all(np.isfinite(got)), f"Overflow lost in {label} {cname} s={sp}"
                else:
                    assert np.all(np.isfinite(got)), f"Non-finite in {label} {cname} s={sp}"
                    np.testing.assert_allclose(
                        got.astype(np.float32),
                        ref.astype(np.float32),
                        rtol=3e-3,
                        atol=3e-3,
                        err_msg=f"{label} {cname} s={sp}",
                    )
                corr_count += 1
    print(f"[IB] correctness PASSED: {corr_count}/{corr_count} sub-warp variant checks", flush=True)

    sm_mod = cp.RawModule(code=_MAT_SOFTMAX_LIMIT_SRC, options=("--std=c++11",))
    sm_f16 = sm_mod.get_function("deepcore_mat_scale_softmax_limit_fp16")
    cublas = at._CublasBatched()
    rng_order = random.Random(ORDER_SEED + 100)
    k_reps = 20

    at._spin_boost(cp, 600)
    tel_start = at._telemetry()
    rows: list[dict[str, Any]] = []
    for split_group, specs in [
        ("tune", manifest["inv_b_tune"]),
        ("holdout", manifest["inv_b_holdout"]),
    ]:
        for spec in specs:
            rows.append(
                _run_inv_b_case(
                    cp,
                    cublas,
                    sm_f16,
                    rng_order,
                    prof,
                    variants,
                    get_fns,
                    scale_bits_32,
                    blocks,
                    k_reps,
                    split_group,
                    spec,
                )
            )
    tel_end = at._telemetry()
    cublas.close()
    RES_B_PATH.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "stage": "1I-5-B",
                "correctness_checks_passed": corr_count,
                "paired_blocks": blocks,
                "k_reps": k_reps,
                "telemetry_start": tel_start,
                "telemetry_end": tel_end,
                "results": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {RES_B_PATH} ({len(rows)} rows)", flush=True)


def _run_ncu_target(target: str) -> None:
    import cupy as cp

    from deepcore.backends.attention_registry import DeviceProfile, select_decode_splitk_plan
    from deepcore.backends.cuda_codegen import emit_attention_decode_splitk_source

    rng = np.random.default_rng(DATA_SEED)
    if target.startswith("ia_"):
        # ia_{fp32|fp16}_{splits}
        _, prec_tag, sp_str = target.split("_")
        fp16_io = prec_tag == "fp16"
        sp = int(sp_str)
        b, h, sk, d = 1, 1, 12289, 128
        np_dt = np.float16 if fp16_io else np.float32
        cp_dt = cp.float16 if fp16_io else cp.float32
        qd = cp.asarray(rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np_dt))
        kd = cp.asarray(rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt))
        vd = cp.asarray(rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt))
        od = cp.empty((b, h, 1, d), dtype=cp_dt)
        po = cp.empty((1, sp, d), dtype=cp.float32)
        pm = cp.empty((1, sp), dtype=cp.float32)
        pl = cp.empty((1, sp), dtype=cp.float32)
        sb = struct.unpack("<i", struct.pack("<f", 1.0 / math.sqrt(d)))[0]
        src, pname, mname = emit_attention_decode_splitk_source(d, fp16_io=fp16_io, num_warps=4)
        mod = cp.RawModule(code=src, options=("--std=c++11",))
        fn_p, fn_m = mod.get_function(pname), mod.get_function(mname)
        for _ in range(3):
            fn_p(
                (sp, 1),
                (128,),
                (qd, kd, vd, od, po, pm, pl, np.int32(1), np.int32(sk), np.int32(sb), np.int32(sp)),
            )
            fn_m((1,), (d,), (po, pm, pl, od, np.int32(1), np.int32(sp)))
        cp.cuda.get_current_stream().synchronize()
        cp.cuda.profiler.start()
        fn_p(
            (sp, 1),
            (128,),
            (qd, kd, vd, od, po, pm, pl, np.int32(1), np.int32(sk), np.int32(sb), np.int32(sp)),
        )
        fn_m((1,), (d,), (po, pm, pl, od, np.int32(1), np.int32(sp)))
        cp.cuda.profiler.stop()
        cp.cuda.get_current_stream().synchronize()
    elif target.startswith("ib_"):
        # ib_{scalar|sw16|sw8|sw4}_{w4|w8}
        _, mode, wtag = target.split("_")
        nw = int(wtag[1:])
        b, h, sk, d = 2, 4, 4051, 32
        bh = b * h
        prof = DeviceProfile.from_cupy_device()
        sp = select_decode_splitk_plan(
            bh, sk, d, precision="fp16", io_dtype="float16", device_profile=prof
        ).num_splits
        qd = cp.asarray(rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np.float16))
        kd = cp.asarray(rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np.float16))
        vd = cp.asarray(rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np.float16))
        od = cp.empty((b, h, 1, d), dtype=cp.float16)
        po = cp.empty((bh, sp, d), dtype=cp.float32)
        pm = cp.empty((bh, sp), dtype=cp.float32)
        pl = cp.empty((bh, sp), dtype=cp.float32)
        sb = struct.unpack("<i", struct.pack("<f", 1.0 / math.sqrt(d)))[0]
        if mode == "scalar":
            src, pname, mname = emit_attention_decode_splitk_source(32, fp16_io=True, num_warps=nw)
        else:
            src, pname, mname = _emit_fp16_d32_subwarp_kernel(int(mode[2:]), nw)
        mod = cp.RawModule(code=src, options=("--std=c++11",))
        fn_p, fn_m = mod.get_function(pname), mod.get_function(mname)
        for _ in range(3):
            fn_p(
                (sp, bh),
                (nw * 32,),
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
                    np.int32(sb),
                    np.int32(sp),
                ),
            )
            fn_m((bh,), (32,), (po, pm, pl, od, np.int32(bh), np.int32(sp)))
        cp.cuda.get_current_stream().synchronize()
        cp.cuda.profiler.start()
        fn_p(
            (sp, bh),
            (nw * 32,),
            (qd, kd, vd, od, po, pm, pl, np.int32(bh), np.int32(sk), np.int32(sb), np.int32(sp)),
        )
        fn_m((bh,), (32,), (po, pm, pl, od, np.int32(bh), np.int32(sp)))
        cp.cuda.profiler.stop()
        cp.cuda.get_current_stream().synchronize()
    else:
        raise ValueError(target)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1I-5 isolated experimental investigations")
    p.add_argument("--phase", choices=["manifest", "inv-a", "inv-b"], default="manifest")
    p.add_argument("--blocks", type=int, default=40)
    p.add_argument("--ncu-target", default="")
    args = p.parse_args()
    if args.ncu_target:
        _run_ncu_target(args.ncu_target)
    elif args.phase == "manifest":
        _phase_manifest()
    elif args.phase == "inv-a":
        _phase_inv_a(args.blocks)
    else:
        _phase_inv_b(args.blocks)


if __name__ == "__main__":
    main()
