"""Reproducible offline attention autotuning and experimental dynamic-SMEM benchmark harness.

Strictly offline — never mutates production dispatch thresholds or precision modes.
Generates disjoint tuning and holdout manifests before running any timing sweep,
enforces a precision-specific FP64 NumPy correctness gate plus Stage 1G numerical
stress diagnostics, measures CUDA Graph / CUDA-event / run_device / end-to-end host /
memory / dispatch overhead separately, and evaluates paired-block bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "benchmarks" / "results"
MANIFEST_SEED = 20261219
BOOTSTRAP_SEED = 19001
BOOTSTRAP_RESAMPLES = 5000

_MAT_SOFTMAX_SRC = r"""
extern "C" __global__ void deepcore_mat_scale_softmax_fp32(
    const float* scores, float* probs, int bh, int sq, int sk, float scale, int causal) {
  const int row = blockIdx.x;
  const int bh_idx = blockIdx.y;
  if (bh_idx >= bh || row >= sq) return;
  const int tid = threadIdx.x;
  const int base = (bh_idx * sq + row) * sk;
  const int limit = causal ? (((row + 1) < sk) ? (row + 1) : sk) : sk;
  float local_max = __int_as_float(0xff800000);
  for (int j = tid; j < limit; j += blockDim.x) {
    local_max = fmaxf(local_max, scores[base + j] * scale);
  }
  __shared__ float smem[32];
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  if ((tid & 31) == 0) smem[tid >> 5] = local_max;
  __syncthreads();
  float rmax = __int_as_float(0xff800000);
  if (tid < 32) {
    rmax = (tid < (blockDim.x >> 5)) ? smem[tid] : __int_as_float(0xff800000);
    for (int off = 16; off > 0; off >>= 1) {
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    }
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
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
  }
  if ((tid & 31) == 0) smem[tid >> 5] = local_sum;
  __syncthreads();
  float rsum = 0.0f;
  if (tid < 32) {
    rsum = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
    }
    if (tid == 0) smem[0] = rsum;
  }
  __syncthreads();
  const float inv = (smem[0] > 0.0f) ? (1.0f / smem[0]) : 0.0f;
  for (int j = tid; j < limit; j += blockDim.x) {
    probs[base + j] *= inv;
  }
}

__device__ __forceinline__ float _dc_h2f(unsigned short h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  return f;
}

__device__ __forceinline__ unsigned short _dc_f2h(float f) {
  unsigned short h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
  return h;
}

extern "C" __global__ void deepcore_mat_scale_softmax_fp16(
    const unsigned short* scores_h, unsigned short* probs_h,
    int bh, int sq, int sk, float scale, int causal) {
  const int row = blockIdx.x;
  const int bh_idx = blockIdx.y;
  if (bh_idx >= bh || row >= sq) return;
  const int tid = threadIdx.x;
  const int base = (bh_idx * sq + row) * sk;
  const int limit = causal ? (((row + 1) < sk) ? (row + 1) : sk) : sk;
  float local_max = __int_as_float(0xff800000);
  for (int j = tid; j < limit; j += blockDim.x) {
    local_max = fmaxf(local_max, _dc_h2f(scores_h[base + j]) * scale);
  }
  __shared__ float smem[32];
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  if ((tid & 31) == 0) smem[tid >> 5] = local_max;
  __syncthreads();
  float rmax = __int_as_float(0xff800000);
  if (tid < 32) {
    rmax = (tid < (blockDim.x >> 5)) ? smem[tid] : __int_as_float(0xff800000);
    for (int off = 16; off > 0; off >>= 1) {
      rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    }
    if (tid == 0) smem[0] = rmax;
  }
  __syncthreads();
  rmax = smem[0];
  float local_sum = 0.0f;
  for (int j = tid; j < limit; j += blockDim.x) {
    const float e = isfinite(rmax) ? expf(_dc_h2f(scores_h[base + j]) * scale - rmax) : 0.0f;
    probs_h[base + j] = _dc_f2h(e);
    local_sum += e;
  }
  for (int j = limit + tid; j < sk; j += blockDim.x) {
    probs_h[base + j] = 0u;
  }
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
  }
  if ((tid & 31) == 0) smem[tid >> 5] = local_sum;
  __syncthreads();
  float rsum = 0.0f;
  if (tid < 32) {
    rsum = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
    }
    if (tid == 0) smem[0] = rsum;
  }
  __syncthreads();
  const float inv = (smem[0] > 0.0f) ? (1.0f / smem[0]) : 0.0f;
  for (int j = tid; j < limit; j += blockDim.x) {
    probs_h[base + j] = _dc_f2h(_dc_h2f(probs_h[base + j]) * inv);
  }
}
"""


def _emit_exp_dyn_simt_d128(
    br: int = 64, bc: int = 64, num_warps: int = 8, *, causal: bool
) -> tuple[str, str, int, int]:
    """Emit experimental >48 KB dynamic-SMEM FP32 SIMT kernel (NOT production-enabled)."""
    d = 128
    rows_per_warp = br // num_warps
    d_per_lane = d // 32
    threads = num_warps * 32
    d_pad = d + 4
    k_cols = bc
    sq_floats = br * d_pad
    sk_floats = d * k_cols
    sv_floats = bc * d_pad
    kv_floats_max = max(sk_floats, sv_floats)
    dyn_bytes = (sq_floats + kv_floats_max) * 4
    q_f4_total = (br * d) // 4
    kv_f4_total = (bc * d) // 4
    kname = (
        f"deepcore_attn_dyn_d128_br{br}_bc{bc}_w{num_warps}_ovl_{'causal' if causal else 'full'}"
    )
    causal_limit = (
        f"  const int q_max_row = ((q_start + {br - 1}) < (sq - 1)) ? (q_start + {br - 1}) : (sq - 1);\n"
        f"  const int max_k_valid = (q_max_row >= 0) ? (((q_max_row + 1) < sk) ? (q_max_row + 1) : sk) : 0;\n"
        f"  const int num_k_tiles = (max_k_valid + {bc - 1}) / {bc};\n"
        if causal
        else f"  const int num_k_tiles = (sk + {bc - 1}) / {bc};\n"
    )
    src = f"""
__device__ __forceinline__ float _attn_warp_sum_all(float val) {{
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xffffffffu, val, off);
  return val;
}}
__device__ __forceinline__ float _attn_warp_max_all(float val) {{
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));
  return val;
}}
extern "C" __global__ void {kname}(
    const float* Q, const float* K, const float* V, float* O,
    int bh, int sq, int sk, int scale_bits) {{
  extern __shared__ __align__(16) float dyn_smem[];
  float (*sQ)[{d_pad}] = reinterpret_cast<float (*)[{d_pad}]>(dyn_smem);
  float* sKV_raw = dyn_smem + {sq_floats};
  float (*sK_T)[{k_cols}] = reinterpret_cast<float (*)[{k_cols}]>(sKV_raw);
  float (*sV)[{d_pad}] = reinterpret_cast<float (*)[{d_pad}]>(sKV_raw);
  const int bh_idx = blockIdx.y;
  const int q_start = blockIdx.x * {br};
  const int tid = threadIdx.x;
  if (bh_idx >= bh) return;
  const float scale = __int_as_float(scale_bits);
  const int q_base = bh_idx * sq * {d};
  if (sk <= 0) {{
    for (int idx = tid; idx < {br * d}; idx += {threads}) {{
      const int gq = q_start + (idx / {d});
      if (gq < sq) O[q_base + gq * {d} + (idx % {d})] = 0.0f;
    }}
    return;
  }}
  const int kv_base = bh_idx * sk * {d};
  const bool q_vec = (reinterpret_cast<unsigned long long>(Q + q_base) & 15ULL) == 0ULL;
  const bool k_vec = (reinterpret_cast<unsigned long long>(K + kv_base) & 15ULL) == 0ULL;
  const bool v_vec = (reinterpret_cast<unsigned long long>(V + kv_base) & 15ULL) == 0ULL;
  for (int idx4 = tid; idx4 < {q_f4_total}; idx4 += {threads}) {{
    const int qr = idx4 / {d // 4};
    const int qd4 = (idx4 % {d // 4}) * 4;
    const int gq = q_start + qr;
    float4 qv;
    if (gq < sq) {{
      const float* qp = &Q[q_base + gq * {d} + qd4];
      qv = q_vec ? *reinterpret_cast<const float4*>(qp) : make_float4(qp[0], qp[1], qp[2], qp[3]);
    }} else {{
      qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }}
    *reinterpret_cast<float4*>(&sQ[qr][qd4]) = qv;
  }}
  __syncthreads();
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int qr_base = warp_id * {rows_per_warp};
  float m_i[{rows_per_warp}];
  float l_i[{rows_per_warp}];
  float o_acc[{rows_per_warp}][{d_per_lane}];
  #pragma unroll
  for (int r = 0; r < {rows_per_warp}; ++r) {{
    m_i[r] = __int_as_float(0xff800000);
    l_i[r] = 0.0f;
    #pragma unroll
    for (int c = 0; c < {d_per_lane}; ++c) o_acc[r][c] = 0.0f;
  }}
{causal_limit}
  for (int kt = 0; kt < num_k_tiles; ++kt) {{
    const int k_start = kt * {bc};
    const int tile_k = ((sk - k_start) < {bc}) ? (sk - k_start) : {bc};
    for (int idx4 = tid; idx4 < {kv_f4_total}; idx4 += {threads}) {{
      const int kc = idx4 / {d // 4};
      const int kd4 = (idx4 % {d // 4}) * 4;
      const int gk = k_start + kc;
      float4 kv;
      if (gk < sk) {{
        const float* kp = &K[kv_base + gk * {d} + kd4];
        kv = k_vec ? *reinterpret_cast<const float4*>(kp) : make_float4(kp[0], kp[1], kp[2], kp[3]);
      }} else {{
        kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }}
      const int base_off = (kd4 >> 2) & ({bc} - 1);
      sK_T[kd4 + 0][kc ^ base_off] = kv.x;
      sK_T[kd4 + 1][kc ^ base_off] = kv.y;
      sK_T[kd4 + 2][kc ^ base_off] = kv.z;
      sK_T[kd4 + 3][kc ^ base_off] = kv.w;
    }}
    __syncthreads();
    float m_new_arr[{rows_per_warp}];
    float p_sum_arr[{rows_per_warp}];
    bool has_valid_arr[{rows_per_warp}];
    float p_arr[{rows_per_warp}][2];
    #pragma unroll
    for (int r = 0; r < {rows_per_warp}; ++r) {{
      const int gq = q_start + warp_id * {rows_per_warp} + r;
      float s0 = 0.0f, s1 = 0.0f;
      #pragma unroll 4
      for (int kk = 0; kk < {d}; ++kk) {{
        const int off = (kk >> 2) & ({bc} - 1);
        const float qv = sQ[qr_base + r][kk];
        s0 += qv * sK_T[kk][lane ^ off];
        s1 += qv * sK_T[kk][(lane + 32) ^ off];
      }}
      const bool v0 = (gq < sq) && (lane < tile_k) && ({"k_start + lane <= gq" if causal else "true"});
      const bool v1 = (gq < sq) && ((lane + 32) < tile_k) && ({"k_start + lane + 32 <= gq" if causal else "true"});
      const float sv0 = v0 ? (s0 * scale) : __int_as_float(0xff800000);
      const float sv1 = v1 ? (s1 * scale) : __int_as_float(0xff800000);
      const float any_v = _attn_warp_sum_all((v0 || v1) ? 1.0f : 0.0f);
      has_valid_arr[r] = any_v > 0.0f;
      const float bmax = _attn_warp_max_all(fmaxf(sv0, sv1));
      const float m_new = (gq < sq && any_v > 0.0f) ? fmaxf(m_i[r], bmax) : m_i[r];
      m_new_arr[r] = m_new;
      const float p0 = (gq < sq && any_v > 0.0f && v0 && isfinite(m_new) && (isfinite(sv0) || sv0 > 0.0f)) ? expf(sv0 - m_new) : ((gq < sq && any_v > 0.0f && v0 && sv0 == m_new) ? 1.0f : 0.0f);
      const float p1 = (gq < sq && any_v > 0.0f && v1 && isfinite(m_new) && (isfinite(sv1) || sv1 > 0.0f)) ? expf(sv1 - m_new) : ((gq < sq && any_v > 0.0f && v1 && sv1 == m_new) ? 1.0f : 0.0f);
      p_arr[r][0] = p0; p_arr[r][1] = p1;
      p_sum_arr[r] = _attn_warp_sum_all(p0 + p1);
    }}
    __syncthreads();
    for (int idx4 = tid; idx4 < {kv_f4_total}; idx4 += {threads}) {{
      const int vc = idx4 / {d // 4};
      const int vd4 = (idx4 % {d // 4}) * 4;
      const int gv = k_start + vc;
      float4 vv;
      if (gv < sk) {{
        const float* vp = &V[kv_base + gv * {d} + vd4];
        vv = v_vec ? *reinterpret_cast<const float4*>(vp) : make_float4(vp[0], vp[1], vp[2], vp[3]);
      }} else {{
        vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }}
      *reinterpret_cast<float4*>(&sV[vc][vd4]) = vv;
    }}
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < {rows_per_warp}; ++r) {{
      const int gq = q_start + warp_id * {rows_per_warp} + r;
      if (gq < sq && has_valid_arr[r]) {{
        const float m_new = m_new_arr[r];
        const float alpha = (l_i[r] > 0.0f && isfinite(m_i[r])) ? expf(m_i[r] - m_new) : 0.0f;
        if (alpha != 1.0f) {{
          #pragma unroll
          for (int c = 0; c < {d_per_lane}; ++c) o_acc[r][c] *= alpha;
        }}
        l_i[r] = l_i[r] * alpha + p_sum_arr[r];
        m_i[r] = m_new;
      }}
    }}
    for (int jc = 0; jc < tile_k; ++jc) {{
      float v_reg[{d_per_lane}];
      #pragma unroll
      for (int c = 0; c < {d_per_lane}; ++c) v_reg[c] = sV[jc][lane + c * 32];
      const int src_lane = jc & 31;
      const int p_slot = jc >> 5;
      #pragma unroll
      for (int r = 0; r < {rows_per_warp}; ++r) {{
        const float p_bc = __shfl_sync(0xffffffffu, p_arr[r][p_slot], src_lane);
        #pragma unroll
        for (int c = 0; c < {d_per_lane}; ++c) o_acc[r][c] += p_bc * v_reg[c];
      }}
    }}
    __syncthreads();
  }}
  #pragma unroll
  for (int r = 0; r < {rows_per_warp}; ++r) {{
    const int gq = q_start + warp_id * {rows_per_warp} + r;
    if (gq < sq) {{
      const float inv = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
      #pragma unroll
      for (int c = 0; c < {d_per_lane}; ++c) {{
        O[q_base + gq * {d} + lane + c * 32] = o_acc[r][c] * inv;
      }}
    }}
  }}
}}
"""
    return src, kname, threads, dyn_bytes


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _telemetry() -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,temperature.gpu,clocks.sm,clocks.mem,pstate,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
        return {
            "gpu_name": parts[0],
            "driver_version": parts[1],
            "temp_c": int(parts[2]),
            "sm_mhz": int(parts[3]),
            "mem_mhz": int(parts[4]),
            "pstate": parts[5],
            "util_gpu_pct": int(parts[6]),
            "power_w": float(parts[7]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def _build_manifests(seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    # Tuning workloads: cover short, medium, long, prime, rectangular, decode Sq=1, causal/non-causal, low/high B*H, misaligned
    tuning_shapes = [
        # (b, h, sq, sk, d, causal, align_elems, regime)
        (1, 4, 64, 64, 32, False, 0, "short_low_cta"),
        (2, 8, 256, 256, 32, False, 0, "medium"),
        (2, 8, 1024, 1024, 32, False, 0, "long"),
        (2, 8, 1, 512, 32, False, 0, "decode"),
        (1, 4, 128, 128, 64, False, 0, "short_low_cta"),
        (2, 8, 512, 512, 64, False, 0, "medium"),
        (2, 8, 512, 512, 64, True, 0, "medium_causal"),
        (2, 8, 1024, 1024, 64, False, 0, "long"),
        (2, 4, 128, 1024, 64, False, 0, "rectangular"),
        (2, 8, 1, 1024, 64, False, 0, "decode"),
        (1, 4, 64, 64, 128, False, 0, "short_low_cta"),
        (2, 8, 256, 256, 128, False, 0, "medium"),
        (2, 8, 512, 512, 128, False, 0, "medium"),
        (2, 8, 512, 512, 128, True, 0, "medium_causal"),
        (2, 8, 1024, 1024, 128, False, 0, "long"),
        (2, 8, 1024, 1024, 128, True, 0, "long_causal"),
        (1, 4, 2048, 2048, 128, False, 0, "very_long"),
        (2, 4, 128, 1024, 128, False, 0, "rectangular"),
        (2, 4, 1024, 128, 128, False, 0, "rectangular"),
        (2, 8, 1, 512, 128, False, 0, "decode"),
        (2, 4, 131, 97, 128, False, 1, "prime_misaligned"),
    ]
    # Holdout workloads: strictly disjoint (b, h, sq, sk, d, causal) for Stage 1H-4
    holdout_shapes = [
        (1, 7, 193, 193, 32, False, 0, "prime_odd_h"),
        (2, 5, 613, 613, 32, True, 0, "prime_causal"),
        (1, 9, 353, 499, 64, False, 0, "rect_prime"),
        (2, 6, 733, 733, 64, True, 0, "prime_causal"),
        (1, 5, 1, 769, 64, False, 0, "decode_prime"),
        (1, 11, 281, 281, 128, False, 0, "prime_odd_h"),
        (2, 5, 643, 419, 128, False, 0, "rect_prime"),
        (1, 7, 991, 991, 128, False, 0, "long_prime"),
        (2, 5, 823, 823, 128, True, 0, "long_prime_causal"),
        (1, 9, 1, 1291, 128, False, 0, "decode_prime"),
        (1, 7, 379, 251, 128, True, 1, "prime_misaligned_causal"),
    ]

    t_keys = {(b, h, sq, sk, d, causal) for b, h, sq, sk, d, causal, _, _ in tuning_shapes}
    h_keys = {(b, h, sq, sk, d, causal) for b, h, sq, sk, d, causal, _, _ in holdout_shapes}
    assert t_keys.isdisjoint(h_keys), f"Overlap between tuning and holdout: {t_keys & h_keys}"

    families = [
        ("fp32_simt", "fp32", "float32"),
        ("tf32_tc", "tf32", "float32"),
        ("fp16_in32_tc", "fp16", "float32"),
        ("fp16_in16_tc", "fp16", "float16"),
    ]

    def expand(shapes: list[tuple[Any, ...]], offset: int) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        idx = 0
        for b, h, sq, sk, d, causal, align, regime in shapes:
            for fam, prec, io_dt in families:
                entries.append(
                    {
                        "workload_id": f"{fam}_{regime}_{b}x{h}x{sq}x{sk}_d{d}_{'c' if causal else 'f'}_a{align}",
                        "family": fam,
                        "precision": prec,
                        "io_dtype": io_dt,
                        "b": b,
                        "h": h,
                        "sq": sq,
                        "sk": sk,
                        "d": d,
                        "causal": causal,
                        "alignment_offset_elems": align,
                        "regime": regime,
                        "workload_seed": seed + offset + idx,
                    }
                )
                idx += 1
        return entries

    meta = {
        "schema_version": 1,
        "seed": seed,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commit": _git_head(),
        "disjoint_shape_verified": True,
    }
    tuning_manifest = {**meta, "split": "tuning", "workloads": expand(tuning_shapes, 1000)}
    holdout_manifest = {**meta, "split": "holdout", "workloads": expand(holdout_shapes, 5000)}
    return tuning_manifest, holdout_manifest


def _attention_fp64_ref(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, *, causal: bool = False
) -> np.ndarray:
    b, h, sq, d = q.shape
    sk = k.shape[2]
    if b == 0 or h == 0 or sq == 0:
        return np.empty((b, h, sq, d), dtype=q.dtype)
    if sk == 0:
        return np.zeros((b, h, sq, d), dtype=q.dtype)
    scale = 1.0 / math.sqrt(d)
    scores = np.matmul(q.astype(np.float64), np.swapaxes(k.astype(np.float64), -1, -2)) * scale
    if causal:
        valid = np.arange(sk, dtype=np.int64)[None, :] <= np.arange(sq, dtype=np.int64)[:, None]
        masked = np.where(valid, scores, -np.inf)
    else:
        valid = np.ones((sq, sk), dtype=bool)
        masked = scores
    rmax = np.max(masked, axis=-1, keepdims=True)
    safe_max = np.where(~np.isfinite(rmax) & (rmax < 0.0), 0.0, rmax)
    shifted = np.where(valid, masked - safe_max, -np.inf)
    exps = np.where(valid, np.exp(shifted), 0.0)
    rsum = np.sum(exps, axis=-1, keepdims=True)
    probs = np.where(rsum > 0.0, exps / rsum, 0.0)
    return np.matmul(probs, v.astype(np.float64)).astype(q.dtype)


def _err_stats(actual: np.ndarray, ref: np.ndarray, rtol: float, atol: float) -> dict[str, Any]:
    a64 = actual.astype(np.float64)
    r64 = ref.astype(np.float64)
    non_finite = int(a64.size - np.isfinite(a64).sum())
    if non_finite > 0:
        return {"non_finite_count": non_finite, "total_elements": int(a64.size), "passed": False}
    diff = np.abs(a64 - r64)
    denom = np.maximum(np.abs(r64), 1e-12)
    failed = int((diff > (atol + rtol * np.abs(r64))).sum())
    return {
        "non_finite_count": 0,
        "max_abs_error": float(np.max(diff)) if diff.size else 0.0,
        "mean_abs_error": float(np.mean(diff)) if diff.size else 0.0,
        "max_rel_error": float(np.max(diff / denom)) if diff.size else 0.0,
        "failed_elements": failed,
        "total_elements": int(diff.size),
        "rtol": rtol,
        "atol": atol,
        "passed": failed == 0,
    }


def _bootstrap_paired(
    cand_us: list[float],
    base_us: list[float],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    assert len(cand_us) == len(base_us) and len(cand_us) > 0
    a = np.asarray(cand_us, dtype=np.float64)
    b = np.asarray(base_us, dtype=np.float64)
    delta = a - b
    rng = np.random.default_rng(seed)
    n = len(delta)
    meds = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        meds[i] = float(np.median(delta[idx]))
    med_delta = float(np.median(delta))
    base_med = float(np.median(b))
    cand_med = float(np.median(a))
    return {
        "n_pairs": n,
        "bootstrap_resamples": n_resamples,
        "bootstrap_seed": seed,
        "candidate_median_us": cand_med,
        "baseline_median_us": base_med,
        "delta_median_us": med_delta,
        "delta_ci95_us": [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))],
        "delta_pct_vs_baseline": (med_delta / base_med * 100.0) if base_med > 0.0 else 0.0,
        "delta_p10_us": float(np.percentile(delta, 10)),
        "delta_p90_us": float(np.percentile(delta, 90)),
        "delta_stdev_us": float(statistics.stdev(delta.tolist())) if n > 1 else 0.0,
        "speedup_baseline_over_cand": (base_med / cand_med) if cand_med > 0.0 else 0.0,
        "cand_wins": int((delta < 0.0).sum()),
        "base_wins": int((delta > 0.0).sum()),
        "ties": int((delta == 0.0).sum()),
    }


class _CublasBatched:
    def __init__(self) -> None:
        if sys.platform == "win32":
            try:
                self.lib = ctypes.WinDLL("cublas64_12.dll")
            except OSError:
                import os

                dll_path = (
                    Path(sys.prefix)
                    / "Lib"
                    / "site-packages"
                    / "nvidia"
                    / "cublas"
                    / "bin"
                    / "cublas64_12.dll"
                )
                if not dll_path.exists():
                    raise
                os.add_dll_directory(str(dll_path.parent))
                self.lib = ctypes.WinDLL(str(dll_path))
        else:
            self.lib = ctypes.CDLL("libcublas.so")
        self.handle = ctypes.c_void_p()
        if self.lib.cublasCreate_v2(ctypes.byref(self.handle)) != 0:
            raise RuntimeError("cublasCreate_v2 failed")
        self.one = ctypes.c_float(1.0)
        self.zero = ctypes.c_float(0.0)

    def set_stream(self, ptr: int) -> None:
        if self.lib.cublasSetStream_v2(self.handle, ctypes.c_void_p(ptr)) != 0:
            raise RuntimeError("cublasSetStream_v2 failed")

    def sgemm_qk_t(
        self, q_ptr: int, k_ptr: int, s_ptr: int, b: int, h: int, sq: int, sk: int, d: int
    ) -> None:
        rc = self.lib.cublasSgemmStridedBatched(
            self.handle,
            1,
            0,
            sk,
            sq,
            d,
            ctypes.byref(self.one),
            ctypes.c_void_p(k_ptr),
            d,
            ctypes.c_longlong(sk * d),
            ctypes.c_void_p(q_ptr),
            d,
            ctypes.c_longlong(sq * d),
            ctypes.byref(self.zero),
            ctypes.c_void_p(s_ptr),
            sk,
            ctypes.c_longlong(sq * sk),
            b * h,
        )
        if rc != 0:
            raise RuntimeError(f"cublasSgemmStridedBatched(QK^T f32) failed: {rc}")

    def sgemm_pv(
        self, p_ptr: int, v_ptr: int, o_ptr: int, b: int, h: int, sq: int, sk: int, d: int
    ) -> None:
        rc = self.lib.cublasSgemmStridedBatched(
            self.handle,
            0,
            0,
            d,
            sq,
            sk,
            ctypes.byref(self.one),
            ctypes.c_void_p(v_ptr),
            d,
            ctypes.c_longlong(sk * d),
            ctypes.c_void_p(p_ptr),
            sk,
            ctypes.c_longlong(sq * sk),
            ctypes.byref(self.zero),
            ctypes.c_void_p(o_ptr),
            d,
            ctypes.c_longlong(sq * d),
            b * h,
        )
        if rc != 0:
            raise RuntimeError(f"cublasSgemmStridedBatched(PV f32) failed: {rc}")

    def hgemm_qk_t(
        self, q_ptr: int, k_ptr: int, s_ptr: int, b: int, h: int, sq: int, sk: int, d: int
    ) -> None:
        # CUDA_R_16F = 2, CUDA_R_32F = 0, CUBLAS_COMPUTE_32F = 68
        rc = self.lib.cublasGemmStridedBatchedEx(
            self.handle,
            1,
            0,
            sk,
            sq,
            d,
            ctypes.byref(self.one),
            ctypes.c_void_p(k_ptr),
            2,
            d,
            ctypes.c_longlong(sk * d),
            ctypes.c_void_p(q_ptr),
            2,
            d,
            ctypes.c_longlong(sq * d),
            ctypes.byref(self.zero),
            ctypes.c_void_p(s_ptr),
            2,
            sk,
            ctypes.c_longlong(sq * sk),
            b * h,
            68,
            -1,
        )
        if rc != 0:
            raise RuntimeError(f"cublasGemmStridedBatchedEx(QK^T f16) failed: {rc}")

    def hgemm_pv(
        self, p_ptr: int, v_ptr: int, o_ptr: int, b: int, h: int, sq: int, sk: int, d: int
    ) -> None:
        rc = self.lib.cublasGemmStridedBatchedEx(
            self.handle,
            0,
            0,
            d,
            sq,
            sk,
            ctypes.byref(self.one),
            ctypes.c_void_p(v_ptr),
            2,
            d,
            ctypes.c_longlong(sk * d),
            ctypes.c_void_p(p_ptr),
            2,
            sk,
            ctypes.c_longlong(sq * sk),
            ctypes.byref(self.zero),
            ctypes.c_void_p(o_ptr),
            2,
            d,
            ctypes.c_longlong(sq * d),
            b * h,
            68,
            -1,
        )
        if rc != 0:
            raise RuntimeError(f"cublasGemmStridedBatchedEx(PV f16) failed: {rc}")

    def close(self) -> None:
        if self.handle:
            self.lib.cublasDestroy_v2(self.handle)
            self.handle = ctypes.c_void_p()


def _run_stress_suite(cp: Any) -> dict[str, Any]:
    from deepcore import DType, GraphBuilder, compile_graph
    from deepcore.backends.attention_registry import (
        FP16_IN16_TC_TOLERANCE,
        FP16_IN32_TC_TOLERANCE,
        FP32_SIMT_TOLERANCE,
        TF32_TC_TOLERANCE,
    )

    rng = np.random.default_rng(20261220)
    stress_cases = [
        (
            "fp16_overflow_65500_finite",
            (1, 2, 33, 33, 64),
            False,
            0,
            "const_range",
            (65400.0, 65500.0),
        ),
        ("fp16_overflow_65518_rounds_finite", (1, 2, 33, 33, 64), False, 0, "const_val", 65518.0),
        ("fp16_overflow_65520_saturates_inf", (1, 2, 33, 33, 64), False, 0, "const_val", 65520.0),
        ("fp16_underflow_1e-5_subnormal", (1, 4, 65, 65, 128), False, 0, "scale_norm", 1e-5),
        ("fp16_underflow_2e-8_ftz", (1, 4, 33, 33, 64), False, 0, "scale_norm", 2e-8),
        ("high_variance_qk_std50", (1, 4, 65, 65, 128), False, 0, "scale_norm", 50.0),
        (
            "extreme_dynamic_range_1e-4_1e4",
            (1, 2, 65, 65, 64),
            False,
            0,
            "const_range",
            (1e-4, 1e4),
        ),
        ("long_causal_s4096", (1, 2, 4096, 4096, 128), True, 0, "const_range", (-0.5, 0.5)),
        ("empty_keys_sk0", (2, 2, 17, 0, 128), False, 0, "const_range", (-0.5, 0.5)),
        ("misaligned_prime_131x97", (2, 4, 131, 97, 128), True, 1, "scale_norm", 0.5),
    ]
    tols = {
        "fp32_simt": FP32_SIMT_TOLERANCE,
        "tf32_tc": TF32_TC_TOLERANCE,
        "fp16_in32_tc": FP16_IN32_TC_TOLERANCE,
        "fp16_in16_tc": FP16_IN16_TC_TOLERANCE,
    }
    out: dict[str, Any] = {}
    for name, (b, h, sq, sk, d), causal, align, kind, raw_param in stress_cases:
        param: Any = raw_param
        if kind == "const_range":
            lo, hi = param
            qh = rng.uniform(lo, hi, (b, h, sq, d)).astype(np.float32)
            kh = rng.uniform(lo, hi, (b, h, sk, d)).astype(np.float32)
            vh = rng.uniform(lo, hi, (b, h, sk, d)).astype(np.float32)
        elif kind == "const_val":
            val = float(param)
            qh = np.full((b, h, sq, d), val, dtype=np.float32)
            kh = np.full((b, h, sk, d), val, dtype=np.float32)
            vh = np.full((b, h, sk, d), val, dtype=np.float32)
        else:
            s = float(param)
            qh = (rng.normal(0.0, 1.0, (b, h, sq, d)) * s).astype(np.float32)
            kh = (rng.normal(0.0, 1.0, (b, h, sk, d)) * s).astype(np.float32)
            vh = (rng.normal(0.0, 1.0, (b, h, sk, d)) * s).astype(np.float32)
        ref64 = _attention_fp64_ref(qh, kh, vh, causal=causal)
        row: dict[str, Any] = {
            "shape": [b, h, sq, sk, d],
            "causal": causal,
            "align": align,
            "modes": {},
        }
        for fam, prec, dt in (
            ("fp32_simt", "fp32", DType.FLOAT32),
            ("tf32_tc", "tf32", DType.FLOAT32),
            ("fp16_in32_tc", "fp16", DType.FLOAT32),
            ("fp16_in16_tc", "fp16", DType.FLOAT16),
        ):
            np_dt = np.float16 if dt is DType.FLOAT16 else np.float32
            cp_dt = cp.float16 if dt is DType.FLOAT16 else cp.float32
            gb = GraphBuilder()
            q_n = gb.input("q", (b, h, sq, d), dtype=dt)
            k_n = gb.input("k", (b, h, sk, d), dtype=dt)
            v_n = gb.input("v", (b, h, sk, d), dtype=dt)
            g = gb.build(
                gb.attention(
                    q_n,
                    k_n,
                    v_n,
                    causal=causal,
                    precision=None if dt is DType.FLOAT16 else prec,
                    name="attn",
                )
            )
            be: Any = compile_graph(g, backend="cuda", optimize=True)
            if align > 0 and sk > 0:
                q_raw = cp.empty(qh.size + align, dtype=cp_dt)
                k_raw = cp.empty(kh.size + align, dtype=cp_dt)
                v_raw = cp.empty(vh.size + align, dtype=cp_dt)
                qd = q_raw[align:].reshape(qh.shape)
                qd[...] = cp.asarray(qh.astype(np_dt))
                kd = k_raw[align:].reshape(kh.shape)
                kd[...] = cp.asarray(kh.astype(np_dt))
                vd = v_raw[align:].reshape(vh.shape)
                vd[...] = cp.asarray(vh.astype(np_dt))
            else:
                qd = cp.asarray(qh.astype(np_dt))
                kd = cp.asarray(kh.astype(np_dt))
                vd = cp.asarray(vh.astype(np_dt))
            act = cp.asnumpy(be.run_device({"q": qd, "k": kd, "v": vd})["attn"])
            tol = tols[fam]
            row["modes"][fam] = _err_stats(act, ref64, tol.rtol, tol.atol)
            del qd, kd, vd
        out[name] = row
        cp.get_default_memory_pool().free_all_blocks()
    return out


def _spin_boost(cp: Any, ms: int = 180) -> None:
    a = cp.ones((512, 512), dtype=cp.float32)
    b = cp.ones((512, 512), dtype=cp.float32)
    t_end = time.perf_counter() + ms / 1000.0
    while time.perf_counter() < t_end:
        _ = a @ b
    cp.cuda.get_current_stream().synchronize()


def _capture_cg(cp: Any, fn: Any, k_reps: int, on_stream: Any = None) -> tuple[Any, Any]:
    st = cp.cuda.Stream(non_blocking=True)
    if on_stream is not None:
        on_stream(st)
    with st:
        for _ in range(4):
            fn()
        st.synchronize()
        st.begin_capture()
        for _ in range(k_reps):
            fn()
        gr = st.end_capture()
    st.synchronize()
    return st, gr


def _time_cg_replay_us(cp: Any, st: Any, gr: Any) -> float:
    se, ee = cp.cuda.Event(), cp.cuda.Event()
    with st:
        se.record(st)
        gr.launch(st)
        ee.record(st)
    ee.synchronize()
    return float(cp.cuda.get_elapsed_time(se, ee) * 1000.0)


def _time_ev_ms(cp: Any, fn: Any, warmup: int, repeats: int) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    cp.cuda.get_current_stream().synchronize()
    s, e = cp.cuda.Event(), cp.cuda.Event()
    samples: list[float] = []
    for _ in range(repeats):
        s.record()
        fn()
        e.record()
        e.synchronize()
        samples.append(float(cp.cuda.get_elapsed_time(s, e)))
    return {"median_ms": float(np.median(samples)), "samples_ms": samples}


def _run_one_tuning_workload(
    cp: Any,
    profile: Any,
    sm_f32: Any,
    sm_f16: Any,
    cublas: _CublasBatched,
    rng_order: random.Random,
    w: dict[str, Any],
    blocks: int,
) -> dict[str, Any]:
    from deepcore import DType, GraphBuilder, compile_graph
    from deepcore.backends.attention_registry import dispatch_attention

    b, h, sq, sk, d = w["b"], w["h"], w["sq"], w["sk"], w["d"]
    causal, prec, io_dt = bool(w["causal"]), w["precision"], w["io_dtype"]
    align = int(w["alignment_offset_elems"])
    dt = DType(io_dt)
    np_dt = np.float16 if dt is DType.FLOAT16 else np.float32
    cp_dt = cp.float16 if dt is DType.FLOAT16 else cp.float32

    rng = np.random.default_rng(int(w["workload_seed"]))
    qh = rng.normal(0.0, 0.5, (b, h, sq, d)).astype(np_dt)
    kh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)
    vh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)

    if align > 0:
        q_raw = cp.empty(qh.size + align, dtype=cp_dt)
        k_raw = cp.empty(kh.size + align, dtype=cp_dt)
        v_raw = cp.empty(vh.size + align, dtype=cp_dt)
        qd = q_raw[align:].reshape(qh.shape)
        qd[...] = cp.asarray(qh)
        kd = k_raw[align:].reshape(kh.shape)
        kd[...] = cp.asarray(kh)
        vd = v_raw[align:].reshape(vh.shape)
        vd[...] = cp.asarray(vh)
    else:
        qd, kd, vd = cp.asarray(qh), cp.asarray(kh), cp.asarray(vh)

    gb = GraphBuilder()
    g = gb.build(
        gb.attention(
            gb.input("q", (b, h, sq, d), dtype=dt),
            gb.input("k", (b, h, sk, d), dtype=dt),
            gb.input("v", (b, h, sk, d), dtype=dt),
            causal=causal,
            precision=None if dt is DType.FLOAT16 else prec,
            name="attn",
        )
    )
    t_disp0 = time.perf_counter_ns()
    disp = dispatch_attention(g, g.node("attn"), device_profile=profile)
    disp_overhead_us = (time.perf_counter_ns() - t_disp0) / 1000.0
    be: Any = compile_graph(g, backend="cuda", optimize=True)
    bufs = be.allocate_buffers()

    ref64 = _attention_fp64_ref(qh, kh, vh, causal=causal)
    act = cp.asnumpy(
        be.run_allocated({"q": qd, "k": kd, "v": vd}, bufs, copy_outputs=False)["attn"]
    )
    tol = disp.config.tolerance
    corr = _err_stats(act, ref64, tol.rtol, tol.atol)

    # Same-dtype materialized baseline (never mixing FP16 and FP32 input dtypes!)
    scores = cp.empty((b, h, sq, sk), dtype=cp_dt)
    probs = cp.empty((b, h, sq, sk), dtype=cp_dt)
    mat_out = cp.empty((b, h, sq, d), dtype=cp_dt)
    scale_val = np.float32(1.0 / math.sqrt(d))
    bh = b * h
    c_flag = np.int32(1 if causal else 0)

    def run_mat() -> None:
        if dt is DType.FLOAT16:
            cublas.hgemm_qk_t(
                int(qd.data.ptr), int(kd.data.ptr), int(scores.data.ptr), b, h, sq, sk, d
            )
            sm_f16(
                (sq, bh),
                (256,),
                (scores, probs, np.int32(bh), np.int32(sq), np.int32(sk), scale_val, c_flag),
            )
            cublas.hgemm_pv(
                int(probs.data.ptr), int(vd.data.ptr), int(mat_out.data.ptr), b, h, sq, sk, d
            )
        else:
            cublas.sgemm_qk_t(
                int(qd.data.ptr), int(kd.data.ptr), int(scores.data.ptr), b, h, sq, sk, d
            )
            sm_f32(
                (sq, bh),
                (256,),
                (scores, probs, np.int32(bh), np.int32(sq), np.int32(sk), scale_val, c_flag),
            )
            cublas.sgemm_pv(
                int(probs.data.ptr), int(vd.data.ptr), int(mat_out.data.ptr), b, h, sq, sk, d
            )

    def run_fus() -> None:
        be.run_allocated({"q": qd, "k": kd, "v": vd}, bufs, copy_outputs=False)

    k_reps = 10 if (sq * sk <= 512 * 512) else (5 if sq * sk <= 1024 * 1024 else 3)
    st_m, gr_m = _capture_cg(cp, run_mat, k_reps, on_stream=lambda st: cublas.set_stream(st.ptr))
    st_f, gr_f = _capture_cg(cp, run_fus, k_reps)
    for _ in range(3):
        _time_cg_replay_us(cp, st_m, gr_m)
        _time_cg_replay_us(cp, st_f, gr_f)

    t_blk_start = _telemetry()
    raw_mat_replay_us: list[float] = []
    raw_fus_replay_us: list[float] = []
    keys = ["mat", "fus"]
    for _ in range(blocks):
        rng_order.shuffle(keys)
        for k in keys:
            if k == "mat":
                raw_mat_replay_us.append(_time_cg_replay_us(cp, st_m, gr_m))
            else:
                raw_fus_replay_us.append(_time_cg_replay_us(cp, st_f, gr_f))
    t_blk_end = _telemetry()

    mat_norm_us = [x / k_reps for x in raw_mat_replay_us]
    fus_norm_us = [x / k_reps for x in raw_fus_replay_us]
    bs = _bootstrap_paired(fus_norm_us, mat_norm_us)

    cublas.set_stream(cp.cuda.get_current_stream().ptr)
    ev_mat = _time_ev_ms(cp, run_mat, 4, 15)
    ev_fus = _time_ev_ms(cp, run_fus, 4, 15)
    dev_fus = _time_ev_ms(cp, lambda: be.run_device({"q": qd, "k": kd, "v": vd}), 3, 10)
    host_samples_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        be.run({"q": qh, "k": kh, "v": vh})
        host_samples_ms.append((time.perf_counter() - t0) * 1000.0)

    pool = cp.get_default_memory_pool()
    result: dict[str, Any] = {
        **w,
        "config_id": disp.config_id,
        "target_arch": disp.config.target_arch,
        "measured_cc": profile.compute_capability,
        "arch_performance_validated": disp.arch_performance_validated,
        "dispatch_reason": disp.reason,
        "dispatch_overhead_us": disp_overhead_us,
        "regs_per_thread": int(be._kernels["attn"].attributes["num_regs"]),
        "local_bytes": int(be._kernels["attn"].attributes["local_size_bytes"]),
        "static_smem_bytes": int(be._kernels["attn"].attributes["shared_size_bytes"]),
        "correctness": corr,
        "baseline_kind": f"materialized_{io_dt}_cublas",
        "k_reps": k_reps,
        "raw_replay_us": {"fused": raw_fus_replay_us, "materialized": raw_mat_replay_us},
        "cuda_graph_norm_us": {"fused": fus_norm_us, "materialized": mat_norm_us},
        "paired_bootstrap": bs,
        "cuda_event_run_allocated_ms": {"fused": ev_fus, "materialized": ev_mat},
        "run_device_ms": {"median_ms": dev_fus["median_ms"], "samples_ms": dev_fus["samples_ms"]},
        "end_to_end_host_ms": {
            "median_ms": float(np.median(host_samples_ms)),
            "samples_ms": host_samples_ms,
        },
        "memory_bytes": {
            "score_plus_probs_bytes": int(scores.nbytes + probs.nbytes),
            "planned_fused_bytes": int(be.memory_plan.planned_bytes),
            "pool_used_bytes": int(pool.used_bytes()),
            "pool_total_reserved_bytes": int(pool.total_bytes()),
        },
        "telemetry_start": t_blk_start,
        "telemetry_end": t_blk_end,
    }
    print(
        f"[TUNE] {w['workload_id']:50s} cg_fus={bs['candidate_median_us']:7.1f}us "
        f"cg_mat={bs['baseline_median_us']:7.1f}us ({bs['speedup_baseline_over_cand']:.2f}x) "
        f"pass={corr['passed']} max_err={corr.get('max_abs_error', float('nan')):.2e}",
        flush=True,
    )
    pool.free_all_blocks()
    return result


def _run_tuning_track(manifest: dict[str, Any], blocks: int) -> dict[str, Any]:
    import cupy as cp

    from deepcore.backends.attention_registry import DeviceProfile

    profile = DeviceProfile.from_cupy_device()
    sm_mod = cp.RawModule(code=_MAT_SOFTMAX_SRC, options=("--std=c++11",))
    sm_f32 = sm_mod.get_function("deepcore_mat_scale_softmax_fp32")
    sm_f16 = sm_mod.get_function("deepcore_mat_scale_softmax_fp16")
    cublas = _CublasBatched()
    rng_order = random.Random(MANIFEST_SEED)

    stress = _run_stress_suite(cp)
    _spin_boost(cp, 250)
    tel_start = _telemetry()

    rows: list[dict[str, Any]] = []
    for w in manifest["workloads"]:
        rows.append(
            _run_one_tuning_workload(cp, profile, sm_f32, sm_f16, cublas, rng_order, w, blocks)
        )
        cp.get_default_memory_pool().free_all_blocks()

    cublas.close()
    return {
        "schema_version": 1,
        "track": "production_enabled_main_track",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commit": _git_head(),
        "manifest_sha256": _sha256_file(RESULTS_DIR / "stage1h-tuning-manifest.json"),
        "target_arch": profile.arch_name,
        "measured_cc": profile.compute_capability,
        "cuda_driver_version": int(cp.cuda.runtime.driverGetVersion()),
        "cuda_runtime_version": int(cp.cuda.runtime.runtimeGetVersion()),
        "cupy_version": cp.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "telemetry_start": tel_start,
        "telemetry_end": _telemetry(),
        "numerical_stress_suite": stress,
        "results": rows,
    }


def _run_experimental_dynsmem_track(manifest: dict[str, Any], blocks: int) -> dict[str, Any]:
    """Benchmark experimental >48 KB dynamic-SMEM SIMT d=128 candidate separately."""
    import cupy as cp

    from deepcore import GraphBuilder, compile_graph
    from deepcore.backends.attention_registry import (
        FP32_SIMT_TOLERANCE,
        DeviceProfile,
        get_attention_config,
    )

    profile = DeviceProfile.from_cupy_device()
    exp_cfg = get_attention_config("fp32_simt_d128_br64_bc64_w8_ovl_dynsmem_exp")
    assert exp_cfg.production_enabled is False and exp_cfg.use_dynamic_smem is True

    # Only d=128 FP32 SIMT workloads from tuning manifest (never holdout!)
    d128_workloads = [
        w for w in manifest["workloads"] if w["family"] == "fp32_simt" and w["d"] == 128
    ]
    rng_order = random.Random(MANIFEST_SEED + 77)
    _spin_boost(cp, 250)
    tel_start = _telemetry()

    rows: list[dict[str, Any]] = []
    setup_costs_us: dict[str, float] = {}
    compiled_exp: dict[bool, tuple[Any, int, int, int]] = {}
    for causal_flag in (False, True):
        src, kname, thr, dyn_bytes = _emit_exp_dyn_simt_d128(64, 64, 8, causal=causal_flag)
        mod = cp.RawModule(code=src, options=("--std=c++11",))
        fn = mod.get_function(kname)
        t0 = time.perf_counter_ns()
        fn.max_dynamic_shared_size_bytes = int(dyn_bytes)
        setup_costs_us["causal" if causal_flag else "non_causal"] = (
            time.perf_counter_ns() - t0
        ) / 1000.0
        compiled_exp[causal_flag] = (fn, thr, dyn_bytes, int(fn.attributes["num_regs"]))

    for w in d128_workloads:
        b, h, sq, sk, d = w["b"], w["h"], w["sq"], w["sk"], w["d"]
        causal = bool(w["causal"])
        align = int(w["alignment_offset_elems"])
        rng = np.random.default_rng(int(w["workload_seed"]))
        qh = rng.normal(0.0, 0.5, (b, h, sq, d)).astype(np.float32)
        kh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np.float32)
        vh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np.float32)
        if align > 0:
            q_raw = cp.empty(qh.size + align, dtype=cp.float32)
            k_raw = cp.empty(kh.size + align, dtype=cp.float32)
            v_raw = cp.empty(vh.size + align, dtype=cp.float32)
            qd = q_raw[align:].reshape(qh.shape)
            qd[...] = cp.asarray(qh)
            kd = k_raw[align:].reshape(kh.shape)
            kd[...] = cp.asarray(kh)
            vd = v_raw[align:].reshape(vh.shape)
            vd[...] = cp.asarray(vh)
        else:
            qd, kd, vd = cp.asarray(qh), cp.asarray(kh), cp.asarray(vh)
        od_exp = cp.empty((b, h, sq, d), dtype=cp.float32)

        gb = GraphBuilder()
        g = gb.build(
            gb.attention(
                gb.input("q", (b, h, sq, d)),
                gb.input("k", (b, h, sk, d)),
                gb.input("v", (b, h, sk, d)),
                causal=causal,
                name="attn",
            )
        )
        be_base: Any = compile_graph(g, backend="cuda", optimize=True)
        bufs = be_base.allocate_buffers()
        base_disp = be_base.attention_dispatches["attn"]

        fn_exp, thr_exp, dyn_bytes, regs_exp = compiled_exp[causal]
        gx_exp = math.ceil(sq / 64)
        bh = b * h
        scale_bits = base_disp.scale_bits

        def run_base(
            _be: Any = be_base, _qd: Any = qd, _kd: Any = kd, _vd: Any = vd, _bufs: Any = bufs
        ) -> None:
            _be.run_allocated({"q": _qd, "k": _kd, "v": _vd}, _bufs, copy_outputs=False)

        def run_exp(
            _fn: Any = fn_exp,
            _gx: int = gx_exp,
            _bh: int = bh,
            _thr: int = thr_exp,
            _qd: Any = qd,
            _kd: Any = kd,
            _vd: Any = vd,
            _od: Any = od_exp,
            _sq: int = sq,
            _sk: int = sk,
            _sb: int = scale_bits,
            _dyn: int = dyn_bytes,
        ) -> None:
            _fn(
                (_gx, _bh),
                (_thr,),
                (_qd, _kd, _vd, _od, np.int32(_bh), np.int32(_sq), np.int32(_sk), np.int32(_sb)),
                shared_mem=int(_dyn),
            )

        # Correctness vs FP64 NumPy
        ref64 = _attention_fp64_ref(qh, kh, vh, causal=causal)
        run_exp()
        cp.cuda.get_current_stream().synchronize()
        corr_exp = _err_stats(
            cp.asnumpy(od_exp), ref64, FP32_SIMT_TOLERANCE.rtol, FP32_SIMT_TOLERANCE.atol
        )

        k_reps = 10 if sq * sk <= 512 * 512 else (5 if sq * sk <= 1024 * 1024 else 3)
        st_b, gr_b = _capture_cg(cp, run_base, k_reps)
        st_e, gr_e = _capture_cg(cp, run_exp, k_reps)
        for _ in range(3):
            _time_cg_replay_us(cp, st_b, gr_b)
            _time_cg_replay_us(cp, st_e, gr_e)

        t_s = _telemetry()
        raw_b: list[float] = []
        raw_e: list[float] = []
        keys = ["base", "exp"]
        for _ in range(blocks):
            rng_order.shuffle(keys)
            for k in keys:
                if k == "base":
                    raw_b.append(_time_cg_replay_us(cp, st_b, gr_b))
                else:
                    raw_e.append(_time_cg_replay_us(cp, st_e, gr_e))
        t_e = _telemetry()

        norm_b = [x / k_reps for x in raw_b]
        norm_e = [x / k_reps for x in raw_e]
        bs = _bootstrap_paired(norm_e, norm_b)
        ev_b = _time_ev_ms(cp, run_base, 4, 15)
        ev_e = _time_ev_ms(cp, run_exp, 4, 15)

        rows.append(
            {
                **w,
                "baseline_config_id": base_disp.config_id,
                "experimental_config_id": exp_cfg.config_id,
                "target_arch": profile.arch_name,
                "measured_cc": profile.compute_capability,
                "arch_performance_validated": False,
                "launch_exp": {
                    "grid": [gx_exp, bh],
                    "block": [thr_exp, 1],
                    "dynamic_smem_bytes": dyn_bytes,
                },
                "resources_exp": {
                    "regs_per_thread": regs_exp,
                    "local_bytes": int(fn_exp.attributes["local_size_bytes"]),
                    "requested_dyn_smem_bytes": dyn_bytes,
                    "driver_reserved_smem_bytes": profile.driver_reserved_smem_bytes,
                    "max_optin_smem_bytes": profile.max_optin_smem_per_block,
                    "max_usable_dyn_smem_bytes": profile.max_usable_dynamic_smem_per_block,
                },
                "correctness_exp": corr_exp,
                "k_reps": k_reps,
                "raw_replay_us": {"exp": raw_e, "baseline": raw_b},
                "cuda_graph_norm_us": {"exp": norm_e, "baseline": norm_b},
                "paired_bootstrap": bs,
                "cuda_event_ms": {"exp": ev_e, "baseline": ev_b},
                "telemetry_start": t_s,
                "telemetry_end": t_e,
            }
        )
        print(
            f"[DYN-EXP] {w['workload_id']:48s} exp={bs['candidate_median_us']:7.1f}us "
            f"base={bs['baseline_median_us']:7.1f}us delta={bs['delta_pct_vs_baseline']:+5.1f}% "
            f"ci95=[{bs['delta_ci95_us'][0]:+6.1f},{bs['delta_ci95_us'][1]:+6.1f}]us pass={corr_exp['passed']}",
            flush=True,
        )
        cp.get_default_memory_pool().free_all_blocks()

    return {
        "schema_version": 1,
        "track": "experimental_dynamic_smem_only_not_production",
        "experimental_config_id": exp_cfg.config_id,
        "production_enabled": False,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commit": _git_head(),
        "manifest_sha256": _sha256_file(RESULTS_DIR / "stage1h-tuning-manifest.json"),
        "target_arch": profile.arch_name,
        "measured_cc": profile.compute_capability,
        "one_time_attr_setup_us": setup_costs_us,
        "telemetry_start": tel_start,
        "telemetry_end": _telemetry(),
        "results": rows,
    }


def _build_proposed_policy(tuning: dict[str, Any], dyn_exp: dict[str, Any]) -> dict[str, Any]:
    # Evaluate promotion criteria strictly without modifying production dispatch.
    dyn_rows = dyn_exp["results"]
    wins_5pct = [
        r["workload_id"]
        for r in dyn_rows
        if r["correctness_exp"]["passed"]
        and r["resources_exp"]["local_bytes"] == 0
        and r["paired_bootstrap"]["delta_ci95_us"][1] < 0.0
        and r["paired_bootstrap"]["delta_pct_vs_baseline"] <= -5.0
    ]
    regressions_2pct = [
        r["workload_id"]
        for r in dyn_rows
        if r["paired_bootstrap"]["delta_ci95_us"][0] > 0.0
        and r["paired_bootstrap"]["delta_pct_vs_baseline"] >= 2.0
    ]
    non_causal_large = [
        r for r in dyn_rows if (not r["causal"]) and r["sq"] >= 512 and r["sk"] >= 512
    ]
    all_large_pass = len(non_causal_large) >= 2 and all(
        r["paired_bootstrap"]["delta_ci95_us"][1] < 0.0
        and r["paired_bootstrap"]["delta_pct_vs_baseline"] <= -5.0
        for r in non_causal_large
    )
    return {
        "schema_version": 1,
        "status": "PROPOSED_ONLY_NOT_APPLIED_TO_PRODUCTION",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_commit": _git_head(),
        "target_arch": tuning["target_arch"],
        "measured_cc": tuning["measured_cc"],
        "arch_performance_validated": bool(
            tuning["results"] and all(r["arch_performance_validated"] for r in tuning["results"])
        ),
        "production_dispatch_changes": [],
        "main_track_summary": {
            "total_workloads": len(tuning["results"]),
            "all_correctness_passed": all(r["correctness"]["passed"] for r in tuning["results"]),
            "all_zero_spills": all(r["local_bytes"] == 0 for r in tuning["results"]),
            "materialized_wins_workloads": [
                r["workload_id"]
                for r in tuning["results"]
                if r["paired_bootstrap"]["delta_ci95_us"][0] > 0.0
            ],
        },
        "experimental_dynsmem_recommendation": {
            "config_id": dyn_exp["experimental_config_id"],
            "promote_automatically": False,
            "shapes_meeting_5pct_ci_gain": wins_5pct,
            "shapes_with_gt_2pct_ci_regression": regressions_2pct,
            "large_non_causal_multi_shape_pass": all_large_pass,
            "decision": (
                "CANDIDATE_FOR_STAGE_1H4_IF_RUNTIME_COMPLEXITY_APPROVED"
                if (all_large_pass and not regressions_2pct)
                else "KEEP_EXPERIMENTAL_DO_NOT_PROMOTE"
            ),
            "rationale": (
                "Dynamic SMEM (>48 KB) requires cuFuncSetAttribute / max_dynamic_shared_size_bytes "
                "and .dplan schema expansion in both Python CUDA and C++20 deepcore_runner. "
                "Evaluate against regressions on short/decode/low-CTA shapes before deciding."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1H-3 offline attention autotuner")
    parser.add_argument("--generate-manifests", action="store_true")
    parser.add_argument("--run-tuning", action="store_true")
    parser.add_argument("--run-experimental-dynsmem", action="store_true")
    parser.add_argument("--blocks", type=int, default=40)
    parser.add_argument("--seed", type=int, default=MANIFEST_SEED)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tuning_m_path = RESULTS_DIR / "stage1h-tuning-manifest.json"
    holdout_m_path = RESULTS_DIR / "stage1h-holdout-manifest.json"

    if args.generate_manifests or not tuning_m_path.exists():
        tm, hm = _build_manifests(args.seed)
        tuning_m_path.write_text(json.dumps(tm, indent=2) + "\n", encoding="utf-8")
        holdout_m_path.write_text(json.dumps(hm, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {tuning_m_path} ({len(tm['workloads'])} workloads)")
        print(f"wrote {holdout_m_path} ({len(hm['workloads'])} workloads, untouched during tuning)")

    if not args.run_tuning and not args.run_experimental_dynsmem:
        return

    tuning_manifest = json.loads(tuning_m_path.read_text(encoding="utf-8"))
    tuning_out = RESULTS_DIR / "stage1h-tuning.json"
    exp_out = RESULTS_DIR / "stage1h-experimental-dynsmem.json"

    if args.run_tuning:
        tuning_res = _run_tuning_track(tuning_manifest, args.blocks)
        tuning_out.write_text(json.dumps(tuning_res, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {tuning_out}")

    if args.run_experimental_dynsmem:
        exp_res = _run_experimental_dynsmem_track(tuning_manifest, args.blocks)
        exp_out.write_text(json.dumps(exp_res, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {exp_out}")

    if tuning_out.exists() and exp_out.exists():
        policy = _build_proposed_policy(
            json.loads(tuning_out.read_text(encoding="utf-8")),
            json.loads(exp_out.read_text(encoding="utf-8")),
        )
        pol_path = RESULTS_DIR / "stage1h-policy.json"
        pol_path.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {pol_path}")


if __name__ == "__main__":
    main()
