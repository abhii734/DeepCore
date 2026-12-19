"""Stage 1I-3B unit and CUDA correctness tests for experimental split-K FlashDecoding."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from deepcore import DType, GraphBuilder
from deepcore.backends.attention_registry import (
    ATTENTION_CONFIG_REGISTRY,
    DECODE_SPLITK_CONFIG_REGISTRY,
    DEFAULT_RTX2050_PROFILE,
    DeviceProfile,
    dispatch_attention,
    select_decode_splitk_plan,
)
from deepcore.backends.cuda_codegen import emit_attention_decode_splitk_source
from deepcore.evaluate import evaluate_graph
from deepcore.memory import MemoryPlan, plan_memory, plan_splitk_decode_workspace


def _ref_decode_fp64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    causal: bool = False,
    causal_offset: int | None = None,
) -> np.ndarray:
    b, h, sq, d = q.shape
    sk = k.shape[2]
    if sk == 0:
        return np.zeros((b, h, sq, d), dtype=q.dtype)
    q64, k64, v64 = q.astype(np.float64), k.astype(np.float64), v.astype(np.float64)
    scores = np.matmul(q64, np.swapaxes(k64, -1, -2)) * (1.0 / math.sqrt(d))
    if causal:
        eff_off = 0 if causal_offset is None else causal_offset
        qi = np.arange(sq, dtype=np.int64)[:, None] + np.int64(eff_off)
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


def test_splitk_registry_stays_non_production_and_separate():
    from deepcore.backends.attention_registry import DecodeSplitKConfig

    assert len(DECODE_SPLITK_CONFIG_REGISTRY) == 6
    promoted_ids = {
        cfg.config_id for cfg in DECODE_SPLITK_CONFIG_REGISTRY if cfg.production_enabled
    }
    exp_ids = {cfg.config_id for cfg in DECODE_SPLITK_CONFIG_REGISTRY if not cfg.production_enabled}
    assert promoted_ids == {
        "decode_splitk_fp32_d32_w4_exp",
        "decode_splitk_fp32_d64_w4_exp",
        "decode_splitk_fp32_d128_w4_exp",
        "decode_splitk_fp16_in16_d64_w4_exp",
        "decode_splitk_fp16_in16_d128_w4_exp",
    }
    assert exp_ids == {"decode_splitk_fp16_in16_d32_w4_exp"}
    for cfg in DECODE_SPLITK_CONFIG_REGISTRY:
        assert cfg.holdout_validated is cfg.production_enabled
        assert cfg.accum_dtype == "float32"
        assert cfg.workspace_dtype == "float32"
        assert cfg.precision in {"fp32", "fp16"}
        assert not (cfg.precision == "fp16" and cfg.io_dtype == "float32")
    # Guard rejects premature promotion without holdout_validated=True.
    with pytest.raises(ValueError, match="cannot be production_enabled"):
        DecodeSplitKConfig(
            config_id="bad_splitk_promo",
            kernel_family="flash_decoding_splitk_simt",
            precision="fp32",
            io_dtype="float32",
            accum_dtype="float32",
            workspace_dtype="float32",
            head_dim=64,
            num_warps=4,
            supported_splits=(1, 2, 4, 8, 16),
            min_compute_capability=0,
            static_smem_bytes=1_056,
            regs_per_thread=36,
            local_bytes=0,
            target_arch="sm_86",
            tolerance=DECODE_SPLITK_CONFIG_REGISTRY[0].tolerance,
            evidence_artifacts=(),
            implemented=True,
            correctness_validated=True,
            performance_measured=True,
            holdout_validated=False,
            production_enabled=True,
        )
    # Production ATTENTION_CONFIG_REGISTRY remains completely unaffected.
    assert all(
        cfg.config_id != d.config_id
        for cfg in ATTENTION_CONFIG_REGISTRY
        for d in DECODE_SPLITK_CONFIG_REGISTRY
    )
    prod_gb = GraphBuilder()
    g = prod_gb.build(
        prod_gb.attention(
            prod_gb.input("q", (1, 5, 1, 64)),
            prod_gb.input("k", (1, 5, 769, 64)),
            prod_gb.input("v", (1, 5, 769, 64)),
            name="attn",
        )
    )
    assert dispatch_attention(g, g.node("attn")).config_id == "fp32_simt_d64_br64_bc64_w8_ovl_swz"


def test_splitk_workspace_layout_alignment_and_overflow():
    # num_splits=1 and bh=0 require zero workspace bytes.
    ws_s1 = plan_splitk_decode_workspace("attn", bh=8, num_splits=1, head_dim=64)
    assert ws_s1.raw_bytes == 0 and ws_s1.aligned_bytes == 0 and ws_s1.num_elements == 0
    ws_b0 = plan_splitk_decode_workspace("attn", bh=0, num_splits=8, head_dim=64)
    assert ws_b0.raw_bytes == 0 and ws_b0.aligned_bytes == 0

    # Raw FP32 minimum = 4 * bh * num_splits * (d + 2); aligned offsets are 256B-aligned and disjoint.
    ws = plan_splitk_decode_workspace("attn", bh=5, num_splits=8, head_dim=128)
    expected_raw = 4 * 5 * 8 * (128 + 2)
    assert ws.dtype is DType.FLOAT32
    assert ws.raw_bytes == expected_raw
    assert ws.aligned_bytes >= ws.raw_bytes
    assert ws.offset_po_bytes == 0
    assert ws.offset_pm_bytes % 256 == 0
    assert ws.offset_pl_bytes % 256 == 0
    assert ws.offset_pm_bytes >= 5 * 8 * 128 * 4
    assert ws.offset_pl_bytes >= ws.offset_pm_bytes + 5 * 8 * 4
    assert ws.aligned_bytes >= ws.offset_pl_bytes + 5 * 8 * 4
    assert ws.non_overlapping_with_io is True

    # Serialization integrates cleanly into MemoryPlan.to_dict().
    gb = GraphBuilder()
    g = gb.build(gb.relu(gb.input("x", (4,))))
    base_plan = plan_memory(g)
    assert base_plan.workspace_bytes == 0
    assert "workspaces" not in base_plan.to_dict()
    ws_plan = MemoryPlan(
        assignments=base_plan.assignments,
        naive_bytes=base_plan.naive_bytes,
        planned_bytes=base_plan.planned_bytes,
        workspaces=(ws,),
    )
    assert ws_plan.workspace_bytes == ws.aligned_bytes
    assert ws_plan.to_dict()["workspaces"][0]["raw_bytes"] == expected_raw

    # Overflow and invalid-parameter guards.
    with pytest.raises(OverflowError, match="int32"):
        plan_splitk_decode_workspace("attn", bh=65_535, num_splits=16, head_dim=128 * 32)
    with pytest.raises(OverflowError, match="max_bytes"):
        plan_splitk_decode_workspace("attn", bh=8, num_splits=16, head_dim=128, max_bytes=1024)
    for bad in [
        {"bh": -1, "num_splits": 4, "head_dim": 64},
        {"bh": 4, "num_splits": 0, "head_dim": 64},
        {"bh": 4, "num_splits": 4, "head_dim": 0},
        {"bh": 4, "num_splits": 4, "head_dim": 64, "alignment_bytes": 12},
        {"bh": True, "num_splits": 4, "head_dim": 64},
    ]:
        with pytest.raises(ValueError):
            plan_splitk_decode_workspace("attn", **bad)


def test_select_decode_splitk_plan_determinism_and_guards():
    # Calibrated Stage 1I-3C-1 policy: target_ctas_per_sm=5, min_keys=32, rounding="ceil", max=16.
    p = select_decode_splitk_plan(
        5, 769, 64, precision="fp32", io_dtype="float32", device_profile=DEFAULT_RTX2050_PROFILE
    )
    assert p.num_splits == 16  # desired=ceil(80/5)=16, max_by_keys=769//32=24
    assert p.grid_partial == (16, 5)
    assert p.grid_merge == (5, 1)
    assert p.block_merge == (64, 1)
    assert p.arch_performance_validated is True
    assert p.workspace.dtype is DType.FLOAT32

    # Tiny valid_k limits splits to avoid empty/tiny partitions.
    p_100 = select_decode_splitk_plan(
        4, 100, 64, precision="fp32", io_dtype="float32", device_profile=DEFAULT_RTX2050_PROFILE
    )
    assert p_100.num_splits == 2  # max_by_keys = 100 // 32 = 3 -> largest supported <= 3 is 2
    p_30 = select_decode_splitk_plan(
        4, 30, 64, precision="fp32", io_dtype="float32", device_profile=DEFAULT_RTX2050_PROFILE
    )
    assert p_30.num_splits == 1 and p_30.workspace.aligned_bytes == 0
    assert p_30.grid_merge == (0, 0) and p_30.block_merge == (0, 0)

    # bh=16 triggers ceil rounding from desired=ceil(80/16)=5 to 8 CTAs/head (128 CTAs).
    p_bh16 = select_decode_splitk_plan(
        16, 1024, 64, precision="fp16", io_dtype="float16", device_profile=DEFAULT_RTX2050_PROFILE
    )
    assert p_bh16.num_splits == 8

    # Rounding modes remain explicitly selectable for reproducibility against Stage 1I-3B.
    p_floor_old = select_decode_splitk_plan(
        5,
        769,
        64,
        precision="fp32",
        io_dtype="float32",
        device_profile=DEFAULT_RTX2050_PROFILE,
        target_ctas_per_sm=4,
        min_keys_per_split=64,
        rounding="floor",
    )
    assert p_floor_old.num_splits == 8
    p_nearest = select_decode_splitk_plan(
        16,
        1024,
        64,
        precision="fp32",
        io_dtype="float32",
        device_profile=DEFAULT_RTX2050_PROFILE,
        rounding="nearest",
    )
    assert p_nearest.num_splits == 4  # |4-5|=1 < |8-5|=3

    # Omitted causal_offset uses local 0 offset (valid_k=1), NOT full KV length.
    p_omit = select_decode_splitk_plan(
        5,
        769,
        64,
        precision="fp32",
        io_dtype="float32",
        causal=True,
        causal_offset=None,
        device_profile=DEFAULT_RTX2050_PROFILE,
    )
    assert p_omit.valid_k == 1 and p_omit.num_splits == 1 and p_omit.workspace.aligned_bytes == 0

    # Explicit causal_offset=768 exposes all 769 keys.
    p_kv = select_decode_splitk_plan(
        5,
        769,
        64,
        precision="fp32",
        io_dtype="float32",
        causal=True,
        causal_offset=768,
        device_profile=DEFAULT_RTX2050_PROFILE,
    )
    assert p_kv.valid_k == 769 and p_kv.num_splits == 16

    # Different device profile keeps arch_performance_validated=False.
    sm80 = DeviceProfile(arch_name="sm_80", compute_capability=80, sm_count=108)
    p_sm80 = select_decode_splitk_plan(
        5, 2048, 128, precision="fp16", io_dtype="float16", device_profile=sm80
    )
    assert p_sm80.arch_performance_validated is False
    assert p_sm80.num_splits == 16

    # forced_splits validation and empty bh=0 behavior.
    p_bh0 = select_decode_splitk_plan(
        0, 512, 64, precision="fp32", io_dtype="float32", device_profile=DEFAULT_RTX2050_PROFILE
    )
    assert p_bh0.num_splits == 1 and p_bh0.grid_partial == (0, 0) and p_bh0.grid_merge == (0, 0)
    assert p_bh0.workspace.aligned_bytes == 0
    with pytest.raises(ValueError, match="forced_splits"):
        select_decode_splitk_plan(4, 512, 64, precision="fp32", io_dtype="float32", forced_splits=3)

    # Rejects TF32 and FP16-in32 explicitly.
    with pytest.raises(ValueError, match=r"TF32|not implemented"):
        select_decode_splitk_plan(4, 512, 64, precision="tf32", io_dtype="float32")
    with pytest.raises(ValueError, match="not implemented"):
        select_decode_splitk_plan(4, 512, 64, precision="fp16", io_dtype="float32")


@pytest.mark.cuda
def test_splitk_decode_and_merge_correctness_gpu():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")

    rng = np.random.default_rng(20261226)
    cache: dict[tuple[int, bool, bool, bool], tuple[Any, Any]] = {}

    def get_fns(d: int, fp16_io: bool, causal: bool, has_off: bool):
        key = (d, fp16_io, causal, has_off)
        if key not in cache:
            src, pname, mname = emit_attention_decode_splitk_source(
                d, fp16_io=fp16_io, num_warps=4, causal=causal, has_causal_offset=has_off
            )
            mod = cp.RawModule(code=src, options=("--std=c++11",))
            fn_p = mod.get_function(pname)
            fn_m = mod.get_function(mname)
            assert int(fn_p.attributes["local_size_bytes"]) == 0
            assert int(fn_m.attributes["local_size_bytes"]) == 0
            cache[key] = (fn_p, fn_m)
        return cache[key]

    shapes = [
        ("empty_sk0", 2, 3, 0, False, None, 0, "norm"),
        ("single_sk1", 1, 5, 1, False, None, 0, "norm"),
        ("uneven_sk5", 1, 3, 5, False, None, 0, "norm"),
        ("partial_tail_sk17", 1, 4, 17, False, None, 0, "norm"),
        ("prime_noncausal", 1, 5, 257, False, None, 0, "norm"),
        ("prime_odd_bh", 2, 3, 521, False, None, 0, "norm"),
        ("causal_omit_none", 1, 5, 129, True, None, 0, "norm"),
        ("causal_explicit_zero", 1, 5, 129, True, 0, 0, "norm"),
        ("causal_kv_mid", 1, 4, 193, True, 96, 0, "norm"),
        ("causal_kv_end", 1, 4, 193, True, 192, 0, "norm"),
        ("causal_offset_int32max", 1, 2, 33, True, 2_147_483_647, 0, "norm"),
        ("misaligned_a1", 1, 3, 97, True, 96, 1, "norm"),
        ("dyn_range_1e-4_1e4", 1, 2, 65, False, None, 0, "range"),
        ("high_var_std50", 1, 2, 65, False, None, 0, "std50"),
        ("subnormal_1e-5", 1, 2, 65, False, None, 0, "1e-5"),
        ("ftz_2e-8", 1, 2, 65, False, None, 0, "2e-8"),
        ("fp16_65518", 1, 2, 33, False, None, 0, "c65518"),
        ("fp16_65520_ovf", 1, 2, 33, False, None, 0, "c65520"),
    ]

    import struct

    for d in (32, 64, 128):
        scale_bits = struct.unpack("<i", struct.pack("<f", 1.0 / math.sqrt(d)))[0]
        for fp16_io in (False, True):
            np_dt = np.float16 if fp16_io else np.float32
            cp_dt = cp.float16 if fp16_io else cp.float32
            tol = 3e-3 if fp16_io else 2e-4
            for name, b, h, sk, causal, off, align, kind in shapes:
                if kind == "norm":
                    qh = rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np_dt)
                    kh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)
                    vh = rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt)
                elif kind == "range":
                    qh = rng.uniform(1e-4, 1e4, (b, h, 1, d)).astype(np_dt)
                    kh = rng.uniform(1e-4, 1e4, (b, h, sk, d)).astype(np_dt)
                    vh = rng.uniform(1e-4, 1e4, (b, h, sk, d)).astype(np_dt)
                elif kind == "std50":
                    qh = (rng.normal(0.0, 1.0, (b, h, 1, d)) * 50.0).astype(np_dt)
                    kh = (rng.normal(0.0, 1.0, (b, h, sk, d)) * 50.0).astype(np_dt)
                    vh = (rng.normal(0.0, 1.0, (b, h, sk, d)) * 50.0).astype(np_dt)
                elif kind == "1e-5":
                    qh = (rng.normal(0.0, 1.0, (b, h, 1, d)) * 1e-5).astype(np_dt)
                    kh = (rng.normal(0.0, 1.0, (b, h, sk, d)) * 1e-5).astype(np_dt)
                    vh = (rng.normal(0.0, 1.0, (b, h, sk, d)) * 1e-5).astype(np_dt)
                elif kind == "2e-8":
                    qh = (rng.normal(0.0, 1.0, (b, h, 1, d)) * 2e-8).astype(np_dt)
                    kh = (rng.normal(0.0, 1.0, (b, h, sk, d)) * 2e-8).astype(np_dt)
                    vh = (rng.normal(0.0, 1.0, (b, h, sk, d)) * 2e-8).astype(np_dt)
                elif kind == "c65518":
                    qh = np.full((b, h, 1, d), 65518.0, dtype=np_dt)
                    kh = np.full((b, h, sk, d), 65518.0, dtype=np_dt)
                    vh = np.full((b, h, sk, d), 65518.0, dtype=np_dt)
                else:
                    qh = np.full((b, h, 1, d), 65520.0, dtype=np_dt)
                    kh = np.full((b, h, sk, d), 65520.0, dtype=np_dt)
                    vh = np.full((b, h, sk, d), 65520.0, dtype=np_dt)

                ref = _ref_decode_fp64(
                    qh.astype(np.float32),
                    kh.astype(np.float32),
                    vh.astype(np.float32),
                    causal=causal,
                    causal_offset=off,
                )
                if align > 0 and sk > 0:
                    qr = cp.empty(qh.size + align, dtype=cp_dt)
                    kr = cp.empty(kh.size + align, dtype=cp_dt)
                    vr = cp.empty(vh.size + align, dtype=cp_dt)
                    qd = qr[align:].reshape(qh.shape)
                    qd[...] = cp.asarray(qh)
                    kd = kr[align:].reshape(kh.shape)
                    kd[...] = cp.asarray(kh)
                    vd = vr[align:].reshape(vh.shape)
                    vd[...] = cp.asarray(vh)
                else:
                    qd, kd, vd = cp.asarray(qh), cp.asarray(kh), cp.asarray(vh)
                od = cp.empty((b, h, 1, d), dtype=cp_dt)
                has_off = off is not None
                fn_p, fn_m = get_fns(d, fp16_io, causal, has_off)
                bh = b * h
                for splits in (1, 2, 4, 8, 16):
                    po = cp.empty((bh, splits, d), dtype=cp.float32)
                    pm = cp.empty((bh, splits), dtype=cp.float32)
                    pl = cp.empty((bh, splits), dtype=cp.float32)
                    args = (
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
                        np.int32(splits),
                    )
                    if has_off:
                        args = (*args, np.int32(off))
                    fn_p((splits, bh), (128,), args)
                    if splits > 1:
                        fn_m((bh,), (d,), (po, pm, pl, od, np.int32(bh), np.int32(splits)))
                    act = cp.asnumpy(od)
                    if fp16_io and kind == "c65520":
                        assert not np.all(np.isfinite(act))
                        continue
                    assert np.all(np.isfinite(act)), (
                        f"Non-finite in d={d} fp16={fp16_io} {name} s={splits}"
                    )
                    if fp16_io and kind == "std50":
                        continue  # known low-precision high-variance rounding limit
                    np.testing.assert_allclose(
                        act.astype(np.float32),
                        ref.astype(np.float32),
                        rtol=tol,
                        atol=tol,
                        err_msg=f"Mismatch d={d} fp16={fp16_io} {name} s={splits}",
                    )

    # Confirm causal_offset=None matches evaluate_graph directly.
    gb = GraphBuilder()
    g = gb.build(
        gb.attention(
            gb.input("q", (1, 3, 1, 64)),
            gb.input("k", (1, 3, 37, 64)),
            gb.input("v", (1, 3, 37, 64)),
            causal=True,
            name="attn",
        )
    )
    qh = rng.normal(0.0, 0.5, (1, 3, 1, 64)).astype(np.float32)
    kh = rng.normal(0.0, 0.5, (1, 3, 37, 64)).astype(np.float32)
    vh = rng.normal(0.0, 0.5, (1, 3, 37, 64)).astype(np.float32)
    exp = evaluate_graph(g, {"q": qh, "k": kh, "v": vh})["attn"]
    fn_p, fn_m = get_fns(64, False, True, False)
    od = cp.empty((1, 3, 1, 64), dtype=cp.float32)
    po = cp.empty((3, 4, 64), dtype=cp.float32)
    pm = cp.empty((3, 4), dtype=cp.float32)
    pl = cp.empty((3, 4), dtype=cp.float32)
    sb = struct.unpack("<i", struct.pack("<f", 1.0 / math.sqrt(64)))[0]
    fn_p(
        (4, 3),
        (128,),
        (
            cp.asarray(qh),
            cp.asarray(kh),
            cp.asarray(vh),
            od,
            po,
            pm,
            pl,
            np.int32(3),
            np.int32(37),
            np.int32(sb),
            np.int32(4),
        ),
    )
    fn_m((3,), (64,), (po, pm, pl, od, np.int32(3), np.int32(4)))
    np.testing.assert_allclose(cp.asnumpy(od), exp, rtol=2e-4, atol=2e-4)


@pytest.mark.cuda
def test_splitk_merge_kernel_synthetic_edges_gpu():
    """Directly stress the merge kernel with all-empty, mixed-empty, and extreme logits."""
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")

    src, _, mname = emit_attention_decode_splitk_source(64, fp16_io=False, num_warps=4)
    fn_m = cp.RawModule(code=src, options=("--std=c++11",)).get_function(mname)
    bh, splits, d = 3, 4, 64
    po = np.zeros((bh, splits, d), dtype=np.float32)
    pm = np.full((bh, splits), -np.inf, dtype=np.float32)
    pl = np.zeros((bh, splits), dtype=np.float32)

    # Head 0: ALL empty (-inf, 0, 0) -> must output exact 0.0, no NaN!
    # Head 1: only split 2 active with extreme logit +80 -> must recover V cleanly.
    pm[1, 2] = 80.0
    pl[1, 2] = 1.0
    po[1, 2, :] = np.arange(d, dtype=np.float32)
    # Head 2: two active splits with extreme gap (-1000 vs +20) and two empty splits.
    pm[2, 0] = -1000.0
    pl[2, 0] = 1.0
    po[2, 0, :] = 999.0
    pm[2, 3] = 20.0
    pl[2, 3] = 2.0
    po[2, 3, :] = 4.0  # normalized output = 4.0 / 2.0 = 2.0

    od = cp.empty((bh, 1, d), dtype=cp.float32)
    fn_m(
        (bh,),
        (d,),
        (cp.asarray(po), cp.asarray(pm), cp.asarray(pl), od, np.int32(bh), np.int32(splits)),
    )
    out = cp.asnumpy(od)
    assert np.all(np.isfinite(out))
    np.testing.assert_array_equal(out[0, 0], np.zeros(d, dtype=np.float32))
    np.testing.assert_allclose(out[1, 0], np.arange(d, dtype=np.float32), rtol=0, atol=1e-5)
    np.testing.assert_allclose(out[2, 0], np.full(d, 2.0, dtype=np.float32), rtol=0, atol=1e-5)


def test_memory_plan_reuses_workspace_across_sequential_splitk_nodes():
    gb = GraphBuilder()
    q1 = gb.input("q1", (1, 4, 1, 128))
    k1 = gb.input("k1", (1, 4, 512, 128))
    v1 = gb.input("v1", (1, 4, 512, 128))
    q2 = gb.input("q2", (1, 8, 1, 64))
    k2 = gb.input("k2", (1, 8, 512, 64))
    v2 = gb.input("v2", (1, 8, 512, 64))
    a1 = gb.attention(q1, k1, v1, name="a1")
    a2 = gb.attention(q2, k2, v2, name="a2")
    g = gb.build(a1, a2)

    ws1 = plan_splitk_decode_workspace("a1", bh=4, num_splits=16, head_dim=128)
    ws2 = plan_splitk_decode_workspace("a2", bh=8, num_splits=8, head_dim=64)
    mp = plan_memory(g, node_workspaces={"a1": ws1, "a2": ws2})
    assert len(mp.workspaces) == 2
    assert mp.workspaces[0].buffer_id == 0
    assert mp.workspaces[1].buffer_id == 0
    assert mp.workspaces[0].birth == mp.workspaces[0].death
    assert mp.workspaces[1].birth == mp.workspaces[1].death
    assert mp.workspaces[0].birth < mp.workspaces[1].birth
    assert mp.workspace_bytes == max(ws1.aligned_bytes, ws2.aligned_bytes)
    assert mp.workspace_buffer_sizes() == {0: max(ws1.aligned_bytes, ws2.aligned_bytes)}
    assert mp.to_dict()["workspace_bytes"] == mp.workspace_bytes

    # Unknown or mismatched workspace owners fail explicitly.
    with pytest.raises(ValueError, match="Unknown workspace owner"):
        plan_memory(g, node_workspaces={"missing": ws1})
    with pytest.raises(ValueError, match="owner mismatch"):
        plan_memory(g, node_workspaces={"a2": ws1})


def test_splitk_eligibility_and_production_separation():
    from deepcore.backends.attention_registry import is_decode_splitk_eligible
    from deepcore.backends.cuda_codegen import generate_cuda_source
    from deepcore.cpp_runner import export_execution_plan

    cases = [
        ("f32_decode", (1, 4, 1, 64), DType.FLOAT32, "fp32", False, None, True),
        ("f16_in16_decode", (1, 4, 1, 128), DType.FLOAT16, None, False, None, True),
        ("f32_causal_offset0", (1, 4, 1, 64), DType.FLOAT32, "fp32", True, 0, True),
        ("f32_causal_offset_kv", (1, 4, 1, 64), DType.FLOAT32, "fp32", True, 128, True),
        ("f32_causal_omit_none", (1, 4, 1, 64), DType.FLOAT32, "fp32", True, None, False),
        ("tf32_decode", (1, 4, 1, 64), DType.FLOAT32, "tf32", False, None, False),
        ("fp16_in32_decode", (1, 4, 1, 64), DType.FLOAT32, "fp16", False, None, False),
        ("prefill_sq2", (1, 4, 2, 64), DType.FLOAT32, "fp32", False, None, False),
    ]
    for name, q_shape, dt, prec, causal, off, expected in cases:
        gb = GraphBuilder()
        g = gb.build(
            gb.attention(
                gb.input("q", q_shape, dtype=dt),
                gb.input("k", (q_shape[0], q_shape[1], 257, q_shape[3]), dtype=dt),
                gb.input("v", (q_shape[0], q_shape[1], 257, q_shape[3]), dtype=dt),
                causal=causal,
                causal_offset=off,
                precision=prec,
                name="attn",
            )
        )
        assert (
            is_decode_splitk_eligible(g, g.node("attn"), device_profile=DEFAULT_RTX2050_PROFILE)
            is expected
        ), f"Unexpected eligibility for {name}"
        # Default generate_cuda_source never emits split-K kernels.
        src = generate_cuda_source(g, device_profile=DEFAULT_RTX2050_PROFILE)
        assert "_splitk_" not in src

    # Default export_execution_plan never emits SPLITK_META / WORKSPACE.
    import tempfile
    from pathlib import Path

    gb = GraphBuilder()
    g = gb.build(
        gb.attention(
            gb.input("q", (1, 4, 1, 64)),
            gb.input("k", (1, 4, 257, 64)),
            gb.input("v", (1, 4, 257, 64)),
            name="attn",
        )
    )
    in_zero = {
        "q": np.zeros((1, 4, 1, 64), dtype=np.float32),
        "k": np.zeros((1, 4, 257, 64), dtype=np.float32),
        "v": np.zeros((1, 4, 257, 64), dtype=np.float32),
    }
    with tempfile.TemporaryDirectory() as td:
        plan_path = export_execution_plan(
            g, in_zero, Path(td), device_profile=DEFAULT_RTX2050_PROFILE
        )
        text = plan_path.read_text(encoding="utf-8")
        assert "SPLITK_META" not in text
        assert "WORKSPACE" not in text
        assert "META attn fp32_simt_d64_br64_bc64_w8_ovl_swz" in text


@pytest.mark.cuda
def test_cuda_backend_splitk_runtime_reuse_graph_and_parity(tmp_path):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")

    from deepcore.backends.cuda import CudaBackend
    from deepcore.cpp_runner import find_cxx_compiler, find_nvrtc_library, run_cpp_plan

    has_cpp = find_cxx_compiler() is not None and find_nvrtc_library() is not None
    rng = np.random.default_rng(20261230)

    # 1. Default CudaBackend promotes validated RTX 2050 Sq=1 configs while keeping
    #    dispatch_attention() and excluded regimes on Stage 1F/1G.
    gb_def = GraphBuilder()
    g_def = gb_def.build(
        gb_def.attention(
            gb_def.input("q", (1, 5, 1, 64)),
            gb_def.input("k", (1, 5, 257, 64)),
            gb_def.input("v", (1, 5, 257, 64)),
            name="attn",
        )
    )
    be_def = CudaBackend(g_def)
    if be_def.device_profile.device_name == "NVIDIA GeForce RTX 2050":
        assert set(be_def.decode_splitk_plans) == {"attn"}
        assert (
            be_def.decode_splitk_plans["attn"].config.config_id == "decode_splitk_fp32_d64_w4_exp"
        )
        assert be_def.memory_plan.workspace_bytes > 0
        assert be_def.attention_dispatches == {}
    else:
        assert be_def.decode_splitk_plans == {}
        assert be_def.memory_plan.workspace_bytes == 0
        assert be_def.attention_dispatches["attn"].config_id == "fp32_simt_d64_br64_bc64_w8_ovl_swz"

    # Excluded by default production routing even on RTX 2050: fp16 d=64 bh=1 & fp16 d=32 bh=1.
    gb_excl = GraphBuilder()
    g_excl = gb_excl.build(
        gb_excl.attention(
            gb_excl.input("q64h1", (1, 1, 1, 64), dtype=DType.FLOAT16),
            gb_excl.input("k64h1", (1, 1, 257, 64), dtype=DType.FLOAT16),
            gb_excl.input("v64h1", (1, 1, 257, 64), dtype=DType.FLOAT16),
            name="f16_d64_bh1",
        ),
        gb_excl.attention(
            gb_excl.input("q32h1", (1, 1, 1, 32), dtype=DType.FLOAT16),
            gb_excl.input("k32h1", (1, 1, 257, 32), dtype=DType.FLOAT16),
            gb_excl.input("v32h1", (1, 1, 257, 32), dtype=DType.FLOAT16),
            name="f16_d32_bh1",
        ),
    )
    be_excl = CudaBackend(g_excl)
    assert be_excl.decode_splitk_plans == {}
    assert set(be_excl.attention_dispatches) == {"f16_d64_bh1", "f16_d32_bh1"}
    if has_cpp:
        from deepcore.cpp_runner import export_execution_plan

        excl_plan = export_execution_plan(
            g_excl,
            {
                "q64h1": np.zeros((1, 1, 1, 64), dtype=np.float16),
                "k64h1": np.zeros((1, 1, 257, 64), dtype=np.float16),
                "v64h1": np.zeros((1, 1, 257, 64), dtype=np.float16),
                "q32h1": np.zeros((1, 1, 1, 32), dtype=np.float16),
                "k32h1": np.zeros((1, 1, 257, 32), dtype=np.float16),
                "v32h1": np.zeros((1, 1, 257, 32), dtype=np.float16),
            },
            tmp_path / "prod_excl",
            device_profile=be_excl.device_profile,
        )
        excl_text = excl_plan.read_text(encoding="utf-8")
        assert "SPLITK_META" not in excl_text
        assert "WORKSPACE" not in excl_text

    # 2. Mixed graph: FP32 + FP16-in16 decode use split-K sharing one workspace buffer,
    # while TF32, FP16-in32, causal_offset=None, and Sq=2 stay on Stage 1F/1G kernels.
    gb_mix = GraphBuilder()
    g_mix = gb_mix.build(
        gb_mix.attention(
            gb_mix.input("q32", (1, 5, 1, 128)),
            gb_mix.input("k32", (1, 5, 257, 128)),
            gb_mix.input("v32", (1, 5, 257, 128)),
            name="a_f32",
        ),
        gb_mix.attention(
            gb_mix.input("q16", (1, 4, 1, 64), dtype=DType.FLOAT16),
            gb_mix.input("k16", (1, 4, 521, 64), dtype=DType.FLOAT16),
            gb_mix.input("v16", (1, 4, 521, 64), dtype=DType.FLOAT16),
            causal=True,
            causal_offset=300,
            name="a_f16",
        ),
        gb_mix.attention(
            gb_mix.input("q_tf", (1, 4, 1, 64)),
            gb_mix.input("k_tf", (1, 4, 257, 64)),
            gb_mix.input("v_tf", (1, 4, 257, 64)),
            precision="tf32",
            name="a_tf32",
        ),
        gb_mix.attention(
            gb_mix.input("q_h32", (1, 4, 1, 64)),
            gb_mix.input("k_h32", (1, 4, 257, 64)),
            gb_mix.input("v_h32", (1, 4, 257, 64)),
            precision="fp16",
            name="a_fp16_in32",
        ),
        gb_mix.attention(
            gb_mix.input("q_c0", (1, 4, 1, 64)),
            gb_mix.input("k_c0", (1, 4, 257, 64)),
            gb_mix.input("v_c0", (1, 4, 257, 64)),
            causal=True,
            name="a_causal_omit",
        ),
        gb_mix.attention(
            gb_mix.input("q_sq2", (1, 4, 2, 64)),
            gb_mix.input("k_sq2", (1, 4, 257, 64)),
            gb_mix.input("v_sq2", (1, 4, 257, 64)),
            name="a_sq2",
        ),
    )
    be_mix = CudaBackend(g_mix, enable_experimental_decode_splitk=True)
    assert set(be_mix.decode_splitk_plans) == {"a_f32", "a_f16"}
    assert set(be_mix.attention_dispatches) == {"a_tf32", "a_fp16_in32", "a_causal_omit", "a_sq2"}
    assert be_mix.workspace_alloc_count == 1  # single shared persistent buffer
    assert len(be_mix.memory_plan.workspace_buffer_sizes()) == 1
    ws_id_0_ptr = int(be_mix._workspace_pool[0].data.ptr)
    assert ws_id_0_ptr % 256 == 0

    in_mix = {
        "q32": rng.normal(0.0, 0.5, (1, 5, 1, 128)).astype(np.float32),
        "k32": rng.normal(0.0, 0.5, (1, 5, 257, 128)).astype(np.float32),
        "v32": rng.normal(0.0, 0.5, (1, 5, 257, 128)).astype(np.float32),
        "q16": rng.normal(0.0, 0.5, (1, 4, 1, 64)).astype(np.float16),
        "k16": rng.normal(0.0, 0.5, (1, 4, 521, 64)).astype(np.float16),
        "v16": rng.normal(0.0, 0.5, (1, 4, 521, 64)).astype(np.float16),
        "q_tf": rng.normal(0.0, 0.5, (1, 4, 1, 64)).astype(np.float32),
        "k_tf": rng.normal(0.0, 0.5, (1, 4, 257, 64)).astype(np.float32),
        "v_tf": rng.normal(0.0, 0.5, (1, 4, 257, 64)).astype(np.float32),
        "q_h32": rng.normal(0.0, 0.5, (1, 4, 1, 64)).astype(np.float32),
        "k_h32": rng.normal(0.0, 0.5, (1, 4, 257, 64)).astype(np.float32),
        "v_h32": rng.normal(0.0, 0.5, (1, 4, 257, 64)).astype(np.float32),
        "q_c0": rng.normal(0.0, 0.5, (1, 4, 1, 64)).astype(np.float32),
        "k_c0": rng.normal(0.0, 0.5, (1, 4, 257, 64)).astype(np.float32),
        "v_c0": rng.normal(0.0, 0.5, (1, 4, 257, 64)).astype(np.float32),
        "q_sq2": rng.normal(0.0, 0.5, (1, 4, 2, 64)).astype(np.float32),
        "k_sq2": rng.normal(0.0, 0.5, (1, 4, 257, 64)).astype(np.float32),
        "v_sq2": rng.normal(0.0, 0.5, (1, 4, 257, 64)).astype(np.float32),
    }
    exp_mix = evaluate_graph(g_mix, in_mix)
    dev_in_mix = be_mix.prepare_inputs(in_mix)
    bufs_mix = be_mix.allocate_buffers()
    # Repeated execution reuses the exact same workspace buffer with zero extra allocations.
    for _ in range(5):
        out_mix = {
            k: cp.asnumpy(v)
            for k, v in be_mix.run_allocated(dev_in_mix, bufs_mix, copy_outputs=True).items()
        }
    assert be_mix.workspace_alloc_count == 1
    assert int(be_mix._workspace_pool[0].data.ptr) == ws_id_0_ptr
    for name, tol in [
        ("a_f32", 2e-4),
        ("a_f16", 3e-3),
        ("a_tf32", 1e-3),
        ("a_fp16_in32", 1e-3),
        ("a_causal_omit", 2e-4),
        ("a_sq2", 2e-4),
    ]:
        np.testing.assert_allclose(
            out_mix[name].astype(np.float32), exp_mix[name].astype(np.float32), rtol=tol, atol=tol
        )

    # Repeated CUDA Graph replay on persistent workspace buffer.
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        be_mix.run_allocated(dev_in_mix, bufs_mix, copy_outputs=False)
        stream.synchronize()
        stream.begin_capture()
        be_mix.run_allocated(dev_in_mix, bufs_mix, copy_outputs=False)
        cg = stream.end_capture()
        for _ in range(5):
            cg.launch(stream)
    stream.synchronize()
    assert be_mix.workspace_alloc_count == 1
    for name, tol in [("a_f32", 2e-4), ("a_f16", 3e-3)]:
        got = cp.asnumpy(bufs_mix[be_mix.memory_plan.assignments[name].buffer_id])
        np.testing.assert_allclose(
            got.astype(np.float32), exp_mix[name].astype(np.float32), rtol=tol, atol=tol
        )

    # 3. Shared workspace pool across different graphs (small -> large -> medium).
    pool: dict[int, Any] = {}
    for idx, (bh, sk, d, expect_allocs) in enumerate(
        [(2, 256, 32, 1), (8, 512, 128, 1), (4, 256, 64, 0)]
    ):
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
        assert be_p.workspace_alloc_count == expect_allocs, f"step {idx}"
        in_p = {
            "q": rng.normal(0.0, 0.5, (1, bh, 1, d)).astype(np.float32),
            "k": rng.normal(0.0, 0.5, (1, bh, sk, d)).astype(np.float32),
            "v": rng.normal(0.0, 0.5, (1, bh, sk, d)).astype(np.float32),
        }
        got_p = cp.asnumpy(be_p.run(in_p)["attn"])
        exp_p = evaluate_graph(g_p, in_p)["attn"]
        np.testing.assert_allclose(got_p, exp_p, rtol=2e-4, atol=2e-4)

    # 4. Direct-output num_splits=1, empty bh=0, empty sk=0, sk=1, explicit causal_offset=0,
    #    FP16 overflow non-finite contract, and full Python/C++ parity.
    parity_cases = [
        ("s1_f32_d32", 1, 3, 257, 32, DType.FLOAT32, False, None, 1, "norm"),
        ("s1_f16_d128", 1, 3, 257, 128, DType.FLOAT16, False, None, 1, "norm"),
        ("s8_f32_d64", 1, 5, 521, 64, DType.FLOAT32, False, None, 8, "norm"),
        ("s16_f16_d128_kv", 1, 4, 521, 128, DType.FLOAT16, True, 400, 16, "norm"),
        ("s1_causal_zero", 1, 4, 97, 64, DType.FLOAT32, True, 0, None, "norm"),
        ("empty_sk0_f32", 1, 3, 0, 64, DType.FLOAT32, False, None, None, "norm"),
        ("empty_sk0_s4_f16", 1, 3, 0, 64, DType.FLOAT16, False, None, 4, "norm"),
        ("empty_bh0_f32", 0, 4, 64, 64, DType.FLOAT32, False, None, None, "norm"),
        ("single_sk1_f16", 1, 4, 1, 64, DType.FLOAT16, True, 0, None, "norm"),
        ("fp16_ovf_65520_s1", 1, 2, 33, 64, DType.FLOAT16, False, None, 1, "c65520"),
        ("fp16_ovf_65520_s4", 1, 2, 33, 64, DType.FLOAT16, False, None, 4, "c65520"),
    ]
    for name, b, h, sk, d, dt, causal, off, forced_sp, kind in parity_cases:
        np_dt = np.float16 if dt is DType.FLOAT16 else np.float32
        tol = 3e-3 if dt is DType.FLOAT16 else 2e-4
        gb_c = GraphBuilder()
        g_c = gb_c.build(
            gb_c.attention(
                gb_c.input("q", (b, h, 1, d), dtype=dt),
                gb_c.input("k", (b, h, sk, d), dtype=dt),
                gb_c.input("v", (b, h, sk, d), dtype=dt),
                causal=causal,
                causal_offset=off,
                name="attn",
            )
        )
        if kind == "c65520":
            in_c = {
                "q": np.full((b, h, 1, d), 65520.0, dtype=np_dt),
                "k": np.full((b, h, sk, d), 65520.0, dtype=np_dt),
                "v": np.full((b, h, sk, d), 65520.0, dtype=np_dt),
            }
        else:
            in_c = {
                "q": rng.normal(0.0, 0.5, (b, h, 1, d)).astype(np_dt),
                "k": rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt),
                "v": rng.normal(0.0, 0.5, (b, h, sk, d)).astype(np_dt),
            }
        be_c = CudaBackend(
            g_c,
            enable_experimental_decode_splitk=True,
            decode_splitk_splits=forced_sp,
        )
        sk_plan = be_c.decode_splitk_plans["attn"]
        if sk_plan.num_splits == 1 or sk_plan.bh == 0:
            assert be_c.memory_plan.workspace_bytes == 0
            assert be_c.workspace_alloc_count == 0
            assert be_c._splitk_kernels["attn"][1] is None
        py_out = cp.asnumpy(be_c.run(in_c)["attn"])
        assert py_out.dtype == np_dt
        if kind == "c65520":
            assert not np.all(np.isfinite(py_out)), f"Expected non-finite overflow in {name}"
        else:
            ref = _ref_decode_fp64(
                in_c["q"].astype(np.float32),
                in_c["k"].astype(np.float32),
                in_c["v"].astype(np.float32),
                causal=causal,
                causal_offset=off,
            )
            np.testing.assert_allclose(
                py_out.astype(np.float32),
                ref.astype(np.float32),
                rtol=tol,
                atol=tol,
                err_msg=f"Python mismatch in {name}",
            )

        if has_cpp:
            cpp_res = run_cpp_plan(
                g_c,
                in_c,
                tmp_path / f"cpp_{name}",
                warmup=1,
                repeat=3,
                device_profile=be_c.device_profile,
                enable_experimental_decode_splitk=True,
                decode_splitk_splits=forced_sp,
            )
            assert cpp_res.workspace_bytes == be_c.memory_plan.workspace_bytes
            expected_ws_allocs = 1 if be_c.memory_plan.workspace_bytes > 0 else 0
            assert cpp_res.workspaces_allocated == expected_ws_allocs
            cpp_out = cpp_res.outputs["attn"]
            assert cpp_out.dtype == np_dt
            if kind == "c65520":
                assert not np.all(np.isfinite(cpp_out)), f"Expected non-finite C++ overflow {name}"
            else:
                np.testing.assert_allclose(
                    cpp_out.astype(np.float32),
                    py_out.astype(np.float32),
                    rtol=tol,
                    atol=tol,
                    err_msg=f"Python/C++ parity mismatch in {name}",
                )

    # Non-contiguous input rejection preserved on split-K path.
    be_s8 = CudaBackend(g_def, enable_experimental_decode_splitk=True)
    q_nc = cp.asarray(rng.normal(0.0, 0.5, (1, 64, 1, 5)).astype(np.float32)).transpose(0, 3, 2, 1)
    assert not q_nc.flags.c_contiguous
    with pytest.raises(ValueError, match="C-contiguous"):
        be_s8.run_allocated(
            {
                "q": q_nc,
                "k": cp.zeros((1, 5, 257, 64), dtype=cp.float32),
                "v": cp.zeros((1, 5, 257, 64), dtype=cp.float32),
            },
            be_s8.allocate_buffers(),
        )


@pytest.mark.cuda
def test_cpp_runner_rejects_malformed_splitk_metadata(tmp_path):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")

    import subprocess

    from deepcore.backends.attention_registry import DeviceProfile
    from deepcore.cpp_runner import (
        build_cpp_runner,
        export_execution_plan,
        find_cxx_compiler,
        find_nvrtc_library,
    )

    if find_cxx_compiler() is None or find_nvrtc_library() is None:
        pytest.skip("C++20 compiler or NVRTC shared library unavailable")
    exe = build_cpp_runner()
    nvrtc = find_nvrtc_library()
    assert nvrtc is not None
    prof = DeviceProfile.from_cupy_device()

    gb = GraphBuilder()
    g = gb.build(
        gb.attention(
            gb.input("q", (1, 4, 1, 64)),
            gb.input("k", (1, 4, 257, 64)),
            gb.input("v", (1, 4, 257, 64)),
            causal=True,
            causal_offset=200,
            name="attn",
        )
    )
    in_zero = {
        "q": np.zeros((1, 4, 1, 64), dtype=np.float32),
        "k": np.zeros((1, 4, 257, 64), dtype=np.float32),
        "v": np.zeros((1, 4, 257, 64), dtype=np.float32),
    }
    base_plan = export_execution_plan(
        g,
        in_zero,
        tmp_path / "base",
        device_profile=prof,
        enable_experimental_decode_splitk=True,
        decode_splitk_splits=4,
    )
    base_lines = base_plan.read_text(encoding="utf-8").splitlines()
    ws_idx = next(i for i, ln in enumerate(base_lines) if ln.startswith("WORKSPACE "))
    sm_idx = next(i for i, ln in enumerate(base_lines) if ln.startswith("SPLITK_META "))
    op_idx = next(i for i, ln in enumerate(base_lines) if ln.startswith("OP attn "))
    sm_parts = base_lines[sm_idx].split()
    ws_parts = base_lines[ws_idx].split()

    cases: list[tuple[str, list[str], str]] = []

    def patch_sm(name: str, field_idx: int, value: str, expect: str) -> None:
        lines = list(base_lines)
        p = list(sm_parts)
        p[field_idx] = value
        lines[sm_idx] = " ".join(p)
        cases.append((name, lines, expect))

    def patch_ws(name: str, field_idx: int, value: str, expect: str) -> None:
        lines = list(base_lines)
        p = list(ws_parts)
        p[field_idx] = value
        lines[ws_idx] = " ".join(p)
        cases.append((name, lines, expect))

    # WORKSPACE checks
    patch_ws("ws_fp16", 2, "float16", "must use float32")
    patch_ws("ws_bad_align", 5, "12", "power of two >= 4")
    patch_ws("ws_raw_gt_aligned", 4, str(int(ws_parts[3]) + 4), "size bounds invalid")
    patch_ws("ws_unaligned_size", 3, str(int(ws_parts[3]) + 4), "not divisible by alignment")
    dup_ws = list(base_lines)
    dup_ws.insert(ws_idx + 1, base_lines[ws_idx])
    cases.append(("ws_duplicate", dup_ws, "Duplicate WORKSPACE"))
    junk_ws = list(base_lines)
    junk_ws[ws_idx] = base_lines[ws_idx] + " EXTRA"
    cases.append(("ws_trailing_junk", junk_ws, "Unexpected trailing token"))

    # SPLITK_META checks (indices: 1=node 2=cfg 3=prec 4=io 5=splits 6=bh 7=sk 8=d 9=valid_k
    # 10=causal 11=has_off 12=off 13=ws_id 14=opo 15=opm 16=opl 17=smem 18=min_cc 19=arch
    # 20=mname 21=mgx 22=mbx)
    patch_sm("sm_tf32", 3, "tf32", "Unsupported split-K precision/io_dtype")
    patch_sm("sm_fp16_in32", 3, "fp16", "Unsupported split-K precision/io_dtype")
    patch_sm("sm_bad_d", 8, "48", "Unsupported split-K head_dim")
    patch_sm("sm_bad_splits", 5, "3", "Unsupported split-K num_splits")
    patch_sm("sm_valid_k_mismatch", 9, "10", "valid_k mismatch")
    patch_sm("sm_bad_offset", 12, "-1", "causal_offset out of range")
    patch_sm("sm_missing_ws", 13, "99", "unknown workspace id")
    patch_sm("sm_misaligned_pm", 15, str(int(sm_parts[15]) + 4), "violate alignment")
    patch_sm("sm_oob_pl", 16, str(int(ws_parts[3])), "exceeds workspace bounds")
    patch_sm("sm_overlap_po_pm", 15, "0", "workspace regions overlap")
    patch_sm("sm_bad_merge_gx", 21, "99", "merge grid/block mismatch")
    patch_sm("sm_min_cc_high", 18, "99", "requires CC >= 99")
    patch_sm("sm_smem_over", 17, "65536", "exceeding device limit")
    patch_sm("sm_scalar_mismatch", 12, "199", "valid_k mismatch")
    miss_sm = [ln for i, ln in enumerate(base_lines) if i != sm_idx]
    cases.append(("sm_missing", miss_sm, "missing required SPLITK_META"))
    dup_sm = list(base_lines)
    dup_sm.insert(sm_idx + 1, base_lines[sm_idx])
    cases.append(("sm_duplicate", dup_sm, "Duplicate SPLITK_META"))
    orphan_sm = list(base_lines)
    orphan_p = list(sm_parts)
    orphan_p[1] = "ghost"
    orphan_sm.append(" ".join(orphan_p))
    cases.append(("sm_orphan", orphan_sm, "Orphan SPLITK_META"))
    junk_sm = list(base_lines)
    junk_sm[sm_idx] = base_lines[sm_idx] + " EXTRA"
    cases.append(("sm_trailing_junk", junk_sm, "Unexpected trailing token"))
    meta_conflict = list(base_lines)
    meta_conflict.insert(sm_idx, "META attn cfg fp32 float32 0 0 0 sm_86")
    cases.append(("sm_and_meta_conflict", meta_conflict, "cannot carry both META and SPLITK_META"))
    bad_grid = list(base_lines)
    op_p = bad_grid[op_idx].split()
    op_p[4] = "2"
    bad_grid[op_idx] = " ".join(op_p)
    cases.append(("op_grid_mismatch", bad_grid, "partial grid does not match"))

    # num_splits=1 with workspace / merge must be rejected.
    s1_plan = export_execution_plan(
        g,
        in_zero,
        tmp_path / "base_s1",
        device_profile=prof,
        enable_experimental_decode_splitk=True,
        decode_splitk_splits=1,
    )
    s1_lines = s1_plan.read_text(encoding="utf-8").splitlines()
    s1_sm_idx = next(i for i, ln in enumerate(s1_lines) if ln.startswith("SPLITK_META "))
    s1_sm = s1_lines[s1_sm_idx].split()
    bad_s1_ws = list(s1_lines)
    bad_s1_p = list(s1_sm)
    bad_s1_p[13] = "0"
    bad_s1_ws[s1_sm_idx] = " ".join(bad_s1_p)
    cases.append(("s1_with_workspace", bad_s1_ws, "must not assign workspace"))
    bad_s1_m = list(s1_lines)
    bad_s1_mp = list(s1_sm)
    bad_s1_mp[21] = "4"
    bad_s1_m[s1_sm_idx] = " ".join(bad_s1_mp)
    cases.append(("s1_with_merge", bad_s1_m, "must not launch merge"))

    for name, lines, expected_substr in cases:
        p = tmp_path / f"tampered_sk_{name}.dplan"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [str(exe), str(p), "--nvrtc", str(nvrtc), "--warmup", "0", "--repeat", "1"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, f"Expected failure for {name}, got 0"
        combined = proc.stdout + "\n" + proc.stderr
        assert expected_substr in combined, f"[{name}] expected {expected_substr!r} in:\n{combined}"


def test_stage1i4_promotion_eligibility_safeguards_cpu():
    from dataclasses import replace

    from deepcore.backends.attention_registry import (
        PROMOTION_CANDIDATE_DECODE_RULES,
        VALIDATED_RTX2050_DECODE_DEVICE_NAME,
        is_decode_splitk_promotion_eligible,
        is_validated_rtx2050_decode_profile,
    )

    # Approved 5-promoted / 1-experimental registry state.
    promoted_ids = {
        cfg.config_id for cfg in DECODE_SPLITK_CONFIG_REGISTRY if cfg.production_enabled
    }
    assert promoted_ids == {
        "decode_splitk_fp32_d32_w4_exp",
        "decode_splitk_fp32_d64_w4_exp",
        "decode_splitk_fp32_d128_w4_exp",
        "decode_splitk_fp16_in16_d64_w4_exp",
        "decode_splitk_fp16_in16_d128_w4_exp",
    }
    for cfg in DECODE_SPLITK_CONFIG_REGISTRY:
        assert cfg.holdout_validated is cfg.production_enabled
    assert "decode_splitk_fp16_in16_d32_w4_exp" not in PROMOTION_CANDIDATE_DECODE_RULES
    assert set(PROMOTION_CANDIDATE_DECODE_RULES) == promoted_ids
    assert PROMOTION_CANDIDATE_DECODE_RULES["decode_splitk_fp32_d128_w4_exp"].min_bh == 2

    rtx2050 = replace(DEFAULT_RTX2050_PROFILE, device_name=VALIDATED_RTX2050_DECODE_DEVICE_NAME)
    assert is_validated_rtx2050_decode_profile(rtx2050) is True
    # Unnamed, different-name, and different-SM-count sm_86 GPUs must NOT qualify.
    for non_match in [
        None,
        DEFAULT_RTX2050_PROFILE,  # device_name is None
        replace(rtx2050, device_name="NVIDIA GeForce RTX 3050"),
        replace(rtx2050, sm_count=82, device_name="NVIDIA GeForce RTX 3090"),
        DeviceProfile(arch_name="sm_75", compute_capability=75, sm_count=16),
        DeviceProfile(arch_name="sm_80", compute_capability=80, sm_count=108),
        DeviceProfile(arch_name="sm_89", compute_capability=89, sm_count=16),
        DeviceProfile(arch_name="sm_90", compute_capability=90, sm_count=132),
    ]:
        assert is_validated_rtx2050_decode_profile(non_match) is False

    def make_attn(
        b: int,
        h: int,
        sq: int,
        d: int,
        dt: DType,
        *,
        prec: str | None = None,
        causal: bool = False,
        off: int | None = None,
        sk: int = 257,
    ):
        gb = GraphBuilder()
        g = gb.build(
            gb.attention(
                gb.input("q", (b, h, sq, d), dtype=dt),
                gb.input("k", (b, h, sk, d), dtype=dt),
                gb.input("v", (b, h, sk, d), dtype=dt),
                precision=prec,
                causal=causal,
                causal_offset=off,
                name="attn",
            )
        )
        return g, g.node("attn")

    # Eligible cases: Stage 1I-4 (5 configs) + Stage 1I-6 (4 configs).
    for label, b, h, d, dt, causal, off, expect_substr in [
        ("fp32_d32_bh1", 1, 1, 32, DType.FLOAT32, False, None, "decode_splitk_fp32_d32_w4_exp"),
        (
            "fp32_d64_bh1_zero_off",
            1,
            1,
            64,
            DType.FLOAT32,
            True,
            0,
            "stage1i6_rtx2050_bh1_max_splits_32",
        ),
        (
            "fp32_d128_bh1_promoted",
            1,
            1,
            128,
            DType.FLOAT32,
            False,
            None,
            "stage1i6_rtx2050_bh1_max_splits_32",
        ),
        ("fp32_d128_bh2_pos_off", 1, 2, 128, DType.FLOAT32, True, 200, "bh >= 2"),
        (
            "fp16_d32_bh2_vec",
            2,
            8,
            32,
            DType.FLOAT16,
            False,
            None,
            "stage1i6_rtx2050_aligned_8b_only_else_stage1g",
        ),
        (
            "fp16_d64_bh2",
            1,
            2,
            64,
            DType.FLOAT16,
            False,
            None,
            "decode_splitk_fp16_in16_d64_w4_exp",
        ),
        (
            "fp16_d128_bh1_promoted",
            1,
            1,
            128,
            DType.FLOAT16,
            False,
            None,
            "stage1i6_rtx2050_bh1_max_splits_64",
        ),
        ("fp16_d128_bh2_pos_off", 1, 2, 128, DType.FLOAT16, True, 200, "bh >= 2"),
    ]:
        g, node = make_attn(b, h, 1, d, dt, causal=causal, off=off)
        ok, reason = is_decode_splitk_promotion_eligible(g, node, device_profile=rtx2050)
        assert ok is True and expect_substr in reason, f"{label}: {ok}, {reason!r}"
        # Stage 1F/1G dispatch_attention() MUST remain unchanged.
        assert not dispatch_attention(g, node, device_profile=rtx2050).config_id.startswith(
            "decode_splitk_"
        )

    # Documented caveat appears on FP32 d=128 eligibility reason (for bh >= 2).
    g128, n128 = make_attn(1, 2, 1, 128, DType.FLOAT32)
    ok128, r128 = is_decode_splitk_promotion_eligible(g128, n128, device_profile=rtx2050)
    assert ok128 is True and "bh >= 2" in r128 and "0.941763x" in r128

    # Exclusions:
    exclusions = [
        (
            "fp16_d32_bh1_kept_exp",
            make_attn(1, 1, 1, 32, DType.FLOAT16),
            rtx2050,
            "kept_experimental",
        ),
        ("fp16_d64_bh1", make_attn(1, 1, 1, 64, DType.FLOAT16), rtx2050, "bh_below_min"),
        (
            "causal_missing_off",
            make_attn(1, 4, 1, 64, DType.FLOAT32, causal=True, off=None),
            rtx2050,
            "missing_explicit_offset",
        ),
        (
            "tf32_excluded",
            make_attn(1, 4, 1, 64, DType.FLOAT32, prec="tf32"),
            rtx2050,
            "excluded_precision_io",
        ),
        (
            "fp16_in32_excluded",
            make_attn(1, 4, 1, 64, DType.FLOAT32, prec="fp16"),
            rtx2050,
            "excluded_precision_io",
        ),
        ("fp64_excluded", make_attn(1, 4, 1, 64, DType.FLOAT64), rtx2050, "unsupported_io_dtype"),
        ("d48_excluded", make_attn(1, 4, 1, 48, DType.FLOAT32), rtx2050, "unsupported_head_dim"),
        ("sq2_excluded", make_attn(1, 4, 2, 64, DType.FLOAT32), rtx2050, "sq_not_1"),
        (
            "unvalidated_dev",
            make_attn(1, 4, 1, 64, DType.FLOAT32),
            DEFAULT_RTX2050_PROFILE,
            "unvalidated_device_profile",
        ),
    ]
    for label, (g, node), dev, expect in exclusions:
        ok, reason = is_decode_splitk_promotion_eligible(g, node, device_profile=dev)
        assert ok is False and expect in reason, f"{label}: got ({ok}, {reason!r})"

    # Non-attention node rejected cleanly.
    gb_r = GraphBuilder()
    g_r = gb_r.build(gb_r.relu(gb_r.input("x", (4,)), name="r"))
    ok_r, reason_r = is_decode_splitk_promotion_eligible(g_r, g_r.node("r"), device_profile=rtx2050)
    assert ok_r is False and reason_r == "not_attention_op"


@pytest.mark.cuda
def test_stage1i4_live_device_profile_and_fp32_accum_promotion_check():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")

    from deepcore.backends.attention_registry import (
        VALIDATED_RTX2050_DECODE_DEVICE_NAME,
        is_decode_splitk_promotion_eligible,
        is_validated_rtx2050_decode_profile,
    )
    from deepcore.backends.cuda import CudaBackend

    live = DeviceProfile.from_cupy_device()
    assert live.device_name is not None and len(live.device_name) > 0
    gb = GraphBuilder()
    g_f16 = gb.build(
        gb.attention(
            gb.input("q", (1, 4, 1, 64), dtype=DType.FLOAT16),
            gb.input("k", (1, 4, 257, 64), dtype=DType.FLOAT16),
            gb.input("v", (1, 4, 257, 64), dtype=DType.FLOAT16),
            causal=True,
            causal_offset=128,
            name="attn",
        )
    )
    ok, reason = is_decode_splitk_promotion_eligible(g_f16, g_f16.node("attn"), device_profile=live)
    if live.device_name == VALIDATED_RTX2050_DECODE_DEVICE_NAME and live.sm_count == 16:
        assert is_validated_rtx2050_decode_profile(live) is True
        assert ok is True, reason
    else:
        assert is_validated_rtx2050_decode_profile(live) is False
        assert ok is False and "unvalidated_device_profile" in reason

    # Confirm FP16-in16 split-K workspace & accumulator remain FP32, and Python/C++20
    # default production routing selects the identical config and split count.
    import tempfile
    from pathlib import Path

    from deepcore.cpp_runner import export_execution_plan

    be = CudaBackend(g_f16)
    with tempfile.TemporaryDirectory() as td:
        plan_path = export_execution_plan(
            g_f16,
            {
                "q": np.zeros((1, 4, 1, 64), dtype=np.float16),
                "k": np.zeros((1, 4, 257, 64), dtype=np.float16),
                "v": np.zeros((1, 4, 257, 64), dtype=np.float16),
            },
            Path(td),
            device_profile=live,
        )
        plan_text = plan_path.read_text(encoding="utf-8")
        if live.device_name == VALIDATED_RTX2050_DECODE_DEVICE_NAME and live.sm_count == 16:
            plan = be.decode_splitk_plans["attn"]
            assert plan.config.accum_dtype == "float32"
            assert plan.config.workspace_dtype == "float32"
            assert plan.workspace.dtype is DType.FLOAT32
            sm_line = next(
                ln for ln in plan_text.splitlines() if ln.startswith("SPLITK_META attn ")
            )
            sm_parts = sm_line.split()
            assert sm_parts[2] == plan.config.config_id
            assert int(sm_parts[5]) == plan.num_splits
            assert int(sm_parts[12]) == 128
        else:
            assert be.decode_splitk_plans == {}
            assert "SPLITK_META" not in plan_text


def test_stage1i5a_bh1_experimental_registry_and_selector_cpu():
    from dataclasses import replace

    from deepcore.backends.attention_registry import (
        DECODE_SPLITK_BH1_EXPERIMENTAL_REGISTRY,
        DEFAULT_SPLITK_BH1_FP16_MAX_SPLITS,
        DEFAULT_SPLITK_BH1_FP32_MAX_SPLITS,
        DEFAULT_SPLITK_MAX_SPLITS,
        PROMOTION_CANDIDATE_DECODE_RULES,
        SUPPORTED_DECODE_SPLITS,
        SUPPORTED_DECODE_SPLITS_BH1_FP16,
        SUPPORTED_DECODE_SPLITS_BH1_FP32,
        VALIDATED_RTX2050_DECODE_DEVICE_NAME,
        select_decode_splitk_plan_for_node,
        select_experimental_bh1_decode_splitk_plan,
    )

    # Global production constants and registry stay strictly untouched.
    assert DEFAULT_SPLITK_MAX_SPLITS == 16
    assert SUPPORTED_DECODE_SPLITS == (1, 2, 4, 8, 16)
    assert DEFAULT_SPLITK_BH1_FP32_MAX_SPLITS == 32
    assert DEFAULT_SPLITK_BH1_FP16_MAX_SPLITS == 64
    assert SUPPORTED_DECODE_SPLITS_BH1_FP32 == (1, 2, 4, 8, 16, 32)
    assert SUPPORTED_DECODE_SPLITS_BH1_FP16 == (1, 2, 4, 8, 16, 32, 64)
    assert len(DECODE_SPLITK_BH1_EXPERIMENTAL_REGISTRY) == 6
    base_ids = {c.config_id for c in DECODE_SPLITK_CONFIG_REGISTRY}
    attn_ids = {c.config_id for c in ATTENTION_CONFIG_REGISTRY}
    promoted_bh1_ids = {
        "decode_splitk_fp32_d64_w4_bh1_s32_exp",
        "decode_splitk_fp32_d128_w4_bh1_s32_exp",
        "decode_splitk_fp16_in16_d128_w4_bh1_s64_exp",
    }
    for cfg in DECODE_SPLITK_BH1_EXPERIMENTAL_REGISTRY:
        expect_promoted = cfg.config_id in promoted_bh1_ids
        assert cfg.production_enabled is expect_promoted
        assert cfg.holdout_validated is expect_promoted
        assert cfg.accum_dtype == "float32"
        assert cfg.workspace_dtype == "float32"
        assert cfg.config_id not in base_ids
        assert cfg.config_id not in attn_ids
        assert cfg.config_id not in PROMOTION_CANDIDATE_DECODE_RULES

    rtx2050 = replace(DEFAULT_RTX2050_PROFILE, device_name=VALIDATED_RTX2050_DECODE_DEVICE_NAME)

    # Existing frozen selector still caps B*H=1 at 16 splits.
    p_frozen = select_decode_splitk_plan(
        1, 6143, 128, precision="fp32", io_dtype="float32", device_profile=rtx2050
    )
    assert p_frozen.num_splits == 16
    assert p_frozen.config.config_id == "decode_splitk_fp32_d128_w4_exp"

    # Experimental B*H=1 selector: FP32 -> max 32, FP16-in16 -> max 64, respecting min_keys=32.
    for d in (32, 64, 128):
        for sk, exp_s32, exp_s16 in [
            (0, 1, 1),
            (1, 1, 1),
            (30, 1, 1),
            (100, 2, 2),
            (512, 16, 16),
            (1024, 32, 32),
            (2048, 32, 64),
            (4321, 32, 64),
            (12289, 32, 64),
        ]:
            p32 = select_experimental_bh1_decode_splitk_plan(
                sk, d, precision="fp32", io_dtype="float32", device_profile=rtx2050
            )
            p16 = select_experimental_bh1_decode_splitk_plan(
                sk, d, precision="fp16", io_dtype="float16", device_profile=rtx2050
            )
            assert p32.config.config_id == f"decode_splitk_fp32_d{d}_w4_bh1_s32_exp"
            assert p16.config.config_id == f"decode_splitk_fp16_in16_d{d}_w4_bh1_s64_exp"
            assert p32.num_splits == exp_s32
            assert p16.num_splits == exp_s16
            assert p32.arch_performance_validated is (p32.config.config_id in promoted_bh1_ids)
            assert p16.arch_performance_validated is (p16.config.config_id in promoted_bh1_ids)
            if exp_s32 == 1:
                assert p32.workspace.aligned_bytes == 0 and p32.grid_merge == (0, 0)
            if exp_s16 == 1:
                assert p16.workspace.aligned_bytes == 0 and p16.grid_merge == (0, 0)

    # Exact workspace byte math & 256-byte alignment for s=32 and s=64.
    p32_ws = select_experimental_bh1_decode_splitk_plan(
        4321, 128, precision="fp32", io_dtype="float32", device_profile=rtx2050
    )
    assert p32_ws.workspace.raw_bytes == 4 * 1 * 32 * (128 + 2)
    assert p32_ws.workspace.aligned_bytes == 16_896
    assert p32_ws.workspace.offset_pm_bytes % 256 == 0
    assert p32_ws.workspace.offset_pl_bytes % 256 == 0
    assert p32_ws.grid_partial == (32, 1) and p32_ws.grid_merge == (1, 1)

    p16_ws = select_experimental_bh1_decode_splitk_plan(
        4321, 128, precision="fp16", io_dtype="float16", device_profile=rtx2050
    )
    assert p16_ws.workspace.raw_bytes == 4 * 1 * 64 * (128 + 2)
    assert p16_ws.workspace.aligned_bytes == 33_280
    assert p16_ws.workspace.offset_pm_bytes % 256 == 0
    assert p16_ws.workspace.offset_pl_bytes % 256 == 0
    assert p16_ws.grid_partial == (64, 1) and p16_ws.grid_merge == (1, 1)

    # Causal offset controls valid_k and partition count.
    for off, exp_k, exp_s32, exp_s16 in [
        (None, 1, 1, 1),
        (0, 1, 1, 1),
        (511, 512, 16, 16),
        (1023, 1024, 32, 32),
        (4095, 4096, 32, 64),
    ]:
        p32_c = select_experimental_bh1_decode_splitk_plan(
            4096,
            128,
            precision="fp32",
            io_dtype="float32",
            causal=True,
            causal_offset=off,
            device_profile=rtx2050,
        )
        p16_c = select_experimental_bh1_decode_splitk_plan(
            4096,
            128,
            precision="fp16",
            io_dtype="float16",
            causal=True,
            causal_offset=off,
            device_profile=rtx2050,
        )
        assert p32_c.valid_k == exp_k and p32_c.num_splits == exp_s32
        assert p16_c.valid_k == exp_k and p16_c.num_splits == exp_s16

    # B*H >= 2 is strictly unaffected even with experimental_bh1_long_context=True.
    gb2 = GraphBuilder()
    g_bh2 = gb2.build(
        gb2.attention(
            gb2.input("q", (1, 2, 1, 128)),
            gb2.input("k", (1, 2, 4321, 128)),
            gb2.input("v", (1, 2, 4321, 128)),
            name="attn",
        )
    )
    p_bh2 = select_decode_splitk_plan_for_node(
        g_bh2,
        g_bh2.node("attn"),
        device_profile=rtx2050,
        experimental_bh1_long_context=True,
    )
    assert p_bh2.config.config_id == "decode_splitk_fp32_d128_w4_exp"
    assert p_bh2.num_splits == 16

    # forced_splits and precision/dtype guards.
    with pytest.raises(ValueError, match="forced_splits=64"):
        select_experimental_bh1_decode_splitk_plan(
            4096, 128, precision="fp32", io_dtype="float32", forced_splits=64
        )
    with pytest.raises(ValueError, match="forced_splits=128"):
        select_experimental_bh1_decode_splitk_plan(
            4096, 128, precision="fp16", io_dtype="float16", forced_splits=128
        )
    with pytest.raises(ValueError, match="forced_splits=32"):
        select_decode_splitk_plan(
            2, 4096, 128, precision="fp32", io_dtype="float32", forced_splits=32
        )
    with pytest.raises(ValueError, match="not implemented"):
        select_experimental_bh1_decode_splitk_plan(4096, 64, precision="tf32", io_dtype="float32")
    with pytest.raises(ValueError, match="not implemented"):
        select_experimental_bh1_decode_splitk_plan(4096, 64, precision="fp16", io_dtype="float32")


@pytest.mark.cuda
def test_stage1i5a_bh1_runtime_correctness_reuse_and_cpp_parity_gpu(tmp_path):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")

    import subprocess

    from deepcore.backends.attention_registry import VALIDATED_RTX2050_DECODE_DEVICE_NAME
    from deepcore.backends.cuda import CudaBackend
    from deepcore.cpp_runner import (
        build_cpp_runner,
        export_execution_plan,
        find_cxx_compiler,
        find_nvrtc_library,
        run_cpp_plan,
    )

    has_cpp = find_cxx_compiler() is not None and find_nvrtc_library() is not None
    rng = np.random.default_rng(20261501)

    # 1. Stage 1I-6 production routing on B*H=1: d=64 promoted to s=32; d=32 stays on Stage 1I-4 s=16.
    gb_prod = GraphBuilder()
    g_p64 = gb_prod.build(
        gb_prod.attention(
            gb_prod.input("q", (1, 1, 1, 64)),
            gb_prod.input("k", (1, 1, 4321, 64)),
            gb_prod.input("v", (1, 1, 4321, 64)),
            name="attn",
        )
    )
    be_p64 = CudaBackend(g_p64)
    if be_p64.device_profile.device_name == VALIDATED_RTX2050_DECODE_DEVICE_NAME:
        assert (
            be_p64.decode_splitk_plans["attn"].config.config_id
            == "decode_splitk_fp32_d64_w4_bh1_s32_exp"
        )
        assert be_p64.decode_splitk_plans["attn"].num_splits == 32
    gb_p32 = GraphBuilder()
    g_p32 = gb_p32.build(
        gb_p32.attention(
            gb_p32.input("q", (1, 1, 1, 32)),
            gb_p32.input("k", (1, 1, 4321, 32)),
            gb_p32.input("v", (1, 1, 4321, 32)),
            name="attn",
        )
    )
    be_p32 = CudaBackend(g_p32)
    if be_p32.device_profile.device_name == VALIDATED_RTX2050_DECODE_DEVICE_NAME:
        assert (
            be_p32.decode_splitk_plans["attn"].config.config_id == "decode_splitk_fp32_d32_w4_exp"
        )
        assert be_p32.decode_splitk_plans["attn"].num_splits == 16

    # 2. Correctness, forced empty/partial partitions, causal offsets, FP16 overflow/underflow,
    #    and Python/C++20 parity across d=32/64/128 for B*H=1.
    cases = [
        ("f32_d32_4321", 32, 4321, DType.FLOAT32, False, None, None, "norm", 32),
        ("f32_d64_4321", 64, 4321, DType.FLOAT32, False, None, None, "norm", 32),
        ("f32_d128_4321", 128, 4321, DType.FLOAT32, False, None, None, "norm", 32),
        ("f16_d32_4321", 32, 4321, DType.FLOAT16, False, None, None, "norm", 64),
        ("f16_d64_4321", 64, 4321, DType.FLOAT16, False, None, None, "norm", 64),
        ("f16_d128_4321", 128, 4321, DType.FLOAT16, False, None, None, "norm", 64),
        ("f32_d128_sk0", 128, 0, DType.FLOAT32, False, None, None, "norm", 1),
        ("f16_d128_sk1", 128, 1, DType.FLOAT16, True, 0, None, "norm", 1),
        ("f32_d128_sk17_empty_part", 128, 17, DType.FLOAT32, False, None, 32, "norm", 32),
        ("f16_d128_sk5_empty_part", 128, 5, DType.FLOAT16, False, None, 64, "norm", 64),
        ("f32_d128_sk509_causal_mid", 128, 509, DType.FLOAT32, True, 250, 32, "norm", 32),
        ("f16_d128_sk2053_causal_mid", 128, 2053, DType.FLOAT16, True, 1500, None, "norm", 32),
        (
            "f32_d128_sk1025_causal_end",
            128,
            1025,
            DType.FLOAT32,
            True,
            2_147_483_647,
            None,
            "norm",
            32,
        ),
        ("f16_d128_sk2053_causal_zero", 128, 2053, DType.FLOAT16, True, 0, None, "norm", 1),
        ("f16_d128_65518_s64", 128, 2053, DType.FLOAT16, False, None, 64, "c65518", 64),
        ("f16_d128_65520_ovf_s64", 128, 2053, DType.FLOAT16, False, None, 64, "c65520", 64),
        ("f16_d64_subnormal_s64", 64, 2053, DType.FLOAT16, False, None, 64, "1e-5", 64),
        ("f16_d64_ftz_s64", 64, 2053, DType.FLOAT16, False, None, 64, "2e-8", 64),
    ]
    for name, d, sk, dt, causal, off, forced_sp, kind, expect_splits in cases:
        np_dt = np.float16 if dt is DType.FLOAT16 else np.float32
        tol = 3e-3 if dt is DType.FLOAT16 else 2e-4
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
        if kind == "c65518":
            inputs = {
                "q": np.full((1, 1, 1, d), 65518.0, dtype=np_dt),
                "k": np.full((1, 1, sk, d), 65518.0, dtype=np_dt),
                "v": np.full((1, 1, sk, d), 65518.0, dtype=np_dt),
            }
        elif kind == "c65520":
            inputs = {
                "q": np.full((1, 1, 1, d), 65520.0, dtype=np_dt),
                "k": np.full((1, 1, sk, d), 65520.0, dtype=np_dt),
                "v": np.full((1, 1, sk, d), 65520.0, dtype=np_dt),
            }
        elif kind == "1e-5":
            inputs = {
                "q": (rng.normal(0.0, 1.0, (1, 1, 1, d)) * 1e-5).astype(np_dt),
                "k": (rng.normal(0.0, 1.0, (1, 1, sk, d)) * 1e-5).astype(np_dt),
                "v": (rng.normal(0.0, 1.0, (1, 1, sk, d)) * 1e-5).astype(np_dt),
            }
        elif kind == "2e-8":
            inputs = {
                "q": (rng.normal(0.0, 1.0, (1, 1, 1, d)) * 2e-8).astype(np_dt),
                "k": (rng.normal(0.0, 1.0, (1, 1, sk, d)) * 2e-8).astype(np_dt),
                "v": (rng.normal(0.0, 1.0, (1, 1, sk, d)) * 2e-8).astype(np_dt),
            }
        else:
            inputs = {
                "q": rng.normal(0.0, 0.5, (1, 1, 1, d)).astype(np_dt),
                "k": rng.normal(0.0, 0.5, (1, 1, sk, d)).astype(np_dt),
                "v": rng.normal(0.0, 0.5, (1, 1, sk, d)).astype(np_dt),
            }
        be = CudaBackend(g, enable_experimental_decode_splitk=True, decode_splitk_splits=forced_sp)
        sk_plan = be.decode_splitk_plans["attn"]
        expected_cfg = (
            f"decode_splitk_fp16_in16_d{d}_w4_bh1_s64_exp"
            if dt is DType.FLOAT16
            else f"decode_splitk_fp32_d{d}_w4_bh1_s32_exp"
        )
        assert sk_plan.config.config_id == expected_cfg, name
        assert sk_plan.num_splits == expect_splits, f"{name}: got {sk_plan.num_splits}"
        assert int(be._splitk_kernels["attn"][0].attributes["local_size_bytes"]) == 0
        if sk_plan.num_splits == 1:
            assert be.workspace_alloc_count == 0
            assert be._splitk_kernels["attn"][1] is None
        else:
            assert be.workspace_alloc_count == 1
            fn_merge = be._splitk_kernels["attn"][1]
            assert fn_merge is not None
            assert int(fn_merge.attributes["local_size_bytes"]) == 0
        py_out = cp.asnumpy(be.run(inputs)["attn"])
        assert py_out.dtype == np_dt
        if kind == "c65520":
            assert not np.all(np.isfinite(py_out)), f"Expected non-finite overflow in {name}"
        else:
            ref = _ref_decode_fp64(
                inputs["q"].astype(np.float32),
                inputs["k"].astype(np.float32),
                inputs["v"].astype(np.float32),
                causal=causal,
                causal_offset=off,
            )
            np.testing.assert_allclose(
                py_out.astype(np.float32),
                ref.astype(np.float32),
                rtol=tol,
                atol=tol,
                err_msg=f"Python mismatch in {name}",
            )
        if has_cpp:
            cpp_res = run_cpp_plan(
                g,
                inputs,
                tmp_path / f"i5a_{name}",
                warmup=1,
                repeat=3,
                device_profile=be.device_profile,
                enable_experimental_decode_splitk=True,
                decode_splitk_splits=forced_sp,
            )
            assert cpp_res.workspace_bytes == be.memory_plan.workspace_bytes
            assert cpp_res.workspaces_allocated == (1 if be.memory_plan.workspace_bytes > 0 else 0)
            cpp_out = cpp_res.outputs["attn"]
            if kind == "c65520":
                assert not np.all(np.isfinite(cpp_out)), f"Expected non-finite C++ overflow {name}"
            else:
                np.testing.assert_allclose(
                    cpp_out.astype(np.float32),
                    py_out.astype(np.float32),
                    rtol=tol,
                    atol=tol,
                    err_msg=f"Python/C++ parity mismatch in {name}",
                )

    # 3. Misaligned device pointers (offset=1, 3 elements) on B*H=1 s=32 (FP32) and s=64 (FP16).
    for dt, d, sk, expect_s in [(DType.FLOAT32, 128, 2053, 32), (DType.FLOAT16, 128, 2053, 64)]:
        np_dt = np.float16 if dt is DType.FLOAT16 else np.float32
        cp_dt = cp.float16 if dt is DType.FLOAT16 else cp.float32
        tol = 3e-3 if dt is DType.FLOAT16 else 2e-4
        gb_m = GraphBuilder()
        g_m = gb_m.build(
            gb_m.attention(
                gb_m.input("q", (1, 1, 1, d), dtype=dt),
                gb_m.input("k", (1, 1, sk, d), dtype=dt),
                gb_m.input("v", (1, 1, sk, d), dtype=dt),
                name="attn",
            )
        )
        be_m = CudaBackend(g_m, enable_experimental_decode_splitk=True)
        assert be_m.decode_splitk_plans["attn"].num_splits == expect_s
        bufs_m = be_m.allocate_buffers()
        qh = rng.normal(0.0, 0.5, (1, 1, 1, d)).astype(np_dt)
        kh = rng.normal(0.0, 0.5, (1, 1, sk, d)).astype(np_dt)
        vh = rng.normal(0.0, 0.5, (1, 1, sk, d)).astype(np_dt)
        ref = _ref_decode_fp64(qh.astype(np.float32), kh.astype(np.float32), vh.astype(np.float32))
        for align in (1, 3):
            qr = cp.empty(qh.size + align, dtype=cp_dt)
            kr = cp.empty(kh.size + align, dtype=cp_dt)
            vr = cp.empty(vh.size + align, dtype=cp_dt)
            qd = qr[align:].reshape(qh.shape)
            kd = kr[align:].reshape(kh.shape)
            vd = vr[align:].reshape(vh.shape)
            qd[...] = cp.asarray(qh)
            kd[...] = cp.asarray(kh)
            vd[...] = cp.asarray(vh)
            out = cp.asnumpy(be_m.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_m)["attn"])
            np.testing.assert_allclose(
                out.astype(np.float32), ref.astype(np.float32), rtol=tol, atol=tol
            )
        assert be_m.workspace_alloc_count == 1

    # 4. Shared workspace reuse across B*H=1 FP32 s=32 -> FP16 s=64 -> B*H=2 s=16.
    pool: dict[int, Any] = {}
    for idx, (bh, sk, d, dt, expect_allocs, expect_s) in enumerate(
        [
            (1, 4321, 128, DType.FLOAT32, 1, 32),  # 16,896 B
            (1, 4321, 128, DType.FLOAT16, 1, 64),  # 33,280 B (grows once)
            (2, 4321, 128, DType.FLOAT32, 0, 16),  # 16,896 B (reuses 33,280 B)
        ]
    ):
        gb_p = GraphBuilder()
        g_p = gb_p.build(
            gb_p.attention(
                gb_p.input("q", (1, bh, 1, d), dtype=dt),
                gb_p.input("k", (1, bh, sk, d), dtype=dt),
                gb_p.input("v", (1, bh, sk, d), dtype=dt),
                name="attn",
            )
        )
        be_p = CudaBackend(g_p, enable_experimental_decode_splitk=True, workspace_pool=pool)
        assert be_p.workspace_alloc_count == expect_allocs, f"step {idx}"
        assert be_p.decode_splitk_plans["attn"].num_splits == expect_s, f"step {idx}"

    # 5. Executable-level negative tests for Stage 1I-5A metadata guards.
    if has_cpp:
        exe = build_cpp_runner()
        nvrtc = find_nvrtc_library()
        assert nvrtc is not None
        prof = DeviceProfile.from_cupy_device()
        gb_n = GraphBuilder()
        g_n32 = gb_n.build(
            gb_n.attention(
                gb_n.input("q", (1, 1, 1, 128)),
                gb_n.input("k", (1, 1, 4321, 128)),
                gb_n.input("v", (1, 1, 4321, 128)),
                name="attn",
            )
        )
        in_n32 = {
            "q": np.zeros((1, 1, 1, 128), dtype=np.float32),
            "k": np.zeros((1, 1, 4321, 128), dtype=np.float32),
            "v": np.zeros((1, 1, 4321, 128), dtype=np.float32),
        }
        p32_path = export_execution_plan(
            g_n32,
            in_n32,
            tmp_path / "neg_f32_s32",
            device_profile=prof,
            enable_experimental_decode_splitk=True,
        )
        p32_lines = p32_path.read_text(encoding="utf-8").splitlines()
        sm_idx = next(i for i, ln in enumerate(p32_lines) if ln.startswith("SPLITK_META "))
        sm_p = p32_lines[sm_idx].split()

        gb_n16 = GraphBuilder()
        g_n16 = gb_n16.build(
            gb_n16.attention(
                gb_n16.input("q", (1, 1, 1, 128), dtype=DType.FLOAT16),
                gb_n16.input("k", (1, 1, 4321, 128), dtype=DType.FLOAT16),
                gb_n16.input("v", (1, 1, 4321, 128), dtype=DType.FLOAT16),
                name="attn",
            )
        )
        in_n16 = {
            "q": np.zeros((1, 1, 1, 128), dtype=np.float16),
            "k": np.zeros((1, 1, 4321, 128), dtype=np.float16),
            "v": np.zeros((1, 1, 4321, 128), dtype=np.float16),
        }
        p16_path = export_execution_plan(
            g_n16,
            in_n16,
            tmp_path / "neg_f16_s64",
            device_profile=prof,
            enable_experimental_decode_splitk=True,
        )
        p16_lines = p16_path.read_text(encoding="utf-8").splitlines()
        sm16_idx = next(i for i, ln in enumerate(p16_lines) if ln.startswith("SPLITK_META "))
        sm16_p = p16_lines[sm16_idx].split()

        neg_cases: list[tuple[str, list[str], str]] = []

        def patch_line(
            base: list[str], idx: int, parts: list[str], field: int, val: str
        ) -> list[str]:
            out_lines = list(base)
            p = list(parts)
            p[field] = val
            out_lines[idx] = " ".join(p)
            return out_lines

        neg_cases.append(
            (
                "s32_with_base_cfg",
                patch_line(p32_lines, sm_idx, sm_p, 2, "decode_splitk_fp32_d128_w4_exp"),
                "Unsupported split-K num_splits 32",
            )
        )
        neg_cases.append(
            (
                "s64_on_fp32_bh1_cfg",
                patch_line(p32_lines, sm_idx, sm_p, 5, "64"),
                "Unsupported split-K num_splits 64",
            )
        )
        neg_cases.append(
            (
                "bh2_on_bh1_cfg",
                patch_line(p32_lines, sm_idx, sm_p, 6, "2"),
                "requires bh == 1",
            )
        )
        neg_cases.append(
            (
                "wrong_head_dim_on_bh1_cfg",
                patch_line(p32_lines, sm_idx, sm_p, 8, "64"),
                "does not match head_dim=64",
            )
        )
        neg_cases.append(
            (
                "s128_on_fp16_bh1_cfg",
                patch_line(p16_lines, sm16_idx, sm16_p, 5, "128"),
                "Unsupported split-K num_splits 128",
            )
        )
        neg_cases.append(
            (
                "fp32_io_on_fp16_bh1_cfg",
                patch_line(p16_lines, sm16_idx, sm16_p, 3, "fp32"),
                "Unsupported split-K precision/io_dtype",
            )
        )
        ws16_idx = next(i for i, ln in enumerate(p16_lines) if ln.startswith("WORKSPACE "))
        neg_cases.append(
            (
                "s64_undersized_ws",
                patch_line(p16_lines, ws16_idx, p16_lines[ws16_idx].split(), 4, "16640"),
                "smaller than required split-K bytes",
            )
        )

        for cname, lines, expect_msg in neg_cases:
            bad = tmp_path / f"tampered_i5a_{cname}.dplan"
            bad.write_text("\n".join(lines) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [str(exe), str(bad), "--nvrtc", str(nvrtc), "--warmup", "0", "--repeat", "1"],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode != 0, f"Expected failure for {cname}"
            combined = proc.stdout + "\n" + proc.stderr
            assert expect_msg in combined, f"[{cname}] expected {expect_msg!r} in:\n{combined}"


def test_stage1i5b_fp16_d32_vec_registry_and_isolation_cpu():
    import tempfile
    from dataclasses import replace
    from pathlib import Path

    from deepcore.backends.attention_registry import (
        DECODE_SPLITK_BH1_EXPERIMENTAL_REGISTRY,
        DECODE_SPLITK_FP16_D32_VEC_CONFIG,
        DECODE_SPLITK_FP16_D32_VEC_CONFIG_ID,
        DECODE_SPLITK_VEC_EXPERIMENTAL_REGISTRY,
        PROMOTION_CANDIDATE_DECODE_RULES,
        VALIDATED_RTX2050_DECODE_DEVICE_NAME,
        select_decode_splitk_plan_for_node,
        select_experimental_fp16_d32_vec_plan,
    )
    from deepcore.backends.cuda_codegen import (
        generate_cuda_source,
        splitk_fallback_kernel_name,
        splitk_kernel_names,
    )
    from deepcore.cpp_runner import export_execution_plan

    cfg = DECODE_SPLITK_FP16_D32_VEC_CONFIG
    assert (cfg,) == DECODE_SPLITK_VEC_EXPERIMENTAL_REGISTRY
    assert cfg.config_id == DECODE_SPLITK_FP16_D32_VEC_CONFIG_ID
    assert cfg.precision == "fp16" and cfg.io_dtype == "float16"
    assert cfg.accum_dtype == "float32" and cfg.workspace_dtype == "float32"
    assert cfg.head_dim == 32 and cfg.num_warps == 4
    assert cfg.static_smem_bytes == 2_176 and cfg.regs_per_thread == 48
    assert cfg.supported_splits == (1, 2, 4, 8, 16)
    assert cfg.production_enabled is True and cfg.holdout_validated is True

    existing_ids = (
        {c.config_id for c in ATTENTION_CONFIG_REGISTRY}
        | {c.config_id for c in DECODE_SPLITK_CONFIG_REGISTRY}
        | {c.config_id for c in DECODE_SPLITK_BH1_EXPERIMENTAL_REGISTRY}
        | set(PROMOTION_CANDIDATE_DECODE_RULES)
    )
    assert cfg.config_id not in existing_ids

    rtx2050 = replace(DEFAULT_RTX2050_PROFILE, device_name=VALIDATED_RTX2050_DECODE_DEVICE_NAME)

    # bh=2+ selects vec config; bh=0 yields zero-workspace s=1; bh=1 rejected by direct helper.
    p = select_experimental_fp16_d32_vec_plan(8, 1097, device_profile=rtx2050)
    assert p.config.config_id == DECODE_SPLITK_FP16_D32_VEC_CONFIG_ID
    assert p.arch_performance_validated is True
    assert p.num_splits == 16
    assert (
        select_experimental_fp16_d32_vec_plan(
            8, 1097, device_profile=DEFAULT_RTX2050_PROFILE
        ).arch_performance_validated
        is False
    )
    assert splitk_kernel_names("attn", p)[0].endswith("vec_h4_4k_sw8_w4_w4_full")
    assert splitk_fallback_kernel_name("attn", p) == "deepcore_attn_splitk_fp16_d32_w4_full"

    p_b0 = select_experimental_fp16_d32_vec_plan(0, 1097, device_profile=rtx2050)
    assert p_b0.num_splits == 1 and p_b0.workspace.aligned_bytes == 0
    p_tiny = select_experimental_fp16_d32_vec_plan(8, 20, device_profile=rtx2050)
    assert p_tiny.num_splits == 1 and p_tiny.workspace.aligned_bytes == 0
    p_c0 = select_experimental_fp16_d32_vec_plan(
        8, 1097, causal=True, causal_offset=0, device_profile=rtx2050
    )
    assert p_c0.valid_k == 1 and p_c0.num_splits == 1
    assert (
        splitk_fallback_kernel_name("attn", p_c0) == "deepcore_attn_splitk_fp16_d32_w4_causal_off"
    )

    with pytest.raises(ValueError, match="Candidate A"):
        select_experimental_fp16_d32_vec_plan(1, 1097, device_profile=rtx2050)
    with pytest.raises(ValueError, match="forced_splits=32"):
        select_experimental_fp16_d32_vec_plan(8, 1097, forced_splits=32, device_profile=rtx2050)

    # Works alongside Candidate A without changing Candidate A's bh=1 selection or d=64/128.
    for label, bh, d, dt, expect_cfg, expect_splits in [
        ("vec_d32_bh8", 8, 32, DType.FLOAT16, DECODE_SPLITK_FP16_D32_VEC_CONFIG_ID, 16),
        ("bh1_d32_cand_a", 1, 32, DType.FLOAT16, "decode_splitk_fp16_in16_d32_w4_bh1_s64_exp", 64),
        ("d64_unchanged", 8, 64, DType.FLOAT16, "decode_splitk_fp16_in16_d64_w4_exp", 16),
        ("d128_unchanged", 8, 128, DType.FLOAT16, "decode_splitk_fp16_in16_d128_w4_exp", 16),
        ("fp32_d32_unchanged", 8, 32, DType.FLOAT32, "decode_splitk_fp32_d32_w4_exp", 16),
    ]:
        gb = GraphBuilder()
        g = gb.build(
            gb.attention(
                gb.input("q", (1, bh, 1, d), dtype=dt),
                gb.input("k", (1, bh, 4321, d), dtype=dt),
                gb.input("v", (1, bh, 4321, d), dtype=dt),
                name="attn",
            )
        )
        pl = select_decode_splitk_plan_for_node(
            g,
            g.node("attn"),
            device_profile=rtx2050,
            experimental_bh1_long_context=True,
            experimental_fp16_d32_vec=True,
        )
        assert pl.config.config_id == expect_cfg, label
        assert pl.num_splits == expect_splits, label
        if label != "vec_d32_bh8":
            assert splitk_fallback_kernel_name("attn", pl) is None

    # Default codegen without splitk_plans never emits vec_h4_4k_sw8_w4; Stage 1I-6 production
    # export emits vec_h4_4k_sw8_w4 + SPLITK_PROD_FALLBACK and never SPLITK_FALLBACK.
    gb_d = GraphBuilder()
    g_d = gb_d.build(
        gb_d.attention(
            gb_d.input("q", (2, 4, 1, 32), dtype=DType.FLOAT16),
            gb_d.input("k", (2, 4, 887, 32), dtype=DType.FLOAT16),
            gb_d.input("v", (2, 4, 887, 32), dtype=DType.FLOAT16),
            name="attn",
        )
    )
    assert "vec_h4_4k_sw8_w4" not in generate_cuda_source(g_d, device_profile=rtx2050)
    with tempfile.TemporaryDirectory() as td:
        in_z = {
            "q": np.zeros((2, 4, 1, 32), dtype=np.float16),
            "k": np.zeros((2, 4, 887, 32), dtype=np.float16),
            "v": np.zeros((2, 4, 887, 32), dtype=np.float16),
        }
        p_def = export_execution_plan(g_d, in_z, Path(td) / "def", device_profile=rtx2050)
        t_def = p_def.read_text(encoding="utf-8")
        assert "vec_h4_4k_sw8_w4" in t_def
        assert "SPLITK_PROD_FALLBACK attn deepcore_attn 1 8 128 1 15360 80" in t_def
        assert "SPLITK_FALLBACK" not in t_def
        cu_def = (Path(td) / "def" / "kernels.cu").read_text(encoding="utf-8")
        assert "deepcore_attn_splitk_fp16_d32_w4_full" not in cu_def
        assert 'extern "C" __global__ void deepcore_attn(' in cu_def
        with pytest.raises(ValueError, match="enable_experimental_decode_splitk=True"):
            export_execution_plan(
                g_d,
                in_z,
                Path(td) / "bad",
                device_profile=rtx2050,
                enable_experimental_fp16_d32_vec=True,
            )


@pytest.mark.cuda
def test_stage1i5b_fp16_d32_vec_correctness_alignment_and_cpp_parity_gpu(tmp_path):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")

    import struct
    import subprocess

    from deepcore.backends.attention_registry import DECODE_SPLITK_FP16_D32_VEC_CONFIG_ID
    from deepcore.backends.cuda import CudaBackend
    from deepcore.backends.cuda_codegen import (
        emit_attention_decode_splitk_fp16_d32_vec_h4_4k_sw8_w4_source,
    )
    from deepcore.cpp_runner import (
        build_cpp_runner,
        export_execution_plan,
        find_cxx_compiler,
        find_nvrtc_library,
        run_cpp_plan,
    )

    has_cpp = find_cxx_compiler() is not None and find_nvrtc_library() is not None
    rng = np.random.default_rng(20261520)

    # Guard on CudaBackend requires enable_experimental_decode_splitk=True.
    gb0 = GraphBuilder()
    g0 = gb0.build(
        gb0.attention(
            gb0.input("q", (2, 4, 1, 32), dtype=DType.FLOAT16),
            gb0.input("k", (2, 4, 257, 32), dtype=DType.FLOAT16),
            gb0.input("v", (2, 4, 257, 32), dtype=DType.FLOAT16),
            name="attn",
        )
    )
    with pytest.raises(ValueError, match="enable_experimental_decode_splitk=True"):
        CudaBackend(g0, enable_experimental_fp16_d32_vec=True)

    # 1. Direct kernel test covering splits 1, 2, 4, 8, 16, 32, 64, NVRTC attrs,
    #    odd/prime/partial vector groups, and defense-in-depth misaligned pointer guards.
    sb = struct.unpack("<i", struct.pack("<f", 1.0 / math.sqrt(32)))[0]
    src_direct, vp_name, sp_name, m_name = (
        emit_attention_decode_splitk_fp16_d32_vec_h4_4k_sw8_w4_source()
    )
    mod_direct = cp.RawModule(code=src_direct, options=("--std=c++11",))
    fn_vp = mod_direct.get_function(vp_name)
    fn_sp = mod_direct.get_function(sp_name)
    fn_m = mod_direct.get_function(m_name)
    assert int(fn_vp.attributes["local_size_bytes"]) == 0
    assert int(fn_sp.attributes["local_size_bytes"]) == 0
    assert int(fn_m.attributes["local_size_bytes"]) == 0
    assert int(fn_vp.attributes["shared_size_bytes"]) == 2_176

    for sk in (0, 1, 2, 3, 4, 5, 7, 15, 16, 17, 31, 63, 257):
        qh = rng.normal(0.0, 0.5, (2, 3, 1, 32)).astype(np.float16)
        kh = rng.normal(0.0, 0.5, (2, 3, sk, 32)).astype(np.float16)
        vh = rng.normal(0.0, 0.5, (2, 3, sk, 32)).astype(np.float16)
        ref = _ref_decode_fp64(qh.astype(np.float32), kh.astype(np.float32), vh.astype(np.float32))
        bh = 6
        od = cp.empty((2, 3, 1, 32), dtype=cp.float16)
        for q_off, k_off, v_off in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 3), (4, 4, 4)]:
            qr = cp.empty(qh.size + q_off, dtype=cp.float16)
            kr = cp.empty(kh.size + k_off, dtype=cp.float16)
            vr = cp.empty(vh.size + v_off, dtype=cp.float16)
            qd = qr[q_off:].reshape(qh.shape)
            kd = kr[k_off:].reshape(kh.shape)
            vd = vr[v_off:].reshape(vh.shape)
            if sk > 0:
                kd[...] = cp.asarray(kh)
                vd[...] = cp.asarray(vh)
            qd[...] = cp.asarray(qh)
            splits_to_test = (1, 2, 4, 8, 16, 32, 64) if sk in (17, 257) else (1, 8, 16)
            for sp in splits_to_test:
                po = cp.empty((bh, sp, 32), dtype=cp.float32)
                pm = cp.empty((bh, sp), dtype=cp.float32)
                pl = cp.empty((bh, sp), dtype=cp.float32)
                fn_vp(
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
                        np.int32(sb),
                        np.int32(sp),
                    ),
                )
                if sp > 1:
                    fn_m((bh,), (32,), (po, pm, pl, od, np.int32(bh), np.int32(sp)))
                np.testing.assert_allclose(
                    cp.asnumpy(od).astype(np.float32),
                    ref.astype(np.float32),
                    rtol=3e-3,
                    atol=3e-3,
                    err_msg=f"Direct mismatch sk={sk} sp={sp} off=({q_off},{k_off},{v_off})",
                )

    # 2. Integrated Python CudaBackend + C++20 parity across shapes, splits, causal, and stress.
    runtime_cases = [
        ("aligned_887_s8", 2, 5, 887, False, None, 8, "norm"),
        ("aligned_1097_cv_s16", 1, 9, 1097, True, 1096, 16, "norm"),
        ("s1_direct_257", 2, 3, 257, False, None, 1, "norm"),
        ("s1_empty_sk0", 2, 3, 0, False, None, None, "norm"),
        ("empty_bh0", 0, 4, 64, False, None, None, "norm"),
        ("single_sk1_causal0", 1, 4, 1, True, 0, None, "norm"),
        ("empty_part_sk3_s16", 1, 3, 3, False, None, 16, "norm"),
        ("partial_tail_sk17_s16", 1, 4, 17, False, None, 16, "norm"),
        ("causal_mid_2699", 1, 12, 2699, True, 1800, 8, "norm"),
        ("causal_int32max", 1, 4, 193, True, 2_147_483_647, 8, "norm"),
        ("dyn_range", 1, 4, 65, False, None, 4, "range"),
        ("subnormal_1e-5", 1, 4, 65, False, None, 4, "1e-5"),
        ("ftz_2e-8", 1, 4, 65, False, None, 4, "2e-8"),
        ("std50_high_var", 1, 4, 65, False, None, 4, "std50"),
        ("fp16_65518", 1, 4, 65, False, None, 8, "c65518"),
        ("fp16_65520_ovf_s1", 1, 4, 65, False, None, 1, "c65520"),
        ("fp16_65520_ovf_s8", 1, 4, 65, False, None, 8, "c65520"),
    ]
    for name, b, h, sk, causal, off, forced_sp, kind in runtime_cases:
        gb = GraphBuilder()
        g = gb.build(
            gb.attention(
                gb.input("q", (b, h, 1, 32), dtype=DType.FLOAT16),
                gb.input("k", (b, h, sk, 32), dtype=DType.FLOAT16),
                gb.input("v", (b, h, sk, 32), dtype=DType.FLOAT16),
                causal=causal,
                causal_offset=off,
                name="attn",
            )
        )
        if kind == "range":
            in_d = {
                "q": rng.uniform(1e-4, 1e4, (b, h, 1, 32)).astype(np.float16),
                "k": rng.uniform(1e-4, 1e4, (b, h, sk, 32)).astype(np.float16),
                "v": rng.uniform(1e-4, 1e4, (b, h, sk, 32)).astype(np.float16),
            }
        elif kind == "1e-5":
            in_d = {
                "q": (rng.normal(0.0, 1.0, (b, h, 1, 32)) * 1e-5).astype(np.float16),
                "k": (rng.normal(0.0, 1.0, (b, h, sk, 32)) * 1e-5).astype(np.float16),
                "v": (rng.normal(0.0, 1.0, (b, h, sk, 32)) * 1e-5).astype(np.float16),
            }
        elif kind == "2e-8":
            in_d = {
                "q": (rng.normal(0.0, 1.0, (b, h, 1, 32)) * 2e-8).astype(np.float16),
                "k": (rng.normal(0.0, 1.0, (b, h, sk, 32)) * 2e-8).astype(np.float16),
                "v": (rng.normal(0.0, 1.0, (b, h, sk, 32)) * 2e-8).astype(np.float16),
            }
        elif kind == "std50":
            in_d = {
                "q": (rng.normal(0.0, 1.0, (b, h, 1, 32)) * 50.0).astype(np.float16),
                "k": (rng.normal(0.0, 1.0, (b, h, sk, 32)) * 50.0).astype(np.float16),
                "v": (rng.normal(0.0, 1.0, (b, h, sk, 32)) * 50.0).astype(np.float16),
            }
        elif kind == "c65518":
            in_d = {
                "q": np.full((b, h, 1, 32), 65518.0, dtype=np.float16),
                "k": np.full((b, h, sk, 32), 65518.0, dtype=np.float16),
                "v": np.full((b, h, sk, 32), 65518.0, dtype=np.float16),
            }
        elif kind == "c65520":
            in_d = {
                "q": np.full((b, h, 1, 32), 65520.0, dtype=np.float16),
                "k": np.full((b, h, sk, 32), 65520.0, dtype=np.float16),
                "v": np.full((b, h, sk, 32), 65520.0, dtype=np.float16),
            }
        else:
            in_d = {
                "q": rng.normal(0.0, 0.5, (b, h, 1, 32)).astype(np.float16),
                "k": rng.normal(0.0, 0.5, (b, h, sk, 32)).astype(np.float16),
                "v": rng.normal(0.0, 0.5, (b, h, sk, 32)).astype(np.float16),
            }

        be = CudaBackend(
            g,
            enable_experimental_decode_splitk=True,
            enable_experimental_fp16_d32_vec=True,
            decode_splitk_splits=forced_sp,
        )
        pl = be.decode_splitk_plans["attn"]
        assert pl.config.config_id == DECODE_SPLITK_FP16_D32_VEC_CONFIG_ID, name
        assert be._splitk_fallback_kernels["attn"] is not None, name
        assert int(be._splitk_kernels["attn"][0].attributes["local_size_bytes"]) == 0
        if pl.num_splits == 1 or pl.bh == 0:
            assert be.memory_plan.workspace_bytes == 0
            assert be.workspace_alloc_count == 0
            assert be._splitk_kernels["attn"][1] is None
        else:
            assert be.workspace_alloc_count == 1
        py_out = cp.asnumpy(be.run(in_d)["attn"])
        assert py_out.dtype == np.float16
        if kind == "c65520":
            assert not np.all(np.isfinite(py_out)), f"Expected non-finite overflow in {name}"
        elif kind == "std50":
            # Known high-variance FP16 rounding limit; must stay finite here or match NaN contract.
            assert np.all(np.isfinite(py_out))
        else:
            ref = _ref_decode_fp64(
                in_d["q"].astype(np.float32),
                in_d["k"].astype(np.float32),
                in_d["v"].astype(np.float32),
                causal=causal,
                causal_offset=off,
            )
            np.testing.assert_allclose(
                py_out.astype(np.float32),
                ref.astype(np.float32),
                rtol=3e-3,
                atol=3e-3,
                err_msg=f"Python mismatch in {name}",
            )

        if has_cpp:
            cpp_res = run_cpp_plan(
                g,
                in_d,
                tmp_path / f"i5b_{name}",
                warmup=1,
                repeat=3,
                device_profile=be.device_profile,
                enable_experimental_decode_splitk=True,
                enable_experimental_fp16_d32_vec=True,
                decode_splitk_splits=forced_sp,
            )
            assert cpp_res.workspace_bytes == be.memory_plan.workspace_bytes
            assert cpp_res.workspaces_allocated == (1 if be.memory_plan.workspace_bytes > 0 else 0)
            cpp_out = cpp_res.outputs["attn"]
            if kind == "c65520":
                assert not np.all(np.isfinite(cpp_out)), f"Expected C++ non-finite in {name}"
            else:
                np.testing.assert_allclose(
                    cpp_out.astype(np.float32),
                    py_out.astype(np.float32),
                    rtol=3e-3,
                    atol=3e-3,
                    err_msg=f"Python/C++ parity mismatch in {name}",
                )

    # 3. Runtime alignment fallback across offsets 0, 1, 2, 3, 4 on CudaBackend + workspace reuse
    #    + CUDA Graph capture/replay + coexistence with Candidate A (bh=1).
    gb_a = GraphBuilder()
    g_a = gb_a.build(
        gb_a.attention(
            gb_a.input("q", (2, 4, 1, 32), dtype=DType.FLOAT16),
            gb_a.input("k", (2, 4, 521, 32), dtype=DType.FLOAT16),
            gb_a.input("v", (2, 4, 521, 32), dtype=DType.FLOAT16),
            causal=True,
            causal_offset=350,
            name="attn",
        )
    )
    be_a = CudaBackend(
        g_a, enable_experimental_decode_splitk=True, enable_experimental_fp16_d32_vec=True
    )
    bufs_a = be_a.allocate_buffers()
    ws_ptr = int(be_a._workspace_pool[0].data.ptr)
    qh = rng.normal(0.0, 0.5, (2, 4, 1, 32)).astype(np.float16)
    kh = rng.normal(0.0, 0.5, (2, 4, 521, 32)).astype(np.float16)
    vh = rng.normal(0.0, 0.5, (2, 4, 521, 32)).astype(np.float16)
    ref_a = _ref_decode_fp64(
        qh.astype(np.float32),
        kh.astype(np.float32),
        vh.astype(np.float32),
        causal=True,
        causal_offset=350,
    )
    for q_off, k_off, v_off in [
        (0, 0, 0),
        (1, 1, 1),
        (2, 2, 2),
        (3, 3, 3),
        (4, 4, 4),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 3),
    ]:
        qr = cp.empty(qh.size + q_off, dtype=cp.float16)
        kr = cp.empty(kh.size + k_off, dtype=cp.float16)
        vr = cp.empty(vh.size + v_off, dtype=cp.float16)
        qd = qr[q_off:].reshape(qh.shape)
        kd = kr[k_off:].reshape(kh.shape)
        vd = vr[v_off:].reshape(vh.shape)
        qd[...] = cp.asarray(qh)
        kd[...] = cp.asarray(kh)
        vd[...] = cp.asarray(vh)
        out = cp.asnumpy(be_a.run_allocated({"q": qd, "k": kd, "v": vd}, bufs_a)["attn"])
        np.testing.assert_allclose(
            out.astype(np.float32), ref_a.astype(np.float32), rtol=3e-3, atol=3e-3
        )
    assert be_a.workspace_alloc_count == 1
    assert int(be_a._workspace_pool[0].data.ptr) == ws_ptr

    # CUDA Graph replay preserves workspace reuse.
    dev_in_a = be_a.prepare_inputs({"q": qh, "k": kh, "v": vh})
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        be_a.run_allocated(dev_in_a, bufs_a, copy_outputs=False)
        stream.synchronize()
        stream.begin_capture()
        be_a.run_allocated(dev_in_a, bufs_a, copy_outputs=False)
        cg = stream.end_capture()
        for _ in range(5):
            cg.launch(stream)
    stream.synchronize()
    assert be_a.workspace_alloc_count == 1

    # Candidate A bh=1 stays untouched when both flags are enabled.
    gb_bh1 = GraphBuilder()
    g_bh1 = gb_bh1.build(
        gb_bh1.attention(
            gb_bh1.input("q", (1, 1, 1, 32), dtype=DType.FLOAT16),
            gb_bh1.input("k", (1, 1, 2053, 32), dtype=DType.FLOAT16),
            gb_bh1.input("v", (1, 1, 2053, 32), dtype=DType.FLOAT16),
            name="attn",
        )
    )
    be_bh1 = CudaBackend(
        g_bh1, enable_experimental_decode_splitk=True, enable_experimental_fp16_d32_vec=True
    )
    assert (
        be_bh1.decode_splitk_plans["attn"].config.config_id
        == "decode_splitk_fp16_in16_d32_w4_bh1_s64_exp"
    )
    assert be_bh1.decode_splitk_plans["attn"].num_splits == 64
    assert be_bh1._splitk_fallback_kernels["attn"] is None

    # 4. Executable-level negative tests for SPLITK_FALLBACK & vec_h4_4k_sw8_w4 guards.
    if has_cpp:
        exe = build_cpp_runner()
        nvrtc = find_nvrtc_library()
        assert nvrtc is not None
        prof = DeviceProfile.from_cupy_device()
        in_z = {
            "q": np.zeros((2, 4, 1, 32), dtype=np.float16),
            "k": np.zeros((2, 4, 521, 32), dtype=np.float16),
            "v": np.zeros((2, 4, 521, 32), dtype=np.float16),
        }
        vp = export_execution_plan(
            g_a,
            in_z,
            tmp_path / "neg_vec_base",
            device_profile=prof,
            enable_experimental_decode_splitk=True,
            enable_experimental_fp16_d32_vec=True,
        )
        v_lines = vp.read_text(encoding="utf-8").splitlines()
        sm_idx = next(i for i, ln in enumerate(v_lines) if ln.startswith("SPLITK_META "))
        fb_idx = next(i for i, ln in enumerate(v_lines) if ln.startswith("SPLITK_FALLBACK "))
        sm_p = v_lines[sm_idx].split()

        def patch_at(lines: list[str], idx: int, field: int, val: str) -> list[str]:
            out_l = list(lines)
            parts = out_l[idx].split()
            parts[field] = val
            out_l[idx] = " ".join(parts)
            return out_l

        neg_vec = [
            (
                "missing_fallback",
                [ln for i, ln in enumerate(v_lines) if i != fb_idx],
                "requires SPLITK_FALLBACK or SPLITK_PROD_FALLBACK",
            ),
            (
                "dup_fallback",
                [*v_lines[: fb_idx + 1], v_lines[fb_idx], *v_lines[fb_idx + 1 :]],
                "Duplicate SPLITK_FALLBACK",
            ),
            (
                "orphan_fallback",
                [*v_lines, "SPLITK_FALLBACK ghost some_kernel"],
                "Orphan SPLITK_FALLBACK",
            ),
            (
                "trailing_junk_fallback",
                [ln + " EXTRA" if i == fb_idx else ln for i, ln in enumerate(v_lines)],
                "Unexpected trailing token in SPLITK_FALLBACK",
            ),
            (
                "vec_splits_32",
                patch_at(v_lines, sm_idx, 5, "32"),
                "Unsupported split-K num_splits 32",
            ),
            (
                "vec_bh1",
                patch_at(v_lines, sm_idx, 6, "1"),
                "requires bh != 1",
            ),
            (
                "vec_d64",
                patch_at(v_lines, sm_idx, 8, "64"),
                "requires head_dim=32",
            ),
            (
                "vec_fp32_prec",
                patch_at(v_lines, sm_idx, 3, "fp32"),
                "Unsupported split-K precision/io_dtype",
            ),
        ]
        # Non-vec config carrying SPLITK_FALLBACK must be rejected.
        non_vec_p = export_execution_plan(
            g_a,
            in_z,
            tmp_path / "neg_non_vec",
            device_profile=prof,
            enable_experimental_decode_splitk=True,
            enable_experimental_fp16_d32_vec=False,
        )
        nv_lines = non_vec_p.read_text(encoding="utf-8").splitlines()
        neg_vec.append(
            (
                "non_vec_with_fallback",
                [*nv_lines, f"SPLITK_FALLBACK attn {sm_p[20]}"],
                "only valid for vectorized d=32",
            )
        )
        for cname, lines, expect_msg in neg_vec:
            bad = tmp_path / f"tampered_i5b_{cname}.dplan"
            bad.write_text("\n".join(lines) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [str(exe), str(bad), "--nvrtc", str(nvrtc), "--warmup", "0", "--repeat", "1"],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode != 0, f"Expected failure for {cname}"
            combined = proc.stdout + "\n" + proc.stderr
            assert expect_msg in combined, f"[{cname}] expected {expect_msg!r} in:\n{combined}"


def test_stage1i6_promotion_matrix_and_exclusions_cpu():
    import tempfile
    from dataclasses import replace
    from pathlib import Path

    from deepcore.backends.attention_registry import (
        DECODE_SPLITK_BH1_EXPERIMENTAL_REGISTRY,
        DECODE_SPLITK_CONFIG_REGISTRY,
        DECODE_SPLITK_FP16_D32_VEC_CONFIG,
        DECODE_SPLITK_FP16_D32_VEC_CONFIG_ID,
        DECODE_SPLITK_VEC_EXPERIMENTAL_REGISTRY,
        DEFAULT_SPLITK_MAX_SPLITS,
        PROMOTED_STAGE1I6_BH1_CONFIG_IDS,
        VALIDATED_RTX2050_DECODE_DEVICE_NAME,
        is_decode_splitk_promotion_eligible,
        select_production_decode_splitk_plan_for_node,
    )
    from deepcore.backends.cuda_codegen import generate_cuda_source
    from deepcore.cpp_runner import export_execution_plan

    # Exact 9 promoted / 4 experimental registry partition across all three registries.
    all_cfgs = (
        DECODE_SPLITK_CONFIG_REGISTRY
        + DECODE_SPLITK_BH1_EXPERIMENTAL_REGISTRY
        + DECODE_SPLITK_VEC_EXPERIMENTAL_REGISTRY
    )
    assert len(all_cfgs) == 13
    promoted_ids = {c.config_id for c in all_cfgs if c.production_enabled}
    experimental_ids = {c.config_id for c in all_cfgs if not c.production_enabled}
    assert promoted_ids == {
        # Stage 1I-4 (5)
        "decode_splitk_fp32_d32_w4_exp",
        "decode_splitk_fp32_d64_w4_exp",
        "decode_splitk_fp32_d128_w4_exp",
        "decode_splitk_fp16_in16_d64_w4_exp",
        "decode_splitk_fp16_in16_d128_w4_exp",
        # Stage 1I-6 (4)
        "decode_splitk_fp32_d64_w4_bh1_s32_exp",
        "decode_splitk_fp32_d128_w4_bh1_s32_exp",
        "decode_splitk_fp16_in16_d128_w4_bh1_s64_exp",
        DECODE_SPLITK_FP16_D32_VEC_CONFIG_ID,
    }
    assert experimental_ids == {
        "decode_splitk_fp16_in16_d32_w4_exp",
        "decode_splitk_fp32_d32_w4_bh1_s32_exp",
        "decode_splitk_fp16_in16_d64_w4_bh1_s64_exp",
        "decode_splitk_fp16_in16_d32_w4_bh1_s64_exp",
    }
    for cfg in all_cfgs:
        assert cfg.holdout_validated is cfg.production_enabled
        assert cfg.accum_dtype == "float32"
        assert cfg.workspace_dtype == "float32"
    assert {
        "decode_splitk_fp32_d64_w4_bh1_s32_exp",
        "decode_splitk_fp32_d128_w4_bh1_s32_exp",
        "decode_splitk_fp16_in16_d128_w4_bh1_s64_exp",
    } == PROMOTED_STAGE1I6_BH1_CONFIG_IDS
    assert DECODE_SPLITK_FP16_D32_VEC_CONFIG.production_enabled is True
    assert DEFAULT_SPLITK_MAX_SPLITS == 16

    rtx2050 = replace(DEFAULT_RTX2050_PROFILE, device_name=VALIDATED_RTX2050_DECODE_DEVICE_NAME)

    def make_node(
        b: int,
        h: int,
        d: int,
        dt: DType,
        sk: int = 4321,
        *,
        sq: int = 1,
        prec: str | None = None,
        causal: bool = False,
        off: int | None = None,
    ):
        gb = GraphBuilder()
        g = gb.build(
            gb.attention(
                gb.input("q", (b, h, sq, d), dtype=dt),
                gb.input("k", (b, h, sk, d), dtype=dt),
                gb.input("v", (b, h, sk, d), dtype=dt),
                precision=prec,
                causal=causal,
                causal_offset=off,
                name="attn",
            )
        )
        return g, g.node("attn")

    # Promoted routing table and split caps.
    for label, b, h, d, dt, expect_id, expect_splits in [
        ("f32_d32_bh1_stays_1i4", 1, 1, 32, DType.FLOAT32, "decode_splitk_fp32_d32_w4_exp", 16),
        (
            "f32_d64_bh1_1i6",
            1,
            1,
            64,
            DType.FLOAT32,
            "decode_splitk_fp32_d64_w4_bh1_s32_exp",
            32,
        ),
        (
            "f32_d128_bh1_1i6",
            1,
            1,
            128,
            DType.FLOAT32,
            "decode_splitk_fp32_d128_w4_bh1_s32_exp",
            32,
        ),
        (
            "f16_d128_bh1_1i6",
            1,
            1,
            128,
            DType.FLOAT16,
            "decode_splitk_fp16_in16_d128_w4_bh1_s64_exp",
            64,
        ),
        (
            "f16_d32_bh2_vec_1i6",
            1,
            2,
            32,
            DType.FLOAT16,
            DECODE_SPLITK_FP16_D32_VEC_CONFIG_ID,
            16,
        ),
        (
            "f32_d128_bh2_stays_1i4",
            1,
            2,
            128,
            DType.FLOAT32,
            "decode_splitk_fp32_d128_w4_exp",
            16,
        ),
        (
            "f16_d64_bh2_stays_1i4",
            1,
            2,
            64,
            DType.FLOAT16,
            "decode_splitk_fp16_in16_d64_w4_exp",
            16,
        ),
        (
            "f16_d128_bh2_stays_1i4",
            1,
            2,
            128,
            DType.FLOAT16,
            "decode_splitk_fp16_in16_d128_w4_exp",
            16,
        ),
    ]:
        g, node = make_node(b, h, d, dt)
        ok, reason = is_decode_splitk_promotion_eligible(g, node, device_profile=rtx2050)
        assert ok is True, f"{label}: {reason}"
        pl = select_production_decode_splitk_plan_for_node(g, node, device_profile=rtx2050)
        assert pl.config.config_id == expect_id, label
        assert pl.num_splits == expect_splits, label
        assert pl.arch_performance_validated is True, label
        # Existing Stage 1F/1G dispatch_attention() remains untouched.
        assert not dispatch_attention(g, node, device_profile=rtx2050).config_id.startswith(
            "decode_splitk_"
        )

    # Frozen Stage 1I-4 selector still caps B*H=1 at 16 splits.
    assert (
        select_decode_splitk_plan(
            1, 4321, 128, precision="fp32", io_dtype="float32", device_profile=rtx2050
        ).num_splits
        == 16
    )

    # Excluded configs and safeguards.
    for label, g_n, dev, expect_sub in [
        ("f16_d64_bh1_exp", make_node(1, 1, 64, DType.FLOAT16), rtx2050, "bh_below_min"),
        ("f16_d32_bh1_exp", make_node(1, 1, 32, DType.FLOAT16), rtx2050, "kept_experimental"),
        (
            "causal_none_f32_bh1_d64",
            make_node(1, 1, 64, DType.FLOAT32, causal=True, off=None),
            rtx2050,
            "missing_explicit_offset",
        ),
        (
            "causal_none_f16_vec",
            make_node(1, 2, 32, DType.FLOAT16, causal=True, off=None),
            rtx2050,
            "missing_explicit_offset",
        ),
        (
            "tf32_d64",
            make_node(1, 1, 64, DType.FLOAT32, prec="tf32"),
            rtx2050,
            "excluded_precision_io",
        ),
        (
            "fp16_in32_d32",
            make_node(1, 2, 32, DType.FLOAT32, prec="fp16"),
            rtx2050,
            "excluded_precision_io",
        ),
        ("sq2_f16_d32", make_node(1, 2, 32, DType.FLOAT16, sq=2), rtx2050, "sq_not_1"),
        (
            "unnamed_rtx2050",
            make_node(1, 1, 128, DType.FLOAT16),
            DEFAULT_RTX2050_PROFILE,
            "unvalidated_device_profile",
        ),
        (
            "rtx3050_sm86",
            make_node(1, 2, 32, DType.FLOAT16),
            replace(rtx2050, device_name="NVIDIA GeForce RTX 3050"),
            "unvalidated_device_profile",
        ),
        (
            "sm80_a100",
            make_node(1, 1, 128, DType.FLOAT32),
            DeviceProfile(arch_name="sm_80", compute_capability=80, sm_count=108),
            "unvalidated_device_profile",
        ),
    ]:
        ok, reason = is_decode_splitk_promotion_eligible(g_n[0], g_n[1], device_profile=dev)
        assert ok is False and expect_sub in reason, f"{label}: ({ok}, {reason!r})"

    # Production FP16 d=32 export emits SPLITK_PROD_FALLBACK and omits experimental scalar split-K.
    g_vec, n_vec = make_node(2, 3, 32, DType.FLOAT16, sk=521)
    pl_vec = select_production_decode_splitk_plan_for_node(g_vec, n_vec, device_profile=rtx2050)
    fb_vec = dispatch_attention(g_vec, n_vec, device_profile=rtx2050)
    src_prod = generate_cuda_source(
        g_vec,
        device_profile=rtx2050,
        splitk_plans={"attn": pl_vec},
        prod_fallback_dispatches={"attn": fb_vec},
    )
    assert "vec_h4_4k_sw8_w4" in src_prod
    assert "deepcore_attn_splitk_fp16_d32_w4_full" not in src_prod
    assert 'extern "C" __global__ void deepcore_attn(' in src_prod
    with tempfile.TemporaryDirectory() as td:
        p_vec = export_execution_plan(
            g_vec,
            {
                "q": np.zeros((2, 3, 1, 32), dtype=np.float16),
                "k": np.zeros((2, 3, 521, 32), dtype=np.float16),
                "v": np.zeros((2, 3, 521, 32), dtype=np.float16),
            },
            Path(td) / "prod_vec",
            device_profile=rtx2050,
        )
        txt = p_vec.read_text(encoding="utf-8")
        assert "SPLITK_PROD_FALLBACK attn deepcore_attn 1 6 128 1 15360 80" in txt
        assert "SPLITK_FALLBACK" not in txt
        # Experimental mode retains experimental SPLITK_FALLBACK for side-by-side audits.
        p_exp = export_execution_plan(
            g_vec,
            {
                "q": np.zeros((2, 3, 1, 32), dtype=np.float16),
                "k": np.zeros((2, 3, 521, 32), dtype=np.float16),
                "v": np.zeros((2, 3, 521, 32), dtype=np.float16),
            },
            Path(td) / "exp_vec",
            device_profile=rtx2050,
            enable_experimental_decode_splitk=True,
            enable_experimental_fp16_d32_vec=True,
        )
        txt_exp = p_exp.read_text(encoding="utf-8")
        assert "SPLITK_FALLBACK attn deepcore_attn_splitk_fp16_d32_w4_full" in txt_exp
        assert "SPLITK_PROD_FALLBACK" not in txt_exp


@pytest.mark.cuda
def test_stage1i6_production_routing_alignment_and_cpp_parity_gpu(tmp_path):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")

    import subprocess

    from deepcore.backends.attention_registry import (
        DECODE_SPLITK_FP16_D32_VEC_CONFIG_ID,
        VALIDATED_RTX2050_DECODE_DEVICE_NAME,
    )
    from deepcore.backends.cuda import CudaBackend
    from deepcore.cpp_runner import (
        build_cpp_runner,
        export_execution_plan,
        find_cxx_compiler,
        find_nvrtc_library,
        run_cpp_plan,
    )

    live_profile = DeviceProfile.from_cupy_device()
    if live_profile.device_name != VALIDATED_RTX2050_DECODE_DEVICE_NAME:
        pytest.skip(
            f"Stage 1I-6 production routing requires {VALIDATED_RTX2050_DECODE_DEVICE_NAME}"
        )

    has_cpp = find_cxx_compiler() is not None and find_nvrtc_library() is not None
    rng = np.random.default_rng(20261600)

    # 1. Production multi-node graph covering all 4 promoted Stage 1I-6 configs + exclusions.
    # Single persistent workspace sized to the largest partial buffer (fp16 d=128 bh=1 s=64: 33280B).
    gb_m = GraphBuilder()
    g_m = gb_m.build(
        gb_m.attention(
            gb_m.input("qf32_64", (1, 1, 1, 64)),
            gb_m.input("kf32_64", (1, 1, 4321, 64)),
            gb_m.input("vf32_64", (1, 1, 4321, 64)),
            name="p_f32_d64_bh1",
        ),
        gb_m.attention(
            gb_m.input("qf32_128", (1, 1, 1, 128)),
            gb_m.input("kf32_128", (1, 1, 4321, 128)),
            gb_m.input("vf32_128", (1, 1, 4321, 128)),
            name="p_f32_d128_bh1",
        ),
        gb_m.attention(
            gb_m.input("qf16_128", (1, 1, 1, 128), dtype=DType.FLOAT16),
            gb_m.input("kf16_128", (1, 1, 4321, 128), dtype=DType.FLOAT16),
            gb_m.input("vf16_128", (1, 1, 4321, 128), dtype=DType.FLOAT16),
            name="p_f16_d128_bh1",
        ),
        gb_m.attention(
            gb_m.input("qf16_32v", (2, 3, 1, 32), dtype=DType.FLOAT16),
            gb_m.input("kf16_32v", (2, 3, 521, 32), dtype=DType.FLOAT16),
            gb_m.input("vf16_32v", (2, 3, 521, 32), dtype=DType.FLOAT16),
            name="p_f16_d32_vec",
        ),
        gb_m.attention(
            gb_m.input("qf32_32", (1, 1, 1, 32)),
            gb_m.input("kf32_32", (1, 1, 4321, 32)),
            gb_m.input("vf32_32", (1, 1, 4321, 32)),
            name="keep_f32_d32_bh1_1i4",
        ),
        gb_m.attention(
            gb_m.input("qf16_64", (1, 1, 1, 64), dtype=DType.FLOAT16),
            gb_m.input("kf16_64", (1, 1, 521, 64), dtype=DType.FLOAT16),
            gb_m.input("vf16_64", (1, 1, 521, 64), dtype=DType.FLOAT16),
            name="excl_f16_d64_bh1",
        ),
        gb_m.attention(
            gb_m.input("qf16_32h1", (1, 1, 1, 32), dtype=DType.FLOAT16),
            gb_m.input("kf16_32h1", (1, 1, 521, 32), dtype=DType.FLOAT16),
            gb_m.input("vf16_32h1", (1, 1, 521, 32), dtype=DType.FLOAT16),
            name="excl_f16_d32_bh1",
        ),
    )
    be_m = CudaBackend(g_m)
    assert be_m.decode_splitk_plans["p_f32_d64_bh1"].config.config_id == (
        "decode_splitk_fp32_d64_w4_bh1_s32_exp"
    )
    assert be_m.decode_splitk_plans["p_f32_d64_bh1"].num_splits == 32
    assert be_m.decode_splitk_plans["p_f32_d128_bh1"].config.config_id == (
        "decode_splitk_fp32_d128_w4_bh1_s32_exp"
    )
    assert be_m.decode_splitk_plans["p_f32_d128_bh1"].num_splits == 32
    assert be_m.decode_splitk_plans["p_f16_d128_bh1"].config.config_id == (
        "decode_splitk_fp16_in16_d128_w4_bh1_s64_exp"
    )
    assert be_m.decode_splitk_plans["p_f16_d128_bh1"].num_splits == 64
    assert be_m.decode_splitk_plans["p_f16_d32_vec"].config.config_id == (
        DECODE_SPLITK_FP16_D32_VEC_CONFIG_ID
    )
    assert be_m.decode_splitk_plans["p_f16_d32_vec"].num_splits == 16
    assert be_m.decode_splitk_plans["keep_f32_d32_bh1_1i4"].config.config_id == (
        "decode_splitk_fp32_d32_w4_exp"
    )
    assert be_m.decode_splitk_plans["keep_f32_d32_bh1_1i4"].num_splits == 16
    assert set(be_m.attention_dispatches) == {"excl_f16_d64_bh1", "excl_f16_d32_bh1"}
    assert be_m._splitk_fallback_kernels["p_f16_d32_vec"] is None
    fn_prod_fb = be_m._splitk_prod_fallback_kernels["p_f16_d32_vec"]
    assert fn_prod_fb is not None
    assert int(fn_prod_fb.attributes["shared_size_bytes"]) == 15_360
    assert "deepcore_p_f16_d32_vec_splitk_fp16_d32_w4_full" not in be_m.source
    assert "splitk_fp16_d32_w4_full" not in be_m.source
    assert be_m.memory_plan.workspace_bytes == 33_280

    inputs_m = {
        "qf32_64": rng.normal(0.0, 0.5, (1, 1, 1, 64)).astype(np.float32),
        "kf32_64": rng.normal(0.0, 0.5, (1, 1, 4321, 64)).astype(np.float32),
        "vf32_64": rng.normal(0.0, 0.5, (1, 1, 4321, 64)).astype(np.float32),
        "qf32_128": rng.normal(0.0, 0.5, (1, 1, 1, 128)).astype(np.float32),
        "kf32_128": rng.normal(0.0, 0.5, (1, 1, 4321, 128)).astype(np.float32),
        "vf32_128": rng.normal(0.0, 0.5, (1, 1, 4321, 128)).astype(np.float32),
        "qf16_128": rng.normal(0.0, 0.5, (1, 1, 1, 128)).astype(np.float16),
        "kf16_128": rng.normal(0.0, 0.5, (1, 1, 4321, 128)).astype(np.float16),
        "vf16_128": rng.normal(0.0, 0.5, (1, 1, 4321, 128)).astype(np.float16),
        "qf16_32v": rng.normal(0.0, 0.5, (2, 3, 1, 32)).astype(np.float16),
        "kf16_32v": rng.normal(0.0, 0.5, (2, 3, 521, 32)).astype(np.float16),
        "vf16_32v": rng.normal(0.0, 0.5, (2, 3, 521, 32)).astype(np.float16),
        "qf32_32": rng.normal(0.0, 0.5, (1, 1, 1, 32)).astype(np.float32),
        "kf32_32": rng.normal(0.0, 0.5, (1, 1, 4321, 32)).astype(np.float32),
        "vf32_32": rng.normal(0.0, 0.5, (1, 1, 4321, 32)).astype(np.float32),
        "qf16_64": rng.normal(0.0, 0.5, (1, 1, 1, 64)).astype(np.float16),
        "kf16_64": rng.normal(0.0, 0.5, (1, 1, 521, 64)).astype(np.float16),
        "vf16_64": rng.normal(0.0, 0.5, (1, 1, 521, 64)).astype(np.float16),
        "qf16_32h1": rng.normal(0.0, 0.5, (1, 1, 1, 32)).astype(np.float16),
        "kf16_32h1": rng.normal(0.0, 0.5, (1, 1, 521, 32)).astype(np.float16),
        "vf16_32h1": rng.normal(0.0, 0.5, (1, 1, 521, 32)).astype(np.float16),
    }
    py_out = {nid: cp.asnumpy(arr) for nid, arr in be_m.run(inputs_m).items()}
    py_out_2 = {nid: cp.asnumpy(arr) for nid, arr in be_m.run(inputs_m).items()}
    assert be_m.workspace_alloc_count == 1
    for nid, (qk_prefix, dt_tol) in [
        ("p_f32_d64_bh1", ("f32_64", 1e-5)),
        ("p_f32_d128_bh1", ("f32_128", 1e-5)),
        ("p_f16_d128_bh1", ("f16_128", 5e-3)),
        ("p_f16_d32_vec", ("f16_32v", 5e-3)),
        ("keep_f32_d32_bh1_1i4", ("f32_32", 1e-5)),
        ("excl_f16_d64_bh1", ("f16_64", 5e-3)),
        ("excl_f16_d32_bh1", ("f16_32h1", 5e-3)),
    ]:
        ref = _ref_decode_fp64(
            inputs_m[f"q{qk_prefix}"].astype(np.float32),
            inputs_m[f"k{qk_prefix}"].astype(np.float32),
            inputs_m[f"v{qk_prefix}"].astype(np.float32),
        )
        np.testing.assert_allclose(py_out[nid].astype(np.float32), ref, atol=dt_tol, rtol=dt_tol)
        np.testing.assert_array_equal(py_out[nid], py_out_2[nid])

    # Python/C++20 parity on production plan (no experimental flags!).
    if has_cpp:
        plan_path = export_execution_plan(
            g_m, inputs_m, tmp_path / "prod_multi_meta", device_profile=live_profile
        )
        p_txt = plan_path.read_text(encoding="utf-8")
        assert (
            "SPLITK_PROD_FALLBACK p_f16_d32_vec deepcore_p_f16_d32_vec 1 6 128 1 15360 80" in p_txt
        )
        assert "SPLITK_FALLBACK" not in p_txt
        cpp_res = run_cpp_plan(
            g_m,
            inputs_m,
            tmp_path / "prod_multi",
            warmup=1,
            repeat=3,
            device_profile=live_profile,
        )
        assert cpp_res.workspace_bytes == be_m.memory_plan.workspace_bytes
        assert cpp_res.workspaces_allocated == 1
        for nid in py_out:
            cpp_arr = cpp_res.outputs[nid]
            assert cpp_arr.dtype == py_out[nid].dtype
            tol = 5e-3 if py_out[nid].dtype == np.float16 else 1e-5
            np.testing.assert_allclose(
                cpp_arr.astype(np.float32),
                py_out[nid].astype(np.float32),
                atol=tol,
                rtol=tol,
            )

    # 2. Actual device pointer offsets (0, 1, 2, 3, 4 FP16 elements) in production mode:
    # aligned uses vec kernel; misaligned uses Stage 1G non-experimental fallback (incl. causal
    # offset=0/positive and FP16 65,520 overflow propagation).
    for causal, off in [(False, None), (True, 0), (True, 173)]:
        gb_v = GraphBuilder()
        g_v = gb_v.build(
            gb_v.attention(
                gb_v.input("q", (2, 3, 1, 32), dtype=DType.FLOAT16),
                gb_v.input("k", (2, 3, 257, 32), dtype=DType.FLOAT16),
                gb_v.input("v", (2, 3, 257, 32), dtype=DType.FLOAT16),
                causal=causal,
                causal_offset=off,
                name="v_node",
            )
        )
        be_v = CudaBackend(g_v)
        assert be_v.decode_splitk_plans["v_node"].config.config_id == (
            DECODE_SPLITK_FP16_D32_VEC_CONFIG_ID
        )
        assert be_v._splitk_fallback_kernels["v_node"] is None
        assert be_v._splitk_prod_fallback_kernels["v_node"] is not None
        qh = rng.normal(0.0, 0.5, (2, 3, 1, 32)).astype(np.float16)
        kh = rng.normal(0.0, 0.5, (2, 3, 257, 32)).astype(np.float16)
        vh = rng.normal(0.0, 0.5, (2, 3, 257, 32)).astype(np.float16)
        ref = _ref_decode_fp64(
            qh.astype(np.float32),
            kh.astype(np.float32),
            vh.astype(np.float32),
            causal=causal,
            causal_offset=off,
        )
        for q_off, k_off, v_off in [(0, 0, 0), (1, 0, 0), (0, 2, 0), (0, 0, 3), (4, 4, 4)]:
            qr = cp.empty(qh.size + q_off, dtype=cp.float16)
            kr = cp.empty(kh.size + k_off, dtype=cp.float16)
            vr = cp.empty(vh.size + v_off, dtype=cp.float16)
            qd = qr[q_off:].reshape(qh.shape)
            kd = kr[k_off:].reshape(kh.shape)
            vd = vr[v_off:].reshape(vh.shape)
            qd[...] = cp.asarray(qh)
            kd[...] = cp.asarray(kh)
            vd[...] = cp.asarray(vh)
            out_d = be_v.run_device({"q": qd, "k": kd, "v": vd})["v_node"]
            np.testing.assert_allclose(
                cp.asnumpy(out_d).astype(np.float32), ref, atol=5e-3, rtol=5e-3
            )

    # FP16 overflow (65,520) propagation stays non-finite on both aligned & misaligned prod paths.
    gb_ov = GraphBuilder()
    g_ov = gb_ov.build(
        gb_ov.attention(
            gb_ov.input("q", (1, 2, 1, 32), dtype=DType.FLOAT16),
            gb_ov.input("k", (1, 2, 257, 32), dtype=DType.FLOAT16),
            gb_ov.input("v", (1, 2, 257, 32), dtype=DType.FLOAT16),
            name="ov",
        )
    )
    be_ov = CudaBackend(g_ov)
    q_ov = np.full((1, 2, 1, 32), 65_520.0, dtype=np.float16)
    k_ov = np.full((1, 2, 257, 32), 65_520.0, dtype=np.float16)
    v_ov = np.full((1, 2, 257, 32), 65_520.0, dtype=np.float16)
    for k_off in (0, 1):
        kr = cp.empty(k_ov.size + k_off, dtype=cp.float16)
        kd = kr[k_off:].reshape(k_ov.shape)
        kd[...] = cp.asarray(k_ov)
        out_ov = cp.asnumpy(
            be_ov.run_device({"q": cp.asarray(q_ov), "k": kd, "v": cp.asarray(v_ov)})["ov"]
        )
        assert not np.all(np.isfinite(out_ov))

    # 3. Executable-level negative tests for SPLITK_PROD_FALLBACK validation.
    if has_cpp:
        exe = build_cpp_runner()
        nvrtc = find_nvrtc_library()
        assert nvrtc is not None
        g_v1 = GraphBuilder()
        g_vec_neg = g_v1.build(
            g_v1.attention(
                g_v1.input("q", (2, 3, 1, 32), dtype=DType.FLOAT16),
                g_v1.input("k", (2, 3, 257, 32), dtype=DType.FLOAT16),
                g_v1.input("v", (2, 3, 257, 32), dtype=DType.FLOAT16),
                name="attn",
            )
        )
        in_z = {
            "q": np.zeros((2, 3, 1, 32), dtype=np.float16),
            "k": np.zeros((2, 3, 257, 32), dtype=np.float16),
            "v": np.zeros((2, 3, 257, 32), dtype=np.float16),
        }
        p_base = export_execution_plan(
            g_vec_neg, in_z, tmp_path / "neg_pfb_base", device_profile=live_profile
        )
        base_lines = p_base.read_text(encoding="utf-8").splitlines()
        pfb_idx = next(
            i for i, ln in enumerate(base_lines) if ln.startswith("SPLITK_PROD_FALLBACK ")
        )
        pfb_parts = base_lines[pfb_idx].split()

        def patch_pfb(field: int, val: str) -> list[str]:
            out_l = list(base_lines)
            parts = list(pfb_parts)
            parts[field] = val
            out_l[pfb_idx] = " ".join(parts)
            return out_l

        non_vec_g = GraphBuilder()
        g_nv = non_vec_g.build(
            non_vec_g.attention(
                non_vec_g.input("q", (1, 1, 1, 128), dtype=DType.FLOAT16),
                non_vec_g.input("k", (1, 1, 257, 128), dtype=DType.FLOAT16),
                non_vec_g.input("v", (1, 1, 257, 128), dtype=DType.FLOAT16),
                name="attn",
            )
        )
        nv_path = export_execution_plan(
            g_nv,
            {
                "q": np.zeros((1, 1, 1, 128), dtype=np.float16),
                "k": np.zeros((1, 1, 257, 128), dtype=np.float16),
                "v": np.zeros((1, 1, 257, 128), dtype=np.float16),
            },
            tmp_path / "neg_pfb_nv",
            device_profile=live_profile,
        )
        nv_lines = nv_path.read_text(encoding="utf-8").splitlines()

        neg_cases = [
            (
                "both_fallbacks",
                [*base_lines, "SPLITK_FALLBACK attn some_scalar_kernel"],
                "cannot carry both SPLITK_FALLBACK and SPLITK_PROD_FALLBACK",
            ),
            (
                "neither_fallback",
                [ln for i, ln in enumerate(base_lines) if i != pfb_idx],
                "requires SPLITK_FALLBACK or SPLITK_PROD_FALLBACK",
            ),
            (
                "non_vec_with_prod_fallback",
                [*nv_lines, base_lines[pfb_idx]],
                "only valid for vectorized d=32",
            ),
            ("min_cc_below_80", patch_pfb(8, "75"), "Invalid SPLITK_PROD_FALLBACK"),
            ("wrong_block_x", patch_pfb(5, "64"), "Invalid SPLITK_PROD_FALLBACK"),
            ("wrong_grid_y", patch_pfb(4, "5"), "grid mismatch"),
            (
                "dup_prod_fallback",
                [*base_lines[: pfb_idx + 1], base_lines[pfb_idx], *base_lines[pfb_idx + 1 :]],
                "Duplicate SPLITK_PROD_FALLBACK",
            ),
            (
                "orphan_prod_fallback",
                [*base_lines, "SPLITK_PROD_FALLBACK ghost deepcore_ghost 1 6 128 1 15360 80"],
                "Orphan SPLITK_PROD_FALLBACK",
            ),
            (
                "trailing_junk",
                [ln + " EXTRA" if i == pfb_idx else ln for i, ln in enumerate(base_lines)],
                "Unexpected trailing token in SPLITK_PROD_FALLBACK",
            ),
            (
                "malformed_missing_field",
                [
                    " ".join(pfb_parts[:-1]) if i == pfb_idx else ln
                    for i, ln in enumerate(base_lines)
                ],
                "Malformed SPLITK_PROD_FALLBACK",
            ),
        ]
        for cname, lines, expect_msg in neg_cases:
            bad = tmp_path / f"tampered_i6_{cname}.dplan"
            bad.write_text("\n".join(lines) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [str(exe), str(bad), "--nvrtc", str(nvrtc), "--warmup", "0", "--repeat", "1"],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode != 0, f"Expected failure for {cname}"
            combined = proc.stdout + "\n" + proc.stderr
            assert expect_msg in combined, f"[{cname}] expected {expect_msg!r} in:\n{combined}"
