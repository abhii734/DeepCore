from __future__ import annotations

import re

import pytest

from deepcore import DType, GraphBuilder
from deepcore.backends.attention_registry import (
    ATTENTION_CONFIG_REGISTRY,
    CUDA_INT32_MAX,
    CUDA_MAX_GRID_Y,
    DEFAULT_RTX2050_PROFILE,
    FP16_IN16_TC_TOLERANCE,
    FP16_IN32_TC_TOLERANCE,
    FP32_SIMT_TOLERANCE,
    TF32_TC_TOLERANCE,
    AttentionKernelConfig,
    DeviceProfile,
    eligible_attention_configs,
    get_attention_config,
    get_production_attention_config,
    validate_attention_config_for_device,
    validate_attention_launch_geometry,
)
from deepcore.backends.cuda_codegen import (
    attention_kernel_config,
    attention_tc_kernel_config,
    generate_cuda_source,
)


def _static_smem_bytes_from_source(source: str) -> int:
    total = 0
    for match in re.finditer(r"__shared__\s+(?:unsigned int|float)\s+\w+((?:\[\d+\])+);", source):
        elem = 1
        for dim in re.findall(r"\[(\d+)\]", match.group(1)):
            elem *= int(dim)
        total += elem * 4
    return total


def test_registry_has_12_reconciled_production_configs_and_disabled_experimental():
    prod = [cfg for cfg in ATTENTION_CONFIG_REGISTRY if cfg.production_enabled]
    exp = [cfg for cfg in ATTENTION_CONFIG_REGISTRY if not cfg.production_enabled]
    assert len(prod) == 12
    assert len(exp) == 1
    assert exp[0].config_id == "fp32_simt_d128_br64_bc64_w8_ovl_dynsmem_exp"
    assert exp[0].use_dynamic_smem is True
    assert exp[0].dynamic_smem_bytes == 67_584
    assert exp[0].correctness_validated is True
    assert exp[0].performance_measured is True
    assert exp[0].holdout_validated is False
    assert exp[0].implemented is False
    assert exp[0].production_enabled is False

    ids = {cfg.config_id for cfg in ATTENTION_CONFIG_REGISTRY}
    assert len(ids) == len(ATTENTION_CONFIG_REGISTRY)

    for cfg in prod:
        assert cfg.implemented is True
        assert cfg.correctness_validated is True
        assert cfg.performance_measured is True
        assert cfg.holdout_validated is True
        assert cfg.use_dynamic_smem is False
        assert cfg.dynamic_smem_bytes == 0
        assert cfg.local_bytes == 0
        assert cfg.static_smem_bytes <= DEFAULT_RTX2050_PROFILE.max_static_smem_per_block
        assert cfg.threads_per_block == cfg.num_warps * 32
        assert cfg.total_smem_bytes == cfg.static_smem_bytes
        assert len(cfg.evidence_artifacts) >= 2
        assert get_attention_config(cfg.config_id) == cfg

        # Reconcile registry static_smem_bytes against emitted CUDA source.
        builder = GraphBuilder()
        dt = DType(cfg.io_dtype)
        q = builder.input("q", (2, 4, 128, cfg.head_dim), dtype=dt)
        k = builder.input("k", (2, 4, 128, cfg.head_dim), dtype=dt)
        v = builder.input("v", (2, 4, 128, cfg.head_dim), dtype=dt)
        prec_arg = None if dt is DType.FLOAT16 else cfg.precision
        src = generate_cuda_source(
            builder.build(builder.attention(q, k, v, precision=prec_arg, name="attn"))
        )
        assert _static_smem_bytes_from_source(src) == cfg.static_smem_bytes


def test_config_rejects_invalid_metadata_and_premature_production_promotion():
    with pytest.raises(ValueError, match="cannot be production_enabled"):
        AttentionKernelConfig(
            config_id="bad_promo",
            precision="fp32",
            io_dtype="float32",
            head_dim=64,
            br=64,
            bc=64,
            num_warps=8,
            separate_kv=False,
            use_xor_swizzle=True,
            use_dynamic_smem=False,
            min_compute_capability=0,
            static_smem_bytes=34_816,
            dynamic_smem_bytes=0,
            regs_per_thread=None,
            local_bytes=None,
            target_arch="sm_86",
            tolerance=FP32_SIMT_TOLERANCE,
            evidence_artifacts=(),
            implemented=True,
            correctness_validated=True,
            performance_measured=True,
            holdout_validated=False,
            production_enabled=True,
        )
    with pytest.raises(ValueError, match="requires precision='fp16'"):
        AttentionKernelConfig(
            config_id="bad_dt",
            precision="fp32",
            io_dtype="float16",
            head_dim=64,
            br=64,
            bc=64,
            num_warps=4,
            separate_kv=False,
            use_xor_swizzle=False,
            use_dynamic_smem=False,
            min_compute_capability=80,
            static_smem_bytes=18_432,
            dynamic_smem_bytes=0,
            regs_per_thread=None,
            local_bytes=None,
            target_arch="sm_86",
            tolerance=FP16_IN16_TC_TOLERANCE,
            evidence_artifacts=(),
            implemented=True,
            correctness_validated=False,
            performance_measured=False,
            holdout_validated=False,
            production_enabled=False,
        )
    with pytest.raises(ValueError, match="dynamic_smem_bytes > 0"):
        AttentionKernelConfig(
            config_id="bad_dyn",
            precision="fp32",
            io_dtype="float32",
            head_dim=128,
            br=64,
            bc=64,
            num_warps=8,
            separate_kv=False,
            use_xor_swizzle=True,
            use_dynamic_smem=True,
            min_compute_capability=0,
            static_smem_bytes=0,
            dynamic_smem_bytes=0,
            regs_per_thread=None,
            local_bytes=None,
            target_arch="sm_86",
            tolerance=FP32_SIMT_TOLERANCE,
            evidence_artifacts=(),
            implemented=False,
            correctness_validated=False,
            performance_measured=False,
            holdout_validated=False,
            production_enabled=False,
        )
    with pytest.raises(KeyError, match="Unknown attention configuration"):
        get_attention_config("does_not_exist")


def test_per_config_capability_gating_preserves_fp32_simt_on_pre_ampere():
    turing = DeviceProfile(
        arch_name="sm_75",
        compute_capability=75,
        max_static_smem_per_block=49_152,
        max_optin_smem_per_block=65_536,
        smem_per_sm=65_536,
        regs_per_sm=65_536,
        sm_count=24,
        driver_reserved_smem_bytes=1_024,
    )
    for d in (32, 64, 128):
        simt = eligible_attention_configs("fp32", "float32", d, device=turing)
        assert len(simt) == 1
        assert simt[0].min_compute_capability == 0
        validate_attention_config_for_device(simt[0], turing)

        # Current mma.sync configs require SM 8.0+ and must be rejected individually.
        assert eligible_attention_configs("tf32", "float32", d, device=turing) == ()
        assert eligible_attention_configs("fp16", "float32", d, device=turing) == ()
        assert eligible_attention_configs("fp16", "float16", d, device=turing) == ()

        tf32_cfg = get_production_attention_config("tf32", "float32", d)
        with pytest.raises(RuntimeError, match=r"Compute Capability >= 8\.0"):
            validate_attention_config_for_device(tf32_cfg, turing)

        fp16_cfg = get_production_attention_config("fp16", "float32", d)
        with pytest.raises(RuntimeError, match=r"Compute Capability >= 8\.0"):
            validate_attention_config_for_device(fp16_cfg, turing)


def test_smem_experimental_and_launch_geometry_legality_checks():
    small_smem = DeviceProfile(
        arch_name="sm_86_tiny",
        compute_capability=86,
        max_static_smem_per_block=32_768,
        max_optin_smem_per_block=49_152,
        sm_count=8,
    )
    simt_64 = get_production_attention_config("fp32", "float32", 64)
    with pytest.raises(RuntimeError, match="static shared memory"):
        validate_attention_config_for_device(simt_64, small_smem)

    exp_cfg = get_attention_config("fp32_simt_d128_br64_bc64_w8_ovl_dynsmem_exp")
    with pytest.raises(ValueError, match="not production-enabled"):
        validate_attention_config_for_device(exp_cfg, DEFAULT_RTX2050_PROFILE)
    with pytest.raises(RuntimeError, match="dynamic shared memory"):
        validate_attention_config_for_device(exp_cfg, small_smem, allow_experimental=True)
    validate_attention_config_for_device(exp_cfg, DEFAULT_RTX2050_PROFILE, allow_experimental=True)

    assert len(eligible_attention_configs("fp32", "float32", 128, allow_experimental=False)) == 1
    assert len(eligible_attention_configs("fp32", "float32", 128, allow_experimental=True)) == 2

    # Launch geometry bounds
    cfg_128 = get_production_attention_config("fp16", "float32", 128)
    assert validate_attention_launch_geometry(2, 8, 1024, 1024, 128, cfg_128) == (16, 16)
    assert validate_attention_launch_geometry(0, 8, 1024, 1024, 128, cfg_128) == (0, 0)
    with pytest.raises(ValueError, match="grid_y"):
        validate_attention_launch_geometry(1, CUDA_MAX_GRID_Y + 1, 16, 16, 128, cfg_128)
    with pytest.raises(OverflowError, match="2\\^31"):
        validate_attention_launch_geometry(1, 1, CUDA_INT32_MAX // 64, 16, 128, cfg_128)


def test_codegen_helpers_delegate_to_registry_and_preserve_tolerances():
    assert attention_kernel_config(32) == (32, 64, 4, False)
    assert attention_kernel_config(64) == (64, 64, 8, True)
    assert attention_kernel_config(128) == (32, 32, 8, True)
    assert attention_tc_kernel_config(32, "tf32") == (64, 64, 4, False)
    assert attention_tc_kernel_config(64, "tf32") == (64, 16, 4, False)
    assert attention_tc_kernel_config(128, "tf32") == (64, 16, 4, False)
    assert attention_tc_kernel_config(32, "fp16") == (64, 64, 4, True)
    assert attention_tc_kernel_config(64, "fp16") == (64, 64, 4, False)
    assert attention_tc_kernel_config(128, "fp16") == (64, 16, 4, False)

    # Separate explicit tolerances & accurate FP16 overflow/underflow documentation.
    assert FP32_SIMT_TOLERANCE.rtol == 2e-4
    assert TF32_TC_TOLERANCE.rtol == 1e-3
    assert "65,504" in FP16_IN32_TC_TOLERANCE.overflow_note
    assert "65,520" in FP16_IN32_TC_TOLERANCE.overflow_note
    assert "round-to-nearest-even" in FP16_IN32_TC_TOLERANCE.overflow_note
    assert "6.1035e-5" in FP16_IN32_TC_TOLERANCE.underflow_note
    assert "subnormal" in FP16_IN32_TC_TOLERANCE.underflow_note
    assert "65,504" in FP16_IN16_TC_TOLERANCE.overflow_note
    assert "65,520" in FP16_IN16_TC_TOLERANCE.overflow_note
    assert "subnormal" in FP16_IN16_TC_TOLERANCE.underflow_note

    with pytest.raises(ValueError, match="Unsupported CUDA attention precision"):
        eligible_attention_configs("bf16", "float32", 64)
    with pytest.raises(NotImplementedError, match="float32/float16"):
        eligible_attention_configs("fp32", "float64", 64)
    with pytest.raises(ValueError, match="requires precision='fp16'"):
        eligible_attention_configs("fp32", "float16", 64)
    with pytest.raises(ValueError, match="d in \\{32, 64, 128\\}"):
        eligible_attention_configs("fp32", "float32", 96)


def test_registry_negative_validation_and_lookup_errors():
    with pytest.raises(ValueError, match="compute_capability must be non-negative"):
        DeviceProfile(arch_name="bad", compute_capability=-1)
    with pytest.raises(ValueError, match="shared-memory limits must be positive"):
        DeviceProfile(arch_name="bad", compute_capability=86, max_static_smem_per_block=0)
    with pytest.raises(ValueError, match="shared-memory limits must be positive"):
        DeviceProfile(arch_name="bad", compute_capability=86, max_optin_smem_per_block=-1)
    with pytest.raises(ValueError, match="driver_reserved_smem_bytes must be non-negative"):
        DeviceProfile(arch_name="bad", compute_capability=86, driver_reserved_smem_bytes=-4)
    with pytest.raises(ValueError, match="sm_count must be positive"):
        DeviceProfile(arch_name="bad", compute_capability=86, sm_count=0)

    from typing import Any, cast

    cfg_ctor = cast(Any, AttentionKernelConfig)
    base: dict[str, Any] = {
        "config_id": "bad_cfg",
        "precision": "fp32",
        "io_dtype": "float32",
        "head_dim": 64,
        "br": 64,
        "bc": 64,
        "num_warps": 8,
        "separate_kv": False,
        "use_xor_swizzle": True,
        "use_dynamic_smem": False,
        "min_compute_capability": 0,
        "static_smem_bytes": 34_816,
        "dynamic_smem_bytes": 0,
        "regs_per_thread": None,
        "local_bytes": None,
        "target_arch": "sm_86",
        "tolerance": FP32_SIMT_TOLERANCE,
        "evidence_artifacts": (),
        "implemented": True,
        "correctness_validated": False,
        "performance_measured": False,
        "holdout_validated": False,
        "production_enabled": False,
    }
    with pytest.raises(ValueError, match="Unsupported attention precision"):
        cfg_ctor(**{**base, "precision": "bf16"})
    with pytest.raises(ValueError, match="Unsupported attention io_dtype"):
        cfg_ctor(**{**base, "io_dtype": "float64"})
    with pytest.raises(ValueError, match="Unsupported attention head_dim"):
        cfg_ctor(**{**base, "head_dim": 48})
    with pytest.raises(ValueError, match="Tile dimensions and num_warps must be positive"):
        cfg_ctor(**{**base, "br": 0})
    with pytest.raises(ValueError, match="Shared-memory byte counts must be non-negative"):
        cfg_ctor(**{**base, "static_smem_bytes": -1})
    with pytest.raises(ValueError, match="dynamic_smem_bytes == 0"):
        cfg_ctor(**{**base, "dynamic_smem_bytes": 1024})

    cfg_128 = get_production_attention_config("fp32", "float32", 128)
    with pytest.raises(ValueError, match="non-negative"):
        validate_attention_launch_geometry(-1, 2, 16, 16, 128, cfg_128)
    with pytest.raises(ValueError, match="does not match config"):
        validate_attention_launch_geometry(1, 2, 16, 16, 64, cfg_128)
    with pytest.raises(ValueError, match="d in \\{32, 64, 128\\}"):
        get_production_attention_config("fp32", "float32", 48)


def test_stage1g_frozen_fp32_cuda_source_and_launch_geometry_regression():
    import hashlib

    from deepcore.backends.cuda_codegen import attention_launch_params

    frozen = {
        (32, False): (
            "75df2f60a7691f2511f00d99b2c69493663a9bb58dcbbb27cb02fa868e7680ab",
            ((5, 8), (128, 1), 8, 131, 97, 1043662067),
        ),
        (32, True): (
            "1c268a68adc565a26fe3358ba5053bb40553f76bb3f0cdf227137f20b787cd71",
            ((5, 8), (128, 1), 8, 131, 97, 1043662067),
        ),
        (64, False): (
            "48e1d566cd60c14ae0ebe47018fef677f727f92f23b60ed8d45565acc8ca5913",
            ((3, 8), (256, 1), 8, 131, 97, 1040187392),
        ),
        (64, True): (
            "96bb7994ca738111aa9e59f046a5bb90f38b55c394cb87ead20a4f73d466c939",
            ((3, 8), (256, 1), 8, 131, 97, 1040187392),
        ),
        (128, False): (
            "57dd6677363089ebc11799b23e5316b96d3501ce896034dfd83a3978b4ac66e7",
            ((5, 8), (256, 1), 8, 131, 97, 1035273459),
        ),
        (128, True): (
            "46a6b8870ffa6569b2d74679ef888834efc8777b51e84bc69728470f91fd7ce9",
            ((5, 8), (256, 1), 8, 131, 97, 1035273459),
        ),
    }
    for (d, causal), (expected_sha, expected_launch) in frozen.items():
        gb = GraphBuilder()
        q = gb.input("q", (2, 4, 131, d))
        k = gb.input("k", (2, 4, 97, d))
        v = gb.input("v", (2, 4, 97, d))
        g = gb.build(gb.attention(q, k, v, causal=causal, name="attn"))
        src = generate_cuda_source(g)
        assert hashlib.sha256(src.encode()).hexdigest() == expected_sha
        assert attention_launch_params(g, g.node("attn")) == expected_launch


def test_dispatch_attention_determinism_precision_and_arch_evidence():
    from deepcore.backends.attention_registry import dispatch_attention

    sm80 = DeviceProfile(
        arch_name="sm_80", compute_capability=80, max_optin_smem_per_block=166_912, sm_count=108
    )
    sm75 = DeviceProfile(
        arch_name="sm_75", compute_capability=75, max_optin_smem_per_block=65_536, sm_count=40
    )

    # All 12 supported (precision, io_dtype, d) combos distinguish FP16-in32 vs FP16-in16.
    seen_ids = set()
    for prec, dt, expected_prefix in (
        ("fp32", DType.FLOAT32, "fp32_simt_"),
        ("tf32", DType.FLOAT32, "tf32_tc_"),
        ("fp16", DType.FLOAT32, "fp16_in32_tc_"),
        ("fp16", DType.FLOAT16, "fp16_in16_tc_"),
    ):
        for d in (32, 64, 128):
            gb = GraphBuilder()
            q = gb.input("q", (2, 4, 131, d), dtype=dt)
            k = gb.input("k", (2, 4, 97, d), dtype=dt)
            v = gb.input("v", (2, 4, 97, d), dtype=dt)
            prec_arg = None if dt is DType.FLOAT16 else prec
            g = gb.build(gb.attention(q, k, v, precision=prec_arg, name="attn"))

            r1 = dispatch_attention(g, g.node("attn"), device_profile=DEFAULT_RTX2050_PROFILE)
            r2 = dispatch_attention(g, g.node("attn"), device_profile=DEFAULT_RTX2050_PROFILE)
            assert r1 == r2
            assert r1.config_id.startswith(expected_prefix)
            assert r1.precision == prec
            assert r1.io_dtype == dt.value
            assert r1.arch_performance_validated is True
            assert "perf_validated_sm_86" in r1.reason
            assert r1.config.production_enabled is True
            assert r1.config.use_dynamic_smem is False
            seen_ids.add(r1.config_id)

            # SM 8.0 is compatible (CC >= 80) but NOT performance-validated against sm_86 data.
            r_sm80 = dispatch_attention(g, g.node("attn"), device_profile=sm80)
            assert r_sm80.config_id == r1.config_id
            assert r_sm80.arch_performance_validated is False
            assert "compatible_sm_80_perf_unvalidated_evidence_sm_86" in r_sm80.reason

            # SM 7.5 preserves FP32 SIMT and rejects mma.sync configs individually.
            if prec == "fp32":
                r_sm75 = dispatch_attention(g, g.node("attn"), device_profile=sm75)
                assert r_sm75.config_id == r1.config_id
                assert r_sm75.arch_performance_validated is False
                assert "compatible_sm_75_perf_unvalidated_evidence_sm_86" in r_sm75.reason
            else:
                with pytest.raises(RuntimeError, match=r"Compute Capability >= 8\.0"):
                    dispatch_attention(g, g.node("attn"), device_profile=sm75)
    assert len(seen_ids) == 12

    # Unsupported dtype / dimension / grid_y / element count fail clearly.
    for shape_b_h_sq_d, dt, prec, exc, pat in [
        ((1, 2, 16, 48), DType.FLOAT32, "fp32", ValueError, r"d in \{32, 64, 128\}"),
        ((1, 2, 16, 64), DType.FLOAT64, None, NotImplementedError, "float32/float16"),
        ((1, CUDA_MAX_GRID_Y + 1, 16, 64), DType.FLOAT32, "fp32", ValueError, "grid_y"),
        ((1, 1, CUDA_INT32_MAX // 32, 64), DType.FLOAT32, "fp32", OverflowError, "2\\^31"),
    ]:
        gb = GraphBuilder()
        q = gb.input("q", shape_b_h_sq_d, dtype=dt)
        k = gb.input("k", (shape_b_h_sq_d[0], shape_b_h_sq_d[1], 16, shape_b_h_sq_d[3]), dtype=dt)
        v = gb.input("v", (shape_b_h_sq_d[0], shape_b_h_sq_d[1], 16, shape_b_h_sq_d[3]), dtype=dt)
        g = gb.build(gb.attention(q, k, v, precision=prec, name="attn"))
        with pytest.raises(exc, match=pat):
            dispatch_attention(g, g.node("attn"), device_profile=DEFAULT_RTX2050_PROFILE)

    # Empty dimensions return (0, 0) grid cleanly without altering precision.
    gb = GraphBuilder()
    q = gb.input("q", (0, 2, 16, 128))
    k = gb.input("k", (0, 2, 16, 128))
    v = gb.input("v", (0, 2, 16, 128))
    g_empty = gb.build(gb.attention(q, k, v, precision="tf32", name="attn"))
    r_empty = dispatch_attention(
        g_empty, g_empty.node("attn"), device_profile=DEFAULT_RTX2050_PROFILE
    )
    assert r_empty.grid == (0, 0)
    assert r_empty.precision == "tf32"

    # Architecture-evidence distinction across sm_80, sm_89, sm_90 (compatible != perf-validated).
    for cc, arch in ((80, "sm_80"), (89, "sm_89"), (90, "sm_90")):
        prof = DeviceProfile(
            arch_name=arch, compute_capability=cc, max_optin_smem_per_block=166_912
        )
        gb_a = GraphBuilder()
        g_a = gb_a.build(
            gb_a.attention(
                gb_a.input("q", (2, 4, 128, 128)),
                gb_a.input("k", (2, 4, 128, 128)),
                gb_a.input("v", (2, 4, 128, 128)),
                precision="fp16",
                name="attn",
            )
        )
        res_a = dispatch_attention(g_a, g_a.node("attn"), device_profile=prof)
        assert res_a.arch_performance_validated is False
        assert res_a.device_profile == prof
        assert f"compatible_{arch}_perf_unvalidated_evidence_sm_86" in res_a.reason


@pytest.mark.cuda
def test_multi_attention_graph_dispatch_caching_and_no_key_collisions():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")

    import numpy as np

    from deepcore import compile_graph
    from deepcore.backends.cuda import CudaBackend
    from deepcore.evaluate import evaluate_graph

    if int(cp.cuda.Device().compute_capability) < 80:
        pytest.skip("Multi-precision Tensor Core graph requires Compute Capability >= 8.0")

    gb = GraphBuilder()
    q64 = gb.input("q64", (1, 2, 65, 64))
    k64 = gb.input("k64", (1, 2, 49, 64))
    v64 = gb.input("v64", (1, 2, 49, 64))
    q128 = gb.input("q128", (1, 2, 65, 128))
    k128 = gb.input("k128", (1, 2, 49, 128))
    v128 = gb.input("v128", (1, 2, 49, 128))
    q128_h = gb.input("q128_h", (1, 2, 65, 128), dtype=DType.FLOAT16)
    k128_h = gb.input("k128_h", (1, 2, 49, 128), dtype=DType.FLOAT16)
    v128_h = gb.input("v128_h", (1, 2, 49, 128), dtype=DType.FLOAT16)

    a_same1 = gb.attention(q64, k64, v64, name="a_same1")
    a_same2 = gb.attention(q64, k64, v64, name="a_same2")
    a_d128 = gb.attention(q128, k128, v128, name="a_d128")
    a_tf32 = gb.attention(q128, k128, v128, precision="tf32", name="a_tf32")
    a_fp16_32 = gb.attention(q128, k128, v128, precision="fp16", name="a_fp16_32")
    a_fp16_16 = gb.attention(q128_h, k128_h, v128_h, name="a_fp16_16")
    graph = gb.build(a_same1, a_same2, a_d128, a_tf32, a_fp16_32, a_fp16_16)

    backend = compile_graph(graph, backend="cuda", optimize=True)
    assert isinstance(backend, CudaBackend)
    d_map = backend.attention_dispatches
    assert set(d_map) == {"a_same1", "a_same2", "a_d128", "a_tf32", "a_fp16_32", "a_fp16_16"}
    assert d_map["a_same1"].config_id == "fp32_simt_d64_br64_bc64_w8_ovl_swz"
    assert d_map["a_same2"].config_id == "fp32_simt_d64_br64_bc64_w8_ovl_swz"
    assert d_map["a_d128"].config_id == "fp32_simt_d128_br32_bc32_w8_ovl_swz"
    assert d_map["a_tf32"].config_id == "tf32_tc_d128_br64_bc16_w4_ovl"
    assert d_map["a_fp16_32"].config_id == "fp16_in32_tc_d128_br64_bc16_w4_ovl"
    assert d_map["a_fp16_16"].config_id == "fp16_in16_tc_d128_br64_bc16_w4_ovl"
    assert d_map["a_fp16_32"].io_dtype == "float32"
    assert d_map["a_fp16_16"].io_dtype == "float16"

    rng = np.random.default_rng(31415)
    inputs = {
        "q64": rng.normal(0.0, 0.5, (1, 2, 65, 64)).astype(np.float32),
        "k64": rng.normal(0.0, 0.5, (1, 2, 49, 64)).astype(np.float32),
        "v64": rng.normal(0.0, 0.5, (1, 2, 49, 64)).astype(np.float32),
        "q128": rng.normal(0.0, 0.5, (1, 2, 65, 128)).astype(np.float32),
        "k128": rng.normal(0.0, 0.5, (1, 2, 49, 128)).astype(np.float32),
        "v128": rng.normal(0.0, 0.5, (1, 2, 49, 128)).astype(np.float32),
        "q128_h": rng.normal(0.0, 0.5, (1, 2, 65, 128)).astype(np.float16),
        "k128_h": rng.normal(0.0, 0.5, (1, 2, 49, 128)).astype(np.float16),
        "v128_h": rng.normal(0.0, 0.5, (1, 2, 49, 128)).astype(np.float16),
    }
    expected = evaluate_graph(graph, inputs)
    actual = {k: cp.asnumpy(v) for k, v in backend.run(inputs).items()}
    for name in ("a_same1", "a_same2", "a_d128"):
        np.testing.assert_allclose(actual[name], expected[name], rtol=2e-4, atol=2e-4)
    for name in ("a_tf32", "a_fp16_32"):
        np.testing.assert_allclose(actual[name], expected[name], rtol=1e-3, atol=1e-3)
    assert actual["a_fp16_16"].dtype == np.float16
    np.testing.assert_allclose(
        actual["a_fp16_16"].astype(np.float32),
        expected["a_fp16_16"].astype(np.float32),
        rtol=3e-3,
        atol=3e-3,
    )


@pytest.mark.cuda
def test_registry_metadata_matches_live_nvrtc_attributes_on_gpu():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")

    from deepcore import compile_graph
    from deepcore.backends.cuda import CudaBackend

    profile = DeviceProfile.from_cupy_device()
    for cfg in ATTENTION_CONFIG_REGISTRY:
        if not cfg.production_enabled:
            continue
        if profile.compute_capability < cfg.min_compute_capability:
            continue
        validate_attention_config_for_device(cfg, profile)
        builder = GraphBuilder()
        dt = DType(cfg.io_dtype)
        q = builder.input("q", (2, 8, 1024, cfg.head_dim), dtype=dt)
        k = builder.input("k", (2, 8, 1024, cfg.head_dim), dtype=dt)
        v = builder.input("v", (2, 8, 1024, cfg.head_dim), dtype=dt)
        prec_arg = None if dt is DType.FLOAT16 else cfg.precision
        graph = builder.build(builder.attention(q, k, v, precision=prec_arg, name="attn"))
        backend = compile_graph(graph, backend="cuda", optimize=True)
        assert isinstance(backend, CudaBackend)
        assert backend.attention_dispatches["attn"].config_id == cfg.config_id
        assert backend.attention_dispatches["attn"].arch_performance_validated is (
            profile.arch_name == cfg.target_arch
        )
        attrs = dict(backend._kernels["attn"].attributes)
        assert int(attrs["shared_size_bytes"]) == cfg.static_smem_bytes
        assert int(attrs["local_size_bytes"]) == cfg.local_bytes
        if profile.arch_name == cfg.target_arch:
            assert int(attrs["num_regs"]) == cfg.regs_per_thread


def test_causal_offset_validation_and_semantics_cpu():
    from typing import Any, cast

    import numpy as np

    from deepcore import GraphValidationError
    from deepcore.backends.attention_registry import dispatch_attention
    from deepcore.evaluate import evaluate_graph

    rng = np.random.default_rng(20261223)

    # None vs explicit 0: identical numerical output, distinct IR attr & dispatch field.
    q = rng.normal(0.0, 0.5, (1, 2, 5, 32)).astype(np.float32)
    k = rng.normal(0.0, 0.5, (1, 2, 9, 32)).astype(np.float32)
    v = rng.normal(0.0, 0.5, (1, 2, 9, 32)).astype(np.float32)
    b_none = GraphBuilder()
    g_none = b_none.build(
        b_none.attention(
            b_none.input("q", q.shape),
            b_none.input("k", k.shape),
            b_none.input("v", v.shape),
            causal=True,
            name="attn",
        )
    )
    b_zero = GraphBuilder()
    g_zero = b_zero.build(
        b_zero.attention(
            b_zero.input("q", q.shape),
            b_zero.input("k", k.shape),
            b_zero.input("v", v.shape),
            causal=True,
            causal_offset=0,
            name="attn",
        )
    )
    assert "causal_offset" not in g_none.node("attn").attrs
    assert g_zero.node("attn").attrs["causal_offset"] == 0
    assert dispatch_attention(g_none, g_none.node("attn")).causal_offset is None
    assert dispatch_attention(g_zero, g_zero.node("attn")).causal_offset == 0
    np.testing.assert_array_equal(
        evaluate_graph(g_none, {"q": q, "k": k, "v": v})["attn"],
        evaluate_graph(g_zero, {"q": q, "k": k, "v": v})["attn"],
    )

    # Square causal, single-token KV-cache decode, chunked prefill, and empty keys.
    for shape_q, shape_k, offset in [
        ((1, 2, 7, 32), (1, 2, 7, 32), 0),
        ((1, 2, 1, 32), (1, 2, 19, 32), 18),
        ((1, 2, 4, 32), (1, 2, 16, 32), 12),
        ((1, 2, 3, 32), (1, 2, 0, 32), 5),
        ((1, 2, 0, 32), (1, 2, 9, 32), 2_147_483_647),
        ((1, 2, 5, 32), (1, 2, 9, 32), 2_147_483_647 - 4),
    ]:
        gb = GraphBuilder()
        g = gb.build(
            gb.attention(
                gb.input("q", shape_q),
                gb.input("k", shape_k),
                gb.input("v", shape_k),
                causal=True,
                causal_offset=offset,
                name="attn",
            )
        )
        qh = rng.normal(0.0, 0.5, shape_q).astype(np.float32)
        kh = rng.normal(0.0, 0.5, shape_k).astype(np.float32)
        vh = rng.normal(0.0, 0.5, shape_k).astype(np.float32)
        out = evaluate_graph(g, {"q": qh, "k": kh, "v": vh})["attn"]
        assert out.shape == shape_q
        if shape_k[2] == 0:
            np.testing.assert_array_equal(out, np.zeros(shape_q, dtype=np.float32))
        elif shape_q[2] == 1 and offset == shape_k[2] - 1:
            # Attending to all keys equals non-causal attention for that single query.
            gb_nc = GraphBuilder()
            g_nc = gb_nc.build(
                gb_nc.attention(
                    gb_nc.input("q", shape_q),
                    gb_nc.input("k", shape_k),
                    gb_nc.input("v", shape_k),
                    causal=False,
                    name="attn",
                )
            )
            np.testing.assert_allclose(
                out, evaluate_graph(g_nc, {"q": qh, "k": kh, "v": vh})["attn"], rtol=0, atol=0
            )

    # Reject negative, bool, non-int, and overflow offsets.
    for bad_offset, sq in [
        (-1, 4),
        (True, 4),
        (False, 4),
        (1.5, 4),
        ("2", 4),
        (2_147_483_648, 0),
        (2_147_483_647 - 3, 5),
    ]:
        gb_bad = GraphBuilder()
        with pytest.raises(GraphValidationError):
            gb_bad.attention(
                gb_bad.input("q", (1, 1, sq, 32)),
                gb_bad.input("k", (1, 1, 8, 32)),
                gb_bad.input("v", (1, 1, 8, 32)),
                causal=True,
                causal_offset=cast(Any, bad_offset),
            )


@pytest.mark.cuda
def test_causal_offset_cuda_parity_across_precisions():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")

    import numpy as np

    from deepcore import compile_graph
    from deepcore.evaluate import evaluate_graph

    rng = np.random.default_rng(20261224)
    cases = [
        ("decode_full", (1, 2, 1, 64), (1, 2, 97, 64), 96),
        ("decode_zero", (1, 2, 1, 64), (1, 2, 97, 64), 0),
        ("chunked_prefill", (1, 2, 7, 128), (1, 2, 97, 128), 50),
        ("boundary_offset", (1, 2, 5, 32), (1, 2, 33, 32), 2_147_483_647 - 4),
        ("empty_keys", (1, 2, 3, 64), (1, 2, 0, 64), 10),
    ]
    modes = [
        (DType.FLOAT32, "fp32", 2e-4),
        (DType.FLOAT32, "tf32", 1e-3),
        (DType.FLOAT32, "fp16", 1e-3),
        (DType.FLOAT16, None, 3e-3),
    ]
    for _name, q_shape, k_shape, offset in cases:
        for dt, prec, tol in modes:
            np_dt = np.float16 if dt is DType.FLOAT16 else np.float32
            qh = rng.normal(0.0, 0.5, q_shape).astype(np_dt)
            kh = rng.normal(0.0, 0.5, k_shape).astype(np_dt)
            vh = rng.normal(0.0, 0.5, k_shape).astype(np_dt)
            gb = GraphBuilder()
            g = gb.build(
                gb.attention(
                    gb.input("q", q_shape, dtype=dt),
                    gb.input("k", k_shape, dtype=dt),
                    gb.input("v", k_shape, dtype=dt),
                    causal=True,
                    causal_offset=offset,
                    precision=prec,
                    name="attn",
                )
            )
            exp = evaluate_graph(g, {"q": qh, "k": kh, "v": vh})["attn"]
            be = compile_graph(g, backend="cuda", optimize=True)
            act = cp.asnumpy(be.run({"q": qh, "k": kh, "v": vh})["attn"])
            assert act.dtype == np_dt
            np.testing.assert_allclose(
                act.astype(np.float32), exp.astype(np.float32), rtol=tol, atol=tol
            )
