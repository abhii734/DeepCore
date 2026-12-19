from __future__ import annotations

import numpy as np
import pytest

from deepcore import GraphBuilder
from deepcore.cpp_runner import (
    export_execution_plan,
    find_cxx_compiler,
    find_nvrtc_library,
    run_cpp_plan,
)
from deepcore.evaluate import evaluate_graph
from deepcore.examples import build_mlp
from deepcore.passes import optimize_graph


def test_export_execution_plan_emits_manifest_and_kernels(tmp_path):
    builder = GraphBuilder()
    x = builder.input("x", (2, 4))
    w = builder.constant(np.ones((4, 3), dtype=np.float32), name="w")
    b = builder.constant(np.zeros((3,), dtype=np.float32), name="b")
    mm = builder.matmul(x, w)
    out = builder.softmax(builder.layernorm(builder.relu(builder.add(mm, b))), axis=-1)
    total = builder.sum(out)
    graph = optimize_graph(builder.build(out, total))
    inputs = {"x": np.arange(8, dtype=np.float32).reshape(2, 4)}

    plan_path = export_execution_plan(graph, inputs, tmp_path, matmul_mode="tiled_reg")
    text = plan_path.read_text(encoding="utf-8")
    assert "CUDA_SOURCE" in text
    assert "BUFFER" in text
    assert "OP " in text
    assert "OUTPUT " in text
    assert (tmp_path / "kernels.cu").is_file()
    assert "double acc[4][4]" in (tmp_path / "kernels.cu").read_text(
        encoding="utf-8"
    ) or "float acc[4][4]" in (tmp_path / "kernels.cu").read_text(encoding="utf-8")

    auto_dir = tmp_path / "auto"
    auto_plan = export_execution_plan(graph, inputs, auto_dir, matmul_mode="auto")
    assert "OP " in auto_plan.read_text(encoding="utf-8")

    # Verify C++ runner plan export and generate_cuda_source resolve auto and launch dims identically.
    from deepcore.backends.cuda_codegen import generate_cuda_source, resolve_matmul_mode

    for m, k, n, expected_mode, expected_grid, expected_block in (
        (15, 256, 32, "naive", (2, 1), (16, 16)),
        (32, 256, 32, "tiled", (2, 2), (16, 16)),
        (128, 256, 256, "tiled_reg", (4, 2), (16, 16)),
        (512, 512, 512, "tiled_reg", (8, 4), (8, 16)),
    ):
        cb = GraphBuilder()
        cx = cb.input("x", (m, k))
        cw = cb.constant(np.ones((k, n), dtype=np.float32), name="w")
        cg = cb.build(cb.matmul(cx, cw, name="mm"))
        assert resolve_matmul_mode(cg, cg.node("mm"), "auto") == expected_mode
        c_dir = tmp_path / f"consistency_{m}_{k}_{n}"
        c_plan = export_execution_plan(
            cg, {"x": np.ones((m, k), dtype=np.float32)}, c_dir, matmul_mode="auto"
        )
        assert (c_dir / "kernels.cu").read_text(encoding="utf-8") == generate_cuda_source(
            cg, matmul_mode="auto"
        )
        mm_line = next(
            line
            for line in c_plan.read_text(encoding="utf-8").splitlines()
            if line.startswith("OP ")
        )
        parts = mm_line.split()
        assert (int(parts[4]), int(parts[5])) == expected_grid
        assert (int(parts[6]), int(parts[7])) == expected_block

    with pytest.raises(ValueError, match="matmul_mode"):
        export_execution_plan(graph, inputs, tmp_path, matmul_mode="cublas")

    # Unsupported unfused primitive ops (e.g. reshape) fail explicitly on C++ plan export.
    rb = GraphBuilder()
    rx = rb.input("x", (2, 3))
    rg = rb.build(rb.reshape(rx, (3, 2)))
    with pytest.raises(ValueError, match="currently supports"):
        export_execution_plan(rg, {"x": np.zeros((2, 3), dtype=np.float32)}, tmp_path)


def test_build_cpp_runner_missing_source_gives_clear_error(monkeypatch, tmp_path):
    import subprocess

    import deepcore.cpp_runner as cpp_module

    def _unexpected(*_args, **_kwargs):
        raise AssertionError("Compiler lookup/invocation must not run when C++ source is missing")

    monkeypatch.setattr(cpp_module, "_CPP_SOURCE", tmp_path / "missing" / "deepcore_runner.cpp")
    monkeypatch.setattr(cpp_module, "find_cxx_compiler", _unexpected)
    monkeypatch.setattr(subprocess, "run", _unexpected)
    with pytest.raises(RuntimeError, match="source checkout or editable installation"):
        cpp_module.build_cpp_runner(build_dir=tmp_path / "build")


def test_cpp_runner_build_and_run_with_mocked_subprocess(monkeypatch, tmp_path):
    import subprocess

    import deepcore.cpp_runner as cpp_module
    from deepcore.evaluate import evaluate_graph
    from deepcore.examples import build_mlp

    monkeypatch.setattr(cpp_module, "find_cxx_compiler", lambda: None)
    with pytest.raises(RuntimeError, match="No C\\+\\+20 compiler"):
        cpp_module.build_cpp_runner(build_dir=tmp_path / "missing")

    # Exercise CUDA_PATH fallback lookup for NVRTC without touching the system environment.
    monkeypatch.setenv("CUDA_PATH", str(tmp_path / "cuda"))
    if cpp_module.sys.platform == "win32":
        nvrtc_bin = tmp_path / "cuda" / "bin"
        nvrtc_bin.mkdir(parents=True)
        (nvrtc_bin / "nvrtc64_120_0.dll").write_bytes(b"")
    else:
        nvrtc_lib = tmp_path / "cuda" / "lib64"
        nvrtc_lib.mkdir(parents=True)
        (nvrtc_lib / "libnvrtc.so.12").write_bytes(b"")
    monkeypatch.setattr(cpp_module.sys, "prefix", str(tmp_path / "empty_venv"))
    assert cpp_module.find_nvrtc_library() is not None

    fake_exe = (
        tmp_path
        / "build"
        / ("deepcore_runner.exe" if cpp_module.sys.platform == "win32" else "deepcore_runner")
    )
    monkeypatch.setattr(cpp_module, "find_cxx_compiler", lambda: "g++")
    monkeypatch.setattr(cpp_module, "find_nvrtc_library", lambda: tmp_path / "nvrtc.dll")

    graph, inputs = build_mlp(width=4, batch=2)
    optimized = optimize_graph(graph)
    expected = evaluate_graph(graph, inputs)

    def _fake_run(cmd, **_kwargs):
        if str(cpp_module._CPP_SOURCE) in cmd:
            fake_exe.parent.mkdir(parents=True, exist_ok=True)
            fake_exe.write_bytes(b"exe")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        for name, arr in expected.items():
            (tmp_path / "work" / f"out_{name}.bin").write_bytes(np.ascontiguousarray(arr).tobytes())
        return subprocess.CompletedProcess(
            cmd,
            0,
            "device=Fake GPU\nbuffers_allocated=2\nops_executed=2\ncpp_cuda_events_median_ms=0.025000\n",
            "",
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)
    res = run_cpp_plan(optimized, inputs, tmp_path / "work", build_dir=tmp_path / "build")
    assert res.device == "Fake GPU"
    assert res.cpp_cuda_events_median_ms == 0.025
    for name, arr in expected.items():
        np.testing.assert_allclose(res.outputs[name], arr)


def test_find_cxx_compiler_rejects_32bit_and_broken_compilers(monkeypatch, tmp_path):
    import subprocess

    import deepcore.cpp_runner as cpp_module

    monkeypatch.setattr(
        cpp_module.shutil, "which", lambda name: "old_g++.exe" if name == "g++" else None
    )
    monkeypatch.setattr(cpp_module.Path, "home", classmethod(lambda _cls: tmp_path))

    def _raise_oserror(*_args, **_kwargs):
        raise OSError(623, "Illegal System DLL Relocation")

    monkeypatch.setattr(subprocess, "run", _raise_oserror)
    assert cpp_module._supports_cpp20_x64("old_g++.exe") is False
    assert cpp_module.find_cxx_compiler() is None

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 0, "mingw32\n", ""),
    )
    assert cpp_module._supports_cpp20_x64("old_g++.exe") is False
    assert cpp_module.find_cxx_compiler() is None


@pytest.mark.cuda
def test_cpp_runner_executes_mlp_on_gpu_and_matches_numpy(tmp_path):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")
    if find_cxx_compiler() is None or find_nvrtc_library() is None:
        pytest.skip("C++20 compiler or NVRTC shared library unavailable")

    graph, inputs = build_mlp(width=64, batch=32, seed=7)
    optimized = optimize_graph(graph)
    expected = evaluate_graph(graph, inputs)
    result = run_cpp_plan(optimized, inputs, tmp_path, matmul_mode="tiled", warmup=2, repeat=5)

    assert result.buffers_allocated > 0
    assert result.ops_executed == 2  # tiled matmul + fused elementwise region
    assert result.cpp_cuda_events_median_ms >= 0.0
    for name in expected:
        np.testing.assert_allclose(result.outputs[name], expected[name], rtol=2e-5, atol=2e-5)

    auto_graph, auto_inputs = build_mlp(width=256, batch=128, seed=11)
    auto_opt = optimize_graph(auto_graph)
    auto_expected = evaluate_graph(auto_graph, auto_inputs)
    auto_result = run_cpp_plan(
        auto_opt, auto_inputs, tmp_path / "auto_gpu", matmul_mode="auto", warmup=2, repeat=5
    )
    assert auto_result.ops_executed == 2
    for name in auto_expected:
        np.testing.assert_allclose(
            auto_result.outputs[name], auto_expected[name], rtol=2e-4, atol=2e-5
        )


@pytest.mark.cuda
def test_cpp_runner_executes_fused_attention_on_gpu(tmp_path):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")
    if find_cxx_compiler() is None or find_nvrtc_library() is None:
        pytest.skip("C++20 compiler or NVRTC shared library unavailable")

    rng = np.random.default_rng(888)
    for d, causal in ((32, False), (64, True), (128, False)):
        builder = GraphBuilder()
        q = builder.input("q", (2, 4, 131, d))
        k = builder.input("k", (2, 4, 97, d))
        v = builder.input("v", (2, 4, 97, d))
        graph = builder.build(builder.attention(q, k, v, causal=causal, name="attn"))
        inputs = {
            "q": rng.normal(0.0, 0.5, (2, 4, 131, d)).astype(np.float32),
            "k": rng.normal(0.0, 0.5, (2, 4, 97, d)).astype(np.float32),
            "v": rng.normal(0.0, 0.5, (2, 4, 97, d)).astype(np.float32),
        }
        expected = evaluate_graph(graph, inputs)["attn"]
        res = run_cpp_plan(graph, inputs, tmp_path / f"attn_{d}_{causal}", warmup=2, repeat=5)
        assert res.ops_executed == 1
        assert res.buffers_allocated == 1
        np.testing.assert_allclose(res.outputs["attn"], expected, rtol=2e-4, atol=2e-4)

    if int(cp.cuda.Device().compute_capability) >= 80:
        from deepcore import DType

        for precision in ("tf32", "fp16"):
            b_tc = GraphBuilder()
            q = b_tc.input("q", (2, 4, 131, 128))
            k = b_tc.input("k", (2, 4, 97, 128))
            v = b_tc.input("v", (2, 4, 97, 128))
            g_tc = b_tc.build(b_tc.attention(q, k, v, precision=precision, name="attn"))
            in_tc = {
                "q": rng.normal(0.0, 0.5, (2, 4, 131, 128)).astype(np.float32),
                "k": rng.normal(0.0, 0.5, (2, 4, 97, 128)).astype(np.float32),
                "v": rng.normal(0.0, 0.5, (2, 4, 97, 128)).astype(np.float32),
            }
            exp_tc = evaluate_graph(g_tc, in_tc)["attn"]
            res_tc = run_cpp_plan(
                g_tc, in_tc, tmp_path / f"attn_tc_{precision}", warmup=2, repeat=5
            )
            assert res_tc.ops_executed == 1
            np.testing.assert_allclose(res_tc.outputs["attn"], exp_tc, rtol=1e-3, atol=1e-3)

        b_h16 = GraphBuilder()
        qh = b_h16.input("q", (2, 4, 131, 128), dtype=DType.FLOAT16)
        kh = b_h16.input("k", (2, 4, 97, 128), dtype=DType.FLOAT16)
        vh = b_h16.input("v", (2, 4, 97, 128), dtype=DType.FLOAT16)
        g_h16 = b_h16.build(b_h16.attention(qh, kh, vh, name="attn"))
        in_h16 = {
            "q": rng.normal(0.0, 0.5, (2, 4, 131, 128)).astype(np.float16),
            "k": rng.normal(0.0, 0.5, (2, 4, 97, 128)).astype(np.float16),
            "v": rng.normal(0.0, 0.5, (2, 4, 97, 128)).astype(np.float16),
        }
        exp_h16 = evaluate_graph(g_h16, in_h16)["attn"]
        res_h16 = run_cpp_plan(g_h16, in_h16, tmp_path / "attn_tc_fp16io", warmup=2, repeat=5)
        assert res_h16.ops_executed == 1
        assert res_h16.outputs["attn"].dtype == np.float16
        np.testing.assert_allclose(
            res_h16.outputs["attn"].astype(np.float32),
            exp_h16.astype(np.float32),
            rtol=3e-3,
            atol=3e-3,
        )

        # Verify META line matches Python CudaBackend dispatch verbatim and rejects invalid META.
        from deepcore.backends.attention_registry import DeviceProfile, dispatch_attention

        plan_text = (tmp_path / "attn_tc_fp16io" / "plan.dplan").read_text(encoding="utf-8")
        expected_dispatch = dispatch_attention(
            g_h16, g_h16.node("attn"), device_profile=DeviceProfile.from_cupy_device()
        )
        expected_meta = (
            f"META attn {expected_dispatch.config_id} fp16 float16 "
            f"{expected_dispatch.config.static_smem_bytes} "
            f"{expected_dispatch.config.dynamic_smem_bytes} "
            f"{expected_dispatch.config.min_compute_capability} "
            f"{expected_dispatch.config.target_arch}"
        )
        assert expected_meta in plan_text.splitlines()


def test_cpp_plan_export_shares_attention_dispatcher_and_guards(tmp_path):
    from deepcore import DType
    from deepcore.backends.attention_registry import CUDA_MAX_GRID_Y, DeviceProfile
    from deepcore.cpp_runner import export_execution_plan

    sm75 = DeviceProfile(arch_name="sm_75", compute_capability=75, max_optin_smem_per_block=65_536)
    sm86 = DeviceProfile(arch_name="sm_86", compute_capability=86, max_optin_smem_per_block=101_376)

    # Pre-Ampere allows FP32 SIMT export while rejecting TF32/FP16 mma.sync export.
    gb_fp32 = GraphBuilder()
    g_fp32 = gb_fp32.build(
        gb_fp32.attention(
            gb_fp32.input("q", (1, 2, 16, 64)),
            gb_fp32.input("k", (1, 2, 16, 64)),
            gb_fp32.input("v", (1, 2, 16, 64)),
            name="attn",
        )
    )
    in_zero = {
        "q": np.zeros((1, 2, 16, 64), dtype=np.float32),
        "k": np.zeros((1, 2, 16, 64), dtype=np.float32),
        "v": np.zeros((1, 2, 16, 64), dtype=np.float32),
    }
    plan_path = export_execution_plan(g_fp32, in_zero, tmp_path / "sm75_fp32", device_profile=sm75)
    assert "META attn fp32_simt_d64_br64_bc64_w8_ovl_swz fp32 float32 34816 0 0 sm_86" in (
        plan_path.read_text(encoding="utf-8").splitlines()
    )

    gb_tf32 = GraphBuilder()
    g_tf32 = gb_tf32.build(
        gb_tf32.attention(
            gb_tf32.input("q", (1, 2, 16, 128)),
            gb_tf32.input("k", (1, 2, 16, 128)),
            gb_tf32.input("v", (1, 2, 16, 128)),
            precision="tf32",
            name="attn",
        )
    )
    in_128 = {
        "q": np.zeros((1, 2, 16, 128), dtype=np.float32),
        "k": np.zeros((1, 2, 16, 128), dtype=np.float32),
        "v": np.zeros((1, 2, 16, 128), dtype=np.float32),
    }
    with pytest.raises(RuntimeError, match=r"Compute Capability >= 8\.0"):
        export_execution_plan(g_tf32, in_128, tmp_path / "sm75_tf32", device_profile=sm75)

    # Matching grid_y <= 65535 and unsupported d/dtype checks in C++ plan exporter.
    gb_grid = GraphBuilder()
    g_grid = gb_grid.build(
        gb_grid.attention(
            gb_grid.input("q", (1, CUDA_MAX_GRID_Y + 1, 1, 32)),
            gb_grid.input("k", (1, CUDA_MAX_GRID_Y + 1, 1, 32)),
            gb_grid.input("v", (1, CUDA_MAX_GRID_Y + 1, 1, 32)),
            name="attn",
        )
    )
    with pytest.raises(ValueError, match="grid_y"):
        export_execution_plan(
            g_grid,
            {
                "q": np.zeros((1, CUDA_MAX_GRID_Y + 1, 1, 32), dtype=np.float32),
                "k": np.zeros((1, CUDA_MAX_GRID_Y + 1, 1, 32), dtype=np.float32),
                "v": np.zeros((1, CUDA_MAX_GRID_Y + 1, 1, 32), dtype=np.float32),
            },
            tmp_path / "bad_grid",
            device_profile=sm86,
        )

    gb_fp64 = GraphBuilder()
    g_fp64 = gb_fp64.build(
        gb_fp64.attention(
            gb_fp64.input("q", (1, 1, 8, 32), dtype=DType.FLOAT64),
            gb_fp64.input("k", (1, 1, 8, 32), dtype=DType.FLOAT64),
            gb_fp64.input("v", (1, 1, 8, 32), dtype=DType.FLOAT64),
            name="attn",
        )
    )
    with pytest.raises(NotImplementedError, match="float32/float16"):
        export_execution_plan(
            g_fp64,
            {
                "q": np.zeros((1, 1, 8, 32), dtype=np.float64),
                "k": np.zeros((1, 1, 8, 32), dtype=np.float64),
                "v": np.zeros((1, 1, 8, 32), dtype=np.float64),
            },
            tmp_path / "bad_dt",
            device_profile=sm86,
        )


@pytest.mark.cuda
def test_cpp_runner_executable_rejects_tampered_meta_and_limits(tmp_path):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")
    if find_cxx_compiler() is None or find_nvrtc_library() is None:
        pytest.skip("C++20 compiler or NVRTC shared library unavailable")

    import subprocess

    from deepcore.cpp_runner import build_cpp_runner, export_execution_plan

    exe = build_cpp_runner()
    nvrtc = find_nvrtc_library()
    assert nvrtc is not None

    gb = GraphBuilder()
    q = gb.input("q", (1, 2, 16, 64))
    k = gb.input("k", (1, 2, 16, 64))
    v = gb.input("v", (1, 2, 16, 64))
    g = gb.build(gb.attention(q, k, v, name="attn"))
    inputs = {
        "q": np.zeros((1, 2, 16, 64), dtype=np.float32),
        "k": np.zeros((1, 2, 16, 64), dtype=np.float32),
        "v": np.zeros((1, 2, 16, 64), dtype=np.float32),
    }
    base_plan_path = export_execution_plan(g, inputs, tmp_path / "base")
    base_lines = base_plan_path.read_text(encoding="utf-8").splitlines()
    meta_idx = next(i for i, ln in enumerate(base_lines) if ln.startswith("META attn "))
    op_idx = next(i for i, ln in enumerate(base_lines) if ln.startswith("OP attn "))
    buf_idx = next(i for i, ln in enumerate(base_lines) if ln.startswith("BUFFER "))

    cases: list[tuple[str, list[str], str]] = []

    def with_meta(new_meta: str, name: str, expect: str) -> None:
        lines = list(base_lines)
        lines[meta_idx] = new_meta
        cases.append((name, lines, expect))

    # 1. Unsupported min_cc (higher than RTX 2050 CC 86)
    with_meta(
        "META attn fp32_simt_d64_br64_bc64_w8_ovl_swz fp32 float32 34816 0 99 sm_99",
        "unsupported_min_cc",
        "requires CC >= 99",
    )
    # 2. Nonzero dynamic shared memory
    with_meta(
        "META attn fp32_simt_d128_br64_bc64_w8_ovl_dynsmem_exp fp32 float32 0 67584 0 sm_86",
        "nonzero_dyn_smem",
        "dynamic SMEM",
    )
    # 3. Static shared memory above device 49,152 B limit
    with_meta(
        "META attn fp32_simt_d64_br64_bc64_w8_ovl_swz fp32 float32 65536 0 0 sm_86",
        "static_smem_over_limit",
        "exceeding device limit",
    )
    # 4. Invalid config_id
    with_meta(
        "META attn bad;id fp32 float32 34816 0 0 sm_86",
        "invalid_config_id",
        "Invalid configuration identifier",
    )
    # 5. Invalid precision / io_dtype combinations & spoofed min_cc=0 on TC
    with_meta(
        "META attn bad_prec_dt fp32 float16 34816 0 0 sm_86",
        "fp32_with_float16",
        "Invalid precision/io_dtype",
    )
    with_meta(
        "META attn bad_tf32_dt tf32 float16 34816 0 80 sm_86",
        "tf32_with_float16",
        "Invalid precision/io_dtype",
    )
    with_meta(
        "META attn bad_prec bf16 float32 34816 0 80 sm_86",
        "bad_precision",
        "Unsupported precision",
    )
    with_meta(
        "META attn spoof_tc tf32 float32 21760 0 0 sm_86",
        "spoof_tc_min_cc",
        "requires min_cc >= 80",
    )
    # 6. Malformed, trailing-junk, duplicate, and orphan META records
    with_meta("META attn only_two_fields", "malformed_meta", "Malformed META")
    with_meta(
        "META attn fp32_simt_d64_br64_bc64_w8_ovl_swz fp32 float32 34816 0 0 sm_86 EXTRA",
        "trailing_junk_meta",
        "Unexpected trailing token",
    )
    dup_lines = list(base_lines)
    dup_lines.insert(meta_idx + 1, base_lines[meta_idx])
    cases.append(("duplicate_meta", dup_lines, "Duplicate META"))
    orphan_lines = list(base_lines)
    orphan_lines.append("META ghost cfg fp32 float32 0 0 0 sm_86")
    cases.append(("orphan_meta", orphan_lines, "Orphan META"))

    # 7. Grid dimension violations (direct & uint32 wraparound & block limit)
    for tag, gx, gy, bx, expect in [
        ("grid_y_over", 1, 65536, 256, "out-of-range OP"),
        ("grid_y_wrap", 1, 4294967296, 256, "out-of-range OP"),
        ("block_x_over", 1, 2, 2048, "out-of-range OP"),
    ]:
        gl = list(base_lines)
        parts = gl[op_idx].split()
        parts[4], parts[5], parts[6] = str(gx), str(gy), str(bx)
        gl[op_idx] = " ".join(parts)
        cases.append((tag, gl, expect))

    # 8. int32.max element-count violations (bh*sq overflow and oversized BUFFER)
    ov_idx_lines = list(base_lines)
    parts = ov_idx_lines[op_idx].split()
    parts[5] = "50000"  # grid_y = bh = 50000
    parts[11] = "50000"  # scalar bh = 50000
    parts[12] = "50000"  # scalar sq = 50000 -> bh*sq = 2.5e9 > INT32_MAX
    ov_idx_lines[op_idx] = " ".join(parts)
    cases.append(("int32_bh_sq_overflow", ov_idx_lines, "int32.max"))

    ov_buf_lines = list(base_lines)
    bparts = ov_buf_lines[buf_idx].split()
    bparts[2] = str((2_147_483_647 + 16) * 4)  # > int32.max float32 elements
    ov_buf_lines[buf_idx] = " ".join(bparts)
    cases.append(("int32_buffer_overflow", ov_buf_lines, "int32.max"))

    for name, lines, expected_substr in cases:
        p = tmp_path / f"tampered_{name}.dplan"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [str(exe), str(p), "--nvrtc", str(nvrtc), "--warmup", "0", "--repeat", "1"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, f"Expected failure for tampered plan {name}, got 0"
        combined = proc.stdout + "\n" + proc.stderr
        assert expected_substr in combined, f"[{name}] expected {expected_substr!r} in:\n{combined}"


@pytest.mark.cuda
def test_cpp_runner_causal_offset_parity_and_rejection(tmp_path):
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() == 0:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")
    if find_cxx_compiler() is None or find_nvrtc_library() is None:
        pytest.skip("C++20 compiler or NVRTC shared library unavailable")

    import subprocess

    from deepcore.cpp_runner import build_cpp_runner, export_execution_plan

    rng = np.random.default_rng(20261225)
    # Omitted offset preserves 4-scalar OP contract; explicit offset emits 5-scalar OP contract.
    gb_omit = GraphBuilder()
    g_omit = gb_omit.build(
        gb_omit.attention(
            gb_omit.input("q", (1, 2, 1, 64)),
            gb_omit.input("k", (1, 2, 97, 64)),
            gb_omit.input("v", (1, 2, 97, 64)),
            causal=True,
            name="attn",
        )
    )
    inputs_dec = {
        "q": rng.normal(0.0, 0.5, (1, 2, 1, 64)).astype(np.float32),
        "k": rng.normal(0.0, 0.5, (1, 2, 97, 64)).astype(np.float32),
        "v": rng.normal(0.0, 0.5, (1, 2, 97, 64)).astype(np.float32),
    }
    plan_omit = export_execution_plan(g_omit, inputs_dec, tmp_path / "omit")
    op_omit = next(
        ln for ln in plan_omit.read_text(encoding="utf-8").splitlines() if ln.startswith("OP attn ")
    )
    assert op_omit.split()[9] == "4"

    for tag, q_shape, k_shape, offset in [
        ("zero", (1, 2, 1, 64), (1, 2, 97, 64), 0),
        ("kv_decode", (1, 2, 1, 64), (1, 2, 97, 64), 96),
        ("chunked", (1, 2, 5, 64), (1, 2, 49, 64), 20),
    ]:
        gb = GraphBuilder()
        g = gb.build(
            gb.attention(
                gb.input("q", q_shape),
                gb.input("k", k_shape),
                gb.input("v", k_shape),
                causal=True,
                causal_offset=offset,
                name="attn",
            )
        )
        in_data = {
            "q": rng.normal(0.0, 0.5, q_shape).astype(np.float32),
            "k": rng.normal(0.0, 0.5, k_shape).astype(np.float32),
            "v": rng.normal(0.0, 0.5, k_shape).astype(np.float32),
        }
        exp = evaluate_graph(g, in_data)["attn"]
        work = tmp_path / f"off_{tag}"
        res = run_cpp_plan(g, in_data, work, warmup=1, repeat=3)
        op_line = next(
            ln
            for ln in (work / "plan.dplan").read_text(encoding="utf-8").splitlines()
            if ln.startswith("OP attn ")
        )
        parts = op_line.split()
        assert parts[9] == "5"
        assert parts[15] == str(offset)
        np.testing.assert_allclose(res.outputs["attn"], exp, rtol=2e-4, atol=2e-4)

    # Tampered negative / overflow causal_offset rejected independently by deepcore_runner.exe.
    exe = build_cpp_runner()
    nvrtc = find_nvrtc_library()
    assert nvrtc is not None
    chunk_lines = (tmp_path / "off_chunked" / "plan.dplan").read_text(encoding="utf-8").splitlines()
    op_idx = next(i for i, ln in enumerate(chunk_lines) if ln.startswith("OP attn "))
    for bad_name, bad_val, expect in [
        ("neg_offset", "-1", "causal_offset out of range"),
        ("i32_overflow", "2147483645", "overflows int32"),
        ("parse_overflow", "2147483648", "out-of-range OP scalar"),
    ]:
        bad_lines = list(chunk_lines)
        parts = bad_lines[op_idx].split()
        parts[15] = bad_val
        bad_lines[op_idx] = " ".join(parts)
        bp = tmp_path / f"bad_{bad_name}.dplan"
        bp.write_text("\n".join(bad_lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [str(exe), str(bp), "--nvrtc", str(nvrtc), "--warmup", "0", "--repeat", "1"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0
        assert expect in (proc.stdout + "\n" + proc.stderr)
