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

    # Verify C++ runner plan export and generate_cuda_source resolve auto identically across modes.
    from deepcore.backends.cuda_codegen import generate_cuda_source, resolve_matmul_mode

    for m, k, n, expected_mode, expected_grid in (
        (15, 256, 32, "naive", (2, 1)),
        (32, 256, 32, "tiled", (2, 2)),
        (128, 256, 256, "tiled_reg", (4, 2)),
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

    # Verify C++ runner plan export and generate_cuda_source resolve auto identically across modes.
    from deepcore.backends.cuda_codegen import generate_cuda_source, resolve_matmul_mode

    for m, k, n, expected_mode, expected_grid in (
        (15, 256, 32, "naive", (2, 1)),
        (32, 256, 32, "tiled", (2, 2)),
        (128, 256, 256, "tiled_reg", (4, 2)),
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

    with pytest.raises(ValueError, match="matmul_mode"):
        export_execution_plan(graph, inputs, tmp_path, matmul_mode="cublas")

    # Unsupported unfused primitive ops (e.g. reshape) fail explicitly on C++ plan export.
    rb = GraphBuilder()
    rx = rb.input("x", (2, 3))
    rg = rb.build(rb.reshape(rx, (3, 2)))
    with pytest.raises(ValueError, match="currently supports"):
        export_execution_plan(rg, {"x": np.zeros((2, 3), dtype=np.float32)}, tmp_path)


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
