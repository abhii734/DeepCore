"""Generate publication-grade README figures from real DeepCore benchmark outputs."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np

patches: Any = importlib.import_module("matplotlib.patches")
plt: Any = importlib.import_module("matplotlib.pyplot")

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "docs" / "images"
MLP_JSON = ROOT / "benchmarks" / "results" / "cuda-mlp.json"
GEMM_JSON = ROOT / "benchmarks" / "results" / "cuda-gemm.json"

BG = "#0D1117"
CARD = "#161B22"
BORDER = "#30363D"
TEXT = "#E6EDF3"
MUTED = "#8B949E"
ACCENT_GREEN = "#76B900"
ACCENT_BLUE = "#58A6FF"
ACCENT_ORANGE = "#F0883E"
ACCENT_PURPLE = "#BC8CFF"


def _style_ax(ax: Any) -> None:
    ax.set_facecolor(CARD)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
    ax.tick_params(colors=TEXT, labelsize=9.5)
    ax.yaxis.label.set_color(TEXT)
    ax.xaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)
    ax.grid(axis="y", color=BORDER, linestyle="--", linewidth=0.7, alpha=0.7)
    ax.set_axisbelow(True)


def plot_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=220)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(
        6.0,
        4.82,
        "DeepCore Compiler & Execution Architecture",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color=TEXT,
    )
    ax.text(
        6.0,
        4.48,
        "Typed SSA Graph IR  •  Correctness-First Passes  •  Liveness Buffer Reuse  •  NVRTC & C++20 Execution",
        ha="center",
        va="center",
        fontsize=9.5,
        color=MUTED,
    )

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        lines: list[str],
        color: str,
        title_color: str | None = None,
    ) -> None:
        box = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=CARD,
            edgecolor=color,
            linewidth=1.6,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2,
            y + h - 0.24,
            title,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=title_color or color,
        )
        body = "\n".join(lines)
        ax.text(
            x + w / 2,
            y + (h - 0.34) / 2,
            body,
            ha="center",
            va="center",
            fontsize=8.4,
            color=TEXT,
            linespacing=1.38,
        )

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "->,head_width=0.25,head_length=0.3",
                "color": MUTED,
                "lw": 1.6,
            },
        )

    draw_box(
        0.35,
        2.1,
        2.25,
        1.95,
        "1. Frontends",
        ["GraphBuilder DSL", "Versioned JSON IR", "ONNX Importer", "(Static shapes/dtypes)"],
        ACCENT_BLUE,
    )
    draw_box(
        3.05,
        2.1,
        2.6,
        1.95,
        "2. Optimization Passes",
        [
            "IR + Shape Validation",
            "Dead-Code Elimination",
            "Bounded Constant Folding",
            "CSE + Private-Edge Fusion",
        ],
        ACCENT_PURPLE,
    )
    draw_box(
        6.1,
        2.1,
        2.3,
        1.95,
        "3. Memory Planner",
        [
            "Last-Use Liveness",
            "death < birth Reuse",
            "Same-(shape, dtype) Pool",
            "Pinned Graph Outputs",
        ],
        ACCENT_ORANGE,
    )
    draw_box(
        8.85,
        2.85,
        2.8,
        1.2,
        "4a. NumPy Oracle",
        ["Planned CPU Execution", "Differential Oracle"],
        ACCENT_BLUE,
    )
    draw_box(
        8.85,
        1.45,
        2.8,
        1.2,
        "4b. CuPy + NVRTC",
        ["Fused + Warp Reductions", "Pipelined GEMM + cuBLAS"],
        ACCENT_GREEN,
    )
    draw_box(
        8.85,
        0.2,
        2.8,
        1.05,
        "4c. C++20 Runner",
        ["CUDA Driver + NVRTC", "Zero Python Dispatch"],
        ACCENT_GREEN,
    )

    draw_box(
        0.35,
        0.25,
        8.05,
        1.4,
        "Verification & Hardware Evidence",
        [
            "138 Unit / Differential / Fuzzing / ONNX Runtime / GPU Tests (94.03% Branch Coverage)",
            "CUDA Graph Paired Trials  •  Nsight Compute (ncu) Counters  •  Ruff + ty Static Gates",
        ],
        BORDER,
        title_color=TEXT,
    )

    arrow(2.68, 3.08, 2.98, 3.08)
    arrow(5.73, 3.08, 6.03, 3.08)
    arrow(8.48, 3.35, 8.78, 3.45)
    arrow(8.48, 2.95, 8.78, 2.1)
    arrow(8.48, 2.55, 8.78, 0.78)

    fig.tight_layout(pad=0.3)
    fig.savefig(IMG_DIR / "architecture.png", dpi=220, facecolor=BG)
    plt.close(fig)


def plot_mlp_and_ncu() -> None:
    mlp = json.loads(MLP_JSON.read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=220)
    fig.patch.set_facecolor(BG)
    _style_ax(ax1)
    _style_ax(ax2)

    labels_left = [
        "Baseline\n(Host Wall)",
        "Optimized\n(Host Wall)",
        "Baseline\n(CUDA Events)",
        "Optimized\n(CUDA Events)",
        "C++20 Runner\n(Tiled+Fused)",
    ]
    vals_left = [
        mlp["baseline"]["median_ms"],
        mlp["optimized"]["median_ms"],
        mlp["cuda_events"]["baseline"]["median_ms"],
        mlp["cuda_events"]["optimized"]["median_ms"],
        0.086848,
    ]
    colors_left = [ACCENT_ORANGE, ACCENT_GREEN, ACCENT_ORANGE, ACCENT_GREEN, ACCENT_BLUE]
    bars1 = ax1.bar(labels_left, vals_left, color=colors_left, width=0.56, edgecolor=BORDER)
    ax1.set_title(
        "MLP (256x256 FP32) Median Latency on RTX 2050", fontsize=11, fontweight="bold", pad=10
    )
    ax1.set_ylabel("Latency (ms, lower is better)", fontsize=9.5)
    ax1.set_ylim(0, max(vals_left) * 1.24)
    ax1.tick_params(axis="x", labelsize=8.4)
    for bar, val in zip(bars1, vals_left, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.004,
            f"{val:.3f} ms",
            ha="center",
            va="bottom",
            color=TEXT,
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.annotate(
        "1.35x CUDA-event\nfusion speedup",
        xy=(3, vals_left[3] + 0.017),
        xytext=(3.05, 0.175),
        ha="center",
        color=ACCENT_GREEN,
        fontsize=8.5,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": ACCENT_GREEN, "lw": 1.3},
    )

    # Right panel: Nsight Compute elementwise duration breakdown
    unfused = [6.18, 6.50, 6.08, 6.21]
    unfused_labels = ["cupy_add", "cupy_relu", "cupy_mul", "cupy_tanh"]
    unfused_colors = ["#6E7681", "#8B949E", "#A5B0BA", "#C9D1D9"]
    bottom = 0.0
    for val, lbl, col in zip(unfused, unfused_labels, unfused_colors, strict=True):
        ax2.bar(
            ["Unfused Baseline\n(4 DRAM Launches)"],
            [val],
            bottom=[bottom],
            color=col,
            width=0.45,
            edgecolor=BG,
            label=f"{lbl} ({val:.2f} us)",
        )
        ax2.text(
            0,
            bottom + val / 2,
            f"{lbl}: {val:.2f} us",
            ha="center",
            va="center",
            color="#0D1117",
            fontsize=8.2,
            fontweight="bold",
        )
        bottom += val
    ax2.text(
        0,
        bottom + 0.6,
        f"Total: {bottom:.2f} us",
        ha="center",
        va="bottom",
        color=TEXT,
        fontsize=9,
        fontweight="bold",
    )

    fused_val = 6.82
    ax2.bar(
        ["DeepCore Fused\n(1 Register Kernel)"],
        [fused_val],
        color=ACCENT_GREEN,
        width=0.45,
        edgecolor=BORDER,
    )
    ax2.text(
        1,
        fused_val + 0.6,
        "6.82 us\n(3.66x faster)",
        ha="center",
        va="bottom",
        color=ACCENT_GREEN,
        fontsize=9,
        fontweight="bold",
    )
    ax2.set_title(
        "Nsight Compute (ncu) Elementwise Stage Duration", fontsize=11, fontweight="bold", pad=10
    )
    ax2.set_ylabel("Kernel Duration (us, lower is better)", fontsize=9.5)
    ax2.set_ylim(0, bottom * 1.22)

    fig.suptitle(
        "RTX 2050 Hardware Evidence: End-to-End, CUDA Events, C++20 Runner & Nsight Compute",
        color=TEXT,
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(IMG_DIR / "rtx2050_mlp_ncu.png", dpi=220, facecolor=BG)
    plt.close(fig)


def plot_gemm_scaling() -> None:
    gemm = json.loads(GEMM_JSON.read_text(encoding="utf-8"))
    rows = gemm["results"]
    sizes = [str(r["size"]) for r in rows]
    x = np.arange(len(sizes))
    width = 0.25

    naive_ms = [r["naive"]["median_ms"] for r in rows]
    tiled_ms = [r["tiled"]["median_ms"] for r in rows]
    cublas_ms = [r["cublas"]["median_ms"] for r in rows]

    naive_tf = [r["naive"]["tflops"] for r in rows]
    tiled_tf = [r["tiled"]["tflops"] for r in rows]
    cublas_tf = [r["cublas"]["tflops"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=220)
    fig.patch.set_facecolor(BG)
    _style_ax(ax1)
    _style_ax(ax2)

    b1 = ax1.bar(
        x - width, naive_ms, width, label="Naive CUDA", color=ACCENT_ORANGE, edgecolor=BORDER
    )
    b2 = ax1.bar(
        x, tiled_ms, width, label="16x16 Shared-Memory Tiled", color=ACCENT_GREEN, edgecolor=BORDER
    )
    b3 = ax1.bar(
        x + width, cublas_ms, width, label="cuBLAS (cp.matmul)", color=ACCENT_BLUE, edgecolor=BORDER
    )
    ax1.set_xticks(x, [f"{s}x{s}" for s in sizes])
    ax1.set_title("CUDA-Event GEMM Latency (FP32)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_ylabel("Median Latency (ms, lower is better)", fontsize=9.5)
    ax1.set_ylim(0, max(naive_ms) * 1.2)
    ax1.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.3)
    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.012,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                color=TEXT,
                fontsize=7.6,
            )

    t1 = ax2.bar(
        x - width, naive_tf, width, label="Naive CUDA", color=ACCENT_ORANGE, edgecolor=BORDER
    )
    t2 = ax2.bar(
        x, tiled_tf, width, label="16x16 Shared-Memory Tiled", color=ACCENT_GREEN, edgecolor=BORDER
    )
    t3 = ax2.bar(
        x + width, cublas_tf, width, label="cuBLAS (cp.matmul)", color=ACCENT_BLUE, edgecolor=BORDER
    )
    ax2.set_xticks(x, [f"{s}x{s}" for s in sizes])
    ax2.set_title("Achieved GEMM Throughput (FP32)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylabel("Throughput (TFLOP/s, higher is better)", fontsize=9.5)
    ax2.set_ylim(0, max(cublas_tf) * 1.2)
    ax2.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.3)
    for bars in (t1, t2, t3):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.03,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                color=TEXT,
                fontsize=7.6,
            )

    fig.suptitle(
        "RTX 2050 Custom CUDA GEMM vs. cuBLAS Reference (10 Warmup, 30 Repeats)",
        color=TEXT,
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(IMG_DIR / "rtx2050_gemm.png", dpi=220, facecolor=BG)
    plt.close(fig)


def plot_stage1d_gemm() -> None:
    cg_path = ROOT / "benchmarks" / "results" / "stage1d-cuda-graph.json"
    if not cg_path.exists():
        return
    cg = json.loads(cg_path.read_text(encoding="utf-8"))
    core = cg["core_3way_cuda_graph"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), dpi=220)
    fig.patch.set_facecolor(BG)
    _style_ax(ax1)
    _style_ax(ax2)

    stages = [
        "Stage 1A\nNaive",
        "Stage 1A\n16x16 Tiled",
        "Stage 1B\n4x4 Reg Tile",
        "Stage 1C\n+float4/Swz",
        "Stage 1D\n+2-Stage Pipe",
        "cuBLAS\n(Reference)",
    ]
    ncu_us = [743.74, 562.14, 225.34, 108.93, 100.90, 96.77]
    stage_colors = [
        ACCENT_ORANGE,
        "#D29922",
        ACCENT_PURPLE,
        ACCENT_BLUE,
        ACCENT_GREEN,
        "#8B949E",
    ]
    bars1 = ax1.bar(stages, ncu_us, color=stage_colors, width=0.58, edgecolor=BORDER)
    ax1.set_title(
        "Nsight Compute Kernel Duration: 512x512x512 FP32", fontsize=10.5, fontweight="bold", pad=10
    )
    ax1.set_ylabel("Isolated Kernel Duration (us, lower is better)", fontsize=9.2)
    ax1.set_ylim(0, max(ncu_us) * 1.18)
    ax1.tick_params(axis="x", labelsize=8.1)
    for bar, val in zip(bars1, ncu_us, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 14,
            f"{val:.1f} us",
            ha="center",
            va="bottom",
            color=TEXT,
            fontsize=8.2,
            fontweight="bold",
        )

    sizes = [f"{r['size']}x{r['size']}" for r in core]
    x = np.arange(len(sizes))
    width = 0.25
    f_med = [r["frozen"]["median_us"] for r in core]
    d_med = [r["stage1d"]["median_us"] for r in core]
    c_med = [r["cublas"]["median_us"] for r in core]

    b1 = ax2.bar(
        x - width, f_med, width, label="Frozen Stage 1C", color=ACCENT_ORANGE, edgecolor=BORDER
    )
    b2 = ax2.bar(
        x, d_med, width, label="Stage 1D (Pipelined)", color=ACCENT_GREEN, edgecolor=BORDER
    )
    b3 = ax2.bar(
        x + width,
        c_med,
        width,
        label="cuBLAS (cublasSgemm_v2)",
        color=ACCENT_BLUE,
        edgecolor=BORDER,
    )
    ax2.set_xticks(x, sizes)
    ax2.set_title(
        "CUDA Graph Paired Replay (N=100, FP32)", fontsize=10.5, fontweight="bold", pad=10
    )
    ax2.set_ylabel("Median Per-GEMM Latency (us, lower is better)", fontsize=9.2)
    ax2.set_ylim(0, max(f_med) * 1.2)
    ax2.legend(facecolor=CARD, edgecolor=BORDER, labelcolor=TEXT, fontsize=8.1)
    for bars in (b1, b2, b3):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 14,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                color=TEXT,
                fontsize=7.6,
            )

    fig.suptitle(
        "RTX 2050 Custom GEMM Progression: Nsight Compute & Paired CUDA Graph Replay",
        color=TEXT,
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(IMG_DIR / "rtx2050_stage1d_gemm.png", dpi=220, facecolor=BG)
    plt.close(fig)


def main() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    plot_architecture()
    plot_mlp_and_ncu()
    plot_gemm_scaling()
    plot_stage1d_gemm()
    print("Generated images in", IMG_DIR)


if __name__ == "__main__":
    main()
