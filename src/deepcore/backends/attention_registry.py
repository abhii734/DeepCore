"""Validated attention kernel configuration registry, device profiles, and legality checks.

This module stores typed, immutable metadata for DeepCore's attention kernels so
that precision validation, target-device capability checks, shared-memory bounds,
and evidence references live in one backend-neutral place.

Important invariants:
- Precision is immutable: callers explicitly choose 'fp32', 'tf32', or 'fp16'.
  Helpers in this module never switch precision on a caller's behalf.
- Device capability requirements are applied per configuration, never globally.
  FP32 SIMT remains available wherever its emitted CUDA code and target compile;
  current TF32 and FP16 ``mma.sync`` configurations require SM 8.0+.
- Validation state is tracked across five explicit fields rather than one boolean
  so exploratory candidates cannot become production-enabled accidentally.
- Dynamic shared-memory (>48 KB) configurations remain experimental in Stage 1H-1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

AttentionPrecision = Literal["fp32", "tf32", "fp16"]
AttentionIODType = Literal["float32", "float16"]

CUDA_MAX_GRID_Y = 65_535
CUDA_INT32_MAX = 2_147_483_647
DEFAULT_STATIC_SMEM_LIMIT_BYTES = 49_152
DEFAULT_DRIVER_RESERVED_SMEM_BYTES = 1_024


@dataclass(frozen=True, slots=True)
class DeviceProfile:
    """Hardware resource limits used for per-configuration legality checks."""

    arch_name: str
    compute_capability: int
    max_static_smem_per_block: int = DEFAULT_STATIC_SMEM_LIMIT_BYTES
    max_optin_smem_per_block: int = DEFAULT_STATIC_SMEM_LIMIT_BYTES
    smem_per_sm: int = DEFAULT_STATIC_SMEM_LIMIT_BYTES
    regs_per_sm: int = 65_536
    sm_count: int = 1
    driver_reserved_smem_bytes: int = DEFAULT_DRIVER_RESERVED_SMEM_BYTES

    def __post_init__(self) -> None:
        if self.compute_capability < 0:
            raise ValueError(
                f"compute_capability must be non-negative, got {self.compute_capability}"
            )
        if self.max_static_smem_per_block <= 0 or self.max_optin_smem_per_block <= 0:
            raise ValueError("shared-memory limits must be positive")
        if self.driver_reserved_smem_bytes < 0:
            raise ValueError("driver_reserved_smem_bytes must be non-negative")
        if self.sm_count <= 0:
            raise ValueError(f"sm_count must be positive, got {self.sm_count}")

    @property
    def max_usable_dynamic_smem_per_block(self) -> int:
        return max(0, self.max_optin_smem_per_block - self.driver_reserved_smem_bytes)

    @classmethod
    def from_cupy_device(cls, device: Any | None = None) -> DeviceProfile:
        """Build a DeviceProfile from a live CuPy device without making CUDA mandatory."""

        import cupy as cp

        dev = cp.cuda.Device() if device is None else device
        attrs = dev.attributes
        cc = int(dev.compute_capability)
        return cls(
            arch_name=f"sm_{cc}",
            compute_capability=cc,
            max_static_smem_per_block=int(
                attrs.get("MaxSharedMemoryPerBlock", DEFAULT_STATIC_SMEM_LIMIT_BYTES)
            ),
            max_optin_smem_per_block=int(
                attrs.get("MaxSharedMemoryPerBlockOptin", DEFAULT_STATIC_SMEM_LIMIT_BYTES)
            ),
            smem_per_sm=int(
                attrs.get("MaxSharedMemoryPerMultiprocessor", DEFAULT_STATIC_SMEM_LIMIT_BYTES)
            ),
            regs_per_sm=int(attrs.get("MaxRegistersPerMultiprocessor", 65_536)),
            sm_count=int(attrs.get("MultiProcessorCount", 1)),
            driver_reserved_smem_bytes=int(
                attrs.get("ReservedSharedMemoryPerBlock", DEFAULT_DRIVER_RESERVED_SMEM_BYTES)
            ),
        )


DEFAULT_RTX2050_PROFILE = DeviceProfile(
    arch_name="sm_86",
    compute_capability=86,
    max_static_smem_per_block=49_152,
    max_optin_smem_per_block=101_376,
    smem_per_sm=102_400,
    regs_per_sm=65_536,
    sm_count=16,
    driver_reserved_smem_bytes=1_024,
)


@dataclass(frozen=True, slots=True)
class NumericalTolerance:
    """Explicit numerical acceptance contract tied to a precision/IO mode."""

    reference: str
    distribution_note: str
    rtol: float
    atol: float
    overflow_note: str
    underflow_note: str


FP32_SIMT_TOLERANCE = NumericalTolerance(
    reference="FP64 NumPy scaled dot-product attention (evaluate.py)",
    distribution_note="Stage 1F FP32 accuracy preserved across unit-scale, prime, causal, and S=4096 cases (~1e-7 max abs on N(0,0.5)).",
    rtol=2e-4,
    atol=2e-4,
    overflow_note="Uses FP32 exponent range (max finite ~3.4e38); softmax subtracts row max prior to expf.",
    underflow_note="Uses FP32 dynamic range (min normal ~1.18e-38); preserves accuracy at 1e-5 scale (~9.1e-13 max abs).",
)

TF32_TC_TOLERANCE = NumericalTolerance(
    reference="FP64 NumPy scaled dot-product attention (evaluate.py)",
    distribution_note=(
        "10-bit significand truncation on Q, K, V, P prior to m16n8k8 MMA with FP32 accumulation; "
        "~2.1e-5-8.1e-5 max abs on N(0,0.5) non-causal (up to ~4.6e-4 on causal 751x751). "
        "High-variance logits (e.g. N(0,50)) can flip hard softmax argmax winners (34.4 max abs observed)."
    ),
    rtol=1e-3,
    atol=1e-3,
    overflow_note="Retains FP32 8-bit exponent range (max finite ~3.4e38); stayed finite at [66000, 70000] (4.69e-4 rel err).",
    underflow_note="Retains FP32 8-bit exponent range; stayed stable at 1e-5 scale (5.66e-10 max abs observed).",
)

FP16_IN32_TC_TOLERANCE = NumericalTolerance(
    reference="FP64 NumPy scaled dot-product attention (evaluate.py)",
    distribution_note=(
        "FP32 global I/O quantized to IEEE FP16 (10-bit mantissa, 5-bit exponent) on G->S load via cvt.rn.f16x2.f32 "
        "before m16n8k16 MMA with FP32 accumulation; ~2.1e-5-8.1e-5 max abs on N(0,0.5) non-causal "
        "(up to ~4.6e-4 on causal 751x751). High-variance logits can amplify rounding error (34.5 max abs at std=50)."
    ),
    rtol=1e-3,
    atol=1e-3,
    overflow_note=(
        "UNSAFE for arbitrary finite FP32 inputs: 65,504 is the maximum finite IEEE FP16 value; "
        "under round-to-nearest-even (cvt.rn.f16x2.f32), values in (65,504, 65,520) round to 65,504, "
        "while magnitudes >= ~65,520 overflow to +/-Inf and can yield NaN/Inf in softmax "
        "(4,224/4,224 non-finite observed at [66,000, 70,000])."
    ),
    underflow_note=(
        "Smallest normal IEEE FP16 value is 2^-14 (~6.1035e-5); subnormals span "
        "[2^-24 (~5.96e-8), 6.0976e-5] with reduced significand precision before flushing to zero "
        "below ~2.98e-8 under round-to-nearest-even (2.89x max rel error observed at 1e-5 scale)."
    ),
)

FP16_IN16_TC_TOLERANCE = NumericalTolerance(
    reference="FP64 NumPy scaled dot-product attention (evaluate.py)",
    distribution_note=(
        "Native IEEE FP16 global inputs and outputs with FP32 online-softmax accumulation inside m16n8k16 MMA; "
        "~3.2e-5-6.2e-5 max abs on N(0,0.5) non-causal (up to ~5.8e-4 on causal 751x751) plus FP16 output rounding."
    ),
    rtol=3e-3,
    atol=3e-3,
    overflow_note=(
        "Maximum finite IEEE FP16 value is 65,504 (round-to-nearest-even overflow boundary at ~65,520); "
        "inputs overflowing to +/-Inf yield NaN/Inf outputs."
    ),
    underflow_note=(
        "Smallest normal IEEE FP16 value is 2^-14 (~6.1035e-5); subnormals span "
        "[2^-24 (~5.96e-8), 6.0976e-5] with reduced precision before flushing to zero below ~2.98e-8 "
        "(1.18x max rel error observed at 1e-5 scale)."
    ),
)


@dataclass(frozen=True, slots=True)
class AttentionKernelConfig:
    """Immutable metadata and explicit 5-state validation lifecycle for one attention kernel."""

    config_id: str
    precision: AttentionPrecision
    io_dtype: AttentionIODType
    head_dim: int
    br: int
    bc: int
    num_warps: int
    separate_kv: bool
    use_xor_swizzle: bool
    use_dynamic_smem: bool
    min_compute_capability: int
    static_smem_bytes: int
    dynamic_smem_bytes: int
    regs_per_thread: int | None
    local_bytes: int | None
    target_arch: str
    tolerance: NumericalTolerance
    evidence_artifacts: tuple[str, ...]
    # Explicit 5-state validation lifecycle (never collapse into one boolean)
    implemented: bool
    correctness_validated: bool
    performance_measured: bool
    holdout_validated: bool
    production_enabled: bool

    def __post_init__(self) -> None:
        if self.precision not in {"fp32", "tf32", "fp16"}:
            raise ValueError(f"Unsupported attention precision {self.precision!r}")
        if self.io_dtype not in {"float32", "float16"}:
            raise ValueError(f"Unsupported attention io_dtype {self.io_dtype!r}")
        if self.io_dtype == "float16" and self.precision != "fp16":
            raise ValueError("float16 io_dtype requires precision='fp16'")
        if self.head_dim not in {32, 64, 128}:
            raise ValueError(
                f"Unsupported attention head_dim {self.head_dim}; expected 32, 64, or 128"
            )
        if self.br <= 0 or self.bc <= 0 or self.num_warps <= 0:
            raise ValueError("Tile dimensions and num_warps must be positive")
        if self.static_smem_bytes < 0 or self.dynamic_smem_bytes < 0:
            raise ValueError("Shared-memory byte counts must be non-negative")
        if self.use_dynamic_smem and self.dynamic_smem_bytes == 0:
            raise ValueError("use_dynamic_smem=True requires dynamic_smem_bytes > 0")
        if not self.use_dynamic_smem and self.dynamic_smem_bytes != 0:
            raise ValueError("use_dynamic_smem=False requires dynamic_smem_bytes == 0")
        if self.production_enabled and not (
            self.implemented
            and self.correctness_validated
            and self.performance_measured
            and self.holdout_validated
        ):
            raise ValueError(
                f"Config {self.config_id!r} cannot be production_enabled without passing all prior validation states"
            )

    @property
    def threads_per_block(self) -> int:
        return self.num_warps * 32

    @property
    def total_smem_bytes(self) -> int:
        return self.static_smem_bytes + self.dynamic_smem_bytes


# Stage 1F (FP32 SIMT) and Stage 1G (Tensor Core mma.sync) production registry.
# Static/dynamic SMEM and register/spill values are reconciled against emitted CUDA
# source, Nsight Compute JSON exports, and live NVRTC attributes on RTX 2050 (sm_86).
ATTENTION_CONFIG_REGISTRY: tuple[AttentionKernelConfig, ...] = (
    # --- Stage 1F FP32 SIMT (default for float32, no SM 8.0+ MMA requirement) ---
    AttentionKernelConfig(
        config_id="fp32_simt_d32_br32_bc64_w4_sep",
        precision="fp32",
        io_dtype="float32",
        head_dim=32,
        br=32,
        bc=64,
        num_warps=4,
        separate_kv=True,
        use_xor_swizzle=False,
        use_dynamic_smem=False,
        min_compute_capability=0,
        static_smem_bytes=22_528,  # sQ[32][36]=4608 + sK_T[32][68]=8704 + sV[64][36]=9216
        dynamic_smem_bytes=0,
        regs_per_thread=128,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP32_SIMT_TOLERANCE,
        evidence_artifacts=(
            "benchmarks/results/stage1f-ncu.json",
            "benchmarks/results/stage1f-final-paired.json",
            "benchmarks/results/stage1f-holdout.json",
            "benchmarks/results/stage1g-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    AttentionKernelConfig(
        config_id="fp32_simt_d64_br64_bc64_w8_ovl_swz",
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
        static_smem_bytes=34_816,  # sQ[64][68]=17408 + sKV_raw[4352]=17408
        dynamic_smem_bytes=0,
        regs_per_thread=128,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP32_SIMT_TOLERANCE,
        evidence_artifacts=(
            "benchmarks/results/stage1f-ncu-swz.json",
            "benchmarks/results/stage1g-ncu.json",
            "benchmarks/results/stage1f-final-paired.json",
            "benchmarks/results/stage1f-holdout.json",
            "benchmarks/results/stage1g-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    AttentionKernelConfig(
        config_id="fp32_simt_d128_br32_bc32_w8_ovl_swz",
        precision="fp32",
        io_dtype="float32",
        head_dim=128,
        br=32,
        bc=32,
        num_warps=8,
        separate_kv=False,
        use_xor_swizzle=True,
        use_dynamic_smem=False,
        min_compute_capability=0,
        static_smem_bytes=33_792,  # sQ[32][132]=16896 + sKV_raw[4224]=16896
        dynamic_smem_bytes=0,
        regs_per_thread=80,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP32_SIMT_TOLERANCE,
        evidence_artifacts=(
            "benchmarks/results/stage1f-ncu-swz.json",
            "benchmarks/results/stage1g-ncu.json",
            "benchmarks/results/stage1f-final-paired.json",
            "benchmarks/results/stage1f-holdout.json",
            "benchmarks/results/stage1g-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    # --- Stage 1G TF32 Tensor Core mma.sync.aligned.m16n8k8 (requires SM 8.0+) ---
    AttentionKernelConfig(
        config_id="tf32_tc_d32_br64_bc64_w4_ovl",
        precision="tf32",
        io_dtype="float32",
        head_dim=32,
        br=64,
        bc=64,
        num_warps=4,
        separate_kv=False,
        use_xor_swizzle=False,
        use_dynamic_smem=False,
        min_compute_capability=80,
        static_smem_bytes=18_432,  # smem[4608] uint32
        dynamic_smem_bytes=0,
        regs_per_thread=102,  # live NVRTC static-SMEM build on sm_86
        local_bytes=0,
        target_arch="sm_86",
        tolerance=TF32_TC_TOLERANCE,
        evidence_artifacts=(
            "benchmarks/results/stage1g-exp3-tiles.json",
            "benchmarks/results/stage1g-holdout.json",
            "benchmarks/results/stage1g-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    AttentionKernelConfig(
        config_id="tf32_tc_d64_br64_bc16_w4_ovl",
        precision="tf32",
        io_dtype="float32",
        head_dim=64,
        br=64,
        bc=16,
        num_warps=4,
        separate_kv=False,
        use_xor_swizzle=False,
        use_dynamic_smem=False,
        min_compute_capability=80,
        static_smem_bytes=21_760,  # smem[5440] uint32
        dynamic_smem_bytes=0,
        regs_per_thread=80,  # live NVRTC static-SMEM build on sm_86 (Exp 3 dyn proto: 103)
        local_bytes=0,
        target_arch="sm_86",
        tolerance=TF32_TC_TOLERANCE,
        evidence_artifacts=(
            "benchmarks/results/stage1g-exp3-tiles.json",
            "benchmarks/results/stage1g-ncu.json",
            "benchmarks/results/stage1g-holdout.json",
            "benchmarks/results/stage1g-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    AttentionKernelConfig(
        config_id="tf32_tc_d128_br64_bc16_w4_ovl",
        precision="tf32",
        io_dtype="float32",
        head_dim=128,
        br=64,
        bc=16,
        num_warps=4,
        separate_kv=False,
        use_xor_swizzle=False,
        use_dynamic_smem=False,
        min_compute_capability=80,
        static_smem_bytes=42_240,  # smem[10560] uint32
        dynamic_smem_bytes=0,
        regs_per_thread=130,  # live NVRTC static-SMEM build on sm_86 (Exp 3 dyn proto: 132)
        local_bytes=0,
        target_arch="sm_86",
        tolerance=TF32_TC_TOLERANCE,
        evidence_artifacts=(
            "benchmarks/results/stage1g-exp3-tiles.json",
            "benchmarks/results/stage1g-ncu.json",
            "benchmarks/results/stage1g-holdout.json",
            "benchmarks/results/stage1g-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    # --- Stage 1G FP16-in32 Tensor Core (FP32 global I/O, FP16 MMA, FP32 accum; SM 8.0+) ---
    AttentionKernelConfig(
        config_id="fp16_in32_tc_d32_br64_bc64_w4_sep",
        precision="fp16",
        io_dtype="float32",
        head_dim=32,
        br=64,
        bc=64,
        num_warps=4,
        separate_kv=True,
        use_xor_swizzle=False,
        use_dynamic_smem=False,
        min_compute_capability=80,
        static_smem_bytes=15_360,  # smem[3840] uint32
        dynamic_smem_bytes=0,
        regs_per_thread=96,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP16_IN32_TC_TOLERANCE,
        evidence_artifacts=(
            "benchmarks/results/stage1g-exp3-tiles.json",
            "benchmarks/results/stage1g-holdout.json",
            "benchmarks/results/stage1g-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    AttentionKernelConfig(
        config_id="fp16_in32_tc_d64_br64_bc64_w4_ovl",
        precision="fp16",
        io_dtype="float32",
        head_dim=64,
        br=64,
        bc=64,
        num_warps=4,
        separate_kv=False,
        use_xor_swizzle=False,
        use_dynamic_smem=False,
        min_compute_capability=80,
        static_smem_bytes=18_432,  # smem[4608] uint32
        dynamic_smem_bytes=0,
        regs_per_thread=128,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP16_IN32_TC_TOLERANCE,
        evidence_artifacts=(
            "benchmarks/results/stage1g-exp3-tiles.json",
            "benchmarks/results/stage1g-ncu.json",
            "benchmarks/results/stage1g-holdout.json",
            "benchmarks/results/stage1g-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    AttentionKernelConfig(
        config_id="fp16_in32_tc_d128_br64_bc16_w4_ovl",
        precision="fp16",
        io_dtype="float32",
        head_dim=128,
        br=64,
        bc=16,
        num_warps=4,
        separate_kv=False,
        use_xor_swizzle=False,
        use_dynamic_smem=False,
        min_compute_capability=80,
        static_smem_bytes=21_760,  # smem[5440] uint32
        dynamic_smem_bytes=0,
        regs_per_thread=128,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP16_IN32_TC_TOLERANCE,
        evidence_artifacts=(
            "benchmarks/results/stage1g-exp3-tiles.json",
            "benchmarks/results/stage1g-ncu.json",
            "benchmarks/results/stage1g-holdout.json",
            "benchmarks/results/stage1g-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    # --- Stage 1G FP16-in16 Tensor Core (FP16 global I/O, FP16 MMA, FP32 accum; SM 8.0+) ---
    AttentionKernelConfig(
        config_id="fp16_in16_tc_d32_br64_bc64_w4_sep",
        precision="fp16",
        io_dtype="float16",
        head_dim=32,
        br=64,
        bc=64,
        num_warps=4,
        separate_kv=True,
        use_xor_swizzle=False,
        use_dynamic_smem=False,
        min_compute_capability=80,
        static_smem_bytes=15_360,  # smem[3840] uint32
        dynamic_smem_bytes=0,
        regs_per_thread=96,  # live NVRTC static-SMEM build on sm_86 (Exp 3 dyn proto: 94)
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP16_IN16_TC_TOLERANCE,
        evidence_artifacts=(
            "benchmarks/results/stage1g-exp3-tiles.json",
            "benchmarks/results/stage1g-holdout.json",
            "benchmarks/results/stage1g-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    AttentionKernelConfig(
        config_id="fp16_in16_tc_d64_br64_bc64_w4_ovl",
        precision="fp16",
        io_dtype="float16",
        head_dim=64,
        br=64,
        bc=64,
        num_warps=4,
        separate_kv=False,
        use_xor_swizzle=False,
        use_dynamic_smem=False,
        min_compute_capability=80,
        static_smem_bytes=18_432,  # smem[4608] uint32
        dynamic_smem_bytes=0,
        regs_per_thread=127,  # live NVRTC static-SMEM build on sm_86 (Exp 3 dyn proto: 128)
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP16_IN16_TC_TOLERANCE,
        evidence_artifacts=(
            "benchmarks/results/stage1g-exp3-tiles.json",
            "benchmarks/results/stage1g-ncu.json",
            "benchmarks/results/stage1g-holdout.json",
            "benchmarks/results/stage1g-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    AttentionKernelConfig(
        config_id="fp16_in16_tc_d128_br64_bc16_w4_ovl",
        precision="fp16",
        io_dtype="float16",
        head_dim=128,
        br=64,
        bc=16,
        num_warps=4,
        separate_kv=False,
        use_xor_swizzle=False,
        use_dynamic_smem=False,
        min_compute_capability=80,
        static_smem_bytes=21_760,  # smem[5440] uint32
        dynamic_smem_bytes=0,
        regs_per_thread=127,  # live NVRTC static-SMEM build on sm_86 (Exp 3 dyn proto: 128)
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP16_IN16_TC_TOLERANCE,
        evidence_artifacts=(
            "benchmarks/results/stage1g-exp3-tiles.json",
            "benchmarks/results/stage1g-ncu.json",
            "benchmarks/results/stage1g-holdout.json",
            "benchmarks/results/stage1g-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    # --- Exploratory candidate ONLY (disabled in Stage 1H-1 and Stage 1H-2) ---
    AttentionKernelConfig(
        config_id="fp32_simt_d128_br64_bc64_w8_ovl_dynsmem_exp",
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
        dynamic_smem_bytes=67_584,  # requires >48KB opt-in SMEM in Python and C++20
        regs_per_thread=128,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP32_SIMT_TOLERANCE,
        evidence_artifacts=(
            "benchmarks/results/stage1g-exp1-dyn-smem.json",
            "benchmarks/results/stage1g-ncu.json",
        ),
        implemented=False,  # not wired into production cuda_codegen.py or deepcore_runner.cpp
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=False,
        production_enabled=False,
    ),
)

_CONFIG_BY_ID = {cfg.config_id: cfg for cfg in ATTENTION_CONFIG_REGISTRY}


def get_attention_config(config_id: str) -> AttentionKernelConfig:
    """Return a registered attention configuration by its unique config_id."""

    if config_id not in _CONFIG_BY_ID:
        raise KeyError(f"Unknown attention configuration {config_id!r}")
    return _CONFIG_BY_ID[config_id]


def validate_attention_config_for_device(
    config: AttentionKernelConfig,
    device: DeviceProfile,
    *,
    allow_experimental: bool = False,
) -> None:
    """Check whether one configuration is legal on ``device`` without changing precision."""

    if not allow_experimental and not config.production_enabled:
        raise ValueError(f"Attention configuration {config.config_id!r} is not production-enabled")
    if device.compute_capability < config.min_compute_capability:
        raise RuntimeError(
            f"Attention configuration {config.config_id!r} ({config.precision}) requires "
            f"Compute Capability >= {config.min_compute_capability / 10:.1f}, "
            f"got {device.arch_name} (CC {device.compute_capability / 10:.1f})"
        )
    if config.use_dynamic_smem:
        usable = device.max_usable_dynamic_smem_per_block
        if config.dynamic_smem_bytes > usable:
            raise RuntimeError(
                f"Attention configuration {config.config_id!r} requires "
                f"{config.dynamic_smem_bytes} B dynamic shared memory, exceeding usable "
                f"opt-in limit {usable} B on {device.arch_name}"
            )
    elif config.static_smem_bytes > device.max_static_smem_per_block:
        raise RuntimeError(
            f"Attention configuration {config.config_id!r} requires "
            f"{config.static_smem_bytes} B static shared memory, exceeding limit "
            f"{device.max_static_smem_per_block} B on {device.arch_name}"
        )


def validate_attention_launch_geometry(
    b: int,
    h: int,
    sq: int,
    sk: int,
    d: int,
    config: AttentionKernelConfig,
) -> tuple[int, int]:
    """Validate CUDA grid-y and int32 element-count bounds, returning ``(grid_x, grid_y)``."""

    if b < 0 or h < 0 or sq < 0 or sk < 0:
        raise ValueError("Attention dimensions must be non-negative")
    if d != config.head_dim:
        raise ValueError(
            f"Head dimension {d} does not match config {config.config_id!r} (d={config.head_dim})"
        )
    q_elems = b * h * sq * d
    kv_elems = b * h * sk * d
    if max(q_elems, kv_elems) > CUDA_INT32_MAX:
        raise OverflowError("Generated CUDA attention kernels require < 2^31 elements")
    bh = b * h
    if bh > CUDA_MAX_GRID_Y:
        raise ValueError(
            f"CUDA attention grid_y = B*H ({bh}) exceeds CUDA hardware limit {CUDA_MAX_GRID_Y}"
        )
    if bh == 0 or sq == 0:
        return (0, 0)
    grid_x = math.ceil(sq / config.br)
    return (grid_x, bh)


def eligible_attention_configs(
    precision: str,
    io_dtype: str,
    head_dim: int,
    *,
    device: DeviceProfile | None = None,
    allow_experimental: bool = False,
) -> tuple[AttentionKernelConfig, ...]:
    """Return registered configurations strictly matching ``(precision, io_dtype, head_dim)``."""

    if precision not in {"fp32", "tf32", "fp16"}:
        raise ValueError(f"Unsupported CUDA attention precision {precision!r}")
    if io_dtype not in {"float32", "float16"}:
        raise NotImplementedError(
            f"CUDA fused attention supports float32/float16 inputs, got {io_dtype!r}"
        )
    if io_dtype == "float16" and precision != "fp16":
        raise ValueError("float16 CUDA attention requires precision='fp16'")
    if head_dim not in {32, 64, 128}:
        raise ValueError(
            f"CUDA attention supports head dimension d in {{32, 64, 128}}, got {head_dim}"
        )

    matches: list[AttentionKernelConfig] = []
    for cfg in ATTENTION_CONFIG_REGISTRY:
        if cfg.precision != precision or cfg.io_dtype != io_dtype or cfg.head_dim != head_dim:
            continue
        if not allow_experimental and not cfg.production_enabled:
            continue
        if device is not None:
            try:
                validate_attention_config_for_device(
                    cfg, device, allow_experimental=allow_experimental
                )
            except RuntimeError:
                continue
        matches.append(cfg)
    return tuple(matches)


def get_production_attention_config(
    precision: str,
    io_dtype: str,
    head_dim: int,
) -> AttentionKernelConfig:
    """Return the single frozen Stage 1F/1G production config for ``(precision, io_dtype, head_dim)``."""

    matches = eligible_attention_configs(
        precision,
        io_dtype,
        head_dim,
        allow_experimental=False,
    )
    if not matches:
        raise ValueError(
            f"No production attention configuration for precision={precision!r}, "
            f"io_dtype={io_dtype!r}, d={head_dim}"
        )
    return matches[0]


@dataclass(frozen=True, slots=True)
class AttentionDispatchResult:
    """Deterministic result of dispatching an ``Op.ATTENTION`` node without mutating precision."""

    config_id: str
    config: AttentionKernelConfig
    grid: tuple[int, int]
    block: tuple[int, int]
    bh: int
    sq: int
    sk: int
    scale_bits: int
    causal: bool
    io_dtype: AttentionIODType
    precision: AttentionPrecision
    reason: str
    device_profile: DeviceProfile | None
    arch_performance_validated: bool


def dispatch_attention(
    graph: Any,
    node: Any,
    *,
    device_profile: DeviceProfile | None = None,
) -> AttentionDispatchResult:
    """Deterministically select a production-enabled attention configuration for ``node``.

    - Never alters the user's requested precision ('fp32', 'tf32', or 'fp16').
    - Distinguishes FP16-in32 ('float32' I/O) from FP16-in16 ('float16' I/O).
    - Selects only configurations passing all 5 lifecycle validation states and
      using static shared memory (<= 48 KB); experimental dynamic-SMEM configs
      remain excluded in Stage 1H-2.
    - Applies capability and shared-memory limits per configuration. Compatibility
      on a different compute capability (e.g. SM 8.0 vs. measured SM 8.6) sets
      ``arch_performance_validated=False`` explicitly instead of claiming parity.
    """

    import struct

    q_type = graph.node(node.inputs[0]).output_type
    k_type = graph.node(node.inputs[1]).output_type
    b, h, sq, d = q_type.shape
    sk = k_type.shape[2]
    io_dtype_str = q_type.dtype.value

    if io_dtype_str not in {"float32", "float16"}:
        raise NotImplementedError(
            f"CUDA fused attention supports float32/float16 inputs, got {io_dtype_str!r}"
        )
    default_prec = "fp16" if io_dtype_str == "float16" else "fp32"
    precision_str = str(node.attrs.get("precision", default_prec))
    if precision_str not in {"fp32", "tf32", "fp16"}:
        raise ValueError(f"Unsupported CUDA attention precision {precision_str!r}")
    if io_dtype_str == "float16" and precision_str != "fp16":
        raise ValueError("float16 CUDA attention requires precision='fp16'")
    if d not in {32, 64, 128}:
        raise ValueError(f"CUDA attention supports head dimension d in {{32, 64, 128}}, got {d}")

    # Require all 5 validation lifecycle flags and forbid dynamic SMEM in Stage 1H-2.
    candidates = [
        cfg
        for cfg in ATTENTION_CONFIG_REGISTRY
        if cfg.precision == precision_str
        and cfg.io_dtype == io_dtype_str
        and cfg.head_dim == d
        and cfg.implemented
        and cfg.correctness_validated
        and cfg.performance_measured
        and cfg.holdout_validated
        and cfg.production_enabled
        and not cfg.use_dynamic_smem
    ]
    if not candidates:
        raise ValueError(
            f"No production attention configuration for precision={precision_str!r}, "
            f"io_dtype={io_dtype_str!r}, d={d}"
        )

    # Check device legality per configuration (never globally rejecting CC < 8.0).
    if device_profile is not None:
        legal: list[AttentionKernelConfig] = []
        last_error: RuntimeError | None = None
        for cfg in candidates:
            try:
                validate_attention_config_for_device(cfg, device_profile, allow_experimental=False)
                legal.append(cfg)
            except RuntimeError as exc:
                last_error = exc
        if not legal:
            assert last_error is not None
            raise last_error
        selected = legal[0]
    else:
        selected = candidates[0]

    grid = validate_attention_launch_geometry(b, h, sq, sk, d, selected)
    block = (selected.threads_per_block, 1)
    causal = bool(node.attrs.get("causal", False))
    scale_attr = node.attrs.get("scale")
    scale_float = (1.0 / math.sqrt(d)) if scale_attr is None else float(scale_attr)
    scale_bits = struct.unpack("<i", struct.pack("<f", scale_float))[0]
    bh = b * h

    io_tag = "in16" if io_dtype_str == "float16" else ("in32" if precision_str == "fp16" else "f32")
    stage_tag = "stage1f" if precision_str == "fp32" else "stage1g"
    arch_perf_validated = (
        device_profile is not None and device_profile.arch_name == selected.target_arch
    )
    reason = f"baseline_{stage_tag}_{precision_str}_{io_tag}_d{d}"
    if device_profile is None:
        reason += f";target_evidence_{selected.target_arch}_no_live_device"
    elif arch_perf_validated:
        reason += f";perf_validated_{selected.target_arch}"
    else:
        reason += f";compatible_{device_profile.arch_name}_perf_unvalidated_evidence_{selected.target_arch}"

    return AttentionDispatchResult(
        config_id=selected.config_id,
        config=selected,
        grid=grid,
        block=block,
        bh=bh,
        sq=sq,
        sk=sk,
        scale_bits=scale_bits,
        causal=causal,
        io_dtype=selected.io_dtype,
        precision=selected.precision,
        reason=reason,
        device_profile=device_profile,
        arch_performance_validated=arch_perf_validated,
    )
