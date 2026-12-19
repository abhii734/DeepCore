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
    device_name: str | None = None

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
        raw_name = cp.cuda.runtime.getDeviceProperties(int(dev.id)).get("name")
        if isinstance(raw_name, bytes):
            dev_name: str | None = raw_name.decode("utf-8", errors="replace")
        elif raw_name is not None:
            dev_name = str(raw_name)
        else:
            dev_name = None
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
            device_name=dev_name,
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
    causal_offset: int | None = None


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
    raw_offset = node.attrs.get("causal_offset")
    causal_offset: int | None = None
    if raw_offset is not None:
        if isinstance(raw_offset, bool) or not isinstance(raw_offset, int):
            raise ValueError("attention causal_offset must be an integer or None")
        if raw_offset < 0 or raw_offset > 2_147_483_647:
            raise ValueError("attention causal_offset must be in [0, 2147483647]")
        if sq > 0 and raw_offset > 2_147_483_647 - (sq - 1):
            raise ValueError(
                f"attention q_idx + causal_offset overflows int32 for sq={sq}, "
                f"causal_offset={raw_offset}"
            )
        causal_offset = raw_offset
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
        causal_offset=causal_offset,
    )


# ---------------------------------------------------------------------------
# Stage 1I-3B: Experimental Split-K FlashDecoding Registry & Selection Helper
# Strictly separate from ATTENTION_CONFIG_REGISTRY and production dispatch.
# Every entry has production_enabled=False until Stage 1I-3C/1I-4 promotion.
# ---------------------------------------------------------------------------

SUPPORTED_DECODE_SPLITS: tuple[int, ...] = (1, 2, 4, 8, 16)
SplitRoundingMode = Literal["floor", "ceil", "nearest"]
# Calibrated on RTX 2050 (sm_86, 16 SMs) in Stage 1I-3C-1 (stage1i-split-calibration.json):
# 16/16 wins (8/8 FP32, 8/8 FP16-in16), 0 ties, 0 losses, 0 empty partitions.
DEFAULT_SPLITK_TARGET_CTAS_PER_SM = 5
DEFAULT_SPLITK_MIN_KEYS_PER_SPLIT = 32
DEFAULT_SPLITK_ROUNDING: SplitRoundingMode = "ceil"
DEFAULT_SPLITK_MAX_SPLITS = 16


@dataclass(frozen=True, slots=True)
class DecodeSplitKConfig:
    """Immutable experimental metadata for one split-K FlashDecoding kernel family entry."""

    config_id: str
    kernel_family: str
    precision: AttentionPrecision
    io_dtype: AttentionIODType
    accum_dtype: Literal["float32"]
    workspace_dtype: Literal["float32"]
    head_dim: int
    num_warps: int
    supported_splits: tuple[int, ...]
    min_compute_capability: int
    static_smem_bytes: int
    regs_per_thread: int | None
    local_bytes: int | None
    target_arch: str
    tolerance: NumericalTolerance
    evidence_artifacts: tuple[str, ...]
    implemented: bool
    correctness_validated: bool
    performance_measured: bool
    holdout_validated: bool
    production_enabled: bool

    def __post_init__(self) -> None:
        if self.production_enabled and not (
            self.implemented
            and self.correctness_validated
            and self.performance_measured
            and self.holdout_validated
        ):
            raise ValueError(
                f"Split-K config {self.config_id!r} cannot be production_enabled "
                "without passing all prior validation states"
            )
        if self.head_dim not in {32, 64, 128}:
            raise ValueError(f"Unsupported decode split-K head_dim: {self.head_dim}")
        if self.num_warps <= 0 or (self.num_warps * 32) > 1024:
            raise ValueError(f"Invalid num_warps={self.num_warps}")
        if self.accum_dtype != "float32" or self.workspace_dtype != "float32":
            raise ValueError("split-K accumulation and merge workspace must stay float32")
        if self.io_dtype == "float16" and self.precision != "fp16":
            raise ValueError("float16 I/O requires precision='fp16'")
        if self.precision == "tf32":
            raise ValueError("TF32 split-K is intentionally excluded in Stage 1I-3B")

    @property
    def threads_per_block(self) -> int:
        return self.num_warps * 32


DECODE_SPLITK_CONFIG_REGISTRY: tuple[DecodeSplitKConfig, ...] = (
    DecodeSplitKConfig(
        config_id="decode_splitk_fp32_d32_w4_exp",
        kernel_family="flash_decoding_splitk_simt",
        precision="fp32",
        io_dtype="float32",
        accum_dtype="float32",
        workspace_dtype="float32",
        head_dim=32,
        num_warps=4,
        supported_splits=SUPPORTED_DECODE_SPLITS,
        min_compute_capability=0,
        static_smem_bytes=544,
        regs_per_thread=35,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP32_SIMT_TOLERANCE,
        evidence_artifacts=(
            "docs/STAGE1I_DECODE_INVESTIGATION.md",
            "benchmarks/results/stage1i-split-calibration.json",
            "benchmarks/results/stage1i-runtime-integration.json",
            "benchmarks/results/stage1i-holdout-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    DecodeSplitKConfig(
        config_id="decode_splitk_fp32_d64_w4_exp",
        kernel_family="flash_decoding_splitk_simt",
        precision="fp32",
        io_dtype="float32",
        accum_dtype="float32",
        workspace_dtype="float32",
        head_dim=64,
        num_warps=4,
        supported_splits=SUPPORTED_DECODE_SPLITS,
        min_compute_capability=0,
        static_smem_bytes=1_056,
        regs_per_thread=36,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP32_SIMT_TOLERANCE,
        evidence_artifacts=(
            "docs/STAGE1I_DECODE_INVESTIGATION.md",
            "benchmarks/results/stage1i-split-calibration.json",
            "benchmarks/results/stage1i-runtime-integration.json",
            "benchmarks/results/stage1i-holdout-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    DecodeSplitKConfig(
        config_id="decode_splitk_fp32_d128_w4_exp",
        kernel_family="flash_decoding_splitk_simt",
        precision="fp32",
        io_dtype="float32",
        accum_dtype="float32",
        workspace_dtype="float32",
        head_dim=128,
        num_warps=4,
        supported_splits=SUPPORTED_DECODE_SPLITS,
        min_compute_capability=0,
        static_smem_bytes=2_080,
        regs_per_thread=40,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP32_SIMT_TOLERANCE,
        evidence_artifacts=(
            "docs/STAGE1I_DECODE_INVESTIGATION.md",
            "benchmarks/results/stage1i-split-calibration.json",
            "benchmarks/results/stage1i-runtime-integration.json",
            "benchmarks/results/stage1i-holdout-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    DecodeSplitKConfig(
        config_id="decode_splitk_fp16_in16_d32_w4_exp",
        kernel_family="flash_decoding_splitk_simt",
        precision="fp16",
        io_dtype="float16",
        accum_dtype="float32",
        workspace_dtype="float32",
        head_dim=32,
        num_warps=4,
        supported_splits=SUPPORTED_DECODE_SPLITS,
        min_compute_capability=0,
        static_smem_bytes=544,
        regs_per_thread=33,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP16_IN16_TC_TOLERANCE,
        evidence_artifacts=("docs/STAGE1I_DECODE_INVESTIGATION.md",),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=False,
        production_enabled=False,
    ),
    DecodeSplitKConfig(
        config_id="decode_splitk_fp16_in16_d64_w4_exp",
        kernel_family="flash_decoding_splitk_simt",
        precision="fp16",
        io_dtype="float16",
        accum_dtype="float32",
        workspace_dtype="float32",
        head_dim=64,
        num_warps=4,
        supported_splits=SUPPORTED_DECODE_SPLITS,
        min_compute_capability=0,
        static_smem_bytes=1_056,
        regs_per_thread=40,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP16_IN16_TC_TOLERANCE,
        evidence_artifacts=(
            "docs/STAGE1I_DECODE_INVESTIGATION.md",
            "benchmarks/results/stage1i-split-calibration.json",
            "benchmarks/results/stage1i-runtime-integration.json",
            "benchmarks/results/stage1i-holdout-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    DecodeSplitKConfig(
        config_id="decode_splitk_fp16_in16_d128_w4_exp",
        kernel_family="flash_decoding_splitk_simt",
        precision="fp16",
        io_dtype="float16",
        accum_dtype="float32",
        workspace_dtype="float32",
        head_dim=128,
        num_warps=4,
        supported_splits=SUPPORTED_DECODE_SPLITS,
        min_compute_capability=0,
        static_smem_bytes=2_080,
        regs_per_thread=40,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP16_IN16_TC_TOLERANCE,
        evidence_artifacts=(
            "docs/STAGE1I_DECODE_INVESTIGATION.md",
            "benchmarks/results/stage1i-split-calibration.json",
            "benchmarks/results/stage1i-runtime-integration.json",
            "benchmarks/results/stage1i-holdout-audit.json",
        ),
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
)


@dataclass(frozen=True, slots=True)
class DecodeSplitKPlan:
    """Deterministic experimental split-K launch & workspace plan (not production dispatch)."""

    config: DecodeSplitKConfig
    bh: int
    sk: int
    valid_k: int
    num_splits: int
    grid_partial: tuple[int, int]
    block_partial: tuple[int, int]
    grid_merge: tuple[int, int]
    block_merge: tuple[int, int]
    workspace: Any
    causal: bool
    causal_offset: int | None
    reason: str
    device_profile: DeviceProfile | None
    arch_performance_validated: bool
    scale_bits: int = 0


def _choose_num_splits(
    bh: int,
    valid_k: int,
    supported_splits: tuple[int, ...],
    sm_count: int,
    *,
    target_ctas_per_sm: int,
    min_keys_per_split: int,
    rounding: SplitRoundingMode,
    max_splits: int,
    forced_splits: int | None,
) -> tuple[int, str]:
    if forced_splits is not None:
        if isinstance(forced_splits, bool) or not isinstance(forced_splits, int):
            raise ValueError(f"forced_splits must be an integer or None, got {forced_splits!r}")
        if forced_splits not in supported_splits:
            raise ValueError(
                f"forced_splits={forced_splits} is not in supported_splits {supported_splits}"
            )
        return forced_splits, f"forced_splits={forced_splits};bh={bh};valid_k={valid_k}"

    if bh == 0 or valid_k == 0:
        return 1, f"empty_work(bh={bh},valid_k={valid_k});splits=1"

    supported = tuple(s for s in supported_splits if s <= max_splits)
    if not supported:
        raise ValueError(
            f"max_splits={max_splits} excludes all supported_splits {supported_splits}"
        )
    target_ctas = target_ctas_per_sm * sm_count
    max_by_keys = max(1, valid_k // min_keys_per_split)
    desired = math.ceil(target_ctas / bh)
    key_cap = max(s for s in supported if s <= max_by_keys)
    if rounding == "floor":
        capped = max(1, min(desired, key_cap))
        num_splits = max(s for s in supported if s <= capped)
    elif rounding == "ceil":
        cand_ge = [s for s in supported if s >= desired]
        rounded = cand_ge[0] if cand_ge else supported[-1]
        num_splits = min(rounded, key_cap)
    elif rounding == "nearest":
        legal = [s for s in supported if s <= key_cap]
        num_splits = min(legal, key=lambda s: (abs(s - desired), s))
    else:
        raise ValueError(
            f"Unsupported rounding mode {rounding!r}; expected floor, ceil, or nearest"
        )
    reason = (
        f"target_ctas={target_ctas}({target_ctas_per_sm}x{sm_count}SM);"
        f"bh={bh};valid_k={valid_k};desired={desired};max_by_keys={max_by_keys};"
        f"rounding={rounding};max_splits={max_splits};selected_splits={num_splits}"
    )
    return num_splits, reason


def select_decode_splitk_plan(
    bh: int,
    sk: int,
    head_dim: int,
    *,
    precision: str,
    io_dtype: str,
    causal: bool = False,
    causal_offset: int | None = None,
    scale_bits: int | None = None,
    device_profile: DeviceProfile | None = None,
    target_ctas_per_sm: int = DEFAULT_SPLITK_TARGET_CTAS_PER_SM,
    min_keys_per_split: int = DEFAULT_SPLITK_MIN_KEYS_PER_SPLIT,
    rounding: SplitRoundingMode = DEFAULT_SPLITK_ROUNDING,
    max_splits: int = DEFAULT_SPLITK_MAX_SPLITS,
    forced_splits: int | None = None,
    owner_node_id: str = "attn",
    birth: int = 0,
    death: int = 0,
) -> DecodeSplitKPlan:
    """Deterministically select an experimental split-K FlashDecoding plan (Sq=1 only).

    Separate from ``dispatch_attention()`` — never mutates production dispatch,
    never changes precision, and explicitly rejects ``tf32`` and ``fp16_in32``.
    """

    import struct

    from ..memory import plan_splitk_decode_workspace

    if isinstance(bh, bool) or not isinstance(bh, int) or bh < 0:
        raise ValueError(f"bh must be a non-negative integer, got {bh!r}")
    if bh > CUDA_MAX_GRID_Y:
        raise ValueError(f"bh={bh} exceeds CUDA grid_y limit {CUDA_MAX_GRID_Y}")
    if isinstance(sk, bool) or not isinstance(sk, int) or sk < 0:
        raise ValueError(f"sk must be a non-negative integer, got {sk!r}")
    if target_ctas_per_sm <= 0:
        raise ValueError(f"target_ctas_per_sm must be positive, got {target_ctas_per_sm}")
    if min_keys_per_split <= 0:
        raise ValueError(f"min_keys_per_split must be positive, got {min_keys_per_split}")
    if isinstance(max_splits, bool) or not isinstance(max_splits, int) or max_splits <= 0:
        raise ValueError(f"max_splits must be a positive integer, got {max_splits!r}")

    if causal_offset is not None:
        if isinstance(causal_offset, bool) or not isinstance(causal_offset, int):
            raise ValueError("causal_offset must be an integer or None")
        if causal_offset < 0 or causal_offset > CUDA_INT32_MAX:
            raise ValueError(f"causal_offset must be in [0, {CUDA_INT32_MAX}]")

    if precision == "tf32" or (precision == "fp16" and io_dtype == "float32"):
        raise ValueError(
            f"Split-K decode is not implemented for precision={precision!r}, io_dtype={io_dtype!r}; "
            "only ('fp32', 'float32') and ('fp16', 'float16') are supported."
        )

    matches = [
        cfg
        for cfg in DECODE_SPLITK_CONFIG_REGISTRY
        if cfg.precision == precision and cfg.io_dtype == io_dtype and cfg.head_dim == head_dim
    ]
    if not matches:
        raise ValueError(
            f"No experimental split-K config for precision={precision!r}, "
            f"io_dtype={io_dtype!r}, head_dim={head_dim}"
        )
    cfg = matches[0]
    if device_profile is not None:
        if device_profile.compute_capability < cfg.min_compute_capability:
            raise RuntimeError(
                f"Split-K config {cfg.config_id!r} requires CC >= "
                f"{cfg.min_compute_capability / 10:.1f}, got {device_profile.arch_name}"
            )
        if cfg.static_smem_bytes > device_profile.max_static_smem_per_block:
            raise RuntimeError(
                f"Split-K config {cfg.config_id!r} requires {cfg.static_smem_bytes} B static SMEM, "
                f"exceeding {device_profile.max_static_smem_per_block} B on {device_profile.arch_name}"
            )

    if bh > 0 and sk > 0 and bh * sk * head_dim > CUDA_INT32_MAX:
        raise OverflowError("Generated CUDA split-K decode kernels require < 2^31 KV elements")

    # Respect Stage 1I-3A causal semantics strictly: omitted offset => local 0 offset.
    eff_offset = 0 if causal_offset is None else causal_offset
    valid_k = min(sk, eff_offset + 1) if causal else sk

    sm_count = 1 if device_profile is None else device_profile.sm_count
    num_splits, sel_reason = _choose_num_splits(
        bh,
        valid_k,
        cfg.supported_splits,
        sm_count,
        target_ctas_per_sm=target_ctas_per_sm,
        min_keys_per_split=min_keys_per_split,
        rounding=rounding,
        max_splits=max_splits,
        forced_splits=forced_splits,
    )
    reason = f"{sel_reason};causal_offset={causal_offset!r}"

    workspace = plan_splitk_decode_workspace(
        owner_node_id, bh, num_splits, head_dim, birth=birth, death=death
    )
    if scale_bits is None:
        resolved_scale_bits = struct.unpack("<i", struct.pack("<f", 1.0 / math.sqrt(head_dim)))[0]
    else:
        resolved_scale_bits = scale_bits
    arch_perf_validated = device_profile is not None and device_profile.arch_name == cfg.target_arch
    grid_merge = (bh, 1) if num_splits > 1 and bh > 0 else (0, 0)
    block_merge = (head_dim, 1) if num_splits > 1 and bh > 0 else (0, 0)
    return DecodeSplitKPlan(
        config=cfg,
        bh=bh,
        sk=sk,
        valid_k=valid_k,
        num_splits=num_splits,
        grid_partial=(num_splits, bh) if bh > 0 else (0, 0),
        block_partial=(cfg.threads_per_block, 1),
        grid_merge=grid_merge,
        block_merge=block_merge,
        workspace=workspace,
        causal=causal,
        causal_offset=causal_offset,
        reason=reason,
        device_profile=device_profile,
        arch_performance_validated=arch_perf_validated,
        scale_bits=resolved_scale_bits,
    )


def is_decode_splitk_eligible(
    graph: Any,
    node: Any,
    *,
    device_profile: DeviceProfile | None = None,
) -> bool:
    """Return True iff ``node`` qualifies for opt-in experimental split-K FlashDecoding.

    Strictly limits experimental routing to:
    - single-query decoding (``Sq == 1``),
    - explicit ``('fp32', 'float32')`` or ``('fp16', 'float16')`` (never TF32 / FP16-in32),
    - ``head_dim`` in ``{32, 64, 128}``,
    - non-causal OR causal with an explicit ``causal_offset`` (omitted ``causal_offset``
      remains on the existing Stage 1F/1G kernel to preserve legacy local-index semantics).
    """

    from ..ir import Op

    if node.op is not Op.ATTENTION:
        return False
    q_type = graph.node(node.inputs[0]).output_type
    _b, _h, sq, d = q_type.shape
    if sq != 1 or d not in {32, 64, 128}:
        return False
    io_dtype_str = q_type.dtype.value
    if io_dtype_str not in {"float32", "float16"}:
        return False
    default_prec = "fp16" if io_dtype_str == "float16" else "fp32"
    precision_str = str(node.attrs.get("precision", default_prec))
    if not (
        (precision_str == "fp32" and io_dtype_str == "float32")
        or (precision_str == "fp16" and io_dtype_str == "float16")
    ):
        return False
    causal = bool(node.attrs.get("causal", False))
    causal_offset = node.attrs.get("causal_offset")
    if causal and causal_offset is None:
        return False
    matches = [
        cfg
        for cfg in DECODE_SPLITK_CONFIG_REGISTRY
        if cfg.precision == precision_str and cfg.io_dtype == io_dtype_str and cfg.head_dim == d
    ]
    if not matches:
        return False
    cfg = matches[0]
    if device_profile is not None:
        if device_profile.compute_capability < cfg.min_compute_capability:
            return False
        if cfg.static_smem_bytes > device_profile.max_static_smem_per_block:
            return False
    return True


def select_decode_splitk_plan_for_node(
    graph: Any,
    node: Any,
    *,
    device_profile: DeviceProfile | None = None,
    forced_splits: int | None = None,
    experimental_bh1_long_context: bool = False,
    experimental_fp16_d32_vec: bool = False,
    birth: int = 0,
    death: int = 0,
) -> DecodeSplitKPlan:
    """Build a ``DecodeSplitKPlan`` directly from an ``Op.ATTENTION`` graph node."""

    import struct

    q_type = graph.node(node.inputs[0]).output_type
    k_type = graph.node(node.inputs[1]).output_type
    b, h, sq, d = q_type.shape
    if sq != 1:
        raise ValueError(f"Split-K FlashDecoding requires sq == 1, got sq={sq}")
    bh = b * h
    sk = k_type.shape[2]
    io_dtype_str = q_type.dtype.value
    default_prec = "fp16" if io_dtype_str == "float16" else "fp32"
    precision_str = str(node.attrs.get("precision", default_prec))
    causal = bool(node.attrs.get("causal", False))
    causal_offset = node.attrs.get("causal_offset")
    scale_attr = node.attrs.get("scale")
    scale_float = (1.0 / math.sqrt(d)) if scale_attr is None else float(scale_attr)
    scale_bits = struct.unpack("<i", struct.pack("<f", scale_float))[0]
    if experimental_bh1_long_context and bh == 1:
        return select_experimental_bh1_decode_splitk_plan(
            sk,
            d,
            precision=precision_str,
            io_dtype=io_dtype_str,
            causal=causal,
            causal_offset=causal_offset,
            scale_bits=scale_bits,
            device_profile=device_profile,
            forced_splits=forced_splits,
            owner_node_id=node.id,
            birth=birth,
            death=death,
        )
    if (
        experimental_fp16_d32_vec
        and precision_str == "fp16"
        and io_dtype_str == "float16"
        and d == 32
    ):
        return select_experimental_fp16_d32_vec_plan(
            bh,
            sk,
            causal=causal,
            causal_offset=causal_offset,
            scale_bits=scale_bits,
            device_profile=device_profile,
            forced_splits=forced_splits,
            owner_node_id=node.id,
            birth=birth,
            death=death,
        )
    return select_decode_splitk_plan(
        bh,
        sk,
        d,
        precision=precision_str,
        io_dtype=io_dtype_str,
        causal=causal,
        causal_offset=causal_offset,
        scale_bits=scale_bits,
        device_profile=device_profile,
        forced_splits=forced_splits,
        owner_node_id=node.id,
        birth=birth,
        death=death,
    )


# ---------------------------------------------------------------------------
# Stage 1I-4 Approved Narrow Production Promotion Gates (RTX 2050, sm_86, 16 SMs)
# 5 configs enabled within explicit eligibility domains; fp16_in16 d=32, fp32 d=128
# at B*H=1, fp16_in16 d=64/128 at B*H=1, TF32, FP16-in32, causal_offset=None,
# Sq!=1, and unvalidated devices retain Stage 1F/1G. dispatch_attention() unchanged.
# ---------------------------------------------------------------------------

VALIDATED_RTX2050_DECODE_DEVICE_NAME = "NVIDIA GeForce RTX 2050"


@dataclass(frozen=True, slots=True)
class DecodePromotionRule:
    """Per-configuration production routing gate for validated split-K decode configs."""

    config_id: str
    min_bh: int
    caveat: str


PROMOTION_CANDIDATE_DECODE_RULES: dict[str, DecodePromotionRule] = {
    "decode_splitk_fp32_d32_w4_exp": DecodePromotionRule(
        config_id="decode_splitk_fp32_d32_w4_exp",
        min_bh=1,
        caveat="Validated strictly on NVIDIA GeForce RTX 2050 (sm_86, 16 SMs).",
    ),
    "decode_splitk_fp32_d64_w4_exp": DecodePromotionRule(
        config_id="decode_splitk_fp32_d64_w4_exp",
        min_bh=1,
        caveat="Validated strictly on NVIDIA GeForce RTX 2050 (sm_86, 16 SMs).",
    ),
    "decode_splitk_fp32_d128_w4_exp": DecodePromotionRule(
        config_id="decode_splitk_fp32_d128_w4_exp",
        min_bh=2,
        caveat=(
            "Validated on RTX 2050 (sm_86, 16 SMs) for bh >= 2 only "
            "(bh=1 excluded: 0.941763x vs FP32 cuBLAS, CI [+4.300797, +4.941604] us)."
        ),
    ),
    # decode_splitk_fp16_in16_d32_w4_exp is intentionally excluded (kept experimental).
    "decode_splitk_fp16_in16_d64_w4_exp": DecodePromotionRule(
        config_id="decode_splitk_fp16_in16_d64_w4_exp",
        min_bh=2,
        caveat="Validated on RTX 2050 (sm_86, 16 SMs) for bh >= 2 only (bh=1 excluded).",
    ),
    "decode_splitk_fp16_in16_d128_w4_exp": DecodePromotionRule(
        config_id="decode_splitk_fp16_in16_d128_w4_exp",
        min_bh=2,
        caveat="Validated on RTX 2050 (sm_86, 16 SMs) for bh >= 2 only (bh=1 excluded).",
    ),
}


def is_validated_rtx2050_decode_profile(device: DeviceProfile | None) -> bool:
    """Return True only for the exact measured RTX 2050 (sm_86, 16-SM) hardware profile.

    Prevents equating other SM 8.6 GPUs (e.g. RTX 3060/3090/A10 or unnamed 16-SM SKUs)
    with the measured RTX 2050 evidence profile.
    """

    if device is None:
        return False
    return (
        device.device_name == VALIDATED_RTX2050_DECODE_DEVICE_NAME
        and device.arch_name == DEFAULT_RTX2050_PROFILE.arch_name
        and device.compute_capability == DEFAULT_RTX2050_PROFILE.compute_capability
        and device.sm_count == DEFAULT_RTX2050_PROFILE.sm_count
        and device.max_static_smem_per_block == DEFAULT_RTX2050_PROFILE.max_static_smem_per_block
        and device.max_optin_smem_per_block == DEFAULT_RTX2050_PROFILE.max_optin_smem_per_block
        and device.smem_per_sm == DEFAULT_RTX2050_PROFILE.smem_per_sm
        and device.regs_per_sm == DEFAULT_RTX2050_PROFILE.regs_per_sm
        and device.driver_reserved_smem_bytes == DEFAULT_RTX2050_PROFILE.driver_reserved_smem_bytes
    )


def is_decode_splitk_promotion_eligible(
    graph: Any,
    node: Any,
    *,
    device_profile: DeviceProfile | None = None,
) -> tuple[bool, str]:
    """Evaluate the proposed narrow Stage 1I-4 promotion eligibility gates (read-only).

    Does NOT activate production routing or mutate precision/flags; returns
    ``(eligible, reason)`` so unsupported shapes, dtypes, causal modes, and devices
    explicitly retain the existing Stage 1F/1G fallback.
    """

    from ..ir import Op

    if node.op is not Op.ATTENTION:
        return False, "not_attention_op"
    if not is_validated_rtx2050_decode_profile(device_profile):
        return False, "unvalidated_device_profile"
    assert device_profile is not None

    q_type = graph.node(node.inputs[0]).output_type
    b, h, sq, d = q_type.shape
    bh = b * h
    if sq != 1:
        return False, f"sq_not_1(sq={sq})"
    if d not in {32, 64, 128}:
        return False, f"unsupported_head_dim(d={d})"
    io_dtype_str = q_type.dtype.value
    if io_dtype_str not in {"float32", "float16"}:
        return False, f"unsupported_io_dtype({io_dtype_str})"
    default_prec = "fp16" if io_dtype_str == "float16" else "fp32"
    precision_str = str(node.attrs.get("precision", default_prec))
    if not (
        (precision_str == "fp32" and io_dtype_str == "float32")
        or (precision_str == "fp16" and io_dtype_str == "float16")
    ):
        return False, f"excluded_precision_io({precision_str},{io_dtype_str})"

    causal = bool(node.attrs.get("causal", False))
    causal_offset = node.attrs.get("causal_offset")
    if causal and causal_offset is None:
        return False, "causal_missing_explicit_offset"

    # Stage 1I-6 promoted Candidate A single-head (B*H=1) configs:
    # fp32 d=64 (32 splits), fp32 d=128 (32 splits), fp16_in16 d=128 (64 splits).
    # fp32 d=32 bh=1 stays on Stage 1I-4 s=16; fp16 d=32/64 bh=1 remain excluded.
    if bh == 1:
        bh1_matches = [
            cfg
            for cfg in DECODE_SPLITK_BH1_EXPERIMENTAL_REGISTRY
            if cfg.precision == precision_str and cfg.io_dtype == io_dtype_str and cfg.head_dim == d
        ]
        if (
            bh1_matches
            and bh1_matches[0].production_enabled
            and bh1_matches[0].holdout_validated
            and bh1_matches[0].config_id in PROMOTED_STAGE1I6_BH1_CONFIG_IDS
        ):
            cfg_bh1 = bh1_matches[0]
            if cfg_bh1.accum_dtype != "float32" or cfg_bh1.workspace_dtype != "float32":
                return False, "non_fp32_accum_or_workspace"
            if device_profile.compute_capability < cfg_bh1.min_compute_capability:
                return False, f"device_cc_below_min({device_profile.compute_capability})"
            if cfg_bh1.static_smem_bytes > device_profile.max_static_smem_per_block:
                return False, f"smem_exceeds_limit({cfg_bh1.static_smem_bytes})"
            cap = 32 if precision_str == "fp32" else 64
            return True, f"eligible({cfg_bh1.config_id});stage1i6_rtx2050_bh1_max_splits_{cap}"

    # Stage 1I-6 promoted Candidate B: fp16_in16 d=32 vectorized sw8 for B*H>=2.
    # Runtime alignment check requires 8B-aligned Q/K/V; misaligned pointers fall back
    # to the non-experimental Stage 1G kernel (never experimental scalar split-K).
    if precision_str == "fp16" and io_dtype_str == "float16" and d == 32 and bh >= 2:
        cfg_vec = DECODE_SPLITK_FP16_D32_VEC_CONFIG
        if cfg_vec.production_enabled and cfg_vec.holdout_validated:
            if cfg_vec.accum_dtype != "float32" or cfg_vec.workspace_dtype != "float32":
                return False, "non_fp32_accum_or_workspace"
            if device_profile.compute_capability < cfg_vec.min_compute_capability:
                return False, f"device_cc_below_min({device_profile.compute_capability})"
            if cfg_vec.static_smem_bytes > device_profile.max_static_smem_per_block:
                return False, f"smem_exceeds_limit({cfg_vec.static_smem_bytes})"
            return True, (
                f"eligible({cfg_vec.config_id});stage1i6_rtx2050_aligned_8b_only_else_stage1g"
            )

    matches = [
        cfg
        for cfg in DECODE_SPLITK_CONFIG_REGISTRY
        if cfg.precision == precision_str and cfg.io_dtype == io_dtype_str and cfg.head_dim == d
    ]
    if not matches:
        return False, f"no_splitk_config({precision_str},{io_dtype_str},d={d})"
    cfg = matches[0]
    if not (cfg.production_enabled and cfg.holdout_validated):
        return False, f"config_kept_experimental({cfg.config_id})"
    if cfg.accum_dtype != "float32" or cfg.workspace_dtype != "float32":
        return False, "non_fp32_accum_or_workspace"
    if cfg.config_id not in PROMOTION_CANDIDATE_DECODE_RULES:
        return False, f"config_kept_experimental({cfg.config_id})"
    rule = PROMOTION_CANDIDATE_DECODE_RULES[cfg.config_id]
    if bh < rule.min_bh:
        return False, f"bh_below_min(bh={bh},min_bh={rule.min_bh})"
    if device_profile.compute_capability < cfg.min_compute_capability:
        return False, f"device_cc_below_min({device_profile.compute_capability})"
    if cfg.static_smem_bytes > device_profile.max_static_smem_per_block:
        return False, f"smem_exceeds_limit({cfg.static_smem_bytes})"
    return True, f"eligible({cfg.config_id});{rule.caveat}"


# ---------------------------------------------------------------------------
# Stage 1I-5A: Experimental B*H=1 Long-Context Split-K Registry & Selector
# Strictly separate from DECODE_SPLITK_CONFIG_REGISTRY and production routing.
# Every entry has holdout_validated=False and production_enabled=False.
# Enabled exclusively under enable_experimental_decode_splitk=True for B*H=1;
# global DEFAULT_SPLITK_MAX_SPLITS=16 and B*H>=2 selection remain untouched.
# ---------------------------------------------------------------------------

SUPPORTED_DECODE_SPLITS_BH1_FP32: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
SUPPORTED_DECODE_SPLITS_BH1_FP16: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
DEFAULT_SPLITK_BH1_FP32_MAX_SPLITS = 32
DEFAULT_SPLITK_BH1_FP16_MAX_SPLITS = 64

_STAGE1I5_EVIDENCE: tuple[str, ...] = (
    "docs/STAGE1I5_LONG_CONTEXT_OPTIMIZATION.md",
    "benchmarks/results/stage1i5-inv-a-results.json",
    "benchmarks/results/stage1i5-ncu.json",
)
_STAGE1I5C_PROMOTED_EVIDENCE: tuple[str, ...] = (
    *_STAGE1I5_EVIDENCE,
    "docs/STAGE1I5C_HOLDOUT_AUDIT.md",
    "benchmarks/results/stage1i5c-manifest.json",
    "benchmarks/results/stage1i5c-results.json",
    "benchmarks/results/stage1i5c-audit.json",
    "benchmarks/results/stage1i5c-ncu.json",
)
PROMOTED_STAGE1I6_BH1_CONFIG_IDS: frozenset[str] = frozenset(
    {
        "decode_splitk_fp32_d64_w4_bh1_s32_exp",
        "decode_splitk_fp32_d128_w4_bh1_s32_exp",
        "decode_splitk_fp16_in16_d128_w4_bh1_s64_exp",
    }
)

DECODE_SPLITK_BH1_EXPERIMENTAL_REGISTRY: tuple[DecodeSplitKConfig, ...] = (
    DecodeSplitKConfig(
        config_id="decode_splitk_fp32_d32_w4_bh1_s32_exp",
        kernel_family="flash_decoding_splitk_simt",
        precision="fp32",
        io_dtype="float32",
        accum_dtype="float32",
        workspace_dtype="float32",
        head_dim=32,
        num_warps=4,
        supported_splits=SUPPORTED_DECODE_SPLITS_BH1_FP32,
        min_compute_capability=0,
        static_smem_bytes=544,
        regs_per_thread=35,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP32_SIMT_TOLERANCE,
        evidence_artifacts=_STAGE1I5_EVIDENCE,
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=False,
        production_enabled=False,
    ),
    DecodeSplitKConfig(
        config_id="decode_splitk_fp32_d64_w4_bh1_s32_exp",
        kernel_family="flash_decoding_splitk_simt",
        precision="fp32",
        io_dtype="float32",
        accum_dtype="float32",
        workspace_dtype="float32",
        head_dim=64,
        num_warps=4,
        supported_splits=SUPPORTED_DECODE_SPLITS_BH1_FP32,
        min_compute_capability=0,
        static_smem_bytes=1_056,
        regs_per_thread=36,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP32_SIMT_TOLERANCE,
        evidence_artifacts=_STAGE1I5C_PROMOTED_EVIDENCE,
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    DecodeSplitKConfig(
        config_id="decode_splitk_fp32_d128_w4_bh1_s32_exp",
        kernel_family="flash_decoding_splitk_simt",
        precision="fp32",
        io_dtype="float32",
        accum_dtype="float32",
        workspace_dtype="float32",
        head_dim=128,
        num_warps=4,
        supported_splits=SUPPORTED_DECODE_SPLITS_BH1_FP32,
        min_compute_capability=0,
        static_smem_bytes=2_080,
        regs_per_thread=40,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP32_SIMT_TOLERANCE,
        evidence_artifacts=_STAGE1I5C_PROMOTED_EVIDENCE,
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
    DecodeSplitKConfig(
        config_id="decode_splitk_fp16_in16_d32_w4_bh1_s64_exp",
        kernel_family="flash_decoding_splitk_simt",
        precision="fp16",
        io_dtype="float16",
        accum_dtype="float32",
        workspace_dtype="float32",
        head_dim=32,
        num_warps=4,
        supported_splits=SUPPORTED_DECODE_SPLITS_BH1_FP16,
        min_compute_capability=0,
        static_smem_bytes=544,
        regs_per_thread=33,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP16_IN16_TC_TOLERANCE,
        evidence_artifacts=_STAGE1I5_EVIDENCE,
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=False,
        production_enabled=False,
    ),
    DecodeSplitKConfig(
        config_id="decode_splitk_fp16_in16_d64_w4_bh1_s64_exp",
        kernel_family="flash_decoding_splitk_simt",
        precision="fp16",
        io_dtype="float16",
        accum_dtype="float32",
        workspace_dtype="float32",
        head_dim=64,
        num_warps=4,
        supported_splits=SUPPORTED_DECODE_SPLITS_BH1_FP16,
        min_compute_capability=0,
        static_smem_bytes=1_056,
        regs_per_thread=40,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP16_IN16_TC_TOLERANCE,
        evidence_artifacts=_STAGE1I5_EVIDENCE,
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=False,
        production_enabled=False,
    ),
    DecodeSplitKConfig(
        config_id="decode_splitk_fp16_in16_d128_w4_bh1_s64_exp",
        kernel_family="flash_decoding_splitk_simt",
        precision="fp16",
        io_dtype="float16",
        accum_dtype="float32",
        workspace_dtype="float32",
        head_dim=128,
        num_warps=4,
        supported_splits=SUPPORTED_DECODE_SPLITS_BH1_FP16,
        min_compute_capability=0,
        static_smem_bytes=2_080,
        regs_per_thread=40,
        local_bytes=0,
        target_arch="sm_86",
        tolerance=FP16_IN16_TC_TOLERANCE,
        evidence_artifacts=_STAGE1I5C_PROMOTED_EVIDENCE,
        implemented=True,
        correctness_validated=True,
        performance_measured=True,
        holdout_validated=True,
        production_enabled=True,
    ),
)


def select_experimental_bh1_decode_splitk_plan(
    sk: int,
    head_dim: int,
    *,
    precision: str,
    io_dtype: str,
    causal: bool = False,
    causal_offset: int | None = None,
    scale_bits: int | None = None,
    device_profile: DeviceProfile | None = None,
    target_ctas_per_sm: int = DEFAULT_SPLITK_TARGET_CTAS_PER_SM,
    min_keys_per_split: int = DEFAULT_SPLITK_MIN_KEYS_PER_SPLIT,
    rounding: SplitRoundingMode = DEFAULT_SPLITK_ROUNDING,
    forced_splits: int | None = None,
    owner_node_id: str = "attn",
    birth: int = 0,
    death: int = 0,
) -> DecodeSplitKPlan:
    """Select an experimental single-head (``B*H=1``) split-K plan (Stage 1I-5A).

    Uses precision-specific partition caps derived from Stage 1I-5 exploration on
    RTX 2050 (``sm_86``, 16 SMs): ``max_splits=32`` for FP32 SIMT and ``max_splits=64``
    for FP16-in16, while preserving ``min_keys_per_split=32``, FP32 accumulation/merge,
    and zero-workspace ``num_splits=1`` behavior. Always sets
    ``arch_performance_validated=False`` until an independent holdout passes.
    """

    import struct

    from ..memory import plan_splitk_decode_workspace

    bh = 1
    if isinstance(sk, bool) or not isinstance(sk, int) or sk < 0:
        raise ValueError(f"sk must be a non-negative integer, got {sk!r}")
    if target_ctas_per_sm <= 0:
        raise ValueError(f"target_ctas_per_sm must be positive, got {target_ctas_per_sm}")
    if min_keys_per_split <= 0:
        raise ValueError(f"min_keys_per_split must be positive, got {min_keys_per_split}")

    if causal_offset is not None:
        if isinstance(causal_offset, bool) or not isinstance(causal_offset, int):
            raise ValueError("causal_offset must be an integer or None")
        if causal_offset < 0 or causal_offset > CUDA_INT32_MAX:
            raise ValueError(f"causal_offset must be in [0, {CUDA_INT32_MAX}]")

    if precision == "tf32" or (precision == "fp16" and io_dtype == "float32"):
        raise ValueError(
            f"Experimental B*H=1 split-K decode is not implemented for precision={precision!r}, "
            f"io_dtype={io_dtype!r}; only ('fp32', 'float32') and ('fp16', 'float16') are supported."
        )

    matches = [
        cfg
        for cfg in DECODE_SPLITK_BH1_EXPERIMENTAL_REGISTRY
        if cfg.precision == precision and cfg.io_dtype == io_dtype and cfg.head_dim == head_dim
    ]
    if not matches:
        raise ValueError(
            f"No experimental B*H=1 split-K config for precision={precision!r}, "
            f"io_dtype={io_dtype!r}, head_dim={head_dim}"
        )
    cfg = matches[0]
    if device_profile is not None:
        if device_profile.compute_capability < cfg.min_compute_capability:
            raise RuntimeError(
                f"Split-K config {cfg.config_id!r} requires CC >= "
                f"{cfg.min_compute_capability / 10:.1f}, got {device_profile.arch_name}"
            )
        if cfg.static_smem_bytes > device_profile.max_static_smem_per_block:
            raise RuntimeError(
                f"Split-K config {cfg.config_id!r} requires {cfg.static_smem_bytes} B static SMEM, "
                f"exceeding {device_profile.max_static_smem_per_block} B on {device_profile.arch_name}"
            )

    if sk > 0 and sk * head_dim > CUDA_INT32_MAX:
        raise OverflowError("Generated CUDA split-K decode kernels require < 2^31 KV elements")

    eff_max_splits = (
        DEFAULT_SPLITK_BH1_FP32_MAX_SPLITS
        if precision == "fp32"
        else DEFAULT_SPLITK_BH1_FP16_MAX_SPLITS
    )
    eff_offset = 0 if causal_offset is None else causal_offset
    valid_k = min(sk, eff_offset + 1) if causal else sk

    sm_count = 1 if device_profile is None else device_profile.sm_count
    num_splits, sel_reason = _choose_num_splits(
        bh,
        valid_k,
        cfg.supported_splits,
        sm_count,
        target_ctas_per_sm=target_ctas_per_sm,
        min_keys_per_split=min_keys_per_split,
        rounding=rounding,
        max_splits=eff_max_splits,
        forced_splits=forced_splits,
    )
    reason = f"exp_bh1_long_context;{sel_reason};causal_offset={causal_offset!r}"

    workspace = plan_splitk_decode_workspace(
        owner_node_id, bh, num_splits, head_dim, birth=birth, death=death
    )
    if scale_bits is None:
        resolved_scale_bits = struct.unpack("<i", struct.pack("<f", 1.0 / math.sqrt(head_dim)))[0]
    else:
        resolved_scale_bits = scale_bits
    grid_merge = (bh, 1) if num_splits > 1 else (0, 0)
    block_merge = (head_dim, 1) if num_splits > 1 else (0, 0)
    return DecodeSplitKPlan(
        config=cfg,
        bh=bh,
        sk=sk,
        valid_k=valid_k,
        num_splits=num_splits,
        grid_partial=(num_splits, bh),
        block_partial=(cfg.threads_per_block, 1),
        grid_merge=grid_merge,
        block_merge=block_merge,
        workspace=workspace,
        causal=causal,
        causal_offset=causal_offset,
        reason=reason,
        device_profile=device_profile,
        arch_performance_validated=(
            cfg.production_enabled and is_validated_rtx2050_decode_profile(device_profile)
        ),
        scale_bits=resolved_scale_bits,
    )


# ---------------------------------------------------------------------------
# Stage 1I-5B / 1I-6: FP16-in16 d=32 Vectorized Sub-Warp Kernel Entry
# Strictly separate from DECODE_SPLITK_CONFIG_REGISTRY and Candidate A.
# Promoted in Stage 1I-6 for B*H>=2 on exact RTX 2050 (sm_86, 16 SMs) with
# 8-byte-aligned Q/K/V pointers only; misaligned production inputs fall back
# to the non-experimental Stage 1G kernel (never experimental scalar split-K).
# ---------------------------------------------------------------------------

DECODE_SPLITK_FP16_D32_VEC_CONFIG_ID = "decode_splitk_fp16_in16_d32_vec_h4_4k_sw8_w4_exp"

DECODE_SPLITK_FP16_D32_VEC_CONFIG = DecodeSplitKConfig(
    config_id=DECODE_SPLITK_FP16_D32_VEC_CONFIG_ID,
    kernel_family="flash_decoding_splitk_vec_h4_4k_sw8_w4",
    precision="fp16",
    io_dtype="float16",
    accum_dtype="float32",
    workspace_dtype="float32",
    head_dim=32,
    num_warps=4,
    supported_splits=SUPPORTED_DECODE_SPLITS,
    min_compute_capability=0,
    static_smem_bytes=2_176,  # s_m[16]=64 + s_l[16]=64 + s_o[16][32]=2048
    regs_per_thread=48,
    local_bytes=0,
    target_arch="sm_86",
    tolerance=FP16_IN16_TC_TOLERANCE,
    evidence_artifacts=(
        "docs/STAGE1I5_LONG_CONTEXT_OPTIMIZATION.md",
        "benchmarks/results/stage1i5-inv-b-results.json",
        "benchmarks/results/stage1i5-ncu.json",
        "docs/STAGE1I5B_VECTOR_LOADS.md",
        "docs/STAGE1I5C_HOLDOUT_AUDIT.md",
        "benchmarks/results/stage1i5c-manifest.json",
        "benchmarks/results/stage1i5c-results.json",
        "benchmarks/results/stage1i5c-audit.json",
        "benchmarks/results/stage1i5c-ncu.json",
    ),
    implemented=True,
    correctness_validated=True,
    performance_measured=True,
    holdout_validated=True,
    production_enabled=True,
)

DECODE_SPLITK_VEC_EXPERIMENTAL_REGISTRY: tuple[DecodeSplitKConfig, ...] = (
    DECODE_SPLITK_FP16_D32_VEC_CONFIG,
)


def select_experimental_fp16_d32_vec_plan(
    bh: int,
    sk: int,
    *,
    causal: bool = False,
    causal_offset: int | None = None,
    scale_bits: int | None = None,
    device_profile: DeviceProfile | None = None,
    target_ctas_per_sm: int = DEFAULT_SPLITK_TARGET_CTAS_PER_SM,
    min_keys_per_split: int = DEFAULT_SPLITK_MIN_KEYS_PER_SPLIT,
    rounding: SplitRoundingMode = DEFAULT_SPLITK_ROUNDING,
    max_splits: int = DEFAULT_SPLITK_MAX_SPLITS,
    forced_splits: int | None = None,
    owner_node_id: str = "attn",
    birth: int = 0,
    death: int = 0,
) -> DecodeSplitKPlan:
    """Select the experimental FP16-in16 ``d=32`` ``vec_h4_4k_sw8_w4`` plan (Stage 1I-5B).

    Preserves the calibrated ``B*H >= 2`` split-selection policy, FP32 accumulation and
    merge workspace, explicit ``causal_offset`` semantics, and ``num_splits=1`` direct
    output. Keeps ``arch_performance_validated=False`` until an independent holdout passes.
    """

    import struct

    from ..memory import plan_splitk_decode_workspace

    if isinstance(bh, bool) or not isinstance(bh, int) or bh < 0:
        raise ValueError(f"bh must be a non-negative integer, got {bh!r}")
    if bh == 1:
        raise ValueError(
            "vec_h4_4k_sw8_w4 experimental selection is scoped to bh != 1 so Candidate A "
            "single-head selection remains unchanged"
        )
    if bh > CUDA_MAX_GRID_Y:
        raise ValueError(f"bh={bh} exceeds CUDA grid_y limit {CUDA_MAX_GRID_Y}")
    if isinstance(sk, bool) or not isinstance(sk, int) or sk < 0:
        raise ValueError(f"sk must be a non-negative integer, got {sk!r}")
    if target_ctas_per_sm <= 0:
        raise ValueError(f"target_ctas_per_sm must be positive, got {target_ctas_per_sm}")
    if min_keys_per_split <= 0:
        raise ValueError(f"min_keys_per_split must be positive, got {min_keys_per_split}")
    if isinstance(max_splits, bool) or not isinstance(max_splits, int) or max_splits <= 0:
        raise ValueError(f"max_splits must be a positive integer, got {max_splits!r}")
    if causal_offset is not None:
        if isinstance(causal_offset, bool) or not isinstance(causal_offset, int):
            raise ValueError("causal_offset must be an integer or None")
        if causal_offset < 0 or causal_offset > CUDA_INT32_MAX:
            raise ValueError(f"causal_offset must be in [0, {CUDA_INT32_MAX}]")

    cfg = DECODE_SPLITK_FP16_D32_VEC_CONFIG
    if device_profile is not None:
        if device_profile.compute_capability < cfg.min_compute_capability:
            raise RuntimeError(
                f"Split-K config {cfg.config_id!r} requires CC >= "
                f"{cfg.min_compute_capability / 10:.1f}, got {device_profile.arch_name}"
            )
        if cfg.static_smem_bytes > device_profile.max_static_smem_per_block:
            raise RuntimeError(
                f"Split-K config {cfg.config_id!r} requires {cfg.static_smem_bytes} B static SMEM, "
                f"exceeding {device_profile.max_static_smem_per_block} B on {device_profile.arch_name}"
            )

    if bh > 0 and sk > 0 and bh * sk * 32 > CUDA_INT32_MAX:
        raise OverflowError("Generated CUDA split-K decode kernels require < 2^31 KV elements")

    eff_offset = 0 if causal_offset is None else causal_offset
    valid_k = min(sk, eff_offset + 1) if causal else sk
    sm_count = 1 if device_profile is None else device_profile.sm_count
    num_splits, sel_reason = _choose_num_splits(
        bh,
        valid_k,
        cfg.supported_splits,
        sm_count,
        target_ctas_per_sm=target_ctas_per_sm,
        min_keys_per_split=min_keys_per_split,
        rounding=rounding,
        max_splits=max_splits,
        forced_splits=forced_splits,
    )
    reason = f"exp_fp16_d32_vec_h4_4k_sw8_w4;{sel_reason};causal_offset={causal_offset!r}"
    workspace = plan_splitk_decode_workspace(
        owner_node_id, bh, num_splits, 32, birth=birth, death=death
    )
    if scale_bits is None:
        resolved_scale_bits = struct.unpack("<i", struct.pack("<f", 1.0 / math.sqrt(32)))[0]
    else:
        resolved_scale_bits = scale_bits
    grid_merge = (bh, 1) if num_splits > 1 and bh > 0 else (0, 0)
    block_merge = (32, 1) if num_splits > 1 and bh > 0 else (0, 0)
    return DecodeSplitKPlan(
        config=cfg,
        bh=bh,
        sk=sk,
        valid_k=valid_k,
        num_splits=num_splits,
        grid_partial=(num_splits, bh) if bh > 0 else (0, 0),
        block_partial=(cfg.threads_per_block, 1),
        grid_merge=grid_merge,
        block_merge=block_merge,
        workspace=workspace,
        causal=causal,
        causal_offset=causal_offset,
        reason=reason,
        device_profile=device_profile,
        arch_performance_validated=(
            cfg.production_enabled and is_validated_rtx2050_decode_profile(device_profile)
        ),
        scale_bits=resolved_scale_bits,
    )


def select_production_decode_splitk_plan_for_node(
    graph: Any,
    node: Any,
    *,
    device_profile: DeviceProfile | None = None,
    forced_splits: int | None = None,
    birth: int = 0,
    death: int = 0,
) -> DecodeSplitKPlan:
    """Select the production split-K plan for a node approved by Stage 1I-4 / Stage 1I-6.

    Routes strictly:
    - ``bh == 1`` with ``(fp32, d=64/128)`` -> ``bh1_s32_exp`` (max 32 splits)
    - ``bh == 1`` with ``(fp16_in16, d=128)`` -> ``bh1_s64_exp`` (max 64 splits)
    - ``bh >= 2`` with ``(fp16_in16, d=32)`` -> ``vec_h4_4k_sw8_w4`` (aligned 8B Q/K/V only;
      runtime falls back to non-experimental Stage 1G when misaligned)
    - All other eligible nodes -> unchanged Stage 1I-4 ``select_decode_splitk_plan``.
    """

    import struct

    q_type = graph.node(node.inputs[0]).output_type
    k_type = graph.node(node.inputs[1]).output_type
    b, h, sq, d = q_type.shape
    if sq != 1:
        raise ValueError(f"Split-K FlashDecoding requires sq == 1, got sq={sq}")
    bh = b * h
    sk = k_type.shape[2]
    io_dtype_str = q_type.dtype.value
    default_prec = "fp16" if io_dtype_str == "float16" else "fp32"
    precision_str = str(node.attrs.get("precision", default_prec))
    causal = bool(node.attrs.get("causal", False))
    causal_offset = node.attrs.get("causal_offset")
    scale_attr = node.attrs.get("scale")
    scale_float = (1.0 / math.sqrt(d)) if scale_attr is None else float(scale_attr)
    scale_bits = struct.unpack("<i", struct.pack("<f", scale_float))[0]

    if bh == 1 and (precision_str, io_dtype_str, d) in {
        ("fp32", "float32", 64),
        ("fp32", "float32", 128),
        ("fp16", "float16", 128),
    }:
        return select_experimental_bh1_decode_splitk_plan(
            sk,
            d,
            precision=precision_str,
            io_dtype=io_dtype_str,
            causal=causal,
            causal_offset=causal_offset,
            scale_bits=scale_bits,
            device_profile=device_profile,
            forced_splits=forced_splits,
            owner_node_id=node.id,
            birth=birth,
            death=death,
        )
    if bh >= 2 and (precision_str, io_dtype_str, d) == ("fp16", "float16", 32):
        return select_experimental_fp16_d32_vec_plan(
            bh,
            sk,
            causal=causal,
            causal_offset=causal_offset,
            scale_bits=scale_bits,
            device_profile=device_profile,
            forced_splits=forced_splits,
            owner_node_id=node.id,
            birth=birth,
            death=death,
        )
    return select_decode_splitk_plan(
        bh,
        sk,
        d,
        precision=precision_str,
        io_dtype=io_dtype_str,
        causal=causal,
        causal_offset=causal_offset,
        scale_bits=scale_bits,
        device_profile=device_profile,
        forced_splits=forced_splits,
        owner_node_id=node.id,
        birth=birth,
        death=death,
    )
