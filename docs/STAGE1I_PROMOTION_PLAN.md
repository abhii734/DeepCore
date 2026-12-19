# DeepCore Stage 1I-4 — Conditional Production Promotion Plan (Pending Review)

> **Status: APPLIED (narrow approved promotion on RTX 2050 `sm_86`, 16 SMs; `min_bh=2` enforced on `decode_splitk_fp32_d128_w4_exp`).**
> Five validated configs now have `holdout_validated = True` and `production_enabled = True` inside `is_decode_splitk_promotion_eligible(...)`. `decode_splitk_fp16_in16_d32_w4_exp` remains `holdout_validated = False, production_enabled = False`; `fp32 d=128` at `B*H=1`, `fp16_in16 d=64/128` at `B*H=1`, `TF32`, `FP16-in32`, omitted `causal_offset=None`, `Sq != 1`, unvalidated devices, `dispatch_attention()`, the frozen split-selection policy (`target_ctas_per_sm=5, min_keys_per_split=32, rounding="ceil", max_splits=16`), and GEMM implementations remain **unchanged**. No commits, tags, or pushes were made.

---

## 1. Evidence Preserved & Verified

All Stage 1I-4 artifacts were verified bit-for-bit unmodified:

| Artifact | SHA-256 |
| --- | --- |
| `stage1i-holdout-manifest.json` | `3341dfe2e405400df973941b55c6d0577b5894ff3d5670ab11d02dca51be2057` |
| `stage1i-holdout-results.json` | `0a9cde622dea9cd675969f84cbb1cbee9fec9c27c051b5bf5ab9b14bbf89c076` |
| `stage1i-holdout-audit.json` | `be78e054bdf8724a235ffb8305cc5c783ad541663604e4bf9e80f84211864cde` |
| `stage1i-holdout-ncu.json` | `d8a4ef6444ee7c34fb5d1e692d5db7603e9aba20c39d5fbda69a5d3ed8ee1649` |
| Frozen policy JSON | `555eef01a7c84677d714b3f666d8ccd145656cbde6dd226661d1accc7ed224aa` |
| Pre-safeguard `attention_registry.py` | `7f1181db56aa72766ee099fed35212cc4822201f25001f2fa12239b245fde2f4` |
| Pre-safeguard `git diff 040d9fc` (`123,669 B`) | `e6cae490c076392e54f69f9abeb5d1be9918fb1cd9d33a81f7ad2ce7fe904533` |

Exact paired 95% CIs for all three cuBLAS-loss cases have been added to [STAGE1I_HOLDOUT_AUDIT.md](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/docs/STAGE1I_HOLDOUT_AUDIT.md) (measurement JSONs and all 6 raw `ncu_1i4_*.csv` files untouched).

---

## 2. Narrow Promotion Eligibility Matrix

| Config ID | Precision / I/O | `d` | Proposed `holdout_validated` | Proposed `production_enabled` | Gate / Restriction |
| --- | --- | ---: | --- | --- | --- |
| `decode_splitk_fp32_d32_w4_exp` | `fp32` / `float32` | `32` | `True` | `True` | RTX 2050 (`sm_86`, 16 SMs), `Sq=1`, non-causal or explicit `causal_offset` |
| `decode_splitk_fp32_d64_w4_exp` | `fp32` / `float32` | `64` | `True` | `True` | RTX 2050 (`sm_86`, 16 SMs), `Sq=1`, non-causal or explicit `causal_offset` |
| `decode_splitk_fp32_d128_w4_exp` | `fp32` / `float32` | `128` | `True` | `True` | RTX 2050 (`sm_86`, 16 SMs), `Sq=1`, **`B*H >= 2`**, non-causal or explicit `causal_offset` (`bh=1` excluded: `0.941763×` vs FP32 cuBLAS, `CI [+4.300797, +4.941604] µs`) |
| `decode_splitk_fp16_in16_d32_w4_exp` | `fp16` / `float16` | `32` | `False` | `False` | **Keep experimental** (`ho_3x4x1x1531_d32_nc`: `0.907000×` vs FP16 cuBLAS, `CI [+3.174400, +3.683999] µs`) |
| `decode_splitk_fp16_in16_d64_w4_exp` | `fp16` / `float16` | `64` | `True` | `True` | RTX 2050 (`sm_86`, 16 SMs), `Sq=1`, **`B*H >= 2`**, non-causal or explicit `causal_offset` |
| `decode_splitk_fp16_in16_d128_w4_exp` | `fp16` / `float16` | `128` | `True` | `True` | RTX 2050 (`sm_86`, 16 SMs), `Sq=1`, **`B*H >= 2`**, non-causal or explicit `causal_offset` |

Explicitly retained on existing Stage 1F/1G/1H paths:
- `TF32` and `FP16-in32` (never silently switched)
- `Sq != 1`
- `causal=True` with omitted `causal_offset=None` (preserves legacy local-index `k_idx <= 0` semantics)
- `fp16_in16` with `B*H == 1`
- `fp16_in16` with `d == 32`
- Any device failing exact RTX 2050 profile check (`device_name == "NVIDIA GeForce RTX 2050"`, `sm_86`, `16` SMs, exact SMEM/register/reservation limits — unnamed or larger `sm_86` SKUs like RTX 3060/3090/A10 return `False`)
- `fp32_simt_d128_br64_bc64_w8_ovl_dynsmem_exp` (dynamic-SMEM experiment remains disabled)

---

## 3. Non-Activating Safeguards Implemented Now (for Verification)

Added without altering any lifecycle flag or runtime routing in [attention_registry.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/src/deepcore/backends/attention_registry.py):
- `DeviceProfile.device_name: str | None = None` (populated in `DeviceProfile.from_cupy_device()`).
- `VALIDATED_RTX2050_DECODE_DEVICE_NAME = "NVIDIA GeForce RTX 2050"`.
- `DecodePromotionRule` & `PROMOTION_CANDIDATE_DECODE_RULES` (5 candidate configs; `decode_splitk_fp16_in16_d32_w4_exp` intentionally omitted).
- `is_validated_rtx2050_decode_profile(device)` (all 9 hardware identity fields must match).
- `is_decode_splitk_promotion_eligible(graph, node, device_profile=...) -> tuple[bool, str]` (read-only gate covering op type, exact device profile, `Sq==1`, `d ∈ {32,64,128}`, strict `(precision, io_dtype)`, explicit `causal_offset` when causal, candidate allowlist, `min_bh`, FP32 accum/workspace invariant, CC, and static SMEM).

Unit & CUDA tests added in [test_decode_splitk.py](file:///c:/Users/visab/OneDrive/Documents/GitHub/DeepCore/tests/test_decode_splitk.py) verify every rule, exclusion, architecture rejection, live `DeviceProfile.device_name`, and FP32 accumulation/workspace invariant.

---

## 4. Applied Promotion Change & Verification

Applied exactly as reviewed with `min_bh=2` enforced directly in `PROMOTION_CANDIDATE_DECODE_RULES["decode_splitk_fp32_d128_w4_exp"]` (and `is_decode_splitk_promotion_eligible(...)` now also checks `cfg.production_enabled and cfg.holdout_validated`):

- `src/deepcore/backends/attention_registry.py`: lifecycle guard in `DecodeSplitKConfig.__post_init__`, flipped 5 approved configs to `holdout_validated=True, production_enabled=True`, kept `decode_splitk_fp16_in16_d32_w4_exp` at `False, False`, enforced `min_bh=2` on `decode_splitk_fp32_d128_w4_exp`.
- `src/deepcore/backends/cuda.py` & `src/deepcore/cpp_runner.py`: wired `is_decode_splitk_promotion_eligible(...)` into default routing while preserving `enable_experimental_decode_splitk=True` opt-in experimental routing and leaving `dispatch_attention()` untouched.
- `tests/test_decode_splitk.py`: updated registry/routing/exclusion/parity tests covering the exact 5-promoted / 1-experimental state and `min_bh=2` exclusion for `fp32 d=128`.
- Verification: `uv run --no-sync python scripts/check.py --cuda` exited `0` (`ruff`/`ty` clean, `189` tests passed, `93.31%` coverage, `76` CUDA tests passed, demos `max_abs_error=0`). All 12/12 Python/C++20 routing parity checks, 6/6 Stage 1F/1G hashes, Stage 1G GEMM AST, frozen policy SHA-256, and all 4 Stage 1I-4 JSON artifacts verified exact match.

---

## 5. Separate Follow-Up Work (Not Mixed Into Promotion)

1. **Issue A (`bh=1` long-context `d=128`):** Evaluate `max_splits ∈ {32, 64, 128}` on a **new** tuning dataset and **fresh** holdout (do not tune against the consumed Stage 1I-4 holdout).
2. **Issue B (`fp16_in16 d=32` long-`S_k`):** Separately optimize inner-loop vectorization / multi-key-per-step loads (`64 B/warp/key` scalar loads keep `dram__throughput` at `63.49%` vs `86.72%–91.10%` on `d=64/128`).
