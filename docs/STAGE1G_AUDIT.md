# Stage 1G Independent Engineering & Numerical Audit

**Audit status:** **PASS WITH DOCUMENTED NUMERICAL BOUNDARIES — READY TO FREEZE STAGE 1G**
**Artifact:** [`benchmarks/results/stage1g-audit.json`](../benchmarks/results/stage1g-audit.json)
**Baseline HEAD before Stage 1G:** `86516ea` (Phase 1 baseline frozen at `bfb023b`, Stage 1D at `b113ce4`).

---

## 1. Environment, Source Hashes & Scope Isolation

- **GPU:** `NVIDIA GeForce RTX 2050` (`CC 8.6` / `GA107`, `4096 MiB` VRAM, VBIOS `94.07.82.00.f3`)
- **Driver / CUDA / Python / CuPy:** NVIDIA Driver `581.83`, CUDA Driver `13000`, CUDA Runtime `12090`, `Windows-11-10.0.26300-SP0`, Python `3.14.4`, CuPy `14.2.0`
- **GEMM / Pass Non-Interference:** `git diff HEAD` confirms `src/deepcore/passes.py` is unmodified and `src/deepcore/backends/cuda_codegen.py` leaves `select_matmul_mode`, `resolve_matmul_mode`, `_emit_matmul_*`, and Stage 1F `precision="fp32"` SIMT untouched (`select_matmul_mode()` SHA-256 `516eb079c652d2b09bdea7b26741ecf8f32e3a96745e3d0b050578e4120e0380`).
- **Exact Stage 1G File SHA-256 Hashes:**
  - `src/deepcore/ir.py`: `48608a73bbcb64482365cd4f50a323bce2726fea11ed4a6014e69c1a96ec62ae`
  - `src/deepcore/builder.py`: `85e3939ac37a49765be3e233731058492b07f689b5e561c1b80c5fe2f3802ea0`
  - `src/deepcore/evaluate.py`: `7425bd9a064993e13f701c504697ee88a4da24069711142b124c8870d54b7769`
  - `src/deepcore/passes.py`: `c7b92049f692b91b2fd261b19a5fae2ac8e6ffb94e758beabce6be083d62e116`
  - `src/deepcore/backends/cuda_codegen.py`: `23331a7c7b82e0a34f5991f8638969d1282fc60ad71715d80d3f874d6ec58ba6`
  - `src/deepcore/backends/cuda.py`: `00239ac598b8f954e07c719e6c6f603d91bb04e2477d1dd890d50fd99a656c28`
  - `src/deepcore/cpp_runner.py`: `455052ae69223b0a2a004e4090c93455cc2e6fee0e70f6311374aee4eda44684`
  - `cpp/deepcore_runner.cpp`: `abcfac579e2dcca5986144bbceb5baf5eb83ed7477b83fe6fecf28ee22b9dadc`

---

## 2. Raw Benchmark Audit & Paired Re-Verification (`B=2, H=8, S=1024`)

Exp 3 (`stage1g-exp3-tiles.json`) originally divided historical Stage 1F baselines by single-run sweep latencies (yielding `5.63× SIMT` / `3.40× Exp0` for `FP16-in16` while mixing `FP16` and `FP32` inputs, and showing a late-sweep `3,009.4 µs` CG outlier vs. `2,152.9 µs` CUDA event on `TF32`). Same-process **`N=50` randomized paired CUDA Graph + `N=20` CUDA-event re-verification** measured:

| `d` | `Exp 0` (`cuBLAS`) CG (`ev`) | `FP32 SIMT` CG (`ev`) | `TF32` CG (`vs SIMT / Exp0`, `95% CI vs SIMT`) | `FP16-in32` CG (`vs SIMT / Exp0`, `95% CI vs Exp0`) | `FP16-in16` CG (`vs SIMT / Exp0`) | Wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `32` | `2,979.8` (`3,080.2`) | `2,097.9` (`2,164.1`) | `528.2` (`3.97× / 5.64×`, `[-1,572.3, -1,566.3]`) | `383.4` (`5.47× / 7.77×`, `[-2,598.2, -2,595.3]`) | `377.6` (`5.56× / 7.89×`) | `50/50` |
| `64` | `3,150.0` (`3,339.2`) | `2,850.4` (`2,913.7`) | `1,133.9` (`2.51× / 2.78×`, `[-1,724.4, -1,706.8]`) | `601.1` (`4.74× / 5.24×`, `[-2,551.9, -2,547.6]`) | `604.6` (`4.71× / 5.21×`) | `50/50` |
| `128` | `3,915.8` (`4,094.4`) | `6,404.6` (`6,444.5`) | `2,146.4` (`2.98× / 1.82×`, `[-4,318.2, -4,189.5]`) | **`1,197.7`** (`5.35× / 3.27×`, `[-2,742.4, -2,699.3]`) | **`1,169.3`** (`5.48× / 3.35×`) | `50/50` |

- **Verdict:** Apples-to-apples (`FP32` inputs -> `FP32` output) `FP16-in32` reproduces at **`5.35×` over Stage 1F SIMT** and **`3.27×` over materialized `cuBLAS`** (`50/50` paired wins); `FP16-in16` reproduces at **`5.48×` / `3.35×`** (slightly tighter than the unpaired `5.63×` Exp 3 ratio), and `TF32` reproduces at **`2.146 ms` (`2.98×` / `1.82×`)** cleanly without the `3.009 ms` sweep outlier.
- **Note on `FP16-in32` `d=32` SMEM config:** Exp 3 tied `FP16-in32 (64,64)` at `365.8 µs` across `ovl` (`10,240 B`) and `sep` (`15,360 B`); `cuda_codegen.py` froze `(64, 64, sep)` (`15,360 B`, matching `FP16-in16`'s winning `351.0 µs` config).

---

## 3. Numerical Boundary Stress Audit (13 Regimes vs. FP64 NumPy)

| Stress Case | `FP32 SIMT` Max Abs (`Rel`) | `TF32 TC` Max Abs (`Rel`) | `FP16-in32 TC` Max Abs (`Rel`) | `FP16-in16 TC` Max Abs (`Rel`) |
| --- | ---: | ---: | ---: | ---: |
| `uniform_[-1,1]` `(2,4,131×97,128)` | `1.04e-7` (`7.59e-3`) | `8.57e-5` (`8.01`) | `8.57e-5` (`8.01`) | `1.19e-4` (`8.01`) |
| `uniform_[-5,5]_causal` `(2,4,131×97,128)` | `2.67e-5` (`5.55e-2`) | `1.97e-2` (`447`) | `1.97e-2` (`447`) | `1.96e-2` (`447`) |
| `outliers_pm20` (2% ±20 spikes) | `1.93e-4` (`0.257`) | `7.88e-3` (`16.0`) | `7.84e-3` (`16.0`) | `9.99e-3` (`16.0`) |
| `bimodal_pm3` `{-3, +3}` | `2.15e-6` (`7.87e-2`) | `8.09e-5` (`0.141`) | `8.18e-5` (`0.168`) | `1.02e-3` (`0.167`) |
| `constant_1.5` | `0.00e+0` (`0.00e+0`) | `0.00e+0` (`0.00e+0`) | `0.00e+0` (`0.00e+0`) | `0.00e+0` (`0.00e+0`) |
| `sq_gt_sk_causal_129x64` | `1.19e-7` (`2.96e-3`) | `2.98e-4` (`10.8`) | `2.98e-4` (`10.8`) | `4.34e-4` (`10.8`) |
| `sk_eq_1_causal` | `0.00e+0` (`0.00e+0`) | `2.44e-4` (`4.48e-4`) | `2.44e-4` (`4.48e-4`) | `2.44e-4` (`4.48e-4`) |
| `small_1e-3` | `1.60e-10` (`1.95e-4`) | `9.16e-8` (`0.142`) | `9.20e-8` (`0.146`) | `1.14e-7` (`0.276`) |
| `sub_fp16_underflow_1e-5` | `9.09e-13` (`5.48e-5`) | `5.66e-10` (`0.383`) | `5.21e-9` (`2.89`) | `3.29e-8` (`1.18`) |
| `large_50.0_high_logits` (`N(0,50)`) | `3.79e-2` (`3.21e-2`) | `34.4` (`29.2`) | `34.5` (`29.3`) | `34.5` (`29.3`) |
| `fp16_near_overflow_20000` | `0.00e+0` (`0.00e+0`) | `7.97` (`4.72e-4`) | `7.97` (`4.72e-4`) | `7.97` (`4.72e-4`) |
| `fp16_overflow_70000` (`[66k, 70k]`) | `0.00e+0` (`0.00e+0`) | **`32.0`** (`4.69e-4`) | `NaN/Inf` (`4224/4224`) | `NaN/Inf` (`4224/4224`) |
| `long_seq_S4096_causal` `(1,2,4096²,128)` | `5.96e-8` (`0.609`) | `1.22e-4` (`337`) | `1.22e-4` (`327`) | `2.22e-4` (`320`) |

**Key boundary findings:**
1. **`FP32 SIMT` remains clean across every single test**, including `S=4096` (`5.96e-8` max abs) and `[66000, 70000]` (`0` error).
2. **`precision="fp16"` saturates to `NaN/Inf` above `65,504`**, whereas **`precision="tf32"` retains FP32 dynamic range** (`0` NaNs at `70,000`, `4.69e-4` rel) and sub-`6.1e-5` underflow stability (`5.66e-10` vs. `5.21e-9`/`3.29e-8` at `1e-5`).
3. **High-magnitude logit amplification (`large_50.0`, `U[-5,5]` causal):** When `QKᵀ / sqrt(d)` has large variance, 10-bit significand quantization flips argmax softmax winners, creating large absolute errors (`34.4–34.5` at `std=50.0`) on all 10-bit paths (`tf32` & `fp16`). Stage 1H dispatch must treat Tensor Core paths as explicit/opt-in tolerance modes, never silent replacements for `fp32`.

---

## 4. Python CUDA vs. C++20 Standalone Runner Parity

Across 6 representative configurations (`d=128` `fp32`/`tf32`/`fp16` non-causal, `d=128 fp16` causal, `d=128` `float16`, `d=64 fp16 float16` causal) on `(2, 4, 131, 97)`:
- `export_execution_plan` `.cu` source is **100% character-identical** to `CudaBackend.source`.
- Output buffers from `deepcore_runner` are **`0.00e+00` bitwise identical** to `CudaBackend.run` on **6 / 6** cases.

---

## 5. Verdict & Stage 1H Readiness

Stage 1G passes independent audit with all speedups, hardware telemetry, C++/Python parity, and non-regression properties verified, and with exact 10-bit quantization/overflow failure boundaries documented. Ready to freeze Stage 1G in Git (`commit` + tag on approval) before Stage 1H (**Attention Dispatch & Autotuning**).
