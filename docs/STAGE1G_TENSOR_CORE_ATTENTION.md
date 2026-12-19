# Stage 1G — Tensor Core Attention Optimization (`d = 128` & Non-Causal Recovery)

**Target device & environment:** NVIDIA GeForce RTX 2050 Laptop GPU (`GA107`, Compute Capability `8.6`, 16 SMs, `49,152 B` default static SMEM/block, `101,376 B` opt-in SMEM/block, `102,400 B` SMEM/SM, 4 GB VRAM), Windows 11, CUDA Driver / NVRTC (`--std=c++11`, `compute_80` for `mma.sync` in standalone C++20), Nsight Compute `2026.4.1.0`.

> **Numerical baseline guarantee:** Stage 1F's FP32 SIMT fused attention (`precision="fp32"`, default for `DType.FLOAT32`) is **preserved verbatim as the correctness and performance baseline**. Tensor Core paths (`precision="tf32"`, `precision="fp16"`, and native `DType.FLOAT16` inputs/outputs) are explicit opt-ins because quantizing `Q`, `K`, `V`, and online-softmax `P` to 10-bit mantissas changes numerical behavior relative to FP32 SIMT (`~2e-5–4.6e-4` vs. `~1e-7` max error against FP64 NumPy).

---

## 1. Experiment 0 — Diagnosing Why Stage 1F Lost at `d = 128`

Source artifact: [`benchmarks/results/stage1g-exp0-bottleneck.json`](../benchmarks/results/stage1g-exp0-bottleneck.json).

- **Tile quantization is NOT the primary bottleneck:** Across `(2, 8, S, 128)` (`Br = 32`), `S = 257` (`4.50` waves on 16 SMs @ 2 blocks/SM) runs at `492.4 µs` vs. `364.2 µs` materialized `cuBLAS` (`1.35×` slower), whereas aligned `S = 256` (`4.00` waves) runs at `419.6 µs` vs. `286.5 µs` (`1.46×` slower) and `S = 512` (`8.00` waves) runs at `1,637.0 µs` vs. `989.0 µs` (`1.66×` slower).
- **Occupancy is NOT the primary bottleneck vs. `cuBLAS`:** In P0 Nsight Compute (`(2, 8, 1024, 128)`), Stage 1F `deepcore_attn` achieves `33.3%` occupancy (`max = 33.3%`, `launch__occupancy_limit_registers = 3`, `launch__occupancy_limit_shared_mem = 2`), matching materialized `cuBLAS` SGEMMs (`33.0%` / `31.7%`).
- **Dominant bottleneck — SIMT `LDS`/`FFMA` instruction throughput & short-scoreboard stalls:** Static `48 KB` shared memory forced Stage 1F `d = 128` down to `(Br=32, Bc=32, ovl)` (`96.58M` shared-memory wavefronts, `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio = 2.51`, `mio_throttle = 1.19`, `sm__inst_executed.avg.per_cycle_active = 1.86`, `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active = 25.8%`, `sm__pipe_tensor_cycles_active = 0.0%`), totaling `11.584M` GPC elapsed cycles (`6.282 ms`) vs. `Exp 0` materialized `cuBLAS` total kernel duration (`3.513 ms` = `1.247 + 1.296 + 1.026 ms`).

---

## 2. Experiment 1 — Opt-In Dynamic Shared Memory Limits on GA107

Source artifact: [`benchmarks/results/stage1g-exp1-dyn-smem.json`](../benchmarks/results/stage1g-exp1-dyn-smem.json).

Using `extern __shared__` with `fn.max_dynamic_shared_size_bytes` verified GA107's actual opt-in limit at **`100,352 B` dynamic + `1,024 B` driver reserved = `101,376 B` total** (`sharedMemPerBlockOptin`). Expanding SIMT `d = 128` from static `(32, 32, ovl)` (`33.8 KB`) to `(64, 64, ovl)` (`67,584 B` dynamic, `128` regs/thread, `0 B` spills) improved SIMT latency from `6,249.7 µs` to `5,415.7 µs` (`1.15×` at `S = 1024`; `1,371.2 µs` vs. `1,664.6 µs` at `S = 512`, `1.21×`), while `(64, 64, sep)` (`100,352 B`) regressed to `6,342.2 µs`. Even `(64, 64, ovl)` remained **`0.72×–0.73×` slower than materialized `cuBLAS`** because 1-block/SM SIMT (`16.7%` occupancy, `28.0%` FMA pipe) cannot match Tensor Core / register-blocked cuBLAS math throughput.

---

## 3. Experiment 2 — Numerical Error & Feasibility (`SIMT` vs. `TF32 mma` vs. `FP16 mma`)

Source artifact: [`benchmarks/results/stage1g-exp2-tensor.json`](../benchmarks/results/stage1g-exp2-tensor.json).

Differential comparison against the independent FP64 NumPy reference (`N(0, 0.5)` normal `Q, K, V`):

| Shape (`B=2`, `d`) | `FP32 SIMT` Max Abs (`Mean`) | `TF32 mma` (`m16n8k8`) Max Abs (`Mean`) | `FP16->FP32 mma` (`m16n8k16`) Max Abs (`Mean`) |
| --- | ---: | ---: | ---: |
| `(2,4, 131×97, d=32)` | `7.45e-08` (`6.98e-09`) | `8.10e-05` (`1.29e-05`) | `8.10e-05` (`1.30e-05`) |
| `(2,8, 512², d=64)` | `8.94e-08` (`6.62e-09`) | `3.24e-05` (`5.44e-06`) | `3.19e-05` (`5.45e-06`) |
| `(2,8, 1024², d=128)` | `1.12e-07` (`6.60e-09`) | `2.59e-05` (`3.88e-06`) | `2.58e-05` (`3.88e-06`) |

*Note on quantization & range boundaries:* Because TF32 and IEEE FP16 both carry a 10-bit significand, pre-MMA quantization dominates error over 32-bit FMA rounding (`~2.5e-5–8.1e-5` at `std=0.5`, rising to `~4.9e-4` at `std=1.0` or short-prefix causal `751×751`: `4.6e-4`). Stress testing ([`stage1g-audit.json`](../benchmarks/results/stage1g-audit.json)) additionally shows high-variance logits (`std=50.0`) can amplify 10-bit score rounding in softmax (`34.4–34.5` max abs vs. `0.0379` SIMT), and magnitudes `> 65,504` saturate FP16 to `NaN/Inf` while `TF32` stays finite (`4.69e-4` rel) — empirically confirming why `FP32 SIMT` must remain default.

---

## 4. Experiment 3 — Controlled `(Br, Bc, Separate/Overlaid)` Tile Sweep & Resource Insight

Source artifact: [`benchmarks/results/stage1g-exp3-tiles.json`](../benchmarks/results/stage1g-exp3-tiles.json).

Sweeping `(Br ∈ {16,32,64}, Bc ∈ {16,32,64}, separate_kv ∈ {False,True})` up to `100,352 B` on `B=2, H=8, S ∈ {512, 1024}` established why smaller `Bc = 16` wins at `d = 128`:

| `d`, `S` | Path | Frozen Config `(Br, Bc, SMEM)` | Regs / SMEM / Occ | CG Med (`µs`) | Speedup vs. `Exp 0` (`cuBLAS`) | Speedup vs. `Stage 1F SIMT` |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `32, 1024` | `tf32` | `(64, 64, ovl)` | `87` regs / `18,432 B` / `41.7%` | `502.5` | `6.05×` | `4.19×` |
| `32, 1024` | `fp16_in32` | `(64, 64, ovl/sep)` *(tied)* | `96` regs / `10,240–15,360 B` / `41.7%` | `365.8` | `8.31×` | `5.76×` |
| `32, 1024` | `fp16_in16` | `(64, 64, sep)` | `94` regs / `15,360 B` / `41.7%` | `351.0` | `8.66×` | `6.00×` |
| `64, 1024` | `tf32` | `(64, 16, ovl)` | `103` regs / `21,760 B` / `33.3%` | `1,069.6` | `2.99×` | `2.71×` |
| `64, 1024` | `fp16_in32` | `(64, 64, ovl)` | `128` regs / `18,432 B` / `33.3%` | `562.8` | `5.67×` | `5.15×` |
| `64, 1024` | `fp16_in16` | `(64, 64, ovl)` | `128` regs / `18,432 B` / `33.3%` | `578.0` | `5.52×` | `5.01×` |
| `128, 512` | `tf32` | `(64, 16, ovl)` | `132` regs / `42,240 B` / `16.7%` | `558.1` | `1.78×` | `3.02×` |
| `128, 512` | `fp16_in32` | `(64, 16, ovl)` | `128` regs / `21,760 B` / `33.3%` | `347.3` | `2.86×` | `4.86×` |
| `128, 512` | `fp16_in16` | `(64, 16, ovl)` | `128` regs / `21,760 B` / `33.3%` | `317.7` | `3.13×` | `5.31×` |
| `128, 1024` | `tf32` | `(64, 16, ovl)` | `132` regs / `42,240 B` / `16.7%` | `3,009.4` *(ev `2,152.9`; paired `2,146.4`)* | `1.32×` *(paired `1.82×`)* | `2.18×` *(paired `2.98×`)* |
| `128, 1024` | `fp16_in32` | `(64, 16, ovl)` | `128` regs / `21,760 B` / `33.3%` | `1,227.8` *(paired `1,197.7`)* | `3.23×` *(paired `3.27×`)* | `5.35×` *(paired `5.35×`)* |
| `128, 1024` | `fp16_in16` | `(64, 16, ovl)` | `128` regs / `21,760 B` / `33.3%` | `1,166.3` *(paired `1,169.3`)* | `3.40×` *(paired `3.35×`)* | `5.63×` *(paired `5.48×`)* |

- *Methodology distinction:* Exp 3 compared individual sweep trials against stored Stage 1F `Exp 0` / `SIMT` medians (where `TF32 d=128 S=1024` saw late-sweep clock/thermal drift to `3,009.4 µs`, and `5.63×` compares `FP16` global inputs to `FP32` inputs). Same-process `N=50` randomized paired re-verification ([`stage1g-audit.json`](../benchmarks/results/stage1g-audit.json)) measured `FP16-in32` at **`5.35×` vs. `SIMT` (`3.27×` vs. `Exp 0`, `50/50` wins)**, `FP16-in16` at **`5.48×` vs. `SIMT` (`3.35×` vs. `Exp 0`)**, and `TF32` at **`2.98×` vs. `SIMT` (`1.82×` vs. `Exp 0`)**.

- **Why `(64, 16, ovl)` outperformed `(64, 64)` at `d = 128`:** At `d = 128`, `FP16 (64, 64, ovl)` allocated `168` registers/thread and `34,816 B` SMEM (`16.67%` max occupancy, `1,452.9 µs`). Shrinking `Bc` from `64` to `16` dropped registers to **`128`/thread (`0` spills)** and SMEM to **`21,760 B`**, doubling GA107 occupancy to **`33.33%`** (`4` blocks of 4 warps per SM) and speeding up `1024²` to **`1,166.3 µs`**.
- **Bonus portability property:** Every frozen Tensor Core config fits inside `<= 42,240 B` static `__shared__` (`< 48 KB`), eliminating opt-in dynamic SMEM launch boilerplate in both Python CUDA and C++20 `deepcore_runner`.
- **Zero-shuffle `P × V` in `FP16 m16n8k16`:** Output accumulator coordinates `(nt = 2·k16, 2·k16 + 1)` of `S = QKᵀ` map directly onto `A` fragment registers `(a0..a3)` of `mma.sync.aligned.m16n8k16` (`0` `__shfl_sync` instructions vs. 8 shuffles/tile in `TF32 m16n8k8`).

---

## 5. P0 Nsight Compute Hardware Verification (`B=2, H=8, S=1024, d=128`)

Source artifact: [`benchmarks/results/stage1g-ncu.json`](../benchmarks/results/stage1g-ncu.json). Protocol: `application` replay (`strict`), `--cache-control none`, `--clock-control none`, 20-iter pre-warmup.

| Kernel | `gpc__cycles_elapsed.avg` (`MHz`) | `gpu__time_duration.sum` | `sm__warps_active.avg.pct_of_peak_sustained_active` | `sm__pipe_tensor_op_hmma_cycles_active` / `fma` | `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum` (`bank_conflicts`) | `dram__bytes_read.sum` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Stage 1F FP32 SIMT` | `11.584M` (`1844`) | `6.282 ms` | `33.3%` | `0.0%` / `25.8%` | `96.58M` (`501.6K`) | `25.26 MB` |
| `Exp 1 DynSMEM SIMT (64,64,ovl)` | `9.962M` (`1839`) | `5.416 ms` | `16.7%` | `0.0%` / `28.0%` | `57.91M` (`199.1K`) | `25.41 MB` |
| `TF32 MMA (64,16,ovl)` | `3.784M` (`1847`) | `2.049 ms` | `16.6%` | `27.7%` / `12.0%` | `21.09M` (`4,223.3K`) | `25.64 MB` |
| `FP16-in32 MMA (64,16,ovl)` | **`2.100M`** (`1845`) | **`1.138 ms`** | `31.3%` | `25.0%` / `19.8%` | **`10.71M`** (`180.3K`) | `26.46 MB` |
| `FP16-in16 MMA (64,16,ovl)` | **`2.048M`** (`1846`) | **`1.109 ms`** | `31.1%` | `25.6%` / `18.0%` | `12.77M` (`81.2K`) | **`13.02 MB`** |

- All 9 profiled `d = 128` and `d = 64` kernels recorded **`0` local memory loads and `0` stores** (`smsp__sass_inst_executed_op_local_ld/st.sum = 0`).
- Compared to Stage 1F `FP32 SIMT` at `d = 128`, `FP16-in32 MMA` cuts shared-memory wavefronts **`9.0×`** (`96.58M -> 10.71M`), shifts stalls from SIMT short-scoreboard (`2.51 -> 0.49`) to balanced HMMA/FMA math-pipe pressure (`1.17`), and lowers GPC cycles **`5.52×`** (`11.584M -> 2.100M`). `FP16-in16 MMA` additionally halves global DRAM reads (`26.46 MB -> 13.02 MB`).
- Note on `d = 64`: `[8] FP16-in16 (64,64,ovl)` ran at a transient `975 MHz` GPC clock (`0.998 ms`, `0.973M` cycles), essentially identical in elapsed cycles to `[7] FP16-in32 (64,64,ovl)` at `1841 MHz` (`0.524 ms`, `0.966M` cycles).

---

## 6. Experiment 4 — Independent Disjoint Holdout & Non-Regression Check

Source artifact: [`benchmarks/results/stage1g-holdout.json`](../benchmarks/results/stage1g-holdout.json). Executed via integrated `deepcore.compile_graph(..., backend="cuda")` with `25` randomized paired CUDA Graph trials per shape + separate CUDA-event runs; verified zero overlap with `exp2`, `exp3`, and `stage1f-holdout`.

| Unseen Shape (`B,H,Sq×Sk,d,causal`) | `Exp 0` (`cuBLAS`) CG (`µs`) | `FP32 SIMT` CG (`µs`) | `TF32` CG (`µs`) (`vs Exp0 / SIMT`) | `FP16-in32` CG (`µs`) (`vs Exp0 / SIMT`, 95% CI vs `Exp 0`) | `FP16-in16` CG (`µs`) (`vs Exp0`) | `S+P` Saved (`Planned`) | Max Abs Err (`SIMT / TF32 / FP16-32`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `(1,7,313×313,d=32,F)` | `180.5` | `122.7` | `40.6` (`4.45× / 3.03×`) | `33.0` (`5.48× / 3.72×`, `[-149.4, -146.5]`) | `32.5` (`5.55×`) | `5.49 -> 0.28 MB` | `8.9e-8 / 4.1e-5 / 4.0e-5` |
| `(2,6,421×509,d=64,F)` | `544.8` | `527.9` | `257.6` (`2.11× / 2.05×`) | `139.1` (`3.92× / 3.80×`, `[-408.7, -404.6]`) | `136.3` (`4.00×`) | `20.57 -> 1.29 MB` | `9.7e-8 / 3.0e-5 / 3.1e-5` |
| `(1,9,683×683,d=64,F)` | `900.3` | `839.5` | `353.0` (`2.55× / 2.38×`) | `197.6` (`4.56× / 4.25×`, `[-705.1, -700.8]`) | `191.5` (`4.70×`) | `33.59 -> 1.57 MB` | `9.3e-8 / 3.0e-5 / 2.8e-5` |
| `(2,5,389×389,d=128,F)` | `445.3` | `716.0` | `310.2` (`1.44× / 2.31×`) | `197.6` (`2.25× / 3.62×`, `[-248.4, -246.9]`) | `181.1` (`2.46×`) | `12.11 -> 1.99 MB` | `9.7e-8 / 3.8e-5 / 3.8e-5` |
| `(1,11,577×433,d=128,F)` | `708.9` | `1,145.5` | `473.0` (`1.50× / 2.42×`) | `281.8` (`2.52× / 4.07×`, `[-441.4, -425.1]`) | `253.5` (`2.80×`) | `21.99 -> 3.25 MB` | `1.0e-7 / 4.2e-5 / 4.2e-5` |
| `(2,6,887×887,d=128,F)` | `2,247.3` | `3,835.9` | `1,370.9` (`1.64× / 2.80×`) | `728.9` (`3.08× / 5.26×`, `[-1756.0, -1501.8]`) | `710.5` (`3.16×`) | `75.53 -> 5.45 MB` | `1.0e-7 / 2.7e-5 / 2.8e-5` |
| `(1,8,1289×1289,d=128,F)` | `3,290.5` | `5,570.3` | `1,940.9` (`1.70× / 2.87×`) | `1,009.9` (`3.26× / 5.52×`, `[-2497.9, -2260.5]`) | `1,011.3` (`3.25×`) | `106.34 -> 5.28 MB` | `9.3e-8 / 2.1e-5 / 2.1e-5` |
| `(2,6,751×751,d=128,T)` | `1,483.8` | `1,494.0` | `599.7` (`2.47× / 2.49×`) | `374.2` (`3.97× / 3.99×`, `[-1115.8, -1107.2]`) | `349.4` (`4.25×`) | `54.14 -> 4.61 MB` | `1.3e-7 / 4.6e-4 / 4.6e-4` |

- **All `8 / 8` unseen shapes win `25 / 25` paired trials** for both `tf32` and `fp16` Tensor Core paths against both `Stage 1F FP32 SIMT` and `Exp 0` materialized `cuBLAS`.
- **Stage 1F non-regression check (`B=2, H=8` `FP32 SIMT` default):** `d=32, S=512` (`539.2` vs. `538.3 µs`, `0.998×`), `d=32, S=1024` (`2,096.5` vs. `2,105.2 µs`, `1.004×`), `d=64, S=512` (`714.5` vs. `731.1 µs`, `1.023×`), `d=64, S=1024` (`2,942.2` vs. `2,898.6 µs`, `0.985×`). Code generation for default `precision="fp32"` is bit-identical to Stage 1F.
- **API & runtime integration:** Supported via `GraphBuilder.attention(..., precision="fp32"|"tf32"|"fp16")` and native `DType.FLOAT16` inputs/outputs in IR validation, CUDA NVRTC backend (guarded by Compute Capability `>= 8.0`), and standalone C++20 `deepcore_runner` (`--gpu-architecture=compute_80` when emitting `mma.sync`).

---

## 7. Scope & Limitations

- Results apply to the tested `RTX 2050 Laptop GPU` (`sm_86`, 4 GB VRAM) and cannot be generalized automatically to datacenter GPUs or arbitrary batch/sequence combinations without measurement.
- Pre-Ampere GPUs (`cc < 8.0`) do not support `mma.sync.aligned.m16n8k8` (`TF32`) or `m16n8k16` (`FP16`) in `deepcore_runner`/`CudaBackend` and cleanly raise an explicit capability error while keeping `precision="fp32"` SIMT functional.
- Only contiguous rank-4 `(B, H, S, d)` tensors with `d ∈ {32, 64, 128}` and forward inference are supported (no dropout, backward pass, arbitrary attention bias masks, or GQA/MQA head broadcasting yet).
