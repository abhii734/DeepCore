# DeepCore Stage 1D GEMM Optimization & Validation Report

**Branch:** `stage-1d-gemm-opt` (branched from frozen Phase 1 baseline commit `bfb023b`)  
**Frozen Phase 1 Code Commit:** `228043777dfa80b7fcf42ea29e84a15a673d55ab54cd191bb0460dc9c312ee66`  
**Target Kernel:** `_emit_matmul_tiled_reg_kernel` (`matmul_mode="tiled_reg"`, FP32 path in [`src/deepcore/backends/cuda_codegen.py`](../src/deepcore/backends/cuda_codegen.py))  
**Hardware / Runtime:** `NVIDIA GeForce RTX 2050` (CC `8.6`, `16` SMs), Driver `581.83` (`CUDA Driver API 13000`, `CUDA Runtime 12090` / `12.9`), `Python 3.14.4`, `CuPy 14.2.0`, `NumPy 2.5.5`, `Windows 11`.

---

## 1. Profile-Guided Hypothesis (Pre-Optimization Diagnosis)

Nsight Compute (`ncu --set full`) on the frozen Phase 1 `tiled_reg` baseline (`512×512×512` and `1024×1024×1024` FP32) showed that global-memory and synchronization stalls dominated kernel runtime:

- **`long_scoreboard` was the #1 warp stall reason:** `2,529` warp stall samples (`2.68` warps stalled/issue) at `512³`, growing to **`22,542` samples (`3.88` warps stalled/issue — `15.2×` higher than `cuBLAS`)** at `1024³`.
- In frozen SASS, `LDG.E.128` for tile `t` was immediately consumed by shared stores (`STS` + `STS.128`), concentrating **`6,490` stall samples** (`4,035` on `STS.128`, `2,455` on `STS` at `1024³`) before the first `__syncthreads()`, followed by a second `__syncthreads()` after the `16` unrolled `KK` multiply-accumulate steps (`8,391` barrier stall samples at `1024³`).

**Single Optimization Hypothesis (Stage 1D):**  
Convert the FP32 `tiled_reg` `K`-loop to a **2-stage software-pipelined shared-memory double buffer** (`tile_a[2][16][68]`, `tile_b[2][16][68]`):
1. Prologue loads `t = 0` into buffer `0` and executes `__syncthreads()`.
2. Each iteration `t` issues global `LDG.E.128` (or boundary-guarded scalar loads) for `t + 1` into registers **before** computing the `256` `FFMA` operations on `read_buf = t & 1`.
3. Only after the `256` `FFMA`s finish does the thread store prefetched registers unconditionally via `STS.128` / `STS` into `write_buf = read_buf ^ 1` and issue **one** `__syncthreads()`, saving a barrier on every tile and hiding global memory latency behind arithmetic.

The existing `naive`, `16×16` `tiled`, `cublas`, and frozen `select_matmul_mode` dispatcher rules remain unchanged.

---

## 2. Before / After Nsight Compute Metrics (`512×512×512` & `1024×1024×1024` FP32)

| Metric | Frozen `512³` | Stage 1D `512³` | `cuBLAS 512³` (`64×64_nn`) | Frozen `1024³` | Stage 1D `1024³` | `cuBLAS 1024³` (`128×64_nn`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Duration (`µs`) | `108.93` | **`100.90`** (`-7.4%`) | `96.77` | `809.82` | **`759.81`** (`-6.2%`) | `589.60` |
| SM Compute Throughput (`%`) | `53.51` | **`61.58`** | `58.59` | `56.45` | **`64.47`** | `72.42` |
| Memory Throughput (`%`) | `77.09` | `82.69` | `53.22` | `81.71` | `86.72` | `57.64` |
| FMA Pipe Active (`%`) | `42.88` | **`47.41`** | `48.24` | `44.90` | **`49.38`** | `61.69` |
| LSU Pipe Active (`%`) | `52.09` | `56.21` | `53.63` | `54.42` | `58.35` | `57.34` |
| DRAM Bytes Read (`MB`) | `3.01` | `3.77` | `3.51` | `62.25` | `66.89` | **`27.75`** |
| L2 Sector Hit Rate (`%`) | `81.05` | `77.30` | `83.70` | `53.50` | `51.22` | **`84.69`** |
| Registers / Thread | `55` | `71` | `126` | `55` | `71` | `122` |
| Static Shared Mem / Block | `8.70 KB` (`9.73` w/ drv) | `17.41 KB` (`18.43` w/ drv) | `8.45 KB` | `8.70 KB` | `17.41 KB` | `12.54 KB` |
| Achieved Occupancy (`%`) | `52.65` | `41.21` | `25.40` | `61.89` | `47.98` | `31.17` |
| Shared Wavefronts | `1,710,548` | `1,710,453` | `737,286` | `13,677,074` | `13,668,278` | **`5,278,460`** |
| `long_scoreboard` (warps/issue) | `2.676` (`2,529` samp) | **`0.227`** (`231` samp) | `0.402` (`1,146` samp) | `3.876` (`22,542` samp) | **`0.402`** (`2,910` samp) | `0.099` (`1,441` samp) |
| `mio_throttle` (warps/issue) | `2.373` (`1,600` samp) | **`1.429`** (`1,324` samp) | `0.108` (`174` samp) | `2.370` (`12,770` samp) | **`1.782`** (`13,502` samp) | `0.035` (`353` samp) |
| `short_scoreboard` (warps/issue) | `1.629` (`1,558` samp) | `1.706` (`2,164` samp) | `0.021` (`26` samp) | `1.651` (`9,308` samp) | `1.732` (`13,949` samp) | `0.013` (`136` samp) |
| `barrier` (warps/issue) | `1.316` (`1,142` samp) | **`0.893`** (`1,086` samp) | `0.163` (`304` samp) | `1.494` (`8,391` samp) | **`0.983`** (`7,557` samp) | `0.284` (`3,033` samp) |

### What Nsight Compute Explains About the Remaining Gap to `cuBLAS`

1. **`long_scoreboard` warps stalled/issue dropped by `90–92%`** (`2.676 -> 0.227` at `512³`; `3.876 -> 0.402` at `1024³`), and `barrier` stalls dropped `32–34%`, lifting SM compute utilization (`56.5% -> 64.5%`) even though higher register count (`55 -> 71`) reduced theoretical occupancy (`66.7% -> 50.0%`).
2. **Next bottleneck cleanly exposed (`4×4` register-tile MIO / shared-memory pressure + L2 reuse):** With global latency hidden, Stage 1D is bottlenecked on shared-memory / L1 issue pressure (`86.7%` memory throughput, `1.78` `mio_throttle` + `1.73` `short_scoreboard`, `13.67M` shared wavefronts vs `cuBLAS`'s `5.28M`). At `1024³`, `ampere_sgemm_128x64_nn` uses an `8×8` thread tile (`2.12M` vs `4.19M` `LDS.128`) and a `128×64` block tile that reduces global reads (`27.75 MB` vs `66.89 MB` DRAM read, `84.7%` vs `51.2%` L2 hit rate).

---

## 3. Paired CUDA Graph Replay: Frozen Stage 1C vs Stage 1D vs `cublasSgemm_v2`

Raw distributions saved in [`benchmarks/results/stage1d-cuda-graph.json`](../benchmarks/results/stage1d-cuda-graph.json). Protocol: `N = 100` 3-way randomized paired blocks per shape (`50` ops/graph at `256³`/`512³`, `20` ops/graph at `1024³`) after `250 ms` boost spin, `25` warmups prior to capture, and `15` graph warmups prior to timing; `5000`-resample bootstrap 95% CIs on per-GEMM microseconds (`µs`).

| Shape (`M×K×N`) | Telemetry Start -> End | Variant | Median (`95% CI`) | `p10` / `p90` (`std`) | Paired Delta `s1d − ref` (`95% CI`) | Paired Wins (`s1d < ref`) | Max Err vs NumPy |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| `256³` | `68°C 1597MHz` -> `70°C 1852MHz 37.8W` | `frozen` | `16.34 µs` `[16.31, 16.34]` | `16.26 / 16.76` (`0.23`) | `-3.54 µs` `[-3.55, -3.50]` | `100/100` | `2.15e-6` |
| | | **`stage1d`** | **`12.80 µs`** `[12.78, 12.82]` | `12.76 / 13.22` (`0.24`) | — | — | `2.15e-6` |
| | | `cublas` | `19.38 µs` `[18.79, 20.40]` | `17.89 / 28.30` (`4.22`) | `-6.62 µs` `[-7.47, -6.00]` | `100/100` | `2.86e-6` |
| `512³` | `70°C 1852MHz` -> `71°C 1612MHz 50.1W` | `frozen` | `97.79 µs` `[97.71, 97.96]` | `97.36 / 99.13` (`1.98`) | `-7.86 µs` `[-7.97, -7.77]` | `100/100` | `5.72e-6` |
| | | **`stage1d`** | **`90.02 µs`** `[89.87, 90.08]` | `89.48 / 91.22` (`2.04`) | — | — | `5.72e-6` |
| | | `cublas` | `93.31 µs` `[93.12, 93.68]` | `92.61 / 94.44` (`1.51`) | `-3.13 µs` `[-3.26, -3.06]` | `100/100` | `3.34e-6` |
| `1024³` | `72°C 1530MHz` -> `73°C 1515MHz 49.9W` | `frozen` | `790.04 µs` `[787.92, 791.68]` | `781.98 / 800.23` (`10.28`) | **`-54.07 µs`** `[-54.76, -52.99]` | `100/100` | `1.34e-5` |
| | | `stage1d` | `735.62 µs` `[733.84, 736.61]` | `727.18 / 745.17` (`9.56`) | — | — | `1.34e-5` |
| | | **`cublas`** | **`572.70 µs`** `[570.70, 574.41]` | `564.91 / 582.83` (`9.82`) | **`+162.19 µs`** `[+160.64, +163.69]` | **`0/100`** | `9.06e-6` |

Memory clock remained at `7001 MHz` throughout. While `stage1d` beat frozen Phase 1 cleanly across all 300 paired trials (`100/100` per shape), **`cuBLAS` decisively leads `1024³` (`572.70 µs` vs `735.62 µs`, `100/100` trials)** and remains faster in isolated `ncu` kernel timing at `512³` (`96.77` vs `100.90 µs`).

---

## 4. Independent Validation Suite (14 Unseen Shapes Not Used in Development)

Evaluated on 14 fresh aligned, tall/wide, irregular/prime, small, and single-K-tile shapes (`60` randomized paired CUDA Graph trials per shape in [`benchmarks/results/stage1d-cuda-graph.json`](../benchmarks/results/stage1d-cuda-graph.json)):

| Shape (`M×K×N`) | Category | Frozen Med (`µs`) | Stage 1D Med (`µs`) | Paired Delta (`95% CI`) | Speedup | Wins (`s1d < frz`) | Bit Diff (`max \|d\|`) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| `384×384×384` | Aligned square | `51.56` | **`47.97`** | `-3.58 [-3.66, -3.51]` | `1.075×` | `60/60` | `0.0` |
| `768×768×768` | Aligned large | `327.68` | **`304.50`** | `-23.41 [-23.72, -22.96]` | `1.076×` | `60/60` | `0.0` |
| `512×768×384` | Aligned rectangular | `113.68` | **`101.46`** | `-12.17 [-12.42, -12.05]` | `1.120×` | `60/60` | `0.0` |
| `640×320×512` | Aligned rectangular | `79.31` | **`71.37`** | `-7.87 [-8.04, -7.68]` | `1.111×` | `59/60` | `0.0` |
| `256×768×256` | Deep-K (`768`) | `68.43` | **`35.85`** | **`-32.55 [-32.69, -32.46]`** | **`1.909×`** | `60/60` | `0.0` |
| `192×320×192` | Medium grid | `19.87` | **`15.32`** | `-4.56 [-4.57, -4.53]` | `1.297×` | `60/60` | `0.0` |
| `320×192×256` | Medium rectangular | `17.00` | **`16.47`** | `-0.57 [-0.57, -0.53]` | `1.032×` | `57/60` | `0.0` |
| `131×256×71` | Prime non-aligned | `17.42` | **`13.97`** | `-3.46 [-3.48, -3.44]` | `1.247×` | `60/60` | `0.0` |
| `195×128×131` | Odd non-aligned | `9.95` | **`8.27`** | `-1.66 [-1.68, -1.66]` | `1.203×` | `60/60` | `0.0` |
| `293×181×311` | Prime all-3 axes | `22.86` | **`20.50`** | `-2.37 [-2.40, -2.33]` | `1.115×` | `60/60` | `0.0` |
| `67×179×97` | Small prime | `14.73` | **`12.10`** | `-2.64 [-2.65, -2.63]` | `1.217×` | `59/60` | `0.0` |
| `128×16×256` | Single `K=16` tile | `2.18` | **`2.05`** | `-0.13 [-0.14, -0.12]` | `1.064×` | `52/60` | `0.0` |
| `64×64×64` | Single-CTA square | `4.85` | **`4.08`** | `-0.78 [-0.78, -0.78]` | `1.191×` | `60/60` | `0.0` |
| `96×192×96` | Small non-power-of-2 | `12.94` | **`10.14`** | `-2.81 [-2.83, -2.79]` | `1.277×` | `59/60` | `0.0` |

**14/14 unseen shapes improved (`0` regressions)**, all 95% CIs strictly negative, with exact `0.0` numerical drift relative to the frozen kernel.

---

## 5. Additional CLI Benchmarks & Full Test Verification

- [`benchmarks/results/stage1d-gemm.json`](../benchmarks/results/stage1d-gemm.json) & [`stage1d-gemm-fp64.json`](../benchmarks/results/stage1d-gemm-fp64.json): Separate `kernel_only`, `run_device`, and `end_to_end_host` runs across aligned/prime/non-square FP32 & FP64 shapes (`10` warmup, `30` repeats). Notice e.g. `256×768×256` (`kernel_only`): `tiled_reg = 0.0470 ms` (`2.142 TFLOP/s`) vs `16×16 tiled = 0.1894 ms` (`0.532 TFLOP/s`).
- `uv run --no-sync deepcore cpp-run --width 256 --batch 256 --matmul-mode tiled_reg --warmup 20 --repeat 100`: `0.030720 ms`, `max_abs_error = 6.55651093e-07`, `correct = yes`.
- `uv run --no-sync python scripts/check.py --cuda`: `ruff format`, `ruff check`, `ty check`, **`138 passed`** (`94.03%` branch coverage), **`45 CUDA tests passed`** (including FP32/FP64 prime, non-square, `K=0`, and misaligned-pointer GEMM checks + C++ runner tests), and both CPU/CUDA demos passed.

---

## 6. Controlled `512×512×512` Verification (Application-Replay NCU & `N=200` Paired CUDA Graph)

Under default Nsight Compute settings (`--replay-mode kernel --cache-control all --clock-control boost`), NCU flushes caches between passes and locks clocks near `~1.44 GHz`, producing a different ordering (`cuBLAS 96.77 µs < Stage 1D 100.90 µs`) than warm CUDA Graph replay (`Stage 1D 90.02 µs < cuBLAS 93.31 µs`). To resolve that discrepancy under matched conditions:

- **External clock lock attempt:** `nvidia-smi -lgc 1500,1500` on this Windows session exited with permission denied (`The current user does not have permission to change clocks for GPU 00000000:01:00.0.`). Therefore both runs recorded native clocks/temperatures explicitly rather than assuming fixed clocks.
- **Controlled NCU (`--replay-mode application --app-replay-mode strict --cache-control none --clock-control none --profile-from-start off`):** Identical `50`-launch warm-up + `250 ms` spin and seeded `np.random.default_rng(7)` `512×512` `float32` buffers across `20` replay passes.
- **Controlled 3-way CUDA Graph ([`benchmarks/results/stage1d-512-controlled.json`](../benchmarks/results/stage1d-512-controlled.json)):** `N = 200` randomized 3-way paired blocks (`k_reps = 50` GEMMs per replay, `50` warm-up ops, `20` graph warm-ups, separate `dA/dB/dC` device buffers seeded identically, `10,000`-resample paired bootstrap 95% CIs). Telemetry checkpoints recorded `71–74 °C`, SM `1612–1627 MHz`, Mem `7001 MHz`, `P0`, GPU util `96–100%`, power `24.23–49.81 W`.

### Controlled NCU Metrics (`512×512×512`, FP32, Warm Steady-State L2)

| Metric | Frozen `tiled_reg` | Stage 1D `tiled_reg` | `cuBLAS` (`ampere_sgemm_64x64_nn`) |
|---|---:|---:|---:|
| Kernel Duration (`gpu__time_duration.sum`) | `89.12 µs` | **`81.60 µs`** | `83.68 µs` |
| Elapsed GPC Cycles (`gpc__cycles_elapsed.avg`) | `162,875` (`max 163,119`) | **`147,627.5`** (`max 147,903`) | `151,717` (`max 152,006`) |
| GPC Clock (`gpc__cycles_elapsed.avg.per_second`) | `1.8276 GHz` | `1.8092 GHz` | `1.8131 GHz` |
| Pre / Post Temp (`°C`) | `59–72` / `57–68` | `70–76` / `68–72` | `73–75` / `70–71` |
| Pre / Post `nvidia-smi` SM Clock (`MHz`, med) | `1634` / `1455` | `1575` / `1455` | `1571` / `1455` |
| SM / Memory Throughput (`% peak`) | `51.84%` / `74.73%` | **`60.86%` / `81.71%`** | `54.44%` / `55.22%` |
| L2 / L1TEX Hit Rate | `81.10%` / `12.28%` | `77.11%` / `7.34%` | **`84.37%` / `17.21%`** |
| FMA / LSU Pipe Utilization | `41.77%` / `50.75%` | **`47.04%` / `55.78%`** | `44.73%` / `49.73%` |
| Regs / Shared Mem / Occ. | `55` / `9.73 KB` / `53.1%` | `71` / `18.43 KB` / `41.3%` | `126` / `9.47 KB` / `24.8%` |
| Key Stalls (`long_sb` / `mio` / `short_sb` / `barrier`) | `2.96 / 2.36 / 1.64 / 1.40` | `0.29 / 1.43 / 1.71 / 0.90` | `0.58 / 0.14 / 0.03 / 0.16` |

### Controlled `N=200` Paired CUDA Graph Summary (`512×512×512`, FP32)

| Implementation / Pairwise Delta | Median (`µs`) | 95% Bootstrap CI (`µs`) | Mean (`µs`) | `p10` / `p90` (`µs`) | Std (`µs`) | Pair Wins | Max Abs Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| `frozen` (`tiled_reg`) | `98.45` | `[98.365, 98.559]` | `98.11` | `97.87` / `99.18` | `2.14` | — | `5.72e-06` |
| **`stage1d` (`tiled_reg`)** | **`89.97`** | `[89.866, 90.049]` | **`89.53`** | `89.48` / `90.59` | `2.24` | — | `5.72e-06` |
| `cublas` | `93.45` | `[93.348, 93.511]` | `93.20` | `92.65` / `94.23` | `1.83` | — | `3.10e-06` |
| `stage1d - frozen` | **`-8.50`** | `[-8.579, -8.417]` | **`-8.57`** | `-9.05` / `-7.95` | `0.86` | `200/200` | — |
| `stage1d - cublas` | **`-3.47`** | `[-3.523, -3.400]` | **`-3.67`** | `-4.55` / `-2.74` | `1.10` | `200/200` | — |
| `frozen - cublas` | `+5.04` | `[+4.936, +5.112]` | `+4.91` | `+4.02` / `+5.76` | `1.26` | `1/200` | — |

Both steady-state measurement harnesses agree on the exact ordering (`stage1d < cublas < frozen`) and on cycle-normalized timing at `512³`, while cold-cache single-launch `512³` and all larger sizes (`1024³`: `572.70 µs` vs `735.62 µs`, `cuBLAS` `100/100`) remain `cuBLAS`-led.
