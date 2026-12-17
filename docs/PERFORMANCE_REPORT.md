# DeepCore Stage 1D GEMM Optimization & Validation Report

**Branch:** `stage-1d-gemm-opt` (branched from frozen Phase 1 baseline commit `bfb023b`)  
**Frozen Phase 1 Code Commit:** `228043777dfa80b7fcf42ea29e84a15a673d55ab54cd191bb0460dc9c312ee66`  
**Target Kernel:** `_emit_matmul_tiled_reg_kernel` (`matmul_mode="tiled_reg"`, FP32 path in [`src/deepcore/backends/cuda_codegen.py`](../src/deepcore/backends/cuda_codegen.py))  
**Hardware / Runtime:** `NVIDIA GeForce RTX 2050` (CC `8.6`, `16` SMs), Driver `581.83` (`CUDA Driver API 13000`, `CUDA Runtime 12090` / `12.9`), `Python 3.14.4`, `CuPy 14.2.0`, `NumPy 2.5.5`, `Windows 11`.

---

## 1. Profile-Guided Hypothesis (Pre-Optimization Diagnosis)

Nsight Compute (`ncu --set full`) on the frozen Phase 1 `tiled_reg` baseline (`512×512×512` and `1024×1024×1024` FP32) showed that global-memory and synchronization stalls dominated kernel runtime:

- **`smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio` was the #1 warp stall reason:** `2.676` (`2,529` samples in `warpsampling:smsp__pcsamp_warps_issue_stalled_long_scoreboard`) at `512³`, growing to **`3.876` (`22,542` samples — `15.6×` more samples / `39.3×` higher warps-stalled ratio than `cuBLAS`)** at `1024³`.
- In frozen SASS, `LDG.E.128` for tile `t` was immediately consumed by shared stores (`STS` + `STS.128`), concentrating **`6,490` stall samples** (`4,035` on `STS.128`, `2,455` on `STS` at `1024³`) before the first `__syncthreads()`, followed by a second `__syncthreads()` after the `16` unrolled `KK` multiply-accumulate steps (`8,391` `warpsampling:smsp__pcsamp_warps_issue_stalled_barrier` samples at `1024³`).

**Single Optimization Hypothesis (Stage 1D):**  
Convert the FP32 `tiled_reg` `K`-loop to a **2-stage software-pipelined shared-memory double buffer** (`tile_a[2][16][68]`, `tile_b[2][16][68]`):
1. Prologue loads `t = 0` into buffer `0` and executes `__syncthreads()`.
2. Each iteration `t` issues global `LDG.E.128` (or boundary-guarded scalar loads) for `t + 1` into registers **before** computing the `256` `FFMA` operations on `read_buf = t & 1`.
3. Only after the `256` `FFMA`s finish does the thread store prefetched registers unconditionally via `STS.128` / `STS` into `write_buf = read_buf ^ 1` and issue **one** `__syncthreads()`, saving a barrier on every tile and hiding global memory latency behind arithmetic.

The existing `naive`, `16×16` `tiled`, `cublas`, and frozen `select_matmul_mode` dispatcher rules remain unchanged.

---

## 2. Cold-Cache Kernel-Replay Nsight Compute (`--set full --cache-control all --clock-control boost`, `512³` & `1024³` FP32)

Captured separately with Nsight Compute's default kernel replay (`--set full`, `45` passes, cache flushes between passes, `boost` clock lock near `1.45 GHz`). Because this protocol flushes caches on every replay pass, these numbers represent **cold-cache single-launch behavior** (kept distinct from Section 6's warm-cache application-replay protocol).

| Metric (Nsight Compute Counter & Unit) | Frozen `512³` | Stage 1D `512³` | `cuBLAS 512³` (`64×64_nn`) | Frozen `1024³` | Stage 1D `1024³` | `cuBLAS 1024³` (`128×64_nn`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu__time_duration.sum` (`us`) | `108.93` | **`100.90`** (`-7.4%`) | `96.54` (`96.77` freeze run) | `809.82` | **`759.81`** (`-6.2%`) | **`591.04`** (`589.60` freeze run) |
| `gpc__cycles_elapsed.avg` (`cycle`) | `158,290.0` | `146,387.0` | `139,706.0` | `1,178,034.5` | `1,105,048.0` | `859,380.5` |
| `gpc__cycles_elapsed.avg.per_second` (`Ghz`) | `1.453` | `1.451` | `1.447` | `1.455` | `1.454` | `1.454` |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed` (`%`) | `53.51` | **`61.58`** | `58.48` | `56.45` | **`64.47`** | `72.85` |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed` (`%`) | `77.09` | `82.69` | `53.42` | `81.71` | `86.72` | `58.20` |
| `sm__issue_active.avg.pct_of_peak_sustained_elapsed` (`%`) | `53.51` | **`61.58`** | `58.48` | `56.45` | **`64.47`** | `72.85` |
| `smsp__issue_active.avg.pct_of_peak_sustained_active` (`%`) | `54.42` | **`62.48`** | `60.22` | `56.31` | **`64.76`** | `72.89` |
| `smsp__warps_eligible.avg.per_cycle_active` (`warp`) | `1.449` | **`1.580`** | `1.470` | `1.525` | **`1.853`** | `1.957` |
| `smsp__average_warp_latency_per_inst_issued.ratio` (`cycle`) | `11.53` | **`7.92`** | `5.05` | `13.14` | **`8.88`** | `5.11` |
| `sm__inst_executed.avg.per_cycle_active` (`inst/cycle`) | `2.16` | **`2.49`** | `2.42` | `2.25` | **`2.59`** | `2.92` |
| `sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active` (`%`) | `42.88` | **`47.41`** | `48.36` | `44.90` | **`49.38`** | `61.73` |
| `sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active` (`%`) | `52.09` | `56.21` | `53.77` | `54.42` | `58.35` | `57.39` |
| `dram__bytes_read.sum` (`Mbyte`) | `3.01` | `3.77` | `3.53` | `62.25` | `66.89` | **`27.82`** |
| `lts__t_sector_hit_rate.pct` (`%`) | `81.05` | `77.30` | `83.65` | `53.50` | `51.22` | **`84.61`** |
| `launch__registers_per_thread` | `55` | `71` | `126` | `55` | `71` | `122` |
| `launch__shared_mem_per_block` (`Kbyte/block`) | `9.73` | `18.43` | `9.47` | `9.73` | `18.43` | `13.57` |
| `sm__warps_active.avg.pct_of_peak_sustained_active` (`%`) | `52.65` | `41.21` | `25.37` | `61.89` | `47.98` | `31.21` |
| `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum` | `1,710,548` | `1,710,453` | `737,484` | `13,677,074` | `13,668,278` (`77.39%` pk) | **`5,278,530`** (`38.64%` pk) |
| `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` | `1,573,332` | `1,574,261` | `550,649` | `12,587,538` | `12,591,030` (`71.29%` pk) | **`4,293,019`** (`31.43%` pk) |
| `smsp__sass_inst_executed_op_shared_ld.sum` (`inst`) | `524,288` | `524,288` | `282,624` | `4,194,304` | `4,194,304` | **`2,179,072`** |
| `l1tex__data_bank_reads.avg.pct_of_peak_sustained_elapsed` (`%`) | `25.11` | `26.97` | `11.09` | `26.59` | `28.29` | `13.09` |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum` | `0` | `0` | `20,914` | `0` | `0` | `65,536` |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio` | `2.676` (`2,529` warp) | **`0.227`** (`231` warp) | `0.394` (`1,191` warp) | `3.876` (`22,542` warp) | **`0.402`** (`2,910` warp) | `0.086` (`1,564` warp) |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio` | `2.373` (`1,600` warp) | **`1.429`** (`1,324` warp) | `0.122` (`217` warp) | `2.370` (`12,770` warp) | **`1.782`** (`13,502` warp) | `0.035` (`416` warp) |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio` | `1.629` (`1,558` warp) | `1.706` (`2,164` warp) | `0.023` (`37` warp) | `1.651` (`9,308` warp) | `1.732` (`13,949` warp) | `0.013` (`136` warp) |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio` | `1.316` (`1,142` warp) | **`0.893`** (`1,086` warp) | `0.157` (`297` warp) | `1.494` (`8,391` warp) | **`0.983`** (`7,557` warp) | `0.279` (`2,930` warp) |

*(Per-stall sample counts above come from `warpsampling:smsp__pcsamp_warps_issue_stalled_*` in unit `warp`.)*

### What Nsight Compute & Scheduler Counters Explain About Stage 1D and `cuBLAS`

1. **Scheduler impact of hiding `long_scoreboard`:** Although Stage 1D increased `launch__registers_per_thread` (`55 -> 71`), reducing `sm__warps_active.avg.pct_of_peak_sustained_active` (`61.89% -> 47.98%` at `1024³`), dropping `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio` by `90–92%` (`2.676 -> 0.227` at `512³`; `3.876 -> 0.402` at `1024³`) allowed more resident warps to stay ready—raising `smsp__warps_eligible.avg.per_cycle_active` (`1.525 -> 1.853` warps at `1024³`), lifting `smsp__issue_active.avg.pct_of_peak_sustained_active` (`56.31% -> 64.76%`), and cutting `smsp__average_warp_latency_per_inst_issued.ratio` (`13.14 -> 8.88` cycles).
2. **Next bottleneck (`4×4` register-tile shared-memory load / MIO pressure + L2 reuse):** With global latency hidden, Stage 1D encounters shared-memory issue pressure even at `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum = 0`: `smsp__sass_inst_executed_op_shared_ld.sum = 4,194,304` `inst` generates `12,591,030` `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` (`71.29%` of peak via `.sum.pct_of_peak_sustained_elapsed`), `13,668,278` total `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum` (`77.39%` of peak), `28.29%` `l1tex__data_bank_reads.avg.pct_of_peak_sustained_elapsed`, and `86.72%` `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`, leaving `1.782` `mio_throttle` and `1.732` `short_scoreboard`. At `1024³`, `ampere_sgemm_128x64_nn` sustains higher `smsp__warps_eligible.avg.per_cycle_active` (`1.957`) and `smsp__issue_active` (`72.89%`) with lower latency/issue (`5.11` cycles), issuing roughly half the shared loads (`2,179,072` `smsp__sass_inst_executed_op_shared_ld.sum`, `4,293,019` load wavefronts) and cutting global DRAM reads (`27.82 Mbyte` vs. `66.89 Mbyte` `dram__bytes_read.sum`) via `84.61%` vs. `51.22%` `lts__t_sector_hit_rate.pct`.

---

## 3. Warm-Cache Paired CUDA Graph Replay: Frozen Stage 1C vs. Stage 1D vs. `cublasSgemm_v2`

Raw distributions saved in [`benchmarks/results/stage1d-cuda-graph.json`](../benchmarks/results/stage1d-cuda-graph.json). Protocol: `N = 100` 3-way randomized paired blocks per shape after `250 ms` boost spin, `25` warmups prior to stream capture, and `15` graph warmups prior to timing; `5000`-resample bootstrap 95% CIs. **Reported per-GEMM latencies (`µs`) are normalized by the number of GEMMs captured per graph replay (`k_reps = 50` at `256³` and `512³`; `k_reps = 20` at `1024³`), with unnormalized replay medians also listed.**

- **Unnormalized median replay durations:** `256³` (`50` GEMMs): `frozen 816.91 µs`, `stage1d 640.00 µs`, `cublas 969.09 µs`; `512³` (`50` GEMMs): `frozen 4,889.47 µs`, `stage1d 4,500.88 µs`, `cublas 4,665.34 µs`; `1024³` (`20` GEMMs): `frozen 15,800.83 µs`, `stage1d 14,712.32 µs`, `cublas 11,453.95 µs`.

| Shape (`M×K×N`) | Telemetry Start -> End | Variant | Per-GEMM Median (`95% CI`) | `p10` / `p90` (`std`) | Paired Delta `s1d − ref` (`95% CI`) | Paired Wins (`s1d < ref`) | Max Err vs NumPy |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| `256³` (`50` ops/replay) | `68°C 1597MHz` -> `70°C 1852MHz 37.8W` | `frozen` | `16.34 µs` `[16.31, 16.34]` | `16.26 / 16.76` (`0.23`) | `-3.54 µs` `[-3.55, -3.50]` | `100/100` | `2.15e-6` |
| | | **`stage1d`** | **`12.80 µs`** `[12.78, 12.82]` | `12.76 / 13.22` (`0.24`) | — | — | `2.15e-6` |
| | | `cublas` | `19.38 µs` `[18.79, 20.40]` | `17.89 / 28.30` (`4.22`) | `-6.62 µs` `[-7.47, -6.00]` | `100/100` | `2.86e-6` |
| `512³` (`50` ops/replay) | `70°C 1852MHz` -> `71°C 1612MHz 50.1W` | `frozen` | `97.79 µs` `[97.71, 97.96]` | `97.36 / 99.13` (`1.98`) | `-7.86 µs` `[-7.97, -7.77]` | `100/100` | `5.72e-6` |
| | | **`stage1d`** | **`90.02 µs`** `[89.87, 90.08]` | `89.48 / 91.22` (`2.04`) | — | — | `5.72e-6` |
| | | `cublas` | `93.31 µs` `[93.12, 93.68]` | `92.61 / 94.44` (`1.51`) | `-3.13 µs` `[-3.26, -3.06]` | `100/100` | `3.34e-6` |
| `1024³` (`20` ops/replay) | `72°C 1530MHz` -> `73°C 1515MHz 49.9W` | `frozen` | `790.04 µs` `[787.92, 791.68]` | `781.98 / 800.23` (`10.28`) | **`-54.07 µs`** `[-54.76, -52.99]` | `100/100` | `1.34e-5` |
| | | `stage1d` | `735.62 µs` `[733.84, 736.61]` | `727.18 / 745.17` (`9.56`) | — | — | `1.34e-5` |
| | | **`cublas`** | **`572.70 µs`** `[570.70, 574.41]` | `564.91 / 582.83` (`9.82`) | **`+162.19 µs`** `[+160.64, +163.69]` | **`0/100`** | `9.06e-6` |

Memory clock remained at `7001 MHz` throughout. While `stage1d` beat frozen Phase 1 cleanly across all 300 paired trials (`100/100` per shape), **`cuBLAS` decisively leads `1024³` (`572.70 µs` vs `735.62 µs` normalized per GEMM; `11,453.95 µs` vs `14,712.32 µs` unnormalized 20-op replay; `100/100` trials)** and remains faster in cold-cache kernel-replay `ncu` timing at `512³` (`96.54` vs `100.90 µs`).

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

Stage 1D improved performance across the 14 preselected, previously unseen validation shapes on the tested RTX 2050 (`0` regressions, all 95% CIs strictly negative, `0.0` numerical drift relative to the frozen kernel). This result is specific to those 14 preselected shapes on RTX 2050 and is not claimed to generalize to arbitrary matrix dimensions or other GPU architectures. For separate re-evaluation of the frozen `select_matmul_mode` dispatcher rules against Stage 1D kernels, see [`DISPATCHER_REEVAL_STAGE1D.md`](DISPATCHER_REEVAL_STAGE1D.md).

---

## 5. Additional CLI Benchmarks & Full Test Verification

- [`benchmarks/results/stage1d-gemm.json`](../benchmarks/results/stage1d-gemm.json) & [`stage1d-gemm-fp64.json`](../benchmarks/results/stage1d-gemm-fp64.json): Separate `kernel_only`, `run_device`, and `end_to_end_host` runs across aligned/prime/non-square FP32 & FP64 shapes (`10` warmup, `30` repeats). Notice e.g. `256×768×256` (`kernel_only`): `tiled_reg = 0.0470 ms` (`2.142 TFLOP/s`) vs `16×16 tiled = 0.1894 ms` (`0.532 TFLOP/s`).
- `uv run --no-sync deepcore cpp-run --width 256 --batch 256 --matmul-mode tiled_reg --warmup 20 --repeat 100`: `0.030720 ms`, `max_abs_error = 6.55651093e-07`, `correct = yes`.
- `uv run --no-sync python scripts/check.py --cuda`: `ruff format`, `ruff check`, `ty check`, **`138 passed`** (`94.03%` branch coverage), **`45 CUDA tests passed`** (including FP32/FP64 prime, non-square, `K=0`, and misaligned-pointer GEMM checks + C++ runner tests), and both CPU/CUDA demos passed.

---

## 6. Controlled Warm-Cache `512×512×512` Verification (Cache-Preserving Application Replay & `N=200` Paired CUDA Graph)

In Section 2 (`--replay-mode kernel --cache-control all --clock-control boost`, cold-cache per pass, `~1.45 GHz`) `cuBLAS` recorded lower duration than Stage 1D (`96.54 µs` vs. `100.90 µs`), whereas warm CUDA Graph replay showed the opposite ordering (`Stage 1D 90.02 µs < cuBLAS 93.31 µs`). Because multiple protocol variables differed simultaneously across those two setups (replay mode, cache flushing, clock control, pre-profile warm-up, section count, and pass count), neither cache flushing nor clock speed can be isolated as the sole independent cause. To compare all three implementations under matched warm-cache conditions:

- **External clock lock attempt:** `nvidia-smi -lgc 1500,1500` on this Windows session exited with permission denied (`The current user does not have permission to change clocks for GPU 00000000:01:00.0.`). Clocks therefore remained unlocked (`--clock-control none`) with per-pass GPC frequencies and temperatures recorded explicitly.
- **Controlled NCU protocol (`cache-preserving application replay with application pre-warming`):** `--replay-mode application --app-replay-mode strict --cache-control none --clock-control none --profile-from-start off` using the `9` standard sections (`20` passes), preceded by identical seeded host matrices (`rng(7)`) into separate device buffers, `50` warm-up launches, and a `250 ms` boost spin.
- **Controlled 3-way CUDA Graph ([`benchmarks/results/stage1d-512-controlled.json`](../benchmarks/results/stage1d-512-controlled.json)):** `N = 200` randomized 3-way paired blocks (`50` warm-up ops, `20` graph warm-ups, `k_reps = 50` GEMMs per captured graph replay, separate `dA/dB/dC` allocations, `10,000`-resample paired bootstrap 95% CIs). Per-GEMM timings below are normalized across the `50` GEMMs per replay; unnormalized `50`-GEMM median replay durations are `4,922.37 µs` (`4.9224 ms`) for `frozen`, `4,498.43 µs` (`4.4984 ms`) for `stage1d`, and `4,672.51 µs` (`4.6725 ms`) for `cublas`. Telemetry checkpoints recorded `71–74 °C`, SM `1612–1627 MHz`, Mem `7001 MHz`, `P0`, `96–100%` GPU util, power `24.23–49.81 W`.

### Controlled NCU Metrics (`512×512×512`, FP32, Cache-Preserving Application Replay)

| Metric (Nsight Compute Counter & Unit) | Frozen `tiled_reg` | Stage 1D `tiled_reg` | `cuBLAS` (`ampere_sgemm_64x64_nn`) |
|---|---:|---:|---:|
| `gpu__time_duration.sum` (`us`) | `89.12` | **`81.60`** | `83.68` |
| `gpc__cycles_elapsed.avg` (`cycle`) | `162,875.0` (`max 163,119`) | **`147,627.5`** (`max 147,903`) | `151,717.0` (`max 152,006`) |
| `gpc__cycles_elapsed.avg.per_second` (`Ghz`) | `1.8276` | `1.8092` | `1.8131` |
| Pre / Post Temp (`°C`, `nvidia-smi`) | `59–72` / `57–68` | `70–76` / `68–72` | `73–75` / `70–71` |
| Pre / Post `nvidia-smi` SM Clock (`MHz`, med) | `1634` / `1455` | `1575` / `1455` | `1571` / `1455` |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed` (`%`) | `51.84` | **`60.86`** | `54.44` |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed` (`%`) | `74.73` | `81.71` | `55.22` |
| `sm__issue_active.avg.pct_of_peak_sustained_elapsed` (`%`) | `51.84` | **`60.86`** | `54.44` |
| `smsp__issue_active.avg.pct_of_peak_sustained_active` (`%`) | `52.00` | **`62.06`** | `55.84` |
| `smsp__warps_eligible.avg.per_cycle_active` (`warp`) | `1.375` | **`1.571`** | `1.349` |
| `smsp__average_warp_latency_per_inst_issued.ratio` (`cycle`) | `12.07` | **`8.00`** | `5.31` |
| `sm__inst_executed.avg.per_cycle_active` (`inst/cycle`) | `2.11` | **`2.48`** | `2.24` |
| `lts__t_sector_hit_rate.pct` / `l1tex__t_sector_hit_rate.pct` (`%`) | `81.10` / `12.28` | `77.11` / `7.34` | **`84.37` / `17.21`** |
| `l1tex__data_bank_reads.avg.pct_of_peak_sustained_elapsed` (`%`) | `24.33` | `26.65` | `10.32` |
| `sm__inst_executed_pipe_fma` / `pipe_lsu.avg.pct_of_peak_sustained_active` (`%`) | `41.77` / `50.75` | **`47.04` / `55.78`** | `44.73` / `49.73` |
| `launch__registers_per_thread` / `launch__shared_mem_per_block` (`Kbyte/block`) / `sm__warps_active.avg.pct_of_peak_sustained_active` (`%`) | `55` / `9.728` / `53.13` | `71` / `18.432` / `41.28` | `126` / `9.472` / `24.76` |
| `smsp__average_warps_issue_stalled_{long_scoreboard,mio_throttle,short_scoreboard,barrier}_per_issue_active.ratio` | `2.96 / 2.36 / 1.64 / 1.40` | `0.29 / 1.43 / 1.71 / 0.90` | `0.58 / 0.14 / 0.03 / 0.16` |
| `smsp__sass_inst_executed_op_shared_ld.sum`, `l1tex__data_pipe_lsu_wavefronts_mem_shared*`, `dram__bytes_read.sum` | not collected (`9`-section `20`-pass profile) | not collected (`9`-section `20`-pass profile) | not collected (`9`-section `20`-pass profile) |

### Controlled `N=200` Paired CUDA Graph Summary (`512×512×512`, FP32, Normalized Per GEMM Over `50` Ops/Replay)

| Implementation / Pairwise Delta | Per-GEMM Median (`µs`) | 95% Bootstrap CI (`µs`) | Unnormalized `50`-Op Median (`µs`) | Mean (`µs`) | `p10` / `p90` (`µs`) | Std (`µs`) | Pair Wins | Max Abs Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen` (`tiled_reg`) | `98.45` | `[98.365, 98.559]` | `4,922.37` | `98.11` | `97.87` / `99.18` | `2.14` | — | `5.72e-06` |
| **`stage1d` (`tiled_reg`)** | **`89.97`** | `[89.866, 90.049]` | **`4,498.43`** | **`89.53`** | `89.48` / `90.59` | `2.24` | — | `5.72e-06` |
| `cublas` | `93.45` | `[93.348, 93.511]` | `4,672.51` | `93.20` | `92.65` / `94.23` | `1.83` | — | `3.10e-06` |
| `stage1d - frozen` | **`-8.50`** | `[-8.579, -8.417]` | — | **`-8.57`** | `-9.05` / `-7.95` | `0.86` | `200/200` | — |
| `stage1d - cublas` | **`-3.47`** | `[-3.523, -3.400]` | — | **`-3.67`** | `-4.55` / `-2.74` | `1.10` | `200/200` | — |
| `frozen - cublas` | `+5.04` | `[+4.936, +5.112]` | — | `+4.91` | `+4.02` / `+5.76` | `1.26` | `1/200` | — |

Both warm-cache harnesses (`cache-preserving application replay with application pre-warming` NCU and `50`-op CUDA Graph replay) agree on the `512³` ordering (`stage1d < cublas < frozen`), reporting `147,627.5` `gpc__cycles_elapsed.avg` (`1.8092 Ghz` `gpc__cycles_elapsed.avg.per_second`) for Stage 1D vs. `151,717.0` (`1.8131 Ghz`) for `cuBLAS` and `162,875.0` (`1.8276 Ghz`) for `frozen`, while raising `smsp__warps_eligible.avg.per_cycle_active` (`1.375 -> 1.571` warps) and `smsp__issue_active.avg.pct_of_peak_sustained_active` (`52.00% -> 62.06%`). Under Stage 1D, cold-cache `512³` NCU and `1024³` (`572.70 µs` vs. `735.62 µs` normalized CUDA Graph, `591.04 µs` vs. `759.81 µs` NCU) remained `cuBLAS`-led; see Section 7 for the subsequent Phase B dispatcher calibration and Stage 1E kernel optimization. These measurements apply strictly to the tested RTX 2050 laptop GPU, warm-cache protocol, and benchmarked matrix sizes.

---

## 7. Subsequent Milestones: FP32 Dispatcher Calibration & Stage 1E Optimization

- **Phase B FP32 `auto` Dispatcher & Post-Stage-1E Integrated Audit:** Following [`DISPATCHER_REEVAL_STAGE1D.md`](DISPATCHER_REEVAL_STAGE1D.md), FP32 `select_matmul_mode` was calibrated against Stage 1D kernels on a `32`-shape calibration set ([`FP32_DISPATCHER_CALIBRATION.md`](FP32_DISPATCHER_CALIBRATION.md)), frozen as **Candidate B** (`0e8d0c918554ae4869c64375ab65c316749c36afb266fd2db3b75ef887e1c2d9`), and initially validated on a `20`-shape Stage 1D holdout ([`FP32_DISPATCHER_HOLDOUT.md`](FP32_DISPATCHER_HOLDOUT.md), reducing empirical-oracle regret `-81.2%`, `+22.05 -> +4.14 µs`, `15/20` exact; `0/20` activating Stage 1E `Exp 9`). An unchanged Candidate B audit on the complete Stage 1E system ([`STAGE1E_DISPATCHER_AUDIT.md`](STAGE1E_DISPATCHER_AUDIT.md), [`stage1e-dispatcher-audit.json`](../benchmarks/results/stage1e-dispatcher-audit.json)) confirmed **`18/20` (`90%`)** exact matches and **`+1.39 µs` (`+0.25%`)** CUDA Graph regret on a brand-new `20`-shape disjoint suite (`6/6` exact / `0.00%` regret on `Exp 9` active shapes; `12/14` exact / `0.76%` regret on non-Exp-9 shapes), while leaving FP64 rules untouched.
- **Stage 1E Kernel Optimization (`C1`–`C3`):** Profile-guided P0 Nsight Compute analysis ([`STAGE1E_PROFILING.md`](STAGE1E_PROFILING.md)) and nine isolated experiments ([`STAGE1E_EXPERIMENT_LOG.md`](STAGE1E_EXPERIMENT_LOG.md)) added a `128×64` CTA / `8×8` register-blocked FP32 kernel with `GROUP_M = 4` CTA swizzling gated on `_use_large_fp32_tiled_reg` (`M >= 512, N >= 256, K >= 256, grid_128x64 >= 32`). Compared directly against frozen Stage 1D (`b113ce4`) on RTX 2050:
  - **Nsight Compute (`P0` warm-cache replay, `stage1e-final-ncu.json`):** `512³` `gpu__time_duration.sum`: `80.96 -> 65.44 µs` (`118,812.5` `gpc__cycles_elapsed.avg` at `1.8156 Ghz`, `886K` vs. `1.71M` `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum`); `1024³`: `688.51 -> 470.59 µs` (`856,017.5` cycles at `1.8190 Ghz`, `19.58` vs. `66.71 Mbyte` `dram__bytes_read.sum`, `80.12%` vs. `52.46%` `lts__t_sector_hit_rate.pct`, `63.02%` vs. `44.36%` `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active`, `483.58 µs` in `cuBLAS`). Co-coupled occupancy remains limited to `25.00%` (`launch__occupancy_limit_registers = 3` at `159` reg/thread and `launch__occupancy_limit_shared_mem = 3` at `26.624` KB/block), with `0` local-memory spills (`derived__local_spilling_requests = 0`).
  - **Paired CUDA Graph (`stage1e-exp9-final.json` / `stage1e-exp9-unseen.json`):** `512³` `93.05 -> 76.14 µs` (`1.222×`), `1024³` `750.71 -> 576.84 µs` (`1.301×` vs. `592.79 µs` `cuBLAS`), `768×512×1024` `279.86 -> 216.75 µs` (`1.291×`). All `5/5` unseen shapes activating `_use_large_fp32_tiled_reg` accelerated (`1.049×–1.253×`, e.g. `1152³`: `1093.60 -> 872.86 µs`), while the `3` inactive `M < 512` unseen shapes ran bit-identical `64×64_4×4` code (`0.996×–1.001×`, including `+0.23 µs [+0.04, +0.57]` measurement variance on `448×256×1024` under `71 -> 80 °C` ramp). `cuBLAS` remains faster on large non-power-of-two primes/squares (`896³`, `1280³`, `997×331×773`, `1025×513×773`).

