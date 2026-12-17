# Stage 1E Profiling Report (`C1`)

This document records the Stage 1E baseline (`b113ce4`) Nsight Compute (`ncu 2026.4.1.0`) profiling protocol, hardware metric audit, SASS instruction-stall breakdown, and ranked optimization hypotheses across `512×512×512`, `1024×1024×1024`, `384×384×384`, and `293×181×311` (`M×K×N`) FP32 GEMM on the tested laptop GPU.

## 1. Test Environment and Profiling Protocol

- **GPU:** NVIDIA GeForce RTX 2050 (`GA107`, Compute Capability `8.6`, `16` SMs, `1,048,576` B = `1 MiB` L2 cache via `device__attribute_l2_cache_size`, `64`-bit GDDR6 memory bus).
- **Host / Toolchain:** Windows 11, Python `3.14.4`, CuPy `14.2.0`, Nsight Compute `2026.4.1.0 (build 39427039)`.
- **Profiling Protocol:** Cache-preserving application replay with application pre-warming (`--set full --replay-mode application --app-replay-mode strict --cache-control none --clock-control none --profile-from-start off`).
- **Clock Stability Guard:** Because `--clock-control none` allows laptop boost clocks to drop to P8 (`210–435 MHz`) between replay pauses if idle, the harness executes a `150 ms` `1024×1024×1024` P0 spin kernel immediately before each target shape's `50`-launch L2 warm-up window, followed by `cp.cuda.profiler.start()` / `stop()` over the profiled launch. Every captured kernel in `benchmarks/results/stage1e-c1-ncu.json` sustained `1.818–1.832 GHz` measured GPC clock frequency and `6.96–6.99 GHz` memory clock frequency.
- **Verified RTX 2050 (`CC 8.6`) Counter Audit:** On `ncu 2026.4.1.0` (`GA107`), `smsp__warp_issue_stalled_*_per_warp_active.pct`, `dram__bytes.sum`, `dram__throughput.avg.pct_of_peak_sustained_elapsed`, and `smsp__sass_inst_executed_op_ffma_pred_on.sum` are absent in the raw CSV schema. This report uses the verified raw counters present for all six launches: `smsp__average_warps_issue_stalled_*_per_issue_active.ratio [inst]`, `dram__bytes_read.sum [Mbyte]`, `dram__bytes_write.sum [Mbyte]`, `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed [%]`, `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active [%]`, and `smsp__issue_active.avg.pct_of_peak_sustained_active [%]`.

## 2. Baseline (`Stage 1D`, `b113ce4`) vs cuBLAS Profile Summary

Raw values are preserved in [stage1e-c1-ncu.json](../benchmarks/results/stage1e-c1-ncu.json).

| Kernel (`M×K×N`) | Grid / Block | `gpu__time_duration.sum` (`us`) | `gpc__cycles_elapsed.avg` (`cycle`) | `gpc__cycles_elapsed.avg.per_second` (`Ghz`) | `launch__registers_per_thread` (`reg`) | `launch__shared_mem_per_block` (`Kbyte`) | `sm__warps_active.avg.pct_of_peak_sustained_active` (`%`) | `smsp__warps_eligible.avg.per_cycle_active` (`warp`) | `smsp__issue_active.avg.pct_of_peak_sustained_active` (`%`) | `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active` (`%`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `deepcore_s1d_512` (`512³`) | `(8,8,1)` / `(16,16,1)` | 80.96 | 147,157.5 | 1.818 | 71 | 18.432 | 41.37 | 1.573 | 62.06 | 47.32 |
| `ampere_sgemm_64x64_nn` (`512³`) | `(8,8,2)` / `(64,1,1)` | 83.62 | 152,033.5 | 1.818 | 126 | 9.472 | 25.55 | 1.362 | 56.07 | 45.85 |
| `deepcore_s1d_1024` (`1024³`) | `(16,16,1)` / `(16,16,1)` | 688.51 | 1,261,109.0 | 1.832 | 71 | 18.432 | 48.16 | 1.164 | 59.67 | 44.36 |
| `ampere_sgemm_128x64_nn` (`1024³`) | `(8,16,2)` / `(128,1,1)` | 483.58 | 884,354.0 | 1.829 | 122 | 13.568 | 31.16 | 1.832 | 70.56 | 59.92 |
| `deepcore_s1d_384` (`384³`) | `(6,6,1)` / `(16,16,1)` | 46.88 | 85,259.0 | 1.819 | 71 | 18.432 | 34.77 | 1.271 | 59.59 | 45.32 |
| `deepcore_s1d_irreg` (`293×181×311`) | `(5,5,1)` / `(16,16,1)` | 21.98 | 40,031.0 | 1.821 | 71 | 18.432 | 26.07 | 0.822 | 47.60 | 32.69 |

### Memory, Shared-Memory Wavefronts, and Stall Profile

| Kernel (`M×K×N`) | `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum` | `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum.pct_of_peak_sustained_elapsed` (`%`) | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum` | `lts__t_sectors.sum` | `lts__t_sector_hit_rate.pct` (`%`) | `dram__bytes_read.sum` / `dram__bytes_write.sum` (`Mbyte`) | `dram__bytes.sum.per_second` (`Gbyte/s`) | `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed` (`%`) | Stalls `smsp__average_warps_issue_stalled_{long_scoreboard,short_scoreboard,mio_throttle,barrier}_per_issue_active.ratio` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `deepcore_s1d_512` | 1,710,488 | 72.66 | 0 | 517,419 | 77.12 | 3.834 / 0.758 | 56.71 | 81.62 | 0.292 / 1.699 / 1.423 / 0.886 |
| `ampere_sgemm_64x64_nn` | 737,287 | 30.11 | 20,859 | 521,594 | 83.74 | 3.497 / 1.744 | 62.68 | 56.12 | 0.626 / 0.033 / 0.121 / 0.191 |
| `deepcore_s1d_1024` | 13,667,067 | 68.58 | 0 | 4,284,759 | 52.46 | 66.709 / 4.044 | 102.76 | 91.92 | 4.224 / 1.562 / 0.691 / 0.752 |
| `ampere_sgemm_128x64_nn` | 5,278,412 | 37.63 | 65,536 | 3,503,472 | 84.69 | 27.775 / 8.002 | 73.98 | 66.19 | 0.376 / 0.013 / 0.038 / 0.292 |
| `deepcore_s1d_384` | 721,975 | 52.72 | 0 | 241,199 | 82.92 | 1.310 / 0.239 | 33.04 | 59.32 | 0.324 / 1.672 / 1.015 / 0.729 |
| `deepcore_s1d_irreg` | 252,325 | 39.73 | 0 | 99,042 | 84.20 | 0.463 / 0.046 | 23.17 | 55.18 | 0.646 / 1.511 / 0.598 / 0.581 |

## 3. Root-Cause Findings from Hardware Counters and SASS

### Finding 1 — `1024³` Is DRAM-Bandwidth and L2-Thrashing Bound (`91.92%` Peak Memory Throughput)

At `512³` and `384³`, matrices `A + B` total `2.0 MiB` and `1.125 MiB` respectively, keeping L2 hit rates at `77.12%` and `82.92%`. At `1024³`, `A` (`4.0 MiB`) and `B` (`4.0 MiB`) each exceed the RTX 2050's `1 MiB` (`1,048,576` B) L2 cache by `4×`:

1. **Row-major linear CTA scheduling amplifies L2 capacity misses:** `deepcore_s1d_1024` launches a `16×16` CTA grid (`256` CTAs, `2` blocks/SM = `32` concurrent CTAs across `16` SMs). Because `blockIdx.x` sweeps `0..15` across columns of `B` before incrementing `blockIdx.y`, each wave of `32` CTAs covers only `2` row-panels (`128` rows, `0.5 MiB`) of `A` while sweeping all `16` column-panels (`1024` columns, `4.0 MiB`) of `B`, evicting `B` before the next wave arrives (`lts__t_sector_hit_rate.pct = 52.46%` vs `84.69%` in cuBLAS).
2. **`64×64` CTA arithmetic intensity forces `2.40×` higher DRAM read traffic:** `deepcore_s1d_1024` transfers `66.71 MB` DRAM read (`86.67%` of sustained DRAM peak, `102.76 GB/s` total DRAM BW, `gpu__compute_memory_throughput = 91.92%`), compared to `27.78 MB` in `ampere_sgemm_128x64_nn`.
3. **SASS PC sampling confirms the symptom directly:** On `deepcore_s1d_1024`, `19,534` total PC stall samples are dominated by `warpsampling:smsp__pcsamp_warps_issue_stalled_long_scoreboard = 8,315` (`42.6%`), concentrated on a single instruction (`STS [R34], R12`: `8,100` total samples, `7,946` long-scoreboard samples) where the prefetched `va` (`LDG.E.128 R12, [R54.64]`) has not yet returned from DRAM after only one `K`-tile (`64` FMA cycles) of compute. Note that `warpsampling:smsp__pcsamp_warps_issue_stalled_barrier` (`1,683` samples, `@P2 BRA` backedge after `BAR.SYNC`) amplifies any warp running behind on DRAM return.

### Finding 2 — SM / Shared-Memory Pipe Pressure Dominates `512³` and `384³` (`72.66%` Shared Wavefront Peak)

On compute/L2-resident `512³` and `384³`, `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio` drops to `0.292–0.324` warps/issue, exposing two internal shared-memory bottlenecks vs `ampere_sgemm_64x64_nn`:

1. **`2.32×` excessive shared-memory wavefronts (`1,710,488` vs `737,287` at `512³`):** Despite `0` bank conflicts (`derived__memory_l1_wavefronts_shared_excessive = 0`), SASS (`c1_p0_sass.txt`) shows that every `LDS.128` reading `tile_b` emits **4 shared wavefronts** (`63,488` / `15,872` at `512³`) while every `LDS.128` reading `tile_a` emits **2 shared wavefronts** (`31,744` / `15,872`). With `(16, 16)` threads per block, each `32`-thread warp spans two rows (`ty = 2w, 2w+1`) and all `16` columns (`tx = 0..15`), so each half-warp accesses `16` distinct `float4`s (`256 B` > `128 B` LSU wavefront width) in `tile_b`, doubling `tile_b` wavefronts, and computes only a `4×4` register tile (`8` FMAs per `LDS.128` vs `16` FMAs per `LDS.128` in an `8×8` thread tile).
2. **Short-scoreboard and MIO throttle pressure (`smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio = 1.699` at `512³`, `1.672` at `384³`; `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio = 1.423` at `512³`):** Inside each `kk` iteration of the `K`-tile, `LDS.128` latencies compete with heavy shared-wavefront issue (`72.66%` `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum.pct_of_peak_sustained_elapsed` at `512³`), whereas `ampere_sgemm_64x64_nn` (`0.033` `short_scoreboard`, `0.121` `mio_throttle`) uses an `8×8` thread tile (`64` outputs/thread) to halve `LDS.128` instructions per FMA.

### Finding 3 — Irregular Shape (`293×181×311`, `5×5` Grid) Has Low Occupancy (`26.07%`) and Scalar Global Tail

At `293×181×311` (`Grid = (5, 5)`, `25` CTAs on `16` SMs), `smsp__warps_eligible.avg.per_cycle_active = 0.822` (`smsp__issue_active.avg.pct_of_peak_sustained_active = 47.60%`) due to partial wave quantization (`25` CTAs across `16` SMs = `1.56` waves) plus scalar `LDG.E` fallback in `K`/`N` (`l1tex__t_requests = 17,980`, `314,196` sectors).

## 4. Ranked Stage 1E Optimization Hypotheses

Each hypothesis isolates a **single structural change** for Stage 1E `C2` testing, preserving all existing kernels, dispatcher thresholds (`Candidate B`), and FP32/FP64 contracts:

1. **H1 (CTA L2-Locality Swizzling / Group Rasterization):** Remap linear block indices `(blockIdx.x, blockIdx.y)` inside `_emit_matmul_tiled_reg_kernel` into super-tile strips along `M`/`N` (`GROUP = 4`) while holding CTA size (`64×64`), block dims (`16×16`), register tile (`4×4`), and shared memory fixed.
   - *Evidence:* `1024³` `lts__t_sector_hit_rate.pct = 52.46%` (`66.71` Mbyte `dram__bytes_read.sum`, `91.92%` `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`, `42.6%` `warpsampling:smsp__pcsamp_warps_issue_stalled_long_scoreboard`).
   - *Prediction:* Higher L2 hit rate and lower DRAM read traffic at `1024³` (and large matrices exceeding `1 MiB` L2); minimal change at `<=512³` if group boundaries add negligible integer ALU.
2. **H2 (`BM=128, BN=64` with `8×8` Register Tile / or `64×64` with `8×8` Register Tile):** Increase per-thread accumulator reuse from `4×4` (`16` FMAs per `2` `LDS.128`) to `8×8` (`64` FMAs per `4` `LDS.128`, `2×` higher `FMA/LDS` ratio), matching the `ampere_sgemm_64x64_nn` / `ampere_sgemm_128x64_nn` arithmetic ratio.
   - *Evidence:* `1,710,488` vs `737,287` `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum` at `512³`; `13.67M` vs `5.28M` at `1024³`; `66.71` vs `27.78` Mbyte `dram__bytes_read.sum` at `1024³`.
   - *Trade-off risk:* Register count rises from `71` toward `~110–128` (`2–3` blocks/SM max occupancy -> `25–33%`), and larger CTAs reduce grid parallelism on small matrices unless block configuration is matched cleanly.
3. **H3 (Warp-Contiguous `8×4` Thread Layout inside `(16, 16)` CTA):** Keep `BM=64, BN=64, TM=4, TN=4, block=(16,16)` fixed, and remap each warp's `32` threads from `(2×16)` to `(8×4)` outputs (`4` columns × `8` rows per warp) so each half-warp accesses `<=64 B` (`4` unique `float4`s) of both `tile_a` and `tile_b`.
   - *Evidence:* `tile_b` currently emits `4` shared wavefronts/inst (`63,488` vs `31,744` for `tile_a` at `512³`), driving `72.66%` `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum.pct_of_peak_sustained_elapsed` and `1.423` `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`.
   - *Prediction:* Reduces `tile_b` shared wavefronts from `4` to `2` per `LDS.128` (`-33%` total shared load wavefronts) while leaving DRAM traffic at `1024³` unchanged.
4. **H4 (Explicit `kk`-Loop Double-Buffered Register Prefetch `ra[2], rb[2]`):** Prefetch `kk+1` shared `float4`s before the `16` FMA instructions of step `kk` to lengthen distance between `LDS.128` and consumer `FFMA`.
   - *Evidence:* `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio = 1.699` at `512³` and `1.672` at `384³`; `nvcc` already interleaves some `LDS.128` across unrolled `kk`, so marginal gain must be verified against register pressure.

## 5. Final Accepted Kernel (`Exp 9`) Nsight Compute Verification (`512³` & `1024³`)

Using the identical P0 warm-cache application-replay protocol (`ncu 2026.4.1.0`, `spin_boost` before each `50`-launch warmup, `1.816–1.819 GHz` measured GPC clock frequency), [stage1e-final-ncu.json](../benchmarks/results/stage1e-final-ncu.json) records the hardware delta of the accepted `128×64_8×8 + GROUP_M=4` CTA-swizzled kernel (`Exp 9`) vs. baseline Stage 1D and `cuBLAS`:

| Metric (Full Nsight Compute Identifier & Unit) | Stage 1D `512³` | **Stage 1E `512³`** | `cuBLAS 512³` | Stage 1D `1024³` | **Stage 1E `1024³`** | `cuBLAS 1024³` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu__time_duration.sum` (`us`) | `80.96` | **`65.44`** | `83.62` | `688.51` | **`470.59`** | `483.58` |
| `gpc__cycles_elapsed.avg` (`cycle`) | `147,157.5` | **`118,812.5`** | `152,033.5` | `1,261,109.0` | **`856,017.5`** | `884,354.0` |
| `gpc__cycles_elapsed.avg.per_second` (`Ghz`) | `1.818` | `1.816` | `1.818` | `1.832` | `1.819` | `1.829` |
| `launch__registers_per_thread` / `_allocated` (`reg/thread`) | `71 / 72` | `159 / 160` | `126 / 128` | `71 / 72` | `159 / 160` | `122 / 128` |
| `launch__shared_mem_per_block` (`static + driver`, `Kbyte/block`) | `18.432` (`17.408+1.024`) | `26.624` (`25.600+1.024`) | `9.472` (`8.448+1.024`) | `18.432` (`17.408+1.024`) | `26.624` (`25.600+1.024`) | `13.568` (`12.544+1.024`) |
| `launch__occupancy_limit_registers` / `launch__occupancy_limit_shared_mem` / `launch__occupancy_limit_warps` (`block`) | `3 / 3 / 6` | `3 / 3 / 12` | `8 / 10 / 24` | `3 / 3 / 6` | `3 / 3 / 12` | `4 / 4 / 12` |
| `sm__maximum_warps_per_active_cycle_pct` (`%`) | `50.00` | `25.00` | `33.33` | `50.00` | `25.00` | `33.33` |
| `sm__warps_active.avg.pct_of_peak_sustained_active` (`%`) | `41.37` | `16.58` | `25.55` | `48.16` | `23.35` | `31.16` |
| `launch__waves_per_multiprocessor` | `1.33` | `0.67` | `1.00` | `5.33` | `2.67` | `4.00` |
| `derived__local_spilling_requests` / `smsp__sass_inst_executed_op_local_ld.sum` / `_st.sum` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` |
| `smsp__warps_eligible.avg.per_cycle_active` (`warp`) | `1.573` | `1.097` | `1.362` | `1.164` | **`1.615`** | `1.832` |
| `smsp__issue_active.avg.pct_of_peak_sustained_active` (`%`) | `62.06` | **`67.07`** | `56.07` | `59.67` | **`72.29`** | `70.56` |
| `sm__inst_executed.avg.per_cycle_active` (`inst/cycle`) | `2.479` | **`2.690`** | `2.292` | `2.316` | **`2.886`** | `2.833` |
| `smsp__average_warp_latency_per_inst_issued.ratio` (`cycle`) | `7.995` | **`2.974`** | `5.312` | `9.886` | **`3.882`** | `5.269` |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active` (`%`) | `47.32` | **`58.55`** | `45.85` | `44.36` | **`63.02`** | `59.92` |
| `smsp__sass_inst_executed_op_shared_ld.sum` (`inst`) / `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` (ratio) | `524K / 1.574M` (`3.00`) | `262K / 786K` (`3.00`) | `283K / 551K` (`1.95`) | `4.19M / 12.59M` (`3.00`) | `2.10M / 6.30M` (`3.00`) | `2.18M / 4.29M` (`1.97`) |
| `smsp__sass_inst_executed_op_shared_st.sum` (`inst`) / `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum` (ratio) | `81.9K / 131K` (`1.60`) | `73.7K / 98.3K` (`1.33`) | `135K / 167K` (`1.23`) | `655K / 1.05M` (`1.60`) | `590K / 818K` (`1.39`) | `804K / 919K` (`1.14`) |
| `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum` | `1,710,488` | **`886,016`** (`-48.2%`) | `737,287` | `13,667,067` | **`7,127,759`** (`-47.8%`) | `5,278,412` |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum` (`ld` / `st`) | `0` (`0 / 0`) | `0` (`0 / 0`) | `20,859` (`1.6K / 19.3K`) | `0` (`0 / 0`) | `42,576` (`8.8K / 33.8K`) | `65,536` (`0 / 65.5K`) |
| `lts__t_sector_hit_rate.pct` (`%`) | `77.12` | `77.48` | `83.74` | `52.46` | **`80.12`** | `84.69` |
| `dram__bytes_read.sum` (`Mbyte`) / `.pct_of_peak_sustained_elapsed` (`%`) | `3.834` (`42.39%`) | **`2.154`** (`29.45%`) | `3.497` (`37.45%`) | `66.709` (`86.67%`) | **`19.579`** (`37.22%`) | `27.775` (`51.39%`) |
| `dram__bytes.sum.per_second` (`Gbyte/s`) / `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed` (`%`) | `56.71` / `81.62%` | `39.79` / `55.72%` | `62.68` / `56.12%` | `102.76` / `91.92%` | **`49.55`** / `62.27%` | `73.98` / `66.19%` |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio` (`inst`) | `0.292` | **`0.140`** | `0.626` | `4.224` | **`0.239`** | `0.376` |
| `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio` (`inst`) | `1.699` | **`0.409`** | `0.033` | `1.562` | **`0.361`** | `0.013` |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio` (`inst`) | `1.423` | **`0.066`** | `0.121` | `0.691` | **`0.110`** | `0.038` |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio` (`inst`) | `0.886` | **`0.071`** | `0.191` | `0.752` | **`0.209`** | `0.292` |
| `smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio` / `_wait_...` / `_math_pipe_throttle_...` (`inst`) | `1.54 / 0.29 / 0.08` | `0.64 / 0.22 / 0.01` | `1.43 / 1.04 / 0.04` | `0.93 / 0.28 / 0.06` | `1.23 / 0.21 / 0.06` | `1.60 / 1.07 / 0.02` |

### Detailed Bottleneck Assessment (`Stage 1E Exp 9`)

1. **Co-coupled register and shared-memory occupancy ceiling (`25.00%` theoretical max, `3` blocks/SM):** On `GA107` (`device__attribute_max_registers_per_multiprocessor = 65,536`, `device__attribute_max_shared_memory_per_multiprocessor = 102,400` B, `48` warps/SM), `Exp 9` requests `launch__registers_per_thread = 159` (`launch__registers_per_thread_allocated = 160` -> `launch__occupancy_limit_registers = 3` blocks/SM = `12` warps) **and** `launch__shared_mem_per_block = 26.624` Kbyte (`launch__shared_mem_per_block_static = 25.600` Kbyte + `launch__shared_mem_per_block_driver = 1.024` Kbyte -> `4 × 26.624 = 106.496 > 102.4` Kbyte -> `launch__occupancy_limit_shared_mem = 3` blocks/SM). Because both limiters independently cap resident blocks at `3`, cutting registers below `128` (`launch__occupancy_limit_registers -> 4`) would **not** raise theoretical occupancy above `25.00%` unless `launch__shared_mem_per_block` is also reduced to `<= 25.600` Kbyte total allocated (`<= 24.576` Kbyte static before the `1.024` Kbyte driver overhead, for example by replacing `+4`-float padding with XOR bank swizzling). By contrast, `ampere_sgemm_128x64_nn` stays at `122` registers (`128` allocated -> limit `4`) and `13.568` Kbyte total shared memory (limit `4`), reaching `sm__maximum_warps_per_active_cycle_pct = 33.33%` and `sm__warps_active.avg.pct_of_peak_sustained_active = 31.16%` (`23.35%` in `Exp 9` at `1024³`, `16.58%` at `512³` with only `32` CTAs across `16` SMs).
2. **Zero local-memory register spilling:** `derived__local_spilling_requests`, `derived__local_spilling_requests_pct`, `smsp__sass_inst_executed_op_local_ld.sum`, `smsp__sass_inst_executed_op_local_st.sum`, and `sass__inst_executed_register_spilling` are all **`0`** across `Exp 9`, `Stage 1D`, and `cuBLAS`.
3. **Substantially reduced DRAM reads and improved L2 reuse—shifting the bottleneck toward resource occupancy and shared-memory execution efficiency (not low ILP):** Combining `128×64_8×8` (`Exp 5B`) with `GROUP_M = 4` CTA swizzling (`Exp 6`) raised `1024³` `lts__t_sector_hit_rate.pct` from `52.46%` to `80.12%` and cut `dram__bytes_read.sum` by `70.7%` (`66.709 -> 19.579` Mbyte; `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`: `86.67% -> 37.22%`, `dram__bytes.sum.per_second`: `102.76 -> 49.55` Gbyte/s). At `1024³`, `Exp 9` already exceeds `cuBLAS` on instruction-level execution metrics (`sm__inst_executed.avg.per_cycle_active = 2.886` vs. `2.833` inst/cycle, `smsp__issue_active.avg.pct_of_peak_sustained_active = 72.29%` vs. `70.56%`, `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active = 63.02%` vs. `59.92%`, `smsp__average_warp_latency_per_inst_issued.ratio = 3.882` vs. `5.269` cycle, `smsp__thread_inst_executed_pred_on_per_inst_executed.ratio = 31.94 / 32`). Thus the dominant remaining limitation on RTX 2050 is a **combination of coupled resource occupancy (`25.00%` max / `3` blocks/SM vs. `33.33%` / `4`, amplifying tail-wave quantization on non-power-of-two grids such as `896³`) and shared-memory execution efficiency**:
   - `3.004` wavefronts per `smsp__sass_inst_executed_op_shared_ld.sum` vs. `1.970` in `ampere_sgemm_128x64_nn` (`l1tex__data_pipe_lsu_wavefronts_mem_shared.sum = 7,127,759` vs. `5,278,412`, `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum.pct_of_peak_sustained_elapsed = 52.20%` vs. `37.63%`, with `42,576` `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum` at `1024³` and `0` at `512³`; `derived__memory_l1_wavefronts_shared_excessive = 0`),
   - higher short-scoreboard, MIO throttle, and lower eligible-warp availability (`smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio = 0.361` vs. `0.013` `inst`; `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio = 0.110` vs. `0.038` `inst`; `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio = 0.209`, vs. `0.071` at `512³`; `smsp__warps_eligible.avg.per_cycle_active = 1.615` vs. `1.832` warps in `cuBLAS`), and
   - scalar global loads (`(K & 3) || (N & 3)`) on unaligned primes such as `997×331×773` and `1025×513×773`.
4. **Related Stage 1E documents:** See [`STAGE1E_EXPERIMENT_LOG.md`](STAGE1E_EXPERIMENT_LOG.md) for all `Exp 0–Exp 9` changes and [`STAGE1E_DISPATCHER_AUDIT.md`](STAGE1E_DISPATCHER_AUDIT.md) for post-Stage-1E integrated dispatcher verification (`Candidate B` unchanged).

