# Stage 1F — Nsight Compute Profiling & Occupancy Analysis

**Profiling Protocol (Matching Stage 1E P0):** `ncu 2026.4.1.0`, `--replay-mode application --app-replay-mode strict --cache-control none --clock-control none --profile-from-start off`, preceded by `spin_gpu_boost` and `30` warm-up launches per workload on `NVIDIA GeForce RTX 2050` (`GA107`, CC `8.6`, `16` SMs, `1,828–1,840 MHz` measured `gpc__cycles_elapsed.avg.per_second`, `75 °C`).

**Workload:** `B=2, H=8, S_q=S_k=1024` (`d=64` for `Exp 0`, `Exp 1`, `Exp 3`, `Exp 4`, `Exp 4B`; plus `d=32` and `d=128` for tuned kernels). Raw outputs saved in [`benchmarks/results/stage1f-ncu.json`](../benchmarks/results/stage1f-ncu.json) and [`benchmarks/results/stage1f-ncu-swz.json`](../benchmarks/results/stage1f-ncu-swz.json).

---

## 1. Materialized Baseline vs. Fused Evolution (`B=2, H=8, S=1024, d=64`)

| Metric (Verified `ncu` Identifier & Unit) | `Exp 0` (`QK^T` + `softmax` + `PV` summed) | `Exp 1` (`Br=32,Bc=32`, 1-thr/row) | `Exp 3` (`Br=32,Bc=32` mem-opt) | `Exp 4` (`Br=64,Bc=64` unswz) | **`Exp 4B` (`64,64,w8` + XOR swizzle)** |
|---|---:|---:|---:|---:|---:|
| `gpu__time_duration.sum` (`ms`) | **`3.177`** (`0.926 + 1.301 + 0.950`) | `6.140` | `3.717` | `2.805` | **`2.769`** (`-12.8%` vs `Exp 0`) |
| `dram__bytes_read.sum` (`MB`) | `156.50` (`14.66 + 68.46 + 73.39`) | `13.89` | `13.04` | `12.68` | **`12.68`** (**`12.3×` less**) |
| `dram__bytes_write.sum` (`MB`) | `138.30` (`67.10 + 67.02 + 4.18`) | `10.14` | `4.26` | `4.14` | **`4.14`** (**`33.4×` less**) |
| Total DRAM Read + Write (`MB`) | `294.80` | `24.02` | `17.30` | `16.82` | **`16.82`** (**`17.5×` less**) |
| `launch__registers_per_thread` / `_alloc` (`reg`) | `118/20/118` | `163 / 168` | `72 / 72` | `128 / 128` | `128 / 128` |
| `smsp__sass_inst_executed_op_local_{ld,st}.sum` | `0 / 0` | `524K / 524K` | `0 / 0` | `0 / 0` | `0 / 0` |
| `launch__shared_mem_per_block` (`Kbyte`) | `17.66 / 1.15 / 17.66` | `25.60` | `27.65` | `35.84` | `35.84` |
| `sm__warps_active.avg.pct_of_peak_sustained_active` (`%`) | `32.7 / 97.3 / 31.6` | `8.32` | `48.87` | `32.53` | `~32.5` *(from Exp 4)* |
| `smsp__warps_eligible.avg.per_cycle_active` (`warp`) | `0.96 / 0.38 / 1.87` | `0.20` | `0.88` | `1.06` | `—` |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active` (`%`) | `31.8 / 14.4 / 60.5` | `11.63` | `22.36` | `26.95` | `—` |
| `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum` | `19.19M` | `44.19M` | `65.43M` | `42.67M` | **`38.97M`** |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum` | `592.9K` | `7.40M` | `7.69M` | `3.97M` | **`280.9K`** (**`-92.9%`**) |
| `long_sb / short_sb / barrier / mio` (`inst`) | — | `1.95/0.45/0.01/0.08` | `0.91/4.20/0.46/2.97` | `0.25/1.38/0.22/2.60` | `— / 1.16 / — / 1.90` |

---

## 2. Tuned Head Dimensions Comparison (`d=32`, `d=64`, `d=128`, `S=1024`)

| Metric | `d=32 (32,64,w4)` | `d=64 (64,64,w8) Swz` | `d=128 (32,32,w8) Unswz -> Swz` |
|---|---:|---:|---:|
| `gpu__time_duration.sum` (`ms`) | `2.085` | `2.769` | `7.192 -> 6.246` |
| `dram__bytes_read.sum` / `write.sum` (`MB`) | `6.29 / 2.18` | `12.68 / 4.14` | `25.20 / 8.32` |
| `launch__registers_per_thread` | `128` | `128` | `80` |
| `launch__shared_mem_per_block` (`static + driver`, `KB`) | `23.55` (`22.53+1.02`) | `35.84` (`34.82+1.02`) | `36.35` (`35.33+1.02`) |
| `sm__warps_active.avg.pct_of_peak_sustained_active` (`%`) | `32.25` | `32.53` | `33.32` *(unswz)* |
| `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum` | `31.97M` | `38.97M` | `128.15M -> 96.50M` |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum` | `1.79M` | `280.9K` | `32.07M -> 417.8K` (**`-98.7%`**) |
| `short_sb / mio` (`inst`) | `2.57 / 2.07` | `1.16 / 1.90` | `3.61 / 1.91 -> 2.99 / 1.15` |

---

## 3. Bottleneck Assessment Across Head Dimensions

1. **DRAM traffic is virtually eliminated (`17.5×` lower at `d=64 S=1024`), shifting attention from HBM bandwidth-bound to SM shared-memory / SIMT FMA throughput-bound:** `Exp 0`'s custom softmax alone reads `68.46 MB` and writes `67.02 MB` of DRAM (`1.301 ms`, `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio = 32.02 inst`). Fused `Exp 4B` reads `12.68 MB` and writes `4.14 MB`, dropping `long_scoreboard` to `0.25 inst`.
2. **Remaining fused bottlenecks (`mio_throttle = 1.90–2.07` & `short_scoreboard = 1.16–2.99` `inst`):** Without Tensor Core `WMMA`/`MMA` matrix instructions, every dot-product scalar step and `P·V` update executes scalar `LDS` (`sQ`/`sK_T`/`sV`) plus `FFMA`. At `d=32, 64`, higher `Bc=64` arithmetic reuse beats `cuBLAS` `ampere_sgemm` (`12.3×` DRAM read reduction + avoiding `S, P` write/read round-trips).
3. **Why `d=128` loses to `Exp 0` materialized `cuBLAS`:** Because `GA107` defaults to `49,152 B` static SMEM/block, `d=128` cannot hold `(Br=64, Bc=64)` (`68,608 B`) and falls back to `(Br=32, Bc=32)` with overlaid `sK_T`/`sV` buffers (`2` extra barriers per tile). That limits `d=128` to `2×` less reuse and `96.50M` shared wavefronts (`6.25 ms`), whereas `cuBLAS` `ampere_sgemm_128x128_nn` achieves `60.5%` active FMA pipe on `P·V`.
