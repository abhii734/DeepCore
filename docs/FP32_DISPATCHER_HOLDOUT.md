# Untouched 20-Shape FP32 Dispatcher Holdout Evaluation (Phase B6–B7)

This is the **one-shot, post-freeze validation** of Candidate `B` ([`FP32_DISPATCHER_CANDIDATE_FROZEN.md`](FP32_DISPATCHER_CANDIDATE_FROZEN.md)) on [`benchmarks/results/stage1d-fp32-holdout.json`](../benchmarks/results/stage1d-fp32-holdout.json). All `20` FP32 holdout shapes (`seed = 2026121702`) were verified disjoint from all `135` prior repository, scratch, and calibration shapes before execution, and **no threshold edits were made after inspecting holdout results**.

- **Frozen Candidate `src/deepcore/backends/cuda_codegen.py` SHA-256 (verified before & after Phase B6 holdout run):** `0e8d0c918554ae4869c64375ab65c316749c36afb266fd2db3b75ef887e1c2d9` (`select_matmul_mode` function SHA-256 `516eb079c652d2b09bdea7b26741ecf8f32e3a96745e3d0b050578e4120e0380` remains unchanged after Stage 1E)
- **Hardware / Telemetry:** `NVIDIA GeForce RTX 2050` (CC `8.6`, `16` SMs), Driver `581.83` (`CUDA 13.0` / `12.9`), `P0`, `40` paired randomized 4-way blocks (`5000` bootstrap replicates recomputing empirical oracle per replicate).
- **Numerical correctness:** Every mode (`naive`, `tiled`, `tiled_reg`, `auto`) passed NumPy differential assertions (`rtol=1e-4, atol=1e-5`) across all `20` shapes (`max_abs_error <= 9.54e-06` in CUDA Graph, `<= 9.54e-06` in CUDA Events).

---

## 1. Aggregate Untouched Holdout Comparison (`20` Fresh FP32 Shapes)

### Isolated Kernel Comparison: Paired CUDA Graph Replay (`k_reps = 50` for `< 256³`, `20` for `>= 256³`, Normalized Per GEMM)

| Policy | Exact Oracle Matches | Within `1%` of Oracle | Aggregate Sum (`µs`, 95% CI) | Empirical-Oracle Regret (`µs`, 95% CI) | Regret Change vs. Phase 1 |
|---|---:|---:|---:|---:|---:|
| Empirical Oracle (`min(naive,tiled,reg)`) | — | — | `205.23` `[204.93, 205.99]` | `0` | — |
| Phase 1 Baseline (`bfb023b`, `phase1_selected`) | `9/20` (`45.0%`) | `9/20` (`45.0%`) | `227.28` `[226.89, 228.08]` | `+22.05` `[+21.61, +22.47]` (`10.74%`) | baseline |
| Always `tiled_reg` (no dispatcher) | `12/20` (`60.0%`) | `12/20` (`60.0%`) | `226.68` `[226.40, 227.61]` | `+21.45` (`10.45%`) | — |
| **Candidate `B` (`candidate_selected`)** | **`15/20` (`75.0%`)** | **`15/20` (`75.0%`)** | **`209.37`** `[208.99, 210.19]` | **`+4.14`** `[+3.79, +4.54]` (**`2.02%`**) | **`-17.91 µs` (`[-18.10, -17.66]`, `-81.2%`)** |
| **Candidate `B` (`auto` compiled kernel)** | **`15/20` (`75.0%`)** | **`15/20` (`75.0%`)** | **`209.07`** `[208.70, 210.08]` | **`+3.83`** `[+3.17, +4.69]` (**`1.87%`**) | **`-82.6%`** |

### Production Runtime Cross-Check: `run_allocated` CUDA Events (`warmup = 15, repeats = 40`)

| Policy | Exact Oracle Matches | Within `1%` of Oracle | Aggregate Sum (`ms`, 95% CI) | Empirical-Oracle Regret (`ms`, 95% CI) |
|---|---:|---:|---:|---:|
| Empirical Oracle | — | — | `0.5277` `[0.5052, 0.5485]` | `0` |
| Phase 1 Baseline (`phase1_selected`) | `11/20` (`55.0%`) | `13/20` (`65.0%`) | `0.5486` `[0.5298, 0.5798]` | `+0.0209` `[+0.0176, +0.0404]` (`3.96%`) |
| Always `tiled_reg` | `14/20` (`70.0%`) | `15/20` (`75.0%`) | `0.5569` `[0.5433, 0.5840]` | `+0.0291` (`5.52%`) |
| **Candidate `B` (`candidate_selected`)** | **`15/20` (`75.0%`)** | **`16/20` (`80.0%`)** | **`0.5376`** `[0.5260, 0.5715]` | **`+0.0099`** `[+0.0067, +0.0384]` (**`1.87%`**, `-52.7%` vs P1) |
| **Candidate `B` (`auto` complete Python path)** | `12/20` (jitter on ties) | `3/20` (`15.0%`) | `0.5683` `[0.5428, 0.5945]` | `+0.0406` `[+0.0234, +0.0633]` |

*(Separation of dispatch vs. kernel overhead: in Python `run_allocated`, `auto` adds `+0.0307 ms` [`~1.5 µs`/launch] across 20 launches above `candidate_selected` because `CudaBackend._execute_node` calls `resolve_matmul_mode` dynamically per launch.)*

---

## 2. Per-Shape CUDA Graph Breakdown (`20` Holdout Shapes)

| Shape (`M×K×N`) | Regime (`blk64`) | Phase 1 `sel` | Cand `B` `sel` | Empirical Oracle | `naive` (`µs`) | `tiled` (`µs`) | `tiled_reg` (`µs`) | `auto` (`µs`) | `regret(cand)` | `regret(p1)` | Verdict |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| `10×192×320` | `narrow_m_lt16` (`5`) | `naive` | `naive` | **`naive`** | **`5.81`** | `7.87` | `9.56` | `5.86` | `0.00` | `0.00` | Match |
| `320×192×10` | `narrow_n_lt16` (`5`) | `naive` | `naive` | **`tiled`** | `8.40` | **`8.04`** | `10.51` | `8.36` | `+0.36` | `+0.36` | Same small miss (`4.5%`) |
| `20×24×40` | `tiny_volume_blk1` (`1`) | `naive` | `tiled` | **`naive`** | **`1.76`** | `1.78` | `2.94` | `1.79` | `+0.02` | `0.00` | Near-tie (`0.02 µs`) |
| `56×128×56` | `small_blk1` (`1`) | `tiled` | `tiled` | **`tiled`** | `4.81` | **`4.57`** | `7.69` | `4.54` | `0.00` | `0.00` | Match |
| `80×256×48` | `small_blk2` (`2`) | `tiled` | `tiled` | **`tiled`** | `7.74` | **`7.55`** | `13.24` | `7.35` | `0.00` | `0.00` | Match |
| `22×192×384` | `narrow_m22_blk6` (`6`) | `tiled` | `tiled` | **`tiled_reg`** | `11.35` | `10.43` | **`9.68`** | `10.38` | `+0.75` | `+0.75` | Same miss (`min=22`) |
| `26×256×256` | `narrow_m26_blk4` (`4`) | `tiled` | `tiled` | **`naive`** | **`9.71`** | `10.16` | `12.39` | `10.08` | `+0.45` | `+0.45` | `blk64>=6` guard avoided `+2.68 µs` reg miss |
| `26×192×448` | `narrow_m26_blk7` (`7`) | `tiled` | `tiled_reg` | **`tiled_reg`** | `12.95` | `12.98` | **`9.73`** | `9.69` | **`0.00`** | `+3.25` | **Fixed (`-3.25 µs`)** |
| `30×160×448` | `narrow_m30_blk7` (`7`) | `tiled` | `tiled_reg` | **`tiled_reg`** | `12.15` | `11.02` | **`8.40`** | `8.41` | **`0.00`** | `+2.61` | **Fixed (`-2.61 µs`)** |
| `36×160×256` | `above32_m36_blk4` (`4`) | `tiled` | `tiled_reg` | **`tiled_reg`** | `9.58` | `8.76` | **`8.21`** | `8.19` | **`0.00`** | `+0.54` | **Fixed (`-0.54 µs`)** |
| `256×160×36` | `above32_n36_blk4` (`4`) | `tiled` | `tiled_reg` | **`tiled_reg`** | `10.81` | `8.95` | **`8.79`** | `8.79` | **`0.00`** | `+0.16` | **Fixed (`-0.16 µs`)** |
| `160×8×256` | `tiny_k8_blk12` (`12`) | `naive` | `tiled_reg` | **`tiled_reg`** | `2.90` | `3.74` | **`2.38`** | `2.38` | **`0.00`** | `+0.52` | **Fixed (`-0.52 µs`)** |
| `224×16×288` | `small_k16_blk20` (`20`) | `naive` | `tiled_reg` | **`tiled_reg`** | `6.09` | `5.21` | **`3.04`** | `2.97` | **`0.00`** | `+3.05` | **Fixed (`-3.05 µs`)** |
| `160×224×48` | `small_blk3_min48` (`3`) | `tiled` | `tiled_reg` | **`tiled`** | `10.10` | **`9.15`** | `11.71` | `11.72` | **`+2.56`** | `0.00` | **Worst miss (`N=48`, 3 tall CTAs)** |
| `160×80×160` | `medium_blk9_k80` (`9`) | `tiled_reg` | `tiled_reg` | **`tiled_reg`** | `11.43` | `9.38` | **`5.16`** | `5.18` | `0.00` | `0.00` | Match |
| `120×144×240` | `medium_blk8_k144` (`8`) | `tiled` | `tiled_reg` | **`tiled_reg`** | `21.40` | `17.67` | **`8.07`** | `8.07` | **`0.00`** | `+9.61` | **Fixed (`-9.61 µs`)** |
| `288×288×288` | `large_aligned_288` (`25`) | `tiled_reg` | `tiled_reg` | **`tiled_reg`** | `109.82` | `84.48` | **`24.60`** | `24.70` | `0.00` | `0.00` | Match |
| `448×384×320` | `large_rect` (`35`) | `tiled_reg` | `tiled_reg` | **`tiled_reg`** | `241.74` | `184.27` | **`45.95`** | `46.05` | `0.00` | `0.00` | Match |
| `79×173×149` | `prime_blk6` (`6`) | `tiled` | `tiled_reg` | **`tiled_reg`** | `13.97` | `12.06` | **`11.32`** | `11.22` | **`0.00`** | `+0.74` | **Fixed (`-0.74 µs`)** |
| `139×197×227` | `prime_blk12` (`12`) | `tiled_reg` | `tiled_reg` | **`tiled_reg`** | `32.28` | `27.92` | **`13.31`** | `13.33` | `0.00` | `0.00` | Match |

*(Unnormalized `k_reps`-GEMM replay medians are preserved per shape in `benchmarks/results/stage1d-fp32-holdout.json`.)*

---

## 3. Honest Assessment, Out-of-Sample Insight & Phase B7 FP64 Protection

1. **All 4 acceptance criteria met without post-hoc tuning:** On this genuinely fresh 20-shape holdout, frozen Candidate `B` raised exact empirical-oracle agreement from `9/20` (`45.0%`) to `15/20` (`75.0%`), cut isolated CUDA Graph regret by **`81.2%`** (`+22.05 µs -> +4.14 µs`, `95% CI [-18.10, -17.66]`), and out-of-sample validated the `blk64 >= 6` partial-edge condition (`26×256×256` stayed safely on `tiled` instead of regressing `+2.68 µs` on `tiled_reg`, while `26×192×448` and `30×160×448` captured `3.25 µs` and `2.61 µs` speedups).
2. **Honest worst regression (`160×224×48`, `+2.56 µs`):** When `blk64 = 3` and one edge dimension falls in `33..48` (`N = 48`, giving `1×3` `64×64` blocks on RTX 2050 = `3/16` SMs busy and `48/64 = 75%` column fill), `tiled` (`10×3 = 30` CTAs) still outruns `tiled_reg`. The candidate rules remain untouched after holdout inspection.
3. **Phase B7 — FP64 policy unchanged and protected:** The FP64 branch of `select_matmul_mode` (`k <= 16 or min(m,n) < 16 -> naive`; `blk64 >= 64 and min(m,n) > 32 and k >= 512 -> tiled_reg`; else `tiled`) was not altered. On consumer Ampere (`1:64` DP ratio) FP64 `tiled_reg` uses scalar shared-memory staging and saturates ALU/DP pipelines; across prior Stage 1D FP64 holdout testing ([`stage1d-dispatcher-reeval.json`](../benchmarks/results/stage1d-dispatcher-reeval.json)), unconditional FP64 `tiled_reg` regressed aggregate latency by `+25.0%` (`4.8775 ms` vs. `3.9011 ms` oracle), whereas keeping conservative FP64 thresholds held regret to `+1.27%`.
