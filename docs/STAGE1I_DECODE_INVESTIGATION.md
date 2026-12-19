# DeepCore Stage 1I-1 / 1I-2 — Decode Attention Investigation & Research Evidence

Preserves the read-only Stage 1I-1 profiling findings and Stage 1I-2 FlashDecoding (`split-K`) prototype evidence collected against `stage-1h-attention-dispatch` (`040d9fc`) on `NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs, ~112 GB/s peak DRAM).

> **Note:** Experimental prototype measurements are distinct from production implementation. Production integration proceeds in Stage 1I-3A (`causal_offset` IR/plan), Stage 1I-3B (split-K FP32 & FP16-in16 kernels + workspace planning), and Stage 1I-3C (runtime & dispatch integration).

---

## 1. Stage 1I-1 Corrections & Baseline Bottlenecks

Corrections incorporated from engineering review:

1. **FP16 roofline:** For `1x9x1x1291_d128_fp16in16` (`5,810 KB` KV at `112 GB/s`), the theoretical floor is **`~53.1 µs`**. Materialized FP16 cuBLAS (`67.9 µs`) reaches **`~78%`** of peak DRAM bandwidth (not `87%`). FP32 (`11,619 KB`, floor `~106.2 µs`, cuBLAS `121.5 µs`) reaches **`~87%`**.
2. **Speedup ratio range:** Stage 1I-1 fused-vs-materialized ratios span **`1.78×`** (`1x9x1x1291_d128_fp16in32`: `215.2 / 121.1`) to **`6.40×`** (`1x5x1x769_d64_tf32`: `158.8 / 24.8`), not `3.0×–6.4×`.
3. **Python overhead attribution:** `ev_alloc - cg_fus` is a difference between two execution paths, not a direct measurement of pure Python overhead. Separately instrumented host-dispatch/event timing is required before attributing the full delta to Python.

Why existing `deepcore_attn` loses on `S_q = 1` decode:

- **Zero DRAM-byte savings at `S_q = 1`:** Intermediate score vector `1 × S_k` (`2.5–3 KB`) fits in L2 cache. `dram__bytes_read.sum` matches the materialized cuBLAS pipeline (`2,013,952 B` vs `1,992,960 B` for `1x5x1x769_d64_fp32`).
- **CTA underutilization:** Grid `(1, B*H)` launches `5–16` CTAs on `16` SMs (zero split-K across `S_k`), leaving up to `69%` of SMs idle.
- **Query-tile waste & serial barriers:** Reuses `B_r = 32/64` tiles (`96.9%–98.4%` zero-padded query rows) while looping sequentially across `8–81` KV tiles with `__syncthreads()` per tile.

---

## 2. Causal Semantics Audit

Existing `evaluate.py` and `cuda_codegen.py` mask with local 0-based `k_idx <= q_idx`:

- Square causal prefill (`S_q == S_k`): works as expected.
- Rectangular causal (`S_q = 1, S_k = 769`): `q_idx = 0` attends only to key `0` (masks `1..768`).
- Incremental KV-cache decoding: **cannot** be represented without an explicit offset.

Stage 1I-3A design: optional `causal_offset: int | None = None`:

- `None`: preserves existing local-index causal semantics and bit-identical Stage 1F/1G 8-arg CUDA source.
- `0`: explicit zero offset (9-arg offset-aware path).
- `> 0`: mask `k_idx <= q_idx + causal_offset` with 64-bit validation `0 <= causal_offset <= INT32_MAX - (sq - 1)` (when `sq > 0`).

---

## 3. Candidate Architecture Comparison

| Candidate | Verdict | Rationale |
| --- | --- | --- |
| **A. Single-query SIMT vector (`split=1`)** | Reject | Still CTA-starved (`5–9` CTAs on `16` SMs); loses to cuBLAS on all tested shapes and loses to tiled TC on `fp16_in16`. |
| **B. Single-query Tensor Core (`mma.sync`)** | Reject | Wastes `15/16` (`93.75%`) of M rows on a memory-bandwidth-bound problem. |
| **C. Split-K / FlashDecoding SIMT vector** | **Advance** | `grid=(num_splits, B*H)`, `block=128`, `Q` in registers, zero `__syncthreads()` in KV loop, `~2 KB` SMEM, partial `(m_p, l_p, O_p)` workspace (`O(B*H*num_splits*(d+2))` floats), lightweight merge kernel. |

Numerically stable merge across active partitions (`l_p > 0`):
\[
m = \max_p m_p,\quad \alpha_p = e^{m_p - m},\quad l = \sum_p \alpha_p l_p,\quad O = \frac{1}{l}\sum_p \alpha_p O_p
\]

---

## 4. Prototype Experimental Results (`scratch/exp_1i2_decode.py`, RTX 2050, CUDA Graph `k_reps=20`, 30 replays)

### Correctness (`180/180` checks vs FP64 NumPy, `splits ∈ {1,2,4,8,16}`)
- **`0` unexpected failures** across `d ∈ {32, 64, 128}`, primes (`517, 769, 1291, 4099`), `S_k = 0/1`, `causal_offset ∈ {0, S_k//2, S_k-1}`, `align = 1` misaligned pointers, `std=50`, `[1e-4, 1e4]`, subnormals (`1e-5`), FTZ (`2e-8`), `65,518`, and expected `65,520` FP16 overflow (`128/128` non-finite).

### FP32 SIMT (`fp32_simt` vs FP32 cuBLAS — matching I/O dtype & computation precision)

| Shape (`S_q=1`) | Base (µs) | cuBLAS (µs) | `s1` (µs) | Best Split-K (µs) | vs Base | vs cuBLAS | Eff. BW | Workspace / Merge |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `2x8x1x512_d32` | `60.1` | `25.4` | `70.7` | `s8`: `23.5` | `2.56×` | `1.08×` | `89.2 GB/s` | `17.0 KB` / `1.9 µs` |
| `1x5x1x769_d64` | `152.6` | `25.7` | `145.6` | `s16`: `24.0` | `6.36×` | `1.07×` | `82.0 GB/s` | `20.6 KB` / `3.5 µs` |
| `2x8x1x1024_d64` | `214.0` | `84.8` | `206.9` | `s8`: `82.1` | `2.61×` | `1.03×` | `102.2 GB/s` | `33.0 KB` / `2.2 µs` |
| `1x9x1x1291_d128` | `372.1` | `124.0` | `276.9` | `s8`: `115.8` | `3.21×` | `1.07×` | `102.7 GB/s` | `36.6 KB` / `2.7 µs` |
| `1x4x1x2048_d128` | `573.8` | `89.2` | `426.0` | `s8`: `82.6` | `6.95×` | `1.08×` | `101.6 GB/s` | `16.2 KB` / `2.7 µs` |
| `1x4x1x4096_d128` | `1132.5` | `186.8` | `834.9` | `s16`: `159.2` | `7.12×` | `1.17×` | `105.4 GB/s` | `32.5 KB` / `3.4 µs` |
| `2x8x1x2048_d128` | `555.1` | `350.7` | `428.8` | `s4`: `313.5` | `1.77×` | `1.12×` | `107.0 GB/s` | `32.5 KB` / `2.5 µs` |
| `1x8x1x128_d64_short` | `26.0` | `10.9` | `16.1` | `s8`: `6.1` | `4.26×` | `1.79×` | `86.1 GB/s` | `16.5 KB` / `2.6 µs` |

### FP16 I/O + FP32 Accum (`fp16_in16` vs FP16 `cublasGemmStridedBatchedEx`, matching I/O dtype)

| Shape (`S_q=1`) | Base (µs) | FP16 cuBLAS (µs) | `s1` (µs) | Best Split-K (µs) | vs Base | vs cuBLAS | Eff. BW | Workspace / Merge |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `2x8x1x512_d32` | `33.7` | `16.2` | `60.2` | `s8`: `14.3` | `2.35×` | `1.13×` | `73.1 GB/s` | `17.0 KB` / `2.7 µs` |
| `1x5x1x769_d64` | `68.1` | `14.8` | `85.1` | `s16`: `14.2` | `4.80×` | `1.05×` | `69.4 GB/s` | `20.6 KB` / `2.9 µs` |
| `2x8x1x1024_d64` | `102.1` | `48.3` | `189.8` | `s8`: `44.2` | `2.31×` | `1.09×` | `94.9 GB/s` | `33.0 KB` / `2.7 µs` |
| `1x9x1x1291_d128` | `206.5` | `69.6` | `248.7` | `s8`: `60.9` | `3.39×` | `1.14×` | `97.7 GB/s` | `36.6 KB` / `2.7 µs` |
| `1x4x1x2048_d128` | `321.9` | `48.7` | `394.5` | `s16`: `44.7` | `7.19×` | `1.09×` | `93.7 GB/s` | `32.5 KB` / `3.3 µs` |
| `1x4x1x4096_d128` | `676.5` | `91.8` | `792.8` | `s16`: `84.1` | `8.05×` | `1.09×` | `99.8 GB/s` | `32.5 KB` / `3.3 µs` |
| `2x8x1x2048_d128` | `326.7` | `184.0` | `416.6` | `s4`: `160.6` | `2.03×` | `1.15×` | `104.5 GB/s` | `32.5 KB` / `2.6 µs` |
| `1x8x1x128_d64_short` | `12.3` | `8.3` | `15.6` | `s8`: `6.1` | `2.00×` | `1.36×` | `42.7 GB/s` | `16.5 KB` / `2.6 µs` |

*Partition scaling:* Target `B * H * num_splits ≈ 4–5 × SM_count` (`64–80` CTAs on RTX 2050's `16` SMs).

---

## 5. Nsight Compute Before / After (`1x9x1x1291_d128`, `s8`, `--clock-control none --cache-control none`)

| Metric | Baseline (`fp16_in16_tc`) | Split-K `fp16` (`s8`) | Split-K `fp32` (`s8`) | Merge (`fp32`/`fp16`) |
| --- | ---: | ---: | ---: | ---: |
| `launch__grid_size` | `9` | `72` | `72` | `9` |
| `launch__registers_per_thread` | `127` | `39` | `39` | `34` |
| `launch__shared_mem_per_block_static` | `21,760 B` | `2,080 B` | `2,080 B` | `0 B` |
| `launch__local_mem_per_thread` | `0` | `n/a` | `n/a` | `n/a` |
| `sm__warps_active.avg.pct_of_peak_sustained_active` | `8.41%` | `39.49%` | `38.55%` | `8.86%` |
| `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed` | `22.54%` | `89.98%` | `94.79%` | `7.10%` / `7.29%` |
| `gpu__time_duration.sum` | `257.2 µs` | `63.9 µs` | `116.8 µs` | `2.94 µs` |
| `dram__bytes_read.sum` | `5,981,824 B` | `5,956,224 B` | `11,905,664 B` | `9,216 B` / `11,520 B` |
| `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio` | `0.46` | `0.25` | `0.37` | `0.00` |
| `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio` | `0.06` | `0.00` | `0.00` | `0.00` |
| `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio` | `1.06` | `13.95` | `37.88` | `2.75` / `2.74` |

> **Metric caveat:** `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed` is not itself a direct DRAM-controller bandwidth counter. Stage 1I-3B/1I-4 should verify `dram__throughput.avg.pct_of_peak_sustained_elapsed` alongside bytes transferred and paired bootstrap CIs before claiming final DRAM saturation.

---

## 6. Known Scope & Precision Limitations

- `TF32` and `FP16-in32` decode keep existing kernels until explicit operand-conversion paths are implemented and validated.
- `FP16` overflow at `65,520` remains an IEEE-754 half-precision boundary.
- Single-sample prototype medians near `1.03×–1.08×` vs cuBLAS require randomized paired bootstrap CIs in Stage 1I-3/1I-4 before promotion claims.
- All measurements apply strictly to `NVIDIA GeForce RTX 2050` (`sm_86`, 16 SMs).
