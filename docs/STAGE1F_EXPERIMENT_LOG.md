# Stage 1F — Kernel Engineering Experiment Log (`Exp 0`–`Exp 5`)

All experiments ran on `NVIDIA GeForce RTX 2050` (`GA107`, CC `8.6`, `16` SMs, `4 GB` VRAM, Windows 11, `CuPy 14.2.0`, `NumPy 2.5.5`, `ncu 2026.4.1.0`) against an independent **FP64 NumPy reference** and an unfused **Materialized Reference** (`cublasSgemmStridedBatched` for `Q·K^T` and `P·V` + custom warp softmax).

---

## Summary Table

| Exp | Change Tested | Artifact | `d=32, S=1024` CG | `d=64, S=1024` CG | `d=128, S=1024` CG | Outcome & Diagnosis |
|---:|---|---|---:|---:|---:|---|
| **`Exp 0`** | Materialized `cuBLAS` + warp softmax | [`stage1f-exp0-baseline.json`](../benchmarks/results/stage1f-exp0-baseline.json) | `3,038.8 µs` | `3,192.8 µs` | `3,961.4 µs` | Allocates `128 MiB` `S+P` (`512 MiB` @ `S=2048`) |
| **`Exp 1`** | Naive 1-thread/row (`Br=32, Bc=32`, `32` thr/blk) | [`stage1f-exp1-basic.json`](../benchmarks/results/stage1f-exp1-basic.json) | `2,530.8 µs` (`1.20×`) | `6,121.6 µs` (`0.52×`) | `50,487.9 µs` (`0.08×`) | **`0 B` temp**, but `163–168` regs -> `128 B` local spill (`8.3%` occ) |
| **`Exp 2`** | Warp-parallel rows + shuffle inside `Q·K^T` (`8` warps) | [`stage1f-exp2-warp.json`](../benchmarks/results/stage1f-exp2-warp.json) | `9,695.3 µs` (`0.31×`) | `12,440.4 µs` (`0.26×`) | `19,759.0 µs` (`0.20×`) | Eliminated spills (`64–80` regs, `0 B` local), **rejected**: `Q·K^T` inner-loop shuffles bottleneck |
| **`Exp 2B`** | Key-parallel lanes (`lane=key`), shuffles only in softmax | [`stage1f-exp2b-warp.json`](../benchmarks/results/stage1f-exp2b-warp.json) | `3,325.3 µs` (`0.91×`) | `5,540.1 µs` (`0.58×`) | `9,506.4 µs` (`0.42×`) | **`5.31×` faster** than `Exp 1` at `d=128`; exposed SMEM bank conflicts on `sK[lane][kk]` |
| **`Exp 3`** | `float4` (`LDG.E.128`) + transposed `sK_T[D][Bc+4]` + padding | [`stage1f-exp3-mem.json`](../benchmarks/results/stage1f-exp3-mem.json) | `2,635.5 µs` (`1.15×`) | `3,746.5 µs` (`0.85×`) | `6,935.3 µs` (`0.57×`) | **`1.26×–1.48×` faster** than `Exp 2B`; beats `Exp 0` across all `d=32` |
| **`Exp 4`** | Controlled sweep `Br ∈ {16,32,64} × Bc ∈ {16,32,64}` | [`stage1f-exp4-tiles.json`](../benchmarks/results/stage1f-exp4-tiles.json) | **`2,076.2 µs`** (`32,64,w4`) | **`2,819.4 µs`** (`64,64,w8`) | **`7,240.4 µs`** (`32,32,w8`) | `d=64 (64,64,w8)` overtakes `Exp 0` (`1.13×–1.17×`); `d=128` >32 tiles hit `48 KB` SMEM ceiling |
| **`Exp 4B`** | XOR-swizzled `sK_T[D][Bc]` bank-conflict elimination | [`stage1f-exp4b-swizzle.json`](../benchmarks/results/stage1f-exp4b-swizzle.json) | `2,203.4 µs` *(regressed `0.94×`)* | **`2,773.4 µs`** (`1.15×`) | **`6,249.7 µs`** (`1.16×` vs unswz) | Kept for `d=64, 128` (`-92.9%` to `-98.7%` bank conflicts in NCU); kept `+4` pad for `d=32` |
| **`Exp 5`** | Causal mask (`j <= i`) + upper-triangular tile skip | [`stage1f-exp5-causal.json`](../benchmarks/results/stage1f-exp5-causal.json) | **`1,187.0 µs`** (`2.26×`) | **`1,619.1 µs`** (`1.77×`) | **`3,392.5 µs`** (`1.07×`) | `12/12` edge/prime causal checks passed (`max_abs_err <= 1.2e-7`); wins at `d=128 S=1024,2048` in CG |

---

## Rejected Optimizations & Root Causes

1. **`Exp 2` (Splitting `d` inside warp for `Q·K^T` dot products):** Executing `5` `__shfl_xor_sync` warp reductions per key per query row across `Bc=32` keys added massive shuffle serialization at `d=32` and `d=64`, slowing `d=32 S=1024` from `2,531 µs` (`Exp 1`) to `9,695 µs`. Fixed in `Exp 2B` by mapping keys across lanes (`lane = key`).
2. **`Bc = 16` half-warp pairs (`Exp 4`):** Splitting each warp into two `16`-thread half-warps (`16,16`, `32,16`, `64,16`) caused register pressure with `+32 B` local spills at `4`-warp configs and half the `K`-tile reuse per `sQ` load (`0.28×–0.83×` vs. `Exp 0`). Rejected.
3. **`d = 128` large tiles (`(32,64)`, `(64,32)`, `(64,64)`):** Exceed RTX 2050's `49,152 B` per-block static shared-memory hardware cap (`51,712 B`, `52,224 B`, and `68,608 B` respectively) even with `sK_T`/`sV` union reuse. Rejected as hardware-infeasible without dynamic opt-in + extra spilling.
4. **XOR swizzling on `d = 32` (`Exp 4B`):** On `d=32, (32,64,w4)`, XOR address math (`((kk >> 2) << 2) & 63`) regressed `S=512` (`534 -> 551 µs`, `0.97×`) and `S=1024` (`2,076 -> 2,203 µs`, `0.94×`) because integer bit-shift ALU outweighed `sK_T` padding overhead when `sK_T` fits alongside `sQ` and `sV` (`22,528 B`). Kept simple `+4` padding for `d=32`.

---

## Numerical Correctness (`Exp 2`)

From [`stage1f-exp1-basic.json`](../benchmarks/results/stage1f-exp1-basic.json) (`19/19` cases) and [`stage1f-exp5-causal.json`](../benchmarks/results/stage1f-exp5-causal.json) (`12/12` causal cases):

- **All standard, prime, non-square, and partial-tile shapes (`S ∈ {1, 17, 65, 131, 333, 513, 1024}`, `d ∈ {32, 64, 128}`):** `max_abs_error <= 9.69e-8`, `mean_abs_error <= 1.06e-8`, `0 / N` failed elements against FP64 NumPy (`rtol=2e-4, atol=2e-4`).
- **Extreme logit scaling (`Q ~ N(±40, 5)`, raw logits `~3200` before softmax):** Both `cuBLAS` FP32 (`6.12e-4` to `1.15e-3`) and fused FP32 (`4.14e-4` to `6.57e-4`) differ slightly from FP64 NumPy due to FP32 dot-product ULP rounding entering `expf`, while agreeing with each other to **`4.77e-7`** (`100%` finite, zero NaNs).
- **Empty & all-masked dims (`B=0`, `H=0`, `Sq=0`, `Sk=0`):** Exact bitwise match (`max_abs_error = 0.0`) with zero NaNs.
