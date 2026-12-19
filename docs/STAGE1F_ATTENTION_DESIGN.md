# Stage 1F — Fused Tiled Online-Softmax Attention Design & Architecture

**Scope:** Forward-only scaled dot-product attention (`Op.ATTENTION`) targeting FP32 contiguous tensors (`(B, H, S_q, d)` queries, `(B, H, S_k, d)` keys/values, `(B, H, S_q, d)` outputs) for `d ∈ {32, 64, 128}` on `NVIDIA GeForce RTX 2050` (`GA107`, Compute Capability `8.6`, `16` SMs, `48 KB` default static shared memory/block).

---

## 1. Mathematical Formulation (Tiled Online Softmax)

Conventional attention materializes the complete `O(B · H · S_q · S_k)` score and probability tensors in DRAM:

$$
S = \frac{QK^T}{\sqrt{d}}, \qquad P = \operatorname{softmax}(S), \qquad O = PV.
$$

DeepCore's fused kernel partitions queries into row tiles of size $B_r$ (`q_start = blockIdx.x * Br`) and streams key/value tiles of size $B_c$ (`k_start = kt * Bc`) across shared memory while maintaining per-row running state in registers (`m_i`, `l_i`, `o_acc`):

1. **Block score update & numerical guard:** For valid key positions $j$ in tile $t$ (and $j \le i$ when `causal=True`):
   - Compute $m_{\text{block}} = \max_j S_{ij}$ and $m_i' = \max(m_i, m_{\text{block}})$.
   - Compute rescale factor $\alpha = (l_i > 0 \land \operatorname{isfinite}(m_i)) \;?\; \exp(m_i - m_i') : 0$.
   - Compute tile exponentials $p_{ij} = \exp(S_{ij} - m_i')$ for valid keys, $0$ otherwise.
2. **Consistent running normalization & accumulator update:**
   - $O_i' = \alpha O_i + \sum_j p_{ij} V_j$
   - $l_i' = \alpha l_i + \sum_j p_{ij}$, $m_i \leftarrow m_i'$
3. **Final epilogue:** For each query row $i < S_q$:
   - $O_i = (l_i > 0) \;?\; (O_i' / l_i) : 0$.

### Empty & All-Masked Row Policy (`NaN`-Free Guarantee)

- **Empty batch/head/query (`B=0`, `H=0`, or `Sq=0`):** Zero kernel launches (`grid=(0,0)`); returns an empty array of shape `(B, H, Sq, d)`.
- **Zero key/value length (`Sk=0`, all rows masked):** Explicitly writes `0.0f` for all `i < Sq` without entering softmax arithmetic (`0` exponentials, `0` divisions, avoiding `inf - inf` NaNs).
- **Masked positions within a tile:** Tiles whose valid key mask has zero unmasked entries skip the `m_i`/`l_i`/`o_acc` update completely via `has_valid_arr` (`any_valid > 0`), preventing `exp(-inf - (-inf))` NaN generation when all entries in a tile are masked (e.g., upper-triangular tail when `S_k > S_q` or partial diagonal causal tiles).
- **Upper-triangular tile skipping (`causal=True`):** Blocks compute only `max_k_valid = min(min(q_start + Br - 1, Sq - 1) + 1, Sk)` and iterate `kt < ceil(max_k_valid / Bc)`, cutting KV tile work roughly in half when `Sq == Sk`.

---

## 2. RTX 2050 Calibrated Kernel Mapping (`cuda_codegen.py`)

Configured in [`attention_kernel_config`](../src/deepcore/backends/cuda_codegen.py):

| `d` | `(Br, Bc, warps)` | Threads/Block | `sK_T` Bank Mitigation | SMEM Mode & Static SMEM | Registers (`ncu`) | Max Block/SM Limit (`GA107`) |
|---:|---:|---:|---|---|---:|---|
| `32` | `(32, 64, 4)` | `128` | `+4` padding (`sK_T[32][68]`) | Separate `sQ, sK_T, sV`: `22,528 B` (`+1,024 B` driver) | `128` | `3` blocks/SM (`33.3%` max warps) |
| `64` | `(64, 64, 8)` | `256` | XOR swizzle `col ^ (((kd4 >> 2) << 1) & 63)` | Shared `sKV_raw` overlay: `34,816 B` (`+1,024 B` driver) | `128` | `2` blocks/SM (`33.3%` max warps) |
| `128` | `(32, 32, 8)` | `256` | XOR swizzle `col ^ ((kd4 >> 2) & 31)` | Shared `sKV_raw` overlay: `35,328 B` (`+1,024 B` driver) | `80` | `2` blocks/SM (`33.3%` max warps) |

### Key Implementation Details

- **Parallel thread-to-key mapping (`lane = key` for `Bc=32`, `{lane, lane+32}` for `Bc=64`):** Each warp processes `Br / num_warps` query rows (`8` rows/warp at `(64,64,8)` and `(32,64,4)`; `4` rows/warp at `(32,32,8)`). Keeping `Bc` aligned to warp lanes means **`Q · K^T` requires zero warp shuffles**, reserving `__shfl_xor_sync` strictly for row-max / row-sum reductions and `__shfl_sync` for broadcasting `p_ij` during `P · V`.
- **Safe `float4` vectorization:** Because `d ∈ {32, 64, 128}` is divisible by `4`, rows along contiguous `d` use `16`-byte `*reinterpret_cast<const float4*>` (`LDG.E.128`) only when a runtime pointer-alignment check `(reinterpret_cast<unsigned long long>(base) & 15ULL) == 0ULL` passes, falling back to `make_float4` scalar loads on misaligned subviews (e.g., `+4` byte slice views).
- **Scale bit-packing across Python & C++20:** To share one scalar launch schema with [`cpp/deepcore_runner.cpp`](../cpp/deepcore_runner.cpp) (which binds `int` scalar kernel args via `cuLaunchKernel`), [`attention_launch_params`](../src/deepcore/backends/cuda_codegen.py) packs FP32 `scale` as IEEE-754 signed 32-bit `int32` bits and decodes via `__int_as_float(scale_bits)` on device.

---

## 3. Memory Layout, Constraints & DeepCore Integration

- **Supported tensor convention:** Rank-4 C-contiguous FP32 tensors `Q: (B, H, S_q, d)`, `K: (B, H, S_k, d)`, `V: (B, H, S_k, d)`, `O: (B, H, S_q, d)` with trailing contiguous stride `1` along `d`. Non-contiguous strided views are **explicitly rejected** in [`CudaBackend._execute`](../src/deepcore/backends/cuda.py) rather than mis-indexed.
- **Compiler & runtime integration:**
  - IR op `Op.ATTENTION` ([`ir.py`](../src/deepcore/ir.py)) & builder helper `GraphBuilder.attention(...)` ([`builder.py`](../src/deepcore/builder.py)).
  - Exact FP64 NumPy differential oracle ([`evaluate.py`](../src/deepcore/evaluate.py)) preserving the NaN-free zero policy.
  - Shared CUDA codegen and [`attention_launch_params`](../src/deepcore/backends/cuda_codegen.py) consumed identically by [`CudaBackend`](../src/deepcore/backends/cuda.py) and standalone C++20 NVRTC runner [`cpp_runner.py`](../src/deepcore/cpp_runner.py).
  - Existing GEMM kernels, Candidate B FP32 dispatch thresholds, FP64 paths, and Stage 1E `128×64` kernel remain untouched.
