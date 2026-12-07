# NVIDIA Pascal (`sm_61` / GTX 1070) `llama.cpp` Optimization Technical Dossier

- **Hardware Target:** NVIDIA GeForce GTX 1070 Founders Edition (`GP104`, Compute Capability `6.1` / `sm_61`, `8,107 MiB` usable / `8,192 MiB` GDDR5 @ `256 GB/s`, `65,536` 32-bit registers/SM, `96 KB` shared memory/SM, `48 KB`/block static shared cap, `4` warp schedulers/SM, native `__dp4a` / `IDP4A` and `lop3.b32` / `LOP3.LUT`, `1:64` FP16 throughput, no Tensor Cores, no `cp.async`)
- **Toolchain & Evidence Basis:** Linux CUDA Toolkit `12.9` (`nvcc`, Driver `580.196.07` where `nvprof --metrics` errors `4212:27`, so kernel evidence relies on `nsys`, `cuobjdump -res-usage`, `cuobjdump -sass`, `ptxas`, `test-backend-ops`, `llama-perplexity`, `llama-bench`, and `llama-server`)
- **Codebase Base & Stack:** Upstream `llama.cpp` commit `ee46715` (`b12927`) -> current **v3** commits `935c77e`, `2d14824`, `e5e44bf` (`9` files under `ggml/src/ggml-cuda/`, `+1,476 / -10` lines; exported as [`0001..0003`](../patches/) and equivalent [`combined-sm61-ee46715-to-e5e44bf.patch`](../patches/combined-sm61-ee46715-to-e5e44bf.patch))
- **Primary Evaluation Models (`Qwen3.5-9B-MTP` hybrid Gated-DeltaNet + 8 gated-attention layers, `D = 256`, `gqa_ratio = 4`):**
  - `Qwen3.5-9B-MTP-UD-Q4_K_XL.gguf` (`5.70 GiB` reported by `llama-bench`, `5.8 GiB` on disk) + `mmproj-Qwen3.5-9B-MTP-F16.gguf` (`876 MiB` CPU-offloaded `--no-mmproj-offload`)
  - `Qwen3.5-9B-MTP-UD-Q3_K_XL.gguf` (`4.87 GiB`)
  - `Qwen3.5-9B-MTP-UD-IQ3_XXS.gguf` (`3.99 GiB`, `3.0625 bpw`)

---

## 1. Pascal (`sm_61`) Architectural Mechanics Governing This Campaign

1. **Register-File Granularity & Occupancy Cliffs (128-thread / 4-warp blocks):**
   On `GP104`, each SM has `65,536` 32-bit registers allocated in `256`-register chunks per warp (`4` warps/block = `1,024` registers per step across the block). Practical occupancy steps for a 128-thread block are:
   - `<= 96 regs/thread`: `5 blocks/SM` (`20 warps/SM`, `49,152` regs)
   - `<= 128 regs/thread`: `4 blocks/SM` (`16 warps/SM`, `65,536` regs)
   - `<= 168 regs/thread`: `3 blocks/SM` (`12 warps/SM`, `64,512` regs)
   - `<= 255 regs/thread`: `2 blocks/SM` (`8 warps/SM`, `65,280` regs)
   Register inflation or unrolling across the `128`- or `168`-reg boundary immediately drops an entire block/SM (`-25%` to `-33%` warps in flight to hide ~400-cycle GDDR5 latency) or spills to local stack (`STACK > 0`).
2. **FP16 1:64 Penalty & Baseline FlashAttention Fallback:**
   Upstream `llama.cpp` routes small-batch quantized KV FlashAttention on `sm_61` through FP16 dequantization (`dequantize_block_q8_0_f16` + `flash_attn_tile` on `pp4`, and `flash_attn_ext_vec` on `B = 1..2`), losing both INT8 `dp4a` compute density (`4` MACs/instruction) and extra DRAM round-trips.
3. **Zero L1/Shared Async Copy (`no cp.async`) & GDDR5 Row-Buffer Sensitivity:**
   Data movement from global memory into shared memory stages through architectural GPRs (`LDG -> STS`), directly competing with compute accumulators and `dequant` temporaries for the `128`- / `168`-reg budget.
4. **Boost 3.0 Thermal Clock Sensitivity:**
   Sustained `llama-bench` / `nsys` runs raise GTX 1070 core temperatures from `23..48 C` up to `70..76 C`, trimming Pascal Boost clocks slightly on long continuous suites. All formal A/B passes verified `< 64 MiB` `CUDA0` idle start and monitored die temperature (`< 85 C` hard stop).

---

## 2. Current Commit Stack & Kernel Changes (`ee46715..e5e44bf`)

All changes live cleanly in `ggml/src/ggml-cuda/` across 3 atomic commits exported in `../patches/` (`0001..0003`, or single-diff equivalent `combined-sm61-ee46715-to-e5e44bf.patch` — apply one method only):

### Patch `0001` (`935c77e`): Native `dp4a` GQA FlashAttention (`B = 1..8`), Sparse QSA Compaction & Spill Fix
Files: `ggml/src/ggml-cuda/fattn-dp4a-sm61.cuh` (`+415`), `fattn-vec.cuh` (`+59`), `fattn.cu` (`+59/-5`)
- Added `flash_attn_ext_dp4a_sm61<D, ncols1, ncols2, type_K, type_V, use_logit_softcap, use_sparse>` (`__launch_bounds__(128, 2)`, `D in {128, 256}`, `type_K, type_V in {Q8_0, Q4_0, Q4_1}`).
- **Query quantization once into registers:** Uses `KV_smem` at kernel entry via `quantize_q8_1_to_shared<float2, WARP_SIZE>` and holds `Q_i32[cpw][...]` + `Q_ds[cpw][...]` permanently in registers.
- **Compressed shared-memory staging (`2,560..8,704 B`/block) & Sparse QSA Mask Compaction (`v3`):** Stages `nbatch_fa = 32` raw quantized `K` rows (then reuses `KV_smem` for `V` if `!same_kv`) with zero FP16 KV dequantization buffer (`need_f16_K = false`, `need_f16_V = false` on supported paths). In **`v3`**, replaced `v2`'s per-tile `skip_masked_tiles` (`__syncthreads_and` before `K` + serialized `maskh`) with upstream sparse-mask compaction (`use_sparse = true`, extending `ggml_cuda_flash_attn_ext_compact_mask` cleanly from `ncols1 in {1, 8}` to `{1, 2, 4, 8}` via `compact_mask_kernel_t` when `int64_t(ncols1) * n_kv_max <= n_kv / 2`), computing only the `~2,048` selected `kpool = 4` / `kpool = 1` rows (`4.19x..22.67x` on `16K` QSA, `1.41x..2.20x` on disjoint `B = 6` masks).
- **K (`Q * K^T`) INT8 `dp4a` paths:**
  - `Q8_0` (`vec_dot_fattn_vec_KQ_q8_0`): pure `int8x4` `__dp4a` directly on `K_q8_0` and `Q_i32` (`vec_dot_q8_0_q8_1_impl<float, 1>`).
  - `Q4_0` (`vec_dot_fattn_vec_KQ_q4_0`): in-register nibble shift/mask (`(v >> shift) & 0x0F0F0F0F`) followed by `__dp4a`, folding the `-8` unsigned nibble zero point algebraically once per block via `d_K * (sumi * Q_ds.x - (8 / QI8_1) * Q_ds.y)`.
- **V (`P * V`) accumulation:** Because softmax weights `p = expf(...)` are scalar FP32 probabilities and `V` is contiguous along `D`, `V` is unpacked 4 elements at a time in registers (`dequantize_V<type_V, float, 4>`) and accumulated in FP32 `VKQ` registers (avoiding `sm_61`'s `1:64` FP16 throughput).
- **Dispatch (`fattn.cu` & `fattn-vec.cuh`, `v3`-guarded):** Extends `BEST_FATTN_KERNEL_VEC` dispatch on `cc == GGML_CUDA_CC_DP4A` up to `Q->ne[1] <= 8` (`B = 1..8`) when `D in {128, 256}` and `K/V in {Q8_0, Q4_0, Q4_1}`, selecting `(ncols1, ncols2)` across `(1,4), (2,4), (4,4), (2,2), (4,2), (4,1)`, while routing dense `!use_sparse` `B = 5..8` (`n_kv_eff > 2048` on `D = 128`, `Hkv <= 2`, or `GQA % 8 == 0`) and `D = 128, GQA % 8 == 0` (`B <= 4`, `n_kv_eff <= 512 || > 2048`) to `BEST_FATTN_KERNEL_TILE` (`cols_per_block = 32`, 1 KV pass), enforcing `kv_mask_aligned` on `gqa_ratio == 1`, falling back to stock `flash_attn_ext_vec` for dense `D = 128, B = 1` short KV (`<= 512`, or `<= 1024` for `Hkv <= 2`), and leaving `fattn-tile.cuh` and internal `flash_attn_ext_vec` untouched (`0` new `fattn-vec` spills).
- **Verified Effect (`v1 nsys B=4, d=4096` across `8,216` matched FA instances):**
  - `dequantize_block_q8_0_f16` (`16,432` calls, `920.34 ms`): **eliminated (`0` calls)**; total FA GPU time cut nearly in half (`1,899.73 -> 951.24 ms`, **`1.997x`**).

### Patch `0002` (`2d14824`): `lop3.b32` Bit-Unpackers, Dense `ncols = 1` Fusion, and `mul_mat_q_few_dp4a`
Files: `ggml/src/ggml-cuda/lop3-sm61.cuh` (`+215`), `vecdotq.cuh` (`+8`), `fusion.cu` (`+3/-2`), `mmq-few.cu` (`+661/-2`)
- **`lop3-sm61.cuh` & `vecdotq.cuh`:** Compile-time `eval_lop3` (`static_assert`-checked PTX `lop3.b32` truth tables), `lop3_and_or`, `lop3_select`, PTX `mul_pow2_sub1_ptx` (`shl.b32 + sub.u32` replacing `* 63u`, `* 7u`, `* 255u` `XMAD` chains) and 16-bit `* 0x0081u`. **`v3`** retains `lop3-sm61.cuh` inside `mmq-few.cu` and `mmq-load-tiles.cuh`, uses only single-op `lop3_and_or` in `vec_dot_q5_K_q8_1_impl_vmmq` (`41 -> 40`, `76 -> 72`, `87 -> 85`, MoE `64 -> 60` regs), and preserves exact upstream `MMVQ` register counts on `Q3_K`, `Q4_K`, `Q6_K`, `IQ3_XXS`, and `IQ3_S` (`Q3_K MMID N=1` `0.918x -> 0.997x`).
- **`fusion.cu` (`line 165`):** Restricted `sm_61` fusion strictly to `!(cc < GGML_CUDA_CC_VOLTA && (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc != GGML_CUDA_CC_DP4A || tensor->op != GGML_OP_MUL_MAT))` — enabling `ncols_dst == 1` dense RMSNorm/GLU fusion on Pascal while keeping `GGML_OP_MUL_MAT_ID` unfused so `mul_mat_vec_q_moe<*, 2, true>` never hits `STACK: 16` spills (`IQ2_XS`, `Q3_K`, `IQ3_*`, `IQ2_*`, `IQ1_M`, `TQ2_0`).
- **`mmq-few.cu` (`GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DP4A`):** Added `mul_mat_q_few_dp4a<type, max_ncols>` (`max_ncols in {4, 8}`, `__launch_bounds__(128, 4)`, `0 B` static shared weight/activation tiling) dispatched via `ggml_cuda_mmq_few_min_ncols`:
  - `min_ncols = 7`: `Q3_K, Q4_K, Q5_K` (`ne00 >= 4 * QK_K`; `210 B` 2B-aligned `Q6_K` stays on `MMVQ`)
  - `min_ncols = 8`: `Q8_0, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS` (`ne00 >= 4 * QK_K`)

### Patch `0003` (`e5e44bf`): MMQ `lop3.b32` Tile Unpackers & `by1` Register Prefetch
Files: `ggml/src/ggml-cuda/mmq-load-tiles.cuh` (`+20`), `mmq.cuh` (`+36/-1`)
- Added `lop3-sm61.cuh` helpers in `mmq-load-tiles.cuh` (`unpack_scales_q3_K`, `IQ3_XXS`, `IQ3_S`).
- Added `__CUDA_ARCH__ == 610` register prefetch (`use_y1_prefetch`) in `mmq.cuh` (`!fallback && J >= 24 && type != GGML_TYPE_Q2_K && type != GGML_TYPE_IQ4_XS`), preloading `by1` into `y1_reg` before `vec_dot(tile_x, tile_y, sum, 0)` while eliminating all `16` `fallback=true` `STACK` spills and protecting `J = 8, 16` MoE `MUL_MAT_ID` occupancy (`4` blocks/SM).

---

## 3. Critical Negative Experiments & Ablations

Understanding what *regressed* on `sm_61` was as important as what improved:

### Ablation A (`iter2_mmvq_fusion`): `mmvq.cu` `(j, i) -> (i, j)` Loop Swap Inflates Registers & Hurts `pp4`
- **Hypothesis:** Swapping the `mmvq.cu` inner reduction/column loops from `(j, i)` to `(i, j)` would reuse loaded weight `x` blocks across `j = 0..ncols-1` activation columns at `ncols = 2..8`.
- **Observed Result:**
  - Register count jumped for multi-column MMVQ:
    - `Q4_K` (`type12`, `ncols=4`): `95 -> 102` regs; (`ncols=8`): `128 -> 148` regs (dropping occupancy from 4 blocks/SM to 3 blocks/SM)
    - `Q3_K` (`type11`, `ncols=8`): `167 -> 195` regs (dropping from 3 blocks/SM to 2 blocks/SM)
  - `pp4 @ d2048` regressed immediately across all three models:
    - `UD-Q4_K_XL`: `74.24` (swapped) vs `75.20 tok/s` (reverted; `pp4 @ d0`: `71.97 -> 74.72`)
    - `UD-Q3_K_XL`: `71.01` (swapped) vs `74.39 tok/s` (reverted; `-3.38 tok/s` loss)
    - `UD-IQ3_XXS`: `66.87` (swapped) vs `69.59 tok/s` (reverted)
- **Conclusion:** Reverted the `mmvq.cu` loop swap; kept `ncols_dst == 1` fusion + `lop3` unpackers, restoring full `pp4` gains.

### Ablation B (`iter2_mmq_few`): `mul_mat_q_few_dp4a` vs `MMVQ` Batch Crossover at `B = 7..8`
- **Hypothesis:** Replacing MMVQ across `B = 2..8` with register-streamed `mul_mat_q_few_dp4a` (`2` blocks/SM vs `4` blocks/SM, `min_ncols = 2`) would dominate all speculative batches.
- **Observed Result:**
  - At `B = 2..5` (`pp=2..5 @ d2048`), global dispatch (`min_ncols = 2` or `min_ncols = 5`) crushed performance because `mul_mat_q_few_dp4a` assigns `g = tid / 4` (8 disjoint weight rows/warp, 4 threads/row) and has lower arithmetic amortization than MMVQ's coalesced `x` reads:
    - `UD-Q4_K_XL pp2`: `48.51` (MMVQ) -> `32.72 tok/s` (`dp4a-few`, `-32.5%`)
    - `UD-Q4_K_XL pp4`: `76.60` (MMVQ) -> `63.63 tok/s` (`dp4a-few`, `-17.0%`)
    - `UD-IQ3_XXS pp5`: `80.77` (MMVQ) -> `63.67 tok/s` (`dp4a-few`, `-21.2%`)
  - Raising occupancy to `__launch_bounds__(128, 4)` (`<= 128` regs = 4 blocks/SM) and sweeping `B = 4..8` revealed the exact crossover:
    - `UD-Q4_K_XL pp7 @ d2048`: `94.79` (MMVQ) vs **`98.22` (`dp4a-few`, `+3.6%`)**; `pp8`: `94.60` -> **`106.91` (`+13.0%` vs iter2 MMVQ; `+15.2%` vs baseline `92.81`)**.
    - `UD-Q3_K_XL pp7 @ d2048`: `91.50` (MMVQ) vs **`100.69`**; `pp8`: `94.09` -> **`112.05` (`+21.8%` vs baseline `92.00`)**.
    - `UD-IQ3_XXS pp7 @ d2048`: `88.92` (MMVQ) vs `88.57` (crossover marginal at `7`); `pp8`: `90.15` -> **`96.13` (`+8.8%` vs baseline `88.38`)**.
- **Conclusion:** Set per-type `min_ncols = 7` for `Q3_K..Q6_K` and `8` for `Q8_0, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS`, making `B = 1..8` strictly monotonic.

### Ablation C (`iter3_mmq`): `#pragma unroll` on `k01` in `mmq-vec-dot.cuh` Spills `J = 64` Prefill
- **Hypothesis:** Full `#pragma unroll` on `k01` in `mmq-vec-dot.cuh` would tighten SASS scheduling inside large-batch `mul_mat_q` prefill kernels (`pp512`, `pp2048`).
- **Observed Result:**
  - Unrolling pushed `J = 64` `mul_mat_q` instantiations over their `128`-reg `__launch_bounds__` cap into `STACK` spills, causing severe prefill regressions (`pp512` vs baseline):
    - `UD-Q4_K_XL pp512`: `538.44 -> 488.98 tok/s` (`-9.2%`)
    - `UD-Q3_K_XL pp512`: `510.18 -> 501.01 tok/s` (`-1.8%`)
    - `UD-IQ3_XXS pp512`: `617.49 -> 443.48 tok/s` (`-28.2%`)
- **Conclusion:** Reverted `#pragma unroll` on `k01` immediately. Keeping only `mmq-load-tiles.cuh` `lop3` unpackers + `mmq.cuh` `use_y1_prefetch` restored zero spills (`STACK:0`) across all 132 active `mul_mat_q` instantiations and lifted all three models cleanly past baseline (`pp512/pp2048`: `UD-Q4_K_XL 540.36/526.60`, `UD-Q3_K_XL 514.74/502.98`, `UD-IQ3_XXS 623.36/607.47` in the standalone `iter3_mmq` run).

### Ablation D (`iter4_fattn_split_smem`): Splitting `K_smem + V_smem` (`4 -> 2` Barriers/Tile) Shows Clean `B = 1` vs `B = 4` Split
- **Motivation & Design:** Inside `ggml/src/ggml-cuda/fattn-dp4a-sm61.cuh`, single-buffered `KV_smem` (`8,704 B` at `Q8_0 D=256`, `4,608 B` at `Q4_0 D=256`) executes **four** `BAR.SYNC 0x0` barriers per 32 KV rows (`K load -> BAR -> KQ -> BAR -> V load -> BAR -> VKQ -> BAR`). Splitting into disjoint `K_smem` + `V_smem` (`17,408 B`/block for `Q8_0`, `9,216 B`/block for `Q4_0`) allows back-to-back `K` + `V` loads before Barrier #1 and removes both mid-loop barriers (`4 -> 2` `BAR.SYNC`s per tile). Because `4 * 17,408 B = 69,632 B <= 98,304 B/SM` (96 KB) and `V` lands directly in `V_smem` before `KQ` starts (avoiding `17` live `V` regs/thread across `KQ` that would breach the `128`/`168`-reg occupancy cliffs), **occupancy stayed identical** on all `softcap = 0` shapes (`B=1,2`: `<= 128` regs = 4 blocks/SM; `B=3..8`: `<= 168` regs = 3 blocks/SM; `STACK:0`, `4466/4466` FA tests passing):

  | Shape (`D, nc1, nc2`, `softcap=0`) | KV | `6d7db93` Single (`REG / SHM`) | Split `K+V` (`REG / SHM`) | Occupancy |
  |---|---|---:|---:|---|
  | `256, 1, 4` (`B=1`, `cpw=1`) | `q8_0` | `114 / 8,704 B` | `111 / 17,408 B` | 4 blocks/SM (`<= 128`) |
  | `256, 1, 4` (`B=1`, `cpw=1`) | `q4_0` | `108 / 4,608 B` | `102 / 9,216 B` | 4 blocks/SM (`<= 128`) |
  | `256, 2, 4` (`B=2`, `cpw=2`) | `q8_0` | `125 / 8,704 B` | `125 / 17,408 B` | 4 blocks/SM (`<= 128`) |
  | `256, 4, 4` (`B=4..8`, `cpw=4`) | `q8_0` | `153 / 8,704 B` | `154 / 17,408 B` | 3 blocks/SM (`<= 168`) |
  | `256, 4, 4` (`B=4..8`, `cpw=4`) | `q4_0` | `162 / 4,608 B` | `163 / 9,216 B` | 3 blocks/SM (`<= 168`) |

- **Matched Temperature A/B Outcome (`48->70 C` vs `49->70 C`, full table in [`iter4_split_smem_ablation.md`](../benchmarks/iter4_split_smem_ablation.md)):**
  - **Isolated `nsys` (`UD-Q4_K_XL`, `q8_0/q8_0`, `-b 4 -ub 4 -d 16384 -p 0 -n 32 -r 2`):**
    - `B = 1` (`<256, 1, 4>`, `520` calls): `371,093.2 -> 361,536.0 ns` (**`+2.64%` faster**).
    - `B = 4` (`<256, 4, 4>`, `32,768` calls): `334,024.5 -> 346,902.7 ns` (**`-3.71%` slower**).
  - **End-to-End `llama-bench` (`d = 16384, 32768`, `-b 512 -ub 512`):**
    - `tg64` (`B = 1`): `-0.07%` to **`+0.50%`** (`q8_0 d=32768 tg64`: `23.93 -> 24.05 tok/s`).
    - `pp2`: `+0.14%..+0.43%`; `pp8`: `-0.41%..+0.31%`.
    - `pp4` (`<256, 4, 4>`): consistent small slowdown across all 4 depth/KV points (`q4_0 d=16k/32k`: `-1.06% / -1.25%`; `q8_0 d=16k/32k`: `-0.39% / -1.80%`).
- **Interpretation & Decision:** Cutting two barriers helps latency-starved `B = 1` (`cpw = 1`, tiny `KQ` phase) by `+2.64%`, whereas at `B = 4` (`cpw = 4`), `4x` more `IDP4A`/softmax compute already covers latency across single-buffer barriers while back-to-back `17.4 KB` `LDG` bursts + `52.2 KB/SM` shared footprint hurt `<256, 4, 4>` by `-3.71%`. Reverted `fattn-dp4a-sm61.cuh` back to `6d7db93` single-buffered `KV_smem`. Note: if desired in future work, splitting ONLY `cpw == 1` (`B = 1`) via `if constexpr` is a natural micro-refinement suggested by this ablation.

---

## 4. Initial v1 Qualification Summary (`6d7db93`, Historical Baseline Reference)

- **Register / Spill Cleanliness:** Zero spills (`STACK:0, LOCAL:0`) across all `72` `flash_attn_ext_dp4a_sm61` (`REG: 93..162`, `SHARED: 2,560..8,704 B`), `18` `mul_mat_q_few_dp4a` (`REG: 72..128`, `SHARED: 0 B`), `132` active `mul_mat_q` (`REG: 64..128`), and `271` non-MoE `mul_mat_vec_q` (`REG: 32..174`).
- **Backend Unit Tests (`test-backend-ops` on `CUDA0`):** `FLASH_ATTN_EXT` `4466/4466`, `SWIGLU` `36/36`, `GEGLU` `36/36`, `MUL_MAT` `2845/2845` (`100%` pass).
- **Non-CUDA Benignness (Mixed `CUDA 61 + Vulkan + CPU` Release Build):** `Vulkan0` (`pp512` `1,391.02 -> 1,389.93 tok/s`, `tg64` `67.25 -> 68.10 tok/s`) and `CPU` (`embeddinggemma` `pp512` `1,568.56 -> 1,724.77 tok/s`) confirmed regression-free alongside full `Vulkan0`, `CPU`, and `CUDA0` `test-backend-ops` passes.
- **Perplexity Parity (short 6-chunk check, `3,072` tokens @ `c=512, b=512`, `fa=on, q8_0/q8_0`):**
  - `UD-Q4_K_XL`: `4.7172 +/- 0.30336` -> `4.7172 +/- 0.30336` (`|Delta| = 0.000000`)
  - `UD-IQ3_XXS`: `4.8221 +/- 0.30942` -> `4.8221 +/- 0.30942` (`|Delta| = 0.000000`)
- **`64K`-Configured Window + CPU `mmproj` + `draft-mtp` VRAM-Fit Smoke Check:**
  `UD-Q4_K_XL` + `mmproj-Qwen3.5-9B-MTP-F16.gguf` (`--no-mmproj-offload`) + `--ctx-size 65536 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2` loaded cleanly at `7,335 MiB / 8,192 MiB` (`52 C`), peaked at `7,357 MiB / 8,192 MiB` (`57 C`) during one short uncached request (`40` prompt + `96` generated tokens, `cache_n = 0`) at **`43.91 tok/s`** (`60/68` draft accepted = `88.24%`, mean len `2.76`), and freed cleanly to `7 MiB`. This verified allocation headroom with a `64K` window configured rather than sustained decode with `64K` filled (filled-context `llama-bench` decode was measured up to `d=16384` in Phase 4 and `d=32768` in Iteration 4).
- **Headline Throughput vs. Request Latency (Full Matrix in [`phase4_comparison.md`](../benchmarks/phase4_comparison.md)):**
  - Single-token decode `tg=128` (`d=0`): `+1.7%` (`UD-Q3_K_XL`), `+4.7%` (`UD-Q4_K_XL`), `+7.1%` (`UD-IQ3_XXS`).
  - Long-context decode `tg=64 @ d=16384` (`q8_0`): `+9.1%..+13.1%`; `tg=64 @ d=8192` (`q4_0`): `+15.0%..+19.3%`.
  - Isolated speculative verify microbatch `pp=2 @ d=16384`: **`+38.9%` to `+40.0%`** (`32.28 -> 44.96` on `UD-Q4_K_XL`, `32.90 -> 46.06` on `UD-Q3_K_XL`, `32.23 -> 44.75` on `UD-IQ3_XXS`).
  - Batch `pp=8` (`mul_mat_q_few_dp4a`): `+14.7%..+25.4%` on `UD-Q4_K_XL` and `UD-Q3_K_XL` (`d=2048..16384`), `+6.8%..+8.7%` on `UD-IQ3_XXS`.
  - Single-request `draft-mtp` `llama-server` (`r=1`, `cache_prompt: false`):
    - `ctx4k_greedy` (`5,255` prompt + `192` generated tokens): `UD-Q3_K_XL (n=2)` `33.82 -> 36.19 tg tok/s` (**`+7.0%`** `tg`, `17.84s -> 17.35s` = **`+2.8%`** request wall speedup); `UD-IQ3_XXS (n=3)` `25.94 -> 29.79 tg tok/s` (**`+14.9%`** `tg`, `17.75s -> 16.66s` = **`+6.5%`** request wall speedup).
    - Because FP32 reduction reordering shifts borderline greedy choices (`DIFF!` on all greedy server runs) and draft acceptance (`+-5..7` pp), several single-shot `short_temp07` (`n-max=2`) and `UD-Q3_K_XL (n-max=3)` cases ran slower (`0.933x..0.993x` `tg`, `0.935x..0.994x` wall).

---

## 5. `v2` (`327c0d4`) & `v3` (`e5e44bf`) Rectification Summary (`9` files `+1,476 / -10`)

Across `v2` (`1a73383`, `782d0dc`, `327c0d4`) and the `v3` follow-up (`935c77e`, `2d14824`, `e5e44bf`) triggered by the twin-Tesla-P40 (`GP102`) re-test, all GP102/GP104 hazards are eliminated and new/increased spills across all `8,304` CUDA kernels are reduced to **`0`** in both `MMQ=ON` and `MMQ=OFF` builds (full matrices in [`v2_regression_rectification.md`](../benchmarks/v2_regression_rectification.md) and [`v3_p40_moe_qsa_rectification.md`](../benchmarks/v3_p40_moe_qsa_rectification.md)):

1. **FlashAttention (`935c77e`):** Replaced `v2`'s per-tile `skip_masked_tiles` scan (`16K B=1 kpool=4` QSA regressed `-20.86%` on P40 because each 32-row tile spans `8` 4-token pools and paid a 5th `__syncthreads`) with upstream sparse-mask compaction (`use_sparse = true`, extending `ggml_cuda_flash_attn_ext_compact_mask` cleanly to `ncols1 in {1, 2, 4, 8}` via `compact_mask_kernel_t` when `ncols1 * n_kv_max <= n_kv / 2`), achieving **`4.19x..22.67x`** on `16K kpool=4` QSA (`1.41x..2.20x` on disjoint `B=6` masks) and fixing `8K B=6` (`D=128`) `0.820x -> 1.000x`; retains `!use_sparse` `B=5..8` (`n_kv_eff > 2048`) `BEST_FATTN_KERNEL_TILE` routing, `!gqa_opt_applies` per-head mask guard, dense `D=128 B=1` short-KV fallback, and untouched `fattn-tile.cuh` / `flash_attn_ext_vec`.
2. **Quantized ALU, Fusion & `mmq-few` (`2d14824`):** Reverted `vecdotq.cuh` `sm61` `MMVQ` overrides on `Q3_K`, `Q6_K`, and `IQ3_S` (retaining only single-op `lop3_and_or` in `vec_dot_q5_K_q8_1_impl_vmmq`), restoring exact `ee46715` `MMVQ` occupancy (`Q3_K MMID N=1` `0.918x -> 0.997x`, `Q3_K N=1` `REG:82`, `Q4_K N=3` `REG:79`, `IQ3_XXS N=3` `REG:96`); restricted `fusion.cu` on `sm_61` strictly to `tensor->op == GGML_OP_MUL_MAT` (`ncols_dst == 1` dense) so `GGML_OP_MUL_MAT_ID` MoE never hits `mul_mat_vec_q_moe<*, 2, true>` `STACK:16` spills (`IQ2_XS MMID_GLU N=5` `0.892x -> 1.004x`); kept `mul_pow2_sub1_ptx` in `lop3-sm61.cuh`, `GGML_CUDA_CC_IS_NVIDIA(cc)` in `mmq-few.cu`, and `210 B` `Q6_K` on `MMVQ`.
3. **MMQ Prefetch (`e5e44bf`):** Gated `use_y1_prefetch` in `mmq.cuh` with `!fallback && J >= 24`, removing all `16` `fallback=true` stack spills and flipping `J=8,16` `IQ3_XXS` `MUL_MAT_ID` (`N=5..8`) from `0.929x..0.949x` to **`1.029x..1.050x`**.
4. **Gate 1–3 Summary (`e5e44bf`) & `B=1` `GP102` Roofline Note:** `0` new/increased spills across `8,304` kernels (`dp4a_sm61` `72/72` `STACK:0`, `flash_attn_mask_to_sparse_indices` `7/7` `STACK:0`, `mmq_few_dp4a` `18/18` `STACK:0`); `48/48` `verify_sparse` pass; `test-backend-ops` `22,409/22,409` pass on `CUDA0`; bit-exact WikiText-2 PPL (`7.9522` on `UD-Q3_K_XL`, `8.0845` on `UD-IQ3_XXS`); `Mean KLD` `-0.000001` (`f16` KV) / `0.000000` (`q8_0` KV) with `100.000%` same top-p; `llama-batched-bench` (`nommq`, `16K`, `q8_0/q8_0`) `+2.88%..+37.24%` (`UD-Q3_K_XL`) and `+2.86%..+36.73%` (`UD-IQ3_XXS`) across `B=1..8`; `llama-bench` (`mmq`) positive on all rows across `UD-Q3_K_XL` and `UD-Q4_K_XL` (`+1.8%..+4.9%` `tg128`, `+9.0%..+11.4%` `16K tg64`, `+38.1%..+38.6%` `16K pp2`, `+26.1%..+26.3%` `16K pp8`). Pure `B = 1` weight streaming at `~2–4 FLOP/byte` on `GP102` / multi-P40 remains ~bandwidth-neutral (`1.00x`).

---

## 6. Credits & Acknowledgments

- **Author & Validation Lead:** Kenneth Perry
- **Lead Architectural & Planning Agent:** Gemini 4 Carbon (microarchitectural analysis, ablation design, qualification criteria, and review)
- **Execution & Prototyping Subagents:** Gemini 4 Hydrogen (CUDA kernel authoring, `cuobjdump`/`nsys` telemetry loops, and benchmark execution)
- **Upstream Base:** `llama.cpp` / `The ggml authors` (`ggml-cuda` under the MIT License)
