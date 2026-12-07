# v2 Regression Rectification & GP102/GP104 Verification (`ee46715` vs `v1 6d7db93` vs `v2 327c0d4`)

> [!NOTE]
> **Historical Reference:** `v2` (`327c0d4`) has since been superseded by the **`v3` (`e5e44bf`)** rectification release resolving `Q3_K` `MMVQ` `B=1` register occupancy, `MUL_MAT_ID` MoE fusion `STACK:16` spills (`IQ2_XS` / `Q3_K`), and `kpool = 4` QSA sparse-mask compaction. See [v3_p40_moe_qsa_rectification.md](./v3_p40_moe_qsa_rectification.md) for current results.

- **Base Commit:** Upstream `llama.cpp` `ee46715` (`b12927`)
- **v1 Patch Stack (superseded):** `6d7db93` (`10` files, `+1,417 / -19` lines)
- **v2 Patch Stack:** `1a73383`, `782d0dc`, `327c0d4` (`9` files under `ggml/src/ggml-cuda/`, `+1,444 / -6` lines)
- **Test Bench:** NVIDIA GeForce GTX 1070 FE (`GP104`, `sm_61`, `8,107 MiB` usable GDDR5 @ `256 GB/s`, `CUDA_VISIBLE_DEVICES=0`, isolated `< 64 MiB` idle VRAM, `< 55 °C` block starts, CUDA `12.9`, Driver `580.196.07`)
- **Evaluated Configurations:** Both stock community CMake flags (`nommq`: `-DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_CUDA_FA=ON -DGGML_VULKAN=OFF -DGGML_NATIVE=OFF`) and MMQ-forced (`mmq`: adding `-DGGML_CUDA_FORCE_MMQ=ON`)

---

## 1. Root-Cause Findings & Kernel Fixes (`v1 -> v2`)

| Issue | Observed Symptom (`v1`) | Profiler / SASS Root Cause | v2 Fix | Verified Effect |
|---|---|---|---|---|
| **Finding 1 (`B=5..8` 16K quantized-KV)** | `B=5,6` regressed `-5.4%..-6.9%` at `16K` on GTX 1080 Ti; `GP104` `D=128` `nsys` `B=6` `16K` `q4_0` `1,315 -> 1,614 us` (`-22.8%`) | `dp4a_sm61` launched 2 tiles of `<D, 4, 4>` (2 full KV reads, masking off 25%–75% of tile 2) instead of 1 pass of `flash_attn_tile` `cols_per_block=32` | [`fattn.cu`](../patches/0001-cuda-sm_61-native-dp4a-GQA-FlashAttention-batch-1.8-.patch) routes `B=5..8` (`n_kv_eff > 2048`, `D=128` or `Hkv<=2` or `GQA%8==0`) and `D=128 GQA%8==0` (`B<=4`, `n_kv_eff<=512` or `>2048`) to `tile_kernel` | Restores `1.000x` GP102 projection at `16K` `B=5..8` (`q8_0`/`q4_0`) while preserving `B=1..4` `+21.6%..+131.4%` (`1.216x..2.314x`) microbench wins; `UD-Q3_K_XL` `16K` `+3.71%..+39.12%` across `B=1..8` |
| **Non-GQA / Per-Head Mask Bug** | `grid1_nogqa_mh` (`mh=32`) and `grid1_nogqa_1to1` (`B=2`) regressed (`0.658x` / `0.939x`) | `gqa_opt_applies` did not guard the `gqa_ratio == 1` branch against per-head masks (`mask->ne[2] > 1`) or unaligned strides | [`fattn-vec.cuh`](../patches/0001-cuda-sm_61-native-dp4a-GQA-FlashAttention-batch-1.8-.patch) splits `kv_mask_aligned` check and enforces it on `gqa_ratio == 1` | `grid1_nogqa_mh` `0.658x -> 1.003x..1.007x` |
| **Finding 2 (QSA & Sparse KV `16K`)** | Sparse Attention (`D=256, Hkv=2, n_kv_max=2048` @ `16K`, `87.5%` `-INFINITY` mask) regressed on P40 & `D=128` `Hkv=2` (`0.731x..0.940x`) | `flash_attn_ext_dp4a_sm61` loaded & computed every 32-row K/V tile even when all mask entries were `-INFINITY` | [`fattn-dp4a-sm61.cuh`](../patches/0001-cuda-sm_61-native-dp4a-GQA-FlashAttention-batch-1.8-.patch) adds `skip_masked_tiles` (`__syncthreads_and` before loading `K` when `op_params[4] > 0`) plus zero-extra-barrier pre-`V` `__syncthreads_and` skip | Grid 2 `16K` QSA jumped from `0.731x..1.980x` (`v1`) to **`3.240x..17.782x`** (`v2`); `16K` SWA flipped `0.729x..0.949x` -> **`0.999x..2.064x`** |
| **Bonus: `f16` KV Occupancy & `vec` Spills** | `f16` `B=1..6` regressed in Grid 1 (`0.897x..0.994x`); `fattn-vec` added 3 `bf16`/`f16` `STACK` spills & inflated `vec<128,1,Q8_0>` `REG:144 -> 192` | `fattn-tile.cuh` `nblocks: 3 -> 2` cut `f16` occupancy `-33%` without reducing spills (`91` in base vs `91` in v1); `#pragma unroll 4` & `Q_reg` mux hurt upstream `flash_attn_ext_vec` | Reverted `fattn-tile.cuh` completely to `ee46715`; restored upstream `flash_attn_ext_vec` body in `fattn-vec.cuh`; added `D=128 B=1` short dense KV fallback (`<=512`, or `<=1024` for `Hkv<=2`) | Zero new `fattn-vec` spills; `flash_attn_ext_vec<128,1,Q8_0,Q8_0>` back to `REG:144 STACK:0`; `f16` `16K` `batched-bench` `B=1..8` `0.999x..1.165x` |
| **Finding 3 (`Q3_K` MoE `XMAD` Bloat)** | `Inkling-2-Mini` (`Q3_K` `MUL_MAT_ID` `B=3`, `48` passes/tok) regressed `-6%..-9%` on P40 | `lop3-sm61.cuh` `(vh_inv_shifted & 0x04040404u) * 63u` (plus `* 7u` and `* 0xFFu`) compiled to `16`-bit `XMAD`/`XMAD.PSL` chains (`24 -> 42 XMAD`, `2 -> 18 XMAD.PSL`) | Added PTX `mul_pow2_sub1_ptx` (`shl.b32 + sub.u32`) and 16-bit `* 0x0081u` in [`lop3-sm61.cuh`](../patches/0002-cuda-sm_61-add-lop3-unpackers-enable-ncols-1-fusion-.patch) (0 compiler warnings) | `mul_mat_vec_q_moe<Q3_K,2,false>` drops `IDP4A` (`32 -> 16`) with `XMAD=90` (<= base `91`); Grid 3 `Q3_K` `MMID` (`K=2048`, `N=2..8`) hits **`1.005x..1.036x`** |
| **Grid 3 (`Q4_K`/`IQ3_XXS` `N=3` & `B=3` E2E)** | `UD-IQ3_XXS` `2K B=3` `nommq` regressed `-1.46%` (`f16 16K B=3`: `-1.42%`); Grid 3 `Q4_K`/`IQ3_XXS` `N=3` `0.908x`/`0.936x` | `vecdotq.cuh` inline PTX `lop3` inflated `mul_mat_vec_q<Q4_K,3>` (`REG: 79 -> 84`, `6 -> 5` blk/SM) and `<IQ3_XXS,3>` (`REG: 96 -> 102`, `5 -> 4` blk/SM) | Reverted `sm61` `vecdotq.cuh` overrides for `Q4_K`, `Q5_K`, and `IQ3_XXS` (keeping `lop3` in `mmq-few.cu` & `mmq-load-tiles.cuh`) | Restored `REG:79` & `REG:96`; Grid 3 `Q4_K` `N=3` `0.908x -> 1.005x` (`1.022x` warm); `UD-IQ3_XXS` `2K B=3` **`-1.46% -> +1.82%`**, `16K q8_0 B=3` **`+11.02%`** |
| **Grid 3 (`Q6_K` `N=7,8` & `MMID` `J=8,16` Spills)** | `Q6_K` `MM` `N=7,8` regressed (`0.718x / 0.871x`); `IQ3_XXS` `MMID` `N=5..8` regressed (`0.929x..0.949x`); `mmq` `fallback=true` added 16 spills | `sizeof(block_q6_K)=210 B` (2B-aligned) hurts disjoint 8-row `mmq-few-dp4a`; `mmq.cuh` `use_y1_prefetch` ran on `fallback=true` & `J=8,16` (`REG: 61 -> 71`, `4 -> 3` blk/SM) | Removed `Q6_K` from [`mmq-few.cu`](../patches/0002-cuda-sm_61-add-lop3-unpackers-enable-ncols-1-fusion-.patch) `min_ncols` (stays on `MMVQ`); added `!fallback && J >= 24` to `use_y1_prefetch` in [`mmq.cuh`](../patches/0003-cuda-sm_61-use-lop3-unpackers-and-by1-register-prefe.patch); added `GGML_CUDA_CC_IS_NVIDIA(cc)` guard | **0** new/increased spills across all 8,300 CUDA kernels (down from 19 in v1); `IQ3_XXS` `MMID` `N=5..8` flipped `0.929x..0.949x` -> **`1.029x..1.050x`** |

---

## 2. Release Gates 1 & 2 Verification (`327c0d4`)

### Gate 1 — Full-Library Register & Spill Audit (`cuobjdump -res-usage`)
Audited all `.cu.o` objects across both `nommq` (`base=8,160`, `v2=8,300` kernels) and `mmq` (`base=8,160`, `v2=8,300` kernels) builds against upstream `ee46715`:
- **New spilled kernels (`STACK > 0` or `LOCAL > 0`):** **`0`** (both `mmq` and `nommq`).
- **Existing kernels with newly introduced or increased spills vs `ee46715`:** **`0`** (down from **`19`** in `v1`: `3` in `fattn-vec` and `16` in `mmq` `fallback=true`).
- **`flash_attn_ext_dp4a_sm61`:** `72/72` kernels **`STACK:0, LOCAL:0`**, `REG: 95..165`, `SHARED: 2,560..8,704 B`.
- **`mul_mat_q_few_dp4a`:** `18/18` kernels **`STACK:0, LOCAL:0`**, `REG: 72..128`.
- **Key MMVQ occupancy cliffs restored to exact `ee46715` counts:** `mul_mat_vec_q<Q4_K,3>` `REG:79` (`6` blk/SM), `mul_mat_vec_q<IQ3_XXS,3>` `REG:96` (`5` blk/SM), `flash_attn_ext_vec<128,1,Q8_0,Q8_0>` `REG:144` (`3` blk/SM).

### Gate 2 — Backend Ops, WikiText-2 Perplexity & KL-Divergence (`CUDA0`)
- **`test-backend-ops test -b CUDA0`:** **`22409/22409` tests passed (`100%`)**.
- **WikiText-2 Perplexity (`--chunks 6 -c 512 -b 512 -fa on -ctk q8_0 -ctv q8_0 -ngl 99`):**
  - `Qwen3.5-9B-MTP-UD-Q3_K_XL.gguf`: `base = 7.9522 +/- 0.53000` -> `v2 = 7.9522 +/- 0.53000` (all 6 chunks bit-identical: `5.7389, 7.9612, 7.9670, 7.6974, 7.6537, 7.9522`).
  - `Qwen3.5-9B-MTP-UD-IQ3_XXS.gguf`: `base = 8.0845 +/- 0.52798` -> `v2 = 8.0845 +/- 0.52798` (all 6 chunks bit-identical: `5.9815, 8.2806, 8.0620, 7.8778, 7.7173, 8.0845`).
- **KL-Divergence (`Qwen3.5-9B-MTP-UD-IQ3_XXS.gguf`, `--chunks 4 -c 512 -b 512 -fa on -ngl 99`):**
  - **`f16` KV:** `Mean KLD = -0.000001 +/- 0.000000`, `Maximum KLD = 0.000045`, `RMS Δp = 0.001 +/- 0.000 %`, **`Same top p = 100.000 +/- 0.000 %`**.
  - **`q8_0` KV:** `Mean KLD = 0.000000 +/- 0.000000`, `Maximum KLD = 0.000050`, `RMS Δp = 0.001 +/- 0.000 %`, **`Same top p = 100.000 +/- 0.000 %`**.

---

## 3. Gate 3 — `llama-batched-bench` (`nommq`, Stock Community CMake Flags)

Command: `llama-batched-bench -fa on -c 17920 -b <2048|512> -ub 512 -npp <depth> -ntg 128 -npl 1,2,3,4,5,6,7,8 -pps -kvu -ngl 99` (`CUDA0`).

### `Qwen3.5-9B-MTP-UD-IQ3_XXS.gguf` — `q8_0/q8_0` KV (3-Way: `ee46715` vs `v1 6d7db93` vs `v2 327c0d4`)

| Prompt (`npp`) | `B` | Base `tg` (`tok/s`) | `v1` `tg` (`Delta`) | `v2` `tg` (`Delta`) | Base -> `v2` `pp` (`tok/s`) |
|---:|---:|---:|---:|---:|---:|
| 2048 | 1 | 26.88 | 28.94 (`+7.65%`) | **29.14 (`+8.39%`)** | `605.0 -> 610.6` |
| 2048 | 2 | 47.88 | 49.58 (`+3.56%`) | **49.63 (`+3.66%`)** | `614.3 -> 617.2` |
| 2048 | 3 | 61.25 | 60.35 (`-1.46%`) | **62.36 (`+1.82%`)** | `611.5 -> 615.7` |
| 2048 | 4 | 63.06 | 64.86 (`+2.85%`) | **64.34 (`+2.03%`)** | `609.9 -> 614.0` |
| 2048 | 5 | 71.33 | 71.46 (`+0.18%`) | **72.12 (`+1.10%`)** | `607.9 -> 611.8` |
| 2048 | 6 | 72.77 | 74.21 (`+1.98%`) | **73.28 (`+0.70%`)** | `606.2 -> 610.3` |
| 2048 | 7 | 73.50 | 77.27 (`+5.12%`) | **76.85 (`+4.55%`)** | `603.6 -> 608.7` |
| 2048 | 8 | 75.89 | 81.81 (`+7.79%`) | **82.75 (`+9.04%`)** | `602.3 -> 607.1` |
| 8192 | 1 | 25.21 | 27.89 (`+10.63%`) | **27.96 (`+10.93%`)** | `540.0 -> 544.6` |
| 8192 | 2 | 39.79 | 47.42 (`+19.17%`) | **47.44 (`+19.23%`)** | `538.9 -> 541.8` |
| 8192 | 3 | 55.99 | 57.82 (`+3.26%`) | **59.74 (`+6.70%`)** | `536.9 -> 541.2` |
| 8192 | 4 | 58.57 | 62.30 (`+6.37%`) | **61.51 (`+5.02%`)** | `536.7 -> 540.9` |
| 8192 | 5 | 66.31 | 67.81 (`+2.26%`) | **67.78 (`+2.21%`)** | `536.5 -> 541.0` |
| 8192 | 6 | 67.49 | 69.88 (`+3.54%`) | **68.78 (`+1.92%`)** | `535.6 -> 540.5` |
| 8192 | 7 | 69.59 | 74.07 (`+6.44%`) | **73.52 (`+5.64%`)** | `535.5 -> 540.0` |
| 8192 | 8 | 72.11 | 78.63 (`+9.05%`) | **79.46 (`+10.20%`)** | `534.9 -> 540.0` |
| 16384 | 1 | 23.66 | 26.75 (`+13.08%`) | **26.83 (`+13.43%`)** | `470.4 -> 474.2` |
| 16384 | 2 | 32.99 | 45.50 (`+37.92%`) | **45.46 (`+37.81%`)** | `469.9 -> 474.2` |
| 16384 | 3 | 50.88 | 55.11 (`+8.31%`) | **56.49 (`+11.02%`)** | `469.6 -> 474.2` |
| 16384 | 4 | 54.19 | 59.79 (`+10.32%`) | **59.13 (`+9.11%`)** | `469.4 -> 474.1` |
| 16384 | 5 | 61.46 | 63.29 (`+2.98%`) | **63.47 (`+3.27%`)** | `469.4 -> 474.0` |
| 16384 | 6 | 62.83 | 66.27 (`+5.47%`) | **65.42 (`+4.11%`)** | `469.3 -> 474.3` |
| 16384 | 7 | 65.24 | 70.47 (`+8.02%`) | **69.76 (`+6.92%`)** | `469.1 -> 474.2` |
| 16384 | 8 | 67.76 | 75.04 (`+10.74%`) | **75.44 (`+11.33%`)** | `469.1 -> 473.4` |

### `16K` `q4_0/q4_0` & `f16/f16` KV (`UD-IQ3_XXS`) + `16K` `q8_0/q8_0` (`UD-Q3_K_XL`), `nommq`

| `B` | `IQ3_XXS` `q4_0` (`base -> v2`) | `IQ3_XXS` `f16` (`base -> v2`) | `Q3_K_XL` `q8_0` (`base -> v2`) |
|---:|---|---|---|
| 1 | `20.86 -> 27.08` (**`+29.82%`**) | `25.83 -> 27.17` (**`+5.16%`**) | `24.85 -> 27.00` (**`+8.69%`**) |
| 2 | `34.17 -> 45.74` (**`+33.88%`**) | `44.94 -> 44.93` (`-0.02%`) | `33.82 -> 46.66` (**`+37.96%`**) |
| 3 | `52.04 -> 56.59` (**`+8.74%`**) | `56.38 -> 56.42` (`+0.06%`, vs `-1.42%` `v1`) | `52.20 -> 58.14` (**`+11.39%`**) |
| 4 | `55.12 -> 59.18` (**`+7.37%`**) | `58.69 -> 58.92` (`+0.39%`) | `56.98 -> 62.45` (**`+9.60%`**) |
| 5 | `62.06 -> 63.41` (**`+2.18%`**) | `65.60 -> 65.51` (`-0.13%`) | `61.21 -> 63.51` (**`+3.76%`**) |
| 6 | `63.66 -> 65.51` (**`+2.90%`**) | `66.77 -> 66.70` (`-0.10%`) | `65.25 -> 67.75` (**`+3.83%`**) |
| 7 | `66.10 -> 69.74` (**`+5.51%`**) | `69.44 -> 71.61` (**`+3.12%`**) | `68.81 -> 77.89` (**`+13.19%`**) |
| 8 | `68.59 -> 75.70` (**`+10.38%`**) | `71.45 -> 83.23` (**`+16.48%`**) | `70.96 -> 84.54` (**`+19.14%`**) |

---

## 4. Gate 3 — `llama-bench` (`mmq`, `q8_0/q8_0` KV) Across 3 Quantizations

### `UD-Q3_K_XL` & `UD-Q4_K_XL` (`-b 512 -ub 512 -r 3 -fa 1 -ngl 99`)

| Workload | `UD-Q3_K_XL` (`base -> v2`) | Speedup | `UD-Q4_K_XL` (`base -> v2`) | Speedup |
|---|---:|---:|---:|---:|
| `pp512` (`d=0`) | `514.86 -> 512.71` | `0.996x` (`-0.42%`) | `528.25 -> 531.57` | `1.006x` (`+0.63%`) |
| `pp2048` (`d=0`) | `500.15 -> 498.20` | `0.996x` (`-0.39%`) | `514.04 -> 517.17` | `1.006x` (`+0.61%`) |
| `tg128` (`d=0`) | `29.22 -> 29.66` | **`+1.52%`** | `26.60 -> 27.94` | **`+5.05%`** |
| `pp1` (`d=16384`) | `24.78 -> 27.36` | **`+10.40%`** | `22.80 -> 25.70` | **`+12.72%`** |
| `pp2` (`d=16384`) | `33.15 -> 46.12` | **`+39.12%`** | `32.50 -> 45.00` | **`+38.46%`** |
| `pp3` (`d=16384`) | `54.45 -> 61.30` | **`+12.59%`** | `53.55 -> 60.23` | **`+12.48%`** |
| `pp4` (`d=16384`) | `61.85 -> 67.94` | **`+9.84%`** | `62.36 -> 68.81` | **`+10.34%`** |
| `pp5` (`d=16384`) | `67.74 -> 70.25` | **`+3.71%`** | `68.21 -> 70.82` | **`+3.82%`** |
| `pp6` (`d=16384`) | `72.62 -> 75.52` | **`+4.00%`** | `71.66 -> 74.54` | **`+4.02%`** |
| `pp7` (`d=16384`) | `76.93 -> 90.92` | **`+18.19%`** | `76.44 -> 92.78` | **`+21.38%`** |
| `pp8` (`d=16384`) | `80.34 -> 101.05` | **`+25.77%`** | `79.45 -> 100.21` | **`+26.13%`** |
| `tg64` (`d=16384`) | `25.00 -> 27.26` | **`+9.08%`** | `23.10 -> 25.78` | **`+11.60%`** |

### `UD-IQ3_XXS` Depth Sweep (`-b 8 -ub 8 -r 5 -fa 1 -ngl 99`, `q8_0/q8_0` & `q4_0/q4_0` at `d=16384`)

| `p` | `q8_0/q8_0` `d=16384` (`base -> v1 -> v2`) | `v2` Delta | `q4_0/q4_0` `d=16384` (`base -> v1 -> v2`) | `v2` Delta |
|---:|---|---|---|---:|
| 1 | `23.44 -> 26.95 -> 26.72` | **`+13.95%`** | `20.34 -> 27.26 -> 27.22` | **`+33.88%`** |
| 2 | `32.24 -> 44.96 -> 44.38` | **`+37.65%`** | `33.24 -> 45.14 -> 44.99` | **`+35.34%`** |
| 3 | `52.19 -> 57.12 -> 58.17` | **`+11.45%`** | `53.30 -> 57.18 -> 58.52` | **`+9.81%`** |
| 4 | `57.51 -> 64.13 -> 62.77` | **`+9.14%`** | `58.14 -> 63.72 -> 62.63` | **`+7.71%`** |
| 5 | `66.84 -> 70.12 -> 69.65` | **`+4.20%`** | `67.50 -> 70.05 -> 69.69` | **`+3.25%`** |
| 6 | `70.45 -> 74.60 -> 72.75` | **`+3.26%`** | `70.72 -> 74.04 -> 72.87` | **`+3.04%`** |
| 7 | `74.36 -> 79.49 -> 78.22` | **`+5.19%`** | `74.68 -> 78.94 -> 78.33` | **`+4.90%`** |
| 8 | `78.96 -> 86.28 -> 86.53` | **`+9.58%`** | `79.51 -> 85.80 -> 86.76` | **`+9.12%`** |

Plus `tg64` (`-b 512 -ub 512`, `q8_0/q8_0`) on `UD-IQ3_XXS`: `d=2048` `26.56 -> 28.63` (**`+7.81%`**), `d=8192` `25.16 -> 27.73` (**`+10.22%`**), `d=16384` `23.60 -> 26.62` (**`+12.80%`**). (Note: in the unmatched `d=0` run on `UD-IQ3_XXS`, `base` ran at `42 -> 70 C` and `v2` started at `70 -> 73 C`, yielding `-0.44%..-2.37%` across `p=2..7` / `pp512,2048` while still hitting `+13.15%` at `p=8` and `+5.40%` at `tg128`.)

---

## 5. Gate 3 — Exact-Geometry Microbenchmarks & GP102 Projections (`GTX 1080 Ti` / `Tesla P40`)

Measured with `sm61_microbench` directly against `libggml-cuda.so` (`ee46715` vs `v1 6d7db93` vs `v2 327c0d4`) and projected onto GP102 (`GTX 1080 Ti`: `28` SMs @ `1.85 GHz`, `484 GB/s`; `Tesla P40`: `30` SMs @ `1.40 GHz`, `346 GB/s`) using the two-component compute/bandwidth model fitted across `kv = 2K..16K`.

### Grid 1 — `D=128 GQA=4` (`Hq=32, Hkv=8`, `16K` Context)

| `B` | `q8_0` 1070 (`v1 -> v2`) | `q8_0` `1080 Ti` (`v1 -> v2`) | `q8_0` `P40` (`v1 -> v2`) | `q4_0` 1070 (`v1 -> v2`) | `q4_0` `1080 Ti` (`v1 -> v2`) | `q4_0` `P40` (`v1 -> v2`) |
|---:|---|---|---|---|---|---|
| 1 | `0.993x -> 1.025x` | `0.993x -> 1.027x` | `0.993x -> 1.026x` | `1.181x -> 1.216x` | `1.183x -> 1.218x` | `1.179x -> 1.213x` |
| 2 | `1.616x -> 1.573x` | `1.623x -> 1.579x` | `1.604x -> 1.562x` | `2.339x -> 2.314x` | `2.342x -> 2.319x` | `2.316x -> 2.295x` |
| 3 | `1.501x -> 1.526x` | `1.476x -> 1.503x` | `1.548x -> 1.575x` | `1.422x -> 1.393x` | `1.391x -> 1.368x` | `1.474x -> 1.450x` |
| 4 | `1.454x -> 1.512x` | `1.431x -> 1.485x` | `1.502x -> 1.557x` | `1.390x -> 1.386x` | `1.359x -> 1.353x` | `1.441x -> 1.435x` |
| 5 | `0.909x -> 0.974x` | `0.896x -> 1.000x` | `0.929x -> 1.000x` | `0.820x -> 0.962x` | `0.807x -> 1.000x` | `0.846x -> 1.000x` |
| 6 | `0.903x -> 1.002x` | `0.890x -> 1.000x` | `0.923x -> 1.000x` | `0.845x -> 1.006x` | `0.832x -> 1.000x` | `0.871x -> 1.000x` |
| 7 | `0.893x -> 1.004x` | `0.881x -> 1.000x` | `0.914x -> 1.000x` | `0.836x -> 1.005x` | `0.823x -> 1.000x` | `0.862x -> 1.000x` |
| 8 | `0.888x -> 1.002x` | `0.877x -> 1.000x` | `0.910x -> 1.000x` | `0.836x -> 1.006x` | `0.822x -> 1.000x` | `0.861x -> 1.000x` |

- `D=256 GQA=4` (`Hq=16, Hkv=4`, `16K`) stays **`1.286x..3.814x`** (`q8_0`) / **`1.215x..3.942x`** (`q4_0`) on `GTX 1080 Ti`, and **`1.318x..3.695x`** / **`1.262x..3.871x`** on `Tesla P40`.

### Grid 2 (`16K` QSA & SWA, `Hkv=2`, `q8_0`) and Grid 3 (`MUL_MAT` / `MUL_MAT_ID`) Highlights (`GP104`)

| Kernel / Workload | `B` / `N` | `v1` Speedup | `v2` Speedup (`Base -> v2` us) |
|---|---:|---:|---|
| `QSA` `16K` (`D=128, Hkv=2, n_kv_max=2048`) | 1 / 4 / 6 | `0.930x / 0.937x / 0.731x` | **`3.729x / 3.649x / 3.240x`** (`581.0 -> 179.3 us` at `B=6`) |
| `QSA` `16K` (`D=256, Hq=32, Hkv=2`) | 1 / 2 / 6 | `1.980x / 4.309x / 0.913x` | **`8.338x / 17.782x / 3.639x`** (`2044.7 -> 561.8 us` at `B=6`) |
| `SWA` `16K` (`D=128, Hkv=2, win=1024`) | 1 / 2 / 6 | `0.949x / 1.463x / 0.729x` | **`1.385x / 2.064x / 0.999x`** |
| `MUL_MAT` `Q6_K` (`4096x4096`) | 7 / 8 | `0.718x / 0.871x` | **`0.944x / 1.013x`** (routed to `MMVQ`) |
| `MUL_MAT` `Q4_K` (`4096x12288`) | 3 / 7 / 8 | `0.908x / 1.238x / 1.547x` | **`1.005x / 1.292x / 1.560x`** |
| `MUL_MAT_ID` `Q3_K` (`2048x1536`, `E=128`) | 3 / 5 / 8 | `1.020x / 1.003x / 0.993x` | **`1.006x / 1.036x / 1.021x`** |
| `MUL_MAT_ID` `IQ3_XXS` (`2048x1536`, `E=128`) | 5 / 6 / 7 / 8 | `0.929x..0.949x` | **`1.036x / 1.037x / 1.029x / 1.050x`** |
