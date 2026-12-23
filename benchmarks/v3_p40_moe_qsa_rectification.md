# v3 Rectification: P40 MoE Fusion Spills, Q3_K MMVQ Occupancy & kpool=4 QSA Sparse Compaction (`ee46715` vs `v2 327c0d4` vs `v3 e5e44bf`)

> [!NOTE]
> **Historical `ee46715` (`v3`) report:** The patch stack in [`patches/`](../patches/) has since been rebased and re-verified on upstream `llama.cpp` **`868803eb`** (`2026-12-23`, **v4 `81b49b9`**). See [`v4_rebase_868803eb.md`](./v4_rebase_868803eb.md) for current `868803eb` Gate 1–4 results.

- **Base Commit:** Upstream `llama.cpp` `ee46715` (`b12927`)
- **v2 Patch Stack (superseded):** `1a73383`, `782d0dc`, `327c0d4`
- **v3 Patch Stack (historical, superseded by v4 `81b49b9` on `868803eb`):** `935c77e`, `2d14824`, `e5e44bf` (`9` files under `ggml/src/ggml-cuda/`, `+1,476 / -10` lines)
- **Test Bench:** NVIDIA GeForce GTX 1070 FE (`GP104`, `sm_61`, `8,107 MiB` usable GDDR5 @ `256 GB/s`, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`, isolated `< 64 MiB` idle VRAM, `< 55 °C` block starts, `<= 74 °C` peak, CUDA `12.9`, Driver `580.196.07`)
- **Evaluated Configurations:** Both stock community CMake flags (`nommq`: `-DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_CUDA_FA=ON -DGGML_VULKAN=OFF -DGGML_NATIVE=OFF`) and MMQ-forced (`mmq`: adding `-DGGML_CUDA_FORCE_MMQ=ON`)

---

## 1. Root-Cause Findings & `v3` Fixes (`v2 327c0d4 -> v3 e5e44bf`)

A follow-up re-test of `v2` (`327c0d4`) on a twin-Tesla-P40 (`2× GP102`, `-ctk q8_0 -ctv q8_0`) rig reported three remaining defects despite `v2` fixing `Qwen4-35B-A3B` (`IQ4_XS` Live `-10.48% -> +1.06%`): `Inkling` (`Q3_K` MoE) still showed `-6.49%` `tg128` (`-4.17%` Live), `16K` long-context `B=1` QSA regressed `-20.86%`, and `Qwen3.8-Flash-Next` (`IQ2_XS`) showed negative Live samples (`-0.7% / -2.4% / -9.0% / -10.1%`). Full `cuobjdump`, GGUF metadata, and `sm61_microbench` triage proved three concrete code/dispatch causes:

| Issue | Observed Symptom (`v2`) | Profiler / GGUF / SASS Root Cause | `v3` Fix (`e5e44bf`) | Verified Effect (`GP104`) |
|---|---|---|---|---|
| **Defect 1 (`Inkling` `Q3_K` MoE `B=1` & `MMID N=1`)** | `Q3_K` `tg128` `-6.49%` on P40; `grid3` `MMID Q3_K N=1` `81.08 -> 88.33 us` (`0.918x`) | `mul_mat_vec_q_moe` only runs for `has_ids && ncols_dst > 1`; `B=1` runs `mul_mat_vec_q<type,1>` (`nwarps=2`). `sm61_q3_k_s8x4`, `sm61_q6_k_s8x4`, and `sm61_negate_pos_s8x4_nibble` in `vecdotq.cuh` pushed `Q3_K ncols=1` `REG:82 -> 92` (`11 -> 10` blk/SM), `Q6_K ncols=1 fused` `REG:56 -> 62` (`18 -> 16` blk/SM), and `IQ3_S ncols=2,8` `96 -> 100` (`5 -> 4`) / `168 -> 172` (`6 -> 5`) | [`vecdotq.cuh`](../patches/0002-cuda-sm_61-add-lop3-unpackers-enable-dense-ncols-1-f.patch): Removed `sm61` `MMVQ` overrides on `Q3_K`, `Q6_K`, and `IQ3_S`, keeping only single-op `lop3_and_or` inside `vec_dot_q5_K_q8_1_impl_vmmq` (`41 -> 40`, `76 -> 72`, `87 -> 85`, MoE `64 -> 60` regs) while retaining `lop3-sm61.cuh` in `mmq-few.cu` & `mmq-load-tiles.cuh` | Restores exact `ee46715` `MMVQ` register counts everywhere (`Q3_K`, `Q4_K`, `Q6_K`, `IQ3_XXS`, `IQ3_S`); `grid3` `Q3_K MMID N=1` recovers **`0.918x -> 0.997x`** (`81.08 -> 81.33 us`) |
| **Defect 2 (`Flash-Next` `IQ2_XS` & MoE Fusion Spills)** | `Flash-Next` (`IQ2_XS`) Live `-0.7%..-10.1%`; `p40_mmid_glu` `IQ2_XS N=5` `0.892x`, `Q3_K N=3` `0.944x` | `fusion.cu:165` (`cc != GGML_CUDA_CC_DP4A`) unintentionally enabled `GGML_OP_MUL_MAT_ID` (`gate + up + SwiGLU`) fusion on `sm_61`. `mul_mat_vec_q_moe<type, 2, true>` had **`STACK: 16` register spills** on `IQ2_XS` (`17`), `Q3_K` (`11`), `IQ2_XXS`, `IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ1_M`, and `TQ2_0` (only `IQ4_XS` `Qwen4` was spill-free `REG:69 STACK:0`) | [`fusion.cu`](../patches/0002-cuda-sm_61-add-lop3-unpackers-enable-dense-ncols-1-f.patch): Restricted `sm_61` fusion strictly to `GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DP4A && tensor->op == GGML_OP_MUL_MAT` (`ncols_dst == 1` dense) | Eliminates all `MUL_MAT_ID` fusion `STACK:16` spills while preserving dense `B=1` fusion (`tg128 +1.8%..+4.9%`); `IQ2_XS MMID_GLU N=5` recovers **`0.892x -> 1.004x`** |
| **Defect 3 (`16K B=1` QSA `kpool = 4` Probe `-20.86%`)** | `16K B=1` QSA (`2,048` selected out of `16,384`) regressed `-13.62%` (`v1`) -> `-20.86%` (`v2`) on P40; `D=128 kpool=4` `0.709x..0.950x` in `p40_v3` | `Qwen3.8-Flash-Next` / `Qwen4` GGUFs use `attention.compress_ratios = 4` (`kpool = 4`, `512 × 4` tokens). Each 32-row tile spans `8` pools, so `66%–100%` of tiles had `>= 1` live pool, defeating `v2`'s `skip_masked_tiles` while paying a **5th `__syncthreads` barrier/tile** + serialized pre-`K` `maskh` read | [`fattn-dp4a-sm61.cuh`](../patches/0001-cuda-sm_61-native-dp4a-GQA-FlashAttention-batch-1.8-.patch) & [`fattn.cu`](../patches/0001-cuda-sm_61-native-dp4a-GQA-FlashAttention-batch-1.8-.patch): Replaced scan-and-skip with upstream sparse-mask compaction (`use_sparse = true`, extending `ggml_cuda_flash_attn_ext_compact_mask` cleanly from `ncols1 in {1,8}` to `{1,2,4,8}` via `compact_mask_kernel_t` when `ncols1 * n_kv_max <= n_kv / 2`) | Reads/computes only the `~2,048` active rows (`64` dense tiles vs `512`, `4` barriers/tile); `16K kpool=4` QSA hits **`4.19x..22.67x`** (`1.41x..2.20x` even on disjoint `B=6` masks); `8K B=6` (`D=128`) recovers `0.820x -> 1.000x` |

---

## 2. Release Gates 1 & 2 Verification (`e5e44bf`)

### Gate 1 — Full-Library Register & Spill Audit (`cuobjdump --gpu-architecture sm_61 -res-usage`)
Audited all `.cu.o` objects across both `nommq` (`base=8,160`, `v3=8,304` kernels) and `mmq` (`base=8,160`, `v3=8,304` kernels) builds against upstream `ee46715`:
- **New spilled kernels (`STACK > 0` or `LOCAL > 0`):** **`0`** (`nommq` and `mmq`).
- **Existing kernels with newly introduced or increased spills vs `ee46715`:** **`0`** (`nommq` and `mmq`).
- **`flash_attn_ext_dp4a_sm61` (including `use_sparse = true`):** `72/72` kernels **`STACK:0, LOCAL:0`**, `max_reg = 171`.
- **`flash_attn_mask_to_sparse_indices` (`ncols1 in {1,2,4,8}`, `oob in {false,true}`):** `7/7` kernels **`STACK:0, LOCAL:0`**, `max_reg = 67`.
- **`mul_mat_q_few_dp4a`:** `18/18` kernels **`STACK:0, LOCAL:0`**, `max_reg = 128`.
- **`mmvq.cu.o` diff vs `ee46715`:** Only `Q5_K` (`ggml_type 13`) differs (`41 -> 40`, `72 -> 71`, `76 -> 72`, `87 -> 85`, `108 -> 106`, `115 -> 113`, MoE `64 -> 60`); all other `MMVQ` kernels (`Q3_K`, `Q4_K`, `Q6_K`, `IQ3_XXS`, `IQ3_S`) match `ee46715` register/stack usage 100%.

### Gate 2 — Sparse Compaction Unit Tests, Backend Ops, WikiText-2 PPL & KL-Divergence (`CUDA0`)
- **`verify_sparse` (`sm61_microbench --filter verify_sparse`):** **`48/48` PASS (`0` FAIL)** across `B in {1, 2, 3, 4, 6, 8}`, `KV in {Q8_0, Q4_0}`, `D in {128, 256}`, `n_kv_max in {2033, 2048}`, `streams in {1, 2}`, `sinks in {0, 1}`, shared and disjoint `kpool = 4` masks (`NMSE ~2.2e-10..2.3e-10` on `Q8_0`, `~3.0e-7..3.8e-7` on `Q4_0`).
- **`test-backend-ops test -b CUDA0`:** **`22409/22409` tests passed (`100%`)**.
- **WikiText-2 Perplexity (`--chunks 6 -c 512 -b 512 -fa on -ctk q8_0 -ctv q8_0 -ngl 99`):**
  - `Qwen3.5-9B-MTP-UD-Q3_K_XL.gguf`: `base = 7.9522 +/- 0.53000` -> `v3 = 7.9522 +/- 0.53000` (exact match).
  - `Qwen3.5-9B-MTP-UD-IQ3_XXS.gguf`: `base = 8.0845 +/- 0.52798` -> `v3 = 8.0845 +/- 0.52798` (exact match).
- **KL-Divergence (`Qwen3.5-9B-MTP-UD-IQ3_XXS.gguf`, `--chunks 4 -c 512 -b 512 -fa on -ngl 99`):**
  - **`f16` KV:** `Mean KLD = -0.000001 +/- 0.000000`, `Maximum KLD = 0.000045`, `RMS Δp = 0.001 +/- 0.000 %`, **`Same top p = 100.000 +/- 0.000 %`**.
  - **`q8_0` KV:** `Mean KLD = 0.000000 +/- 0.000000`, `Maximum KLD = 0.000050`, `RMS Δp = 0.001 +/- 0.000 %`, **`Same top p = 100.000 +/- 0.000 %`**.

---

## 3. Gate 3 — 3-Way Targeted P40 / QSA / MoE Microbenchmarks (`p40_v3`, `nommq`)

Measured directly against `libggml-cuda.so` (`ee46715` vs `v2 327c0d4` vs `v3 e5e44bf`) on `CUDA0` (`51 -> 51 °C`):

### `16K` `kpool = 4` QSA (`q8_0` KV, `n_kv_max = 2048`) & `8K B = 6` Dispatch Boundary

| Shape (`D, Hq, Hkv`, Mask Mode) | `B` | `Base` (`us`) | `v2` (`us`, vs Base) | `v3` (`us`, vs Base) |
|---|---:|---:|---:|---:|
| `D=256, Hq=16, Hkv=2` (`qsa_kp4_s32`) | 1 | `732.17` | `383.67` (`1.908x`) | **`81.17` (`9.020x`)** |
| `D=256, Hq=16, Hkv=2` (`qsa_kp4_rnd`) | 2 | `1,400.50` | `372.83` (`3.756x`) | **`93.17` (`15.032x`)** |
| `D=256, Hq=16, Hkv=2` (`qsa_kp4_rnd_disj`) | 3 / 6 | `794.50` / `1,198.33` | `582.00 (1.365x)` / `1,099.00 (1.090x)` | **`254.67 (3.120x)` / `544.00 (2.203x)`** |
| `D=256, Hq=24, Hkv=2` (`Flash-Next`, `s32`) | 1 / 2 | `719.17` / `1,818.67` | `524.33 (1.372x)` / `597.00 (3.046x)` | **`96.50 (7.453x)` / `131.50 (13.830x)`** |
| `D=256, Hq=24, Hkv=2` (`rnd_disj`) | 3 / 6 | `1,242.83` / `1,589.33` | `859.83 (1.445x)` / `1,670.67 (0.951x)` | **`370.83 (3.351x)` / `759.33 (2.093x)`** |
| `D=256, Hq=32, Hkv=2` (`s32` / `rnd`) | 2 | `3,461.67` / `3,293.00` | `810.17 (4.273x)` / `675.33 (4.876x)` | **`152.67 (22.674x)` / `152.83 (21.547x)`** |
| `D=256, Hq=32, Hkv=2` (`rnd_disj`) | 6 | `2,032.67` | `2,202.33` (`0.923x`) | **`955.50` (`2.127x`)** |
| `D=128, Hq=16, Hkv=2` (`s32`) | 1 / 4 / 8 | `235.00` / `403.33` / `579.67` | `257.00 (0.914x)` / `439.83 (0.917x)` / `817.50 (0.709x)` | **`51.17 (4.593x)` / `96.33 (4.187x)` / `165.50 (3.503x)`** |
| `D=128, Hq=16, Hkv=2` (`rnd_disj`) | 3 / 6 | `404.83` / `577.33` | `426.17 (0.950x)` / `763.67 (0.756x)` | **`204.50 (1.980x)` / `409.67 (1.409x)`** |
| `D=128, Hq=16, Hkv=2` (`kv=8192 rnd`) | 6 | `323.20` | `394.30` (`0.820x`) | **`323.10` (`1.000x`)** |

### MoE `MMID` + `SwiGLU` & `grid3` `Q3_K` Recovery

| Workload | `N` | `Base` (`us`) | `v2` (`us`, vs Base) | `v3` (`us`, vs Base) |
|---|---:|---:|---:|---:|
| `MMID_GLU IQ2_XS` (`K=2560, M=640, E=128, U=10`) | 4 / 5 / 6 | `40.70` / `50.50` / `110.20` | `42.70 (0.953x)` / **`56.60 (0.892x)`** / `110.40 (0.998x)` | **`40.70 (1.000x)` / `50.30 (1.004x)` / `110.30 (0.999x)`** |
| `MMID_GLU Q3_K` (`K=2048, M=1536, E=128, U=8`) | 1 / 2 / 4 | `19.60` / `33.50` / `63.80` | `19.70 (0.995x)` / `34.20 (0.980x)` / `65.40 (0.976x)` | **`19.20 (1.021x)` / `33.40 (1.003x)` / `63.60 (1.003x)`** |
| `grid3 MMID Q3_K` (`K=2048, M=1536, E=128, U=8`) | 1 | `81.08` | **`88.33 (0.918x)`** | **`81.33 (0.997x)`** |
| `grid3 MMID Q3_K` (`K=768, M=2048, E=128, U=8`) | 1 / 4 | `79.75` / `198.58` | `83.50 (0.955x)` / `208.25 (0.954x)` | **`80.58 (0.990x)` / `197.58 (1.005x)`** |
| `grid3 MM Q3_K` (`K=4096, M=4096/12288`) | 7 / 8 / 8L | `150.44` / `165.06` / `475.20` | `119.75 (1.256x)` / `121.38 (1.360x)` / `321.40 (1.479x)` | **`123.31 (1.220x)` / `124.81 (1.322x)` / `331.10 (1.435x)`** |

---

## 4. Gate 3 — Thermally Matched End-to-End Benchmarks (`CUDA0`, `< 55 °C` Starts)

### `llama-batched-bench` (`nommq`, Stock Community CMake Flags, `16K`, `q8_0/q8_0` KV)

Flags: `-t 8 -fa on -c 17920 -b 512 -ub 512 -npp 16384 -ntg 128 -npl 1,2,3,4,5,6,7,8 -pps -kvu -ngl 99 -ctk q8_0 -ctv q8_0`.
Block thermals: `UD-Q3_K_XL` `base 36->73 °C` vs `v3 53->74 °C`; `UD-IQ3_XXS` `base 51->74 °C` vs `v3 43->74 °C`.

| `B` (`pl`) | `UD-Q3_K_XL` `tg` (`base -> v3`) | `v3` Delta | `UD-Q3_K_XL` `pp` (`base -> v3`) | `UD-IQ3_XXS` `tg` (`base -> v3`) | `v3` Delta | `UD-IQ3_XXS` `pp` (`base -> v3`) |
|---:|---|---:|---|---:|---:|---|
| 1 | `25.10 -> 27.21` | **`+8.38%`** | `415.95 -> 413.45` (`-0.60%`) | `23.82 -> 26.96` | **`+13.20%`** | `479.18 -> 485.25` (`+1.27%`) |
| 2 | `33.87 -> 46.49` | **`+37.24%`** | `410.83 -> 409.79` (`-0.25%`) | `33.25 -> 45.46` | **`+36.73%`** | `475.40 -> 480.54` (`+1.08%`) |
| 3 | `52.51 -> 57.93` | **`+10.32%`** | `407.90 -> 408.28` (`+0.09%`) | `51.10 -> 56.42` | **`+10.40%`** | `473.76 -> 477.60` (`+0.81%`) |
| 4 | `57.48 -> 62.24` | **`+8.28%`** | `406.06 -> 407.79` (`+0.43%`) | `54.38 -> 58.71` | **`+7.96%`** | `471.93 -> 476.04` (`+0.87%`) |
| 5 | `61.55 -> 63.47` | **`+3.13%`** | `405.14 -> 407.88` (`+0.68%`) | `61.81 -> 63.58` | **`+2.86%`** | `471.43 -> 474.82` (`+0.72%`) |
| 6 | `65.68 -> 67.57` | **`+2.88%`** | `404.46 -> 407.45` (`+0.74%`) | `63.25 -> 65.47` | **`+3.51%`** | `471.26 -> 474.49` (`+0.68%`) |
| 7 | `69.30 -> 77.94` | **`+12.47%`** | `404.34 -> 407.51` (`+0.78%`) | `65.57 -> 69.74` | **`+6.37%`** | `470.97 -> 474.11` (`+0.67%`) |
| 8 | `71.22 -> 84.53` | **`+18.68%`** | `404.06 -> 407.46` (`+0.84%`) | `68.14 -> 75.45` | **`+10.73%`** | `470.96 -> 473.97` (`+0.64%`) |

### `llama-bench` (`mmq`, `-b 512 -ub 512 -r 3 -fa 1 -ngl 99 -ctk q8_0 -ctv q8_0`)

Block thermals: `UD-Q3_K_XL` `base 51->70 °C` vs `v3 52->70 °C`; `UD-Q4_K_XL` `base 50->70 °C` vs `v3 50->70 °C`.

| Workload | `UD-Q3_K_XL` (`base -> v3`) | `v3` Delta | `UD-Q4_K_XL` (`base -> v3`) | `v3` Delta |
|---|---:|---:|---:|---:|
| `pp512` (`d=0`) | `513.44 -> 515.86` | **`+0.47%`** | `535.07 -> 538.88` | **`+0.71%`** |
| `pp2048` (`d=0`) | `498.47 -> 503.39` | **`+0.99%`** | `519.42 -> 523.22` | **`+0.73%`** |
| `tg128` (`d=0`) | `29.17 -> 29.69` | **`+1.78%`** | `26.62 -> 27.91` | **`+4.86%`** |
| `pp1` (`d=16384`) | `24.69 -> 27.33` | **`+10.67%`** | `22.80 -> 25.64` | **`+12.45%`** |
| `pp2` (`d=16384`) | `33.13 -> 45.91` | **`+38.59%`** | `32.51 -> 44.90` | **`+38.11%`** |
| `pp3` (`d=16384`) | `54.47 -> 61.01` | **`+12.00%`** | `53.57 -> 60.07` | **`+12.12%`** |
| `pp4` (`d=16384`) | `61.84 -> 67.81` | **`+9.65%`** | `61.98 -> 69.56` | **`+12.23%`** |
| `pp5` (`d=16384`) | `67.05 -> 70.71` | **`+5.46%`** | `67.34 -> 69.15` | **`+2.68%`** |
| `pp6` (`d=16384`) | `72.88 -> 75.32` | **`+3.34%`** | `73.67 -> 75.01` | **`+1.81%`** |
| `pp7` (`d=16384`) | `77.62 -> 91.26` | **`+17.58%`** | `76.00 -> 93.14` | **`+22.56%`** |
| `pp8` (`d=16384`) | `80.24 -> 101.37` | **`+26.34%`** | `79.33 -> 100.06` | **`+26.14%`** |
| `tg64` (`d=16384`) | `24.95 -> 27.20` | **`+9.04%`** | `23.05 -> 25.67` | **`+11.37%`** |

---

## 5. Gate 4 — Clean Patch Export Verification

- **Per-commit `git format-patch` series:** [`0001..0003`](../patches/) (`935c77e`, `2d14824`, `e5e44bf`) — `git -C worktrees/base-ee46715 apply --check` **passed cleanly (`exit 0`, zero warnings)**.
- **Combined single-diff patch:** [`combined-sm61-ee46715-to-e5e44bf.patch`](../patches/combined-sm61-ee46715-to-e5e44bf.patch) — `git -C worktrees/base-ee46715 apply --check` **passed cleanly (`exit 0`, zero warnings)**.
