# v4 Forward-Compatibility Rebase & Architectural Re-Tuning (`ee46715 -> 868803eb`, `v4 7f5e678`)

- **Base Commit:** Upstream `llama.cpp` `868803eb50d0c014f8c68a6ab94a877e90920416` (`2026-12-23`, `+716` commits after `ee46715`)
- **Current v4 Patch Stack:** `e4880c1`, `01e55bd`, `7f5e678` (`10` files under `ggml/src/ggml-cuda/`, `+1,520 / -9` lines)
- **Superseded Stack:** `v3` (`935c77e`, `2d14824`, `e5e44bf` on `ee46715` — historical dataset preserved in [`v3_p40_moe_qsa_rectification.md`](./v3_p40_moe_qsa_rectification.md))
- **Test Bench:** NVIDIA GeForce GTX 1070 FE (`GP104`, `sm_61`, `8,107 MiB` usable GDDR5 @ `256 GB/s`, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`, isolated `< 64 MiB` idle VRAM, `< 55 °C` block starts, `<= 71 °C` peak, CUDA `12.9`, Driver `580.196.07`)
- **Evaluated Configurations:** Stock community CMake flags (`nommq`: `-DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_CUDA_FA=ON -DGGML_VULKAN=OFF -DGGML_NATIVE=OFF`) and MMQ-forced (`mmq`: adding `-DGGML_CUDA_FORCE_MMQ=ON`)

---

## 1. Upstream `868803eb` Drift & Live-Hardware Architectural Adjustments (`v3 -> v4`)

Between `ee46715` and `868803eb` (`+716` commits), upstream refactored `ggml/src/ggml-cuda/` across five subsystems and shifted two Pascal kernel crossover boundaries uncovered during Gate 1 (`cuobjdump`) and Gate 3 (`sm61_microbench` + `llama-bench`):

| Subsystem / Upstream PR | Upstream Change (`ee46715 -> 868803eb`) | `v4` Port & Hardware Re-Tuning (`7f5e678`) | Verified Effect (`GP104`) |
|---|---|---|---|
| **Header Modularization** (`#34725` `ca230f75`, `#34513` `6b6061a6`) | `common.cuh` split into `common-{arch,context,launch,reduce,math,float,fastdiv}.cuh`; vector FA quant helpers moved into `fattn-vec-quant.cuh`; `unpack_scales_q3_K` moved into `quantize-unpack.cuh` | Updated includes in `fattn-dp4a-sm61.cuh`, `fattn-vec.cuh`, `lop3-sm61.cuh`, `mmq-few.cu`; ported `sm_61` `lop3` `unpack_scales_q3_K` into `quantize-unpack.cuh` | Clean `0`-warning Release builds across `nommq` and `mmq` |
| **Sparse Mask Compaction** (`#32741` `9eb67f8f`) | `flash_attn_mask_to_sparse_indices` rewritten as `<ncols1, oob, aligned, nthreads>` (`nthreads in {256, 512, 1024}`) via `launch_mask_to_sparse_indices` | Extended `ncols1` to `{1, 2, 4, 8}`, capping `ncols1 in {2, 4}` at `nthreads = 512` (`128` regs/thread headroom on `sm_61` vs `64` at `1024` threads, eliminating `STACK:16` on `<4, false, false, 1024>`) | `0` new/increased spills across `7,242` kernels; `16K kpool=4` QSA hits **`3.10x..23.75x`** (`48/48` `verify_sparse` PASS) |
| **Native Quantized `fattn-tile`** (`#31234` `fe1563f3`) | `ggml_cuda_flash_attn_ext_tile_can_use_quant` now reads `Q4_0/Q4_0` and `Q8_0/Q8_0` K/V directly in `flash_attn_tile` on Pascal without full-cache FP16 staging (`!use_sparse`) | Updated `dp4a_sm61_prefer_vec` in `fattn.cu`: kept `B = 1..2` (`1.23x..4.27x`), all sparse QSA `B = 1..8` (`3.10x..23.75x`), `!tile_quant` (`Q4_1`/mixed KV), and `D = 256` `B = 3..4` (`GQA <= 4` or short KV) on `dp4a_sm61`; routed dense `D = 128` `B >= 3` and `D = 256` long-KV `B >= 5` to `#31234` quantized `fattn-tile` | Eliminated all `82` dense `B = 3..8` crossover losses in `grid1` (`1.000x` exact `fattn-tile` parity at `B = 3..6`, `+30.1%..+32.9%` E2E at `B = 2`) |
| **`BF16` / `MXFP4` `mmq-few` & `Q3_K` `MMVQ` Fusion** (`#33024` `77e37107`, `#34768` `fc811bad`) | `mmq-few.cu` allows `BF16` `dst` on `sm_80+` and reorganized `MXFP4`/`F8_E4M3` paths; pure `Q3_K` `ffn_gate + ffn_up` fusion increases `mul_mat_vec_q<Q3_K, 1>` from `REG:82` (`11` blk/SM) to `REG:86/92` (`10` blk/SM) | Required `dst->type == GGML_TYPE_F32` in `mmq_few_use_dp4a`; excluded `src0->type == GGML_TYPE_Q3_K` from `ggml_cuda_should_fuse_mul_mat_vec_q` on `sm_61` while preserving `Q4_K`/`Q5_K`/`Q6_K`/`IQ*` dense `ncols = 1` fusion | `Qwen3-8B-Q3_K_M` `tg128` recovered `-2.78% -> +0.77%` (`16K tg64` `+3.09% -> +5.72%`), while `Q4_K_M` `tg128` retains **`+6.16%`** and `B = 7..8` hits **`+11.6%..+24.7%`** |
| **Unified MMA Layout in `dp4a` MMQ** (`#35431` `2cd6e67b`, `#35144` `ca6e2e46`) | Unified `mmq-load-tiles.cuh` SRAM tile layout shrank `mul_mat_q<Q4_K, 64>` from `~114` regs (`4` blk/SM) down to **`80` regs (`6` blk/SM)**, placing `Q4_K`/`Q3_K`/`Q5_K` right at the `80`-reg `6 -> 5` blk/SM cliff | Ported `IQ3_XXS`/`IQ3_S` `lop3` tile unpackers to unified layout and narrowed `use_y1_prefetch` in `mmq.cuh` strictly to `4`-block/SM kernels (`!fallback && ((Q6_K && J >= 40) || ((IQ3_XXS || TQ1_0) && J >= 64))`) | Restored `6` blk/SM on `Q4_K` `J = 64`, flipping `Q4_K_M` `pp512`/`pp2048` from `-2.78% / -2.64%` back to **`+0.17% / +0.11%`** (`+0.25% / +0.24%` on `Q3_K_M`) |
| **Dual-Backend ROCm/HIP Coexistence** (`vendors/hip.h` `__CUDA_ARCH__ 1300`) | Unified `CUDA sm_61 + ROCm gfx1030` trees compile `ggml-cuda/` under `hipcc` (`__CUDA_ARCH__ 1300`) and shared `fattn-vec.cuh` / `mmq-load-tiles.cuh` anchor lines | Added `!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)` + `#if defined(GGML_USE_HIP) __builtin_trap()` guards and disjoint anchor placement in `fattn-vec.cuh` and `mmq-load-tiles.cuh` | `0` `sm_61` SASS diffs; `-90` Pascal dead-stub scratch/spill entries in `libggml-hip.so` (`2,032 -> 1,942`); `0`-conflict bidirectional `git am` / `git apply` with `gfx1030` (`8e0a273`) |

---

## 2. Release Gates 1 & 2 Verification (`7f5e678` vs `868803eb`)

### Gate 1 — Full-Library Register & Spill Audit (`cuobjdump --gpu-architecture sm_61 -res-usage`)
Audited all `.cu.o` objects across both `nommq` (`base=7,088`, `v4=7,242` kernels) and `mmq` (`base=7,088`, `v4=7,242` kernels) builds against upstream `868803eb`:
- **New spilled kernels (`STACK > 0` or `LOCAL > 0`):** **`0`** (`nommq` and `mmq`).
- **Existing kernels with newly introduced or increased spills vs `868803eb`:** **`0`** (`nommq` and `mmq`).
- **`flash_attn_ext_dp4a_sm61` (including `use_sparse = true`):** `72/72` kernels **`STACK:0, LOCAL:0`**, `max_reg = 171`.
- **`flash_attn_mask_to_sparse_indices` (new `ncols1 in {2, 4}` `nthreads in {256, 512}` instantiations):** `16/16` new kernels **`STACK:0, LOCAL:0`** (`34` total across `{1, 2, 4, 8}`, matching upstream's `4` pre-existing `ncols1 = 8` spills).
- **`mul_mat_q_few_dp4a`:** `18/18` kernels **`STACK:0, LOCAL:0`**, `max_reg = 128`.

### Gate 2 — Sparse Compaction Unit Tests, Backend Ops, WikiText-2 PPL & KL-Divergence (`CUDA0`)
- **`verify_sparse` (`sm61_microbench_v4 --filter verify_sparse`):** **`48/48` PASS (`0` FAIL)** across `B in {1, 2, 3, 4, 6, 8}`, `KV in {Q8_0, Q4_0}`, `D in {128, 256}`, `n_kv_max in {2033, 2048}`, `streams in {1, 2}`, `sinks in {0, 1}`, shared and disjoint `kpool = 4` masks.
- **`test-backend-ops test -b CUDA0`:** **`25,560/25,560` tests passed (`100%`, `Backend CUDA0: OK`)**.
- **WikiText-2 Perplexity (`--chunks 6 -c 512 -b 512 -fa on -ctk q8_0 -ctv q8_0 -ngl 99 -t 8`):**
  - `Qwen3-8B-Q4_K_M`: `base = 9.6734 +/- 0.76984` -> `v4 = 9.6734 +/- 0.76984` (bit-exact match).
  - `Qwen3-8B-Q3_K_M`: `base = 10.1477 +/- 0.81425` -> `v4 = 10.1477 +/- 0.81425` (bit-exact match).
- **KL-Divergence (`Qwen3-8B-Q3_K_M`, `--chunks 4 -c 512 -b 512 -fa on -ngl 99 -t 8`):**
  - **`f16` KV:** `Mean KLD = 0.000000 +/- 0.000000`, `Maximum KLD = 0.000054`, `RMS Δp = 0.001 +/- 0.000 %`, **`Same top p = 100.000 +/- 0.000 %`**.
  - **`q8_0` KV:** `Mean KLD = -0.000000 +/- 0.000000`, `Maximum KLD = 0.000051`, `RMS Δp = 0.001 +/- 0.000 %`, **`Same top p = 100.000 +/- 0.000 %`**.

---

## 3. Gate 3 — Isolated Kernel Microbenchmarks (`sm61_microbench_v4`, `nommq`)

Measured directly against `libggml-cuda.so` (`868803eb` vs `v4 7f5e678`) across `741` total kernel cases (`p40_v3`: `105` cases `min = 0.994x`, `med = 3.282x`, **`max = 23.753x`**; `grid1`: `308` cases **`max = 4.268x`**; `grid2`: `200` cases `med = 1.173x`, **`max = 23.384x`**; `grid3`: `128` cases **`max = 1.507x`**):

| Kernel / Workload Regime | Shape / Parameters | `868803eb` (`us`) | `v4 7f5e678` (`us`) | Speedup |
|---|---|---:|---:|---:|
| **`16K` `kpool=4` QSA (`GQA=16`)** | `D=256, Hq=32, Hkv=2, q8_0, B=2, n_kv_max=2048` (`rnd`) | `3,428.33` | **`144.33`** | **`23.753x`** |
| **`16K` `kpool=4` QSA (`Flash-Next`)** | `D=256, Hq=24, Hkv=2, q8_0, B=1 / B=2` (`s32`) | `714.67` / `1,798.00` | **`95.33` / `125.50`** | **`7.497x` / `14.327x`** |
| **`16K` `kpool=4` QSA (Disjoint `B=6`)** | `D=256, Hq=32, Hkv=2, q8_0, B=6` (`rnd_disj`) | `1,889.33` | **`935.50`** | **`2.020x`** |
| **`16K` `kpool=4` QSA (`D=128`)** | `D=128, Hq=16, Hkv=2, q8_0, B=1 / B=2 / B=8` (`s32`) | `235.50` / `443.33` / `467.17` | **`47.00` / `60.17` / `146.50`** | **`5.011x` / `7.368x` / `3.189x`** |
| **Dense Quantized FA (`D=256`)** | `D=256, Hq=16, Hkv=4, q8_0, B=1 / B=2, kv=16384` | `826.50` / `1,686.33` | **`415.00` / `395.17`** | **`1.992x` / `4.268x`** |
| **Dense Quantized FA (`D=128`)** | `D=128, Hq=32, Hkv=8, q4_0, B=2, kv=1024 / 16384` | `156.62` / `1,140.83` | **`44.50` / `496.00`** | **`3.520x` / `2.300x`** |
| **MoE `MMID_GLU` (`IQ2_XS` / `Q3_K`)** | `IQ2_XS N=5 (E=128, U=10)` / `Q3_K N=1 (E=128, U=8)` | `49.50` / `19.00` | **`49.50` / `18.90`** | **`1.000x` / `1.005x`** |
| **Small-Batch `mul_mat_q_few_dp4a`** | `Q4_K` / `Q3_K` `K=4096, M=12288, N=8` (`grid3_mm`) | `445.50` / `476.80` | **`295.60` / `317.40`** | **`1.507x` / `1.502x`** |

---

## 4. Gate 3 — Thermally Matched End-to-End Benchmarks (`Qwen3-8B`, `CUDA0`, `< 55 °C` Starts)

Evaluated on `Qwen3-8B` (`D = 128`, `32` Q heads / `8` KV heads `GQA = 4`, `36` blocks) across both `Q3_K_M` (`3.84 GiB`) and `Q4_K_M` (`4.68 GiB`), fully offloaded (`-ngl 99`) on `CUDA0`.

### `llama-bench` (`mmq`, `-DGGML_CUDA_FORCE_MMQ=ON`, `-t 8 -b 512 -ub 512 -r 3 -fa 1 -ngl 99 -ctk q8_0 -ctv q8_0`)

Block thermals: `Qwen3-8B-Q3_K_M` `base 29->56 °C` vs `v4 27->56 °C`; `Qwen3-8B-Q4_K_M` `base 39->58 °C` vs `v4 41->58 °C`.

| Workload | `Qwen3-8B-Q3_K_M` (`base -> v4`) | `v4` Delta | `Qwen3-8B-Q4_K_M` (`base -> v4`) | `v4` Delta |
|---|---:|---:|---:|---:|
| `pp512` (`d=0`) | `559.14 -> 560.55` | **`+0.25%`** | `563.17 -> 564.16` | **`+0.17%`** |
| `pp2048` (`d=0`) | `498.48 -> 499.70` | **`+0.24%`** | `501.46 -> 502.01` | **`+0.11%`** |
| `tg128` (`d=0`) | `34.51 -> 34.77` | **`+0.77%`** | `30.04 -> 31.90` | **`+6.16%`** |
| `pp1` (`d=16384`) | `20.84 -> 21.85` | **`+4.82%`** | `19.02 -> 20.60` | **`+8.30%`** |
| `pp2` (`d=16384`) | `27.27 -> 36.25` | **`+32.94%`** | `27.42 -> 36.12` | **`+31.75%`** |
| `pp3` (`d=16384`) | `50.46 -> 50.24` | `-0.42%` (`tile`) | `50.54 -> 50.49` | `-0.10%` (`tile`) |
| `pp4` (`d=16384`) | `56.43 -> 56.21` | `-0.40%` (`tile`) | `60.47 -> 60.25` | `-0.37%` (`tile`) |
| `pp5` (`d=16384`) | `55.92 -> 56.01` | `+0.17%` (`tile`) | `57.02 -> 57.54` | `+0.92%` (`tile`) |
| `pp6` (`d=16384`) | `61.97 -> 61.99` | `+0.03%` (`tile`) | `62.23 -> 62.34` | `+0.17%` (`tile`) |
| `pp7` (`d=16384`) | `66.91 -> 74.70` | **`+11.64%`** | `67.34 -> 77.35` | **`+14.87%`** |
| `pp8` (`d=16384`) | `70.40 -> 84.96` | **`+20.69%`** | `70.01 -> 87.32` | **`+24.73%`** |
| `tg64` (`d=16384`) | `20.68 -> 21.86` | **`+5.72%`** | `19.10 -> 20.69` | **`+8.32%`** |

### `llama-batched-bench` (`nommq`, Stock Community CMake Flags, `16K`, `q8_0/q8_0` KV)

Flags: `-t 8 -fa on -c 17920 -b 512 -ub 512 -npp 16384 -ntg 128 -npl 1,2,3,4,5,6,7,8 -pps -kvu -ngl 99 -ctk q8_0 -ctv q8_0`.
Block thermals: `Qwen3-8B-Q3_K_M` `base 43->70 °C` vs `v4 46->71 °C`; `Qwen3-8B-Q4_K_M` `base 46->71 °C` vs `v4 45->71 °C`.

| `B` (`pl`) | `Qwen3-8B-Q3_K_M` `tg` (`base -> v4`) | `v4` Delta | `Q3_K_M` `pp` (`base -> v4`) | `Qwen3-8B-Q4_K_M` `tg` (`base -> v4`) | `v4` Delta | `Q4_K_M` `pp` (`base -> v4`) |
|---:|---|---:|---|---:|---:|---|
| 1 | `20.70 -> 21.70` | **`+4.83%`** | `255.73 -> 254.86` (`-0.34%`) | `19.04 -> 20.66` | **`+8.51%`** | `257.09 -> 257.97` (`+0.34%`) |
| 2 | `27.08 -> 35.22` | **`+30.06%`** | `253.14 -> 252.72` (`-0.17%`) | `27.18 -> 35.39` | **`+30.21%`** | `254.83 -> 255.52` (`+0.27%`) |
| 3 | `47.62 -> 47.61` | `-0.02%` | `252.34 -> 252.34` (`+0.00%`) | `48.63 -> 48.65` | `+0.04%` | `254.13 -> 254.87` (`+0.29%`) |
| 4 | `53.04 -> 52.93` | `-0.21%` | `252.10 -> 252.06` (`-0.02%`) | `57.38 -> 57.44` | `+0.10%` | `253.91 -> 254.71` (`+0.32%`) |
| 5 | `53.03 -> 53.05` | `+0.04%` | `252.03 -> 252.11` (`+0.03%`) | `55.81 -> 55.77` | `-0.07%` | `253.95 -> 254.67` (`+0.28%`) |
| 6 | `58.37 -> 58.43` | `+0.10%` | `252.04 -> 252.10` (`+0.02%`) | `61.33 -> 61.32` | `-0.02%` | `253.84 -> 254.66` (`+0.32%`) |
| 7 | `63.09 -> 69.05` | **`+9.45%`** | `252.04 -> 252.06` (`+0.01%`) | `65.15 -> 71.43` | **`+9.64%`** | `253.96 -> 254.79` (`+0.33%`) |
| 8 | `66.48 -> 77.41` | **`+16.44%`** | `251.88 -> 252.02` (`+0.06%`) | `68.15 -> 79.55` | **`+16.73%`** | `253.90 -> 254.73` (`+0.33%`) |

*Note on `B = 3..6` (`D = 128`):* Because upstream `868803eb` (`#31234`) added direct `Q8_0`/`Q4_0` KV support to `flash_attn_tile`, baseline `868803eb` already reflects that massive upstream jump at `B >= 3` (`47.62..61.33 tok/s` vs `27.08..27.18 tok/s` at `B = 2` where stock still uses `flash_attn_ext_vec`). Routing dense `D = 128` `B >= 3` to `#31234` `flash_attn_tile` preserves `100%` of upstream's new `B = 3..6` gain while adding `+30.1%..+32.9%` at `B = 2`, `+4.8%..+8.5%` at `B = 1`, `+9.5%..+24.7%` at `B = 7..8` (`mul_mat_q_few_dp4a`), and `3.10x..23.75x` on sparse QSA (`n_kv_max > 0`).

---

## 5. Gate 4 — Clean Patch Export Verification

- **Per-commit `git format-patch` series:** [`0001..0003`](../patches/) (`e4880c1`, `01e55bd`, `7f5e678`) — `git -C worktrees/base-868803eb apply --check` **passed cleanly (`exit 0`, zero warnings)**, and bidirectional `git am` (without `-3`) with `llama-cpp-navi21-optimizations` (`0001..0008`, `8e0a273`) **passed cleanly in both orders with `0` tree diffs**.
- **Combined single-diff patch:** [`combined-sm61-868803eb-to-7f5e678.patch`](../patches/combined-sm61-868803eb-to-7f5e678.patch) — `git -C worktrees/base-868803eb apply --check` and bidirectional `git apply` with `combined-gfx1030-868803e-to-8e0a273.patch` **passed cleanly (`exit 0`, zero warnings, `0` tree diffs)**.
