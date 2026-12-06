# Iteration 4 A/B: Split `K_smem + V_smem` (`4 -> 2` Barriers/Tile) vs `6d7db93` Single-Buffer

> [!NOTE]
> **Architectural Ablation Record:** This ablation was performed during the initial `6d7db93` (`v1`) campaign and its conclusion (retaining single-buffered `KV_smem`) remains active in the current **`327c0d4` (`v2`)** `patches/0001-*.patch`. Superseded `v1` patch files have been removed from `patches/`; see [`v2_regression_rectification.md`](./v2_regression_rectification.md) for current `v2` results.

## 1. Register / Shared Memory Comparison (`D = 256, softcap = 0`)

| Shape (`D, nc1, nc2`) | KV | Before (`6d7db93`) REG / SHM | After (Split) REG / SHM | Occupancy Tier |
|---|---|---:|---:|---|
| `256, 1, 4` (`cpw=1`) | `q8_0` | `114` / `8704 B` (`STACK:0`) | `111` / `17408 B` (`STACK:0`) | 4 blocks/SM (`<=128`) |
| `256, 1, 4` (`cpw=1`) | `q4_0` | `108` / `4608 B` (`STACK:0`) | `102` / `9216 B` (`STACK:0`) | 4 blocks/SM (`<=128`) |
| `256, 2, 4` (`cpw=2`) | `q8_0` | `125` / `8704 B` (`STACK:0`) | `125` / `17408 B` (`STACK:0`) | 4 blocks/SM (`<=128`) |
| `256, 2, 4` (`cpw=2`) | `q4_0` | `123` / `4608 B` (`STACK:0`) | `128` / `9216 B` (`STACK:0`) | 4 blocks/SM (`<=128`) |
| `256, 4, 2` (`cpw=2`) | `q8_0` | `124` / `8704 B` (`STACK:0`) | `123` / `17408 B` (`STACK:0`) | 4 blocks/SM (`<=128`) |
| `256, 4, 2` (`cpw=2`) | `q4_0` | `124` / `4608 B` (`STACK:0`) | `125` / `9216 B` (`STACK:0`) | 4 blocks/SM (`<=128`) |
| `256, 4, 4` (`cpw=4`) | `q8_0` | `153` / `8704 B` (`STACK:0`) | `154` / `17408 B` (`STACK:0`) | 3 blocks/SM (`<=168`) |
| `256, 4, 4` (`cpw=4`) | `q4_0` | `162` / `4608 B` (`STACK:0`) | `163` / `9216 B` (`STACK:0`) | 3 blocks/SM (`<=168`) |

## 2. Isolated `nsys` Kernel Profile (`UD-Q4_K_XL`, `q8_0/q8_0`, `-b 4 -ub 4 -d 16384 -p 0 -n 32 -r 2`)

- Profiled wall-clock `tg32 @ d16384`: `25.43 +- 0.03` -> `25.44 +- 0.02` tok/s

| Kernel | Instances | Before Total (ms) | After Total (ms) | Before Avg (ns) | After Avg (ns) | Kernel Delta |
|---|---:|---:|---:|---:|---:|---:|
| `flash_attn_ext_dp4a_sm61<256, 1, 4, q8_0, q8_0, 0>` | 520 vs 520 | 192.97 | 188.00 | 371,093.2 | 361,536.0 | **1.026x (+2.64%)** |
| `flash_attn_ext_dp4a_sm61<256, 4, 4, q8_0, q8_0, 0>` | 32768 vs 32768 | 10945.32 | 11367.31 | 334,024.5 | 346,902.7 | **0.963x (-3.71%)** |

## 3. `llama-bench` Sweep (`UD-Q4_K_XL`, `d = 16384, 32768`, `-b 512 -ub 512`)

- Matched GPU die temperatures across A/B passes: `48->70 C` (before) vs `49->70 C` (after)

| KV Type | Depth | Test | Before `6d7db93` (tok/s) | After Split (tok/s) | Speedup / Delta |
|---|---:|---|---:|---:|---:|
| `q4_0/q4_0` | 16384 | `tg64` | 26.02 +- 0.01 | 26.00 +- 0.01 | **0.999x (-0.07%)** |
| `q4_0/q4_0` | 32768 | `tg64` | 24.40 +- 0.00 | 24.41 +- 0.02 | **1.000x (+0.03%)** |
| `q4_0/q4_0` | 16384 | `pp2` | 45.54 +- 0.35 | 45.66 +- 0.34 | **1.003x (+0.27%)** |
| `q4_0/q4_0` | 16384 | `pp4` | 69.35 +- 1.85 | 68.61 +- 1.64 | **0.989x (-1.06%)** |
| `q4_0/q4_0` | 16384 | `pp8` | 96.02 +- 0.60 | 96.32 +- 0.36 | **1.003x (+0.31%)** |
| `q4_0/q4_0` | 32768 | `pp2` | 42.64 +- 0.26 | 42.83 +- 0.23 | **1.004x (+0.43%)** |
| `q4_0/q4_0` | 32768 | `pp4` | 61.86 +- 0.52 | 61.09 +- 0.33 | **0.987x (-1.25%)** |
| `q4_0/q4_0` | 32768 | `pp8` | 85.92 +- 0.39 | 86.10 +- 0.45 | **1.002x (+0.21%)** |
| `q8_0/q8_0` | 16384 | `tg64` | 25.77 +- 0.01 | 25.79 +- 0.01 | **1.001x (+0.06%)** |
| `q8_0/q8_0` | 32768 | `tg64` | 23.93 +- 0.01 | 24.05 +- 0.01 | **1.005x (+0.50%)** |
| `q8_0/q8_0` | 16384 | `pp2` | 45.07 +- 0.42 | 45.13 +- 0.33 | **1.001x (+0.14%)** |
| `q8_0/q8_0` | 16384 | `pp4` | 68.14 +- 0.33 | 67.88 +- 1.13 | **0.996x (-0.39%)** |
| `q8_0/q8_0` | 16384 | `pp8` | 95.98 +- 0.40 | 95.59 +- 0.40 | **0.996x (-0.41%)** |
| `q8_0/q8_0` | 32768 | `pp2` | 41.97 +- 0.36 | 42.11 +- 0.33 | **1.003x (+0.33%)** |
| `q8_0/q8_0` | 32768 | `pp4` | 62.66 +- 1.12 | 61.53 +- 0.75 | **0.982x (-1.80%)** |
| `q8_0/q8_0` | 32768 | `pp8` | 85.60 +- 0.35 | 85.29 +- 0.43 | **0.996x (-0.35%)** |

## 4. Decision & Takeaway

Single-buffered `KV_smem` (`6d7db93`) was retained in `patches/0001-*.patch`: while splitting `K_smem + V_smem` shaved `+2.64%` off latency-starved `B = 1` (`<256, 1, 4>`) FlashAttention, back-to-back `17.4 KB` global-to-shared `LDG` bursts plus `52.2 KB/SM` shared-memory pressure slowed speculative GQA `B = 4` (`<256, 4, 4>`) by `-3.71%` and regressed every `pp4` point (`-0.39%` to `-1.80%`).
