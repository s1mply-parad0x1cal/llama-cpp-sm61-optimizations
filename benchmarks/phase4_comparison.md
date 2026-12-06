# Phase 4 Benchmark Comparison (`ee46715` Baseline vs Historical v1 `6d7db93` `sm_61` Stack)

> [!NOTE]
> **Historical v1 Reference:** This file records the initial `6d7db93` (`v1`) validation dataset and `draft-mtp` `llama-server` study. The superseded `v1` patch files have been removed from `patches/`, which now ships the updated **`327c0d4` (`v2`)** stack (`0001..0003` or `combined-sm61-ee46715-to-327c0d4.patch`). See [`v2_regression_rectification.md`](./v2_regression_rectification.md) for all current `327c0d4` Gate 1–3 measurements.

- **GPU:** NVIDIA GeForce GTX 1070 Founders Edition (`sm_61`, `8,192 MiB` GDDR5 @ `256 GB/s`, CUDA `CUDA0`, single-GPU `llama-bench` and `llama-server`)
- **Base Commit:** Upstream `llama.cpp` `ee46715` (`b12927`)
- **Historical Patched Stack (`v1`):** `6d7db93` (superseded by `327c0d4` in `patches/`)
- **Build Configuration:** `Release`, `-DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_CUDA_FORCE_MMQ=ON`
- **Test Models:** `Qwen3.5-9B-MTP` (`UD-Q4_K_XL`, `UD-Q3_K_XL`, `UD-IQ3_XXS`) with `draft-mtp` speculative decoding
- **Isolated `llama-bench` rows (`r=5`):** Measure microbatch verification (`pp=1..8`) and pure prefill/decode kernel throughput without HTTP or speculative draft overhead.
- **`draft-mtp` `llama-server` rows (`r=1` request per case, `cache_prompt: false`):** Report both post-prefill generation rate (`tg tok/s`) and end-to-end HTTP request wall-clock latency (`wall_s`, lower is faster; `Wall Speedup = base_wall / new_wall`). `wall_s` includes uncached prompt prefill (`64` prompt tokens on `short_*`; `5,255` prompt tokens taking roughly `10-12 s` on `ctx4k_greedy`).
- **Divergence & Sampling Note:** All greedy `draft-mtp` runs (`DIFF!`) diverged in generated text because FP32 reduction reordering shifts borderline token choices, changing downstream draft acceptance (`+-5..7` percentage points) and causing several single-shot `short_temp07` and `n-max=3` cases to run slower (`0.933x..0.993x` `tg`, `0.935x..0.994x` wall), even though the short 6-chunk (`3,072`-token) teacher-forced `llama-perplexity` check showed `0.0000` measured change (`4.7172` on `UD-Q4_K_XL`, `4.8221` on `UD-IQ3_XXS`).

### Model: ud_q4_k_xl
| Case | Baseline tok/s | New tok/s | Speedup |
|---|---:|---:|---:|
| `q8_0/q8_0 pp=512 b=2048/ub=512` | 538.57 | 541.47 | **1.005x** |
| `q8_0/q8_0 pp=2048 b=2048/ub=512` | 525.85 | 527.86 | **1.004x** |
| `q8_0/q8_0 tg=128 b=2048/ub=512` | 26.63 | 27.88 | **1.047x** |
| `q8_0/q8_0 d=2048 pp=1 b=8/ub=8` | 25.52 | 27.47 | **1.076x** |
| `q8_0/q8_0 d=2048 pp=2 b=8/ub=8` | 46.42 | 48.21 | **1.038x** |
| `q8_0/q8_0 d=2048 pp=3 b=8/ub=8` | 63.46 | 63.76 | **1.005x** |
| `q8_0/q8_0 d=2048 pp=4 b=8/ub=8` | 73.33 | 75.58 | **1.031x** |
| `q8_0/q8_0 d=2048 pp=8 b=8/ub=8` | 92.81 | 106.41 | **1.147x** |
| `q8_0/q8_0 d=8192 pp=1 b=8/ub=8` | 24.27 | 26.62 | **1.097x** |
| `q8_0/q8_0 d=8192 pp=2 b=8/ub=8` | 38.68 | 46.76 | **1.209x** |
| `q8_0/q8_0 d=8192 pp=3 b=8/ub=8` | 58.93 | 61.61 | **1.045x** |
| `q8_0/q8_0 d=8192 pp=4 b=8/ub=8` | 69.50 | 71.46 | **1.028x** |
| `q8_0/q8_0 d=8192 pp=8 b=8/ub=8` | 86.50 | 101.65 | **1.175x** |
| `q8_0/q8_0 d=16384 pp=1 b=8/ub=8` | 22.95 | 25.65 | **1.118x** |
| `q8_0/q8_0 d=16384 pp=2 b=8/ub=8` | 32.28 | 44.96 | **1.393x** |
| `q8_0/q8_0 d=16384 pp=3 b=8/ub=8` | 52.93 | 58.70 | **1.109x** |
| `q8_0/q8_0 d=16384 pp=4 b=8/ub=8` | 61.27 | 68.45 | **1.117x** |
| `q8_0/q8_0 d=16384 pp=8 b=8/ub=8` | 79.37 | 95.71 | **1.206x** |
| `q8_0/q8_0 d=2048 tg=64 b=2048/ub=512` | 25.59 | 27.44 | **1.072x** |
| `q8_0/q8_0 d=8192 tg=64 b=2048/ub=512` | 24.32 | 26.62 | **1.095x** |
| `q8_0/q8_0 d=16384 tg=64 b=2048/ub=512` | 22.93 | 25.64 | **1.118x** |
| `q4_0/q4_0 d=2048 pp=1 b=8/ub=8` | 25.33 | 27.43 | **1.083x** |
| `q4_0/q4_0 d=2048 pp=3 b=8/ub=8` | 63.87 | 63.49 | **0.994x** |
| `q4_0/q4_0 d=2048 pp=4 b=8/ub=8` | 73.72 | 75.79 | **1.028x** |
| `q4_0/q4_0 d=2048 tg=64 b=8/ub=8` | 25.51 | 27.48 | **1.077x** |
| `q4_0/q4_0 d=8192 pp=1 b=8/ub=8` | 22.73 | 26.86 | **1.182x** |
| `q4_0/q4_0 d=8192 pp=3 b=8/ub=8` | 59.43 | 61.05 | **1.027x** |
| `q4_0/q4_0 d=8192 pp=4 b=8/ub=8` | 69.35 | 72.44 | **1.044x** |
| `q4_0/q4_0 d=8192 tg=64 b=8/ub=8` | 22.83 | 26.78 | **1.173x** |

#### draft-mtp (n-max=2)
| Case | Base tg tok/s (acc) | New tg tok/s (acc) | tg Speedup | Base wall (s) | New wall (s) | Wall Speedup | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `short_greedy` | 35.65 (60.2%) | 36.04 (62.4%) | **1.011x** | 7.32 | 7.25 | **1.011x** | DIFF! |
| `short_temp07` | 35.48 (59.7%) | 33.62 (54.7%) | **0.948x** | 7.35 | 7.75 | **0.948x** | diff(sampling) |
| `ctx4k_greedy` | 31.68 (54.1%) | 31.97 (53.6%) | **1.009x** | 17.74 | 17.62 | **1.007x** | DIFF! |

#### draft-mtp (n-max=3)
| Case | Base tg tok/s (acc) | New tg tok/s (acc) | tg Speedup | Base wall (s) | New wall (s) | Wall Speedup | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `short_greedy` | 33.21 (51.8%) | 34.19 (53.8%) | **1.029x** | 7.85 | 7.63 | **1.029x** | DIFF! |
| `short_temp07` | 30.64 (45.3%) | 32.39 (49.0%) | **1.057x** | 8.48 | 8.03 | **1.056x** | diff(sampling) |
| `ctx4k_greedy` | 31.11 (50.9%) | 31.79 (50.2%) | **1.022x** | 17.84 | 17.64 | **1.011x** | DIFF! |

### Model: ud_q3_k_xl
| Case | Baseline tok/s | New tok/s | Speedup |
|---|---:|---:|---:|
| `q8_0/q8_0 pp=512 b=2048/ub=512` | 502.76 | 508.31 | **1.011x** |
| `q8_0/q8_0 pp=2048 b=2048/ub=512` | 492.91 | 498.17 | **1.011x** |
| `q8_0/q8_0 tg=128 b=2048/ub=512` | 28.93 | 29.41 | **1.017x** |
| `q8_0/q8_0 d=2048 pp=1 b=8/ub=8` | 27.81 | 29.12 | **1.047x** |
| `q8_0/q8_0 d=2048 pp=2 b=8/ub=8` | 47.42 | 49.51 | **1.044x** |
| `q8_0/q8_0 d=2048 pp=3 b=8/ub=8` | 63.09 | 65.53 | **1.039x** |
| `q8_0/q8_0 d=2048 pp=4 b=8/ub=8` | 71.38 | 73.17 | **1.025x** |
| `q8_0/q8_0 d=2048 pp=8 b=8/ub=8` | 92.00 | 111.72 | **1.214x** |
| `q8_0/q8_0 d=8192 pp=1 b=8/ub=8` | 26.39 | 28.27 | **1.071x** |
| `q8_0/q8_0 d=8192 pp=2 b=8/ub=8` | 39.54 | 47.82 | **1.209x** |
| `q8_0/q8_0 d=8192 pp=3 b=8/ub=8` | 59.99 | 62.78 | **1.047x** |
| `q8_0/q8_0 d=8192 pp=4 b=8/ub=8` | 67.10 | 71.66 | **1.068x** |
| `q8_0/q8_0 d=8192 pp=8 b=8/ub=8` | 85.99 | 106.53 | **1.239x** |
| `q8_0/q8_0 d=16384 pp=1 b=8/ub=8` | 24.81 | 27.22 | **1.097x** |
| `q8_0/q8_0 d=16384 pp=2 b=8/ub=8` | 32.90 | 46.06 | **1.400x** |
| `q8_0/q8_0 d=16384 pp=3 b=8/ub=8` | 54.06 | 60.08 | **1.111x** |
| `q8_0/q8_0 d=16384 pp=4 b=8/ub=8` | 61.02 | 67.72 | **1.110x** |
| `q8_0/q8_0 d=16384 pp=8 b=8/ub=8` | 79.90 | 100.20 | **1.254x** |
| `q8_0/q8_0 d=2048 tg=64 b=2048/ub=512` | 27.90 | 29.11 | **1.043x** |
| `q8_0/q8_0 d=8192 tg=64 b=2048/ub=512` | 26.42 | 28.21 | **1.068x** |
| `q8_0/q8_0 d=16384 tg=64 b=2048/ub=512` | 24.78 | 27.02 | **1.091x** |
| `q4_0/q4_0 d=2048 pp=1 b=8/ub=8` | 27.58 | 29.33 | **1.063x** |
| `q4_0/q4_0 d=2048 pp=3 b=8/ub=8` | 65.24 | 65.73 | **1.008x** |
| `q4_0/q4_0 d=2048 pp=4 b=8/ub=8` | 71.56 | 74.45 | **1.040x** |
| `q4_0/q4_0 d=2048 tg=64 b=8/ub=8` | 27.79 | 29.19 | **1.050x** |
| `q4_0/q4_0 d=8192 pp=1 b=8/ub=8` | 24.56 | 28.61 | **1.165x** |
| `q4_0/q4_0 d=8192 pp=3 b=8/ub=8` | 60.45 | 62.87 | **1.040x** |
| `q4_0/q4_0 d=8192 pp=4 b=8/ub=8` | 66.82 | 70.45 | **1.054x** |
| `q4_0/q4_0 d=8192 tg=64 b=8/ub=8` | 24.63 | 28.31 | **1.150x** |

#### draft-mtp (n-max=2)
| Case | Base tg tok/s (acc) | New tg tok/s (acc) | tg Speedup | Base wall (s) | New wall (s) | Wall Speedup | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `short_greedy` | 36.08 (59.9%) | 36.65 (62.4%) | **1.016x** | 7.24 | 7.13 | **1.016x** | DIFF! |
| `short_temp07` | 35.45 (58.3%) | 33.08 (51.4%) | **0.933x** | 7.36 | 7.87 | **0.935x** | diff(sampling) |
| `ctx4k_greedy` | 33.82 (60.5%) | 36.19 (65.5%) | **1.070x** | 17.84 | 17.35 | **1.028x** | DIFF! |

#### draft-mtp (n-max=3)
| Case | Base tg tok/s (acc) | New tg tok/s (acc) | tg Speedup | Base wall (s) | New wall (s) | Wall Speedup | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `short_greedy` | 33.30 (55.2%) | 31.41 (48.9%) | **0.943x** | 7.83 | 8.29 | **0.945x** | DIFF! |
| `short_temp07` | 33.53 (55.6%) | 32.65 (51.8%) | **0.974x** | 7.77 | 7.97 | **0.975x** | diff(sampling) |
| `ctx4k_greedy` | 29.74 (49.6%) | 29.32 (45.5%) | **0.986x** | 18.62 | 18.57 | **1.002x** | DIFF! |

### Model: ud_iq3_xxs
| Case | Baseline tok/s | New tok/s | Speedup |
|---|---:|---:|---:|
| `q8_0/q8_0 pp=512 b=2048/ub=512` | 608.49 | 616.48 | **1.013x** |
| `q8_0/q8_0 pp=2048 b=2048/ub=512` | 594.40 | 601.51 | **1.012x** |
| `q8_0/q8_0 tg=128 b=2048/ub=512` | 27.23 | 29.16 | **1.071x** |
| `q8_0/q8_0 d=2048 pp=1 b=8/ub=8` | 25.89 | 28.78 | **1.111x** |
| `q8_0/q8_0 d=2048 pp=2 b=8/ub=8` | 45.81 | 48.40 | **1.057x** |
| `q8_0/q8_0 d=2048 pp=3 b=8/ub=8` | 60.86 | 62.16 | **1.021x** |
| `q8_0/q8_0 d=2048 pp=4 b=8/ub=8` | 65.50 | 69.40 | **1.060x** |
| `q8_0/q8_0 d=2048 pp=8 b=8/ub=8` | 88.38 | 94.40 | **1.068x** |
| `q8_0/q8_0 d=8192 pp=1 b=8/ub=8` | 24.84 | 27.93 | **1.125x** |
| `q8_0/q8_0 d=8192 pp=2 b=8/ub=8` | 38.37 | 46.50 | **1.212x** |
| `q8_0/q8_0 d=8192 pp=3 b=8/ub=8` | 57.45 | 59.88 | **1.042x** |
| `q8_0/q8_0 d=8192 pp=4 b=8/ub=8` | 61.68 | 66.85 | **1.084x** |
| `q8_0/q8_0 d=8192 pp=8 b=8/ub=8` | 83.73 | 90.55 | **1.081x** |
| `q8_0/q8_0 d=16384 pp=1 b=8/ub=8` | 23.44 | 26.88 | **1.147x** |
| `q8_0/q8_0 d=16384 pp=2 b=8/ub=8` | 32.23 | 44.75 | **1.389x** |
| `q8_0/q8_0 d=16384 pp=3 b=8/ub=8` | 52.10 | 57.19 | **1.098x** |
| `q8_0/q8_0 d=16384 pp=4 b=8/ub=8` | 57.11 | 64.29 | **1.126x** |
| `q8_0/q8_0 d=16384 pp=8 b=8/ub=8` | 79.12 | 86.01 | **1.087x** |
| `q8_0/q8_0 d=2048 tg=64 b=2048/ub=512` | 26.23 | 28.54 | **1.088x** |
| `q8_0/q8_0 d=8192 tg=64 b=2048/ub=512` | 24.84 | 27.64 | **1.113x** |
| `q8_0/q8_0 d=16384 tg=64 b=2048/ub=512` | 23.38 | 26.44 | **1.131x** |
| `q4_0/q4_0 d=2048 pp=1 b=8/ub=8` | 26.06 | 28.72 | **1.102x** |
| `q4_0/q4_0 d=2048 pp=3 b=8/ub=8` | 62.43 | 62.19 | **0.996x** |
| `q4_0/q4_0 d=2048 pp=4 b=8/ub=8` | 66.57 | 69.02 | **1.037x** |
| `q4_0/q4_0 d=2048 tg=64 b=8/ub=8` | 26.06 | 28.55 | **1.095x** |
| `q4_0/q4_0 d=8192 pp=1 b=8/ub=8` | 23.20 | 28.16 | **1.214x** |
| `q4_0/q4_0 d=8192 pp=3 b=8/ub=8` | 57.91 | 59.99 | **1.036x** |
| `q4_0/q4_0 d=8192 pp=4 b=8/ub=8` | 62.70 | 66.77 | **1.065x** |
| `q4_0/q4_0 d=8192 tg=64 b=8/ub=8` | 23.29 | 27.77 | **1.193x** |

#### draft-mtp (n-max=2)
| Case | Base tg tok/s (acc) | New tg tok/s (acc) | tg Speedup | Base wall (s) | New wall (s) | Wall Speedup | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `short_greedy` | 33.32 (53.0%) | 33.92 (55.4%) | **1.018x** | 7.82 | 7.68 | **1.018x** | DIFF! |
| `short_temp07` | 31.63 (47.5%) | 31.13 (46.9%) | **0.984x** | 8.21 | 8.34 | **0.985x** | diff(sampling) |
| `ctx4k_greedy` | 32.78 (57.3%) | 33.39 (58.3%) | **1.019x** | 16.20 | 16.00 | **1.013x** | DIFF! |

#### draft-mtp (n-max=3)
| Case | Base tg tok/s (acc) | New tg tok/s (acc) | tg Speedup | Base wall (s) | New wall (s) | Wall Speedup | Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| `short_greedy` | 28.86 (45.1%) | 28.67 (43.2%) | **0.993x** | 9.00 | 9.06 | **0.994x** | DIFF! |
| `short_temp07` | 26.52 (38.4%) | 26.30 (37.2%) | **0.992x** | 9.76 | 9.84 | **0.992x** | diff(sampling) |
| `ctx4k_greedy` | 25.94 (41.0%) | 29.79 (48.3%) | **1.149x** | 17.75 | 16.66 | **1.065x** | DIFF! |
