# NVIDIA Pascal (`sm_61`) CUDA Optimizations for `llama.cpp`

Targeted `ggml-cuda` kernel optimizations for NVIDIA Pascal **Compute Capability `6.1` (`sm_61`)** GPUs (tested on GeForce GTX 1070 Founders Edition `8 GiB` GDDR5 @ `256 GB/s`, upstream `llama.cpp` `ee46715` / `b12927` → current **v3** stack `e5e44bf`), delivering **`+38.1%..+38.6%`** isolated `llama-bench` verification throughput (`pp=2 @ d=16384`), **`+36.7%..+37.2%`** `B=2 @ 16K` `llama-batched-bench`, up to **`+26.3%`** (`pp=8 @ d=16384`), and **`4.19x–22.67x`** on `16K` `kpool=4` sparse QSA masks with **`0` new or increased register spills** across all `8,304` compiled CUDA kernels (`22,409/22,409` `test-backend-ops` on `CUDA0`, `48/48` sparse compaction checks, bit-exact WikiText-2 PPL, `Mean KLD <= 1e-6` on both `f16` and `q8_0` KV).

All changes are confined strictly to `ggml/src/ggml-cuda/` (`9` files, `+1,476 / -10` lines in `e5e44bf`) and gated cleanly (`__CUDA_ARCH__ == 610` / `GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DP4A`), leaving non-Pascal CUDA, Vulkan, and CPU backends untouched.

> **Which patches to apply:** Use the current **v3 (`e5e44bf`)** patches in [`patches/`](./patches/) — either the 3-commit `git am` series (`0001-*.patch`, `0002-*.patch`, `0003-*.patch`) **or** the single combined diff (`combined-sm61-ee46715-to-e5e44bf.patch`), **not both**. All superseded `v1`/`v2` patch files have been removed. See [`benchmarks/v3_p40_moe_qsa_rectification.md`](./benchmarks/v3_p40_moe_qsa_rectification.md), [`benchmarks/v2_regression_rectification.md`](./benchmarks/v2_regression_rectification.md), and [`docs/COMMUNITY_FEEDBACK.md`](./docs/COMMUNITY_FEEDBACK.md).

---

## Supported Hardware

| Status | Architecture / GPUs | Notes |
|---|---|---|
| **Supported (`sm_61`)** | GTX 1060, GTX 1070, GTX 1070 Ti, GTX 1080, GTX 1080 Ti, TITAN X (Pascal), TITAN Xp, Tesla P4, Tesla P40, Quadro P-series | Native `IDP4A` (`__dp4a`), `LOP3.LUT` (`lop3.b32`), `65,536` regs/SM, `96 KB` shared memory/SM |
| **Not targeted (`sm_60`)** | Tesla P100 (`GP100`) | `sm_60` lacks hardware `__dp4a`; remains on upstream fallback |
| **Other CUDA / Vulkan / CPU** | Volta+ (`sm_70+`), Vulkan, CPU | Unchanged; validated regression-free in mixed `CUDA 61 + Vulkan + CPU` builds |

---

## Headline Results (`Qwen3.5-9B-MTP` on GTX 1070 FE `8 GiB`)

- **Baseline:** upstream `llama.cpp` `ee46715`
- **Patched (current v3):** `ee46715` + [`patches/0001..0003`](./patches/) (`e5e44bf`) — full Gate 1–4 dataset in [`benchmarks/v3_p40_moe_qsa_rectification.md`](./benchmarks/v3_p40_moe_qsa_rectification.md).

### 1. Isolated Kernel & Batched Throughput (`v3 e5e44bf`)

`llama-bench` (`-DGGML_CUDA_FORCE_MMQ=ON`, `-b 512 -ub 512 -r 3 -fa 1 -ctk q8_0 -ctv q8_0`; matched `50..52 -> 70 °C` blocks on `UD-Q3_K_XL` and `UD-Q4_K_XL`) and `llama-batched-bench` (`nommq`, `16K`, `q8_0/q8_0` KV on `UD-Q3_K_XL` and `UD-IQ3_XXS`):

| Workload | KV Cache | `UD-Q4_K_XL` (`mmq`) | `UD-Q3_K_XL` (`mmq`) | `UD-IQ3_XXS` (`nommq 16K`) |
|---|---|---:|---:|---:|
| `tg=128` (`d=0`) | `q8_0/q8_0` | `26.62 -> 27.91` (**`+4.9%`**) | `29.17 -> 29.69` (**`+1.8%`**) | `27.48 -> 28.96` (`v2`, `+5.4%`) |
| `tg=64` / `pl=1` (`d=16384`) | `q8_0/q8_0` | `23.05 -> 25.67` (**`+11.4%`**) | `24.95 -> 27.20` (**`+9.0%`**) | `23.82 -> 26.96` (**`+13.2%`**) |
| `pp=1` (`d=16384`) | `q8_0/q8_0` | `22.80 -> 25.64` (**`+12.5%`**) | `24.69 -> 27.33` (**`+10.7%`**) | — |
| `pp=2` / `pl=2` (`d=16384`) | `q8_0/q8_0` | `32.51 -> 44.90` (**`+38.1%`**) | `33.13 -> 45.91` (**`+38.6%`**) | `33.25 -> 45.46` (**`+36.7%`**) |
| `pp=3` / `pl=3` (`d=16384`) | `q8_0/q8_0` | `53.57 -> 60.07` (**`+12.1%`**) | `54.47 -> 61.01` (**`+12.0%`**) | `51.10 -> 56.42` (**`+10.4%`**) |
| `pp=8` / `pl=8` (`d=16384`) | `q8_0/q8_0` | `79.33 -> 100.06` (**`+26.1%`**) | `80.24 -> 101.37` (**`+26.3%`**) | `68.14 -> 75.45` (**`+10.7%`**) |
| `pp=512` (`d=0` / `16K` `nommq`) | `q8_0/q8_0` | `535.07 -> 538.88` (`+0.7%`) | `513.44 -> 515.86` (`+0.5%`) | `479.18 -> 485.25` (`+1.3%`) |

*In thermally matched `llama-batched-bench` (`nommq`, `16K`, `q8_0/q8_0` KV), `v3` outperforms `base` across **all** `B = 1..8`: **`+2.88%..+37.24%`** `tg` (`+8.38%` at `B=1`) on `UD-Q3_K_XL` and **`+2.86%..+36.73%`** `tg` (`+13.20%` at `B=1`, `+0.64%..+1.27%` `pp`) on `UD-IQ3_XXS`.*

### 2. Historical `llama-server` (`draft-mtp`) Throughput vs. Request Latency (`6d7db93`, `r=1`, `cache_prompt: false`)

Selected single-request server timings from the initial Phase 4 (`6d7db93`) study contrasting post-prefill generation (`tg tok/s`, acceptance %) against total HTTP request wall time (`wall_s`, which includes uncached prompt prefill — all 18 rows preserved for reference in [`benchmarks/phase4_comparison.md`](./benchmarks/phase4_comparison.md)):

| Model (`draft-mtp`) | Case (`pp_n` / `tg_n`) | `tg tok/s` (`acc`) | `tg` Ratio | Request `wall_s` | Wall Speedup | Parity |
|---|---|---:|---:|---:|---:|---|
| `UD-IQ3_XXS` (`n-max=3`) | `ctx4k_greedy` (`5255` / `192`) | `25.94 (41.0%) -> 29.79 (48.3%)` | **`1.149x`** | `17.75s -> 16.66s` | **`1.065x`** (`+6.5%`) | `DIFF!` |
| `UD-Q3_K_XL` (`n-max=2`) | `ctx4k_greedy` (`5255` / `192`) | `33.82 (60.5%) -> 36.19 (65.5%)` | **`1.070x`** | `17.84s -> 17.35s` | **`1.028x`** (`+2.8%`) | `DIFF!` |
| `UD-Q4_K_XL` (`n-max=2`) | `ctx4k_greedy` (`5255` / `192`) | `31.68 (54.1%) -> 31.97 (53.6%)` | `1.009x` | `17.74s -> 17.62s` | `1.007x` (`+0.7%`) | `DIFF!` |
| `UD-Q4_K_XL` (`n-max=3`) | `short_temp07` (`64` / `256`) | `30.64 (45.3%) -> 32.39 (49.0%)` | **`1.057x`** | `8.48s -> 8.03s` | **`1.056x`** (`+5.6%`) | `diff(sampling)` |
| `UD-Q3_K_XL` (`n-max=2`) | `short_temp07` (`64` / `256`) | `35.45 (58.3%) -> 33.08 (51.4%)` | `0.933x` | `7.36s -> 7.87s` | `0.935x` (`-6.5%`) | `diff(sampling)` |
| `UD-Q3_K_XL` (`n-max=3`) | `short_greedy` (`64` / `256`) | `33.30 (55.2%) -> 31.41 (48.9%)` | `0.943x` | `7.83s -> 8.29s` | `0.945x` (`-5.5%`) | `DIFF!` |

### Important Scope & Interpretation Caveats

- **Verification throughput vs. wall-clock request latency:** The `+38.9%..+40.0%` headline uplift is isolated `llama-bench` verification step speed (`pp=2 @ d=16384`). In single-request `llama-server` runs, `+14.9%` (`25.94 -> 29.79 tok/s` on `UD-IQ3_XXS n-max=3 ctx4k_greedy`) is **post-prefill generation `tg tok/s`**; end-to-end HTTP wall latency improved by **`+6.5%` (`1.065x`, `17.75s -> 16.66s`)** because uncached `5,255`-token prefill dominates roughly `10 s` of total request time (`+2.8%` / `1.028x` wall for `UD-Q3_K_XL n-max=2`).
- **Greedy output divergence, sampling variance & perplexity scope:** On a short 6-chunk (`c=512`, `3,072` tokens) teacher-forced `llama-perplexity` check, `UD-Q4_K_XL` (`4.7172 -> 4.7172`) and `UD-IQ3_XXS` (`4.8221 -> 4.8221`) showed zero measured delta (`|Delta| = 0.000000`), and `test-backend-ops` passed all checks (`CUDA0`: `FLASH_ATTN_EXT` `4466/4466`, `SWIGLU` `36/36`, `GEGLU` `36/36`, `MUL_MAT` `2845/2845`). However, FP32 reduction reordering nudges borderline logits enough that all greedy `draft-mtp` text trajectories diverged (`DIFF!`), shifting downstream draft acceptance rates (`+-5..7` pp) and making several single-shot `short_temp07` (`n-max=2`: `0.933x..0.984x` `tg`) and `n-max=3` (`0.943x..0.993x` `tg`) runs slower than baseline.
- **Configured `64K` window smoke test (`43.91 tok/s`):** One `llama-server` smoke check (`UD-Q4_K_XL` + CPU `mmproj-Qwen3.5-9B-MTP-F16.gguf` `--no-mmproj-offload` + `--ctx-size 65536 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2`) verified fit within `7,357 / 8,192 MiB` VRAM and generated **`43.91 tok/s`** (`60/68` draft accepted = `88.24%`) on a **short uncached prompt (`40` prompt + `96` generated tokens, `cache_n = 0`)** with a `64K` window configured — this is **not** sustained decode with `64K` context filled. Filled-context `llama-bench` decode was measured up to `d=16384` in Phase 4 (`25.64..27.02 tok/s`) and `d=32768` in Iteration 4 (`23.93..24.41 tok/s`).

- **Multi-P40 / `GP102` `B = 1` Roofline expectation:** At single-stream `B = 1` decode, MoE and dense linear layers operate around `~2–4 FLOP/byte`—an order of magnitude below Pascal's compute-to-bandwidth ridge (`~34.6 FLOP/byte` on Tesla P40 `~12 TFLOPS / 347 GB/s`, `~25.4 FLOP/byte` on GTX 1070 `~6.5 TFLOPS / 256 GB/s`). In that memory-bound regime, **`v3` (`e5e44bf`) targets `~1.00x` bandwidth neutrality on `MMVQ` / `MMID` weights** (eliminating `v2`'s `Q3_K` register-occupancy drops and `IQ2_XS`/`Q3_K` `MUL_MAT_ID` fusion spills), while delivering major speedups whenever quantized long-context KV cache, sparse QSA (`n_kv_max > 0`), speculative `B >= 2` verification, or multi-stream batching (`B = 2..8`) are active.

---

## What Changed (3 Focused Patches — v3 `e5e44bf`)

### Patch Files in `patches/` (Pick One Method)

- **Method 1 — 3-commit series (`git am -3`, recommended):** Apply `patches/0001-*.patch`, `patches/0002-*.patch`, and `patches/0003-*.patch` in order (`935c77e`, `2d14824`, `e5e44bf`).
- **Method 2 — Single combined diff (`git apply`):** Apply `patches/combined-sm61-ee46715-to-e5e44bf.patch` (identical `9`-file `+1,476 / -10` diff).
- **Important:** Apply **either** `0001..0003` **or** `combined-sm61-ee46715-to-e5e44bf.patch` — **never both**. All superseded `v1`/`v2` patches have been removed.

1. **`patches/0001-cuda-sm_61-native-dp4a-GQA-FlashAttention-batch-1.8-.patch`** (`935c77e`)
   - Adds `flash_attn_ext_dp4a_sm61` (`D in {128, 256}`, `B = 1..8`, `Q8_0`/`Q4_0`/`Q4_1` KV) with compressed `KV_smem` staging (`2,560..8,704 B`/block), pure `int8x4` `__dp4a` on `Q8_0` K, algebraic `-8 * Q_ds.y` zero-point folded `__dp4a` on `Q4_0` K, and FP32 register `P * V` accumulation (avoiding Pascal's `1:64` FP16 throughput penalty).
   - **v3:** Enables upstream sparse-mask compaction (`use_sparse = true`, extending `ggml_cuda_flash_attn_ext_compact_mask` cleanly from `ncols1 in {1, 8}` to `{1, 2, 4, 8}` via `compact_mask_kernel_t` when `ncols1 * n_kv_max <= n_kv / 2`), eliminating `v2`'s per-tile mask scan and 5th `__syncthreads` barrier on `kpool = 4` QSA workloads (**`4.19x..22.67x`** on `16K` QSA, **`1.41x..2.20x`** even with disjoint `B = 6` masks); routes dense `B=5..8` (`n_kv_eff > 2048` on `D=128` / `Hkv<=2` / `GQA%8==0`, and `8K B=6` `kpool=4` when `!use_sparse`) and `D=128 GQA%8==0` (`n_kv_eff <= 512 || > 2048`) to `flash_attn_tile` cleanly; fixes `!gqa_opt_applies` per-head mask dispatch; falls back to stock `flash_attn_ext_vec` for `D=128 B=1` dense short KV (`<=512` or `Hkv<=2, <=1024`); and leaves `fattn-tile.cuh` and `flash_attn_ext_vec` untouched (`0` new spills).
2. **`patches/0002-cuda-sm_61-add-lop3-unpackers-enable-dense-ncols-1-f.patch`** (`2d14824`)
   - Adds compile-time verified `lop3.b32` bit-unpackers (`lop3-sm61.cuh`) plus `mul_pow2_sub1_ptx` (`shl.b32 + sub.u32` replacing `*63, *7, *255` `XMAD` chains) and `* 0x0081u` 16-bit nibble expansion. **v3** preserves exact upstream `MMVQ` register counts across `Q3_K`, `Q4_K`, `Q6_K`, `IQ3_XXS`, and `IQ3_S` (using only single-op `lop3_and_or` in `vec_dot_q5_K_q8_1_impl_vmmq`, eliminating `Q3_K` `N=1` `REG:82 -> 92` and `Q6_K`/`IQ3_S` occupancy cliffs).
   - Restricts `sm_61` fusion in `fusion.cu` strictly to `GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DP4A && tensor->op == GGML_OP_MUL_MAT` (`ncols_dst == 1` dense), eliminating all `GGML_OP_MUL_MAT_ID` `STACK:16` MoE fusion spills (`IQ2_XS`, `Q3_K`, `IQ3_*`, `IQ2_*`, `IQ1_M`, `TQ2_0`).
   - Adds register-streamed `mul_mat_q_few_dp4a` (`__launch_bounds__(128, 4)`, `0 B` weight/activation smem, guarded with `GGML_CUDA_CC_IS_NVIDIA`) dispatched at `min_ncols = 7` for `Q3_K, Q4_K, Q5_K` and `8` for `Q8_0, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS` (keeping `210 B` 2B-aligned `Q6_K` on `MMVQ`).
3. **`patches/0003-cuda-sm_61-use-lop3-unpackers-and-by1-register-prefe.patch`** (`e5e44bf`)
   - Extends `lop3-sm61.cuh` unpackers into `mmq-load-tiles.cuh` and adds `__CUDA_ARCH__ == 610` `by1` activation register prefetch (`use_y1_prefetch`) in `mmq.cuh`, gated with `!fallback && J >= 24` so all `16` `fallback=true` stack spills vanish and sparse `J=8,16` MoE `MUL_MAT_ID` retains `4` blocks/SM while keeping full `J=64` prefill gains.

### Key Negative Findings (Preserved in [`docs/TECHNICAL_DOSSIER.md`](./docs/TECHNICAL_DOSSIER.md))

- **Do not swap `(j, i) -> (i, j)` loops in `mmvq.cu`:** Inflates `ncols = 4..8` registers past `128`/`168`-reg GP104 occupancy cliffs and regresses `pp4`.
- **Do not lower `mul_mat_q_few_dp4a` below `B = 7`:** Coalesced `MMVQ` beats `mul_mat_q_few_dp4a` by `+17%..+33%` across `B = 2..5`; crossover begins cleanly at `B = 7..8`.
- **Do not add `#pragma unroll` on `k01` in `mmq-vec-dot.cuh`:** Causes `STACK` spills at `J = 64` prefill and drops `pp512` by up to `-28.2%`.
- **Single-buffered `KV_smem` vs Split `K_smem + V_smem` (`iter4` ablation):** Splitting `K_smem + V_smem` (`4 -> 2` `BAR.SYNC` barriers per tile, documented in [`benchmarks/iter4_split_smem_ablation.md`](./benchmarks/iter4_split_smem_ablation.md)) improved `B = 1` `<256, 1, 4>` by **`+2.64%`**, but slowed `B = 4` `<256, 4, 4>` by **`-3.71%`**, so single-buffered `KV_smem` was retained overall.

---

## Option A: Agent-Driven Adoption (Recommended)

Use [`AGENT_ADOPT_PROMPT.md`](./AGENT_ADOPT_PROMPT.md) to have a coding agent:
1. Inspect your live `llama.cpp` checkout, build flags, GPU capabilities, and service configuration read-only,
2. Apply `./patches/0001..0003` inside a clean isolated git worktree (porting minimally if upstream drifted),
3. Build with `-DGGML_CUDA_FORCE_MMQ=ON`, audit `STACK:0` telemetry via [`scripts/dump_telemetry.sh`](./scripts/dump_telemetry.sh), and run `test-backend-ops`,
4. Identify an appropriate local model, run matched baseline-vs-patched benchmarks via [`scripts/bench_ab.sh`](./scripts/bench_ab.sh) + [`scripts/parse_results.py`](./scripts/parse_results.py) and `llama-perplexity`, and
5. **Ask your explicit confirmation** before staging a side-by-side cutover with 1-line rollback.

---

## Option B: Manual Worktree Apply, Build & Benchmark

```bash
# 1. Create a clean isolated worktree on upstream llama.cpp (ee46715 recommended)
git -C /path/to/llama.cpp worktree add -b sm61-opt /path/to/worktree ee46715

# Apply EITHER the 3-commit series:
git -C /path/to/worktree am -3 /path/to/llama-cpp-sm61-optimizations/patches/0001-*.patch \
                              /path/to/llama-cpp-sm61-optimizations/patches/0002-*.patch \
                              /path/to/llama-cpp-sm61-optimizations/patches/0003-*.patch
# OR the equivalent single combined patch (do NOT apply both):
# git -C /path/to/worktree apply /path/to/llama-cpp-sm61-optimizations/patches/combined-sm61-ee46715-to-e5e44bf.patch

# 2. Build Release for sm_61 with MMQ enabled (add -DGGML_VULKAN=ON etc. if co-serving)
cmake -S /path/to/worktree -B /path/to/worktree/build-sm61 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_CUDA_FORCE_MMQ=ON \
  -DGGML_NATIVE=ON -DGGML_CPU_REPACK=ON
cmake --build /path/to/worktree/build-sm61 --target llama-bench llama-server llama-perplexity test-backend-ops

# 3. Verify zero register spills (STACK:0 / LOCAL:0) & kernel unit correctness
./scripts/dump_telemetry.sh /path/to/worktree/build-sm61/bin/libggml-cuda.so res_usage.txt
CUDA_VISIBLE_DEVICES=0 /path/to/worktree/build-sm61/bin/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT,SWIGLU,GEGLU,MUL_MAT

# 4. Run A/B benchmarks on any GGUF model (or preset ud_q4_k_xl / ud_q3_k_xl / ud_iq3_xxs under MODEL_DIR)
./scripts/bench_ab.sh /path/to/baseline-build baseline "/path/to/your-model.gguf" quick
./scripts/bench_ab.sh /path/to/worktree/build-sm61 sm61 "/path/to/your-model.gguf" quick
./scripts/parse_results.py baseline sm61
```

Optional environment overrides for `scripts/bench_ab.sh`: `CUDA_DEV=0`, `DEVICE_NAME=CUDA0`, `THREADS=8`, `PORT=18199`, `MODEL_DIR=~/ai_models`, `RUN_MTP=auto|0|1`, `LLAMA_SWAP_URL=http://127.0.0.1:<port>`, `ALLOW_SWAP_UNLOAD=0|1`, `OUT_DIR=...`.

`scripts/bench_ab.sh` is **read-only and fail-closed by default**: when `LLAMA_SWAP_URL` is set, it runs a read-only `GET /running` check and aborts if the router is unreachable or any model is active (`ALLOW_SWAP_UNLOAD=0`). Only set `ALLOW_SWAP_UNLOAD=1` if you explicitly want the harness to evict loaded router models before benchmarking.

## Relationship to Other Pascal Patch Sets (`madsteph74/pascallama.cpp`)

If you are evaluating existing Pascal optimizations for `llama.cpp`, these two projects target **orthogonal subsystems and workload regimes** rather than competing on the same codepaths:

| Dimension | [`madsteph74/pascallama.cpp`](https://github.com/madsteph74/pascallama.cpp) | `llama-cpp-sm61-optimizations` (This Repo) |
| :--- | :--- | :--- |
| **Scope** | 2-file config/header tweak (`mmq-config-pascal-dp4a.cuh`, `mmq-vec-dot.cuh`) | Dedicated `sm_61` CUDA kernels + dispatch (`fattn-dp4a-sm61.cuh`, `mul_mat_q_few_dp4a`, spill-audited MMQ tuning) |
| **Core Mechanism** | Raises Pascal MMQ tile widths (`mmq_y = 96`) and enables `#pragma unroll` in MMQ inner loops | Eliminates standalone `Q8_0`/`Q4_0 -> FP16` KV staging via compressed shared-memory `dp4a` FlashAttention (`B = 1..8`, `D in {128, 256}`) and bridges the small-batch `B = 2..8` matmul gap |
| **FlashAttention / KV** | Stock upstream behavior (retains `dequantize_block_*_f16` staging pass) | **2.0x faster quantized-KV FlashAttention** (`0 ms` FP16 staging overhead) |
| **Primary Workload** | Bulk prompt prefill (`MMQ`), `ubatch <= 32` MoE expert caching, multi-P40 splits | Long-context decode (`q8_0` / `q4_0` KV), MTP / speculative verification (`pp = 2..8`), and small-batch multi-stream serving |

**Compatibility note:** Patches 1 and 2 in this repository (FlashAttention and `mul_mat_q_few_dp4a`) touch completely separate files from `pascallama.cpp`. If experimenting with wider `mmq_y = 96` tiles and loop unrolling alongside this set, verify `-Xptxas=-v` reports `0 bytes spill stores/loads` across your target quantizations to avoid local-memory spill regressions on `sm_61`.

---

## Field Notes

https://nocthoughts.com/2026/12/03/pascal-sm61-cuda-optimizations-for-llama-cpp.html

## Support Efforts

https://ko-fi.com/nocthoughts

## Credits & Acknowledgments

- **Kenneth Perry** — Author, hardware methodology, validation, and live deployment integration
- **Gemini 4 Carbon** — Lead architectural planning, GP104 register/occupancy analysis, negative-ablation diagnosis, and review
- **Gemini 4 Hydrogen** — Execution subagents for CUDA kernel authoring, `cuobjdump`/`nsys` telemetry loops, and A/B benchmarking
- **Upstream `llama.cpp` / `The ggml authors`** — Base `ggml-cuda` framework and MIT-licensed foundation

## License

Released under the **MIT License** ([`LICENSE`](./LICENSE)) for frictionless compatibility with upstream `llama.cpp`.
