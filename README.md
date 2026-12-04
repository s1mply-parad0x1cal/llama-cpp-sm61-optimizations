# NVIDIA Pascal (`sm_61`) CUDA Optimizations for `llama.cpp`

Targeted `ggml-cuda` kernel optimizations for NVIDIA Pascal **Compute Capability `6.1` (`sm_61`)** GPUs (tested on GeForce GTX 1070 Founders Edition `8 GiB` GDDR5 @ `256 GB/s`, `llama.cpp` `ee46715` / `b12927`), delivering **`+38.9%..+40.0%`** isolated `llama-bench` verification microbatch throughput (`pp=2 @ d=16384`), up to **`+25.4%`** (`pp=8 @ d=16384`), and up to **`+19.3%`** long-context `q4_0` decode (`d=8192`), with **zero stack spills (`STACK:0`)**. In single-request `llama-server` `draft-mtp` tests, post-prefill generation speed reached up to **`+14.9%` `tg tok/s`** (**`+6.5%`** full-request wall-clock speedup on `5,255` prompt + `192` generated tokens), while several sampled (`temp=0.7`) and `n-max=3` cases ran slower (`0.933x..0.993x` `tg`) due to shifted draft acceptance (`+-5..7` pp) and greedy trajectory divergence (`DIFF!`), despite `0.0000` delta on a short 6-chunk (`3,072`-token) teacher-forced `llama-perplexity` check.

All changes are confined strictly to `ggml/src/ggml-cuda/` (`10` files, `+1,417 / -19` lines) and gated to Pascal `dp4a` (`__CUDA_ARCH__ == 610` / `GGML_CUDA_CC_DP4A`), leaving non-Pascal CUDA, Vulkan, and CPU backends untouched.

---

## Supported Hardware

| Status | Architecture / GPUs | Notes |
|---|---|---|
| **Supported (`sm_61`)** | GTX 1060, GTX 1070, GTX 1070 Ti, GTX 1080, GTX 1080 Ti, TITAN X (Pascal), TITAN Xp, Tesla P4, Tesla P40, Quadro P-series | Native `IDP4A` (`__dp4a`), `LOP3.LUT` (`lop3.b32`), `65,536` regs/SM, `96 KB` shared memory/SM |
| **Not targeted (`sm_60`)** | Tesla P100 (`GP100`) | `sm_60` lacks hardware `__dp4a`; remains on upstream fallback |
| **Other CUDA / Vulkan / CPU** | Volta+ (`sm_70+`), Vulkan, CPU | Unchanged; validated regression-free in mixed `CUDA 61 + Vulkan + CPU` builds |

---

## Headline Results (`Qwen3.5-9B-MTP` on GTX 1070 FE `8 GiB`)

Baseline: upstream `llama.cpp` `ee46715` (`Release`, `-DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_CUDA_FORCE_MMQ=ON`).
Patched: `ee46715` + [`patches/0001..0003`](./patches/) (`6d7db93`). Full dataset in [`benchmarks/phase4_comparison.md`](./benchmarks/phase4_comparison.md).

### 1. Isolated Kernel & Verification Step Throughput (`llama-bench`, `r=5`)

| Workload | KV Cache | `UD-Q4_K_XL` | `UD-Q3_K_XL` | `UD-IQ3_XXS` |
|---|---|---:|---:|---:|
| `tg=128` (`d=0`) | `q8_0/q8_0` | `26.63 -> 27.88` (**`+4.7%`**) | `28.93 -> 29.41` (**`+1.7%`**) | `27.23 -> 29.16` (**`+7.1%`**) |
| `tg=64` (`d=16384`) | `q8_0/q8_0` | `22.93 -> 25.64` (**`+11.8%`**) | `24.78 -> 27.02` (**`+9.1%`**) | `23.38 -> 26.44` (**`+13.1%`**) |
| `tg=64` (`d=8192`) | `q4_0/q4_0` | `22.83 -> 26.78` (**`+17.3%`**) | `24.63 -> 28.31` (**`+15.0%`**) | `23.29 -> 27.77` (**`+19.3%`**) |
| `pp=2` (`d=16384`, isolated `ub=8`) | `q8_0/q8_0` | `32.28 -> 44.96` (**`+39.3%`**) | `32.90 -> 46.06` (**`+40.0%`**) | `32.23 -> 44.75` (**`+38.9%`**) |
| `pp=8` (`d=16384`, batch `8`) | `q8_0/q8_0` | `79.37 -> 95.71` (**`+20.6%`**) | `79.90 -> 100.20` (**`+25.4%`**) | `79.12 -> 86.01` (**`+8.7%`**) |
| `pp=512` (`d=0`, bulk prefill) | `q8_0/q8_0` | `538.57 -> 541.47` (`+0.5%`) | `502.76 -> 508.31` (`+1.1%`) | `608.49 -> 616.48` (`+1.3%`) |

### 2. End-to-End `llama-server` (`draft-mtp`) Throughput vs. Request Latency (`r=1`, `cache_prompt: false`)

Selected single-request server timings contrasting post-prefill generation (`tg tok/s`, acceptance %) against total HTTP request wall time (`wall_s`, which includes uncached prompt prefill — all 18 rows in [`benchmarks/phase4_comparison.md`](./benchmarks/phase4_comparison.md)):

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

---

## What Changed (3 Focused Patches)

1. **`patches/0001-cuda-sm_61-native-dp4a-GQA-FlashAttention-batch-1.8-.patch`** (`7d6a911`)
   - Adds `flash_attn_ext_dp4a_sm61` (`D in {128, 256}`, `B = 1..8`, `Q8_0`/`Q4_0`/`Q4_1` KV) with compressed `KV_smem` staging (`2,560..8,704 B`/block), pure `int8x4` `__dp4a` on `Q8_0` K, algebraic `-8 * Q_ds.y` zero-point folded `__dp4a` on `Q4_0` K, and FP32 register `P * V` accumulation (avoiding Pascal's `1:64` FP16 throughput penalty).
   - Eliminates `dequantize_block_q8_0_f16` (`920.34 ms -> 0 ms` on `nsys B=4, d=4096`) and cuts FlashAttention GPU time nearly in half (`1,899.73 -> 951.24 ms`, `1.997x`).
2. **`patches/0002-cuda-sm_61-add-lop3-unpackers-enable-ncols-1-fusion-.patch`** (`7f546c8`)
   - Adds compile-time verified `lop3.b32` bit-unpackers (`lop3-sm61.cuh`) wired into `vecdotq.cuh` (`Q3_K`, `Q5_K`, `Q6_K`, `IQ3_XXS`, `IQ3_S`, `Q4_K`/`Q5_K` scales).
   - Enables `ncols_dst == 1` RMSNorm/GLU kernel fusion on `sm_61` in `fusion.cu`.
   - Adds register-streamed `mul_mat_q_few_dp4a` (`__launch_bounds__(128, 4)`, `0 B` weight/activation smem) dispatched at its empirical crossover (`min_ncols = 7` for `Q3_K..Q6_K`, `8` for `Q8_0, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS`).
3. **`patches/0003-cuda-sm_61-use-lop3-unpackers-and-by1-register-prefe.patch`** (`6d7db93`)
   - Extends `lop3-sm61.cuh` unpackers into `mmq-load-tiles.cuh` and adds `__CUDA_ARCH__ == 610` `by1` activation register prefetch (`use_y1_prefetch`) in `mmq.cuh` while maintaining `STACK:0` across all `132` active `mul_mat_q` instantiations.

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
git -C /path/to/worktree am -3 /path/to/llama-cpp-sm61-optimizations/patches/0001-*.patch \
                              /path/to/llama-cpp-sm61-optimizations/patches/0002-*.patch \
                              /path/to/llama-cpp-sm61-optimizations/patches/0003-*.patch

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
