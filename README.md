# NVIDIA Pascal (`sm_61`) CUDA Optimizations for `llama.cpp`

Targeted `ggml-cuda` kernel optimizations for NVIDIA Pascal **Compute Capability `6.1` (`sm_61`)** GPUs (tested on GeForce GTX 1070 Founders Edition `8 GiB` GDDR5 @ `256 GB/s`, `llama.cpp` `ee46715` / `b12927`), delivering up to **`+40.0%` speculative verify throughput (`B=2 @ 16K`)**, **`+25.4%` (`B=8`)**, **`+19.3%` long-context `q4_0` decode**, and **`+14.9%` end-to-end `draft-mtp` generation** with **zero stack spills (`STACK:0`)** and **`0.000000` perplexity delta**.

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

| Workload | KV Cache | `UD-Q4_K_XL` | `UD-Q3_K_XL` | `UD-IQ3_XXS` |
|---|---|---:|---:|---:|
| `tg=128` (`d=0`) | `q8_0/q8_0` | `26.63 -> 27.88` (**`+4.7%`**) | `28.93 -> 29.41` (**`+1.7%`**) | `27.23 -> 29.16` (**`+7.1%`**) |
| `tg=64` (`d=16384`) | `q8_0/q8_0` | `22.93 -> 25.64` (**`+11.8%`**) | `24.78 -> 27.02` (**`+9.1%`**) | `23.38 -> 26.44` (**`+13.1%`**) |
| `tg=64` (`d=8192`) | `q4_0/q4_0` | `22.83 -> 26.78` (**`+17.3%`**) | `24.63 -> 28.31` (**`+15.0%`**) | `23.29 -> 27.77` (**`+19.3%`**) |
| `pp=2` (`d=16384`, MTP verify) | `q8_0/q8_0` | `32.28 -> 44.96` (**`+39.3%`**) | `32.90 -> 46.06` (**`+40.0%`**) | `32.23 -> 44.75` (**`+38.9%`**) |
| `pp=8` (`d=16384`, batch `8`) | `q8_0/q8_0` | `79.37 -> 95.71` (**`+20.6%`**) | `79.90 -> 100.20` (**`+25.4%`**) | `79.12 -> 86.01` (**`+8.7%`**) |
| `pp=512` (`d=0`, bulk prefill) | `q8_0/q8_0` | `538.57 -> 541.47` (`+0.5%`) | `502.76 -> 508.31` (`+1.1%`) | `608.49 -> 616.48` (`+1.3%`) |
| `draft-mtp` `ctx4k_greedy` (`llama-server`) | `q8_0/q8_0` | `31.68 -> 31.97` (`+0.9%`, `n=2`) | `33.82 -> 36.19` (**`+7.0%`**, `n=2`) | `25.94 -> 29.79` (**`+14.9%`**, `n=3`) |

- **64K + CPU `mmproj` + `draft-mtp` integration (`UD-Q4_K_XL`):** `--ctx-size 65536 -ctk q8_0 -ctv q8_0 --no-mmproj-offload --spec-type draft-mtp --spec-draft-n-max 2` generated at **`43.91 tok/s`** (`88.24%` draft acceptance) within `7,357 / 8,192 MiB` VRAM.
- **Perplexity & Correctness:** `test-backend-ops` (`CUDA0`: `FLASH_ATTN_EXT` `4466/4466`, `SWIGLU` `36/36`, `GEGLU` `36/36`, `MUL_MAT` `2845/2845`); 6-chunk `llama-perplexity` (`UD-Q4_K_XL`: `4.7172 -> 4.7172`, `UD-IQ3_XXS`: `4.8221 -> 4.8221`, `|Delta| = 0.000000`).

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

Optional environment overrides for `scripts/bench_ab.sh`: `CUDA_DEV=0`, `DEVICE_NAME=CUDA0`, `THREADS=8`, `PORT=18199`, `MODEL_DIR=~/ai_models`, `RUN_MTP=auto|0|1`, `LLAMA_SWAP_URL=http://127.0.0.1:<port>`, `OUT_DIR=...`.

---

## Credits & Acknowledgments

- **Kenneth Perry** — Author, hardware methodology, validation, and live deployment integration
- **Gemini 4 Carbon** — Lead architectural planning, GP104 register/occupancy analysis, negative-ablation diagnosis, and review
- **Gemini 4 Hydrogen** — Execution subagents for CUDA kernel authoring, `cuobjdump`/`nsys` telemetry loops, and A/B benchmarking
- **Upstream `llama.cpp` / `The ggml authors`** — Base `ggml-cuda` framework and MIT-licensed foundation

## License

Released under the **MIT License** ([`LICENSE`](./LICENSE)) for frictionless compatibility with upstream `llama.cpp`.
