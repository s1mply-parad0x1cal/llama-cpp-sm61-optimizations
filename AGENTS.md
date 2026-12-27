# AGENTS.md — `llama-cpp-sm61-optimizations`

NVIDIA Pascal (`sm_61`, `GP104`/`GP102`) `ggml-cuda` optimization patch stack for `llama.cpp`.

## Canonical Pin & Patch Stack
- **Base commit:** `llama.cpp` `868803eb` -> **v4** `7f5e678` (`3` commits: `e4880c1`, `01e55bd`, `7f5e678`; `10` files under `ggml/src/ggml-cuda/`, `+1,520 / -9`)
- **Apply ONE method only (never both):**
  - Series: `git am -3 patches/00*.patch` (`0001..0003`)
  - Combined: `git apply patches/combined-sm61-868803eb-to-7f5e678.patch`
- **Build flag note:** Pass `-DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q4_1-q4_1;q8_0-q8_0;f16-f16;bf16-bf16"` (at minimum `q8_0-q8_0` and `q4_0-q4_0`). Exclude `f8_e4m3` on Pascal `sm_61` — unsupported hardware type that wastes compile time.
- **Not targeted:** Tesla P100 (`sm_60` / `GP100`) lacks hardware `__dp4a`.

## Active vs. Archived / Ignored Paths
- **Active tracked:** `README.md`, `AGENT_ADOPT_PROMPT.md`, `docs/TECHNICAL_DOSSIER.md`, `benchmarks/v4_rebase_868803eb.md`, `patches/0001..0003-*.patch`, `scripts/{dump_telemetry.sh,bench_ab.sh,parse_results.py}`
- **Historical archive (tracked, `ee46715` `v1–v3` `Qwen3.5-9B-MTP`):** `benchmarks/v3_p40_moe_qsa_rectification.md`, `benchmarks/v2_regression_rectification.md`, `benchmarks/phase4_comparison.md`
- **Untracked / local-only:** `build-*/`, `worktrees/`, `results/`

## Non-Negotiable Invariants (Dual-Backend Safe)
1. **HIP/MUSA guard (mandatory):** `vendors/hip.h` defines `__CUDA_ARCH__ 1300`. Scope all `sm_61` kernels/helpers with `!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)` + `__CUDA_ARCH__ == 610` / `GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DP4A`.
2. **Dead-stub rule:** Use `#if defined(GGML_USE_HIP) __builtin_trap();` instead of `NO_DEVICE_CODE;` in `fattn-dp4a-sm61.cuh` and `mmq-few.cu` so `hipcc` emits zero `abort()` hostcall scratch/spill stubs.
3. **FA dispatch (`#31234`):** Keep `B=1..2`, all `sparse_4col_applies` `B=1..8`, `!tile_quant` (`Q4_1`/mixed), and `D=256` `B=3..4` on `flash_attn_ext_dp4a_sm61`; route dense `D=128` `B>=3` and `D=256` long-KV `B>=5` to `flash_attn_tile`.
4. **Fusion & MMQ guards:** Restrict `fusion.cu` on `sm_61` to `GGML_OP_MUL_MAT && src0->type != GGML_TYPE_Q3_K` (`ncols_dst==1`); keep `mmq_few_dp4a` `dst->type == GGML_TYPE_F32` at `min_ncols=7` (`Q3_K..Q5_K`) / `8` (`Q8_0, IQ*`); gate `use_y1_prefetch` in `mmq.cuh` to `!fallback && ((Q6_K && J>=40) || ((IQ3_XXS || TQ1_0) && J>=64))`.
5. **Negative ablations:** Do NOT swap `mmvq.cu` `(j,i)->(i,j)` loops, do NOT lower `mul_mat_q_few_dp4a` below `B=7`, do NOT add `#pragma unroll` on `k01` in `mmq-vec-dot.cuh`.

## Safe Fast-Path Commands
- Patch subjects (no duplicate ingest): `head -n 20 patches/00*.patch`
- Spill audit (`STACK:0`, `0 bytes spill`): `scripts/dump_telemetry.sh <build>/bin/libggml-cuda.so res_usage.txt`
- Backend unit tests (GPU idle `< 64 MiB`, `< 85 C` first):
  `CUDA_VISIBLE_DEVICES=0 <build>/bin/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT,SWIGLU,GEGLU,MUL_MAT`
- A/B bench (fail-closed when `LLAMA_SWAP_URL` is set; never pass `ALLOW_SWAP_UNLOAD=1` without approval):
  `LLAMA_SWAP_URL=http://127.0.0.1:18080 scripts/bench_ab.sh <build> <tag> <model.gguf> quick && scripts/parse_results.py <base_tag> <new_tag>`
- Multi-stream `v4` (`B=1..8`) verification: use `llama-batched-bench` (see `benchmarks/v4_rebase_868803eb.md`).
