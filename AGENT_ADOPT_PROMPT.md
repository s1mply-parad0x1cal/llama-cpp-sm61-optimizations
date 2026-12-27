# Invariable Agent Adoption Prompt

Copy and paste the prompt inside the code block below into your coding agent (along with the local path to this `llama-cpp-sm61-optimizations` repository if not already open in the workspace).

The prompt is designed to stay safe on live systems: it discovers your current deployment read-only, builds and tests inside an isolated git worktree, enforces **read-only and fail-closed benchmarking by default** (refusing to run or evict loaded models without explicit approval), measures A/B uplift separately from request latency, and **stops to ask for your explicit approval** before touching any live binary or service configuration.

```text
Adopt the NVIDIA Pascal (sm_61) llama.cpp ggml-cuda optimization patches from this repository against my current local llama.cpp deployment using an isolated git worktree, verify correctness and A/B uplift on an appropriate local model, and confirm with me before cutting over any live binary or service config.

Follow these 5 phases strictly in order:

## Phase 1: Read-Only Discovery (Do Not Modify Live Files)
1. Verify my GPU topology with `nvidia-smi --query-gpu=index,name,compute_cap,memory.total,memory.used,temperature.gpu --format=csv,noheader`.
   - Confirm at least one Compute Capability `6.1` (`sm_61`) Pascal GPU exists (GTX 1060/1070/1070 Ti/1080/1080 Ti, TITAN X Pascal/Xp, Tesla P4/P40, Quadro P-series). Note: Tesla P100 is `sm_60` (GP100) and does NOT have hardware `__dp4a` — stop and warn me if no `sm_61` GPU is present.
2. Locate my active `llama.cpp` deployment and build configuration:
   - Check running processes / routers / systemd units / container mounts / symlinks for `llama-server` or `llama-cli` (for example `llama-swap`, `systemd --user`, `systemctl`, `which llama-server`).
   - Record the active binary path, its `llama-server --version` / git commit, its CMake build cache (`CMakeCache.txt` if present so we preserve `GGML_VULKAN`, `GGML_CPU_REPACK`, `GGML_NATIVE`, `GGML_CUDA_FA_QUANTS`, etc.), the underlying `llama.cpp` source checkout path, and which GPU device indices/backends are active.
3. Read only the canonical context in this `sm61-optimizations` repository (avoid glob-reading `patches/*.patch`, which doubles tokens via `combined-*.patch`):
   - `AGENTS.md` (canonical invariants and dual-backend guards)
   - `README.md` (current `v4` summary and build flags)
   - `docs/TECHNICAL_DOSSIER.md` (header and current `v4` sections)
   - Patch subjects only via `head -n 20 patches/00*.patch` (read full diffs only for conflicting patches; never read `patches/combined-*.patch` alongside `00*.patch`)
   - Tracked scripts only on demand: `scripts/dump_telemetry.sh`, `scripts/bench_ab.sh`, `scripts/parse_results.py`

## Phase 2: Clean Isolated Worktree & Patch Stack Application
1. Create a clean, isolated git worktree from my `llama.cpp` repository branched at my live deployed commit (or `HEAD` if uncommitted/untagged — warn me if the checkout has local modifications):
   - Do not modify my main checkout or live binaries.
2. Prepare a clean baseline reference binary matching my live build flags (either reuse my existing untouched deployed binary via a read-only symlink/wrapper or build a matched baseline worktree build if none is cleanly callable for `llama-bench` / `test-backend-ops` / `llama-perplexity`).
3. Apply the current v4 (`7f5e678`) patch set — **either** `patches/0001-*.patch`, `patches/0002-*.patch`, and `patches/0003-*.patch` in order (`git am -3`), **or** the single combined diff `patches/combined-sm61-868803eb-to-7f5e678.patch` (`git apply`), **never both** — inside the new isolated worktree:
   - If my `llama.cpp` commit matches `868803eb`, the v4 patches apply cleanly with zero conflicts.
   - If upstream `ggml/src/ggml-cuda/` has drifted and `git am` reports conflicts, resolve minimally while strictly preserving these tested `sm_61` v4 invariants:
     - Scope new paths with `!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)` + `cc == GGML_CUDA_CC_DP4A` / `__CUDA_ARCH__ == 610` (plus `#if defined(GGML_USE_HIP) __builtin_trap()` dead-stub guards in `fattn-dp4a-sm61.cuh` and `mmq-few.cu`, and `GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DP4A` in `mmq_few_use_dp4a` with `dst->type == GGML_TYPE_F32`, plus `fusion.cu`) so non-Pascal CUDA, ROCm/HIP (`vendors/hip.h` defines `__CUDA_ARCH__ 1300`), Vulkan, and CPU paths remain completely untouched.
     - Keep single-buffered `KV_smem` (`__launch_bounds__(128, 2)`) and sparse-mask compaction (`use_sparse = true`, extending `launch_mask_to_sparse_indices` cleanly to `ncols1 in {1, 2, 4, 8}` with `ncols1 in {2, 4}` capped at `nthreads = 512` for `0` stack spills when `ncols1 * n_kv_max <= n_kv / 2`) in `fattn-dp4a-sm61.cuh` / `fattn.cu`.
     - Preserve the v4 `#31234`-aware FA dispatch guards: when `ggml_cuda_flash_attn_ext_tile_can_use_quant(cc, dst)` is true (`Q4_0/Q4_0` or `Q8_0/Q8_0`) and `!sparse_4col_applies`, route dense `D = 128` `B >= 3` and `D = 256` long-KV `B >= 5` to `BEST_FATTN_KERNEL_TILE` while keeping `B = 1..2`, all `sparse_4col_applies` `B = 1..8`, `!tile_quant` (`Q4_1`/mixed KV), and `D = 256` `B = 3..4` (`GQA <= 4` or short KV) on `flash_attn_ext_dp4a_sm61`; keep `kv_mask_aligned` on `gqa_ratio == 1` and dense `D = 128 B = 1` short-KV fallback in `fattn-vec.cuh`; leave `fattn-tile.cuh` and internal `flash_attn_ext_vec` untouched.
     - Keep `fusion.cu` restricted on `sm_61` strictly to `tensor->op == GGML_OP_MUL_MAT && src0->type != GGML_TYPE_Q3_K` (`ncols_dst == 1`) — do NOT fuse `GGML_OP_MUL_MAT_ID` (`STACK:16` MoE spills) or `GGML_TYPE_Q3_K` (`82 -> 86/92` reg occupancy drop) on `sm_61`. Keep `mul_pow2_sub1_ptx` in `lop3-sm61.cuh`, keep `vecdotq.cuh` untouched on `Q3_K`/`Q4_K`/`Q6_K`/`IQ3_XXS`/`IQ3_S` (using only single-op `lop3_and_or` in `vec_dot_q5_K_q8_1_impl_vmmq`), and keep `mmvq.cu`'s native `(j, i)` loop order.
     - Keep `mul_mat_q_few_dp4a` at `__launch_bounds__(128, 4)` and `min_ncols = 7` (`Q3_K..Q5_K`) / `8` (`Q8_0, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS`), keeping `Q6_K` (`210 B`) on `MMVQ`.
     - Gate `use_y1_prefetch` in `mmq.cuh` strictly to `4`-block/SM unified-MMA-layout kernels (`!fallback && ((Q6_K && J >= 40) || ((IQ3_XXS || TQ1_0) && J >= 64))`) so `#35431`'s `80`-reg `Q4_K`/`Q3_K`/`Q5_K` `J = 64` prefill retains `6` blocks/SM, and do NOT add `#pragma unroll` to `k01` in `mmq-vec-dot.cuh`.
   - **Expected workload regime note (`GP102` / multi-P40):** Pure `B = 1` decode on bandwidth-bound weights (`~2–4 FLOP/byte` vs Pascal's `~25–35 FLOP/byte` ridge) is expected to be ~neutral (`1.00x`); wins target quantized long-context KV, sparse QSA (`n_kv_max > 0`), speculative `B >= 2` verification, and multi-stream serving (`B = 2..8`).

## Phase 3: Isolated Build, Register/Spill Audit & Unit Tests
1. Build in a clean Release build directory inside the worktree using my live CMake flags plus `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_CUDA_FORCE_MMQ=ON`. If `ccache` is installed, also pass `-DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache` for cross-worktree cache reuse. Set `-DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q4_1-q4_1;q8_0-q8_0;f16-f16;bf16-bf16"` (at minimum `q8_0-q8_0` and `q4_0-q4_0`) so `flash_attn_ext_dp4a_sm61` compiles cleanly without wasting compile time on unsupported `f8_e4m3` Pascal FA kernels.
2. Run `scripts/dump_telemetry.sh <path/to/libggml-cuda.so_or_llama-bench>` (override `CUOBJDUMP` if needed) and verify `STACK:0` / `0 bytes spill` (`0 stack frame, 0 bytes spill stmt`) on active `flash_attn_ext_dp4a_sm61`, `mul_mat_q_few_dp4a`, active `mul_mat_q`, and non-MoE `mul_mat_vec_q` `sm_61` kernels. Report any unexpected spills immediately.
3. Verify GPU idle state read-only (`< 64 MiB` used and `< 85 C` via `nvidia-smi`). **Hard rule:** If models are currently loaded or serving, STOP and ask for my explicit permission before unloading, evicting, or restarting any workload. Then run `test-backend-ops test` targeting `CUDA<sm61_idx>` on `-o FLASH_ATTN_EXT,SWIGLU,GEGLU,MUL_MAT` (and if co-compiled with `GGML_VULKAN` or `CPU`, verify those backends pass `test-backend-ops` cleanly too).

## Phase 4: Model Selection & Measured A/B Uplift + Parity Testing
1. Identify the best local GGUF model(s) configured for my `sm_61` GPU (checking my router/service model paths or model directory):
   - Prefer a dense or hybrid quantized model (`Q4_K`, `Q3_K`, `IQ3_XXS`, `Q5_K`, `IQ4_XS`) configured with quantized KV cache (`q8_0` or `q4_0`) that fits cleanly in VRAM alongside at least `8K` context (`16K` ideal), plus speculative `draft-mtp` if the model supports MTP.
   - If multiple equally good candidates exist and none is clearly the primary Pascal model, ask me briefly which model(s) to benchmark.
2. Ensure benchmarking stays read-only and fail-closed before each pass:
   - Verify the target GPU is idle (`< 64 MiB` used, `< 85 C`). With `scripts/bench_ab.sh`, passing `LLAMA_SWAP_URL=http://127.0.0.1:<port>` performs a **read-only fail-closed** `GET /running` check and aborts if the router is unreachable or has active models loaded. **Never** set `ALLOW_SWAP_UNLOAD=1`, call `POST /api/models/unload` / `/unload`, or stop active services unless I explicitly confirm eviction.
   - Using matched flags, run Baseline vs Patched comparisons (`scripts/bench_ab.sh` + `scripts/parse_results.py`, passing `CUDA_DEV=<idx>`, `MODEL_DIR=...`, optional `LLAMA_SWAP_URL=...`, and explicit model path(s)/slug(s); or matched `llama-bench` invocations) covering:
     - Isolated prefill/decode (`pp512`, `pp2048`, `tg128`, `q8_0/q8_0`)
     - Filled-context decode `tg64` across `d=2048,8192,16384` (`q8_0/q8_0` and `q4_0/q4_0` where supported)
     - Isolated verification microbatches `p=1,2,3,4,8` (`-ub 8 -b 8 -n 0 -d 2048,8192,16384`)
     - End-to-end `llama-server` check with `draft-mtp` (if MTP model) or standard generation check recording **both** post-prefill generation `tg tok/s` and full-request `wall_s` latency (`r >= 1`, noting whether prompt caching is disabled)
   - Run a short teacher-forced `llama-perplexity` parity check (`>= 6` chunks, `fa=on`, `q8_0/q8_0` KV) and note any greedy `llama-server` text divergence (`DIFF!`) separately.
   - If my build is mixed (`CUDA + Vulkan` or `CPU`), run a quick sanity `llama-bench` on `Vulkan`/`CPU` confirming zero regression.
3. Present a clear summary report containing:
   - Hardware, base vs patched commit, CMake flags, and spill audit result
   - `test-backend-ops`, teacher-forced `llama-perplexity`, and whether greedy `llama-server` outputs matched (`exact` vs `DIFF!`)
   - Complete A/B uplift table explicitly separating isolated `llama-bench` kernel/verification throughput from `llama-server` post-prefill `tg tok/s`, full-request `wall_s` speedup, and any sampled/`n-max` regressions
   - Any anomalies or thermals observed

## Phase 5: Explicit Approval & Reversible Live Cutover
1. **STOP and ask for my explicit confirmation** before overwriting or changing any live binary, symlink, service file, or router configuration.
2. Once I approve, stage the verified build side-by-side in a new versioned directory (preserving my untouched baseline binary AND backing up my router/service config with a documented 1-line rollback command), cut over cleanly, smoke-test live inference on the deployed service (and non-CUDA routes if mixed), unload/reset cleanly, and report the final live status and rollback instructions.
```
