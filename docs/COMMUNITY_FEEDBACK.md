# Community Feedback & External Benchmark Log

Local log of third-party hardware reports, verification runs, and rectification passes for the `sm_61` patch stack. Initial reports evaluated **v1** (`6d7db93`) and **v2** (`327c0d4`) on `ee46715`, resolved in **v3** (`e5e44bf`), and subsequently forward-ported across `+716` upstream commits onto **`868803eb`** in the current **v4** stack (**`7f5e678`**) now shipped in [`patches/`](../patches/).

---

## 2026-12-04 — `u/jtablerd` (GTX 1080 Ti / GP102, Initial v1 `6d7db93` Stack)

### Environment & Build
- **Hardware:** NVIDIA GeForce GTX 1080 Ti (`GP102`, `sm_61`), Intel i7-8700K, PCIe 3.0 x8
- **Software:** Driver `580.196.07`, CUDA `12.6.3`
- **Comparison:** Upstream `llama.cpp` `ee46715` vs `ee46715` + `0001`–`0003`
- **Build Flags:** Identical for both builds (`-DCMAKE_CUDA_ARCHITECTURES=61`, no `GGML_CUDA_FORCE_MMQ`, no `NATIVE`)
- **Model:** `Qwen3-8B` `Q4_K_M`, fully offloaded to GPU (`GQA 4`)

### Round 1 — Correctness & Initial Speed (2K / 16K)
- **Correctness:**
  - `test-backend-ops`: `22409/22409` pass
  - Perplexity: identical
  - KLD vs base: `~0` (max `5.9e-5`) with both `f16` and `q8_0` KV cache
  - Greedy output: identical
- **Generation Speed (`Qwen3-8B` `Q4_K_M`, quantized KV `-ctk/-ctv`):**
  - `B=1`: `40.0 -> 41.2 tok/s` (`q8_0`), `39.7 -> 42.0 tok/s` (`q4_0`)
  - `B=2..6`: `+2%` to `+6%`
  - `B=8`: `99.7 -> 124.7 tok/s` (`q8_0`), `99.8 -> 128.2 tok/s` (`q4_0`) — stock flattened around `~100 tok/s` total from `B=5` upward, while patched continued scaling
  - Single stream at 16K context: `27.9 -> 30.2 tok/s` (`+8%`)

### Round 2 — Batched Sweep at 16K Context
- **Command:** `llama-batched-bench -fa on -c 17920 -npp 16384 -ntg 128 -npl 1..8 -pps -kvu`
- **Methodology:** 2 reps per build in alternating order; median spread between reps `0.15 tok/s` (max `1.38 tok/s`).
- **Prefill:** Flat everywhere (`~448 tok/s`).

#### Generation (`tok/s`, base → patched)

| B | `q4_0` KV | `q8_0` KV | `f16` KV |
|---:|---|---|---|
| 1 | 28.18 → 31.41 (`+11.5%`) | 27.95 → 30.11 (`+7.7%`) | 33.50 → 33.92 (`+1.2%`) |
| 2 | 41.65 → 52.28 (`+25.5%`) | 45.12 → 50.99 (`+13.0%`) | `-0.7%` |
| 3 | `+13.6%` | `+12.2%` | `-0.4%` |
| 4 | `+8.7%` | `+7.4%` | `-0.7%` |
| 5 | **`-6.0%`** | **`-6.9%`** | `-1.1%` |
| 6 | **`-5.4%`** | **`-6.6%`** | `-1.3%` |
| 7 | `+0.4%` | `-1.9%` | `+10.4%` |
| 8 | 84.65 → 91.23 (`+7.8%`) | `+2.8%` | 98.91 → 115.69 (`+17.0%`) |

#### Draft Speculation (16K Prompt)
- **Setup:** `Qwen3-0.6B` draft model, `15,926`-token prompt, `temp 0`, 3 reps (no MTP model available).
- **Result:** `+0.2%` to `+4.1%` decode speedup. Acceptance rate identical except `q8_0` `draft-max 4` (`37.4% -> 41.3%`).

#### Reporter's Notes & Pending Follow-Up
- `B=5..6` with quantized KV shows a consistent `~5.4%–6.9%` regression at 16K (was slightly positive at 2K).
- Reporter's hypothesis: for `GQA 4`, `Q->ne[1] >= 3` dispatches to `<D, 4, 4>`, so `B=5, 6` pad out to two 4-column blocks and the wasted KV work grows with context length.
- Large `B=7..8` gains from 2K (`+15%–28%`) mostly shrink at 16K with quantized KV.
- `f16` `B=7..8` still gains `+10.4% / +17.0%` despite not hitting the new `dp4a` FA kernel.
- **Pending from reporter:** per-patch breakdown, `FORCE_MMQ` on/off, `2K–8K` depth sweep, and `nvprof` on FA kernels.

---

## Local Triage & Watch-Items

1. **Confirming the `B=5..6` quantized-KV regression mechanism (initial v1 triage — resolved in v2 `327c0d4`):**
   - Verified against the initial **v1** `0001` patch (`7d6a911`, superseded by `1a73383` in [0001-cuda-sm_61-native-dp4a-GQA-FlashAttention-batch-1.8-.patch](../patches/0001-cuda-sm_61-native-dp4a-GQA-FlashAttention-batch-1.8-.patch)):
     - `ggml_cuda_get_best_fattn_kernel` (`fattn.cu`) raises the `BEST_FATTN_KERNEL_VEC` cutoff from `Q->ne[1] <= 2` to `Q->ne[1] <= 8` when `dp4a_sm61_supported` is true.
     - `ggml_cuda_flash_attn_ext_vec_case` (`fattn-vec.cuh`) routes `gqa_opt_applies && gqa_ratio % 4 == 0` with `Q->ne[1] >= 3` to `<D, 4, 4>`.
   - Consequently, `B=5` and `B=6` launch **2 `blockIdx.x` tiles** of `<D, 4, 4>`, streaming the entire KV cache twice per head group while masking off 3/4 (`B=5`) or 2/4 (`B=6`) of the query slots in the second tile. At 16K context, that extra full KV pass outweighs the `dp4a` kernel advantage over `fattn-tile`.
   - Note that our original GTX 1070 sweep in [phase4_comparison.md](../benchmarks/phase4_comparison.md) tested `pp=1, 2, 3, 4, 8` and did not include `B=5, 6, 7`.
   - **Candidate fixes to evaluate once `nvprof` / depth-sweep data arrives:**
     - Dispatch heuristic in `fattn.cu`: e.g., route `B=5..7` (or `B=5..6`, or `B > 4` above a KV-length threshold) back to `fattn-tile` rather than forcing `<D, 4, 4>` to do a second partially-empty KV pass.
     - Check whether `B=5..6` at `2K` still benefits enough to warrant a KV-length-dependent cutoff vs a simpler `Q->ne[1] <= 4 || Q->ne[1] == 8` rule (or testing on GTX 1070 as well).

2. **`f16` `B=7..8` `+10.4% / +17.0%` speedup:**
   - Most likely driven by `0002` / `0003` (MMQ / `lop3` unpackers / GEMM path), though `0001` also lowers `fattn-tile.cuh` `nblocks` (`3 -> 2` for `D=128`, `ncols=2,4,8,16`). The reporter's per-patch + `FORCE_MMQ` ablation will isolate which patch drives it.

3. **Draft speculation `q8_0` `draft-max 4` acceptance shift (`37.4% -> 41.3%`):**
   - Expected FP32 reduction-order sensitivity on borderline tokens, consistent with the greedy/MTP divergence note already documented in [phase4_comparison.md](../benchmarks/phase4_comparison.md).

---

## 2026-12-05 — Follow-Up Reports (`Tesla P40` QSA / `Inkling-2-Mini`) & v2 Resolution (`327c0d4`)

### Additional Regressions Reported
- **Finding 2 (`Tesla P40`, `~1.3–1.5 GHz` SM vs `346 GB/s` GDDR5X):** `Qwen3.8-Flash-Next` (`125B` MoE using Qwen Sparse Attention: `D=256`, `Hkv=2`, `2,048`-token sparse KV budget at `16K` context) regressed `-13.6%` on `B=1` `16K` decode (`-ctk q8_0 -ctv q8_0`), and `Qwen4-35B-A3B` (`--spec-draft-n-max 5` -> `B=6`) showed mixed MTP results.
- **Finding 3 (`Tesla P40`, `Inkling-2-Mini UD-Q3_K_XL`):** `-6%` to `-9%` at `B=3` (`--spec-draft-n-max 2`) on a `48`-pass looped architecture (`1,024`-token SWA + heavy `8-of-128` `Q3_K` `MUL_MAT_ID` MoE).

### v2 Rectification Summary (Full Data in [v2_regression_rectification.md](../benchmarks/v2_regression_rectification.md))
All three community findings plus three newly uncovered GP104/`cuobjdump` hazards were resolved in commits `1a73383`, `782d0dc`, and `327c0d4` (`patches/0001..0003`):
1. **Finding 1 (`B=5..8` 16K + `!gqa_opt_applies`):** Routed `B=5..8` (`n_kv_eff > 2048` on `D=128` / `Hkv<=2` / `GQA%8==0`) and `D=128 GQA%8==0` (`n_kv_eff <= 512 || > 2048`) to `BEST_FATTN_KERNEL_TILE` (`cols_per_block=32`, 1 KV pass vs 2 masked passes in `<D,4,4>`), guarded `!gqa_opt_applies` per-head masks (`0.658x -> 1.003x..1.007x`), and restored `1.000x` GP102 parity at `16K B=5..8` (`UD-Q3_K_XL` `16K` `batched-bench` now `+3.76%..+37.96%` across `B=1..8`).
2. **Finding 2 (QSA / SWA / Short Dense KV):** Added compile-time `skip_masked_tiles` (`__syncthreads_and` before loading `K` when `op_params[4] > 0`) and zero-extra-barrier pre-`V` `__syncthreads_and` skip in `fattn-dp4a-sm61.cuh`, flipping `16K` QSA (`Hkv=2, n_kv_max=2048`) from `0.731x..1.980x` (`v1`) to **`3.240x..17.782x`** (`v2`) and `16K` SWA from `0.729x..0.949x` to **`0.999x..2.064x`**. Added dense `D=128 B=1` short-KV fallback to stock `flash_attn_ext_vec`.
3. **Finding 3 (`Inkling-2-Mini` `Q3_K` MoE & `MMVQ` / `MMQ` hazards):** Replaced `*63, *7, *255` in `lop3-sm61.cuh` with PTX `mul_pow2_sub1_ptx` (`shl.b32 + sub.u32`) and `* 0x0081u`, cutting `Q3_K` MoE `IDP4A` in half (`32 -> 16`, `XMAD=90 <= base 91`) and reaching `1.005x..1.036x` on `Q3_K` `MUL_MAT_ID`; restored `REG:79`/`REG:96` `MMVQ` occupancy on `Q4_K`/`Q5_K`/`IQ3_XXS` (`UD-IQ3_XXS` `2K B=3` `-1.46% -> +1.82%`, `16K B=3` `+11.02%`); kept `210 B` `Q6_K` on `MMVQ`; gated `mmq.cuh` `use_y1_prefetch` with `!fallback && J >= 24` (`IQ3_XXS` `MMID` `N=5..8` `0.929x..0.949x -> 1.029x..1.050x`); and reverted `fattn-tile.cuh` & `flash_attn_ext_vec` internal edits—bringing newly spilled kernels across all `8,300` CUDA kernels from `19` (`v1`) down to **`0`** (`22,409/22,409` `CUDA0` pass, `Mean KLD <= 1e-6` on both `f16` and `q8_0` KV).

---

## 2026-12-06 — Twin Tesla P40 (`GP102`) Re-Test on `v2` (`327c0d4`) & `v3` Rectification (`e5e44bf`)

### Re-Test Summary Reported (`v1.1.1` Base vs `v2 327c0d4`, Twin P40, `q8_0` KV)
- **`Qwen4-35B-A3B` (`IQ4_XS`):** Live path flipped from **`-10.48%` (`v1`) → `+1.06%` (`v2`)** (speculative verify pass fixed — the one workload where `v2` rectifications landed on P40).
- **`Inkling` (`Q3_K` MoE):** `llama-bench tg128` remained **`-6.49%`** vs `v1`'s `-6.32% / -6.18% / -6.35%` (`mul_pow2_sub1` showed zero measurable change on P40). Live improved (`-4.17%` vs `v1`'s `-5.7% / -6.9% / -9.5%`) but stayed negative.
- **`16K` Long-Context Probe (`B = 1`, `q8_0` KV):** **`-20.86%`** (`stock 19.27 -> v2 15.25 tok/s`), worse than `v1`'s `-13.62%` (contrasting with dense `UD-Q3_K_XL` `16K` `+3.7%..+39%` on GTX 1070).
- **`Qwen3.8-Flash-Next` (`IQ2_XS` `125B` MoE):** The `+149.85%` short-prompt spike was traced to a **stock baseline drift artifact** (`9.63 -> 6.27 tok/s` between sweeps while `v2` held steady at `~15–15.7 tok/s`), while all four Live samples were negative (`-0.7% / -2.4% / -9.0% / -10.1%`).

### Roofline Validation + 3 Exact Code Root Causes Found Locally
- **Roofline validation (`~2–4 FLOP/B` at `B = 1`):** The tester's operational-intensity diagnosis is fundamentally accurate for multi-P40 `B = 1` serving: at `~2–4 FLOP/byte` vs Pascal's compute-to-bandwidth ridge (`~34.6 FLOP/byte` on P40 `~12 TFLOPS / 347 GB/s`, `~25.4 FLOP/byte` on GTX 1070 `~6.5 TFLOPS / 256 GB/s` — note the report's `192 GB/s` number corresponds to GTX 1060), `B = 1` weight streaming is strictly memory-bandwidth-bound. Reducing `LOP3`/`DP4A` instruction counts cannot accelerate DRAM weight reads there, whereas any extra barrier, occupancy drop, or register spill immediately slows down the kernel.
- **Three concrete code/dispatch defects uncovered in `v2` (`cuobjdump`, GGUF header inspection & `sm61_microbench`):**
  1. **`Inkling` `Q3_K` `tg128` (`-6.49%`):** `mul_mat_vec_q_moe` only runs when `has_ids && ncols_dst > 1`; single-token `B = 1` MoE decode runs `mul_mat_vec_q<Q3_K, 1>` (`nwarps = 2`). Inside `vecdotq.cuh`, `sm61_q3_k_s8x4` / `sm61_q6_k_s8x4` / `sm61_negate_pos_s8x4_nibble` inflated `Q3_K ncols=1` registers (`REG: 82 -> 92`, dropping `11 -> 10` blk/SM; `0.918x` on `grid3 MMID Q3_K N=1`), `Q6_K ncols=1 fused` (`REG: 56 -> 62`, `18 -> 16` blk/SM), and `IQ3_S ncols=2,8` (`96 -> 100` and `168 -> 172`). Because `Inkling` uses indexed relative bias (`attn_rel_bias`), `flash_attn_ext_dp4a_sm61` never runs on `Inkling`.
  2. **`Flash-Next` (`IQ2_XS`) Live (`-0.7%..-10.1%`):** `fusion.cu:165` (`cc != GGML_CUDA_CC_DP4A`) unintentionally enabled `GGML_OP_MUL_MAT_ID` (`gate + up + SwiGLU`) fusion on `sm_61`. `mul_mat_vec_q_moe<type, 2, true>` had **`STACK: 16` register spills** on `IQ2_XS` (`Flash-Next`), `Q3_K` (`Inkling`), `IQ2_XXS`, `IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ1_M`, and `TQ2_0` (whereas `Qwen4`'s `IQ4_XS` was `STACK: 0`, explaining why `Qwen4` Live improved `+1.06%` while `Flash-Next` regressed up to `-10.8%` at `N=5` in `p40_mmid_glu`).
  3. **`16K B = 1` QSA Probe (`-20.86%`):** GGUF metadata for `Qwen3.8-Flash-Next` and `Qwen4` shows `attention.compress_ratios = 4` (`kpool = 4`, `512 × 4 = 2,048` selected tokens across `16,384`). Each 32-row tile spans `8` pools, so `66%–100%` of tiles contain `>= 1` live pool, defeating `v2`'s `skip_masked_tiles` while paying a **5th `__syncthreads` barrier/tile** + serialized pre-`K` `maskh` read (`D=128 kpool=4` dropped to `0.709x..0.950x`).

### `v3` (`e5e44bf`) Resolution (Full Gate 1–4 Matrix in [v3_p40_moe_qsa_rectification.md](../benchmarks/v3_p40_moe_qsa_rectification.md))
All three root causes are fixed in `v3` (`935c77e`, `2d14824`, `e5e44bf`):
1. **`vecdotq.cuh` (`2d14824`):** Reverted `sm61` `MMVQ` overrides on `Q3_K`, `Q6_K`, and `IQ3_S` (retaining only single-op `lop3_and_or` in `vec_dot_q5_K_q8_1_impl_vmmq` which saves `VMMQ` registers cleanly), restoring exact `ee46715` occupancy everywhere (`Q3_K MMID N=1` `0.918x -> 0.997x`).
2. **`fusion.cu` (`2d14824`):** Restricted `sm_61` fusion strictly to `GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DP4A && tensor->op == GGML_OP_MUL_MAT`, eliminating all `MUL_MAT_ID` `STACK:16` spills (`IQ2_XS MMID_GLU N=5` `0.892x -> 1.004x`) while keeping dense `B = 1` fusion gains.
3. **`fattn-dp4a-sm61.cuh` & `fattn.cu` (`935c77e`):** Wired upstream sparse-mask compaction (`use_sparse = true`, extending `ggml_cuda_flash_attn_ext_compact_mask` cleanly to `ncols1 in {1, 2, 4, 8}` via `compact_mask_kernel_t` when `ncols1 * n_kv_max <= n_kv / 2`), cutting `kpool = 4` `16K` QSA down to `64` dense tiles (`4` barriers/tile) — delivering **`4.19x..22.67x`** (`1.41x..2.20x` on disjoint `B = 6` masks), recovering `8K B = 6` (`D=128`) `0.820x -> 1.000x`, passing `48/48` `verify_sparse`, `22,409/22,409` `test-backend-ops`, `0` spills across `8,304` kernels, bit-exact PPL, and `Mean KLD <= 1e-6` (`f16` & `q8_0` KV). Note: even with `v3`, pure `B = 1` MoE/dense weight streaming on `GP102` (`~2–4 FLOP/B`) is expected to be **bandwidth-neutral (`~1.00x`)**, with gains concentrated on quantized long-context KV, QSA sparse attention, and `B >= 2` verification/batching.

---

## 2026-12-23 — Forward-Compatibility Rebase onto Upstream `868803eb` (`v4 7f5e678`)

Following community commentary that current upstream `llama.cpp` (`+716` commits past `ee46715`) no longer applied `v3` (`e5e44bf`) cleanly due to `ggml-cuda` header modularization (`#34725`, `#34513`), sparse compaction rewrite (`#32741`), `BF16` `mmq-few` outputs (`#33024`), unified-MMA-layout `dp4a` MMQ (`#35431`), and native quantized `fattn-tile` (`#31234`), the stack was ported and re-tuned on **`868803eb`** as **v4 (`e4880c1`, `01e55bd`, `7f5e678`)** with built-in `!defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)` + `__builtin_trap()` dual-backend guards and conflict-free `gfx1030` hunk separation (full Gate 1–4 report in [v4_rebase_868803eb.md](../benchmarks/v4_rebase_868803eb.md)):
- **Gate 1 & 2:** `0` new/increased spills across all `7,242` CUDA kernels (`nommq` and `mmq`), `48/48` `verify_sparse` PASS, `25,560/25,560` `test-backend-ops` PASS on `CUDA0`, bit-exact WikiText-2 PPL (`9.6734` on `Qwen3-8B-Q4_K_M`, `10.1477` on `Qwen3-8B-Q3_K_M`), and `Mean KLD = 0.000000` (`100.000%` top-p parity) on both `f16` and `q8_0` KV.
- **Gate 3 & 4:** Re-tuned `fattn.cu` crossover for `#31234` quantized `fattn-tile`, excluded `Q3_K` from `sm_61` `MMVQ` fusion (`82 -> 86/92` reg guard), and narrowed `#35431` `mmq.cuh` `use_y1_prefetch` to `4`-block/SM kernels (`Q6_K J>=40`, `IQ3_XXS/TQ1_0 J>=64`), delivering **`3.19x..23.75x`** on `16K kpool=4` QSA, **`+30.1%..+32.9%`** at `16K B=2`, **`+4.8%..+8.5%`** at `16K B=1`, **`+9.5%..+24.7%`** at `16K B=7..8`, and positive `pp512`/`pp2048`/`tg128` across both `Qwen3-8B-Q3_K_M` and `Qwen3-8B-Q4_K_M`, with clean `git apply --check` against `868803eb`.
