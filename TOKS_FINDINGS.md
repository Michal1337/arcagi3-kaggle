# Qwen3.8-Flash-Next decode tok/s on the RTX PRO 6000 Max-Q: findings (2026-10-13/14)

Work on a workstation (4x RTX PRO 6000 Blackwell Max-Q, 300 W), serving runtime = vLLM nightly e9757321 +
the 2nd-place overlay + `runtime_patches/`. Code: branch `perf/qwen38-toks` (this file, the new patches, the
serve/build switches). Read [RTX6000_MAXQ.md](RTX6000_MAXQ.md) first for the setup.

## TL;DR

| Change | Effect (same card) | Outputs | Status |
|---|---|---|---|
| Your 8 opt-in patches (gdn-verify-v2 ... draft-head-fp8 + MTP_INDEX_SHARE) | **+5.6-5.8% tok/s** (re-confirmed) | unchanged (2 near-identical) | in the Kaggle notebook since kernel v29 (2026-10-05; see below) |
| `sm12x-moe` + `router-topk-triton` (FlashInfer 0.7.1 SM12x MoE) | **+1.7-3.0% tok/s** on top, step -2.0-2.5% | unchanged (W4A4 as before) | ready, opt-in |
| `lm-head-fp8` (+ free the BF16 head at load) | **+5.9% total** with the above (GPU2: 1240 -> 1313 tok/s), +3.4% KV | **change** | needs a score A/B |
| More concurrent games | replay 14 -> 25 contexts +33%; **harness 14 -> 20 slots +11%** | unchanged | limited by KV at 110k context |
| `qsa-kv-nvfp4` (NVFP4 QSA KV cache, port of vllm#54846) | **1.57x KV tokens** (1.43M -> 2.25M), same speed | **change** (perplexity +0.4-0.6% per #54846; MTP acceptance -2%) | ready, opt-in; needs a score A/B |

The bottleneck is memory bandwidth: a decode cycle reads ~25 GB of routed-expert weights (49 MoE layers x ~183 experts
touched at 56 tokens x 2.76 MB) and the GPU is busy 98.9% of the cycle. Kernel work is nearly exhausted; what is left
reads fewer bytes per generated token (more tokens per step, fewer/smaller weights, better MTP acceptance).

## How things were measured

- `scripts/replay_bench.py` (14 recorded requests, decode window only; ~±1% within a card) for kernel/server changes;
  `scripts/bench_harness.py` (25 games, 8 min, `gen_tps` = the Kaggle sweep metric) for the real workload.
- **Only same-card A/Bs are valid**: the 4 cards differ by up to ~5% at identical software (GPU1 slowest, GPU2 fastest).
- **A 170 GB weight load on one GPU slows benchmarks on the others** (pinned-host PLE table, page cache): the job
  scripts in `~/arc3/fi071/jobs/` hold a lock (loads exclusive, replays shared, harness exclusive).
- Quality probe (`~/arc3/fi071/tools/quality_probe.py`): greedy + top-20 logprobs on the 14 replay contexts. Its noise
  floor is high (two runs of the *same* server diverge after a median of ~9 tokens, KL ~0.04-0.05), so it catches
  breakage, not small quality changes: score A/Bs in the harness remain necessary.

## Where the time goes (patched config, 56 tokens/step, 31.35 ms/cycle, profile 2026-10-13)

| Component | ms/cycle | share |
|---|---|---|
| MoE expert GEMMs (gate_up 240 us + down 126 us, x49) | 18.4 | 59% |
| MoE glue (router, row expansion, activation, ...) | 1.8 | 6% |
| BF16 GEMMs / split-K (incl. BF16 lm_head 0.85 ms) | 3.6 | 11% |
| GDN (RecoverSSM commit 1.2 ms, verify 1.0 ms) | 2.4 | 8% |
| FP8 dense projections | 2.4 | 8% |
| QSA sparse attention + indexer | 1.5 | 5% |
| other (HC, sampling, torch ops) | ~2 | ~6% |

## Findings per area

**MoE.** FlashInfer 0.7.1's `sm12x` W4A4 kernel: 332 vs 349 us/layer at the server's routing; its numerics equal an
ideal emulated W4A4 (rel. error 0.145 vs 0.145 on real layer-0 weights). Calling it at the exact decode token count
(no padding 56 -> 64) saves another ~9 us/layer. One weight copy instead of two: +0.5% KV. vLLM's own CUTLASS NVFP4
MoE (what stock vLLM 0.31 auto-selects) is **21% slower** end to end (39.25 vs 30.62 ms). FlashInfer 0.7.1's CUTLASS
MoE is ~20% slower than 0.6.18's (its tuned tactics 17/57 are gone), so 0.7.1 only pays off with `sm12x`.
W4A16 `sm12x` is 60x more accurate than W4A4 (0.2% vs 14.5%) but ~13% slower per layer - a quality lever, not tok/s.

**Concurrency.** Decode step time grows with the batch because more tokens touch more distinct experts: 14 / 21 / 28
sequences -> 31.8 / 41.3 / 46.1 ms (+50% sequences = +30% step = +16% tok/s). The harness gains less than the replay
(+11% at 20 slots) because only ~18.4 of 20 slots decode at a time (tool calls, prefill) and prefill grows with games.
At 110k context only ~14 FP8 games fit in steady state (KV 86-90% full in long runs).

**NVFP4 KV cache (`qsa-kv-nvfp4`).** Main QSA K/V at 576 instead of 1024 bytes/token/layer; the indexer cache and GDN
state stay as they are, so the real gain is 1.57x tokens (vllm#54846 measured 1.62x). Speed equals FP8 at equal
batch (31.01 vs 30.94 ms at 14; 42.3 vs 43.7 ms at 25 contexts) thanks to the hardware `cvt.rn.f16x2.e2m1x2` decode
(a Triton arithmetic decode was 1.7-2.4x slower). Attention error on real dumped Q/K/V: 6.1% vs 1.8% for FP8;
Hadamard rotation does not help (real K has no strong outlier channels); a scale-search writer cuts it to 5.4% but
does not change MTP acceptance (2.724 vs 2.723; FP8 2.779). Keeping only the MTP draft layer's KV in FP8 is not
possible: vLLM's hybrid KV planner then asks for 200 GiB (mixed page sizes next to the GDN state pages).
Serve with `KV_DTYPE=nvfp4 VLLM_KV_CACHE_LAYOUT=BLHNC`, without `qsa-fused-prepare`, with `kv-copy-chunked`
(copy-on-write block copies otherwise spike >1 GiB of unprofiled memory under a block-compact layout).

**FP8 LM head (`lm-head-fp8`).** 838 -> 479 us at 56 rows (E4M3 rows + per-row scale, W8A16 Triton GEMM); logits
rel. error 2.7% on random hidden states; the quality probe is within the noise floor. Build it at load time and free
the BF16 head (`VLLM_ARC3_LM_HEAD_FP8_FREE_BF16=1`): +0.63 GB net for the KV cache.

**vLLM 0.31.0.** Contains 3 of the overlay's 4 ported fixes and a partial HC fusion; none of our other patches. The
4 prefill-related PRs backported here gave nothing in the harness (1005 vs 1001 tok/s). Stock 0.31.0 cannot load this
checkpoint (it expects an FP8 PLE table with a global scale; ours is BF16 shards). A port of the overlay onto 0.31.0:
24/32 files merge cleanly, 2 are new, 6 conflict (9 hunks; `ngram_embedding.py` is the real work). Nothing measured
suggests it would be faster than our base + patches.

**Dead ends (measured).** QSA config retune (~3% of a 5% kernel); a QSA kernel sharing the 4 MTP rows' token
selections (they share only ~half: <=~1%); HC GEMM retuning (the fused kernel is already the fastest config); GDN
RecoverSSM commit (already at ~1.3 TB/s); FlashInfer 0.7.1 + CUTLASS (slower, OOMs in startup autotune).

## Important for the submission

- **Correction (2026-10-14, the cluster side):** this branch started from `b7d28da`, before main's `dd6c2d1`. Since
  then the notebook applies all nine patches + `MTP_INDEX_SHARE` by default (`build_notebook.py` `RUNTIME_PATCHES`),
  and every submission since kernel v29 served them: kernel v37's commit run logged all nine "applied". This branch's
  `build_notebook.py` (`RUNTIME_PATCHES = ()`) must not be merged as is - it would turn them off. The switches are
  on main (2026-10-14): `--kv-fp4`, `--lm-head-fp8`, `--slots`, `--kv-admission`, and `--sm12x-moe` (its two patches join
  the default list, FlashInfer 0.7.1 from the wheel dataset - still to be uploaded).
- `build_notebook.py --sm12x-moe` (opt-in, default build byte-identical) installs FlashInfer 0.7.1 from a Kaggle
  dataset of 5 wheels (`~/arc3/wheels/flashinfer-0.7.1/`, ~1.83 GB; dataset slug TODO at `FLASHINFER_DATASET`) and
  enables `sm12x-moe` + `router-topk-triton`. Untested on Kaggle (extra ~7 GB of /tmp, unknown CuTe-DSL compile time).
- All numbers here are from the 300 W Max-Q card; confirm compute-sensitive winners on Kaggle's Server Edition.

## Cluster: quality A/B and KV admission (2026-10-14 night, Eden, one H200 per run)

Setup: the v37 submission harness (014988f), 25 public games, 14 x 110k, 290k work tokens a game (share gate), T 0.6.
On Hopper the NVFP4 cache runs through `qsa-kv-nvfp4-sm90` (arithmetic E2M1 decode, exact; the Triton writer with
f = 6 = vLLM's scale), so the cache holds what the RTX writer writes. Kit: branch `perf/kvq-eden`.

- **Game scores (n=3):** control 58.8 / 62.5 / 53.6 = **58.3** (120 levels on average), NVFP4 KV 44.6 / 57.4 / 46.8 =
  **49.6, -8.7** (~2 SE; 113 levels, -6%), FP8 head 44.3 / 58.9 / 59.6 = **54.3, -4.0** (~1 SE; 119 levels). On levels
  both runs solved, work per level over the 9 treatment-control pairs: NVFP4 ~x1.07 (x0.97-1.20), FP8 head ~x1.04
  (x0.91-1.11). No mechanical failures (tool-call errors, cut-off replies, bad JSON all at control level).
- **Verdict:** NVFP4 KV costs about what its extra games would buy (~+15% throughput at ~22 games -> ~+2 points if it
  were free; it is not) - not worth shipping as is. FP8 head: no measurable change in the probe, -4 within noise in
  games, +4% tok/s on H200 (+2% here) - optional. An 80k context with FP8 KV (more games without NVFP4): 51.1 (n=1),
  work per level x1.03.
- **Teacher-forced probe** (`scripts/kv_probe.py`: 60 recorded requests of the control run, 4k-116k tokens, served
  without MTP; per token, vs the control): FP8 head -0.0006 nats (se 0.0010) = +0.06% perplexity - no measurable
  change; NVFP4 KV -0.0149 (se 0.0013) = +1.5% perplexity on the replies (+1.0% on all assistant tokens), the same at
  4-70k, 70-90k and 90-116k contexts (no growth with depth); reference: the NVIDIA NVFP4 checkpoint (equal game
  scores, 59.7 vs 58.1) -0.0289 = +2.9%. So the FP8 head's -9 in games is most likely noise; NVFP4's shift is real
  but half the size of a change that scored the same.
- **H200 throughput** (samples with >= 12 running): control 959 gen tok/s (MTP acceptance 2.53), FP8 head 996 (+4%,
  2.51), NVFP4 at 14 games 873 (-9%: the arithmetic decode; 2.50).
- **KV admission** (`gate.KvBudget`, NVFP4 cache shrunk to Kaggle's 2.24M tokens with GPU_UTIL 0.67, up to 28 games,
  alpha 0.9, 18k overhead per game): 23-25 games running in the first 20 min, a brief overshoot to 99% KV at ~30 min
  (fresh games grow together), then ~19 running at ~80% KV (max 86-88%), 0 preemptions; 956 gen tok/s = +9.5% over
  NVFP4 with 14 games on the same GPU (the Max-Q harness: +11% at 20 slots). At 80% the 18k overhead is ~10%
  conservative here (alpha 0.95 would fit 1-2 more games).
- Replay model (`analysis/sim_kv.py`, 110 games, these step times): NVFP4 + admission (cap 28) +1.9-2.1 cluster points
  if quality-neutral, + the FP8 head +2.3; FP8 cache with more games loses (re-prefill of evicted conversations).

## Next steps (proposed)

1. Ship the zero-drift stack (see the 2026-10-14/15 section): qsa-kv-int (5,6,1 + MTP 7,4,1), qsa-fp8-retune for FP8
   configs, sm120-gemm-m128, router-topk-any, mtp-prob-draft-vocab (DRAFT_SAMPLE=probabilistic); expert-prune and
   lm-head-subset only after a check on unseen games (both change outputs slightly).
2. Marlin-style CUDA decode for the INT read (~1% at 18-22 games); a 60-minute end-to-end at 22 games (in progress).
3. Earlier items: the 8 patches + sm12x-moe in the notebook; CPU KV offload only if more games are still wanted.

## RTX PRO 6000 Max-Q, 2026-10-14/15: more tok/s at minimal drift (branch `perf/qsa-kv-int`)

Goal: decode tok/s measured on this machine - faster kernels, and a larger KV cache so more games run at once - while
keeping the output distribution as close to the original model as possible. Same-card A/Bs only (the cards differ by
up to ~5%). Drift = `scripts/kv_probe.py` on 60 recorded harness requests (3k-82k tokens, ~60k reply tokens, ~800k
assistant tokens) against a server with a **BF16** KV cache (the original model); `probe_cmp.py` (below) compares token
by token and tolerates -inf. One-command serving: `~/arc3/serve_best_int.sh GPU PORT` (the stack below at 18 games;
set MAX_NUM_SEQS / the agent's --concurrency to 22 with expert pruning, VLLM_ARC3_EXPERT_PRUNE=runtime_patches/expert_masks/target_k32.pt).

### TL;DR

| Change (runtime patch) | Effect | Drift vs the original model |
|---|---|---|
| **Full stack, 22 games vs the served config at 14** (end-to-end, 60 min, both card orders) | **+18% gen tok/s** (+13.2% with the full stack on the slowest card, +22.8% on the fastest; 0 preemptions, KV peak 98.4-98.7%) | none measurable except the LM-head subset (below) |
| `qsa-kv-int`: QSA KV as INT K5 / V6 (Hadamard V), MTP draft layer K7 / V4 | **1.31x KV tokens**; step = FP8 | +0.00% perplexity (se 0.04%) - same as FP8 |
| `expert-prune` (32 coldest experts / layer, `mask_target_k32.pt`) + `router-topk-any` | **+27% KV tokens** (4.2 GB of experts freed) | -0.04% (se 0.05%) - but the masks are fit on the same recorded games |
| `mtp-prob-draft-vocab` + `DRAFT_SAMPLE=probabilistic` | MTP acceptance 2.83 -> 2.92; **+3% tok/s** | none (lossless speculative sampling) |
| `qsa-fp8-retune` (fp8 QSA read config table) | +2.5% tok/s at 25 contexts, +0.6% at 14 | none (same kernel) |
| `sm120-gemm-m128` (SM120 GEMM plans + HC fusion for 17-32 sequences) | +1.4% at 25 contexts | FP8 bit-identical, BF16 within rounding |
| `lm-head-subset` (96k of 248k ids) | +1-1.5% tok/s, +3.6% KV | ~1 in 30-70k tokens the model would emit becomes impossible |
| KV-aware admission (`gate.KvBudget`) on this card | **-55%** (thrash) | - |

Replays (GPU2, same card; full stack incl. the improved INT read): 14 contexts **1345** vs served 1294 (+3.9%), 25
contexts **1844** vs 1725 (+6.9%) - per step, before the extra games. KV: served 1.43M tokens, full stack 2.22M (1.56x).

### End-to-end: the full stack at 22 games vs the served config at 14 (60 min, 2026-10-15)

Both card orders at the same time (newest main's harness, priority gate, 110k context, 25 games, 290k work tokens):

| pair | full stack, 22 games | served, 14 games | gain |
|---|---|---|---|
| A: full on GPU1 (slowest), served on GPU0 | 1097 gen tok/s, running 21.7, KV mean 84% / peak 98.7% | 969, KV peak 97.9% | **+13.2%** |
| B: full on GPU2 (fastest), served on GPU3 | 1139 gen tok/s, running 20.8, KV mean 80% / peak 98.4% | 928, KV peak 97.0% | **+22.8%** |

Mean **+18%**, 0 preemptions anywhere. The gap holds in the steady state (5-min buckets at 30-50 min: A ~+18%, B
~+25%); in B's last 20 min only ~19 of 22 games ran (the harness has 25 games), so with more games available the gain
would be a little larger. The KV peak per game reached ~0.9 x the 110k context (98-99% of 2.22M tokens at 22 games):
22 is the ceiling for this stack. A 20-min run of the same pair: +14.5%.

The INT read since then: FP16 dequant (bit-identical, -5 to -7% for K5/V6, -7 to -11% for K7/V4) and the (64, 4, 8)
config at 65-96 decode rows (100 vs ~110 us at 72-80 rows); replays of the full stack on GPU2: 14 contexts 1345,
25 contexts 1844 tok/s (served 1294 / 1725).

### KV-aware admission does not transfer to this card

40-minute run, newest main's harness (priority gate, 110k context), same time, GPU0 vs GPU1, FP8 KV (1.42M tokens):
fixed 14 games **967 gen tok/s**; `--kv-pool --kv-alpha 0.9 --kv-overhead 18000` with up to 28 games **439 (-55%)**.
The admission starts ~25 short games (1282 tok/s in the first 5 min); they grow toward 110k, the pool overflows and vLLM
preempts and re-prefills (prompt 8.8k tok/s, prefix hits 94% -> 65%). `KvBudget.reserve` defaults to 0 (a held game
counts only its current context); any reserve that keeps 1.42M tokens safe admits fewer than 14 games, so without
evicting running games a fixed count is the best this policy can do here. The H200 run's +9.5% had a 2.24M pool.
Measured peak KV per game: ~88k at 20 min, ~99-101k at 40 min (0.8-0.92 x the 110k context).

### The INT KV cache (`qsa-kv-int`)

Per KV head and token one slot [K | V]: a 4-bit plane + extra bit planes + 16 E4M3 group scales (16 elements); V
Hadamard-rotated (the attention output is rotated back in the split-K merge). Rides on `qsa-kv-nvfp4` (KV_DTYPE=nvfp4,
VLLM_KV_CACHE_LAYOUT=BLHNC, no `qsa-fused-prepare`); `VLLM_ARC3_QSA_KV_INT=K,V,ROT`, `VLLM_ARC3_QSA_KV_INT_MTP=K,V,ROT`
for the MTP draft layer (same slot size). Kernels: writer exact vs a torch quantizer; reader = torch over the decoded
cache to 1.7e-3 at the server's geometry (2432-token pages, 18 GB cache, offsets > 2^31); FP16 score operands (the codes
x E4M3 scales are exact in FP16, not BF16).

| KV cache | B/token/layer | KV tokens (0.90 util) | vs FP8 | drift vs BF16 (all assistant tokens) |
|---|---|---|---|---|
| FP8 (served) | 1024 | 1,132,081 | 1.00x | -0.01% perplexity |
| **INT K5 / V6 rotated** | 768 | 1,485,482 | **1.31x** | **+0.00%** (se 0.04%) |
| INT K5 / V5 rotated | 704 | 1,580,535 | 1.40x | +0.15% |
| INT K4 / V6 rotated | 704 | 1,580,535 | 1.40x | +0.44% |
| NVFP4 (the -8.7-point A/B) | 576 | 1,905,853 | 1.68x | +1.04% |

K precision drives the drift (K4 -> K5 at equal bytes: 3x less); the rotation helps V only. Token-level noise vs BF16 is
the same for FP8 and INT K5/V6 (sd 0.346 vs 0.351 nats; 2.49% vs 2.58% of tokens moved > 1 nat). Planner fix: the
hybrid planner sized INT blocks with the generic backend's 576 B nvfp4 page (2944-token blocks, GDN pages padded 22%);
now 2432-token blocks (a multiple of the 128 prefix unit), 1% padding.

**The MTP draft layer is the sensitive one.** Dumped Q/K/V of 8 QSA layers: the attention-output error under FP8 KV is
1.6-2.0% on target layers 3-47 but **23% on the MTP layer** (very peaked attention). With INT K5/V6 everywhere the
target probe is unchanged but MTP acceptance drops 2.84 -> 2.77; the MTP layer at K7/V4 (same 384 B slot) restores it
(GPU2: 1286 vs 1294 tok/s at 14 contexts, 1739 vs 1725 at 25; acceptance equal). BF16 KV for the draft layer alone
is not possible: the hybrid planner asks for 200 GiB with mixed page sizes.

The INT read costs ALU, not bytes: per element a nibble extract, bit-plane fetch + shifts, int->float and a gathered
scale vs one hardware conversion for FP8 - 100 vs 65 us at 72-80 decode rows, ~0.45 ms per step at 18-22 games. A
Marlin-style CUDA decode (prmt / lop3, two elements per instruction) would close most of it (~1%).

### Expert pruning (`expert-mask` measures, `expert-prune` frees the memory)

Router statistics on 1.66M routed tokens (replay prefill + decode): the coldest 12.5% / 25% / 50% of each layer's 512
experts take 0.55% / 2.2% / 10.3% of the routings (0.42% / 1.8% / 8.6% of the router mass); the MTP layer is more
skewed. Drift vs the unpruned FP8 server: **32 per layer +0.06% (se 0.05%) masked, -0.04% physically pruned; 64 per
layer +0.18% (se 0.06%)**. `expert-prune` builds each pruned layer with its kept experts only (num_experts overridden per
block, checkpoint experts renumbered, router gate rows sliced) - the softmax / top-10 over the kept experts, as masked.
32 / layer: +27% KV tokens. The 480-expert router fell to the CUDA op's generic path (12.1 vs 3.8 us per layer):
`router-topk-any` runs the Triton router for 64-512 experts and up to 128 rows (identical ids; 5.3 -> 3.8 us at
100-128 rows with 512 experts too). Caveat: masks and probe come from the same recorded run; hidden games may route
differently. A public 448-expert REAP prune of Flash-Next scores far below the unpruned model on Kaggle.

### Kernels and the decode step

- `qsa-fp8-retune`: the stock sm_120 table's 128-wide tiles were up to 2x slower at the server's row counts (MTP draft
  steps at 14-16 seqs 38 -> 18 us; verify at 20 / 24 / 28 seqs 136 -> 68, 170 -> 100, 190 -> 122 us; 128-row mixed
  batches 202 -> 105 us).
- `sm120-gemm-m128`: the overlay's BF16 projection plans, the FP8 W8A8 plans and hc-mix-fused only covered M <= 64
  (<= 16 seqs); above, everything fell back to cuBLAS / CUTLASS (FP8 in_proj 32 vs ~25 us at M = 80). Plans for M
  65-128, 3 retuned M <= 64 plans, and the out_proj at M 33-64 (15.3 -> 10.4 us).
- `lm-head-subset`: the model emitted 6,465 distinct ids in 422k recorded output tokens; the 96k set (draft-vocab ids +
  added tokens + lowest ids) misses 0.0017% of them. BF16 GEMM over the kept rows, -inf elsewhere, the full head freed.
- Where the time goes at 25 contexts (41.1 ms, before the GEMM coverage): MoE 22.5 ms (55%), GDN commit + verify 3.7,
  FP8 projections 2.6, BF16 projections ~2.5, QSA 1.8. The sm12x MoE streams experts at 1.45-1.48 TB/s (theoretical
  1.79): ~10% headroom in MoE for a perfect kernel; the GDN commit (2.8 GB of state per cycle) is at the floor too.
- Prefill (11.2k prompt tok/s on real prompts at chunk 2048; ~20% of harness GPU time): MoE 31%, BF16 GEMMs 18%, FP8
  projections 15%, QSA 14%, GDN 8%. Chunk 8192: +24% prefill, -8.7% KV; 4096 OOM at 0.98 util.

### Speculative decoding

- Probabilistic drafting (`mtp-prob-draft-vocab`): the draft samples from the 32k draft head's distribution at the
  request temperature; min(1, p / q) keeps the target exact. This vLLM's GPU-worker speculator refuses probabilistic
  + local-argmax drafting; the patch scatters the 32k logits into a -inf full-vocab tensor (graph-safe). Acceptance
  2.83 -> 2.92 / 2.86 -> 2.96, +2.9% / +3.1% tok/s. Restricting q to the draft's top-20: no gain.
- MTP2 -7%, MTP4 -3% / -2% vs MTP3. 99.89% of the model's output tokens are inside the 32k draft vocabulary.
- DFlash / DSpark: supported by this vLLM, but no drafter exists for Flash-Next; on the 27B their gain at
  concurrency 32 is 1.0-1.45x and native MTP's acceptance is close to DFlash2's. Not pursued.

## RTX PRO 6000 Max-Q, 2026-10-15/16: draft vocabulary, GDN deferred commit, dead ends

Same card, same measuring (replay25 = 25 recorded contexts, MAX_NUM_SEQS 28, same-card A/B; e2e = 22 games,
20 min, both card orders). Decode profile of the full stack at 21 contexts: 38.2 ms per cycle, GPU busy 99%; MoE 55%
(~250 experts touched per layer per cycle, ~1.5 TB/s = this card's measured copy bandwidth, 1.47 TB/s), BF16 split-K
GEMMs 10%, GDN 9% (RecoverSSM verify 1.4 ms + commit 1.8 ms), FP8 dense 8%, QSA 6%.

### Result

End-to-end, 20 min, 22 games each, both card orders (2026-10-16): the 2026-10-16 bundle (LM-head base, qsa-shared-topk, gdn-deferred-commit, plus the freq24k draft vocabulary) vs the int config of 2026-10-15: gen tok/s 1258.3 vs 1272.6 (bundle on the slower GPU1) and 1325.5 vs 1299.4 (bundle on GPU2), +0.4% combined; 0 preemptions; KV 2,224,128 vs 2,215,936 tokens. Steps per second (gen tok/s / MTP acceptance): +0.7% / +2.4%, about +1.5% - the deferred commit and the shared buffer; MTP acceptance about 1% lower with the freq24k draft vocabulary, which is therefore dropped. The adopted config (without it) is expected at about +1.5% end-to-end (not run separately).

### Kept

- **LM-head subset base** (`cluster/lord_lm_head_base.json`, `VLLM_ARC3_LM_HEAD_SUBSET_VOCAB`): the 32k list + every id
  generated locally (37k ids, the patch fills to 96k). Impossible tokens on held-out games 1 in 56k -> 1 in 95k; drift
  probe vs BF16 KV: 0 impossible tokens in 59.6k (was 2), mean -0.0005 nats (se 0.0014). Same speed.
- **`gdn-deferred-commit`** (`VLLM_ARC3_GDN_DEFER=8`): the RecoverSSM commit read and rewrote every request's 1.5 MB
  GDN state per layer per step. The accepted tokens' records now stay in a per-request history (8 entries); the next
  verify replays them onto the state it loads anyway (the commit's arithmetic, rounding to BF16 after each step's last
  token) and writes the state back only when the history would overflow, or at a mamba block boundary in align mode
  (prefix-cache checkpoints). Bit-exact vs the per-step commit (test over 110 random steps incl. boundary checkpoints).
  Replay: step -1.9 / -2.2 / -2.5% (3 cards) with the first version; the history loads are now issued together
  (verify 36 us at 4 history entries vs 54 us verify + commit, per layer). History 16: slower (more replay) and -2.1% KV.
  TensorRT-LLM's "GDN cached replay" (PR 16464) does the same with a WY reformulation.
- **`qsa-shared-topk`**: the 12 target QSA layers share one top-k selection buffer ([max_num_batched_tokens, 2049]
  int32 each before): +176 MiB KV at chunk 2048. Found with an allocator snapshot of the memory profile.

### Measured and dropped

- **Draft vocabulary by our own frequency** (`cluster/lord_draft_vocab_freq24k.json`, lord_serve `DRAFT_VOCAB_FILE`;
  kept as an option): the 24k ids the model generated most often in 1057 local game transcripts (55M tokens, 27.8k
  distinct ids). Held-out-game coverage 99.887% (their 32k list 99.873%). Replay (3-card rotation): acceptance 2.944 ->
  2.971, +1.2% tok/s - but in the end-to-end games acceptance was ~1% LOWER than with the 32k list (both card orders,
  every 5-min bucket); replays force 2048-token generations past EOS, a different token mix. Not adopted.
- **Adaptive draft length.** The draft's own q(x) predicts acceptance well (q >= 0.99: 95% of 56% of the drafts; q < 0.05:
  26%), a simulation promised +3%, and skipping a whole verify position's MoE saves 1.6-2.5 ms. But trimming per request
  (`adaptive-verify`, lossless: router expert -1 + sampler -1 placeholders) measured -2.7 / -4.2 / -7.7%: MoE time
  follows the distinct experts touched, and dropping a few scattered tokens of ~100 hardly changes them, while every
  trimmed draft loses its acceptance. vLLM's own adaptive verification is DSpark-only and refuses SSM (GDN) backends.
- **Draft logit scale** (q sharper / flatter): 0.65 -3.3%, 0.8 -2%, 1.25 +-0. **MoE launch tuning** (b12x static MAC
  64/128/150/188): within noise. **MTP-layer pruning** (32 experts, 0.0004% router mass): +0.4% KV only.
- **Prefill chunk 8192** on the int stack: +12% prefill (11.7k -> 13.2k tok/s) but KV -6.4%: the MTP layer's 4-stream
  FP32 ops at T = 8192 and the QSA indexer's prefill logits (up to 512 MB, never seen by the memory profile, whose
  dummy pass has short contexts - removing other temporaries alone OOMs at runtime; `prefill-mem` makes the profile
  account it). 22 games need chunk 2048.
- **GDN commit on a side stream** (`gdn-commit-overlap`): -0.5% step (the draft's MoE kernels fill the SMs); superseded
  by the deferred commit.
- **TensorRT-LLM.** It implements this model (`Qwen4ExpForCausalLM`), but its best SM120 MoE is the same b12x kernel
  (CUTLASS above 64 tokens); FlashInfer's TRT-LLM CUTLASS fused MoE needs > 15 min of JIT + autotuning at start-up
  and OOMs at 0.98 memory; the decode MoE is at the memory floor anyway. Borrowed: the cached-replay idea above.

## RTX PRO 6000 Max-Q, 2026-10-16 evening: decode kernel glue, power cap (22-28 contexts, M = 88-112)

Where a decode layer's time went (GDN layer, 21-22 contexts, trace `dprof_best`): verify 72 us, out_proj path 29 us
(gated norm 2.5 + per-token FP8 quant 7.9 + FP8 GEMM 18.5), two HyperConnection chains ~22 us each (combine-norm,
down split-K GEMM, reduce+silu, up-gate-mix), router GEMM + top-k, the MoE (~474 us: shared expert on the aux stream
beside the routed experts), the shared + routed add, in_proj (FP8 quant 3.0 + GEMM 33.8 on the aux stream), conv.

**The cards are power-capped at decode.** All four sit at the 300 W limit (SW power cap active) with SM clocks of
1530-1710 MHz (2.3 GHz+ idle boost, 3090 max; memory clock unthrottled). The card spread in tok/s is mostly clock
(GPU2 ~1700 MHz is the fastest card, GPU1 at 62 C / ~1530 MHz the slowest; tok/s elasticity to clock ~0.5) and
the MoE is clock-sensitive too (-10 % time on the 10 % faster card). Microbenchmarks run at boost clocks and
overstate latency-bound kernels (the verify: 28-46 us alone, 64-72 us in the server). Energy per token is a cost:
work that moves fewer bytes or burns fewer instructions frees power for clock. (Power limit 250-325 W
adjustable with root only; does not transfer to Kaggle.)

**Only exposed time pays.** Glue that runs beside bandwidth-heavy work on the other stream gains less than its
kernel time; and shortening one branch can expose another: with the MoE routing glue gone (sm12x-direct-graph) the
routed GEMM1 (4840 CTAs) started before the shared expert finished and took every SM, so the shared expert's tail
(down GEMM, gate GEMV, sigmoid, mul: ~17.6 us) ran after the MoE - fixed by aux-stream-priority.

Replay25 (28 seqs), same card, step ms / decode tok/s:

| GPU | FULL | + pruned-router-gemm | + sm12x-direct-graph | + moe-add-combine | + decode-retune | + aux-stream-priority |
|---|---|---|---|---|---|---|
| 0 | 40.39 / 1820 | 40.48 / 1824 | 40.22 / 1834 | 40.72 / 1825 | 40.24 / 1827 | 39.61 / 1849 |
| 1 | 41.97 / 1757 | 41.99 / 1758 | 41.70 / 1777 | 41.78 / 1774 | 41.71 / 1776 | 41.01 / 1803 |
| 3 | 40.42 / 1833 | 40.44 / 1827 | 40.56 / 1824 | 40.38 / 1837 | 40.20 / 1843 | 40.17 / 1841 |

Bundle vs FULL: step -1.6 %, tok/s +1.6 % (GPU1 +2.7 %). Individually only the direct MoE path and the stream
priority stand out of the replay noise (~0.7 %; aux-stream-priority on GPU2: +1.1 % step, the per-run clock spread at
the power cap); the others are bit-identical and below it. The decode profile at 21 contexts shows the mechanism
(GDN layer 647 -> 612 us: the shared expert's tail now runs inside the routed GEMM1).

**End-to-end (20 min, 22 games, both card orders, 0 preemptions, same KV 2,222,080):** old GPU0 1277.4 / bundle
GPU1 1269.5 gen tok/s, bundle GPU2 1300.8 / old GPU3 1268.6: +0.95 % per config raw, **+1.3 %** after the card
factor (GPU1 * GPU2 / GPU0 * GPU3 = 0.992 in same-config replays). Adopted into `serve_best.sh int`.

- `pruned-router-gemm`: expert-prune's [480, 2560] router missed the [512, 2560] SM120 plan and ran cuBLAS
  (6.0 + 2.5 us); now 4.7 + 1.1 us on the plan.
- `sm12x-direct-graph`: the SM12x MoE at the exact token count up to the max CUDA-graph capture size (was <= 64;
  88 rows were padded to 128: 3 fills + 3 cats + a copy back, ~11 us; k_prep 18.8 -> 15.1 us). Every batch up to
  the capture size is padded to a capture size, warmed up (compiled) before capture.
- `moe-add-combine` (TensorRT-LLM's hc_moe_finalize_combine_norm idea): the runner hands the (shared, routed) pair
  to the next combine-norm, which adds them with the same rounding; bit-identical (test_moe_add.py).
- `decode-retune`: bit-identical launch retunes above 64 rows (router top-k on 1 warp 6.5 -> 3.6 us in the server;
  HC down 4 stages; up-gate-mix 32-column tiles; FP8 in_proj swapped MMA + 4 stages).
- `aux-stream-priority`: vLLM's aux stream (shared experts, aux-stream-proj projections) at the highest priority.

**Dead ends (measured):** HC GEMM retune beyond decode-retune (the current tiling is the local optimum: each column
tile re-reads the input from L2); FP8 out_proj plans (current = best); PDL on the HC chain (bit-identical, 20.6 ->
20.1 us per chain, ~0.1 %; an L2 weight prefetch before griddepcontrol.wait is worse, 23.2 us); a one-pass Triton
per-token FP8 quant (`fp8-quant-rows`: bit-identical with x / s, not x * (1/s); in the server 6.9 us vs vLLM's 7.0
for out_proj, 3.8 vs 2.9 for in_proj); a fused gated-norm + FP8 quant (one program per token: 25-39 BF16 ulp
differences per 13M from the reduction layout, 5.0-5.9 us alone vs 4.5 for the stock pair). GDN core_attn_out
zero-init kept (vLLM keeps torch.zeros on purpose, PR 28182).

**Batched-token budget 2560 (2026-10-17).** The hybrid KV block is 2304 tokens (the attention block grown to the GDN
state page; prefix hits already land every 128 tokens via --prefix-match-unit 128), and align mode cuts prefill
chunks at block boundaries, so a 2048 budget minus 88 decode tokens never fits a block. 2560 = 2304 + 256 (decode
room for 64 x 4): e2e 20 min, both card orders, on the adopted bundle: 2048 GPU0 1298.9 / 2560 GPU1 1284.4, 2560
GPU2 1333.2 / 2048 GPU3 1295.1 gen tok/s: +0.9 % raw, +1.3 % card-adjusted; KV 2,211,840 vs 2,222,080 (-0.46 %),
0 preemptions. (The same 2048 config scored 1299 / 1295 here vs 1277 / 1269 the night before: run-to-run noise is
~2 % per card.) Adopted.

**The GDN verify (deferred) is latency-bound, not DRAM-bound** (bench_verify_cold.py, idle boost clocks, server
shapes: 22 requests, history 0/3/6, a third of the rows flushing): 38.5 us with the states in L2, 45.9 us cold
(36 layers rotated, 1.09 TB/s effective); the in-server 64-72 us is that times the power-capped clock. A pipelined /
persistent verify would hide at most the ~7 us of loads. Exact variants are boxed in: the value-tile split (BV 64)
is slower (40.6 / 52.1 vs 33.7 / 45.6 us at 3 / 6 history entries: more waves of serial chains); 8 / 16 warps are
not bit-identical (Triton lays warps along K too) and slower (65 / 134 us vs 40 us; test_verify_warps.py). Left: a
hand-written kernel reproducing Triton's reduction order exactly, or a non-exact history replay (a rank-n update
with tl.dot) - a drift decision.

**Open:** the out_proj FP8 quant reading the gated norm's fresh output takes ~7 us in the server with either kernel
(2.9-3.7 us alone, same launch config) - not clock alone (the other small kernels are ~1.2x); the GDN verify
(64-72 us per layer in the server, ~7 % of a cycle) is the largest exposed kernel; k_prep 15 us per layer.


## RTX PRO 6000 Max-Q, 2026-10-28: a deferred-commit race, reply reuse live, a CUDA GDN verify

**Bug: `gdn-deferred-commit` raced (fixed in this commit).** In the `int` config since 2026-10-16 (252f988). The key
history is per key head and shared by its 3 value heads, which are separate programs of the verify launch. A flushing
verify (history + window > 8) wrote this step's keys at offset 0 while sibling programs could still be about to read
the old ones. With more programs than are resident (>= 8 rows x 48 heads), the programs after the first wave
boundary read the new keys as history: batch rows 7 and 15 (value heads 40/41 ...) replayed wrong keys in every GDN
layer on about every second step, and the flush stored the result. This silently corrupted 1-2 requests' states per
step, with throughput unaffected (the e2e numbers since 2026-10-16 stand; the quality of those runs was not
measured). Fix: two key buffers per slot plus a parity bit that the count kernel flips after a verify flush (as
TensorRT-LLM's cached replay does). Tests:
- `dev/test_defer_race.py`: old ~385 mismatching outputs/states per trial at 16-32 rows, fixed 0.
- `dev/test_defer_scale.py`: 22-30 rows, 30-40 steps, align checkpoints. The old code fails within 8 steps; the
  fixed one is bit-exact vs the per-step commit.

**Reply reuse (`decode-ckpt`) in a live server.** Every turn used to re-prefill the previous reply (~1250
tokens/turn). Findings from the live runs:
- **Round trip:** the chat template re-renders the reply token-exactly for the whole reply (12/12 replies, checked
  through the chat endpoint itself; `/tokenize` drops `reasoning_content`, so it is not a valid check).
- **MTP drop:** the patch's own way of keeping the unit MTP drops (a recorded lookahead token) does NOT work live:
  0/24 next turns resumed in the reply. With the speculative config's `disable_eagle_block_drop` it does: 23/24 (the
  miss is the in-flight margin rule). So decode-ckpt is used only with that flag (`lord_serve.sh EAGLE_BLOCK_DROP=0`).
- **Correctness:** a turn resumed from the reply checkpoint matches a cold recompute within the run-to-run noise (mean
  TV of the greedy next-token distributions 0.286 vs 0.291 between two cold recomputes).
- **Shared prefix:** `--enable-mamba-shared-prefix-checkpoint` (`SHARED_PREFIX_CKPT=1`) lets new games reuse the
  common ~3.2k-token system prompt + tools; their first turns hit 0 tokens before.

**e2e A/B (22 games, 20 min, both card orders).** A = `int` with the fix. C = A + decode-ckpt + gdn-verify-mma +
mrope-headroom + pr-62841 + pr-62596-fallback + pr-59528 + `disable_eagle_block_drop` + the shared-prefix checkpoint.

| | A | C |
|---|---|---|
| Card order 1 (A GPU0, C GPU1) | 1322 gen tok/s | 1368 (+3.4%) |
| Card order 2 (C GPU2, A GPU3) | 1324 | 1372 (+3.6%) |
| Prefix hit | 92.1-92.6% | 95.6-96.2% |
| Normal-turn prefill | 1x | ~0.5x |
| Preemptions | 0 | 0 |

C was +11-12% in the first 10 min. Then, at 90-94% KV (decode-ckpt held 3 extra state blocks per running request, ~7%
of the cache at 22 games), vLLM evicted the cached contexts of games waiting between turns: 3 and 11 whole-context
re-prefills (0.26M / 0.97M tokens, `dev/prefill_split.py`), A had 0. C's games also reached the 110k trims earlier,
since they progress faster.

Fix, CPU-tested only (`dev/test_decode_ckpt_sched.py`, 39 checks, real KV manager classes):
- **Prompt-tail release on by default:** the prompt-tail state is released once the decode is past it, so a request
  holds 12 blocks again instead of 15.
- **Evict-first (new `VLLM_ARC3_DECODE_CKPT_EVICT_FIRST`, default 1):** superseded states (a released prompt tail, a
  reply checkpoint the next turn copied) are freed to the front of the free queue, still hashed. vLLM appends hashed
  frees to the LRU tail, so they used to outlive the waiting games' contexts.
- **Test result:** new work can take 575 blocks before a waiting game's context (564 without the fix); taking 575
  without the fix loses that context entirely.

Its A/B and the two versions after it are in the next section.

**Prepared patches (all default off, tested without loading the model):**
- **`gdn-verify-mma`** (`VLLM_ARC3_GDN_VERIFY_MMA=1`): CUDA DEFER verify after TensorRT-LLM #20815. One CTA per
  (row, value head); a bf16 m16n8k16 MMA over the raw state; history and triangular solve in fp32. Cold-L2 22 rows:
  34.3 vs 48.6 us/layer (Triton), ~0.52 ms/step, at the DRAM floor. Accuracy is fp32-level vs an fp64 reference, not
  bit-exact; race-safe at 22-32 rows. It is built by JIT from `dev/gdn_mma.cu` (nvcc of the runtime) or loaded from a
  prebuilt `.so` (`VLLM_ARC3_GDN_VERIFY_MMA_SO`), with the Triton verify as fallback.
- **`mrope-headroom`:** MRotaryEmbedding's cos/sin cache drops from 4x to 1x max_position_embeddings. -96 MiB,
  bit-identical.
- **`pr-62841`:** the Mamba partial-tail re-mark fix (siblings sharing a prompt were admitted one per step).
- **`pr-59528`:** dummy rows no longer write the QSA ring into the null block.
- **`pr-62596` / `pr-62596-fallback`:** the sampler's pivot-fallback fix. The PR as is over-keeps up to ~1/3 of the
  vocabulary on ties; the port fixes it. A fallback batch takes 293 vs 1098 us, but 0 fallbacks in 366 profiled calls:
  no expected speed gain.
- **`block-verify`** (`VLLM_ARC3_BLOCK_VERIFY=1`): lossless block verification. Estimated only +0.1-0.3%, because
  80-100% of the rejected mass is drafts outside the target's top-k/top-p. vLLM's own `rejection_sample_method=block`
  is not lossless here (per-position RNG keys leak across steps); the patch keys by step.
  `VLLM_ARC3_RELAXED_ACCEPT` (lossy): ~+0.2%.
- **`route-core` singleton mode** (`VLLM_ARC3_ROUTE_SINGLE=tau`, `_PROTECT=m`): drop a light pick whose expert no
  other pick of the batch loads. Router dumps:

  | Setting | Expert reads | Weight dropped |
  |---|---|---|
  | core 6 | -24.9% | 5.75% |
  | singleton tau 0.12, m 3 | -24.8% | 4.3% |
  | core 6 + singleton tau 0.12, m 4 | -30.4% | 6.85% |

  The KL probe is still to be run.

**Survey (vLLM, SGLang, the Pennyroyal / junpenglao / gabrielolympie / hyperburst forks, TensorRT-LLM).**
- **Checked and not affecting us:**
  - vllm#61465: we select CutlassFP8ScaledMM, not the cuDNN bmm.
  - vllm#63620: every state kernel we run skips index <= 0.
  - The GDN state is already bf16.
  - No per-draft Mamba reserve under RecoverSSM.
  - The indexer KV is already fp8.
  - The n-gram context is rebuilt from token ids.
  - The harness already trims with hysteresis (keeps 60%).
- **Open:**
  - Top-k/top-p on the compact 96k LM-head-subset rows instead of 248k -inf-padded rows: 98 vs 250 us (~0.4% of a
    step).
  - vLLM's internal GDN/PLE prefill checkpoints (#60050 + #61601, no align split; SM12x unvalidated).
  - Fine-tuning the MTP head on our transcripts (hyperburst: +6-7% acceptance).

## RTX PRO 6000 Max-Q, 2026-10-28 night: reply reuse fixed at the root, candidate C +9-11% e2e

**Result.** The same A/B as above (22 games, 20 min, both card orders; A = `int`, C = the candidate), with the
stop-aware decode-ckpt below:

| | A | C |
|---|---|---|
| Card order 1 (A GPU0, C GPU1) | 1279.9 gen tok/s | 1419.9 (**+10.9%**) |
| Card order 2 (C GPU2, A GPU3) | 1298.9 | 1417.6 (**+9.1%**) |
| Prefix hit | 91.8-92.0% | 96.5% |
| Prompt tok/s | 2560-2708 | 1658-2091 |
| KV mean (max) | 69-70% (92-99.8%) | 72-73% (96%) |
| Far-back resumes | 2 / 1 | 2 / 8 |
| Preemptions, errors | 0 | 0 |

The gain is largest before the KV cache fills: C vs A per 5 min is +12% / +17% (0-5 min), +14% / +13% (5-10),
+6% / +2% (10-15) and +13% / -4% (15-20). C's games progress faster and reach the 110k-token trims earlier (after-trim
prefill 0.60M / 0.78M vs 0.34M / 0.35M tokens), which weighs on the last 5 minutes.

Next turns of the same game (`dev/reuse_split.py` on the harness logs):

| Next turn resumes at | Share of follow-up turns |
|---|---|
| The reply end (`reply`) | 91% |
| The reply end, in what used to be the margin | 6% |
| The prompt tail (`margin`, `tail`) | 2-3% |
| Far back (`evict`) | 0-1% |

**The versions in between (same A/B, C vs A):**

| decode-ckpt version | Card order 1 | Card order 2 | C's contexts re-prefilled from far back |
|---|---|---|---|
| 10-28 evening (section above) | +3.4% | +3.6% | 3 / 11 |
| Superseded states evict-first at release | +2.6% | +0.7% | 18 / 20 |
| Prompt tail demoted when the reply checkpoint registers | -1.8% | +3.8% | 13-14 |
| Stop-aware commit + superseded links (this section) | +10.9% | +9.1% | 2 / 8 (A: 2 / 1) |

**Root cause.**
- The speculative step that samples a reply's stop token can accept drafts after it. The async scheduler also runs
  one more step for the request before it sees the stop. The deferred GDN commit folded all those tokens into the
  state.
- So when a 128-token unit boundary lay within a few tokens after the reply end, the state saved at that boundary
  contained tokens the next turn never sends. decode-ckpt therefore did not register the reply checkpoint for such
  replies (the margin rule, ~7% of turns).
- Those turns, and short replies, could only resume at the prompt-tail state. Every attempt to cheapen that
  fallback (releasing it, evicting it first) turned them into far-back re-prefills (the table above): 1.1-1.6M tokens
  per run.

**Fix (in `decode-ckpt`, default on with the patch):**
- **Stop-aware commit.** A small kernel in `mamba_hybrid`'s postprocess caps each request's committed tokens at its
  first stop token. It uses the scheduler's rule (`eos_token_id` + `stop_token_ids`, so `ignore_eos` is respected)
  and commits nothing for that request afterwards (sticky per slot, so the in-flight step is covered too). The margin
  rule now applies only to length-capped replies.
- **Superseded links.** A released prompt-tail state stays in the LRU, linked to the request's reply checkpoint. It
  moves to the front of the free queue only when a next turn copies that checkpoint. Consumed reply checkpoints and
  their attention tail blocks stay evict-first.
- **Tests:**
  - `dev/test_decode_ckpt_sched.py`: 43 checks, including stopped vs length-capped replies and the released prompt tail
    keeping its LRU place.
  - `dev/test_stop_clamp.py` (GPU): the kernel against a Python reference.
  - `test_decode_ckpt_kernels.py`.
  - Live smoke: 24/24 next turns resume at the reply end, the old margin cases included.
  - Turn-2 mean TV vs a cold recompute: 0.347, against a recompute-vs-recompute floor of 0.348.

**Other findings:**
- **CPU:** not contended under 22 games with sandboxes (Threadripper PRO 9985WX, 64c/128t, one NUMA node). The run
  queue averaged 8.3 threads (max 19), and ~7 CPUs were above 50% busy. No pinning run. Opt-in knobs:
  - `dev/e2e_ab.sh`: `AGENT_CPUSET`, `AGENT_THREADS`, `CPUMON=1` (`dev/cpumon.sh` + `dev/cpu_report.py`).
  - `serve_int.sh` (outside the repo): `CPUSET`, `SERVER_THREADS`.
- **Re-tokenization:** a reply that the chat template re-renders to a different token count (a word split
  differently than generated) breaks the reply reuse for that turn. It happens in under 1% of turns, about half of
  the prompt-tail fallbacks. Not worth handling.
- **KV layout** (pool of ~1075 slabs of 23.96 MB = 24.0 GiB KV, next to 67.4 GiB of weights):

  | Group | Content | Slabs per 80k-token game |
  |---|---|---|
  | Attention | 13 layers x 2304 tokens (main KV + fp8 indexer) | ~35 |
  | 3 Mamba state groups | 37 states | 3, plus the prompt-tail state and (C) the reply checkpoint |
  | QSA raw-key ring | 13 layers, block 8 | 1 for 29 KB: ~2% of the pool at 22 games, a candidate to reclaim |

- **DFlash upstream since our 2026-10-21 runs:**
  - Fine-grained prefix hits with a sliding-window drafter group are still unsupported (#53786 open, #54397 closed).
  - Merged fixes that likely hurt those runs: #54163 (DFlash got the EAGLE block drop, use
    `disable_eagle_block_drop`), #55601 (wrong Mamba seed block size next to an SWA group), #60767 (NaN from freed
    SWA blocks).
  - The DFlash2 card recommends block size 4; we ran 8.

## RTX PRO 6000 Max-Q, 2026-10-29 night: KV block audit, and why whole conversations get re-prefilled

Config C (now `serve_best.sh int`) was audited block by block under the e2e load (22 games, 20 min, both card orders),
with three dev-only patches (all default off, `runtime_patches/dev/`):

| Patch | Logs |
|---|---|
| `dev-kv-audit` | Every 30 s: per KV cache group the blocks running requests hold, the free pool's composition and queue order, evictions by kind, blocks nobody references |
| `dev-diverge-log` | For every next turn that does not resume at the previous reply's end: where its tokens first differ from the request it continues, its finish status, which resume points are cached, the token ids around the split |
| `dev-hit-log` (from 2026-10-21) | Per-group prefix-cache hit lengths |

Reports: `dev/kv_audit_report.py`, `dev/div_report.py`.

### Block assignment: close to optimal, no leaks

The audited run also reproduced C's gain: **+11.5%** (1283.9 -> 1431.8) and **+10.7%** (1293.6 -> 1431.5) gen tok/s vs
`int`.

Where the blocks go at >= 85% used. The pool is ~1075 blocks; each block is one 23.96 MB slab holding 13 layers of
one group.

| | A (`int`) | C |
|---|---|---|
| Attention: stored tokens | 75.3% | 75.0% |
| Attention: half-empty last blocks | 1.0% | 1.0% |
| Attention: system-prompt block shared by all games (saved) | -1.9% | -2.1% |
| States: running | 6.4% | 6.2% |
| States: resume point per request | 5.8% (retained prompt tail) | 6.1% (reply checkpoint) + 0.9% (prompt tails) |
| Padding inside held state slabs | 1.1% | 1.2% |
| QSA ring | 2.0% | 2.0% |
| Blocks of non-running requests / referenced by nobody | 0 / 0 | 0 / 0 |
| Free: cached states / cached attention | 7.8% / 3.3% | 6.5% / 4.1% |

- **No leaks:** unaccounted blocks are 0 in every sample of all four servers.
- **C's reply checkpoint costs ~1.2% net over A:** A pins its prompt-tail state for the whole decode; C releases it.
- **Waste:**
  - **QSA raw-key ring, 2.0%:** vLLM's `_get_packed_kv_cache_groups` puts the 13-layer `CircularBufferSpec` bucket
    into the shared pool, so every running request holds a full 23.96 MB slab for 29 KB. Moving it out of the pool
    would free ~22 blocks (~50k tokens). Not done.
  - **State slab padding, ~1.7% held + cached:** 37 states split 13 / 12 / 12 into 13-layer slabs, plus the unused
    indexer region of each slab. Structural.
  - **Half-empty last attention blocks, 1%:** inherent to 2304-token blocks.
- **No intermediate prefill checkpoints are cached:** with `--prefix-cache-retention-interval 0`, align mode caches
  none. A CPU test showed it, so an "evict stale chunk states first" idea was dropped before a GPU run.
- **The cached free states are each game's fallback:**
  - C: the running requests' released prompt-tail fallbacks (22 x 3).
  - A: previous turns' prompt tails, which A never demotes.

### Whole-conversation re-prefills: two causes

`jobs/e2e_fb.sh`: C as served vs C holding the prompt-tail fallback through the decode
(`VLLM_ARC3_DECODE_CKPT_RELEASE_TAIL=0`). All four servers ran with the three dev logs.

Over the two C runs, 13-14 of ~1100 follow-up turns per run did not resume at the reply end:
- 16 of the 27 were cheap: the prompt-tail fallback was there, and only the reply was re-prefilled.
- 11 were whole-conversation re-prefills: far back, at 0 / 2304 / an old block boundary, each within 0.5 s of the
  previous reply. Together with the cheap ones that is 0.40-0.47M re-prefilled tokens per run, almost all of it
  from these 11.

| Cause | Of 11 | Mechanism |
|---|---|---|
| Consumed reply checkpoint demoted while it was the only resume point | 4 | See below. |
| Re-tokenization in a long reply + fallback already evicted | 7 | See below. |

**Consumed reply checkpoint (bug, fixed behind a knob):**
- Turn N resumes at turn N-1's reply-end checkpoint R and copies it.
- decode-ckpt marked R "consumed, evict first" at the copy.
- That is wrong when turn N leaves nothing newer: its new message stays in R's 128-token unit (prompt tail == R),
  and its reply crosses no unit boundary (50-70 tokens).
- At saturation R is evicted within ~1 s. Turn N+1 then finds no state past an older block boundary.

**Re-tokenization:**
- The model's tokens do not round-trip through the text the harness sends back, so the hit stops inside the reply.
- That should cost only the reply, but C releases the prompt-tail fallback early in the decode. A 2k-10k token
  reply outlives it in a full cache (the free queue cycles in about a minute).

Re-tokenization splits (generated -> sent back by the next turn):

| Generated | Re-tokenized |
|---|---|
| `@` `green` | `@g` `reen` |
| ` nal` `ive` | ` n` `alive` |
| `=` `add` | `=add` |
| `-t` `oggle` | `-toggle` |
| `GS` `GR` | `G` `SG` `R` |
| ` blob` `of` | ` blo` `bo` `f` |

These are model-generated non-canonical tokenizations; the harness re-sends the text exactly.

**Holding the fallback through the decode (`RELEASE_TAIL=0`) is rejected:**
- It cures the re-tokenization path: the fallback was present in 36 of 38 split-in-reply turns.
- But it holds an extra state set per running request (~6% of the cache).
- One server (GPU1) collapsed in the KV-saturated phase: 1218.5 vs 1402.3 gen tok/s, last 5 min at 224 tok/s,
  16 far-back resumes.
- The other (GPU2, the fastest card) was even: 1412.3 vs 1379.9.

**Fix for the bug: `VLLM_ARC3_DECODE_CKPT_SETTLE=1`** (in `decode-ckpt`, default 0 until its live A/B; CPU-tested).
A copied reply checkpoint is demoted only once the copying turn holds a newer resume point:
- its own prompt-tail states past it, checked every step, so in the usual case right after its prefill;
- or its own reply checkpoint, at its finish.

Otherwise it stays the game's resume point and moves to the LRU tail with the turn's blocks.

`dev/test_consumed_settle.py`:
- same-unit turn under KV pressure: resumes at R with SETTLE=1, loses R with SETTLE=0 (the old behaviour);
- newer prompt tail: R is demoted right after the prefill;
- registered reply checkpoint: R is demoted.

`dev/test_decode_ckpt_sched.py`: 43 checks pass; one check moved to the new demotion time.

**Open:**
1. Live A/B of `SETTLE=1` (expected: the ~1/3 of whole-conversation re-prefills from the bug disappear).
2. Keeping the fallback alive through long decodes without holding it (the other ~2/3). Alternatively, the harness
   could send token ids so replies always round-trip.
3. The QSA ring out of the shared pool (+2% KV).

## RTX PRO 6000 Max-Q, 2026-10-29 evening: re-tokenized replies, session retention, DFlash2, the v43 harness

### The remaining whole-conversation re-prefills

`dev-ckpt-trace` + `dev-diverge-log` on 4 servers (`dev/trace_report.py`): every far-back resume was a reply the next
prompt re-tokenized (the hit stops inside the reply) whose prompt-tail fallback had been evicted during a long
decode. Late in a run the running requests hold ~92% of the pool and the free queue turns over in 30-100 s.

Re-tokenizations (`dev/retok_classes.py`, 259 cases in 11 server logs):
- 206 the same text split differently in reasoning or content, 47 in tool calls (`=` `add` -> `=add`): the model's
  own non-canonical tokenizations; the harness re-sends the text exactly.
- 5 real text changes in tool calls (the parser's type coercion: `json.dumps` spacing, `True` -> `true`) and 1 stray
  `</think>`.

`VLLM_ARC3_DECODE_CKPT_SETTLE` now defaults to 1 (its A/B: whole-conversation re-prefills 18 -> 9).

### New patches (apply.py, all default off; generators and CPU tests in `runtime_patches/dev`)

| Patch | What it does |
|---|---|
| `junction-pin` | A game's first call resumes at the shared system prompt's end (`ARC_JUNCTION_PIN=1`) |
| `reply-token-pin` | The API server records each reply's generated ids; when the next prompt re-encodes the same text to other ids it splices the generated ids back at the last shared byte boundary (`ARC_REPLY_PIN=1`). The text stays byte-identical, and the prefix cache keys on ids, so the KV always matches them |
| `tool-call-roundtrip` | The model's raw tool-call body is kept by call id and rendered back instead of the parser's re-serialized JSON |
| `session-retention` | With the harness's session tags, a live game's latest-turn blocks are evicted after everything else; released at a trim, at the game's end, or after `ARC_SESSION_IDLE_S` (300) idle; `ARCSESS` log line |
| `dev-ckpt-trace` | Per resume that is not at the reply end: its cause (`dev/trace_report.py`) |
| `swa-decode-tail`, `pr-60767` | DFlash: see below |

### Three-way end-to-end (22 games, 20 min, both card orders, `dev/e2e_three.sh`)

| | Gen tok/s (round a / b) | Next turns not at the reply end | Far-back resumes (harness view) |
|---|---|---|---|
| N = C + `junction-pin` | 1375 / 1421 | 25 / 18 | 4 / 3 |
| P = N + `reply-token-pin` + `tool-call-roundtrip` | 1408, 1440 / 1424, 1405 | 1, 0 / 1, 2 | 1, 0 / 0, 8 |
| PS = P + `session-retention` | 1458 / 1433 | 0 / 0 | 0 / 0 |

- P vs N: +1.3% averaged over both card orders. The pin removes the re-tokenization cause entirely (on P ~6% of
  replies are re-split, all pinned).
- PS vs P: +1.65%, ahead on both cards, the gain in the KV-saturated last 10 min. P's remaining losses are
  registered reply checkpoints of waiting games evicted at 98% KV; retention keeps them.
- PS is `serve_best.sh int` now (BEST_CONFIGS.md). The one remaining cause seen in P: a length-capped reply ending
  within the in-flight margin before a boundary registers no reply checkpoint.

### DFlash2 retry

- **Gap 1 fixed** (`swa-decode-tail`): decode-ckpt registered no reply-end entry for the drafter's sliding-window
  group, and a hybrid hit is the minimum over the groups, so every DFlash turn fell back to the prompt tail. At the
  finish the sliding-window manager now hashes its window blocks behind the reply end and adds a partial tail entry.
  No extra retention is needed: the window (2048) is 16 units and the blocks are freed on committed tokens, so the
  window behind the boundary is always still allocated. `dev/test_swa_decode_tail.py`: 200/200 reply-end hits for
  drafter blocks of 2304 and 1152.
- **vLLM #60767 ported** (`pr-60767`): the worker's block tables kept the ids of sliding-window blocks freed below
  the window, and a KV tile straddling the window start loaded them (0 x NaN = NaN). Entries wholly below the reach of
  the first scheduled token now point at the request's first entry in reach. Upstream uses the null block, but here
  dummy runs write Mamba state into block 0 (kv-packed-state-groups), so it is not known to be finite.
  `dev/test_pr_60767.py` (GPU) passes. #64109 (a tail-only drafter manager, block-aligned hits only) and #57613
  (retention-interval tails) are not needed.
- Live: 24/24 reply-end hits, cache-vs-recompute TV 0.18 (floor 0.35), 0 NaN.
- KV: 2.10M vs 2.20M tokens at startup, although the pool has more slabs (1151 vs 1077: no MTP layer). The drafter's
  1152-token blocks fill half a slab each, and the startup figure counts its per-request window reservation.
- replay25, 3 drafts (block 4 as the card recommends), FP8 drafter, TRITON_ATTN: **1873.8 vs 1891.4 tok/s (-0.9%)**,
  2.87 vs 2.98 tokens per step. At parity, not adopted. The MTP head is not loaded with DFlash (66.7 vs 67.4 GiB).
  Open: 4-6 drafts.

### The v43 harness (main 33fd173)

- The session tags are ported (a commit on 33fd173: `--harness` it in build_notebook).
- `run_agent.py` defaults reasoning stripping and harness memory ON, but the notebook sets both OFF: e2e runs must pass
  `--no-strip-reasoning --no-harness-memory` (`AGENT_ARGS` in `e2e_ab.sh`).

| v43 + PS, as shipped | Gen tok/s | KV mean (max) | Far-back resumes | Preemptions |
|---|---|---|---|---|
| 22 games, GPU0 | 1460 | 74.0% (94.0%) | 0 | 0 |
| 21 games, GPU3 | 1386 | 70.5% (92.5%) | 0 | 0 |

22 games fit. With run_agent's defaults 22 overflowed (14 / 7 whole contexts evicted, plus 15-18 re-prefills from
the reasoning strips).

**Open:**
1. Clamp the GDN commit at the length cap too, so capped replies register like stopped ones (no margin rule).
2. DFlash2 with 4-6 drafts (replay first).
3. Allocate the decode-checkpoint blocks at the first boundary crossing (6.1% of the pool held by running requests).
