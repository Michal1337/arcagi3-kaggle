# The two serving configurations of 2026-10-15 (RTX PRO 6000)

Measured on the RTX PRO 6000 Max-Q workstation (TOKS_FINDINGS.md, section 2026-10-14/15). `cluster/serve_best.sh
{fp8|int} GPU PORT` serves either one on `cluster/lord_serve.sh`; this file lists what each needs, e.g. for the
Kaggle notebook (`scripts/build_notebook.py`: its `RUNTIME_PATCHES` constant and the server's environment).

## Common to both

- Runtime: the overlay image + **FlashInfer 0.7.1** (for `sm12x-moe`; Kaggle dataset `majkel1337/flashinfer-0-7-1-cu130`,
  as `build_notebook.py --sm12x-moe` installs it), `--moe-backend flashinfer_b12x`, `VLLM_ARC3_SM12X_MOE=1`.
- MTP3 with the 32k draft vocabulary (`VLLM_QWEN4_EXP_DRAFT_VOCAB`, i.e. lord_serve's `DRAFT_VOCAB=1`) and
  `MTP_INDEX_SHARE=1`.
- `lm-head-subset` with `VLLM_ARC3_LM_HEAD_SUBSET=96000`: reads the draft-vocabulary file
  (`VLLM_QWEN4_EXP_DRAFT_VOCAB`, or `VLLM_ARC3_LM_HEAD_SUBSET_VOCAB` when MTP is off). It is the only part of either
  config that measurably changes outputs (~1 token in 30-70k becomes impossible); leave it out for strictly
  unchanged outputs (-1% tok/s, -3.6% KV).
- Patches applied in this order (apply.py's list order; `--only` with the ids below).

## `fp8`: FP8 KV, 14 games (zero drift apart from the LM-head subset)

```
RUNTIME_PATCHES=b12x-shared-workspace,gdn-verify-v2,gdn-copy-free,hc-mix-fused,aux-stream-proj,shared-after-router,
  arc3-sm120-fp8-gemm,draft-head-fp8,sm12x-moe,router-topk-triton,qsa-fused-prepare,qsa-fp8-retune,sm120-gemm-m128,
  lm-head-subset
KV_DTYPE=fp8_e4m3 (default)   MAX_NUM_SEQS=14   agent --concurrency 14
```
Replay vs the served config (same card): +1.6% at 14 contexts, +5.7% at 25.

## `int`: INT QSA KV + expert pruning + probabilistic drafting + GDN deferred commit + decode glue + reply reuse, 22 games

```
RUNTIME_PATCHES=b12x-shared-workspace,gdn-verify-v2,gdn-copy-free,hc-mix-fused,aux-stream-proj,shared-after-router,
  arc3-sm120-fp8-gemm,draft-head-fp8,sm12x-moe,router-topk-triton,router-topk-any,kv-copy-chunked,qsa-kv-nvfp4,
  qsa-kv-int,sm120-gemm-m128,lm-head-subset,expert-prune,mtp-prob-draft-vocab,qsa-shared-topk,gdn-deferred-commit,
  pruned-router-gemm,sm12x-direct-graph,moe-add-combine,decode-retune,aux-stream-priority,decode-ckpt,
  gdn-verify-mma,mrope-headroom,pr-62841,pr-62596-fallback,pr-59528,junction-pin,reply-token-pin,
  tool-call-roundtrip,session-retention
KV_DTYPE=nvfp4                     (the carrier dtype of qsa-kv-int)
VLLM_KV_CACHE_LAYOUT=BLHNC         (required by the nvfp4 / int cache views)
VLLM_ARC3_QSA_KV_INT=5,6,1         (K INT5, V INT6 Hadamard-rotated)
VLLM_ARC3_QSA_KV_INT_MTP=7,4,1     (the MTP draft layer: K INT7, V INT4 rotated - same slot size)
VLLM_ARC3_EXPERT_PRUNE=runtime_patches/expert_masks/s3_t9216.json  (s3: 9216 experts, per-layer counts; 2026-10-31,
                                   was target_k32.json; or the file content inline - see below)
DRAFT_SAMPLE=probabilistic         (lord_serve.sh -> speculative config draft_sample_method)
VLLM_ARC3_LM_HEAD_SUBSET_VOCAB=cluster/lord_lm_head_base.json   (draft vocabulary: their 32k list, as before)
VLLM_ARC3_GDN_DEFER=8              (gdn-deferred-commit history length)
VLLM_ARC3_DECODE_CKPT=128          (decode-ckpt: the next turn resumes at the reply's last 128-token boundary)
EAGLE_BLOCK_DROP=0                 (lord_serve.sh -> speculative config disable_eagle_block_drop; decode-ckpt needs it)
SHARED_PREFIX_CKPT=1               (lord_serve.sh -> --enable-mamba-shared-prefix-checkpoint)
ARC_JUNCTION_PIN=1                 (junction-pin: a game's first call resumes at the system prompt's end)
ARC_REPLY_PIN=1                    (reply-token-pin: the model's own token ids for its earlier replies)
                                   session-retention needs the harness's session tags (see 2026-10-29 evening)
VLLM_ARC3_GDN_VERIFY_MMA=1         (CUDA GDN verify; VLLM_ARC3_GDN_VERIFY_MMA_SO = a prebuilt .so, else nvcc at
                                    start, else the Triton verify)
MAX_NUM_SEQS=38                    agent --concurrency 38 (2026-10-31: the KV capacity at ~107k tokens per game, as
                                   Kaggle runs; the evals ran 25 = all public games: the score of 18, 36% faster;
                                   was 22 with target_k32: KV peaked at ~98.5% of 2.22M tokens)
MAX_BATCHED_TOKENS=2560            one 2304-token KV block per prefill chunk + 256 decode tokens (+1.3% e2e, -0.46% KV)
no qsa-fused-prepare (it writes the fp8 cache itself)
```
**2026-10-31: the s3 mask and 25 games.** Eval scores (25 games, 360k-token pool; mean of the runs):
unpruned 57.27, s1 (3072 experts) 58.47, s2 (6144) 60.47, s3 (9216) 61.59 at 18 games and 62.14 at 25 games:
pruning up to s3 is score-neutral (the 10 runs pooled: 60.0, SD 3.0 per run). Every cut beyond s3 lost: s4'
(12288) 49.29, s3d15 (10752, decode-ranked) 43.30, s4 / s3d30 broke. On s3, the singleton routing rules lose:
drop 52.29 (-7.7), substitution 56.50 over 4 runs (-3.5, z -2.0) for +7% gen tok/s - route-core stays off.
NVFP4 QSA KV: the **nvfp4** option below; int keeps INT K5/V6.

**nvfp4 option** (`serve_best.sh nvfp4`, `build_notebook.py --best nvfp4`): int with the QSA K/V cache in plain
NVFP4 - `VLLM_ARC3_QSA_KV_INT` and `VLLM_ARC3_QSA_KV_INT_MTP` empty (KV_DTYPE=nvfp4 stays the carrier),
`GPU_UTIL=0.96`, `MAX_NUM_SEQS=45`. 2026-10-31 on the s3 mask, one RTX PRO 6000: INT K5/V6 4,124,954 KV tokens at GPU memory 0.98 = 38 games at ~107k tokens each; plain NVFP4 (576 bytes / token / attention layer vs 768) 4,910,080 at 0.96 = 45 games (0.98 ran out of memory in the QSA indexer's prefill logits). NVFP4 evals (25 games): 55.45 / 57.93 / 63.22 / 56.47 / 54.19 = 57.45 vs the INT pooled baseline 60.0 (SD 3.0 per run; z -1.6 - inconclusive, -2.5 if real; nv4_r6 lost a game to the write_file bug).

End-to-end vs the served config at 14 games: **+18% gen tok/s** (60 min, both card orders, 0 preemptions) before the
2026-10-16 additions (LM-head base, qsa-shared-topk, gdn-deferred-commit); those: about +1.5% end-to-end steps/s (20-min A/B, both card orders; that run also had a draft vocabulary costing ~1% acceptance, since dropped).
2026-10-16 evening decode bundle (pruned-router-gemm, sm12x-direct-graph, moe-add-combine, decode-retune,
aux-stream-priority): **+1.3% gen tok/s** end-to-end (20 min, both card orders, same KV); moe-add-combine and
decode-retune are bit-identical, sm12x-direct-graph changes the MoE accumulation order at 65-128 rows as it already
did at <= 64 (rel. 1.4e-3, ~100x below the W4A4 error).
Drift vs a BF16-KV server: none measurable (+0.02% perplexity, se 0.14%) apart from the LM-head subset (with the new
base: 0 impossible tokens in 59.6k probe tokens, ~1 in 95k on held-out games). gdn-deferred-commit is bit-exact.

## 2026-10-28: the deferred-commit fix and the next candidate

- **`gdn-deferred-commit` was fixed** (a cross-program race on the shared key history: silent state corruption of
  1-2 requests per step at >= 8 rows, TOKS_FINDINGS.md 2026-10-28). The fix is in its apply.py entry, so every config
  listing `gdn-deferred-commit` gets it; rebuild the notebook's embedded apply.py.
- **Measured candidate "C"** (22 games, 20 min, both card orders): **+10.9 / +9.1 % gen tok/s** vs `int` with the
  stop-aware decode-ckpt (2026-10-28 night; +3.4 / +3.6 % before it), prefix hit 96.5 vs 92 %, 0 preemptions, 0
  errors. It is `int` plus:
  - `RUNTIME_PATCHES` += `decode-ckpt,gdn-verify-mma,mrope-headroom,pr-62841,pr-62596-fallback,pr-59528`;
  - `VLLM_ARC3_DECODE_CKPT=128 VLLM_ARC3_GDN_VERIFY_MMA=1` (`VLLM_ARC3_GDN_VERIFY_MMA_SO=<prebuilt .so>`, else a JIT
    build at start);
  - the speculative config's `"disable_eagle_block_drop": true` (lord_serve `EAGLE_BLOCK_DROP=0`; decode-ckpt needs it);
  - `--enable-mamba-shared-prefix-checkpoint` (lord_serve `SHARED_PREFIX_CKPT=1`).

  The first version ran at ~+11 % until the KV cache filled, then lost it to evictions. The root cause (the GDN
  commit folded tokens past the reply's stop token, so ~7 % of replies got no reply checkpoint) is fixed in
  decode-ckpt itself (TOKS_FINDINGS.md 2026-10-28 night). Since 2026-10-29 C is the `int` config of
  `serve_best.sh`; the Kaggle notebook's `RUNTIME_PATCHES` and environment need the same additions.
- **2026-10-29 night** (TOKS_FINDINGS.md):
  - The KV block audit of C found no leaks and ~4.7% structural waste (QSA ring 2%, state slab padding ~1.7%,
    last attention blocks 1%).
  - `VLLM_ARC3_DECODE_CKPT_SETTLE=1` fixes a decode-ckpt bug behind ~1/3 of the remaining whole-conversation
    re-prefills. Since its live A/B (re-prefills 18 -> 9) it is the default.
  - `VLLM_ARC3_DECODE_CKPT_RELEASE_TAIL=0` is not recommended: one of two servers collapsed at KV saturation.

## 2026-10-29 evening: re-tokenized replies and session retention ("PS", now the `int` config)

Three configs, 22 games, 20 min, both card orders (TOKS_FINDINGS.md 2026-10-29 evening):

| | Gen tok/s vs the previous row | Whole-context re-prefills (far-back resumes) per server |
|---|---|---|
| N = C + `junction-pin` | | 4 / 3 |
| P = N + `reply-token-pin` + `tool-call-roundtrip` | +1.3% | 1, 0 / 0, 8 |
| **PS** = P + `session-retention` | **+1.65%** (ahead on both cards) | **0 / 0** |

- `reply-token-pin` removes the re-tokenization cause entirely (~6% of replies are re-split by the tokenizer).
- `session-retention` removes the rest: registered reply checkpoints of waiting games evicted at 98% KV.
- PS is now `serve_best.sh int`. **The harness must send the session tags** (`vllm_xargs {"arc_session": ...}` on
  every call of a game, a 1-token `arc_release` at a trim and at the game's end; `ARC_SESSION_XARGS=0` turns them off).
  Without the tags `session-retention` does nothing (= P). The v43 harness with the tags: main's 33fd173 + the
  session-tags commit (`--harness` that commit in build_notebook).
- v43 harness (33fd173) as shipped (`--no-strip-reasoning --no-harness-memory`: run_agent defaults them on, the
  notebook off) with PS: **22 games fit** (KV peak 94%, 0 far-back resumes, 0 preemptions, 1460 gen tok/s on GPU0).
  With run_agent's defaults (stripping + harness memory on) 22 overflowed: always pass both flags in e2e runs.
  (Since the 2026-10-29 consolidation main's harness is v43 + the session tags without switches: its run_agent plays
  v43 as shipped with no flags.)
- The Kaggle notebook needs the same additions as for C: the four patches in `RUNTIME_PATCHES`,
  `ARC_JUNCTION_PIN=1 ARC_REPLY_PIN=1`, and the harness with the tags.
- DFlash2 (`swa-decode-tail` + `pr-60767`, both default off) now works with reply reuse (24/24 reply-end hits) but is
  only at parity with MTP3 in decode (-0.9%, replay25): not adopted.

## Kaggle notes

- Same memory on the Server Edition: the KV capacity and the 22-game ceiling carry over 1:1.
- This card is power-capped at decode (300 W, SM clock 1.5-1.7 GHz); the Server Edition (600 W) runs at higher
  clocks, so latency-bound kernels and stream-overlap effects (aux-stream-priority) may weigh differently there.
- Compute-dependent choices were made on a 300 W card and may differ at 600 W: MTP3 vs MTP4 (MTP4 -3% here), prefill
  chunk `MAX_BATCHED_TOKENS` 2048 vs 8192 (+24% prefill, -8.7% KV here), and the kernel config tables (tuning scripts in
  `runtime_patches/dev/`).
- **Expert-pruning mask in a notebook:** `VLLM_ARC3_EXPERT_PRUNE` also takes the JSON inline, so no extra file or
  dataset is needed (`build_notebook.py --best int --expert-mask FILE` does this: e.g. the per-layer
  `runtime_patches/expert_masks/s3_t9216.json`, 9216 experts = 192 per layer on average, KV 4.16M vs 1.94M
  unpruned, eval 58.21 / 64.97 vs 58.52 / 56.01 - runtime_patches/dev/prune/README.md): set it to the content
  of `runtime_patches/expert_masks/target_k32.json` (6 KB,
  `{"layer": [pruned expert ids]}`; the `.pt` and `.json` forms are identical).
- **The LM-head base file** (`cluster/lord_lm_head_base.json`, 230 KB) goes with the notebook like the 32k list:
  `VLLM_ARC3_LM_HEAD_SUBSET_VOCAB=<path>`. Built from our own games' transcripts (public games) + their 32k list; an
  unseen game may emit other tokens (each one an impossible token for the subset head: ~1 in 95k on held-out games).
  (`cluster/lord_draft_vocab_freq24k.json`, a draft vocabulary from the same transcripts, is not adopted: see
  TOKS_FINDINGS.md.)
- **In a notebook that builds its own `vllm serve` command** (not lord_serve.sh), the `int` env above maps to:
  `--kv-cache-dtype nvfp4`, `--max-num-seqs 22`, the speculative config with `"draft_sample_method": "probabilistic"`
  (next to `"method": "mtp"`, `"num_speculative_tokens": 3`, `"use_local_argmax_reduction": true`,
  `"index_share_for_mtp_iteration": true`), and the server environment `VLLM_KV_CACHE_LAYOUT=BLHNC`,
  `VLLM_ARC3_QSA_KV_INT=5,6,1`, `VLLM_ARC3_QSA_KV_INT_MTP=7,4,1`, `VLLM_ARC3_EXPERT_PRUNE=<json>`,
  `VLLM_ARC3_LM_HEAD_SUBSET=96000`, `VLLM_ARC3_LM_HEAD_SUBSET_VOCAB=<head base>`, `VLLM_ARC3_GDN_DEFER=8`,
  `VLLM_ARC3_SM12X_MOE=1`; the patches go in via `RUNTIME_PATCHES` (apply.py is embedded by
  build_notebook.py).
- **FlashInfer 0.7.1 dataset** (`majkel1337/flashinfer-0-7-1-cu130`) must hold the 5 wheels used here:
  flashinfer_python-0.7.1, flashinfer_cubin-0.7.1, flashinfer_jit_cache-0.7.1+cu130,
  flashinfer_jit_cache_sm120f-0.7.1+cu130, nccl_extensions-0.1.0 (cp312).
- Expert pruning's masks come from public-game traffic recorded here; check behaviour on unseen games before relying on
  it (drift on public games: none measurable at 32 experts per layer, +0.18% at 64).
- First start compiles the new Triton kernels and FlashInfer's CuTe-DSL MoE kernels; a pre-built cache (Triton, FlashInfer)
  from the same runtime is portable across sm_120 cards.
