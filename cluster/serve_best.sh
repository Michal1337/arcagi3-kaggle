#!/usr/bin/env bash
# cluster/serve_best.sh {fp8|int|nvfp4} GPU PORT: the two configurations of runtime_patches/BEST_CONFIGS.md on
# cluster/lord_serve.sh. Everything else (SERVE_MODE, FLASHNEXT_MODEL, MODEL_SUBDIR, LORD_RUNTIME = a runtime with
# FlashInfer 0.7.1 for sm12x-moe, LORD_RT, GPU_UTIL, MAX_MODEL_LEN, ...) comes from the caller's environment, as for
# lord_serve.sh. Variables already set in the environment win over the defaults below.
#   fp8: FP8 KV + the zero-drift kernel patches, 14 games at 110k context
#   int: INT QSA KV + the s3 expert mask (9216 of 24576 routed experts, a different count per layer; 2026-10-31,
#        was 32 per layer) + probabilistic MTP drafting + GDN deferred commit + reply reuse
#        (decode-ckpt, reply token pin, session retention) + kernels, 38 games (2026-10-31: its KV capacity at ~107k
#        tokens per game; the evals ran 25 = all public games; was 22); the session retention
#        needs the harness's session tags (vllm_xargs arc_session; servers ignore untagged calls)
#   nvfp4: int with the QSA K/V cache in plain NVFP4 instead of INT K5/V6, GPU memory 0.96, 45 games
set -euo pipefail
VARIANT=${1:?fp8, int or nvfp4}; shift
HERE=$(cd "$(dirname "$0")" && pwd)
BASE=b12x-shared-workspace,gdn-verify-v2,gdn-copy-free,hc-mix-fused,aux-stream-proj,shared-after-router,arc3-sm120-fp8-gemm,draft-head-fp8,sm12x-moe,router-topk-triton
export MTP_INDEX_SHARE=${MTP_INDEX_SHARE:-1} VLLM_ARC3_SM12X_MOE=${VLLM_ARC3_SM12X_MOE:-1}
export EXTRA_ARGS=${EXTRA_ARGS:---moe-backend=flashinfer_b12x}
export VLLM_ARC3_LM_HEAD_SUBSET=${VLLM_ARC3_LM_HEAD_SUBSET:-96000}
# the LM-head subset's base ids: the 32k list + every id the model generated in local transcripts (fewer impossible tokens)
export VLLM_ARC3_LM_HEAD_SUBSET_VOCAB=${VLLM_ARC3_LM_HEAD_SUBSET_VOCAB:-$HERE/lord_lm_head_base.json}
case $VARIANT in
  fp8)
    export RUNTIME_PATCHES=${RUNTIME_PATCHES:-$BASE,qsa-fused-prepare,qsa-fp8-retune,sm120-gemm-m128,lm-head-subset}
    export MAX_NUM_SEQS=${MAX_NUM_SEQS:-14}
    ;;
  nvfp4)
    # 2026-10-31 on the s3 mask, one RTX PRO 6000: INT K5/V6 4,124,954 KV tokens at GPU memory 0.98 = 38 games at
    # ~107k tokens each; plain NVFP4 (576 bytes / token / attention layer vs 768) 4,910,080 at 0.96 = 45 games (0.98 ran
    # out of memory in the QSA indexer's prefill logits). NVFP4 evals (25 games): 55.45 / 57.93 / 63.22 / 56.47 / 54.19 = 57.45
    # vs the INT pooled baseline 60.0 (SD 3.0 per run; z -1.6 - inconclusive, -2.5 if real; nv4_r6 lost a game to the write_file bug).
    # Then int's settings (the fall-through below); its empty INT views stay empty ("-" defaults, not ":-").
    export VLLM_ARC3_QSA_KV_INT= VLLM_ARC3_QSA_KV_INT_MTP= GPU_UTIL=${GPU_UTIL:-0.96} MAX_NUM_SEQS=${MAX_NUM_SEQS:-45}
    ;&
  int)
    export RUNTIME_PATCHES=${RUNTIME_PATCHES:-$BASE,router-topk-any,kv-copy-chunked,qsa-kv-nvfp4,qsa-kv-int,sm120-gemm-m128,lm-head-subset,expert-prune,mtp-prob-draft-vocab,qsa-shared-topk,gdn-deferred-commit,pruned-router-gemm,sm12x-direct-graph,moe-add-combine,decode-retune,aux-stream-priority,decode-ckpt,gdn-verify-mma,mrope-headroom,pr-62841,pr-62596-fallback,pr-59528,junction-pin,reply-token-pin,tool-call-roundtrip,session-retention}
    export KV_DTYPE=${KV_DTYPE:-nvfp4} VLLM_KV_CACHE_LAYOUT=${VLLM_KV_CACHE_LAYOUT:-BLHNC}
    export VLLM_ARC3_QSA_KV_INT=${VLLM_ARC3_QSA_KV_INT-5,6,1} VLLM_ARC3_QSA_KV_INT_MTP=${VLLM_ARC3_QSA_KV_INT_MTP-7,4,1}
    export VLLM_ARC3_EXPERT_PRUNE=${VLLM_ARC3_EXPERT_PRUNE:-$HERE/../runtime_patches/expert_masks/s3_t9216.json}
    export DRAFT_SAMPLE=${DRAFT_SAMPLE:-probabilistic}
    export VLLM_ARC3_GDN_DEFER=${VLLM_ARC3_GDN_DEFER:-8}  # gdn-deferred-commit history length
    # reply reuse: a GDN checkpoint at the reply's last 128-token boundary, so the next turn resumes there instead
    # of re-prefilling the reply; it needs the speculative config's disable_eagle_block_drop (EAGLE_BLOCK_DROP=0)
    export VLLM_ARC3_DECODE_CKPT=${VLLM_ARC3_DECODE_CKPT:-128} EAGLE_BLOCK_DROP=${EAGLE_BLOCK_DROP:-0}
    # new games resume after the shared system prompt + tools (--enable-mamba-shared-prefix-checkpoint)
    export SHARED_PREFIX_CKPT=${SHARED_PREFIX_CKPT:-1}
    # junction-pin: a game's first call resumes at the shared system prompt's end; reply-token-pin: the model's own
    # token ids for its earlier replies, so a re-tokenized reply no longer stops the hit inside it; tool-call-roundtrip:
    # the model's raw tool-call body is rendered back; session-retention (with the harness's session tags): a game
    # waiting between turns keeps its context cached first. 2026-10-29: +1.3% (pins) and +1.65% (retention) gen tok/s,
    # 0 whole-context re-prefills (TOKS_FINDINGS.md)
    export ARC_JUNCTION_PIN=${ARC_JUNCTION_PIN:-1} ARC_REPLY_PIN=${ARC_REPLY_PIN:-1}
    # CUDA GDN verify: VLLM_ARC3_GDN_VERIFY_MMA_SO = a prebuilt arc3_gdn_mma.so, else nvcc builds it at start
    # (cached); without a toolchain the Triton verify is used
    export VLLM_ARC3_GDN_VERIFY_MMA=${VLLM_ARC3_GDN_VERIFY_MMA:-1}
    export MAX_NUM_SEQS=${MAX_NUM_SEQS:-38}
    # one 2304-token hybrid KV block per prefill chunk + room for 64 x 4 decode tokens (align-mode splits
    # at block boundaries: a 2048 budget minus decode left ~1960 + remainder chunks)
    export MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-2560}
    ;;
  *) echo "variant: fp8, int or nvfp4" >&2; exit 2 ;;
esac
exec "$HERE/lord_serve.sh" "$@"
