# dc_env.sh: configs for the 2026-10-28 runs (sourced). A = production int (incl. the gdn-deferred-commit race fix);
# B = A + decode-ckpt + gdn-verify-mma + mrope-headroom + pr-62841 + pr-62596-fallback + pr-59528;
# C = B + EAGLE_BLOCK_DROP=0 (speculative-config disable_eagle_block_drop) + SHARED_PREFIX_CKPT=1
BASE=b12x-shared-workspace,gdn-verify-v2,gdn-copy-free,hc-mix-fused,aux-stream-proj,shared-after-router,arc3-sm120-fp8-gemm,draft-head-fp8,sm12x-moe,router-topk-triton
FULL=$BASE,router-topk-any,kv-copy-chunked,qsa-kv-nvfp4,qsa-kv-int,sm120-gemm-m128,lm-head-subset,expert-prune,mtp-prob-draft-vocab,qsa-shared-topk,gdn-deferred-commit,pruned-router-gemm,sm12x-direct-graph,moe-add-combine,decode-retune,aux-stream-priority
COMMON="KV_DTYPE=nvfp4 VLLM_KV_CACHE_LAYOUT=BLHNC VLLM_ARC3_QSA_KV_INT=5,6,1 VLLM_ARC3_QSA_KV_INT_MTP=7,4,1 VLLM_ARC3_LM_HEAD_SUBSET=96000 VLLM_ARC3_LM_HEAD_SUBSET_VOCAB=$HOME/arc3/wt_int/cluster/lord_lm_head_base.json VLLM_ARC3_EXPERT_PRUNE=$HOME/arc3/wt_int/runtime_patches/expert_masks/target_k32.json DRAFT_SAMPLE=probabilistic MTP_INDEX_SHARE=1 VLLM_ARC3_SM12X_MOE=1 EXTRA_ARGS=--moe-backend=flashinfer_b12x MAX_NUM_SEQS=22 VLLM_ARC3_GDN_DEFER=8 MAX_BATCHED_TOKENS=2560"
CFG_A="$COMMON RUNTIME_PATCHES=$FULL"
CFG_B="$COMMON RUNTIME_PATCHES=$FULL,decode-ckpt,gdn-verify-mma,mrope-headroom,pr-62841,pr-62596-fallback,pr-59528 VLLM_ARC3_DECODE_CKPT=128 VLLM_ARC3_GDN_VERIFY_MMA=1 VLLM_ARC3_GDN_VERIFY_MMA_SO=$HOME/arc3/fi071/port/gdn_mma/build/arc3_gdn_mma.so"
CFG_C="$CFG_B EAGLE_BLOCK_DROP=0 SHARED_PREFIX_CKPT=1"
