#!/usr/bin/env bash
# pp_serve.sh VERSION PORT: serve our checkpoint from ~/arc3/lord_runtime_pp_VERSION with pipeline parallelism (TP 1 x
# PP 2) on GPUs 2,3: MTP-3 with disable_eagle_block_drop, RecoverSSM (arcagi's recoverssm_pp makes it PP-safe), the
# prefix cache as served (128 unit, retention 0), async scheduling, the INT KV cache (BLHNC, 2304-token blocks); decode tail + junction pin on.
V=${1:?v1 or v2}; PORT=${2:-18125}
M=~/arc3/models/hf-mixed-mtp-nvfp4
LOGS=~/arc3/fi071/logs
RT=$HOME/arc3/lord_runtime_pp_$V GPU=2,3 exec ~/arc3/rt_env_job.sh env \
  VLLM_ARC3_GDN_RECOVERSSM=1 ARC_DECODE_TAIL_UNIT=128 ARC_JUNCTION_PIN=1 ARC_JUNCTION_PIN_TASK=0 ARC_REPLY_PIN=0 \
  VLLM_ARC3_SM12X_MOE=1 VLLM_PP_COHORT_BALANCE=1 VLLM_GDN_DECODE_KERNEL=triton \
  VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  VLLM_ENABLE_CUDA_COMPATIBILITY=0 VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  VLLM_KV_CACHE_LAYOUT=BLHNC VLLM_ARC3_QSA_KV_INT=5,6,1 VLLM_ARC3_QSA_KV_INT_MTP=7,4,1 \
  python3 -m vllm.entrypoints.cli.main serve $M --served-model-name qwen38 --host 127.0.0.1 --port $PORT \
  --load-format safetensors --dtype bfloat16 --tensor-parallel-size 1 --pipeline-parallel-size 2 \
  --distributed-executor-backend mp --max-model-len 139264 --max-num-seqs 16 --max-num-batched-tokens 2560 \
  --async-scheduling --enable-chunked-prefill --enable-prefix-caching --prefix-match-unit 128 \
  --prefix-cache-retention-interval 0 --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3, "disable_eagle_block_drop": true}' \
  --gpu-memory-utilization 0.92 --kv-cache-dtype nvfp4 --attention-config '{"indexer_kv_dtype": "fp8"}' \
  --mamba-ssm-cache-dtype bfloat16 --chat-template $M/chat_template.jinja --no-enable-log-requests \
  --moe-backend flashinfer_b12x --quantization compressed-tensors --enable-prompt-tokens-details
