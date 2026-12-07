#!/bin/bash
# Serve Qwen3.8-Flash-Next the way the 2nd-place Milestone-2 notebook (lordhansolo, public LB 23.84)
# does: the vLLM nightly image e9757321 (0.29.1rc1.dev573) + their 32-file runtime overlay
# (Kaggle dataset lordhansolo/vllm-main-e975732-arc3: GDN RecoverSSM = MTP verification without
# per-draft state blocks, Mamba align-state retention / prompt-tail state for multi-turn prefix
# reuse, SM120 small BF16 GEMMs, exact C14/MTP3 CUDA graphs, input embedding in pinned host memory,
# ported vLLM main fixes) on primitive-ai's mixed NVFP4/FP8 checkpoint with its NVFP4 MTP head
# (their "hf-mixed-mtp-nvfp4" variant), with their serve flags and environment.
#   cluster/lord_serve.sh GPU PORT   (foreground; GPU "0,1" = tensor parallel over both)
# The host python3.12 runs the patched runtime copied out of the image ($M/lord_runtime; Helios: the
# image as an Apptainer SIF, SERVE_MODE=apptainer). (An enroot container mode for stud-3 was removed
# 2026-10-14: stud-3 and the .sqsh image are gone.)
# Env: FLASHNEXT_MODEL (model dir, mounted at /model), MODEL_SUBDIR (served dir inside it:
# mtpnvfp4 = their variant, see lord_model.sh), MAX_MODEL_LEN (147072), MAX_NUM_SEQS (14),
# GPU_UTIL (0.98), MAX_BATCHED_TOKENS (2048), MTP (3; 0 = none), DRAFT_VOCAB (1 = their 32k list or DRAFT_VOCAB_FILE; 0 with TP > 1),
# MAX_PIXELS (1048576 = our 15 px/cell frame image with its rulers, 1024x1024; they cap at 65536 = their 4 px/cell image),
# QUANT (compressed-tensors; auto = the checkpoint's config says), KV_DTYPE (fp8_e4m3), RECOVERSSM (1 on one GPU, else 0),
# SM120_GEMM (1; their RTX-only GEMMs: 0 elsewhere), TORCH_ARCH (the GPU's compute capability), PREFIX_CACHING (1), KV_OFFLOAD_GB (0),
# LOAD_STRATEGY (eager), PREFETCH_THREADS (16), EXTRA_ENV (KEY=VALUE ... for the server), LORD_RT ($M/lord_rt:
# applier + overlay + identity + vocab), LORD_RUNTIME ($M/lord_runtime, host mode), SERVE_MODE (host;
# apptainer = the upstream image as an Apptainer SIF (APPTAINER_SIF, any arch - Helios GH200 runs the arm64 build) with
# VLLM_PATCHED = a copy of the image's vllm package with the overlay applied, bind-mounted over it; APPTAINER_CACHE_DIR)
set -euo pipefail
M=/path/to/work
GPU=$1
PORT=$2
MODEL=${FLASHNEXT_MODEL:-$M/llms/Qwen3.8-Flash-Next-mixed-NVFP4-FP8}
SUB=${MODEL_SUBDIR:-mtpnvfp4}
LORD_RT=${LORD_RT:-$M/lord_rt}
# their checkpoint variant (symlinks into the download; built once)
[ "$SUB" != mtpnvfp4 ] || [ -f "$MODEL/$SUB/model.safetensors.index.json" ] || bash "$(dirname "$0")/lord_model.sh" "$MODEL"
MODE=host
TP_SIZE=$(awk -F, '{print NF}' <<< "$GPU")  # GPU "0,1" = one server over 2 GPUs (H100 pairs)
# the 32k draft vocabulary needs an unsharded LM head (TP 1); without it MTP drafts from the full
# vocabulary (the target verifies either way: only the acceptance changes)
DRAFT_VOCAB=${DRAFT_VOCAB:-$([ "$TP_SIZE" = 1 ] && echo 1 || echo 0)}
if [ "${SERVE_MODE:-auto}" = apptainer ]; then
  MODE=apptainer
  SIF=${APPTAINER_SIF:?set APPTAINER_SIF}
  PATCHED=${VLLM_PATCHED:?set VLLM_PATCHED (the overlay-patched vllm package)}
  ACACHE=${APPTAINER_CACHE_DIR:-/tmp/$USER/lord-apptainer-cache}
  mkdir -p "$ACACHE/tmp"
  MP=/model RTP=/lord_rt CACHE=/cache  # the model, lord_rt and the caches as the server sees them
else
  RT=${LORD_RUNTIME:-$M/lord_runtime}
  SITE=$RT/usr/local/lib/python3.12/dist-packages
  CUDA=$RT/usr/local/cuda-13.0
  OURS="$(dirname "$0")/../runtime_patches/apply.py"
  # (one job at a time: two jobs starting together patched the shared runtime at once and one
  # server died - "os.replace(...arc3patch.tmp) No such file", ew_pyact_a 2026-10-09)
  (
    flock 9
    python3 "$OURS" "$SITE" --revert  # ours off first: the overlay applier checks its files' hashes
    python3 "$LORD_RT/apply_vllm_main_e975732_arc3.py" "$SITE"  # (already patched: verifies only)
    # ours on top: the default set, or exactly RUNTIME_PATCHES (comma-separated ids) when set
    python3 "$OURS" "$SITE" ${RUNTIME_PATCHES+--only "$RUNTIME_PATCHES"}
  ) 9> "$RT/.arc3patch.lock"
  MP=$MODEL RTP=$LORD_RT CACHE=/tmp/$USER/lord-host-cache
  mkdir -p "$CACHE/tmp"
fi

MTP=${MTP:-3}
# the chat template's defaults: xhigh reasoning for our harness (other harnesses: e.g. without
# reasoning_effort, as dfranzen's SGLang server ran)
DEFAULT_KWARGS='{"preserve_thinking": true, "reasoning_effort": "xhigh"}'
CHAT_KWARGS=${CHAT_KWARGS:-$DEFAULT_KWARGS}
PROMPT_DETAILS=${PROMPT_DETAILS-1}  # usage.prompt_tokens_details.cached_tokens (gate.py work tokens); empty = off
SEQS=${MAX_NUM_SEQS:-14}
spec=()
if [ "$MTP" != 0 ]; then
  cfg="{\"method\": \"mtp\", \"num_speculative_tokens\": $MTP"
  # (A/B) DFLASH_MODEL: a DFlash drafter instead of the MTP head (needs the dflash-capture patch; MTP = its
  # draft tokens per step; set DRAFT_VOCAB=0 MTP_INDEX_SHARE=0, MTP-only options)
  [ -z "${DFLASH_MODEL:-}" ] || cfg="{\"method\": \"dflash\", \"model\": \"$DFLASH_MODEL\", \"num_speculative_tokens\": $MTP"
  # (A/B) DRAFT_ATTN_BACKEND: the draft's attention backend (DFlash needs one with non-causal attention)
  [ -z "${DRAFT_ATTN_BACKEND:-}" ] || cfg="$cfg, \"attention_backend\": \"$DRAFT_ATTN_BACKEND\""
  # (A/B) DRAFT_QUANT: the draft model's quantization (e.g. fp8: online W8A8 for a BF16 drafter)
  [ -z "${DRAFT_QUANT:-}" ] || cfg="$cfg, \"quantization\": \"$DRAFT_QUANT\""
  [ "$DRAFT_VOCAB" = 1 ] && cfg="$cfg, \"use_local_argmax_reduction\": true"
  # (A/B) draft steps 1+ reuse step 0's QSA top-k indices (the indexer runs once per proposal)
  [ "${MTP_INDEX_SHARE:-0}" = 1 ] && cfg="$cfg, \"index_share_for_mtp_iteration\": true"
  # (A/B) DRAFT_KV_DTYPE: the MTP draft layer's own KV cache dtype (e.g. fp8_e4m3 under KV_DTYPE=nvfp4)
  [ -z "${DRAFT_KV_DTYPE:-}" ] || cfg="$cfg, \"kv_cache_dtype\": \"$DRAFT_KV_DTYPE\""
  # (A/B) DRAFT_SAMPLE=probabilistic: drafts sampled from the draft distribution, ratio test min(1, p/q) (lossless)
  [ -z "${DRAFT_SAMPLE:-}" ] || cfg="$cfg, \"draft_sample_method\": \"$DRAFT_SAMPLE\""
  # (A/B) EAGLE_BLOCK_DROP=0: keep the 128-token prefix unit MTP drops from every cache hit (and the GDN prompt-tail
  # checkpoint one unit lower): +128 cached tokens per turn (395/403 recorded turns lost exactly that unit); only the
  # MTP layer's KV at the boundary position can be stale (if the token after it differs), drafts only
  [ "${EAGLE_BLOCK_DROP:-1}" = 0 ] && cfg="$cfg, \"disable_eagle_block_drop\": true"
  spec=(--speculative-config "$cfg}")
fi
# a decode step carries SEQS x (1 + MTP) tokens: capture up to that, rounded up to a multiple of 8
cap=$(( ( SEQS * (1 + MTP) + 7 ) / 8 * 8 ))
# the prefix match unit must divide the hybrid KV block size, which grows with the MTP drafts
# (MTP4: 1680-token blocks; MTP5: unknown yet - set PREFIX_UNIT)
unit=${PREFIX_UNIT:-$([ "$MTP" = 4 ] && echo 112 || echo 128)}
prefix=(--enable-prefix-caching --prefix-match-unit "$unit" --prefix-cache-retention-interval 0)
# (A/B) SHARED_PREFIX_CKPT=1: also a GDN (Mamba align) checkpoint at the shared-prefix junction where a sibling
# resumes: new games (and trimmed contexts) reuse the common ~3.2k-token system prompt + tools (first turns hit 0)
[ "${SHARED_PREFIX_CKPT:-0}" = 1 ] && prefix+=(--enable-mamba-shared-prefix-checkpoint)
[ "${PREFIX_CACHING:-1}" = 1 ] || prefix=(--no-enable-prefix-caching)
# (A/B) a CPU tier of the KV cache: prefixes evicted from the GPU are stored in pinned host RAM and
# loaded back instead of re-prefilled (the 32-game cliff: prefix hits 0%, 381 tok/s)
offload=()
if [ "${KV_OFFLOAD_GB:-0}" != 0 ]; then
  offload=(--kv-transfer-config "{\"kv_connector\": \"SimpleCPUOffloadConnector\", \"kv_role\": \"kv_both\", \"kv_connector_extra_config\": {\"cpu_bytes_to_use\": $(( KV_OFFLOAD_GB * 1073741824 ))}}")
fi
arch=${TORCH_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)}
envs=(CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  USE_TF=0 TRANSFORMERS_NO_TF=1 TRANSFORMERS_NO_TORCHVISION=1 TORCH_CUDA_ARCH_LIST=${arch:-12.0}
  VLLM_ENABLE_CUDA_COMPATIBILITY=0 VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
  VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
  VLLM_ARC3_GDN_RECOVERSSM=${RECOVERSSM:-$([ "$TP_SIZE" = 1 ] && echo 1 || echo 0)}  # (TP 1 only)
  VLLM_ARC3_SM120_GEMM=${SM120_GEMM:-1} VLLM_GDN_DECODE_KERNEL=triton
  XDG_CACHE_HOME=$CACHE VLLM_CACHE_ROOT=$CACHE/vllm TRITON_CACHE_DIR=$CACHE/triton
  FLASHINFER_WORKSPACE_BASE=$CACHE/flashinfer TMPDIR=$CACHE/tmp HF_HOME=$CACHE/hf)
# DRAFT_VOCAB_FILE: another draft vocabulary (default their 32k list; cluster/lord_draft_vocab_freq24k.json = ours)
[ "$DRAFT_VOCAB" = 1 ] && [ "$MTP" != 0 ] && envs+=(VLLM_QWEN4_EXP_DRAFT_VOCAB=${DRAFT_VOCAB_FILE:-$RTP/draft_vocab_32k.json})
read -ra extra_env <<< "${EXTRA_ENV:-}"
envs+=("${extra_env[@]}")
quant=(--quantization "${QUANT:-compressed-tensors}")
[ "${QUANT:-}" = auto ] && quant=()
args=(serve "$MP/$SUB" --served-model-name qwen38 --host 127.0.0.1 --port "$PORT"
  --load-format safetensors --dtype bfloat16 --tensor-parallel-size "$TP_SIZE"
  --distributed-executor-backend mp --max-model-len "${MAX_MODEL_LEN:-147072}"
  --max-num-seqs "$SEQS" --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-2048}"
  --async-scheduling --enable-chunked-prefill --max-cudagraph-capture-size "$cap" "${prefix[@]}" "${offload[@]}"
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
  --generation-config vllm --engram-config '{"cpu_offload": true}' --cpu-offload-params embed_tokens
  --mm-processor-kwargs "{\"max_pixels\": ${MAX_PIXELS:-1048576}}" --limit-mm-per-prompt '{"image": 512, "video": 0}'
  --default-chat-template-kwargs "$CHAT_KWARGS"
  "${quant[@]}" "${spec[@]}" --gpu-memory-utilization "${GPU_UTIL:-0.98}"
  --kv-cache-dtype "${KV_DTYPE:-fp8_e4m3}" --attention-config '{"indexer_kv_dtype": "fp8"}'
  --mamba-ssm-cache-dtype bfloat16 --chat-template "$MP/$SUB/chat_template.jinja" --no-enable-log-requests
  ${PROMPT_DETAILS:+--enable-prompt-tokens-details}
  # lazy / prefetch memory-map each shard: on Lustre every 4 KB page fault takes its slow path even when
  # the page is cached (hopper-2 2026-10-03, 4 servers: 72-84 s per shard, 3 MB/s of disk reads each,
  # the loader in folio_wait; a warm page cache did not help) - eager read()s whole shards instead
  --safetensors-load-strategy "${LOAD_STRATEGY:-eager}" --safetensors-prefetch-num-threads "${PREFETCH_THREADS:-16}")
# (profiling) PROFILE_DIR=dir: vLLM's torch profiler, recording only between POST /start_profile and
# /stop_profile (5 warm-up + 60 recorded steps, as build_notebook.py --sweep); read the trace with
# analysis/prof_trace.py
[ -z "${PROFILE_DIR:-}" ] || args+=(--profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$PROFILE_DIR\", \"torch_profiler_with_stack\": false, \"torch_profiler_dump_cuda_time_total\": true, \"warmup_iterations\": 5, \"active_iterations\": 60}")
# (A/B) EXTRA_ARGS: more vllm serve flags, word-split (e.g. "--moe-backend flashinfer_b12x")
[ -z "${EXTRA_ARGS:-}" ] || read -r -a extra <<< "$EXTRA_ARGS"
[ -z "${EXTRA_ARGS:-}" ] || args+=("${extra[@]}")

if [ "$MODE" = apptainer ]; then
  exec apptainer exec --nv --cleanenv \
    --bind "$MODEL:/model:ro,$LORD_RT:/lord_rt,$ACACHE:/cache,$PATCHED:/usr/local/lib/python3.12/dist-packages/vllm" \
    "$SIF" env "${envs[@]}" CUDA_VISIBLE_DEVICES="$GPU" python3 -m vllm.entrypoints.cli.main "${args[@]}"
fi
libs=$CUDA/targets/x86_64-linux/lib:$CUDA/lib64:$SITE/torch/lib
for d in "$SITE"/nvidia/*/lib; do libs=$libs:$d; done
exec env "${envs[@]}" CUDA_VISIBLE_DEVICES="$GPU" PYTHONNOUSERSITE=1 \
  PYTHONPATH="$SITE/nvidia_cutlass_dsl/dsl_packages:$SITE" PATH="$CUDA/bin:$RT/usr/local/bin:$PATH" \
  CUDA_HOME="$CUDA" CUDACXX="$CUDA/bin/nvcc" LD_LIBRARY_PATH="$libs:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}" \
  "${PYTHON:-python3.12}" -s -m vllm.entrypoints.cli.main "${args[@]}"
