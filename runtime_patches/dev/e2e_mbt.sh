#!/usr/bin/env bash
# e2e_mbt.sh: MAX_BATCHED_TOKENS 2560 (one 2304-token KV block + 256 decode room) vs 2048 on the adopted int bundle,
# 22 games, 20 min, both card orders (A = 2048 GPU0 / 2560 GPU1, B = 2560 GPU2 / 2048 GPU3). Pauses production Gemma
# (Argo auto-sync off, replicas 0) for the run and always restores it (replicas 1, auto-sync on) on exit.
J=~/arc3/fi071/jobs
ST=$J/e2e_mbt.status
log() { echo "$(date +%T) $*" >> $ST; }
restore() {
  for P in 18123 18124 18125 18126; do for pid in $(pgrep -f "cli.main serve.*--port $P"); do kill -KILL -- -$(ps -o pgid= -p $pid | tr -d " ") 2>/dev/null; done; done
  sleep 10
  kubectl -n vllm-prod scale deploy/vllm --replicas=1 >> $ST 2>&1
  kubectl -n argocd patch application vllm-prod --type merge -p '{"spec":{"syncPolicy":{"automated":{"prune":true,"selfHeal":true}}}}' >> $ST 2>&1
  log "gemma restore requested"
  for i in $(seq 1 90); do
    r=$(curl -s -m 20 http://SERVER_IP:9000/v1/chat/completions -H "Content-Type: application/json" \
      -d '{"model":"gemma-4-31B-it","messages":[{"role":"user","content":"Say OK."}],"max_tokens":10}' 2>/dev/null)
    case "$r" in *choices*) log "gemma answers"; break;; esac
    sleep 10
  done
  log "DONE"
}
echo "start $(date +%T)" > $ST
trap restore EXIT
kubectl -n argocd patch application vllm-prod --type merge -p '{"spec":{"syncPolicy":{"automated":null}}}' >> $ST 2>&1
kubectl -n vllm-prod scale deploy/vllm --replicas=0 >> $ST 2>&1
for i in $(seq 1 60); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l)
  [ "$busy" -eq 0 ] && break
  sleep 5
done
[ "$busy" -eq 0 ] || { log "GPUs not freed, aborting"; exit 1; }
log "gemma paused, GPUs free"
BASE=b12x-shared-workspace,gdn-verify-v2,gdn-copy-free,hc-mix-fused,aux-stream-proj,shared-after-router,arc3-sm120-fp8-gemm,draft-head-fp8,sm12x-moe,router-topk-triton
FULL=$BASE,router-topk-any,kv-copy-chunked,qsa-kv-nvfp4,qsa-kv-int,sm120-gemm-m128,lm-head-subset,expert-prune,mtp-prob-draft-vocab,qsa-shared-topk,gdn-deferred-commit,pruned-router-gemm,sm12x-direct-graph,moe-add-combine,decode-retune,aux-stream-priority
COMMON="RUNTIME_PATCHES=$FULL KV_DTYPE=nvfp4 VLLM_KV_CACHE_LAYOUT=BLHNC VLLM_ARC3_QSA_KV_INT=5,6,1 VLLM_ARC3_QSA_KV_INT_MTP=7,4,1 VLLM_ARC3_LM_HEAD_SUBSET=96000 VLLM_ARC3_LM_HEAD_SUBSET_VOCAB=$HOME/arc3/wt_int/cluster/lord_lm_head_base.json VLLM_ARC3_EXPERT_PRUNE=$HOME/arc3/wt_int/runtime_patches/expert_masks/target_k32.json DRAFT_SAMPLE=probabilistic MTP_INDEX_SHARE=1 VLLM_ARC3_SM12X_MOE=1 EXTRA_ARGS=--moe-backend=flashinfer_b12x MAX_NUM_SEQS=22 VLLM_ARC3_GDN_DEFER=8"
OLD="$COMMON MAX_BATCHED_TOKENS=2048"
NEW="$COMMON MAX_BATCHED_TOKENS=2560"
MINUTES=20 $J/e2e_ab.sh M_2048_g0 0 22 "$OLD" M_2560_g1 1 22 "$NEW" > $J/e2e_mbt_A.log 2>&1 &
sleep 30
MINUTES=20 $J/e2e_ab.sh M_2560_g2 2 22 "$NEW" M_2048_g3 3 22 "$OLD" > $J/e2e_mbt_B.log 2>&1 &
wait
log "e2e finished"
