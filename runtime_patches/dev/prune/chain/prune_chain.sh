#!/usr/bin/env bash
# prune_chain.sh: the pruning iterations on GPUs 0/1 (user 2026-10-30: "after this is done, then do the prunning and do
# K=64, then K=128, then K=192"; Gemma at TP 2 on GPU2/GPU3): steps s1 / s2 / s3 prune 3072 / 6144 / 9216 experts in all
# (the KV of 64 / 128 / 192 per layer), each +3072 chosen from the previous step's eval - s1 from the unpruned baseline
# b0_g0 / b0_g1 - by router mass, allocated per layer in blocks of 32, no guard (masks.py's defaults). Each step: wait for
# the previous evals (a failed one stops the chain), then for GPUs 0/1 to be free; build the mask; run its two evals (sN_g0
# on GPU0, sN_g1 on GPU1: extended stats, every 10th request recorded, harness $PRUNE_HARNESS).
# Status: $PRUNE_OUT/status/prune_chain.status. Cancel: kill this script, then jobs/stop.sh for whatever it started.
set -uo pipefail
source ~/arc3/wt_perf/runtime_patches/dev/prune/prune_env.sh
S=$PRUNE_OUT/stats M=$PRUNE_OUT/masks STEP=3072
ST=$PRUNE_OUT/status/prune_chain.status
mkdir -p $M $PRUNE_OUT/status
log() { echo "$(date +%T) $*" >> $ST; }

# wait_evals NAME ...: until each eval has ended; 1 (and a FAILED line) if one failed or ended without a score
wait_evals() {
  local n f
  for n in "$@"; do
    f=$PRUNE_OUT/status/eval_$n.status
    until grep -qE "^(DONE|FAILED)" $f 2>/dev/null; do sleep 60; done
    log "$n: $(grep -E '^up ' $f | cut -c1-80) | $(grep -E '^agent exit' $f | cut -c1-160)"
    grep -q "^FAILED" $f && { log "FAILED: $n failed - chain stopped"; return 1; }
    grep -qE "^agent exit 0 .*score " $f || { log "FAILED: $n ended without a score - chain stopped"; return 1; }
  done
}

prev="" runs=(b0_g0 b0_g1)
log "waiting for ${runs[*]}"
for k in 1 2 3; do
  wait_evals "${runs[@]}" || exit 1
  until [ "$(nvidia-smi -i 0,1 --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s}')" -lt 2000 ]; do
    sleep 15
  done
  total=$((STEP * k)) out=$M/s${k}_t$((STEP * k)).json
  log "step $k: +$STEP from ${runs[*]}${prev:+ on top of $prev} (harness $(git -C $PRUNE_HARNESS log -1 --format=%h))"
  py $PRUNE_DIR/tools/masks.py --stats $S/rstats_${runs[0]} $S/rstats_${runs[1]} --total $STEP ${prev:+--prev $prev} \
    --out $out --json-report ${out%.json}.rep.json 2>&1 | grep -vE "^\[" >> $ST
  n=$(python3 -c "import json,sys; print(sum(len(v) for v in json.load(open(sys.argv[1])).values()))" $out 2>/dev/null)
  [ "$n" = "$total" ] || { log "FAILED: mask $out has ${n:-no} experts, expected $total - chain stopped"; exit 1; }
  log "step-$k mask $out ($n experts): launching s${k}_g0 / s${k}_g1"
  RECORD_EVERY=10 setsid nohup $PRUNE_DIR/jobs/eval.sh s${k}_g0 0 $out > /dev/null 2>&1 < /dev/null &
  RECORD_EVERY=10 setsid nohup $PRUNE_DIR/jobs/eval.sh s${k}_g1 1 $out > /dev/null 2>&1 < /dev/null &
  prev=$out runs=(s${k}_g0 s${k}_g1)
  sleep 60
done
wait_evals "${runs[@]}" || exit 1
log "DONE: s1 / s2 / s3 evaluated"
