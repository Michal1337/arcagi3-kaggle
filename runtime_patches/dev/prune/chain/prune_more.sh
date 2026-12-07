#!/usr/bin/env bash
# prune_more.sh: the pruning iterations after prune_chain.sh's s1-s3 (user 2026-10-30: "we are doing next step if there
# is no falloff"): s4 / s5 / s6 prune 12288 / 15360 / 18432 experts in all (s6 = every layer at the keep-min 128), each
# +3072 from the previous step's evals like prune_chain.sh, as long as the previous step shows no falloff: its mean score
# no more than NOISE (3, the run-to-run spread) below the unpruned baseline b0's mean.
# First, once s3_g0 has freed GPU0: a GPU test of dev-router-stats' capture guard (fixed 10-30 21:20 after s3_g1's first
# start died in CUDA graph capture) - a server whose stats thread dumps every second, so dumps meet every capture; it
# must come up with the guard in its runtime. A failed test stops here (before s4, whose servers run the same patch).
# Status: $PRUNE_OUT/status/prune_chain.status (the same file: the watcher reads it). Cancel: kill this script, then
# jobs/stop.sh for whatever it started.
set -uo pipefail
source ~/arc3/wt_perf/runtime_patches/dev/prune/prune_env.sh
S=$PRUNE_OUT/stats M=$PRUNE_OUT/masks STEP=3072 NOISE=${NOISE:-3}
ST=$PRUNE_OUT/status/prune_chain.status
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

mean() {  # NAME ...: the mean score of these evals
  local n; for n in "$@"; do grep -oE "score [0-9.]+" $PRUNE_OUT/status/eval_$n.status | head -1 | cut -d' ' -f2; done |
    awk '{s += $1; k++} END {printf "%.2f", s / k}'
}

gpus_free() {  # GPU list: until their memory sum is < 2000 MiB
  until [ "$(nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s}')" -lt 2000 ]; do
    sleep 15
  done
}

capture_test() {
  local stats=$PRUNE_OUT/stats/rstats_captest.pt log=$PRUNE_OUT/logs/vllm_captest.log up guard counts
  local f=$PRUNE_OUT/runtime_g0/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/fused_moe/router/fused_topk_router.py
  rm -rf $stats $stats.tmp $stats.snaps
  log "capture-guard test on GPU0: the s3 mask, router stats dumped every second (they meet every graph capture)"
  if ! up=$(PRUNE_MASK=$M/s3_t9216.json PRUNE_STATS=$stats PRUNE_STATS_EVERY=1 start_server captest 0); then
    stop_server 0
    log "FAILED: capture-guard test server did not start ($(grep -E 'Error|error' $log | tail -1 | cut -c1-160)) - chain stopped"
    return 1
  fi
  sleep 20
  guard=$(grep -c "_arc3_capture_guard" $f)
  counts=$(python3 - $log $stats.snaps <<'EOF'
import datetime, os, re, sys
log, snaps = sys.argv[1:3]
ts = sorted(int(f[:-3]) for f in os.listdir(snaps) if f.endswith(".pt")) if os.path.isdir(snaps) else []
win = []
for line in open(log, errors="replace"):
    m = re.search(r"(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) \[\S+\] Graph capturing finished in (\d+) secs", line)
    if m:
        mo, d, H, M, S_, secs = map(int, m.groups())
        end = datetime.datetime(datetime.date.today().year, mo, d, H, M, S_).timestamp()
        win.append((end - secs, end))
inside = sum(1 for t in ts if any(a <= t <= b for a, b in win))
print(len(ts), inside, len(win))
EOF
)
  stop_server 0
  rm -rf $stats.snaps
  read -r n inside phases <<< "$counts"
  log "capture-guard test: up ($up), guard in the runtime: $guard, $n dumps ($inside of them within the $phases capture phases, between graphs)"
  [ "$guard" -ge 1 ] && [ "${n:-0}" -ge 30 ] || { log "FAILED: capture-guard test - no guard or too few dumps - chain stopped"; return 1; }
}

log "prune_more.sh: waiting for s3_g0 (then the capture-guard test on GPU0), then for s3 (prune_chain.sh)"
f=$PRUNE_OUT/status/eval_s3_g0.status
until grep -qE "^(DONE|FAILED)" $f 2>/dev/null; do sleep 60; done
gpus_free 0
capture_test || exit 1
until grep -qE "DONE: s1 / s2 / s3 evaluated|FAILED: .*chain stopped" $ST; do sleep 60; done
grep -qE "DONE: s1 / s2 / s3 evaluated" $ST || { log "prune_more.sh: prune_chain.sh failed - stopped"; exit 1; }

ref=$(mean b0_g0 b0_g1)
prev=$M/s3_t9216.json runs=(s3_g0 s3_g1)
for k in 4 5 6; do
  m=$(mean "${runs[@]}")
  if awk -v m=$m -v r=$ref -v z=$NOISE 'BEGIN {exit !(m < r - z)}'; then
    log "STOP: ${runs[*]} mean $m is more than $NOISE below b0's $ref - the falloff; no step $k"
    exit 0
  fi
  log "no falloff: ${runs[*]} mean $m vs b0 $ref (the stop: below $(awk -v r=$ref -v z=$NOISE 'BEGIN {printf "%.2f", r - z}'))"
  gpus_free 0,1
  total=$((STEP * k)) out=$M/s${k}_t$((STEP * k)).json
  log "step $k: +$STEP from ${runs[*]} on top of $prev (harness $(git -C $PRUNE_HARNESS log -1 --format=%h))"
  py $PRUNE_DIR/tools/masks.py --stats $S/rstats_${runs[0]} $S/rstats_${runs[1]} --total $STEP --prev $prev \
    --out $out --json-report ${out%.json}.rep.json 2>&1 | grep -vE "^\[" >> $ST
  n=$(python3 -c "import json,sys; print(sum(len(v) for v in json.load(open(sys.argv[1])).values()))" $out 2>/dev/null)
  [ "$n" = "$total" ] || { log "FAILED: mask $out has ${n:-no} experts, expected $total - chain stopped"; exit 1; }
  log "step-$k mask $out ($n experts): launching s${k}_g0 / s${k}_g1"
  RECORD_EVERY=10 setsid nohup $PRUNE_DIR/jobs/eval.sh s${k}_g0 0 $out > /dev/null 2>&1 < /dev/null &
  RECORD_EVERY=10 setsid nohup $PRUNE_DIR/jobs/eval.sh s${k}_g1 1 $out > /dev/null 2>&1 < /dev/null &
  prev=$out runs=(s${k}_g0 s${k}_g1)
  sleep 60
  wait_evals "${runs[@]}" || exit 1
done
log "DONE: s6 evaluated (mean $(mean "${runs[@]}")) - every layer at the keep-min 128, no further step"
