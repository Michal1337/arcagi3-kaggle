#!/usr/bin/env bash
# jobs/kvcheck.sh NAME GPU MASK SESSIONS [MINUTES]: how many sessions a pruned server holds (user 2026-10-30: "on the
# freed gpus we do a kv check, how many sessions can we fit? with 0 pruned 22 was a bit too much", "i would try 40
# sessions"). The int config pruned with MASK, MAX_NUM_SEQS = SESSIONS (no router stats), and two harness runs of the 25
# public games against it (the games duplicated: e2e_NAME_a / e2e_NAME_b, SESSIONS/2 streams each, the eval's settings:
# share gate, PRUNE_POOL work tokens per game, 110k context, T 0.6, 15 px frames), stopped after MINUTES (60).
# Every 15 s the server's metrics go to $PRUNE_OUT/logs/kv_NAME.tsv (running, waiting, KV usage, preemptions, generated /
# prompt tokens, prefix-cache queries / hits); the status gets a summary per 10 minutes.
# Status: $PRUNE_OUT/status/eval_NAME.status (the eval layout: the chain watcher follows it). Logs: vllm_NAME.log,
# agent_NAME.out (run a), agent_NAME_b.out. Launch detached: setsid nohup $PRUNE_DIR/jobs/kvcheck.sh ... > /dev/null 2>&1 < /dev/null &
set -uo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/prune_env.sh"
NAME=${1:?NAME} G=${2:?GPU} MASK=${3:?MASK} SEQS=${4:?SESSIONS} MIN=${5:-60}
ST=$PRUNE_OUT/status/eval_$NAME.status TSV=$PRUNE_OUT/logs/kv_$NAME.tsv
for x in a b; do [ -e $PRUNE_RUNS/e2e_${NAME}_$x ] && { echo "run dir e2e_${NAME}_$x exists: pick another NAME"; exit 1; }; done
[ -s "$MASK" ] || { echo "mask $MASK not found"; exit 1; }
na=$((SEQS / 2)) nb=$((SEQS - SEQS / 2))
echo "start $(date +%T) GPU$G mask=$MASK sessions=$SEQS (2 harness runs of the 25 games: $na + $nb streams) for $MIN min" > $ST
echo "harness $(git -C $PRUNE_HARNESS log -1 --format=%h) ($PRUNE_HARNESS)" >> $ST
if ! up=$(PRUNE_MASK=$MASK PRUNE_STREAMS=$SEQS start_server $NAME $G); then
  echo "FAILED server $(date +%T): $(grep -E 'Error|error' $PRUNE_OUT/logs/vllm_$NAME.log | tail -2 | cut -c1-200)" >> $ST
  stop_server $G; exit 1
fi
echo "up $(date +%T) $up" >> $ST
port=$(port_of $G) pids=()
for x in a b; do
  n=$na log=$PRUNE_OUT/logs/agent_$NAME.out
  [ $x = b ] && n=$nb log=$PRUNE_OUT/logs/agent_${NAME}_b.out
  # (setsid: each run is its own process group, stopped as a whole with its sandboxes)
  setsid bash -c "cd $PRUNE_HARNESS && exec uv run --quiet python scripts/run_agent.py --llm-url http://127.0.0.1:$port \
    --max-seconds 36000 --vision-scale 15 --context-tokens 110000 --temperature 0.6 --gate share \
    --pool-per-game $PRUNE_POOL --concurrency $n --name e2e_${NAME}_$x" > $log 2>&1 < /dev/null &
  pids+=($!)
done
echo "harness runs e2e_${NAME}_a / e2e_${NAME}_b started $(date +%T) (pgids ${pids[*]})" >> $ST
metric() { awk -v k="$1" 'index($0, k "{") == 1 {s += $2} END {printf "%.0f", s}' <<< "$2"; }
t_end=$(( $(date +%s) + MIN * 60 ))
while [ $(date +%s) -lt $t_end ]; do
  m=$(curl -s -m 5 localhost:$port/metrics)
  if [ -n "$m" ]; then
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" $(date +%s) $(metric vllm:num_requests_running "$m") \
      $(metric vllm:num_requests_waiting "$m") \
      $(awk 'index($0, "vllm:kv_cache_usage_perc{") == 1 {print $2}' <<< "$m") $(metric vllm:num_preemptions_total "$m") \
      $(metric vllm:generation_tokens_total "$m") $(metric vllm:prompt_tokens_total "$m") \
      $(metric vllm:prefix_cache_queries_total "$m") $(metric vllm:prefix_cache_hits_total "$m") >> $TSV
  fi
  alive=0; for p in ${pids[@]}; do kill -0 $p 2>/dev/null && alive=1; done
  [ $alive = 1 ] || { echo "both harness runs ended early $(date +%T)" >> $ST; break; }
  sleep 15
done
for p in ${pids[@]}; do kill -TERM -- -$p 2>/dev/null; done
sleep 10
for p in ${pids[@]}; do kill -KILL -- -$p 2>/dev/null; done
echo "agent exit (stopped after $MIN min) $(date +%T): $(cd $PRUNE_RUNS && cat e2e_${NAME}_a/*.jsonl e2e_${NAME}_b/*.jsonl 2>/dev/null | grep -c '"type": "end"') games ended" >> $ST
echo "preemptions: $(curl -s -m 3 localhost:$port/metrics | grep -E '^vllm:num_preemptions_total' | awk '{s+=$2} END {print s+0}')" >> $ST
stop_server $G
python3 - $TSV $SEQS >> $ST <<'EOF'
import sys
tsv, seqs = sys.argv[1], int(sys.argv[2])
rows = [list(map(float, l.split("\t"))) for l in open(tsv) if l.count("\t") == 8]
if len(rows) < 2:
    print("kv summary: too few samples"); sys.exit()
t0 = rows[0][0]
def summ(rs, label):
    if len(rs) < 2:
        return
    dt = rs[-1][0] - rs[0][0]
    run = sum(r[1] for r in rs) / len(rs)
    kv = [r[3] for r in rs]
    gen = (rs[-1][5] - rs[0][5]) / dt if dt else 0
    pq, ph = rs[-1][7] - rs[0][7], rs[-1][8] - rs[0][8]
    print(f"kv {label}: running {run:.1f} (at {seqs}: {100 * sum(r[1] >= seqs for r in rs) / len(rs):.0f}%), "
          f"waiting {sum(r[2] for r in rs) / len(rs):.1f}, KV mean {100 * sum(kv) / len(kv):.1f}% max {100 * max(kv):.1f}% "
          f">= 95%: {100 * sum(k >= 0.95 for k in kv) / len(kv):.0f}%, preemptions +{rs[-1][4] - rs[0][4]:.0f}, "
          f"gen {gen:.0f} tok/s ({gen / run if run else 0:.1f} per running), prefix hits {100 * ph / pq if pq else 0:.1f}%")
for b in range(0, int((rows[-1][0] - t0) // 600) + 1):
    summ([r for r in rows if b * 600 <= r[0] - t0 <= (b + 1) * 600], f"{b * 10:>2}-{b * 10 + 10} min")
summ(rows, "all")
EOF
echo "DONE $(date +%T)" >> $ST
