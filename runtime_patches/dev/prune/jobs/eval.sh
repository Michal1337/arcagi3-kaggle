#!/usr/bin/env bash
# jobs/eval.sh NAME GPU [MASK]: one full eval run with router statistics - the int config with the Kaggle limits
# (prune_env.sh), unpruned or pruned with MASK, dev-router-stats on; the harness ($PRUNE_HARNESS/scripts/run_agent.py) plays all 25
# public games with the share gate (PRUNE_STREAMS streams, PRUNE_POOL work tokens per game, 110k context, T 0.6, 15 px
# frames) until the pool is spent (~2-2.5 h). RECORD_EVERY=N: every N-th chat request is recorded (record proxy) to
# $PRUNE_OUT/req/NAME (for replay_games.py / kl_probe.py).
# Writes: $PRUNE_OUT/status/eval_NAME.status (progress + the final score), $PRUNE_OUT/stats/rstats_NAME.pt (+ .start.pt,
# .snaps/), $PRUNE_OUT/logs/{vllm,agent,proxy}_NAME.*, the run dir $PRUNE_RUNS/e2e_NAME (traces, summary.json).
# Launch detached:  setsid nohup $PRUNE_DIR/jobs/eval.sh NAME GPU [MASK] > /dev/null 2>&1 < /dev/null &
# Stop:             $PRUNE_DIR/jobs/stop.sh NAME GPU
set -uo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/prune_env.sh"
NAME=${1:?NAME} G=${2:?GPU} MASK=${3:-}
ST=$PRUNE_OUT/status/eval_$NAME.status STATS=$PRUNE_OUT/stats/rstats_$NAME.pt
[ -e $PRUNE_RUNS/e2e_$NAME ] && { echo "run dir e2e_$NAME exists: pick another NAME"; exit 1; }
[ -z "$MASK" ] || [ -s "$MASK" ] || { echo "mask $MASK not found"; exit 1; }
rm -rf $STATS $STATS.tmp $STATS.snaps ${STATS%.pt}.start.pt
echo "start $(date +%T) GPU$G mask=${MASK:-none} streams=$PRUNE_STREAMS pool=$PRUNE_POOL record=${RECORD_EVERY:-off}" > $ST
echo "harness $(git -C $PRUNE_HARNESS log -1 --format=%h) ($PRUNE_HARNESS)" >> $ST
if ! up=$(PRUNE_MASK=$MASK PRUNE_STATS=$STATS start_server $NAME $G); then
  echo "FAILED server $(date +%T): $(grep -E 'Error|error' $PRUNE_OUT/logs/vllm_$NAME.log | tail -2 | cut -c1-200)" >> $ST
  stop_server $G; exit 1
fi
t_up=$(date +%s)
echo "up $(date +%T) $up" >> $ST
# the start snapshot: the first stats dump written after the server is up (startup runs + < 60 s of traffic)
for i in $(seq 1 150); do [ -e $STATS ] && [ $(stat -c %Y $STATS) -ge $t_up ] && break; sleep 2; done
[ -e $STATS ] && cp $STATS ${STATS%.pt}.start.pt && echo "start snapshot $(date +%T)" >> $ST
url=http://127.0.0.1:$(port_of $G)
if [ -n "${RECORD_EVERY:-}" ]; then
  if u=$(start_proxy $NAME $G $RECORD_EVERY); then url=$u; echo "recording every ${RECORD_EVERY}th request" >> $ST
  else echo "record proxy FAILED: the agents go to the server directly (see logs/proxy_$NAME.log)" >> $ST; fi
fi
(cd $PRUNE_HARNESS && uv run --quiet python scripts/run_agent.py --llm-url $url --max-seconds 36000 --vision-scale 15 \
   --context-tokens 110000 --temperature 0.6 --gate share --pool-per-game $PRUNE_POOL --concurrency $PRUNE_STREAMS \
   --name e2e_$NAME > $PRUNE_OUT/logs/agent_$NAME.out 2>&1 < /dev/null)
echo "agent exit $? $(date +%T): $(grep -E '^score ' $PRUNE_OUT/logs/agent_$NAME.out | tail -1 | cut -c1-160)" >> $ST
echo "preemptions: $(curl -s -m 3 localhost:$(port_of $G)/metrics | grep -E '^vllm:num_preemptions_total' | awk '{s+=$2} END {print s+0}')" >> $ST
stop_proxy $G
[ -n "${RECORD_EVERY:-}" ] && echo "recorded $(ls $PRUNE_OUT/req/$NAME 2>/dev/null | wc -l) requests" >> $ST
stop_server $G
(cd $PRUNE_REPO && ARC3_REPO=$PRUNE_REPO python3 $PRUNE_DIR/tools/eval_progress.py $NAME) >> $ST 2>&1
echo "DONE $(date +%T)" >> $ST
