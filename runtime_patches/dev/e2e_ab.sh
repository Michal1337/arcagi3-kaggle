#!/usr/bin/env bash
# e2e_ab.sh NAME_A GPU_A GAMES_A "ENV_A" NAME_B GPU_B GAMES_B "ENV_B": two servers (serve_int.sh, wt_int's patches), then
# run_agent ($HARNESS, default wt_main: priority gate, 110k context) with GAMES concurrent games on each for MINUTES;
# server-log stats (gen tok/s, running, KV, prefix hits) of the window -> jobs/e2e_<NAME_A>_<NAME_B>.status
set -uo pipefail
NA=$1 GA=$2 CA=$3 EA=$4 NB=$5 GB=$6 CB=$7 EB=$8; MINUTES=${MINUTES:-20}
J=~/arc3/fi071/jobs; W=${HARNESS:-$HOME/arc3/wt_main}; LOGS=~/arc3/fi071/logs; ST=$J/e2e_${NA}_${NB}.status
echo "start $(date +%T): $NA GPU$GA x$CA [$EA] | $NB GPU$GB x$CB [$EB]" > $ST
exec 9> $J/.io.lock
start_server() {  # GPU NAME ENV
  local g=$1 name=$2 p=$((18123 + $1)); read -ra env <<< "$3"
  for pid in $(pgrep -f "cli.main serve.*--port $p"); do kill -KILL -- -$(ps -o pgid= -p $pid | tr -d ' ') 2>/dev/null; done
  sleep 3
  rm -rf ~/arc3/lord_runtime_job$g; cp -al ~/arc3/lord_runtime_fi071 ~/arc3/lord_runtime_job$g
  flock -x 9
  setsid nohup ~/arc3/serve_int.sh $g $p LORD_RUNTIME=$HOME/arc3/lord_runtime_job$g "${env[@]}" > $LOGS/vllm_$name.log 2>&1 < /dev/null 9>&- &
  for i in $(seq 1 90); do curl -sf -m 3 localhost:$p/v1/models >/dev/null && break; grep -q "initialization failed" $LOGS/vllm_$name.log && break; sleep 10; done
  flock -u 9
  curl -sf -m 3 localhost:$p/v1/models >/dev/null || { echo "FAILED server $name" >> $ST; exit 1; }
  echo "up $name $(date +%T) $(grep -oE 'GPU KV cache size: [0-9,]+' $LOGS/vllm_$name.log | tail -1)" >> $ST
}
start_server $GA $NA "$EA"
start_server $GB $NB "$EB"
# AGENT_ARGS: more run_agent flags (a harness from before 2026-10-29, e.g. v43 33fd173 as shipped: --no-strip-reasoning
# --no-harness-memory --trim-notes --objects; main's run_agent has no such switches)
COMMON=(--max-seconds 36000 --vision-scale 15 --context-tokens 110000 --temperature 0.6 --gate priority
        --pool-per-game 290000 --max-work-tokens 290000 ${AGENT_ARGS:-})
cd $W
# (A/B) AGENT_CPUSET: run the harness (and its sandboxes) on these CPUs; AGENT_THREADS: OpenMP / BLAS threads per
# harness or sandbox process (numpy / scipy default to one per hardware thread); CPUMON=1: jobs/cpumon.sh log
AGENT_PREFIX=(env OMP_NUM_THREADS=${AGENT_THREADS:-} OPENBLAS_NUM_THREADS=${AGENT_THREADS:-} MKL_NUM_THREADS=${AGENT_THREADS:-})
[ -n "${AGENT_THREADS:-}" ] || AGENT_PREFIX=()
[ -z "${AGENT_CPUSET:-}" ] || AGENT_PREFIX+=(taskset -c "$AGENT_CPUSET")
T0=$(date +%s)
[ -z "${CPUMON:-}" ] || setsid nohup $J/cpumon.sh $LOGS/cpumon_${NA}_${NB}.log $((MINUTES * 60)) > /dev/null 2>&1 < /dev/null &
setsid nohup "${AGENT_PREFIX[@]}" uv run --quiet python scripts/run_agent.py --llm-url http://127.0.0.1:$((18123 + GA)) "${COMMON[@]}" --concurrency $CA \
  --name e2e_$NA > $LOGS/agent_e2e_$NA.out 2>&1 < /dev/null &
setsid nohup "${AGENT_PREFIX[@]}" uv run --quiet python scripts/run_agent.py --llm-url http://127.0.0.1:$((18123 + GB)) "${COMMON[@]}" --concurrency $CB \
  --name e2e_$NB > $LOGS/agent_e2e_$NB.out 2>&1 < /dev/null &
echo "agents started $(date +%T)" >> $ST
sleep $((MINUTES * 60))
for n in $NA $NB; do for p in $(pgrep -f "run_agent.py.*--name e2e_$n\$"); do kill $p; done; done; sleep 5
for name in $NA $NB; do
  python3 ~/arc3/fi071/tools/window_stats.py $LOGS/vllm_$name.log $T0 $((T0 + MINUTES * 60)) >> $ST
  echo "   preemptions: $(grep -c -i "preempt" $LOGS/vllm_$name.log)" >> $ST
done
echo "DONE $(date +%T)" >> $ST
