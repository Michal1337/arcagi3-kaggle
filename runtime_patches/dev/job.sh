#!/usr/bin/env bash
# job.sh GPU NAME SERVE TASKS [env...]: (re)start a server on GPU (port 18123+GPU; runtime = a fresh cp -al of
# lord_runtime_fi071 as lord_runtime_job$GPU) with SERVE + env, under the exclusive load lock; then run TASKS
# (comma list: replay14, replay25 = replay_bench on the 14 / 25 distinct-context snapshots, shared lock;
# probe = kv_probe on 60 requests) and log to jobs/NAME.status; the server is stopped at the end.
set -uo pipefail
G=$1 NAME=$2 SERVE=$3 TASKS=$4; shift 4; P=$((18123+G)); J=~/arc3/fi071/jobs; ST=$J/$NAME.status; L=~/arc3/fi071/logs/vllm_$NAME.log
echo "start $(date +%T) GPU$G $*" > $ST
kill_port() { for pid in $(pgrep -f "cli.main serve.*--port $P"); do kill -KILL -- -$(ps -o pgid= -p $pid | tr -d ' ') 2>/dev/null; done; }
kill_port; sleep 5
rm -rf ~/arc3/lord_runtime_job$G; cp -al ~/arc3/lord_runtime_fi071 ~/arc3/lord_runtime_job$G
exec 9> $J/.io.lock; flock -x 9; echo "load lock $(date +%T)" >> $ST
setsid nohup $SERVE $G $P LORD_RUNTIME=$HOME/arc3/lord_runtime_job$G "$@" > $L 2>&1 < /dev/null 9>&- &
for i in $(seq 1 90); do curl -sf -m 3 localhost:$P/v1/models >/dev/null && break; grep -q "initialization failed\|Traceback" $L && break; sleep 10; done
flock -u 9
curl -sf -m 3 localhost:$P/v1/models >/dev/null || { echo "FAILED server $(date +%T): $(grep -E 'Error|error' $L | tail -2)" >> $ST; kill_port; exit 1; }
echo "up $(date +%T) $(grep -oE 'GPU KV cache size: [0-9,]+' $L | tail -1)" >> $ST
for t in ${TASKS//,/ }; do
  case $t in
    replay14|replay25)
      n=${t#replay}; out=~/arc3/fi071/logs/replay_${NAME}_$n.out
      flock -s 9; (cd ~/arcagi3 && ~/arc3/rt_env.sh python3.12 scripts/replay_bench.py run --url http://127.0.0.1:$P --snap runs/replay/snap_distinct$n.json --name ${NAME}_$n --rounds 3 > $out 2>&1); flock -u 9
      echo "$t $(date +%T) $(grep -oE '"(decode_tps_mean|decode_tps_sd|step_ms_mean|acceptance[a-z_]*)": [0-9.]+' $out | tr '\n' ' ')" >> $ST ;;
    prefill)
      out=~/arc3/fi071/logs/prefill_$NAME.out
      flock -s 9; (cd ~/arc3/wt_main && uv run --quiet python ~/arc3/fi071/tools/prefill_bench.py http://127.0.0.1:$P 24 4 > $out 2>&1); flock -u 9
      echo "prefill $(date +%T) $(tail -1 $out)" >> $ST ;;
    probe)
      out=~/arc3/fi071/logs/probe_$NAME.jsonl; rm -f $out
      (cd ~/arc3/wt_main && uv run --quiet python scripts/kv_probe.py run --url http://127.0.0.1:$P --requests $HOME/arc3/fi071/probe_req --out $out --max 60 > ~/arc3/fi071/logs/probe_$NAME.out 2>&1)  # quality only: no benchmark lock
      echo "probe $(date +%T) $(wc -l < $out) requests" >> $ST ;;
  esac
done
kill_port
echo "DONE $(date +%T)" >> $ST
