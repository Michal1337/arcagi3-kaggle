#!/usr/bin/env bash
# profile_under_load.sh PORT GPU NAME [AT_S]: the bench workload (14 games) against a server started
# with PROFILE_DIR, a torch profile of 60 decode steps at AT_S seconds (default 360: past the games\x27
# first turns), then the stats. The trace lands in the server\x27s PROFILE_DIR; read it with
#   uv run python analysis/prof_trace.py <PROFILE_DIR>/*.pt.trace.json.gz
set -euo pipefail
PORT=$1 GPU=$2 NAME=$3 AT=${4:-360}
cd "$(dirname "$0")/.."
LOG=runs/logs/vllm_g$GPU.log
uv run python scripts/bench_harness.py --llm-url "http://127.0.0.1:$PORT" --server-log "$LOG" \
  --gpu "$GPU" --minutes 9 --name "$NAME" &
bench=$!
sleep "$AT"
curl -sf -X POST "http://127.0.0.1:$PORT/start_profile" > /dev/null && echo "profile: started"
sleep 30
curl -sf -m 1200 -X POST "http://127.0.0.1:$PORT/stop_profile" > /dev/null && echo "profile: stopped"
wait "$bench"
