#!/usr/bin/env bash
# jobs/stop.sh NAME GPU: stop an eval.sh / game_stats.sh / kl_sweep.sh job - the job, its agents, its record proxy and
# its server (the port of GPU); other jobs keep running; the data written so far stays.
# (Process patterns are built from variables: a pattern spelled out on an ssh command line matches that ssh command too.)
source "$(cd "$(dirname "$0")/.." && pwd)/prune_env.sh"
NAME=${1:?NAME} G=${2:?GPU}
j="jobs/"
for pid in $(pgrep -f "${j}[a-z_]*\.sh $NAME( |$)"); do kill -TERM -- -$(ps -o pgid= -p $pid | tr -d ' ') 2>/dev/null; done
for pid in $(pgrep -f "run_agent.py.*--name e2e_$NAME\$"); do kill $pid; done
sleep 3
stop_proxy $G
stop_server $G
sleep 3
for f in $PRUNE_OUT/status/*_$NAME.status; do [ -e "$f" ] && echo "cancelled $(date +%T)" >> "$f"; done
echo "left: jobs $(pgrep -fc "${j}[a-z_]*\.sh $NAME( |$)"), agents $(pgrep -fc "run_agent.py.*--name e2e_$NAME\$"), server on GPU$G $(pgrep -fc "cli.main serve.*--port $(port_of $G)")"
