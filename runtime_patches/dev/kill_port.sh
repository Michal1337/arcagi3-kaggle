#!/usr/bin/env bash
# kill_port.sh PORT: stop the vLLM server (its whole process group) listening on PORT
P=${1:?port}
for pid in $(pgrep -f "cli.main serve.*--port $P"); do kill -KILL -- -$(ps -o pgid= -p $pid | tr -d " ") 2>/dev/null; done
sleep 6
echo "servers on $P: $(pgrep -fc "cli.main serve.*--port $P")"
