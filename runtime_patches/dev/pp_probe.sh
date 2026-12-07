#!/usr/bin/env bash
# pp_probe.sh VERSION: start the PP server (pp_serve.sh VERSION, GPUs 2,3, port 18125), then probe_dist.py (reply-end
# hits) and probe_dc_uniq.py 36 (turn-2 TV vs a full recompute) -> jobs/pp_probe_VERSION.log; the server stays up
J=~/arc3/fi071/jobs; LOGS=~/arc3/fi071/logs; V=${1:?v1 or v2}; OUT=$J/pp_probe_$V.log
echo "start $(date +%T)" > $OUT
setsid nohup $J/pp_serve.sh $V 18125 > $LOGS/vllm_pp_$V.log 2>&1 < /dev/null &
for i in $(seq 1 120); do curl -sf -m 3 localhost:18125/v1/models >/dev/null && break; grep -qE "initialization failed|Traceback" $LOGS/vllm_pp_$V.log && break; sleep 10; done
curl -sf -m 3 localhost:18125/v1/models >/dev/null || { echo "FAILED server"; tail -30 $LOGS/vllm_pp_$V.log; } >> $OUT
curl -sf -m 3 localhost:18125/v1/models >/dev/null || exit 1
echo "up $(date +%T) $(grep -oE "GPU KV cache size: [0-9,]+" $LOGS/vllm_pp_$V.log | tail -1)" >> $OUT
echo "== probe_dist" >> $OUT; python3 ~/arc3/fi071/tools/probe_dist.py 18125 >> $OUT 2>&1
echo "== probe_dc_uniq 36" >> $OUT; python3 ~/arc3/fi071/tools/probe_dc_uniq.py 18125 36 2>&1 | tail -1 >> $OUT
grep -E "ARC decode tail|ARC junction pin|Traceback|ERROR" $LOGS/vllm_pp_$V.log | cut -c1-200 | head -8 >> $OUT
echo "DONE $(date +%T)" >> $OUT
