#!/usr/bin/env bash
# smoke_new.sh: the consolidated single-GPU version (C + SETTLE default + the review fixes + junction-pin, with
# dev-diverge-log) on GPU0 -> probe_dc.py (turn-2 TV cache vs recompute) and probe_dist.py (reply-end hits), and the
# GPU kernel tests (stop clamp, decode-checkpoint kernels) on GPU1 meanwhile. Output: jobs/smoke_new.log
J=~/arc3/fi071/jobs; LOGS=~/arc3/fi071/logs; OUT=$J/smoke_new.log
source $J/dc_env.sh
N=$(echo "$CFG_C" | sed 's/\(RUNTIME_PATCHES=[^ ]*\)/\1,dev-diverge-log,junction-pin/')" ARC_JUNCTION_PIN=1"
echo "start $(date +%T)" > $OUT
(cd /tmp && for t in test_stop_clamp.py test_decode_ckpt_kernels.py; do
   echo "== $t (GPU1): $(RT=$HOME/arc3/lord_runtime_audit GPU=1 ~/arc3/rt_env_job.sh python3 ~/arc3/fi071/tools/$t 2>&1 | grep -E "PASS|FAIL" | tail -2 | tr "\n" " ")"
 done) >> $OUT 2>&1 &
rm -rf ~/arc3/lord_runtime_job0; cp -al ~/arc3/lord_runtime_fi071 ~/arc3/lord_runtime_job0
read -ra env <<< "$N"
setsid nohup ~/arc3/serve_int.sh 0 18123 LORD_RUNTIME=$HOME/arc3/lord_runtime_job0 "${env[@]}" > $LOGS/vllm_smoke_new.log 2>&1 < /dev/null &
for i in $(seq 1 90); do curl -sf -m 3 localhost:18123/v1/models >/dev/null && break; grep -q "initialization failed" $LOGS/vllm_smoke_new.log && break; sleep 10; done
curl -sf -m 3 localhost:18123/v1/models >/dev/null || { echo "FAILED server" >> $OUT; exit 1; }
echo "up $(date +%T) $(grep -oE "GPU KV cache size: [0-9,]+" $LOGS/vllm_smoke_new.log | tail -1); patches: $(grep -oE "(junction-pin|decode-ckpt|dev-diverge-log): applied" $LOGS/vllm_smoke_new.log | tr "\n" " ")" >> $OUT
echo "== probe_dc" >> $OUT; python3 ~/arc3/fi071/tools/probe_dc.py 18123 >> $OUT 2>&1
echo "== probe_dist" >> $OUT; python3 ~/arc3/fi071/tools/probe_dist.py 18123 >> $OUT 2>&1
wait
echo "== server log: pins / diverge / errors" >> $OUT
grep -E "ARC junction pin|ARC3DIV|Traceback|ERROR" $LOGS/vllm_smoke_new.log | cut -c1-220 | head -20 >> $OUT
echo "DONE $(date +%T)" >> $OUT
