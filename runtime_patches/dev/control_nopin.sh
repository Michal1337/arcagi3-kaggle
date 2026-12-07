#!/usr/bin/env bash
# control_nopin.sh: the consolidated single-GPU config WITHOUT the junction pin (ARC_JUNCTION_PIN=0) on GPU1, then the
# unique-salt probe (36 games) -> jobs/control_nopin.log: is smoke_new's cache-vs-recompute TV gap the pin's?
J=~/arc3/fi071/jobs; LOGS=~/arc3/fi071/logs; OUT=$J/control_nopin.log
source $J/dc_env.sh
N=$(echo "$CFG_C" | sed 's/\(RUNTIME_PATCHES=[^ ]*\)/\1,dev-diverge-log,junction-pin/')" ARC_JUNCTION_PIN=0"
echo "start $(date +%T)" > $OUT
rm -rf ~/arc3/lord_runtime_job1; cp -al ~/arc3/lord_runtime_fi071 ~/arc3/lord_runtime_job1
read -ra env <<< "$N"
setsid nohup ~/arc3/serve_int.sh 1 18124 LORD_RUNTIME=$HOME/arc3/lord_runtime_job1 "${env[@]}" > $LOGS/vllm_control_nopin.log 2>&1 < /dev/null &
for i in $(seq 1 90); do curl -sf -m 3 localhost:18124/v1/models >/dev/null && break; grep -q "initialization failed" $LOGS/vllm_control_nopin.log && break; sleep 10; done
curl -sf -m 3 localhost:18124/v1/models >/dev/null || { echo "FAILED server" >> $OUT; exit 1; }
echo "up $(date +%T)" >> $OUT
python3 ~/arc3/fi071/tools/probe_dc_uniq.py 18124 36 2>&1 | tail -1 >> $OUT
echo "== again on the pinned server (GPU0), 36 games" >> $OUT
python3 ~/arc3/fi071/tools/probe_dc_uniq.py 18123 36 2>&1 | tail -1 >> $OUT
echo "DONE $(date +%T)" >> $OUT
