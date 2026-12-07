#!/usr/bin/env bash
# pp_ab.sh: the pipeline-parallel test of both decode-tail versions on GPUs 2,3 (TP 1 x PP 2), one after the other:
# v2 (consolidated) then v1 (submission-v26), each: pp_probe.sh (probe_dist reply-end hits, probe_dc_uniq turn-2 TV vs
# a full recompute, 36 games) + probe_pin.py (the junction pin's first-token TV) -> jobs/pp_ab.log
J=~/arc3/fi071/jobs; OUT=$J/pp_ab.log
echo "start $(date +%T)" > $OUT
for V in v2 v1; do
  $J/kill_port.sh 18125 >> $OUT
  $J/pp_probe.sh $V
  echo "===== $V" >> $OUT
  grep -vE "^start" $J/pp_probe_$V.log | grep -E "up |HIT|tail|other|mean TV|ARC decode tail|Traceback|FAILED" >> $OUT
  echo "== probe_pin" >> $OUT
  python3 ~/arc3/fi071/tools/probe_pin.py 18125 36 2>&1 | tail -1 >> $OUT
done
$J/kill_port.sh 18125 >> $OUT
echo "DONE $(date +%T)" >> $OUT
