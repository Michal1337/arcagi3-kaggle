#!/usr/bin/env bash
# e2e_diag.sh 1|2: the consolidated single-GPU version (CFG_C + junction-pin) with dev-kv-audit, dev-diverge-log and
# dev-ckpt-trace on two servers, untagged harness (ARC_SESSION_XARGS=0): why next turns resume far back.
# 1: GPUs 0/1 now; 2: GPUs 2/3 after e2e_sess 2. 22 games, 20 min.
J=~/arc3/fi071/jobs
source $J/dc_env.sh
D=$(echo "$CFG_C" | sed 's/\(RUNTIME_PATCHES=[^ ]*\)/\1,dev-kv-audit,dev-diverge-log,junction-pin,dev-ckpt-trace/')" ARC_JUNCTION_PIN=1"
export ARC_SESSION_XARGS=0
if [ "${1:?1 or 2}" = 1 ]; then
  MINUTES=20 $J/e2e_ab.sh dg1_g0 0 22 "$D" dg1_g1 1 22 "$D" > $J/e2e_diag_1.log 2>&1
else
  for i in $(seq 1 240); do grep -qs "^DONE" $J/e2e_seS_g2_seN_g3.status && break; sleep 15; done
  MINUTES=20 $J/e2e_ab.sh dg2_g2 2 22 "$D" dg2_g3 3 22 "$D" > $J/e2e_diag_2.log 2>&1
fi
