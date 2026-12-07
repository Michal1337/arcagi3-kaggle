#!/usr/bin/env bash
# e2e_sess.sh ORDER (1 | 2): the consolidated single-GPU version (N: CFG_C + junction-pin) vs N + session-retention
# (S). Both harnesses tag their calls (ARC_SESSION_XARGS=1; N's server ignores the tags, both get the release calls).
# 22 games, 20 min. Order 1: N GPU0 / S GPU1 (after e2e_final 1); order 2: S GPU2 / N GPU3 (after e2e_final 2)
J=~/arc3/fi071/jobs
source $J/dc_env.sh
N=$(echo "$CFG_C" | sed 's/\(RUNTIME_PATCHES=[^ ]*\)/\1,junction-pin/')" ARC_JUNCTION_PIN=1"
S=$(echo "$N" | sed 's/\(RUNTIME_PATCHES=[^ ]*\)/\1,session-retention/')
export ARC_SESSION_XARGS=1
if [ "${1:?1 or 2}" = 1 ]; then
  for i in $(seq 1 240); do grep -qs "^DONE" $J/e2e_fiA_g0_fiN_g1.status && break; sleep 15; done
  MINUTES=20 $J/e2e_ab.sh seN_g0 0 22 "$N" seS_g1 1 22 "$S" > $J/e2e_sess_1.log 2>&1
else
  for i in $(seq 1 240); do grep -qs "^DONE" $J/e2e_fiN_g2_fiA_g3.status && break; sleep 15; done
  MINUTES=20 $J/e2e_ab.sh seS_g2 2 22 "$S" seN_g3 3 22 "$N" > $J/e2e_sess_2.log 2>&1
fi
