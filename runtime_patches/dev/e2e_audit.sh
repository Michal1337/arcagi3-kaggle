#!/usr/bin/env bash
# e2e_audit.sh: e2e_dc5.sh's A/B (A = production int, C = the stop-aware decode-ckpt candidate) with dev-kv-audit
# on both servers - every 30 s each scheduler logs how its KV blocks are assigned. 22 games, 20 min, both card orders
J=~/arc3/fi071/jobs
source $J/dc_env.sh
AUD='s/\(RUNTIME_PATCHES=[^ ]*\)/\1,dev-kv-audit/'
A=$(echo "$CFG_A" | sed "$AUD")
C=$(echo "$CFG_C" | sed "$AUD")
MINUTES=20 $J/e2e_ab.sh auA_g0 0 22 "$A" auC_g1 1 22 "$C" > $J/e2e_audit_1.log 2>&1 &
sleep 30
MINUTES=20 $J/e2e_ab.sh auC_g2 2 22 "$C" auA_g3 3 22 "$A" > $J/e2e_audit_2.log 2>&1 &
wait
