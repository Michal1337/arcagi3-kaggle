#!/usr/bin/env bash
# e2e_settle.sh: config C as served (a copied reply checkpoint demoted at the copy) vs C with
# VLLM_ARC3_DECODE_CKPT_SETTLE=1 (demoted only once the copying turn holds a newer resume point), both with
# dev-kv-audit and dev-diverge-log. 22 games, 20 min, both card orders
J=~/arc3/fi071/jobs
source $J/dc_env.sh
DEV='s/\(RUNTIME_PATCHES=[^ ]*\)/\1,dev-kv-audit,dev-diverge-log/'
C=$(echo "$CFG_C" | sed "$DEV")
S="$C VLLM_ARC3_DECODE_CKPT_SETTLE=1"
MINUTES=20 $J/e2e_ab.sh seC_g0 0 22 "$C" seS_g1 1 22 "$S" > $J/e2e_settle_1.log 2>&1 &
sleep 30
MINUTES=20 $J/e2e_ab.sh seS_g2 2 22 "$S" seC_g3 3 22 "$C" > $J/e2e_settle_2.log 2>&1 &
wait
