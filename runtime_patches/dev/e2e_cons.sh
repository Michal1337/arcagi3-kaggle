#!/usr/bin/env bash
# e2e_cons.sh: the consolidated single-GPU reply reuse (decode-ckpt with SETTLE on by default + the 2026-10-29 review
# fixes + arcagi's junction pin with the chain hold) vs today's served behaviour (the same code with
# VLLM_ARC3_DECODE_CKPT_SETTLE=0, no pin), both with dev-kv-audit and dev-diverge-log. 22 games, 20 min, both card
# orders
J=~/arc3/fi071/jobs
source $J/dc_env.sh
DEV='s/\(RUNTIME_PATCHES=[^ ]*\)/\1,dev-kv-audit,dev-diverge-log/'
B=$(echo "$CFG_C" | sed "$DEV")" VLLM_ARC3_DECODE_CKPT_SETTLE=0"
N=$(echo "$CFG_C" | sed 's/\(RUNTIME_PATCHES=[^ ]*\)/\1,dev-kv-audit,dev-diverge-log,junction-pin/')" ARC_JUNCTION_PIN=1"
MINUTES=20 $J/e2e_ab.sh coB_g0 0 22 "$B" coN_g1 1 22 "$N" > $J/e2e_cons_1.log 2>&1 &
sleep 30
MINUTES=20 $J/e2e_ab.sh coN_g2 2 22 "$N" coB_g3 3 22 "$B" > $J/e2e_cons_2.log 2>&1 &
wait
