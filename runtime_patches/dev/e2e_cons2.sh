#!/usr/bin/env bash
# e2e_cons2.sh: e2e_cons.sh's second card order only (GPU2 the consolidated version, GPU3 today's behaviour). 22
# games, 20 min
J=~/arc3/fi071/jobs
source $J/dc_env.sh
DEV='s/\(RUNTIME_PATCHES=[^ ]*\)/\1,dev-kv-audit,dev-diverge-log/'
B=$(echo "$CFG_C" | sed "$DEV")" VLLM_ARC3_DECODE_CKPT_SETTLE=0"
N=$(echo "$CFG_C" | sed 's/\(RUNTIME_PATCHES=[^ ]*\)/\1,dev-kv-audit,dev-diverge-log,junction-pin/')" ARC_JUNCTION_PIN=1"
MINUTES=20 $J/e2e_ab.sh coN_g2 2 22 "$N" coB_g3 3 22 "$B" > $J/e2e_cons_2.log 2>&1
