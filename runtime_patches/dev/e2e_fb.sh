#!/usr/bin/env bash
# e2e_fb.sh: config C as served (the prompt-tail fallback released early in the decode, RELEASE_TAIL=1) vs C holding
# it to the end of the decode (VLLM_ARC3_DECODE_CKPT_RELEASE_TAIL=0), both with dev-kv-audit (block assignment,
# evictions), dev-hit-log (per-group cache hits) and dev-diverge-log (why a next turn does not resume at the reply
# end: the token split). 22 games, 20 min, both card orders
J=~/arc3/fi071/jobs
source $J/dc_env.sh
DEV='s/\(RUNTIME_PATCHES=[^ ]*\)/\1,dev-kv-audit,dev-hit-log,dev-diverge-log/'
C=$(echo "$CFG_C" | sed "$DEV")
H="$C VLLM_ARC3_DECODE_CKPT_RELEASE_TAIL=0"
MINUTES=20 $J/e2e_ab.sh fbC_g0 0 22 "$C" fbH_g1 1 22 "$H" > $J/e2e_fb_1.log 2>&1 &
sleep 30
MINUTES=20 $J/e2e_ab.sh fbH_g2 2 22 "$H" fbC_g3 3 22 "$C" > $J/e2e_fb_2.log 2>&1 &
wait
