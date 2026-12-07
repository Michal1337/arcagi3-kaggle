#!/usr/bin/env bash
# e2e_cons1.sh: e2e_cons.sh's first card order only (GPU0 today's behaviour, GPU1 the consolidated version), while
# GPUs 2-3 run the pipeline-parallel tests. 22 games, 20 min
J=~/arc3/fi071/jobs
source $J/dc_env.sh
DEV='s/\(RUNTIME_PATCHES=[^ ]*\)/\1,dev-kv-audit,dev-diverge-log/'
B=$(echo "$CFG_C" | sed "$DEV")" VLLM_ARC3_DECODE_CKPT_SETTLE=0"
N=$(echo "$CFG_C" | sed 's/\(RUNTIME_PATCHES=[^ ]*\)/\1,dev-kv-audit,dev-diverge-log,junction-pin/')" ARC_JUNCTION_PIN=1"
MINUTES=20 $J/e2e_ab.sh coB_g0 0 22 "$B" coN_g1 1 22 "$N" > $J/e2e_cons_1.log 2>&1
