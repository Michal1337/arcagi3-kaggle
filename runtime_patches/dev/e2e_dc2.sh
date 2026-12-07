#!/usr/bin/env bash
# e2e_dc2.sh: A (production int + race fix) vs C (+ decode-ckpt, gdn-verify-mma, mrope-headroom, pr-62841, pr-62596-fallback,
# pr-59528, disable_eagle_block_drop, shared-prefix checkpoint), 22 games, 20 min, both card orders (A g0 / C g1, C g2 / A g3)
J=~/arc3/fi071/jobs
source $J/dc_env.sh
MINUTES=20 $J/e2e_ab.sh dcA_g0 0 22 "$CFG_A" dcC_g1 1 22 "$CFG_C" > $J/e2e_dc2_1.log 2>&1 &
sleep 30
MINUTES=20 $J/e2e_ab.sh dcC_g2 2 22 "$CFG_C" dcA_g3 3 22 "$CFG_A" > $J/e2e_dc2_2.log 2>&1 &
wait
echo "e2e_dc2 finished $(date +%T)" >> $J/e2e_dc2.status
