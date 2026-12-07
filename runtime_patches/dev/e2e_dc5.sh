#!/usr/bin/env bash
# e2e_dc5.sh: A (production int + race fix) vs C (decode-ckpt with the stop-aware commit and the superseded-state
# links), 22 games, 20 min, both card orders (A g0 / C g1, C g2 / A g3)
J=~/arc3/fi071/jobs
source $J/dc_env.sh
MINUTES=20 $J/e2e_ab.sh stA_g0 0 22 "$CFG_A" stC_g1 1 22 "$CFG_C" > $J/e2e_dc5_1.log 2>&1 &
sleep 30
MINUTES=20 $J/e2e_ab.sh stC_g2 2 22 "$CFG_C" stA_g3 3 22 "$CFG_A" > $J/e2e_dc5_2.log 2>&1 &
wait
