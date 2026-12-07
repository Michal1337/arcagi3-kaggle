#!/usr/bin/env bash
# h43_fit2.sh: the v43 harness as shipped on Kaggle (--no-strip-reasoning --no-harness-memory: build_notebook sets
# STRIP_REASONING / HARNESS_MEMORY False; run_agent defaults them on) with PS, 22 sessions on GPU0, 21 on GPU3, 20 min;
# queued after the L4 e2e A/B
J=~/arc3/fi071/jobs; source $J/dc_env.sh
until grep -q "l4_e2e_ab done" $J/l4_e2e_ab.out 2>/dev/null; do sleep 20; done
DEV=dev-kv-audit,dev-diverge-log,dev-ckpt-trace
N=$(echo "$CFG_C" | sed "s/\(RUNTIME_PATCHES=[^ ]*\)/\1,junction-pin,$DEV/")" ARC_JUNCTION_PIN=1"
P=$(echo "$N" | sed "s/\(RUNTIME_PATCHES=[^ ]*\)/\1,reply-token-pin,tool-call-roundtrip/")" ARC_REPLY_PIN=1"
S=$(echo "$P" | sed "s/\(RUNTIME_PATCHES=[^ ]*\)/\1,session-retention/")
AGENT_ARGS="--no-strip-reasoning --no-harness-memory" HARNESS=$HOME/arc3/wt_h43 MINUTES=20 \
  $J/e2e_ab.sh k22_g0 0 22 "$S" k21_g3 3 21 "$S"
$J/kill_port.sh 18123; $J/kill_port.sh 18126
for n in k22_g0 k21_g3; do ln -sfn ~/arc3/wt_h43/runs/e2e_$n ~/arc3/wt_main/runs/e2e_$n; done
echo "h43_fit2 done $(date +%T)"
