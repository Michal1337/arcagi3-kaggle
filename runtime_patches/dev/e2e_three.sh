#!/usr/bin/env bash
# e2e_three.sh a|b: the re-tokenization fixes, 22 games, 20 min per server, every server with dev-kv-audit,
# dev-diverge-log and dev-ckpt-trace (the far-back causes, joined by tools/trace_report.py):
#   N  = the consolidated single-GPU version (CFG_C + junction-pin, ARC_JUNCTION_PIN=1)
#   P  = N + reply-token-pin (ARC_REPLY_PIN=1) + tool-call-roundtrip, stock LRU eviction
#   PS = P + session-retention
# Round a: P GPU0 / N GPU1 and PS GPU2 / P GPU3 (two e2e_ab runs at once); round b: the cards swapped
# (N GPU0 / P GPU1, P GPU2 / PS GPU3). The harness tags its calls (ARC_SESSION_XARGS default on); N and P ignore it.
# Needs all 4 GPUs: run only after pause_gemma.sh, with the Gemma safety timer armed. Report: e2e_three_report.sh a|b
J=~/arc3/fi071/jobs
source $J/dc_env.sh
DEV=dev-kv-audit,dev-diverge-log,dev-ckpt-trace
N=$(echo "$CFG_C" | sed "s/\(RUNTIME_PATCHES=[^ ]*\)/\1,junction-pin,$DEV/")" ARC_JUNCTION_PIN=1"
P=$(echo "$N" | sed 's/\(RUNTIME_PATCHES=[^ ]*\)/\1,reply-token-pin,tool-call-roundtrip/')" ARC_REPLY_PIN=1"
S=$(echo "$P" | sed 's/\(RUNTIME_PATCHES=[^ ]*\)/\1,session-retention/')
R=${1:?a or b}
for n in t${R}P_g0 t${R}N_g1 t${R}S_g2 t${R}Q_g3 t${R}N_g0 t${R}P_g1 t${R}Q_g2 t${R}S_g3; do
  [ -e ~/arc3/wt_main/runs/e2e_$n ] && { echo "run name e2e_$n exists: pick another round letter"; exit 1; }
done
if [ "$R" = a ]; then
  MINUTES=20 $J/e2e_ab.sh taP_g0 0 22 "$P" taN_g1 1 22 "$N" > $J/e2e_three_a1.log 2>&1 &
  MINUTES=20 $J/e2e_ab.sh taS_g2 2 22 "$S" taQ_g3 3 22 "$P" > $J/e2e_three_a2.log 2>&1 &
else
  MINUTES=20 $J/e2e_ab.sh t${R}N_g0 0 22 "$N" t${R}P_g1 1 22 "$P" > $J/e2e_three_${R}1.log 2>&1 &
  MINUTES=20 $J/e2e_ab.sh t${R}Q_g2 2 22 "$P" t${R}S_g3 3 22 "$S" > $J/e2e_three_${R}2.log 2>&1 &
fi
wait
