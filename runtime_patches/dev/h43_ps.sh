#!/usr/bin/env bash
# h43_ps.sh: the v43 harness (wt_h43 = arcagi3 main 33fd173 + the session tags) with PS (MTP: CFG_C + junction-pin +
# reply-token-pin + tool-call-roundtrip + session-retention, dev logs as in e2e_three), GAMES (22) games each on GPU1
# and GPU2 (two replicates), MINUTES (20); the runs are linked into wt_main/runs for the report tools
J=~/arc3/fi071/jobs; source $J/dc_env.sh
G=${GAMES:-22}; T=${TAG:-hS}
DEV=dev-kv-audit,dev-diverge-log,dev-ckpt-trace
N=$(echo "$CFG_C" | sed "s/\(RUNTIME_PATCHES=[^ ]*\)/\1,junction-pin,$DEV/")" ARC_JUNCTION_PIN=1"
P=$(echo "$N" | sed "s/\(RUNTIME_PATCHES=[^ ]*\)/\1,reply-token-pin,tool-call-roundtrip/")" ARC_REPLY_PIN=1"
S=$(echo "$P" | sed "s/\(RUNTIME_PATCHES=[^ ]*\)/\1,session-retention/")
for n in ${T}_g1 ${T}_g2; do
  [ -e ~/arc3/wt_h43/runs/e2e_$n ] || [ -e ~/arc3/wt_main/runs/e2e_$n ] && { echo "run name e2e_$n exists"; exit 1; }
done
HARNESS=$HOME/arc3/wt_h43 MINUTES=${MINUTES:-20} $J/e2e_ab.sh ${T}_g1 1 $G "$S" ${T}_g2 2 $G "$S"
for n in ${T}_g1 ${T}_g2; do ln -sfn ~/arc3/wt_h43/runs/e2e_$n ~/arc3/wt_main/runs/e2e_$n; done
echo "h43_ps done $(date +%T)"
