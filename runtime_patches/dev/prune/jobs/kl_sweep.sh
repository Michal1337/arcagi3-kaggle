#!/usr/bin/env bash
# jobs/kl_sweep.sh NAME GPU REQDIR STATS [STATS ...] -- [kl_sweep.py options]: per-layer pruning sensitivity on one GPU - a
# KL probe server (no MTP, no prefix caching, 4 sequences, unpruned weights, expert masks switched live from
# $PRUNE_OUT/kl/NAME/live_mask.json) and tools/kl_sweep.py (base passes, then one pass per (layer, K) or per --plan mask)
# -> $PRUNE_OUT/kl/NAME/sweep.json; the server is stopped at the end; a rerun resumes. STATS: unpruned stats prefixes
# (the candidates' order). Split the layers over GPUs with --layers (e.g. 0-23 / 24-47 under two NAMEs).
# Example: jobs/kl_sweep.sh sweepA 2 $PRUNE_OUT/req/rs2_g3 $PRUNE_OUT/stats/rstats_rs2_g2 -- --layers 0-23 --ks 128 --max 20
set -uo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/prune_env.sh"
NAME=${1:?NAME} G=${2:?GPU} REQ=${3:?REQDIR}; shift 3
stats=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do stats+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
[ ${#stats[@]} -gt 0 ] || { echo "usage: kl_sweep.sh NAME GPU REQDIR STATS [STATS ...] -- [options]"; exit 1; }
OUT=$PRUNE_OUT/kl/$NAME ST=$PRUNE_OUT/status/kl_$NAME.status
mkdir -p $OUT; rm -f $OUT/live_mask.json $OUT/live_mask.json.applied
echo "start $(date +%T) GPU$G req=$REQ stats=${stats[*]} opts=$*" > $ST
if ! up=$(PRUNE_PROBE=1 PRUNE_MASK_LIVE=$OUT/live_mask.json start_server kl_$NAME $G); then
  echo "FAILED server $(date +%T)" >> $ST; stop_server $G; exit 1
fi
echo "up $(date +%T) $up" >> $ST
(cd $PRUNE_REPO && PRUNE_REPO=$PRUNE_REPO py $PRUNE_DIR/tools/kl_sweep.py --url http://127.0.0.1:$(port_of $G) \
   --mask-file $OUT/live_mask.json --requests $REQ --stats "${stats[@]}" --out $OUT "$@") >> $ST 2>&1
echo "sweep exit $? $(date +%T)" >> $ST
stop_server $G
echo "DONE $(date +%T)" >> $ST
