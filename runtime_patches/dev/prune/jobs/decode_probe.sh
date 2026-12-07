#!/usr/bin/env bash
# jobs/decode_probe.sh NAME GPU [KEY=VALUE ...]: one decode-probe run (tools/decode_probe.py) - the int config pruned
# with PROBE_MASK (default s3), MAX_NUM_SEQS PROBE_SEQS (25) and route-core applied (off unless the KEY=VALUEs switch a
# rule on, e.g. VLLM_ARC3_ROUTE_SINGLE=0.12 VLLM_ARC3_ROUTE_SINGLE_PROTECT=3), replaying PROBE_REQ (s3's recordings) at
# temperature 0, PROBE_SEQS at once (PROBE_WAVES=1: in waves - prompts prefilled first, then all generate together =
# pure decode batches, where the rules act) -> $PRUNE_OUT/probe/NAME.jsonl; the server is stopped at the end.
# Compare: py $PRUNE_DIR/tools/decode_probe.py compare $PRUNE_OUT/probe/BASE.jsonl $PRUNE_OUT/probe/NAME.jsonl ...
set -uo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/prune_env.sh"
NAME=${1:?NAME} G=${2:?GPU}; shift 2
MASK=${PROBE_MASK:-$PRUNE_OUT/masks/s3_t9216.json} SEQS=${PROBE_SEQS:-25}
REQ=${PROBE_REQ:-"$PRUNE_OUT/req/s3_g0 $PRUNE_OUT/req/s3_g1"}
mkdir -p $PRUNE_OUT/probe
ST=$PRUNE_OUT/status/probe_$NAME.status
echo "start $(date +%T) GPU$G mask=$MASK seqs=$SEQS env: $*" > $ST
if ! up=$(PRUNE_MASK=$MASK PRUNE_STREAMS=$SEQS PRUNE_ADD_PATCHES=route-core PRUNE_SERVER_ENV="$*" start_server probe_$NAME $G); then
  echo "FAILED server $(date +%T)" >> $ST; stop_server $G; exit 1
fi
echo "up $(date +%T) $up" >> $ST
py $PRUNE_DIR/tools/decode_probe.py run --url http://127.0.0.1:$(port_of $G) --out $PRUNE_OUT/probe/$NAME.jsonl \
  --concurrency $SEQS ${PROBE_WAVES:+--waves} $REQ > $PRUNE_OUT/logs/probe_$NAME.out 2>&1
echo "probe exit $? $(date +%T): $(tail -1 $PRUNE_OUT/logs/probe_$NAME.out)" >> $ST
stop_server $G
echo "DONE $(date +%T)" >> $ST
