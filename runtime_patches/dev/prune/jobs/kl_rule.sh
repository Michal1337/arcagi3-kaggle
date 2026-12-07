#!/usr/bin/env bash
# jobs/kl_rule.sh NAME GPU [KEY=VALUE ...]: teacher-forced KL screen of a decode routing rule (route-core singleton /
# core variants) - the KL probe server (PRUNE_PROBE: no MTP, no prefix caching, 4 sequences; decode-ckpt off, it needs
# MTP) pruned with PROBE_MASK (default s3), route-core applied, the KEY=VALUEs switching a rule on; route-core's
# VLLM_ARC3_ROUTE_CORE_PREFILL_GROUP (PROBE_GROUP, default 100 = a 25-sequence MTP3 decode batch) applies the rule to
# the prefill chunks in strided groups as a decode batch mixes requests - deterministic, unlike a decode replay whose
# greedy outputs diverge within ~4 tokens between two identical passes. tools/kl_probe.py on PROBE_REQ (s3's
# recordings; the reply appended, prompt_logprobs) -> $PRUNE_OUT/kl/rules/NAME.jsonl; compare two runs with
# tools/kl_compare.py. The server is stopped at the end.
set -uo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/prune_env.sh"
NAME=${1:?NAME} G=${2:?GPU}; shift 2
MASK=${PROBE_MASK:-$PRUNE_OUT/masks/s3_t9216.json} REQ=${PROBE_REQ:-$PRUNE_OUT/req/s3_g0} GROUP=${PROBE_GROUP:-100}
OUT=$PRUNE_OUT/kl/rules; mkdir -p $OUT
ST=$PRUNE_OUT/status/klrule_$NAME.status
echo "start $(date +%T) GPU$G mask=$MASK group=$GROUP env: $*" > $ST
if ! up=$(PRUNE_PROBE=1 PRUNE_MASK=$MASK PRUNE_ADD_PATCHES=route-core \
          PRUNE_SERVER_ENV="VLLM_ARC3_DECODE_CKPT=0 VLLM_ARC3_ROUTE_CORE_PREFILL_GROUP=$GROUP $*" start_server klr_$NAME $G); then
  echo "FAILED server $(date +%T): $(grep -E 'Error' $PRUNE_OUT/logs/vllm_klr_$NAME.log | tail -1 | cut -c1-200)" >> $ST
  stop_server $G; exit 1
fi
echo "up $(date +%T) $up" >> $ST
(cd $PRUNE_REPO && PRUNE_REPO=$PRUNE_REPO py $PRUNE_DIR/tools/kl_probe.py http://127.0.0.1:$(port_of $G) $OUT/$NAME.jsonl \
   --requests $REQ --max ${PROBE_MAX:-60}) > $PRUNE_OUT/logs/klrule_$NAME.out 2>&1
echo "kl_probe exit $? $(date +%T): $(tail -1 $PRUNE_OUT/logs/klrule_$NAME.out | cut -c1-160)" >> $ST
stop_server $G
echo "DONE $(date +%T)" >> $ST
