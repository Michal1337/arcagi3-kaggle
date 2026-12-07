#!/usr/bin/env bash
# dfl_retry.sh: the DFlash2 retry (2026-10-29) - is DFlash even comparable to MTP? No e2e (the user decides after).
# 1. GPU0: test_pr_60767.py (the ported gather kernel), then D alone on GPU0: probe_dist.py (reply-end hits with the
#    drafter sliding-window group) + probe_dc.py (turn-2 TV cached vs recompute) -> jobs/dfl_retry_smoke.log
# 2. replay25 A/B (decode tok/s + acceptance, 3 rounds, ~5 min): P on GPU0 / GPU3, D on GPU1 / GPU2 at once
#    (jobs/drr_*.status, logs/replay_drr_*_25.out)
#   P = CFG_C + junction-pin + reply-token-pin + tool-call-roundtrip + dev logs (the MTP head, 3 drafts)
#   D = P with the DFlash2 drafter instead (3 drafts = block 4 as the card recommends, FP8 weights and KV, TRITON_ATTN,
#       1152-token drafter blocks) + the 10-21 DFlash patches + swa-decode-tail + pr-60767
J=~/arc3/fi071/jobs; LOGS=~/arc3/fi071/logs; T=~/arc3/wt_int/runtime_patches/dev; OUT=$J/dfl_retry_smoke.log
source $J/dc_env.sh
DEV=dev-kv-audit,dev-diverge-log,dev-ckpt-trace
P=$(echo "$CFG_C" | sed "s/\(RUNTIME_PATCHES=[^ ]*\)/\1,junction-pin,reply-token-pin,tool-call-roundtrip,$DEV/")" ARC_JUNCTION_PIN=1 ARC_REPLY_PIN=1"
DFL=dflash-capture,dflash-subset-head,dflash-draft-block,kv-packed-state-groups,embed-hot-row,dflash-eagle-group,dflash-fp8,swa-fine-hits,swa-decode-tail,pr-60767
D=$(echo "$P" | sed "s/\(RUNTIME_PATCHES=[^ ]*\)/\1,$DFL/")" DFLASH_MODEL=$HOME/arc3/models/Qwen3.8-Flash-Next-DFlash2 DRAFT_VOCAB=0 MTP_INDEX_SHARE=0 VLLM_ARC3_DFLASH_DRAFT_BLOCK=1152 VLLM_ARC3_DFLASH_DRAFT_VOCAB=$HOME/arc3/lord_rt_dl/draft_vocab_32k.json DRAFT_ATTN_BACKEND=TRITON_ATTN DRAFT_QUANT=fp8 DRAFT_KV_DTYPE=fp8 MTP=3"
echo "start $(date +%T)" > $OUT
echo "D = $D" >> $OUT
echo "== test_pr_60767 (GPU0)" >> $OUT
RT=~/arc3/lord_runtime_dfl2 GPU=0 timeout 600 ~/arc3/rt_env_job.sh python3 $T/test_pr_60767.py 2>&1 | grep -E "ok|FAIL|PASS|Error|Traceback" >> $OUT
exec 9> $J/.io.lock
p=18123; name=drS_g0
$J/kill_port.sh $p >> $OUT
rm -rf ~/arc3/lord_runtime_job0; cp -al ~/arc3/lord_runtime_fi071 ~/arc3/lord_runtime_job0
read -ra env <<< "$D"
flock -x 9
setsid nohup ~/arc3/serve_int.sh 0 $p LORD_RUNTIME=$HOME/arc3/lord_runtime_job0 "${env[@]}" > $LOGS/vllm_$name.log 2>&1 < /dev/null 9>&- &
for i in $(seq 1 90); do curl -sf -m 3 localhost:$p/v1/models >/dev/null && break; grep -qE "initialization failed|Traceback" $LOGS/vllm_$name.log && break; sleep 10; done
flock -u 9
if ! curl -sf -m 3 localhost:$p/v1/models >/dev/null; then
  { echo "FAILED server $name"; grep -E "Error|error|Traceback" $LOGS/vllm_$name.log | tail -15; } >> $OUT
  $J/kill_port.sh $p >> $OUT; echo "DONE (D does not start) $(date +%T)" >> $OUT; exit 1
fi
echo "up $name $(date +%T) $(grep -oE "GPU KV cache size: [0-9,]+" $LOGS/vllm_$name.log | tail -1)" >> $OUT
grep -E "Disabling fine-grained" $LOGS/vllm_$name.log | head -2 >> $OUT
echo "== probe_dist" >> $OUT
timeout 900 python3 ~/arc3/fi071/tools/probe_dist.py $p >> $OUT 2>&1
echo "== probe_dc" >> $OUT
timeout 900 python3 ~/arc3/fi071/tools/probe_dc.py $p 2>&1 | tail -8 >> $OUT
grep -iE "acceptance|accepted" $LOGS/vllm_$name.log | tail -3 >> $OUT
grep -cE "nan|NaN" $LOGS/vllm_$name.log | sed "s/^/nan lines: /" >> $OUT
exec 9>&-
$J/kill_port.sh $p >> $OUT
echo "== replay25 A/B start $(date +%T)" >> $OUT
$J/job.sh 0 drr_P_g0 ~/arc3/serve_int.sh replay25 $P MAX_NUM_SEQS=25 &
sleep 20
$J/job.sh 1 drr_D_g1 ~/arc3/serve_int.sh replay25 $D MAX_NUM_SEQS=25 &
sleep 20
$J/job.sh 2 drr_D_g2 ~/arc3/serve_int.sh replay25 $D MAX_NUM_SEQS=25 &
sleep 20
$J/job.sh 3 drr_P_g3 ~/arc3/serve_int.sh replay25 $P MAX_NUM_SEQS=25 &
wait
for n in drr_P_g0 drr_D_g1 drr_D_g2 drr_P_g3; do echo "$n: $(grep -hE "^up|^replay25|FAILED" $J/$n.status | cut -c1-220 | tr "\n" " ")" >> $OUT; done
echo "DONE $(date +%T)" >> $OUT
