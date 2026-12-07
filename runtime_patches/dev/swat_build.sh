#!/usr/bin/env bash
# swat_build.sh: lord_runtime_swatest = dfl_build.sh set + swa-decode-tail, from a copy of wt_int apply.py
# (fi071/port/apply_swatest.py) so running servers / starting jobs never read a half-written apply.py
source ~/arc3/fi071/jobs/dc_env.sh
A=~/arc3/fi071/port/apply_swatest.py
cp ~/arc3/wt_int/runtime_patches/apply.py $A
python3 ~/arc3/wt_int/runtime_patches/dev/gen_swa_decode_tail_patch.py $A || exit 1
RT=~/arc3/lord_runtime_swatest; SITE=$RT/usr/local/lib/python3.12/dist-packages
rm -rf $RT; cp -al ~/arc3/lord_runtime_fi071 $RT
find $SITE/vllm -type f -name "*.py" -links +1 -exec sh -c "cp \"\$1\" \"\$1.tmp\" && mv \"\$1.tmp\" \"\$1\"" _ {} \;
python3 $A $SITE --only $FULL,decode-ckpt,gdn-verify-mma,mrope-headroom,pr-62841,pr-62596-fallback,pr-59528,reply-token-pin,tool-call-roundtrip,dflash-capture,dflash-subset-head,dflash-draft-block,kv-packed-state-groups,embed-hot-row,dflash-eagle-group,dflash-fp8,swa-fine-hits,swa-decode-tail 2>&1 | tail -6
echo BUILT
