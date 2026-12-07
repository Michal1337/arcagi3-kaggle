#!/usr/bin/env bash
# combo_build.sh: lord_runtime_combo = lord_runtime_fi071 + the e2e_three PS set (the largest: CFG_C's patches,
# junction-pin, the dev logs, reply-token-pin, tool-call-roundtrip, session-retention), for the CPU tests
source ~/arc3/fi071/jobs/dc_env.sh
RT=~/arc3/lord_runtime_combo; SITE=$RT/usr/local/lib/python3.12/dist-packages
rm -rf $RT; cp -al ~/arc3/lord_runtime_fi071 $RT
find $SITE/vllm -type f -name "*.py" -links +1 -exec sh -c 'cp "$1" "$1.tmp" && mv "$1.tmp" "$1"' _ {} \;
python3 ~/arc3/wt_int/runtime_patches/apply.py $SITE --only $FULL,decode-ckpt,gdn-verify-mma,mrope-headroom,pr-62841,pr-62596-fallback,pr-59528,junction-pin,dev-kv-audit,dev-diverge-log,dev-ckpt-trace,reply-token-pin,tool-call-roundtrip,session-retention 2>&1 | grep -E "rror|neither" || true
echo BUILT
