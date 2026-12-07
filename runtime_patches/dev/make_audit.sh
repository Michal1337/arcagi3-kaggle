#!/usr/bin/env bash
# make_audit.sh: test runtime ~/arc3/lord_runtime_audit = fi071 (overlay) + config C's patches + dev-kv-audit from
# wt_int's apply.py, byte-compile the scheduler, run tools/test_kv_audit.py (CPU)
set -e
source ~/arc3/fi071/jobs/dc_env.sh
LIST=$(echo "$CFG_C" | tr ' ' '\n' | sed -n 's/^RUNTIME_PATCHES=//p'),dev-kv-audit${EXTRA:+,$EXTRA}
RT=~/arc3/lord_runtime_audit
rm -rf $RT; cp -al ~/arc3/lord_runtime_fi071 $RT
SITE=$RT/usr/local/lib/python3.12/dist-packages
python3 ~/arc3/wt_int/runtime_patches/apply.py $SITE --only $LIST | grep -E "kv-audit|decode-ckpt|Error|error" || true
python3 -m py_compile $SITE/vllm/v1/core/sched/scheduler.py && echo "compiles: scheduler.py"
grep -c "arcagi3 runtime_patches dev-kv-audit" $SITE/vllm/v1/core/sched/scheduler.py
cd /tmp && RT=$RT GPU= ~/arc3/rt_env_job.sh python3 ~/arc3/fi071/tools/test_kv_audit.py 2>&1 | grep -v -E "^(WARNING|DEBUG)|warn" | tail -8
