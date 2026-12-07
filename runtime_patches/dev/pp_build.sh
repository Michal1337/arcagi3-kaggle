#!/usr/bin/env bash
# pp_build.sh VERSION (v1 | v2): a pipeline-parallel test runtime ~/arc3/lord_runtime_pp_VERSION = the arcagi3 runtime
# (lord_runtime_fi071: vLLM e9757321 + the 2nd-place overlay) + arc3 b12x-shared-workspace,sm12x-moe + the INT KV cache
# (kv-copy-chunked,qsa-kv-nvfp4,qsa-kv-int: production on both topologies, 2304-token blocks; our NVFP4 MoE on
# SM120) + arcagi's kaggle-profile PP patches (pp_ple, pp_kv, mtp_tp, recoverssm_pp, pp_align_snapshot,
# qsa_pos_guard, pp_cohort) + the decode tail under test (v1 = submission-v26's decode_tail_patch, v2 = the
# consolidated one) + junction_pin (v1: theirs, v2: with the chain hold). Their patchers rewrite files in place, so the
# runtime's .py files are real copies (a hardlinked copy would edit lord_runtime_fi071).
set -euo pipefail
V=${1:?v1 or v2}
X=~/arc3/fi071/xref_arcagi
RT=~/arc3/lord_runtime_pp_$V
rm -rf $RT; cp -al ~/arc3/lord_runtime_fi071 $RT
SITE=$RT/usr/local/lib/python3.12/dist-packages
find $SITE/vllm -type f -name "*.py" -links +1 -exec sh -c 'cp "$1" "$1.tmp" && mv "$1.tmp" "$1"' _ {} \;
python3 ~/arc3/wt_int/runtime_patches/apply.py $SITE --only b12x-shared-workspace,sm12x-moe,kv-copy-chunked,qsa-kv-nvfp4,qsa-kv-int | grep -E "applied|rror" || true
find $SITE/vllm -type f -name "*.py" -links +1 -exec sh -c 'cp "$1" "$1.tmp" && mv "$1.tmp" "$1"' _ {} \;
TAIL=$X/decode_tail_patch.py; JPIN=$X/junction_pin_patch.py
[ "$V" = v2 ] && TAIL=$X/decode_tail_patch_v2.py && JPIN=$X/junction_pin_patch_v2.py
cd /tmp
for p in $X/pp_ple_patch.py $X/pp_kv_patch.py $X/mtp_tp_patch.py $X/recoverssm_pp_patch.py $X/pp_align_snapshot_patch.py \
         $X/qsa_pos_guard_patch.py $X/pp_cohort_patch.py $TAIL $JPIN; do
  printf "%s: " "$(basename $p)"; python3 -I $p $SITE 2>&1 | tail -1
done
[ "$(grep -c DECODE_TAIL_PATCH ~/arc3/lord_runtime_fi071/usr/local/lib/python3.12/dist-packages/vllm/v1/core/kv_cache_manager.py)" = 0 ] \
  && echo "base runtime untouched" || echo "BASE RUNTIME MODIFIED"
