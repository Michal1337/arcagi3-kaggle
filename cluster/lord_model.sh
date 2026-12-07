#!/bin/bash
# The 2nd-place notebook's checkpoint variant ("hf-mixed-mtp-nvfp4") as a directory of RELATIVE
# symlinks inside the primitive-ai download (so it resolves when the model dir is mounted at
# /model): the root files, with config.json, the index and shard carry-model-bf16-00011 taken from
# mtp_nvfp4/ (MTP quantized: the config no longer ignores re:.*mtp.*) + mtp-experts-nvfp4.safetensors.
#   cluster/lord_model.sh [MODEL_DIR]
set -euo pipefail
D=${1:-/path/to/work/llms/Qwen3.8-Flash-Next-mixed-NVFP4-FP8}
V=$D/mtpnvfp4
mkdir -p "$V"
cd "$V"
for f in "$D"/*; do
  n=$(basename "$f")
  case $n in
    mtpnvfp4 | mtp_nvfp4 | mtp_fp8 | config.json | model.safetensors.index.json | carry-model-bf16-00011.safetensors) ;;
    *) ln -sfn "../$n" "$n" ;;
  esac
done
for n in config.json model.safetensors.index.json carry-model-bf16-00011.safetensors mtp-experts-nvfp4.safetensors; do
  ln -sfn "../mtp_nvfp4/$n" "$n"
done
python3 - "$V" <<'PY'
import json, os, sys
v = sys.argv[1]
shards = set(json.load(open(os.path.join(v, "model.safetensors.index.json")))["weight_map"].values())
missing = [s for s in shards if not os.path.exists(os.path.join(v, s))]
print(f"{v}: {len(shards)} shards in the index, missing {missing or 'none'}")
sys.exit(1 if missing else 0)
PY
