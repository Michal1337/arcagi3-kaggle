#!/bin/bash
# Download primitive-ai/Qwen3.8-Flash-Next-mixed-NVFP4-FP8 (NVFP4 experts + FP8 attention/GDN
# projections + BF16 PLE; MTP heads in mtp_nvfp4/) at the revision the 2nd-place Milestone-2 notebook
# (lordhansolo) serves, into $M/llms (not $HOME: file quota). The unused mtp_fp8/ variant is skipped.
#   cd ~/src/arcagi3 && sbatch cluster/lord_prep.sbatch
#SBATCH -A your-account
#SBATCH -p experimental
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -J lord_prep
#SBATCH -o /home/user/src/arcagi3/runs/logs/lord_prep.log

set -uo pipefail
M=/path/to/work
REPO=primitive-ai/Qwen3.8-Flash-Next-mixed-NVFP4-FP8
REV=07915ee79ec217c117e8a57bf2557a4a1418c10f
DEST=$M/llms/Qwen3.8-Flash-Next-mixed-NVFP4-FP8
echo "node $(hostname) job ${SLURM_JOB_ID:-?} $(date) $REPO@$REV -> $DEST"
HF_HOME=$M/hf_cache $M/venvs/arcvllm027/bin/hf download "$REPO" --revision "$REV" --local-dir "$DEST" \
  --exclude "mtp_fp8/*" --exclude "assets/*" --max-workers 8 > /dev/null \
  && echo "MODEL DONE $(du -sh "$DEST" | cut -f1)" || echo "MODEL FAIL"
echo "=== done $(date)"
