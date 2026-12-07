#!/bin/bash
# Helios (Cyfronet) GH200 nodes: a Hopper GPU with 97,871 MiB (Kaggle's RTX PRO 6000: 97,887 MiB, so
# GPU_UTIL 0.98 gives about Kaggle's KV cache) on an aarch64 Grace CPU. The upstream vLLM nightly e9757321
# image (its arm64 build, an Apptainer SIF) with lordhansolo's overlay applied to a copy of its vllm
# package (made once, reused), served by cluster/lord_serve.sh (SERVE_MODE=apptainer, Hopper: SM120_GEMM=0);
# the agent harness runs in the same container (its python 3.12 + the aarch64 deps in $A/pydeps-arm).
# Budgets are work tokens (gate.py), so the GPU's speed does not count.
#   cd $SCRATCH/arcagi3/repo && NAME=hx_ctl_a GATE=share \
#     sbatch -o $SCRATCH/arcagi3/runs/logs/hx_ctl_a.log cluster/helios_agent.sbatch
#   arms: AGENT_ARGS (more run_agent options) / GATE=priority; smoke test: SMOKE=1
#   (--final-feedback adds one question per game after it ends, outside the budget: any arm can have it)
#   other scripts on this server: SCRIPT=scripts/image_bench.py SCRIPT_ARGS="--name img1"
# Env: NAME, GATE (share), WORK_TOKENS (360000 a game: the Kaggle share at the 2026-10-15 serving; 290000 before), AGENT_ARGS, GAMES (all), PORT (by job id), GPU_UTIL (0.98),
# VISION_SCALE (15 px per cell), MAX_PIXELS ((64 x VISION_SCALE + 64)^2: the frame image with its rulers), MAX_MODEL_LEN (139264), MAX_NUM_SEQS (14), MTP (3), SMOKE (one game, 5 min)
# Layout ($A = $SCRATCH/arcagi3, set up 2026-10-04): images/vllm-e9757321-arm64.sif, models/hf-mixed-mtp-nvfp4,
# lord_rt/ (the overlay, from eden), pydeps-arm/ (uv pip install --target --python-platform
# aarch64-unknown-linux-gnu), repo/ (git archive) with repo/data and repo/runs -> $A/runs.
#SBATCH -A your-gpu-account
#SBATCH -p plgrid-gpu-gh200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH -t 08:00:00
#SBATCH -J arc3_agent

set -uo pipefail
A=${ARC3_HOME:-$SCRATCH/arcagi3}
REPO=${SLURM_SUBMIT_DIR:-$A/repo}
NAME=${NAME:-hx-$(date +%m%d-%H%M)}
PORT=${PORT:-$((20000 + ${SLURM_JOB_ID:-0} % 10000))}  # (a node has 4 GPUs: jobs sharing one need their own port)
SIF=${APPTAINER_SIF:-$A/images/vllm-e9757321-arm64.sif}
VS=${VISION_SCALE:-15}  # frame image px per cell
PATCHED=$A/vllm_patched  # holds vllm/ with the overlay applied
MODEL_ENV=(FLASHNEXT_MODEL="$A/models" MODEL_SUBDIR=hf-mixed-mtp-nvfp4)
mkdir -p "$A/runs/logs" "$A/cache/vllm"
[ -e "$REPO/runs" ] || ln -s "$A/runs" "$REPO/runs"
echo "node $(hostname) job ${SLURM_JOB_ID:-?} $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# 1. the overlay-patched copy of the image's vllm package (once; its applier verifies every stock file)
(
  flock 9
  if [ ! -f "$PATCHED/.done" ]; then
    rm -rf "$PATCHED" && mkdir -p "$PATCHED" &&
      apptainer exec --bind "$A" "$SIF" cp -a /usr/local/lib/python3.12/dist-packages/vllm "$PATCHED/" &&
      apptainer exec --bind "$A" "$SIF" python3 -B "$A/lord_rt/apply_vllm_main_e975732_arc3.py" "$PATCHED" &&
      touch "$PATCHED/.done"
  fi
) 9> "$A/.$(basename "$PATCHED").lock"
[ -f "$PATCHED/.done" ] || { echo "overlay setup failed"; exit 1; }

# 2. the server
export "${MODEL_ENV[@]}"
export SERVE_MODE=apptainer APPTAINER_SIF="$SIF" VLLM_PATCHED="$PATCHED/vllm" APPTAINER_CACHE_DIR="$A/cache/vllm" \
  LORD_RT="$A/lord_rt" SM120_GEMM=0 \
  MAX_PIXELS=${MAX_PIXELS:-$(( (64 * VS + 64) * (64 * VS + 64) ))} MAX_MODEL_LEN=${MAX_MODEL_LEN:-139264} MAX_NUM_SEQS=${MAX_NUM_SEQS:-14} \
  GPU_UTIL=${GPU_UTIL:-0.98} MTP=${MTP:-3}
LOG=$A/runs/logs/vllm_${NAME}.log
"$REPO/cluster/lord_serve.sh" 0 "$PORT" > "$LOG" 2>&1 &
SRV=$!
t0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
  kill -0 $SRV 2>/dev/null || { echo "vLLM died"; tail -40 "$LOG"; exit 1; }
  (( $(date +%s) - t0 > 2700 )) && { echo "vLLM not up after 2700 s"; tail -20 "$LOG"; kill $SRV; exit 1; }
  sleep 10
done
echo "vLLM up in $(( $(date +%s) - t0 ))s; $(grep -o -m1 'GPU KV cache size: [0-9,]* tokens' "$LOG")"

# 3. the agent (work-token pool; SMOKE=1: one game for 5 minutes)
if [ "${SMOKE:-0}" = 1 ]; then
  ARGS=(--games ls20 --concurrency 1 --max-seconds 300)
else
  W=${WORK_TOKENS:-360000}
  ARGS=(--concurrency 14 --max-seconds 36000 --gate "${GATE:-share}" --pool-per-game "$W" --max-work-tokens "$W")
  [ "${GAMES:-all}" = all ] || ARGS+=(--games "$GAMES")
fi
read -ra EXTRA <<< "${AGENT_ARGS:-}"
if [ -n "${SCRIPT:-}" ]; then  # another script against this server, e.g. SCRIPT=scripts/image_bench.py
  read -ra SARGS <<< "${SCRIPT_ARGS:-}"
  apptainer exec --cleanenv --bind "$A,$REPO" "$SIF" env PYTHONPATH="$A/pydeps-arm:$REPO/src" \
    PYTHONUNBUFFERED=1 HOME="$HOME" python3 "$REPO/$SCRIPT" --llm-url "http://127.0.0.1:$PORT" \
    "${SARGS[@]}" > "$A/runs/agent_${NAME}.out" 2>&1
else
apptainer exec --cleanenv --bind "$A,$REPO" "$SIF" env PYTHONPATH="$A/pydeps-arm:$REPO/src" PYTHONUNBUFFERED=1 \
  HOME="$HOME" python3 "$REPO/scripts/run_agent.py" --llm-url "http://127.0.0.1:$PORT" --model qwen38 \
  --vision-scale "$VS" --context-tokens 110000 --temperature 0.6 \
  "${ARGS[@]}" "${EXTRA[@]}" --name "$NAME" > "$A/runs/agent_${NAME}.out" 2>&1
fi
echo "agent exit $?"
tail -3 "$A/runs/agent_${NAME}.out"
grep -h "SpecDecoding metrics\|Avg generation throughput" "$LOG" | tail -2
kill $SRV; wait 2>/dev/null
echo "done $(date)"
