#!/bin/bash
# Serve Qwen3.8-Flash-Next like the submission (cluster/lord_serve.sh: the 2nd-place Milestone-2 vLLM
# runtime, mixed NVFP4/FP8 + MTP3) with one server per allocated GPU (RTX Pro 6000 = the Kaggle GPU;
# TP=2 for H100 pairs) and let the agent play games; with MODES, one A/B arm per server.
#   cd ~/src/arcagi3 && GAMES=all CONC=14 MAX_SECONDS=4320 CONTEXT_TOKENS=48000 sbatch cluster/agent_run.sbatch
#   Arms, one per GPU: MODES=agent+share,agent+vision10+share (options: +vision<N> px per cell, +share,
#   +prio - with WORK_TOKENS=360000 for a GPU-independent budget; 290000 before 2026-10-15)
#   one GPU only: PORT=18133 NAME=x sbatch --gres=gpu:rtx6000:1 --cpus-per-task=24 --mem=240G -o ~/src/arcagi3/runs/logs/x.log cluster/agent_run.sbatch
#SBATCH -A your-account
#SBATCH -p short-temporary
#SBATCH --gres=gpu:rtx6000:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH -t 05:00:00
#SBATCH -J arc3_agent
#SBATCH -o /home/user/src/arcagi3/runs/logs/agent.log

set -uo pipefail
M=/path/to/work
REPO="${SLURM_SUBMIT_DIR:-$HOME/src/arcagi3}"
# by job id, 8 apart (one per server): jobs on the same node (hopper) all used 18123 - both
# servers bound it and one served both runs; a later one failed and its run used another job's
# server until that job ended (ew_sub_b, 2026-10-09)
PORT=${PORT:-$((20000 + ${SLURM_JOB_ID:-0} % 1000 * 8))}
GAMES=${GAMES:-ls20,ft09,tr87}
CONC=${CONC:-14}
MAX_SECONDS=${MAX_SECONDS:-4320}
MAX_CALLS=${MAX_CALLS:-100000}
NAME=${NAME:-agent-$(date +%m%d-%H%M)}
export PYTHONUNBUFFERED=1 UV_CACHE_DIR=$M/uvcache PATH=$HOME/.local/bin:$PATH
# (no ONLY_RESET_LEVELS=true: with it the engine never does a full reset, and the offline scorecard
# never registers the runs - every h7/h8 run printed "score 0.00". The harness itself refuses the
# RESET that would restart the whole game: one at a level's untouched start, see Session.act.)
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
TP=${TP:-1}  # GPUs per server (tensor parallel)
SERVERS=()   # one vLLM server (and one A/B arm) per group of TP GPUs
for ((s = 0; s * TP < ${#GPUS[@]}; s++)); do SERVERS+=("$(IFS=,; echo "${GPUS[*]:s*TP:TP}")"); done

echo "node $(hostname) job ${SLURM_JOB_ID:-?} $(date) gpus=${#GPUS[@]} servers=${#SERVERS[@]} games=$GAMES conc=$CONC"
mkdir -p "$REPO/runs"

# harness venv (our package: arc-agi, arcengine, numpy, requests)
cd "$REPO"
command -v uv >/dev/null || python3 -m pip install --user -q uv
[ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python -e . || { echo "venv setup failed"; exit 1; }

# Per-server (= per-arm) settings may be comma lists (a short list repeats its first value): agent
# CONC, MAX_SECONDS, CONTEXT_TOKENS, TEMPERATURE; server MAX_NUM_SEQS (14), MAX_MODEL_LEN (73728),
# GPU_UTIL (0.98), MTP (3). vLLM rejects a prompt over MAX_MODEL_LEN - the reply cap (32768): use
# context + 2 x 32768 + 8192 rounded up to 4096 (110k -> 184320, 160k -> 237568) - the notes request
# before a trim carries a whole reply past the context (as build_notebook.py)
IFS=, read -ra TEMP_LIST <<< "${TEMPERATURE:-}"
IFS=, read -ra CONC_LIST <<< "$CONC"
IFS=, read -ra SEC_LIST <<< "$MAX_SECONDS"
IFS=, read -ra CTX_LIST <<< "${CONTEXT_TOKENS:-}"
IFS=, read -ra NSEQ_LIST <<< "${MAX_NUM_SEQS:-14}"
IFS=, read -ra MML_LIST <<< "${MAX_MODEL_LEN:-73728}"
IFS=, read -ra UTIL_LIST <<< "${GPU_UTIL:-0.98}"
IFS=, read -ra MTP_LIST <<< "${MTP:-3}"
pick() {  # pick LIST_NAME INDEX
  local -n list=$1
  echo "${list[$2]:-${list[0]:-}}"
}

PIDS=(); URLS=()
for i in "${!SERVERS[@]}"; do
  p=$((PORT + i))
  if curl -sf "http://127.0.0.1:$p/v1/models" > /dev/null; then  # (another job's server)
    echo "port $p already serves a model - set PORT"; exit 1
  fi
  MAX_NUM_SEQS=$(pick NSEQ_LIST "$i") MAX_MODEL_LEN=$(pick MML_LIST "$i") GPU_UTIL=$(pick UTIL_LIST "$i") \
    MTP=$(pick MTP_LIST "$i") "$REPO/cluster/lord_serve.sh" "${SERVERS[$i]}" $p > "$REPO/runs/vllm_${NAME}_$i.log" 2>&1 &
  PIDS+=($!); URLS+=("http://127.0.0.1:$p")
done
t0=$(date +%s)
for i in "${!URLS[@]}"; do
  until curl -sf "${URLS[$i]}/v1/models" > /dev/null; do
    kill -0 "${PIDS[$i]}" 2>/dev/null || { echo "vLLM $i died"; tail -30 "$REPO/runs/vllm_${NAME}_$i.log"; exit 1; }
    # a startup hang (after the CUDA graph capture, "No available shared memory broadcast block"
    # every minute; rnnb 2026-09-30) would hold the GPU until the time limit: the job requeues
    # itself (a fresh start works), at most twice
    if (( $(date +%s) - t0 > ${UP_TIMEOUT:-2400} )); then
      echo "vLLM $i not up after ${UP_TIMEOUT:-2400}s (restart ${SLURM_RESTART_COUNT:-0})"
      tail -3 "$REPO/runs/vllm_${NAME}_$i.log"
      if [ -n "${SLURM_JOB_ID:-}" ] && [ "${SLURM_RESTART_COUNT:-0}" -lt 2 ]; then
        scontrol requeue "$SLURM_JOB_ID" && sleep 300  # (the requeue ends this run)
      fi
      exit 1
    fi
    sleep 5
  done
done
echo "vLLM x${#URLS[@]} up in $(( $(date +%s) - t0 ))s"
# (quality probe) RECORD_EVERY=N: a recording proxy in front of each server saves every N-th request
# with its reply (scripts/record_proxy.py) to runs/<NAME>_requests_<i>, for scripts/kv_probe.py
PROXY_PIDS=()
if [ -n "${RECORD_EVERY:-}" ]; then
  uv pip install -q --python .venv/bin/python aiohttp || { echo "aiohttp install failed"; exit 1; }
  for i in "${!URLS[@]}"; do
    pp=$((PORT + 4 + i))  # (a job's 8 ports: servers from PORT, proxies from PORT + 4)
    .venv/bin/python scripts/record_proxy.py --listen "$pp" --target "${URLS[$i]}" --every "$RECORD_EVERY" \
      --out "$REPO/runs/${NAME}_requests_$i" > "$REPO/runs/proxy_${NAME}_$i.log" 2>&1 &
    PROXY_PIDS+=($!)
    URLS[$i]="http://127.0.0.1:$pp"
  done
  for u in "${URLS[@]}"; do until curl -sf "$u/v1/models" > /dev/null; do sleep 2; done; done
fi
# (quality probe) PROBE_REQUESTS=dir: no games - the teacher-forced probe of those recorded requests
# against this server (serve it with MTP=0 PREFIX_CACHING=0), into runs/<NAME>.probe.jsonl
if [ -n "${PROBE_REQUESTS:-}" ]; then
  .venv/bin/python scripts/kv_probe.py run --url "${URLS[0]}" --requests "$PROBE_REQUESTS" \
    --out "$REPO/runs/${NAME}.probe.jsonl" --max "${PROBE_MAX:-60}"
  kill "${PIDS[@]}"; wait 2>/dev/null
  echo "done $(date)"
  exit 0
fi

ARGS=(--model qwen38 --max-calls "$MAX_CALLS")
[ "$GAMES" = all ] || ARGS+=(--games "$GAMES")  # GAMES=all: every public game
# prompt budget + reply cap must fit the server's MAX_MODEL_LEN
[ -n "${MAX_TOKENS:-}" ] && ARGS+=(--max-tokens "$MAX_TOKENS")
# WORK_TOKENS (list ok): work tokens per game (gate.py: generated + 0.056 x uncached prompt) - the
# budget for A/Bs on another GPU (H200): with +share / +prio the pool per game, else a cap per game
IFS=, read -ra WORK_LIST <<< "${WORK_TOKENS:-}"
# AGENT_ARGS: more run_agent options for every arm, as on Helios (e.g. "--gate share --final-feedback")
read -ra AGENT_EXTRA <<< "${AGENT_ARGS:-}"
ARGS+=("${AGENT_EXTRA[@]}")
arm_args() {  # per-server agent args for server $1
  local ctx temp work; ctx=$(pick CTX_LIST "$1"); temp=$(pick TEMP_LIST "$1"); work=$(pick WORK_LIST "$1")
  echo --concurrency "$(pick CONC_LIST "$1")" --max-seconds "$(pick SEC_LIST "$1")" \
    ${ctx:+--context-tokens $ctx} ${temp:+--temperature $temp} \
    ${work:+--max-work-tokens $work --pool-per-game $work}
}
IFS=, read -ra MODE_LIST <<< "${MODES:-}"
if [ ${#MODE_LIST[@]} -gt 0 ]; then
  # A/B: one agent process per server (= per GPU), each with its own mode, same games
  APIDS=()
  for i in "${!URLS[@]}"; do
    m=${MODE_LIST[$i]:-${MODE_LIST[0]:-agent}}  # an arm name + options, e.g. "agent", "agent+vision4"
    sfx=""  # arm-name suffixes for the settings that differ between arms
    [ ${#CTX_LIST[@]} -gt 1 ] && sfx="${sfx}_c$(pick CTX_LIST "$i")"
    [ ${#CONC_LIST[@]} -gt 1 ] && sfx="${sfx}_n$(pick CONC_LIST "$i")"
    [ ${#TEMP_LIST[@]} -gt 1 ] && sfx="${sfx}_t$(pick TEMP_LIST "$i")"
    extra=(); [[ $m =~ \+vision([0-9]+) ]] && extra+=(--vision-scale "${BASH_REMATCH[1]}")  # px per cell (default 15)
    [[ $m == *+share* ]] && extra+=(--gate share)  # (A/B) a work-token pool, fair shares in order
    [[ $m == *+prio* ]] && extra+=(--gate priority)  # (A/B) a work-token pool, by expected value
    arm="$m$sfx"
    read -ra per_gpu <<< "$(arm_args "$i")"
    extra+=("${per_gpu[@]}")
    .venv/bin/python scripts/run_agent.py --llm-url "${URLS[$i]}" "${extra[@]}" "${ARGS[@]}" --name "${NAME}_$arm" \
      > "$REPO/runs/agent_${NAME}_$arm.out" 2>&1 &
    APIDS+=($!)
  done
  wait "${APIDS[@]}"
  cat "$REPO"/runs/agent_"${NAME}"_*.out
else
  read -ra per_gpu <<< "$(arm_args 0)"
  .venv/bin/python scripts/run_agent.py --llm-url "$(IFS=,; echo "${URLS[*]}")" "${ARGS[@]}" "${per_gpu[@]}" --name "$NAME"
fi
for i in "${!URLS[@]}"; do grep -E "SpecDecoding metrics" "$REPO/runs/vllm_${NAME}_$i.log" | tail -1; done
kill "${PIDS[@]}" "${PROXY_PIDS[@]}"; wait 2>/dev/null
echo "done $(date)"
