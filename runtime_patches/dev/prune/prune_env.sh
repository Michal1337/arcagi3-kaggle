# prune_env.sh: paths, defaults and shared functions of the expert-pruning pipeline (sourced by jobs/*.sh).
# Every variable can be set before sourcing; the defaults are this cluster's layout (RTX PRO 6000 x 4).
export PRUNE_REPO=${PRUNE_REPO:-$HOME/arc3/wt_perf}                # the arcagi3 worktree (cluster/, runtime_patches/, scripts/)
export PRUNE_DIR=${PRUNE_DIR:-$PRUNE_REPO/runtime_patches/dev/prune}
export PRUNE_OUT=${PRUNE_OUT:-$HOME/arc3/prune}                    # everything the pipeline writes (stats, req, masks, ...)
export PRUNE_RUNS=${PRUNE_RUNS:-$PRUNE_REPO/runs}                  # run_agent's run dirs (runs/e2e_NAME)
export PRUNE_HARNESS=${PRUNE_HARNESS:-$HOME/arc3/wt_harness}           # the harness (scripts/run_agent.py, src/): arcagi3
#                                                                    main, a detached worktree with data/ and runs/ linked
#                                                                    (runs/ = PRUNE_RUNS); each eval's status names its commit
export PRUNE_RUNTIME_BASE=${PRUNE_RUNTIME_BASE:-$HOME/arc3/lord_runtime_fi071}   # a pristine lord runtime; each server
#                                                                    patches its own hard-linked copy ($PRUNE_OUT/runtime_gN)
export PRUNE_RT_PYTHON=${PRUNE_RT_PYTHON:-$HOME/arc3/rt_env.sh}     # runs the runtime's python (torch, vllm, requests, aiohttp)
# cluster/lord_serve.sh's environment (cluster/serve_best.sh passes it through)
export SERVE_MODE=${SERVE_MODE:-host} FLASHNEXT_MODEL=${FLASHNEXT_MODEL:-$HOME/arc3/models}
export MODEL_SUBDIR=${MODEL_SUBDIR:-hf-mixed-mtp-nvfp4} LORD_RT=${LORD_RT:-$HOME/arc3/lord_rt_dl}
export PYTHON=${PYTHON:-/usr/bin/python3.12} GPU_UTIL=${GPU_UTIL:-0.98}
# the prebuilt CUDA GDN verify (serve_best.sh int leaves it to the caller; unset, nvcc builds it at start), as the
# rs / it1 / rs2 runs had it
export VLLM_ARC3_GDN_VERIFY_MMA_SO=${VLLM_ARC3_GDN_VERIFY_MMA_SO:-$HOME/arc3/fi071/port/gdn_mma/build/arc3_gdn_mma.so}
# the Kaggle notebook's server limits (scripts/build_notebook.py --best int): 184,320 context, whole 15 px frames
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-184320} MAX_PIXELS=${MAX_PIXELS:-1048576}
# the eval: 18 model streams (an unpruned server's KV fits 18 at 110k contexts; keep it equal across arms), share gate,
# 360k work tokens per game, all 25 public games
export PRUNE_STREAMS=${PRUNE_STREAMS:-18} PRUNE_POOL=${PRUNE_POOL:-360000}
mkdir -p $PRUNE_OUT/stats $PRUNE_OUT/req $PRUNE_OUT/masks $PRUNE_OUT/logs $PRUNE_OUT/status $PRUNE_OUT/games $PRUNE_OUT/kl

port_of() { echo $((18123 + $1)); }        # a GPU's server port
proxy_port_of() { echo $((65210 + $1)); }  # (above 65000: the ephemeral range here is 2000-65000)

# the runtime's python for the tools (torch on CPU: GPU=9 hides the GPUs); give it ABSOLUTE paths (rt_env.sh cds away)
py() { RT=$PRUNE_RUNTIME_BASE GPU=${PY_GPU:-9} $PRUNE_RT_PYTHON python3.12 "$@"; }

# serve_best.sh's int patch list, + $1 (comma list) - $2 (comma list)
patch_list() {
  local base add=${1:-} drop=${2:-} out=() p
  base=$(sed -n '/^  int)/,/;;/p' $PRUNE_REPO/cluster/serve_best.sh | grep -oE 'RUNTIME_PATCHES:-[^}]+' | head -1 | sed 's/RUNTIME_PATCHES:-//')
  [ -n "$base" ] || { echo "patch_list: no int patch list in $PRUNE_REPO/cluster/serve_best.sh" >&2; return 1; }
  base=${base//\$BASE/$(grep -oE '^BASE=[^ ]+' $PRUNE_REPO/cluster/serve_best.sh | head -1 | cut -d= -f2)}  # (serve_best.sh's own list)
  [[ $base != *'$'* ]] || { echo "patch_list: unexpanded variable in $base" >&2; return 1; }
  for p in ${base//,/ } ${add//,/ }; do
    [[ ",$drop," == *",$p,"* ]] && continue
    [[ " ${out[*]} " == *" $p "* ]] || out+=("$p")
  done
  (IFS=,; echo "${out[*]}")
}

stop_server() {  # GPU
  local p pid; p=$(port_of $1)
  for pid in $(pgrep -f "cli.main serve.*--port $p"); do kill -KILL -- -$(ps -o pgid= -p $pid | tr -d ' ') 2>/dev/null; done
}

# start_server NAME GPU: the int config (serve_best.sh int) with the Kaggle limits on GPU, in the background; waits until
# it serves (prints its "GPU KV cache size" line) or fails (returns 1). Knobs (environment):
#   PRUNE_MASK=mask.json    expert-prune with this mask (the memory is freed); unset = unpruned (expert-prune off)
#   PRUNE_STATS=FILE.pt     dev-router-stats on, written to FILE.pt every PRUNE_STATS_EVERY seconds (60)
#   PRUNE_MASK_LIVE=FILE    expert-mask + dev-expert-mask-live: masks switched live from FILE (unpruned weights)
#   PRUNE_PROBE=1           the KL probe server: no MTP, no prefix caching, 4 sequences, GPU_UTIL 0.90
#   PRUNE_SERVER_ENV="K=V"  anything else for lord_serve.sh / the server
#   PRUNE_ADD_PATCHES=a,b   runtime patches on top of serve_best.sh int (e.g. route-core + VLLM_ARC3_ROUTE_SINGLE)
# Loads one at a time (an exclusive lock on $PRUNE_OUT/.load.lock: parallel loads thrash the disk and host memory).
start_server() {
  local name=$1 g=$2 p log rt add="${PRUNE_ADD_PATCHES:-}" drop="" envs=()
  p=$(port_of $g); log=$PRUNE_OUT/logs/vllm_$name.log; rt=$PRUNE_OUT/runtime_g$g
  stop_server $g; sleep 3
  rm -rf $rt; cp -al $PRUNE_RUNTIME_BASE $rt
  if [ -n "${PRUNE_MASK:-}" ]; then envs+=(VLLM_ARC3_EXPERT_PRUNE=$PRUNE_MASK); else drop=expert-prune,pruned-router-gemm; fi
  if [ -n "${PRUNE_STATS:-}" ]; then
    add=${add:+$add,}dev-router-stats; envs+=(ARC3_ROUTER_STATS=$PRUNE_STATS ARC3_ROUTER_STATS_EVERY=${PRUNE_STATS_EVERY:-60})
  fi
  if [ -n "${PRUNE_MASK_LIVE:-}" ]; then
    add=${add:+$add,}expert-mask,dev-expert-mask-live; envs+=(VLLM_ARC3_EXPERT_MASK_LIVE=$PRUNE_MASK_LIVE)
  fi
  if [ -n "${PRUNE_PROBE:-}" ]; then envs+=(MTP=0 RECOVERSSM=0 PREFIX_CACHING=0 MAX_NUM_SEQS=4 GPU_UTIL=0.90)
  else envs+=(MAX_NUM_SEQS=$PRUNE_STREAMS); fi
  envs+=(RUNTIME_PATCHES=$(patch_list "$add" "$drop") LORD_RUNTIME=$rt ${PRUNE_SERVER_ENV:-})
  exec 9> $PRUNE_OUT/.load.lock
  flock -x 9
  # (the redirections on the whole subshell: it waits for the server, and must not hold the caller's $(...) pipe)
  (cd $PRUNE_REPO && env "${envs[@]}" setsid nohup cluster/serve_best.sh int $g $p) > $log 2>&1 < /dev/null 9>&- &
  for i in $(seq 1 90); do
    curl -sf -m 3 localhost:$p/v1/models >/dev/null && break
    grep -q "initialization failed" $log && break
    sleep 10
  done
  flock -u 9
  curl -sf -m 3 localhost:$p/v1/models >/dev/null || return 1
  grep -oE 'GPU KV cache size: [0-9,]+' $log | tail -1
}

# start_proxy NAME GPU EVERY: scripts/record_proxy.py in front of GPU's server, saving every EVERY-th chat request (with
# its reply) to $PRUNE_OUT/req/NAME; prints the proxy's URL (the agents talk to it) or returns 1. The runtime's python
# runs it (the harness's uv env has no aiohttp).
start_proxy() {
  local name=$1 g=$2 every=$3 pp; pp=$(proxy_port_of $g)
  mkdir -p $PRUNE_OUT/req/$name
  setsid nohup env RT=$PRUNE_RUNTIME_BASE GPU=9 $PRUNE_RT_PYTHON python3.12 $PRUNE_REPO/scripts/record_proxy.py \
    --listen $pp --target http://127.0.0.1:$(port_of $g) --out $PRUNE_OUT/req/$name --every $every \
    > $PRUNE_OUT/logs/proxy_$name.log 2>&1 < /dev/null &
  for i in $(seq 1 60); do curl -sf -m 2 localhost:$pp/v1/models >/dev/null && break; sleep 1; done
  curl -sf -m 2 localhost:$pp/v1/models >/dev/null || return 1
  echo http://127.0.0.1:$pp
}

stop_proxy() {  # GPU
  local pid; for pid in $(pgrep -f "record_proxy.py --listen $(proxy_port_of $1)"); do kill $pid; done
}
