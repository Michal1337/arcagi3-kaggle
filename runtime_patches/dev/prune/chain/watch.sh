#!/usr/bin/env bash
# watch.sh [--init] [MAX_MIN]: one watch of the pruning chain for the session driving it (re-armed after each exit).
# Prints and exits on the first new events: prune_chain.status lines, eval status lines (up / FAILED / agent exit /
# preemptions / DONE / STOPPED), an eval server not answering mid-run (twice, 30 s apart), a running eval whose server
# has logged no throughput line for 15 min (a hung harness). Otherwise exits after MAX_MIN minutes (default 90) with a
# health snapshot. State (lines already reported per status file): $PRUNE_OUT/.watch_state. --init: mark all as seen.
source ~/arc3/wt_perf/runtime_patches/dev/prune/prune_env.sh
STATE=$PRUNE_OUT/.watch_state; touch $STATE
seen() { awk -v f="$1" '$1 == f {print $2}' $STATE | tail -1; }
setseen() { grep -v "^$1 " $STATE > $STATE.tmp; echo "$1 $2" >> $STATE.tmp; mv $STATE.tmp $STATE; }
files() { ls $PRUNE_OUT/status/prune_chain.status $PRUNE_OUT/status/eval_*.status 2>/dev/null; }
if [ "${1:-}" = "--init" ]; then for f in $(files); do setseen $f $(wc -l < $f); done; echo "init: $(files | wc -l) files"; exit 0; fi
MAX=${1:-90}
running() {  # evals with an up line, no agent exit, no FAILED / STOPPED
  local f n
  for f in $PRUNE_OUT/status/eval_*.status; do
    [ -e "$f" ] || continue
    grep -q "^up " $f && ! grep -qE "^agent exit|FAILED|STOPPED" $f && { n=${f##*/eval_}; echo ${n%.status}; }
  done
}
snapshot() {
  local n g
  for n in $(running); do
    g=$(grep -oE "^start [0-9:]+ GPU[0-9]" $PRUNE_OUT/status/eval_$n.status | grep -oE "[0-9]$")
    echo "$n: $(grep 'generation throughput' $PRUNE_OUT/logs/vllm_$n.log | tail -1 | grep -oE '[0-9:]{8} .*generation throughput: [0-9.]+ tokens/s, Running: [0-9]+ reqs, Waiting: [0-9]+ reqs, GPU KV cache usage: [0-9.]+%' | sed 's/\[loggers.py:[0-9]*\] Engine 000: //')"
    echo "   games done: $(grep -cE '^\[ *[0-9]+s\]' $PRUNE_OUT/logs/agent_$n.out 2>/dev/null) of 25, errors in agent log: $(grep -ciE 'error|traceback' $PRUNE_OUT/logs/agent_$n.out 2>/dev/null), preemptions: $(curl -s -m 3 localhost:$(port_of $g)/metrics | grep -E '^vllm:num_preemptions_total' | awk '{s+=$2} END {print s+0}')"
  done
  echo "GPUs: $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ' ')"
}
t_end=$(( $(date +%s) + MAX * 60 ))
while :; do
  ev=""
  for f in $(files); do
    s=$(seen $f); s=${s:-0}; n=$(wc -l < $f)
    if [ "$n" -gt "$s" ]; then
      new=$(tail -n +$((s + 1)) $f)
      [[ $f == *prune_chain* ]] || new=$(grep -E "^up |FAILED|^agent exit|^preemptions|^DONE|STOPPED|^recorded|cancelled" <<< "$new")
      [ -n "$new" ] && ev="$ev
== ${f##*/}
$new"
      setseen $f $n
    fi
  done
  for n in $(running); do
    g=$(grep -oE "^start [0-9:]+ GPU[0-9]" $PRUNE_OUT/status/eval_$n.status | grep -oE "[0-9]$")
    if ! curl -sf -m 5 localhost:$(port_of $g)/v1/models > /dev/null; then
      sleep 30
      grep -q "^agent exit" $PRUNE_OUT/status/eval_$n.status || curl -sf -m 5 localhost:$(port_of $g)/v1/models > /dev/null \
        || ev="$ev
== $n: SERVER DOWN mid-run (port $(port_of $g)); log tail:
$(tail -5 $PRUNE_OUT/logs/vllm_$n.log | cut -c1-200)"
    fi
    last=$(grep 'generation throughput' $PRUNE_OUT/logs/vllm_$n.log | tail -1 | grep -oE '[0-9]{2}-[0-9]{2} [0-9:]{8}' | head -1)
    if [ -n "$last" ] && [ $(( $(date +%s) - $(date -d "$(date +%Y)-$last" +%s) )) -gt 900 ]; then
      ev="$ev
== $n: no throughput line since $last (hung harness?); agent log tail:
$(tail -3 $PRUNE_OUT/logs/agent_$n.out | cut -c1-200)"
    fi
  done
  if [ -n "$ev" ]; then date +%T; echo "$ev"; echo "-- snapshot"; snapshot; exit 0; fi
  if [ $(date +%s) -ge $t_end ]; then echo "$(date +%T) heartbeat, no events"; snapshot; exit 0; fi
  sleep 60
done
