#!/usr/bin/env bash
# jobs/game_stats.sh NAME GPU REQDIR [REQDIR ...]: per-game router statistics - an unpruned server with dev-router-stats
# (dumping every 2 s) replays the recorded requests one game at a time (tools/replay_games.py) ->
# $PRUNE_OUT/games/NAME/game_<game>.pt (+ replay.json); the server is stopped at the end. ~40M prompt tokens for the
# requests of one eval run recorded every 10th: ~0.5-1 h. Status: $PRUNE_OUT/status/games_NAME.status.
# PRUNE_MASK=MASK.json: replay on a server pruned with MASK (the recordings of a pruned step's eval; the per-game
# files then have the pruned model's columns - masks.py --prev maps them back).
set -uo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/prune_env.sh"
NAME=${1:?NAME} G=${2:?GPU}; shift 2
[ $# -gt 0 ] || { echo "usage: game_stats.sh NAME GPU REQDIR [REQDIR ...]"; exit 1; }
OUT=$PRUNE_OUT/games/$NAME ST=$PRUNE_OUT/status/games_$NAME.status
mkdir -p $OUT
echo "start $(date +%T) GPU$G: $*" > $ST
py $PRUNE_DIR/tools/replay_games.py --list "$@" >> $ST 2>&1
if ! up=$(PRUNE_STATS=$OUT/server_stats.pt PRUNE_STATS_EVERY=2 start_server games_$NAME $G); then
  echo "FAILED server $(date +%T)" >> $ST; stop_server $G; exit 1
fi
echo "up $(date +%T) $up" >> $ST
py $PRUNE_DIR/tools/replay_games.py --url http://127.0.0.1:$(port_of $G) --stats-file $OUT/server_stats.pt --out $OUT "$@" \
  >> $ST 2>&1
echo "replay exit $? $(date +%T)" >> $ST
stop_server $G
echo "DONE $(date +%T)" >> $ST
