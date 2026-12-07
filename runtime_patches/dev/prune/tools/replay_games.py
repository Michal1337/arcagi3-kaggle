"""replay_games.py: per-game router statistics, by replaying recorded eval requests through a dev-router-stats server.

    python3 replay_games.py --list REQDIR [REQDIR ...]
    python3 replay_games.py --url http://127.0.0.1:PORT --stats-file STATS.pt --out DIR REQDIR [REQDIR ...]

REQDIR: record_proxy.py output (one JSON per recorded chat request: {"body", "usage", "message", ...}; eval.sh
RECORD_EVERY=N records every N-th request). The game of a request is its harness session tag:
body.vllm_xargs.arc_session = "<game>-<run id>". Requests are replayed one at a time, per game, each game's sessions in
recording order, as prompts only (max_tokens 1, the session tag dropped). With the server's prefix cache on, each
request computes only the tokens added since the previous one of its session, so every token of the game is routed
~once (a context trim re-routes what it keeps; the shared system prompt goes to the first game replayed).
The server must write its stats often (ARC3_ROUTER_STATS_EVERY=2, jobs/game_stats.sh sets it): after a game, the first
dump newer than its last reply is read, and the difference to the previous dump is saved as DIR/game_<game>.pt in the
stats format (rstats.py) - the input of cv_games.py and of masks.py --games. DIR/replay.json: games, requests, tokens.
--list only groups and counts (no server)."""
import argparse
import collections
import glob
import json
import os
import sys
import time

import requests
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rstats as R  # noqa: E402


def collect(dirs):
    """{game: [(session, [paths in order])]}"""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            try:
                rec = json.load(open(f))
            except (OSError, ValueError):
                continue
            sess = ((rec.get("body") or {}).get("vllm_xargs") or {}).get("arc_session") or "unknown-0"
            if (rec.get("body") or {}).get("max_tokens") == 1:
                continue  # (the harness's release calls)
            by[sess.split("-")[0]][f"{d}:{sess}"].append(f)
    return {g: sorted(s.items()) for g, s in sorted(by.items())}


def wait_dump(path, after, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if os.path.exists(path) and os.stat(path).st_mtime > after:
            try:
                return R.load_file(path)
            except Exception:  # noqa: BLE001 (caught mid-replace: retry)
                pass
        time.sleep(0.5)
    raise TimeoutError(f"no stats dump newer than {after} in {timeout} s: is ARC3_ROUTER_STATS_EVERY small?")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="+")
    p.add_argument("--list", action="store_true")
    p.add_argument("--url")
    p.add_argument("--stats-file")
    p.add_argument("--out")
    p.add_argument("--timeout", type=float, default=1800)
    a = p.parse_args()
    games = collect(a.dirs)
    tok = {g: sum((json.load(open(f)).get("usage") or {}).get("prompt_tokens", 0) for _, fs in ss for f in fs[-1:])
           for g, ss in games.items()}
    print(f"{len(games)} games, {sum(len(fs) for ss in games.values() for _, fs in ss)} requests")
    for g, ss in games.items():
        print(f"  {g}: {len(ss)} session(s), {sum(len(fs) for _, fs in ss)} requests, last prompt ~{tok[g]} tokens")
    if a.list:
        return
    os.makedirs(a.out, exist_ok=True)
    prev = wait_dump(a.stats_file, 0)
    log = {"games": {}, "dirs": a.dirs}
    for g, ss in games.items():
        sent, failed, t_last = 0, 0, time.time()
        for _, files in ss:
            for f in files:
                body = dict(json.load(open(f))["body"])
                body.pop("vllm_xargs", None)
                body.update(max_tokens=1, stream=False)
                try:
                    r = requests.post(f"{a.url}/v1/chat/completions", json=body, timeout=a.timeout)
                    r.raise_for_status()
                    sent += 1
                except requests.RequestException as e:
                    failed += 1
                    print(f"  {g} {os.path.basename(f)}: {e}", flush=True)
                t_last = time.time()
        cur = wait_dump(a.stats_file, t_last + 0.5)
        delta = {name: cur["stats"][name] - prev["stats"].get(name, torch.zeros_like(cur["stats"][name]))
                 for name in cur["stats"]}
        torch.save({"t": cur["t"], "game": g, "requests": sent, "stats": delta}, os.path.join(a.out, f"game_{g}.pt"))
        rows = min(R.rows_routed(R.split_layers(delta)[0]).values())
        log["games"][g] = {"requests": sent, "failed": failed, "routed_tokens": rows}
        print(f"  {g}: {sent} requests ({failed} failed), {rows / 1e3:.0f}k routed tokens", flush=True)
        prev = cur
        json.dump(log, open(os.path.join(a.out, "replay.json"), "w"), indent=1)
    print(f"wrote {len(games)} game files to {a.out}")


if __name__ == "__main__":
    main()
