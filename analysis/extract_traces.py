"""Compact per-call timelines of agent runs, for analysis/sim.py and analysis/budget_curve.py.
Standard library only (runs on the cluster's login node).

    python3 analysis/extract_traces.py RUNS_DIR "h[5-9]*" > outputs/sim/traces.json
    ssh cluster-login 'python3 - ~/src/arcagi3/runs "h[5-9]*"' < analysis/extract_traces.py \
        > outputs/sim/traces.json

Per run (a directory with config.json and one <game>.jsonl per game): its gate, pool and
temperature, and per game the calls [work, level, actions, trim_before, prompt_tokens,
completion_tokens, seconds, restart_before] plus the end record. A notes turn's or a restart's
last turn's work goes to the next call; a level restart (loop.py) is a break like a trim.
"""

import glob
import json
import os
import sys

runs_dir, pattern = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "*"
out = {}
for d in sorted(glob.glob(os.path.join(os.path.expanduser(runs_dir), pattern))):
    run = os.path.basename(d)
    if "dfr" in run or not os.path.exists(f"{d}/config.json"):
        continue
    with open(f"{d}/config.json") as f:
        cfg = json.load(f)
    games = {}
    for path in sorted(glob.glob(f"{d}/*.jsonl")):
        calls, end, trim, restart, extra = [], None, False, False, 0.0
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                t = r.get("type")
                if t == "llm":
                    u = r.get("usage") or {}
                    calls.append(
                        [
                            round((r.get("work") or 0) + extra, 1),
                            None,
                            None,
                            int(trim),
                            u.get("prompt_tokens") or 0,
                            u.get("completion_tokens") or 0,
                            round(r.get("seconds") or 0, 1),
                            int(restart),
                        ]
                    )
                    trim = restart = False
                    extra = 0.0
                elif t == "tool" and calls and "level" in r:
                    calls[-1][1], calls[-1][2] = int(r["level"]), int(r["actions"])
                elif t in ("trim_notes", "restart_reflection"):
                    extra += r.get("work") or 0
                elif t == "trim":
                    trim = True
                elif t == "level_restart" and r.get("reset_played") is not None:
                    trim = restart = True
                elif t == "end":
                    keys = ("levels", "n_levels", "won", "actions", "stop_reason", "work_tokens")
                    end = {k: r.get(k) for k in keys}
        lv = ac = 0
        for c in calls:  # (a call without a tool result keeps the previous state)
            if c[1] is None:
                c[1], c[2] = lv, ac
            lv, ac = c[1], c[2]
        games[os.path.basename(path)[:-6]] = {"calls": calls, "end": end}
    out[run] = {
        "gate": cfg.get("gate"),
        "pool": cfg.get("pool_per_game"),
        "temp": cfg.get("temperature"),
        "games": games,
    }
json.dump(out, sys.stdout, separators=(",", ":"))
