"""Progress of the agent runs on the cluster: the active runs (queued / starting / running) and one
line per experiment - the runs of a name with its seed letter (a, b, ...) dropped - with the mean
score, each seed's score and the difference to the control. Standard library only (login node).

    python3 ~/src/arcagi3/cluster/track.py                 # the current series (DEFAULT)
    python3 ~/src/arcagi3/cluster/track.py 'x2*' mM06      # name patterns (fnmatch)
    python3 ~/src/arcagi3/cluster/track.py --all           # every matching run on its own line
    python3 ~/src/arcagi3/cluster/track.py --watch 120     # refresh every 120 s (Ctrl-C ends)

Per run: state, elapsed vs planned minutes (waves x time per game), games started / ended, levels,
the score (final from the job log, else estimated from the traces with the competition formula),
generated tokens, the server's recent tok/s, running requests and KV use. A trace file is re-read
only when it changed, so --watch stays cheap.
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import json
import math
import os
import re
import subprocess
import time

HOME = os.path.expanduser("~")
# (Helios: ARC3_REPO=$SCRATCH/arcagi3/repo - its runs/ links to $SCRATCH/arcagi3/runs)
REPO = os.environ.get("ARC3_REPO") or os.path.join(HOME, "src", "arcagi3")
RUNS = os.path.join(REPO, "runs")
LOGS = os.path.join(RUNS, "logs")  # the jobs' stdout: sbatch -o runs/logs/NAME.log
# the current series: work-token budgets (gate share, 360k a game since 2026-10-15, 290k before), 10 px, 14 x 110k, T 0.6 -
# h5 = H200 (hopper-2), h6 = 2 x H100 (hopper)
DEFAULT = ["h5*", "h6*", "h7*", "h8*", "h9*", "hx_*"]  # hx = Helios GH200
CONTROL = "h5ctl"
SEEDS = "abcdef"  # the last letter of a run name

RE_T = re.compile(r'^\{"t": ([0-9.]+), "type": "(\w+)"')
RE_NODE = re.compile(r"^node (\S+) job", re.MULTILINE)
RE_GEN = re.compile(r'"completion_tokens": (\d+)')
RE_TOOL = re.compile(r'"actions": (\d+), "level": (\d+)\}\s*$')
RE_SCORE = re.compile(r"^score ([0-9.]+) over (\d+) games")
RE_UP = re.compile(r"vLLM (?:x\d+ )?up in (\d+)s")  # (eden: "vLLM x1 up in", helios: "vLLM up in")
RE_STATS = re.compile(
    r"Avg generation throughput: ([0-9.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, "
    r"GPU KV cache usage: ([0-9.]+)%"
)

BASELINES = {}
for meta in glob.glob(os.path.join(REPO, "data", "environment_files", "*", "*", "metadata.json")):
    with open(meta) as f:
        m = json.load(f)
    BASELINES[m["game_id"][:4]] = m["baseline_actions"]

_cache = {}  # trace path -> ((size, mtime), parsed)


def game_score(level_actions, baselines):
    """Competition formula: per level min((baseline / actions)^2, 1.15), weighted by level index,
    capped at the weight share of the completed levels."""
    n = len(baselines)
    wsum = n * (n + 1) / 2
    total = done = 0.0
    for i, a in enumerate(level_actions[:n]):
        total += min((baselines[i] / max(a, 1)) ** 2, 1.15) * (i + 1)
        done += i + 1
    return min(total / wsum, done / wsum) if wsum else 0.0


def parse_trace(path):
    st = os.stat(path)
    key = (st.st_size, st.st_mtime)
    hit = _cache.get(path)
    if hit and hit[0] == key:
        return hit[1]
    t0 = t_last = None
    gen = level = 0
    splits = [0]
    ended = False
    with open(path, errors="replace") as f:
        for line in f:
            m = RE_T.match(line)
            if not m:
                continue
            t, kind = float(m.group(1)), m.group(2)
            t0 = t if t0 is None else t0
            t_last = t
            if kind == "llm":
                g = RE_GEN.search(line)
                gen += int(g.group(1)) if g else 0
            elif kind == "tool":
                tm = RE_TOOL.search(line)
                if tm:
                    actions, lv = int(tm.group(1)), int(tm.group(2))
                    while lv > level:  # level-up(s) in this call: the split is the action count
                        level += 1
                        splits.append(actions)
            elif kind == "end":
                ended = True
    per_level = [splits[i + 1] - splits[i] for i in range(len(splits) - 1)]
    game = os.path.basename(path)[:4]
    score = game_score(per_level, BASELINES[game]) if game in BASELINES else 0.0
    out = {"t0": t0, "t_last": t_last, "gen": gen, "levels": level, "score": score, "ended": ended}
    _cache[path] = (key, out)
    return out


def tail(path, nbytes=200_000):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - nbytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def queue():
    """job id -> (state, elapsed, run name from the job's stdout path)."""
    out = {}
    try:
        text = subprocess.run(
            [
                "squeue",
                "-u",
                os.environ.get("USER", ""),
                "-h",
                "-O",
                "JobID:12,State:12,TimeUsed:12,StdOut:300",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return out
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 4:
            path, name = parts[3], os.path.basename(parts[3])[:-4]
            if path.endswith(".log") and ("/runs/logs/" in path or name.startswith("arc3_")):
                name = name.removeprefix("arc3_")  # (jobs submitted before 10-03)
                out[name] = (parts[1], parts[2], parts[0])
    return out


def run_info(name, q):
    info = {
        "name": name,
        "state": "-",
        "elapsed": None,
        "planned": None,
        "cfg": "",
        "games": 0,
        "ended": 0,
        "levels": 0,
        "score": None,
        "final": None,
        "gen": 0,
        "tps": None,
        "running": None,
        "kv": None,
        "node": "",
    }
    if name in q:
        info["state"] = {"PENDING": "queued", "RUNNING": "running"}.get(
            q[name][0], q[name][0].lower()
        )
    log = os.path.join(LOGS, f"{name}.log")
    text = tail(log, 2_000_000) if os.path.exists(log) else ""
    node = RE_NODE.search(text)
    info["node"] = node.group(1) if node else ""
    for line in text.splitlines():
        m = RE_SCORE.match(line)
        if m:
            info["final"] = float(m.group(1))
    if info["final"] is not None:
        info["state"] = "done"
    elif info["state"] == "running" and RE_UP.search(text) is None:
        info["state"] = "starting"  # (the server is loading)
    dirs = sorted(glob.glob(os.path.join(RUNS, f"{name}_agent*")))
    if not dirs and os.path.isfile(os.path.join(RUNS, name, "config.json")):  # (helios: runs/NAME)
        dirs = [os.path.join(RUNS, name)]
    if dirs:
        d = dirs[0]
        try:
            with open(os.path.join(d, "config.json")) as f:
                c = json.load(f)
            conc, ctx = c.get("concurrency", 0), c.get("context_tokens", 0)
            cfg = f"{conc}x{ctx // 1000}k"
            if c.get("trim_keep", 0.6) != 0.6:
                cfg += f" keep{c['trim_keep']}"
            if c.get("vision_scale", 8) != 8:
                cfg += f" {c['vision_scale']}px"
            if c.get("text_frames"):
                cfg += " +text"
            if c.get("gate"):
                cfg += f" {c['gate']}"
                if c["gate"] == "priority":  # (v1: 4,096-token turns; v2: a turn ends at a trim)
                    cfg += f"(q{c['quantum'] / 1000:.0f}k)" if c.get("quantum") else "(@trim)"
            if c.get("pool_per_game") or c.get("max_work_tokens"):
                cfg += f" {(c.get('pool_per_game') or c['max_work_tokens']) / 1000:.0f}k/game"
            if c.get("report", "exact") != "exact":
                cfg += f" report={c['report']}"
            if c.get("python_act"):
                cfg += " +pyact"
            if c.get("keep_defs"):
                cfg += " +keep"
            if c.get("no_notes"):
                cfg += " +nonotes"
            if c.get("consolidate_notes"):
                cfg += " +consolidate"
            if c.get("final_feedback"):
                cfg += " +fb"
            cfg += f" T{c.get('temperature', 1.0)}"
            info["cfg"] = cfg
            n_games = len(c.get("games") or [])
            if conc and c.get("max_seconds"):
                info["planned"] = math.ceil(n_games / conc) * c["max_seconds"] / 60
        except (OSError, ValueError, KeyError):
            pass
        games = [parse_trace(p) for p in glob.glob(os.path.join(d, "*.jsonl"))]
        games = [g for g in games if g["t0"]]
        if games:
            t0 = min(g["t0"] for g in games)
            t_end = max(g["t_last"] for g in games)
            info["elapsed"] = ((t_end if info["final"] is not None else time.time()) - t0) / 60
            info["games"] = len(games)
            info["ended"] = sum(g["ended"] for g in games)
            info["levels"] = sum(g["levels"] for g in games)
            info["gen"] = sum(g["gen"] for g in games)
            n = len(BASELINES) or 25
            info["score"] = 100 * sum(g["score"] for g in games) / max(n, len(games))
            if info["final"] == 0.0 and info["levels"]:
                # (ONLY_RESET_LEVELS=true runs, h7* / h8*: the offline scorecard never registered
                # them and printed 0.00 - the traces have the score)
                info["final"], info["final_src"] = round(info["score"], 2), "trace"
            if info["state"] == "-":  # not queued, no final score: it ended without one
                info["state"] = "stopped"
    if info["state"] in ("running", "starting"):
        vlog = os.path.join(RUNS, f"vllm_{name}_0.log")
        if not os.path.exists(vlog):  # (helios_agent.sbatch)
            vlog = os.path.join(LOGS, f"vllm_{name}.log")
        for m in RE_STATS.finditer(tail(vlog, 400_000)):
            info["tps"], info["running"], info["kv"] = (
                float(m.group(1)),
                int(m.group(2)),
                float(m.group(4)),
            )
    return info


def fmt(v, spec, none="-"):
    return none if v is None else format(v, spec)


def score_of(r):
    """The final score if the run is done, else the current estimate; '*' marks an estimate,
    't' a final score taken from the traces (the run's scorecard printed none)."""
    if r["final"] is not None:
        return r["final"], "t" if r.get("final_src") == "trace" else ""
    return r["score"], "*"


def report(patterns, show_all=False):
    q = queue()
    names = set()
    for p in patterns:
        names |= {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(LOGS, f"{p}.log"))}
        names |= {n for n in q if fnmatch.fnmatch(n, p)}
    rows = [run_info(n, q) for n in sorted(names)]
    print(
        f"{time.strftime('%Y-%m-%d %H:%M:%S')}  queue: "
        f"{sum(s[0] == 'RUNNING' for s in q.values())} running, {sum(s[0] == 'PENDING' for s in q.values())} pending"
    )
    active = (
        rows if show_all else [r for r in rows if r["state"] in ("queued", "starting", "running")]
    )
    if active:
        head = (
            f"{'run':12s} {'state':8s} {'min':>9s} {'node':9s} {'games':>7s} {'lv':>4s} "
            f"{'score':>6s} {'final':>6s} {'Mtok':>5s} {'tok/s':>6s} {'run/KV':>8s}"
        )
        print(head)
        print("-" * len(head))
        for r in active:
            mins = f"{fmt(r['elapsed'], '.0f')}/{fmt(r['planned'], '.0f')}"
            games = f"{r['ended']}/{r['games']}" if r["games"] else "-"
            live = f"{r['running']}/{r['kv']:.0f}%" if r["kv"] is not None else "-"
            print(
                f"{r['name']:12s} {r['state']:8s} {mins:>9s} {r['node']:9s} {games:>7s} {r['levels']:4d} "
                f"{fmt(r['score'], '6.1f')} {fmt(r['final'], '6.2f')} {r['gen'] / 1e6:5.2f} "
                f"{fmt(r['tps'], '6.0f')} {live:>8s}"
            )
    # experiments: the runs of a name without its seed letter (final if done, else the estimate)
    groups = {}
    for r in rows:
        key = r["name"][:-1] if r["name"][-1] in SEEDS else r["name"]
        groups.setdefault(key, []).append(r)

    def mean(rs):
        vals = [score_of(r)[0] for r in rs if score_of(r)[0] is not None]
        return (sum(vals) / len(vals)) if vals else None

    cm = mean(groups[CONTROL]) if CONTROL in groups else None
    lines = []
    for exp, rs in sorted(groups.items()):
        m = mean(rs)
        if m is None:
            continue
        done = all(r["final"] is not None for r in rs)
        seeds = " ".join(f"{s:.1f}{star}" for s, star in map(score_of, rs) if s is not None)
        delta = f"{m - cm:+6.1f}" if cm is not None and exp != CONTROL else "      "
        cfg = rs[0]["cfg"] + (f" @{rs[0]['node']}" if rs[0]["node"] else "")
        levels = sum(r["levels"] for r in rs) / len(rs)
        lines.append(
            f"  {exp:10s} {m:6.2f}{' ' if done else '*'} {delta}  {levels:5.1f} lv  [{seeds}]  {cfg}"
        )
    if lines:
        print(
            f"\nexperiments: mean score, vs {CONTROL}, levels, [seeds] (* = still running, t = scored from the traces), config"
        )
        print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("patterns", nargs="*", default=DEFAULT, help="run name patterns (fnmatch)")
    p.add_argument(
        "--all", action="store_true", help="every matching run, not only the active ones"
    )
    p.add_argument("--watch", type=int, default=0, help="refresh every N seconds")
    a = p.parse_args()
    while True:
        if a.watch:
            print("\033[2J\033[H", end="")
        report(a.patterns, a.all)
        if not a.watch:
            break
        time.sleep(max(30, a.watch))


if __name__ == "__main__":
    main()
