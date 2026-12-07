"""eval_progress.py NAME [NAME ...]: progress of share-gate eval runs ($PRUNE_RUNS/e2e_NAME): minutes, games ended,
levels, the score (the run's final scorecard once it ended, else the trace estimate, marked *; cluster/track.py's
competition formula), the work-token pool used (25 games x PRUNE_POOL) and the projected end, plus the server's 500 /
400 counts and games that ended on an error. Run with ARC3_REPO=$PRUNE_REPO (track.py finds the runs through it);
plain python3 is enough (no torch)."""
import glob
import json
import os
import sys
import time

REPO = os.environ.get("PRUNE_REPO") or os.environ.get("ARC3_REPO") or os.getcwd()
sys.path.insert(0, os.path.join(REPO, "cluster"))
import track  # noqa: E402

POOL = 25 * float(os.environ.get("PRUNE_POOL", 360000))
LOGS = [os.path.join(os.environ.get("PRUNE_OUT", os.path.expanduser("~/arc3/prune")), "logs"),
        os.path.expanduser("~/arc3/fi071/logs")]


def find(names):
    for d in LOGS:
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p):
                return p
    return None


print(f"{time.strftime('%H:%M:%S')}  {'run':14s} {'min':>4s} {'games':>6s} {'lv':>4s} {'score':>7s} {'pool':>5s} {'ends':>6s}  health")
for name in sys.argv[1:]:
    d = os.path.join(track.RUNS, f"e2e_{name}")
    r = track.run_info(f"e2e_{name}", {})
    work, t0, t1 = 0.0, None, 0.0
    for p in glob.glob(os.path.join(d, "*.jsonl")):
        for line in open(p):
            rec = json.loads(line)
            work += rec.get("work", 0) or 0
            t0 = rec["t"] if t0 is None else min(t0, rec["t"])
            t1 = max(t1, rec["t"])
    if t0 is None:
        print(f"          {name:14s} (no traces yet)")
        continue
    s, mark = track.score_of(r)
    summ = os.path.join(d, "summary.json")
    if os.path.exists(summ):  # the run ended: its scorecard (run_agent's summary.json, the same 0-100 scale)
        s, mark = json.load(open(summ))["score"], ""
    mins = (t1 - t0) / 60
    end = "done" if os.path.exists(summ) else time.strftime("%H:%M", time.localtime(t0 + (t1 - t0) * POOL / max(work, 1)))
    log = find([f"vllm_{name}.log"])
    agent = find([f"agent_{name}.out", f"agent_e2e_{name}.out"])
    txt = open(log, errors="replace").read() if log else ""
    errs = sum(1 for line in open(agent, errors="replace") if "(error" in line) if agent else 0
    print(f"          {name:14s} {mins:4.0f} {r['ended']:>2d}/{r['games']:<3d} {r['levels']:4d} {s:6.2f}{mark:1s} "
          f"{100 * work / POOL:4.0f}% {end:>6s}  500s {txt.count('500 Internal')} 400s {txt.count('400 Bad')} "
          f"game-errors {errs}")
