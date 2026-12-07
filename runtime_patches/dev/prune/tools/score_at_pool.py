"""score_at_pool.py FRACTIONS NAME [NAME ...]: the trace score estimate of share-gate eval runs at equal shares of their
work-token pool (25 x PRUNE_POOL) - each run's traces cut at the moment its cumulative work reached the fraction and
scored with cluster/track.py's parse_trace formula - so runs at different stages (or started at different times) compare
like for like. FRACTIONS: comma list, e.g. 0.2,0.4,0.6. Run with ARC3_REPO=$PRUNE_REPO; plain python3.
Caveat: one run's score swings by several points (e.g. two identical unpruned runs: 59.4 and 64.0 final, 4.8 apart at
22% of the pool): compare means over >= 2 runs per arm and read early fractions as noise."""
import glob
import json
import os
import sys
import tempfile

REPO = os.environ.get("PRUNE_REPO") or os.environ.get("ARC3_REPO") or os.getcwd()
sys.path.insert(0, os.path.join(REPO, "cluster"))
import track  # noqa: E402

POOL = 25 * float(os.environ.get("PRUNE_POOL", 360000))
fracs = [float(x) for x in sys.argv[1].split(",")]
n_games = len(track.BASELINES) or 25
print(f"{'run':14s} " + " ".join(f"{int(100 * f):>5d}%" for f in fracs))
for name in sys.argv[2:]:
    files = glob.glob(os.path.join(track.RUNS, f"e2e_{name}", "*.jsonl"))
    recs = {p: [json.loads(line) for line in open(p)] for p in files}
    events = sorted((r["t"], r.get("work", 0) or 0) for rs in recs.values() for r in rs if r.get("work"))
    cells = []
    for f in fracs:
        target, acc, cut = f * POOL, 0.0, None
        for t, w in events:
            acc += w
            if acc >= target:
                cut = t
                break
        if cut is None:
            cells.append("     -")
            continue
        total = 0.0
        with tempfile.TemporaryDirectory() as tmp:
            for p, rs in recs.items():
                q = os.path.join(tmp, os.path.basename(p))
                with open(q, "w") as fo:
                    for r in rs:
                        if r["t"] <= cut and r.get("type") != "end":
                            fo.write(json.dumps(r) + "\n")
                g = track.parse_trace(q)
                total += g["score"] if g.get("t0") else 0.0
        cells.append(f"{100 * total / max(n_games, len(files)):6.1f}")
    print(f"{name:14s} " + " ".join(cells))
