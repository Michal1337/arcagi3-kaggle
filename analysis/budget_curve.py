"""Score vs work-token budget: each run's games cut at budgets (official formula), from
outputs/sim/traces.json (analysis/extract_traces.py).

    uv run python analysis/budget_curve.py h7     # runs whose name starts with h7

2026-10-04, the 4 long runs (580k pool): 290k 47.7 -> full 2x 59.3 = +11.6 points (+24%).
"""

import json
import statistics as st
import sys

from sim import TRACES, game_score

CUTS = [100e3, 145e3, 200e3, 290e3, 400e3, 500e3, 580e3, 1e12]

prefix = sys.argv[1] if len(sys.argv) > 1 else ""
d = json.loads(TRACES.read_text(encoding="utf-8"))
print(
    "run          "
    + " ".join(f"{c / 1e3:>6.0f}k" if c < 1e12 else "   full" for c in CUTS)
    + "   levels@290k / full"
)
for run, v in d.items():
    if not run.startswith(prefix):
        continue
    games = {g: t for g, t in v["games"].items() if t["end"]}
    row, lvs = [], []
    for cut in CUTS:
        scores, levels = [], 0
        for g, t in games.items():
            cum, la, prev, level = 0.0, [], 0, 0
            for c in t["calls"]:
                cum += c[0]
                if cum > cut:
                    break
                while level < c[1]:
                    la.append(max(1, c[2] - prev))
                    prev = c[2]
                    level += 1
            scores.append(game_score(g, la))
            levels += level
        row.append(st.mean(scores))
        lvs.append(levels)
    print(
        f"{run[:12]:12s} "
        + " ".join(f"{x:7.2f}" for x in row)
        + f"   {lvs[3]} / {lvs[-1]}  ({len(games)} games)"
    )
