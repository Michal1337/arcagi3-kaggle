"""The models' feedback on the harness (run_agent --final-feedback: one question once a game is over),
collected from agent traces into one markdown file: a section per game with its result and answer.

    uv run python analysis/feedback.py "runs/hx_*/*.jsonl" > feedback.md
"""

import glob
import json
import sys
from pathlib import Path

paths = sorted(p for pattern in sys.argv[1:] for p in glob.glob(pattern))
n = errors = 0
for p in paths:
    with open(p, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if '"type": "feedback"' in line]
    for r in recs:
        n += 1
        run, game = Path(p).parent.name, Path(p).stem
        done = r["n_levels"] if r["stop"] == "won" else r["level"]
        head = f"## {run} / {game}: {done}/{r['n_levels']} levels, {r['stop']}"
        if r.get("error"):
            errors += 1
            print(f"{head}\n\n(no answer: {r['error']})\n")
            continue
        cut = " (cut off: the end of its thinking)" if r.get("finish") == "length" else ""
        print(f"{head}{cut}\n\n{r['text']}\n")
print(f"<!-- {n} answers ({errors} errors) from {len(paths)} traces -->")
