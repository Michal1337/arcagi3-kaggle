"""How the notes tool is used, reconstructed from agent traces (every notes call is logged with
its arguments): appends vs rewrites, appended corrections, final size; the largest notes.

    uv run python analysis/notes_audit.py "outputs/eval_p/arc3_traces/*.jsonl" ...

2026-10-04, 75 Kaggle eval games: 534 appends vs 3 rewrites (72 games never rewrote), 39 appended
corrections (the wrong claim stays above), final size median 5k chars (2x runs: up to 29k).
"""

import collections
import glob
import json
import re
import statistics as st
import sys

CORRECTION = re.compile(
    r"\b(wrong|incorrect|correction|corrected|actually|disproved|not true|mistake|misread|retract|"
    r"scratch that|was false|update[d]?:)\b",
    re.IGNORECASE,
)

paths = sorted(p for pattern in sys.argv[1:] for p in glob.glob(pattern))
agg = collections.Counter()
sizes, per_game = [], []
for p in paths:
    notes, adds, rewrites, corrections = "", 0, 0, 0
    with open(p, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["type"] != "llm" and r["type"] != "consolidate":
                continue
            for tc in r.get("tool_calls") or []:
                if not isinstance(tc, dict) or tc.get("name") != "notes":
                    continue
                try:
                    a = json.loads(tc.get("args") or "{}")
                except ValueError:
                    continue
                if a.get("text") is not None:
                    rewrites += 1
                    notes = a["text"]
                if a.get("add"):
                    adds += 1
                    notes = (notes + "\n" + a["add"]).strip()
                    corrections += bool(CORRECTION.search(a["add"]))
    per_game.append((p, adds, rewrites, corrections, len(notes)))
    agg.update(adds=adds, rewrites=rewrites, corrections=corrections, games=1)
    agg["never_rewrote"] += rewrites == 0
    sizes.append(len(notes))
print(dict(agg))
if sizes:
    print(
        f"final notes chars: median {st.median(sizes):.0f}, mean {st.mean(sizes):.0f}, max {max(sizes)}"
    )
for p, adds, rewrites, corrections, size in sorted(per_game, key=lambda x: -x[4])[:8]:
    print(f"  {size:6d} chars  adds {adds:3d}  rewrites {rewrites}  corrections {corrections}  {p}")
