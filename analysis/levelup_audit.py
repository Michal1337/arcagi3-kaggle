"""Does the model know why it completed a level? For every level-up in agent traces: does the
reasoning of the winning call expect the win, is the next call surprised, how many actions were in
the winning batch; prints samples of each kind.

    uv run python analysis/levelup_audit.py "outputs/eval_p/arc3_traces/*.jsonl" ...

2026-10-04, 371 level-ups (3 Kaggle evals): winning batches median 7 actions (140 with 10+), 5%
framed as a test, 12 of 12 sampled "neither" cases deliberate - wins are planned; stuck levels come
from wrong theories abandoned slowly, not from luck.
"""

import glob
import json
import random
import re
import sys

EXPECT = re.compile(
    r"(should (complete|solve|finish|win|clear)|complete[sd]? the level|this (should|will) "
    r"(win|solve|complete|finish)|\bwin\b|final (move|step|action)|last (move|step|action|piece)|"
    r"goal (reached|achieved)|solves? (it|the level)|finish(es)? the level|level complete)",
    re.IGNORECASE,
)
SURPRISE = re.compile(
    r"(unexpected|surpris|didn'?t expect|did not expect|by accident|accidental|somehow|not sure why|"
    r"unclear why|whoa|wow|interesting!|level (up|completed)\?)",
    re.IGNORECASE,
)
TEST = re.compile(
    r"(let me (just )?try|just try|test(ing)? (whether|if)|see what happens|explor)", re.IGNORECASE
)

rows = []
for p in sorted(p for pattern in sys.argv[1:] for p in glob.glob(pattern)):
    with open(p, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f]
    last_llm, lv = None, 0
    for i, r in enumerate(recs):
        if r["type"] == "llm":
            last_llm = i
        elif r["type"] == "tool" and "level" in r and int(r["level"]) > lv and last_llm is not None:
            lv = int(r["level"])
            before = (recs[last_llm].get("reasoning") or "")[-1500:]
            nxt = next((j for j in range(i + 1, len(recs)) if recs[j]["type"] == "llm"), None)
            after = (recs[nxt].get("reasoning") or "")[:1200] if nxt else ""
            n_act = 0
            for tc in recs[last_llm].get("tool_calls") or []:
                if tc.get("name") == "act":
                    try:
                        n_act += len(json.loads(tc.get("args") or "{}").get("actions") or [])
                    except ValueError:
                        pass
            rows.append(
                {
                    "path": p,
                    "level": lv,
                    "n_act": n_act,
                    "before": before,
                    "after": after,
                    "expect": bool(EXPECT.search(before)),
                    "surprise": bool(SURPRISE.search(after)),
                    "test": bool(TEST.search(before[-500:])),
                }
            )
n = len(rows) or 1
acts = sorted(r["n_act"] for r in rows if r["n_act"] > 0)
print(
    f"{len(rows)} level-ups: expected the win {sum(r['expect'] for r in rows) / n:.0%}, "
    f"surprise after {sum(r['surprise'] for r in rows) / n:.0%}, framed as a test "
    f"{sum(r['test'] for r in rows) / n:.0%}"
)
if acts:
    print(
        f"actions in the winning call: median {acts[len(acts) // 2]}, 1 action {acts.count(1)}, "
        f">=10: {sum(a >= 10 for a in acts)} of {len(acts)}"
    )
random.seed(7)
for r in random.sample(rows, min(6, len(rows))):
    print(f"=== {r['path']} level {r['level']} ({r['n_act']} actions)")
    print("  BEFORE ..." + r["before"][-300:].replace("\n", " "))
    print("  AFTER  " + r["after"][:250].replace("\n", " "))
