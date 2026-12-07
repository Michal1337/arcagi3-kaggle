"""Compact timeline of agent traces: one line per LLM call and per tool result.

python scripts/trace_summary.py runs/<name>            # all games in a run
python scripts/trace_summary.py runs/<name>/ls20.jsonl -n 40 --width 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize(path: Path, last: int, width: int) -> list[str]:
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(raw)
        if r["type"] == "llm":
            u = r.get("usage") or {}
            tools = ",".join(t["name"] for t in r["tool_calls"]) or "-"
            lines.append(
                f"llm#{r['call']:<3} {r['seconds']:6.1f}s in={u.get('prompt_tokens', 0):<6} "
                f"out={u.get('completion_tokens', 0):<5} think={r['reasoning_chars']:<6} "
                f"{r['finish']:<10} tools={tools} {r['content'][:60]!r}"
            )
        elif r["type"] == "tool":
            res = r["result"].replace("\n", " | ")
            lines.append(f"   -> {r['name']:<11} [lvl {r['level'] + 1}, {r['actions']} acts] {res}")
        elif r["type"] == "end":
            lines.append(
                f"END levels {r['levels']}/{r['n_levels']} actions {r['actions']} calls {r['llm_calls']} "
                f"tokens {r['prompt_tokens']}+{r['completion_tokens']} {r['seconds']}s ({r['stop_reason']})"
            )
    return [ln[:width] for ln in lines[-last:]]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("-n", "--last", type=int, default=25)
    p.add_argument("--width", type=int, default=240)
    args = p.parse_args()
    files = sorted(args.path.glob("*.jsonl")) if args.path.is_dir() else [args.path]
    for f in files:
        print(f"== {f.name}")
        for line in summarize(f, args.last, args.width):
            print("  " + line)


if __name__ == "__main__":
    main()
