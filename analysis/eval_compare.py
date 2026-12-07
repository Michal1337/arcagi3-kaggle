"""Per-game comparison of Kaggle eval / commit runs from their notebook logs (the ARC3 per-game
lines and the GATEWAY lines): levels, generated tokens and score per game, and the totals.

    uv run python analysis/eval_compare.py a=outputs/kaggle_eval/a/arcagi3-eval-a.log \
        b=outputs/kaggle_eval/b/arcagi3-eval-b.log p=outputs/eval_p/arcagi3-eval-p.log
"""

import re
import sys
from pathlib import Path

R_GAME = re.compile(
    r"ARC3 (\w{4})-\w+: levels (\d+)/(\d+) actions (\d+) calls (\d+) gen (\d+) (\d+)/(\d+)s \(([^)]*)\)"
)
R_GW = re.compile(r"GATEWAY (\w{4}) levels (\d+)/(\d+) actions (\d+) score ([\d.]+)")
R_TOTAL = re.compile(r"GATEWAY SCORE ([\d.]+)")


def parse(path: str) -> tuple[dict, float | None]:
    txt = Path(path).read_text(encoding="utf-8", errors="replace")
    games: dict = {}
    for m in R_GAME.finditer(txt):
        g, lv, n, _ac, calls, gen, _s, _b, why = m.groups()
        games[g] = {"lv": int(lv), "n": int(n), "calls": int(calls), "gen": int(gen), "why": why}
    for m in R_GW.finditer(txt):
        games.setdefault(m.group(1), {})["score"] = float(m.group(5))
    total = R_TOTAL.search(txt)
    return games, float(total.group(1)) if total else None


def main() -> None:
    runs = {}
    for arg in sys.argv[1:]:
        label, path = arg.split("=", 1) if "=" in arg else (Path(arg).stem, arg)
        runs[label] = parse(path)
    labels = list(runs)
    print("game  | " + " | ".join(f"{k}: lv   gen    sc" for k in labels))
    for g in sorted(set().union(*(r[0] for r in runs.values()))):
        cells = []
        for k in labels:
            r = runs[k][0].get(g, {})
            cells.append(
                f"{r.get('lv', '?')}/{r.get('n', '?')} {r.get('gen', 0) / 1e3:5.0f}k "
                f"{r.get('score', 0):5.1f}"
            )
        print(f"{g:5s} | " + " | ".join(cells))
    for k in labels:
        games, total = runs[k]
        gen = sum(v.get("gen", 0) for v in games.values()) / 1e6
        lv = sum(v.get("lv", 0) for v in games.values())
        wins = sum(1 for v in games.values() if v.get("lv") and v.get("lv") == v.get("n"))
        print(f"{k}: GATEWAY {total}  levels {lv}  wins {wins}  generated {gen:.2f}M")


if __name__ == "__main__":
    main()
