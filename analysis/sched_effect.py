"""What a time policy itself bought in one run: each game of a run cut at the generated tokens the
share scheduler would have given it (default 255k = the median unfinished game of the v4.2 share
evals), scored with the official formula. A game that got more tokens shows the gain from them;
an unfinished game that got fewer cannot be extrapolated (listed apart).

    tar xzf outputs/eval_p/arc3_traces.tgz -C outputs/eval_p
    uv run python analysis/sched_effect.py outputs/eval_p/arc3_traces [255000]

2026-10-04 eval-p (priority): 50.66 actual vs 46.82 at share-like amounts (+3.8); dc22, ft09 and
wa30 ended unwon below 255k (their loss unknown).
"""

import glob
import json
import os
import sys

from sim import game_score


def calls(path: str) -> list:
    out, lv, ac, gen = [], 0, 0, 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["type"] == "llm":
                gen += (r.get("usage") or {}).get("completion_tokens", 0)
                out.append([gen, lv, ac])
            elif r["type"] == "tool" and "level" in r and out:
                out[-1][1], out[-1][2] = int(r["level"]), int(r["actions"])
                lv, ac = out[-1][1], out[-1][2]
    return out


def score_at(g: str, cs: list, cap: float) -> tuple[float, int]:
    la, prev, level = [], 0, 0
    for gen, lv, ac in cs:
        if gen > cap:
            break
        while level < lv:
            la.append(max(1, ac - prev))
            prev = ac
            level += 1
    return game_score(g, la), level


def main() -> None:
    traces = sys.argv[1]
    share = float(sys.argv[2]) if len(sys.argv) > 2 else 255_000
    rows, starved = [], []
    for path in sorted(glob.glob(os.path.join(traces, "*.jsonl"))):
        g = os.path.basename(path)[:4]
        cs = calls(path)
        if not cs:
            continue
        actual, lv = score_at(g, cs, 1e12)
        at, lv2 = score_at(g, cs, share)
        rows.append((g, cs[-1][0], lv, actual, lv2, at))
    for g, gen, lv, actual, lv2, at in sorted(rows, key=lambda r: r[3] - r[5]):
        if actual != at:
            print(
                f"{g}  {gen / 1e3:4.0f}k  actual {lv} lv {actual:5.1f}  at {share / 1e3:.0f}k "
                f"{lv2} lv {at:5.1f}  -> {actual - at:+5.1f}"
            )
        elif gen < share:
            starved.append(f"{g} ({gen / 1e3:.0f}k, {lv} lv)")
    n = len(rows)
    print(
        f"mean actual {sum(r[3] for r in rows) / n:.2f}, at {share / 1e3:.0f}k "
        f"{sum(r[5] for r in rows) / n:.2f} (trace-scored, {n} games)"
    )
    print("under the share amount (finished, or stopped short - unknown):", ", ".join(starved))


if __name__ == "__main__":
    main()
