"""Offline scheduler simulator: replay recorded game traces (work tokens per call, level, actions,
trims) under different slot / budget policies, with common random numbers across policies.

A trace is a function levels(work): giving a game tokens moves it along its trace. Handover at a
trim costs nothing extra (the trim invalidates the KV anyway); elsewhere a re-admission re-prefills
its prompt. Past the end of a trace that did not win, the game is extrapolated as stalled (same
work and actions per call, no level-ups) - conservative for policies that give games more.

    python3 analysis/extract_traces.py RUNS_DIR "h[5-9]*" > outputs/sim/traces.json   (on the cluster)
    uv run python analysis/sim.py --check                     # replay check: share at 290k vs recorded
    uv run python analysis/sim.py --runs h7 --budgets 145000,200000,290000

2026-10-03/04 results: share vs dfr@trim (= gate priority v2) +2.7 / +6.0 at 100k / 145k with 12
290k-runs' traces; with the 4 long (2x) traces +3.4 / +1.8 / +1.6 at 145k / 200k / 290k.
"""

from __future__ import annotations

import argparse
import glob
import heapq
import json
import math
import os
import random
import statistics as st
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACES = Path(os.environ.get("SIM_TRACES", ROOT / "outputs" / "sim" / "traces.json"))
W_PREFILL = 0.056
MAX_ACTIONS = 100_000  # the harness's safety net (1,500 before 2026-10-03)

BASELINES = {}
for f in glob.glob(str(ROOT / "data/environment_files/*/*/metadata.json")):
    m = json.loads(Path(f).read_text(encoding="utf-8"))
    BASELINES[m["game_id"][:4]] = m["baseline_actions"]


def game_score(g: str, level_actions: list[int]) -> float:
    """Official per-game score: level_actions = actions spent on each completed level."""
    base = BASELINES[g]
    n = len(base)
    tw = n * (n + 1) / 2
    tot = mw = 0.0
    for i, a in enumerate(level_actions[:n]):
        s = min(100.0 * (base[i] / a) ** 2, 115.0) if a > 0 else 0.0
        tot += (i + 1) * s
        if s > 0:
            mw += i + 1
    return min(tot / tw, mw / tw * 100)


@dataclass
class Trace:
    game: str
    run: str
    calls: list  # [work, level, actions, trim_before, prompt, completion, seconds]
    won: bool
    capped: bool  # ended on the action cap (cannot continue)
    n_levels: int
    tail_work: float = 0.0
    tail_actions: float = 0.0
    trim_every: int = 40

    def __post_init__(self):
        last = self.calls[-20:]
        self.tail_work = st.mean(c[0] for c in last)
        a0 = self.calls[-21][2] if len(self.calls) > 20 else 0
        self.tail_actions = max(0.0, (self.calls[-1][2] - a0) / len(last))
        trims = sum(c[3] for c in self.calls)
        self.trim_every = max(10, len(self.calls) // (trims + 1))

    def call(self, k: int):
        """(work, level, actions, trim_before, uncached_prompt_share, prompt) of call k (k may run
        past the trace: the stalled extrapolation)."""
        if k < len(self.calls):
            w, lv, ac, tb, pr, comp = self.calls[k][:6]
            return w, lv, ac, tb, pr, max(0.0, w - comp)
        extra = k - len(self.calls) + 1
        lv = self.calls[-1][1]
        ac = min(MAX_ACTIONS, self.calls[-1][2] + round(self.tail_actions * extra))
        pr = self.calls[-1][4]
        return self.tail_work, lv, ac, int(extra % self.trim_every == 0), pr, 0.0

    def finished_at(self, k: int) -> bool:
        """No call k: the game is over (won, or the action cap)."""
        if k < len(self.calls):
            return False
        if self.won or self.capped:
            return True
        return self.call(k - 1)[2] >= MAX_ACTIONS


def load(include=lambda run: True, gates=("share",), open_ends=False):
    """open_ends: a game without an end record (its run was stopped) is a trace that did not win."""
    d = json.loads(TRACES.read_text(encoding="utf-8"))
    by_game: dict[str, list[Trace]] = {}
    for run, v in d.items():
        if v["gate"] not in gates or not include(run):
            continue
        for g, t in v["games"].items():
            if not t["calls"] or not (t["end"] or open_ends):
                continue
            e = t["end"] or {"won": False, "stop_reason": "stopped", "n_levels": None}
            by_game.setdefault(g, []).append(
                Trace(
                    g,
                    run,
                    t["calls"],
                    bool(e["won"]),
                    "actions" in (e["stop_reason"] or ""),
                    e["n_levels"] or len(BASELINES[g]),
                )
            )
    return by_game


# ---- the game state inside a simulation ----------------------------------------------------------
@dataclass
class G:
    idx: int
    tr: Trace
    k: int = 0  # next call
    level: int = 0
    actions: int = 0
    spent: float = 0.0
    tokens_on_level: float = 0.0
    actions_at_level_start: int = 0
    level_actions: list = field(default_factory=list)
    started: bool = False
    done: bool = False
    holding: bool = False
    allot: float = math.inf
    needs_prefill: bool = False  # re-admitted away from a trim: its prompt is re-read
    stints: int = 0

    def apply(self, lv: int, ac: int):
        while self.level < lv:  # level-up(s): the actions up to now go to the finished level
            self.level_actions.append(max(1, ac - self.actions_at_level_start))
            self.actions_at_level_start = ac
            self.level += 1
            self.tokens_on_level = 0.0
        self.actions = ac


TAIL = (0.0, 5.0, 7.0, 8.0)


def dfr_value(g: G, fade: float, floor: float = 0.0, token_scale=62_000.0, action_scale=115.0):
    n = g.tr.n_levels
    cur = min(g.level, n - 1) + 1
    aol = g.actions - g.actions_at_level_start
    eff = (100.0 / (100.0 + aol)) ** 2  # (gate.PriorityParams.human_actions)
    now = cur * eff * 55.0 / (n * (n + 1) / 2)
    tail = TAIL[min(3, n - cur)] * fade
    tol = max(0.0, g.tokens_on_level - floor)
    chance = 0.25 * 0.5 ** ((aol / action_scale) ** 2) + 0.75 * 0.5 ** ((tol / token_scale) ** 2)
    return (now + tail) * chance


def simulate(traces: list[Trace], pool_per_game: float, slots: int, policy: str, **kw) -> dict:
    gs = [G(i, t) for i, t in enumerate(traces)]
    pool = pool_per_game * len(gs)
    left = pool
    free = slots
    heap = []  # (finish clock, seq, game index, work, level, actions)
    seq = 0
    clock = 0.0
    handover = kw.get("handover", "trim")  # trim / never
    floor_share = kw.get("floor", 0.0)  # (dfr) no token decay on a level before this x fair share
    stop_level_tokens = kw.get("stop_level_tokens", math.inf)  # (stopstuck)

    def fair_share():
        held = sum(max(0.0, x.allot - x.spent) for x in gs if x.holding)
        waiting = sum(1 for x in gs if not x.started) + 1
        return max(0.0, (left - held) / waiting)

    def pick():
        cands = [x for x in gs if not x.done and not x.holding]
        if not cands:
            return None
        if policy in ("share", "stopstuck", "share_reuse"):
            un = [x for x in cands if not x.started]
            return un[0] if un else None
        un = [x for x in cands if not x.started]
        if un:
            return un[0]
        fade = min(1.0, max(0.0, left / pool) / 0.2)
        fl = floor_share * pool_per_game
        return max(cands, key=lambda x: (dfr_value(x, fade, fl), -x.idx))

    def start_call(g: G) -> bool:
        nonlocal left, seq
        if left <= 0 or g.tr.finished_at(g.k):
            return False
        if policy in ("share", "stopstuck", "share_reuse") and g.spent >= g.allot:
            return False
        w, lv, ac, tb, pr, unc = g.tr.call(g.k)
        if g.needs_prefill and not tb:
            w += max(0.0, W_PREFILL * pr - unc)  # its prompt is not in the KV any more
        g.needs_prefill = False
        left -= w
        heapq.heappush(heap, (clock + w, seq, g.idx, w, lv, ac))
        seq += 1
        return True

    def admit():
        nonlocal free
        while free > 0:
            g = pick()
            if g is None:
                return
            if not g.started:
                g.started = True
                if policy in ("share", "stopstuck", "share_reuse"):
                    g.allot = fair_share()
            g.holding = True
            free -= 1
            g.stints += 1
            if not start_call(g):
                release(g, finished=True)

    def release(g: G, finished: bool):
        nonlocal free
        g.holding = False
        free += 1
        if finished:
            g.done = True
            if policy == "share_reuse" and all(x.started for x in gs):
                rest = max(0.0, g.allot - g.spent) if g.allot < math.inf else 0.0
                run = [x for x in gs if x.holding]
                for x in run:
                    x.allot += rest / len(run)

    admit()
    while heap:
        clock, _, i, w, lv, ac = heapq.heappop(heap)
        g = gs[i]
        g.spent += w
        g.tokens_on_level += w
        g.apply(lv, ac)
        g.k += 1
        if g.tr.finished_at(g.k) or left <= 0:
            release(g, finished=True)
            admit()
            continue
        nxt_trim = g.tr.call(g.k)[3]
        if policy == "stopstuck" and nxt_trim and g.tokens_on_level > stop_level_tokens:
            release(g, finished=True)  # stuck on this level: its rest goes back to the pool
            admit()
            continue
        if policy == "dfr" and handover == "trim" and nxt_trim:
            release(g, finished=False)  # a natural break: the slot goes to the best game
            admit()  # (if g wins it back, admit() starts its next call)
            continue
        if not start_call(g):
            release(g, finished=True)
            admit()
    scores = [game_score(g.tr.game, g.level_actions) for g in gs]
    return {
        "score": st.mean(scores),
        "levels": sum(g.level for g in gs),
        "wins": sum(1 for g in gs if g.level >= g.tr.n_levels),
        "spent": [g.spent for g in gs],
        "per_game": {g.tr.game: (g.level, round(g.spent)) for g in gs},
        "unused": left,
    }


def check():
    """Each run replayed under share at 290k reproduces its own recorded score (within ~1)."""
    by_game = load()
    games = sorted(by_game)
    print(
        "traces per game:",
        {g: len(v) for g, v in list(by_game.items())[:3]},
        "...",
        len(games),
        "games",
    )
    print(
        "trims per trace (mean):",
        round(st.mean(sum(c[3] for c in t.calls) for v in by_game.values() for t in v), 2),
        " calls per trace:",
        round(st.mean(len(t.calls) for v in by_game.values() for t in v)),
    )
    # sanity: each run replayed under share at its own budget reproduces its own score
    runs = sorted({t.run for v in by_game.values() for t in v})
    for run in runs:
        tr = [
            next(t for t in by_game[g] if t.run == run)
            for g in games
            if any(t.run == run for t in by_game[g])
        ]
        r = simulate(tr, 290_000, 14, "share")
        full = st.mean(game_score(t.game, levels_actions(t)) for t in tr)
        print(
            f"  {run[:12]:12s} recorded {full:5.1f}  replayed(share, 290k) {r['score']:5.1f}  levels {r['levels']}"
        )


def levels_actions(t: Trace) -> list[int]:
    out, prev, lv = [], 0, 0
    for c in t.calls:
        while lv < c[1]:
            out.append(max(1, c[2] - prev))
            prev = c[2]
            lv += 1
    return out


def compare(
    policies: dict,
    budget: float,
    n: int = 300,
    seed: int = 0,
    slots: int = 14,
    include=lambda run: True,
):
    by_game = load(include)
    games = sorted(by_game)
    rng = random.Random(seed)
    res = {k: [] for k in policies}
    for _ in range(n):
        tr = [rng.choice(by_game[g]) for g in games]
        for name, (pol, kw) in policies.items():
            res[name].append(simulate(tr, budget, slots, pol, **kw))
    base = res[next(iter(policies))]
    print(
        f"\nbudget {budget / 1000:.0f}k work tokens/game, {slots} slots, {n} samples (common traces)"
    )
    for name, rs in res.items():
        d = [a["score"] - b["score"] for a, b in zip(rs, base)]
        lv = st.mean(r["levels"] for r in rs)
        wins = st.mean(r["wins"] for r in rs)
        mx = st.mean(max(r["spent"]) for r in rs) / budget
        mn = st.mean(min(r["spent"]) for r in rs) / budget
        print(
            f"  {name:22s} score {st.mean(r['score'] for r in rs):5.2f}  diff {st.mean(d):+5.2f} "
            f"(sd {st.pstdev(d):4.2f})  levels {lv:5.1f}  wins {wins:4.1f}  spent min/max {mn:.2f}/{mx:.2f}x  "
            f"unused {st.mean(r['unused'] for r in rs) / budget / 25:.1%}"
        )
    return res


POLICIES = {
    "share (control)": ("share", {}),
    "share_reuse": ("share_reuse", {}),
    "dfr @trim": ("dfr", {}),
    "dfr @trim floor0.5": ("dfr", {"floor": 0.5}),
}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true", help="replay check instead of a comparison")
    p.add_argument("--runs", default="", help="only runs whose name starts with this (e.g. h7)")
    p.add_argument("--budgets", default="145000,200000,290000", help="work tokens per game")
    p.add_argument("--samples", type=int, default=200)
    a = p.parse_args()
    if a.check:
        check()
        return
    for b in map(int, a.budgets.split(",")):
        compare(POLICIES, b, n=a.samples, include=lambda run: run.startswith(a.runs))


if __name__ == "__main__":
    main()
