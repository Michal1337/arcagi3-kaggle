"""The priority gate's value function on replayed games (2026-11-02, user: "We literally have 50m tokens, for 110 games,
surely there is a good way to use them. a last level of 6 level games is worth much more to spend even 500k tokens
on instead of same random 1st level of 10 level game").

The Kaggle rerun's shape: N games (default 110, drawn from the traces' games in turn, each a random run's trace of
it), S slots (38), a pool of work tokens (the time left at the gate's throughput). Policy "priority" as gate.py has
it: a game not started yet first, else the highest value; a game keeps its slot until its next context trim. The
value functions below get the game's state (sim.G) and differ only in how they weigh it.

Past the end of a recorded trace that did not win (a local run's per-game pool ran out), the game goes on in another
run's trace of the same game - from where that run had spent as many work tokens on the same level (it lasted longer
there) - and is extrapolated as stalled (sim.py) only when no run lasted longer on that level: the data's own
continuation instead of a guess. Common random traces across value functions; scores by sim.game_score.

    python3 analysis/extract_traces.py ~/arc3/runs "e2e_*" > outputs/sim/traces.json
    python3 analysis/sim_gate.py --runs e2e_b0,e2e_s1,... --budgets 455000,510000 --samples 100
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import math
import random
import statistics as st

from sim import BASELINES, W_PREFILL, G, Trace, game_score, load
from sim import simulate as simulate_share
from arcagi3.agent.gate import level_weight

H_ACTIONS = st.median(a for base in BASELINES.values() for a in base)  # a typical level's human actions


def gauss(t: float, scale: float = 128_000.0) -> float:
    return 0.5 ** ((t / scale) ** 2)


def actions_on_level(g: G) -> int:
    return g.actions - g.actions_at_level_start


def cur_weight(g: G) -> float:
    n = max(1, g.tr.n_levels)
    return level_weight(n, min(g.level, n - 1) + 1)


def gate_now(g: G) -> float:
    return cur_weight(g) * gauss(g.tokens_on_level)


def rem_weight(g: G) -> float:
    """The game's score still to win: this level's weight and the later levels'."""
    n = max(1, g.tr.n_levels)
    cur = min(g.level, n - 1) + 1
    return (n * (n + 1) / 2 - cur * (cur - 1) / 2) / (n * (n + 1) / 2)


# (recorded restarts: the rst150 runs, 2026-11-02 - 2 restarts a level at 150k generated) g.tokens_on_level = all the
# work on the level, restarts included; g.att = the work since the level's start or its last restart. The harness's gate
# today resets its count at a restart (Gate.level_restart) = "gate now" on g.att. User: "i dont really like this chance
# term, try also without it, only level value and tokens" -> the weight / tokens forms
RST_POLICIES = {
    "gate now (gauss on attempt)": (lambda g: cur_weight(g) * gauss(g.att), {}),
    "gauss on level (no reset)": (gate_now, {}),
    "gauss on level + floor 0.07": (lambda g: cur_weight(g) * max(gauss(g.tokens_on_level), 0.07), {}),
    "weight only": (cur_weight, {}),
    "weight / (level + 25k)": (lambda g: cur_weight(g) / (g.tokens_on_level + 25_000.0), {}),
    "weight / (level + 50k)": (lambda g: cur_weight(g) / (g.tokens_on_level + 50_000.0), {}),
    "weight / (level + 100k)": (lambda g: cur_weight(g) / (g.tokens_on_level + 100_000.0), {}),
    "weight / (attempt + 50k)": (lambda g: cur_weight(g) / (g.att + 50_000.0), {}),
    "remaining / (level + 25k)": (lambda g: rem_weight(g) / (g.tokens_on_level + 25_000.0), {}),
    "remaining / (level + 50k)": (lambda g: rem_weight(g) / (g.tokens_on_level + 50_000.0), {}),
    "remaining / (level + 75k)": (lambda g: rem_weight(g) / (g.tokens_on_level + 75_000.0), {}),
    "remaining / (level + 100k)": (lambda g: rem_weight(g) / (g.tokens_on_level + 100_000.0), {}),
    "(level + half later) / (level + 50k)": (lambda g: (cur_weight(g) + 0.5 * (rem_weight(g) - cur_weight(g))) / (g.tokens_on_level + 50_000.0), {}),
    "remaining / (level + 50k)^2": (lambda g: rem_weight(g) / ((g.tokens_on_level + 50_000.0) / 50_000.0) ** 2, {}),
}


# name: (value function, simulate() options). TRIAGE (user 2026-11-02: "first give all lvl1s about 100k tokens and if they
# dont solve the 1st level, just discard those games, and then work on the ones that passed"): discard_l1 = a game
# still on level 1 after that many work tokens is dropped (its slot and the rest of the pool go to the others);
# phase1 = games on level 1 under that mark get the slots before every other game; level_cap = the same drop on any
# level (the hard cap of a stuck level)
POLICIES = {
    "gate now (gauss 128k)": (gate_now, {}),
    "exp 135k (data fit)": (lambda g: cur_weight(g) * 0.5 ** (g.tokens_on_level / 135_000.0), {}),
    "no decay": (cur_weight, {}),
    "triage L1 50k": (gate_now, {"discard_l1": 50_000.0}),
    "triage L1 100k": (gate_now, {"discard_l1": 100_000.0}),
    "triage L1 150k": (gate_now, {"discard_l1": 150_000.0}),
    "triage L1 100k, L1 first": (gate_now, {"discard_l1": 100_000.0, "phase1": True}),
    "cap every level 200k": (gate_now, {"level_cap": 200_000.0}),
    "cap every level 300k": (gate_now, {"level_cap": 300_000.0}),
    # LEVEL RESTARTS (loop.py; user 2026-11-02: "we waste them on stuck runs instead of restarting them"): a game with
    # restart_at work tokens on its level starts it over - another run's attempt at the level from its start (a fresh
    # attempt on record), the actions so far and the RESET still on the level, the restored context prefilled, the
    # slot handed over, the level's value fresh (Gate.level_restart); at most restart_max times a level
    "restart 100k (max 2)": (gate_now, {"restart_at": 100_000.0}),
    "restart 150k (max 2)": (gate_now, {"restart_at": 150_000.0}),
    "restart 200k (max 2)": (gate_now, {"restart_at": 200_000.0}),
    "restart 150k (max 4)": (gate_now, {"restart_at": 150_000.0, "restart_max": 4}),
}
PICK = ["gate now (gauss 128k)", "exp 135k (data fit)", "restart 100k (max 2)", "restart 150k (max 2)",
        "restart 200k (max 2)", "restart 150k (max 4)"]
POLICIES.update(RST_POLICIES)
# the user's plan (2026-11-02): a pass over every game's level 1 first (up to the first restart, ~135k generated =
# 151k work, or a shorter one), then the games that progress - the current level's weight rises with the level
L1_PASS = 151_000.0
POLICIES.update({
    "L1 pass then gauss on level": (gate_now, {"l1_pass": L1_PASS}),
    "L1 pass 60k then gauss on level": (gate_now, {"l1_pass": 67_000.0}),
    "L1 pass then weight / (level + 50k)": (lambda g: cur_weight(g) / (g.tokens_on_level + 50_000.0),
                                             {"l1_pass": L1_PASS}),
    "L1 pass then weight only": (cur_weight, {"l1_pass": L1_PASS}),
})


def prep(tr) -> None:
    """tr.pre[k] = (level, work on that level, actions) before call k."""
    if hasattr(tr, "pre"):
        return
    pre, lv, on, ac = [], 0, 0.0, 0
    for c in tr.calls:
        pre.append((lv, on, ac))
        on = 0.0 if c[1] > lv else on + c[0]
        lv, ac = c[1], c[2]
    tr.pre = pre


def splice(g: G, by_game: dict, rng: random.Random) -> bool:
    """g is past its trace's end without a win: go on in another trace of its game, from the first call there that
    started on g's level with at least g's tokens on it. False: no trace lasted longer on that level."""
    if getattr(g.tr, "hard", False):  # (a stuck game: no other trace of it gets it out)
        return False
    cands = []
    for tr in by_game[g.tr.game]:
        if tr is g.tr:
            continue
        prep(tr)
        mine = g.tokens_on_level - g.on_shift  # (the level's work as g's trace counts it: since a simulated restart)
        k = next((k for k, (lv, on, _) in enumerate(tr.pre) if lv == g.level and on >= mine), None)
        if k is not None:
            cands.append((tr, k))
    if not cands:
        return False
    tr, k = rng.choice(cands)
    g.act_off = g.actions - tr.pre[k][2]
    g.tr, g.k = tr, k
    g.on_shift = g.tokens_on_level - tr.pre[k][1]
    g.spliced += 1
    return True


def restart(g: G, by_game: dict, rng: random.Random) -> bool:
    """(level restarts) g starts its level over: another run's trace of its game from the start of the same level (the
    first call there on that level). False: no other run reached the level."""
    if getattr(g.tr, "hard", False):
        return False
    cands = []
    for tr in by_game[g.tr.game]:
        if tr is g.tr or tr is g.tr0:
            continue
        k = next((k for k, (lv, on, _) in enumerate(tr.pre) if lv == g.level and on == 0.0), None)
        if k is not None:
            cands.append((tr, k))
    if not cands:
        return False
    tr, k = rng.choice(cands)
    g.act_off = g.actions + 1 - tr.pre[k][2]  # (+1: the RESET)
    # (the level's work goes on counting, as in the harness; the new trace's own count starts at its level start)
    g.tr, g.k, g.att, g.on_shift, g.nosplice = tr, k, 0.0, g.tokens_on_level, -1
    g.extra = W_PREFILL * tr.calls[k][4]  # its first call reads the restored context again
    g.restarts += 1
    return True


def simulate(traces, budget_per_game: float, slots: int, value, by_game: dict, seed: int = 0,
             tail_hazard: float = 0.0, discard_l1: float = 0.0, phase1: bool = False, level_cap: float = 0.0,
             restart_at: float = 0.0, restart_max: int = 2, restart_trim: bool = False, l1_pass: float = 0.0) -> dict:
    """restart_at: simulated level restarts after that much work in an attempt (restart_trim: only where its trace
    trims next - loop.py does them in a trim's place). l1_pass: games on level 1 with less work on it get the slots
    before every other game (user 2026-11-02: "start with the pass over all level 1s, but after that we should heavily
    grind what is progressing")."""
    rng = random.Random(seed)
    gs = [G(i, t) for i, t in enumerate(traces)]
    for g in gs:
        g.act_off, g.spliced, g.nosplice, g.stalled, g.dropped = 0, 0, -1, 0.0, False
        g.tr0, g.extra, g.restarts, g.rlevel, g.rcount = g.tr, 0.0, 0, -1, 0
        g.att, g.deep, g.deep1, g.rec = 0.0, 0.0, 0.0, 0  # (attempt work, work past 150k on a level / on level 1, recorded restarts)
        g.on_shift = 0.0  # the level's work before its trace's own count began (simulated restart, splice)
    pool = left = budget_per_game * len(gs)
    free, heap, seq = slots, [], 0

    def finished(g: G) -> bool:
        if g.level >= g.tr.n_levels:  # (won - in a trace, or by the tail model)
            return True
        while g.k >= len(g.tr.calls) and not g.tr.finished_at(g.k):  # past the end, not won / capped
            # (no trace lasted longer on this level: none will later either, with more tokens on it)
            if g.nosplice == g.level or not splice(g, by_game, rng):
                g.nosplice = g.level
                return False  # stalled: sim.Trace extrapolates
        return g.tr.finished_at(g.k)

    def pick():
        cands = [x for x in gs if not x.done and not x.holding]
        if not cands:
            return None
        new = [x for x in cands if not x.started]
        if new:
            return new[0]
        mark = discard_l1 if phase1 else l1_pass
        first = (lambda x: x.level == 0 and x.tokens_on_level < mark) if mark else (lambda x: False)
        return max(cands, key=lambda x: (first(x), round(value(x), 10), -x.tokens_on_level, -x.idx))

    def dropped(g: G) -> bool:
        """(triage / level cap) the game is given up: stuck on level 1, or on any level, past the mark."""
        if discard_l1 and g.level == 0 and g.tokens_on_level >= discard_l1:
            return True
        return bool(level_cap) and g.tokens_on_level >= level_cap

    def start_call(g: G) -> bool:
        nonlocal left, seq
        if left <= 0 or finished(g):
            return False
        w, lv, ac, tb, pr, unc = g.tr.call(g.k)
        w, g.extra = w + g.extra, 0.0
        if g.k >= len(g.tr.calls):
            g.stalled += w  # (spent past every recorded attempt at the level: no data behind it)
            # tail_hazard: the level is won at the data's rate for long-stuck levels (per 50k work tokens);
            # the next level then goes on in another run's trace of it (splice), or stalls if none reached it
            if tail_hazard and rng.random() < 1 - (1 - tail_hazard) ** (w / 50_000.0):
                lv = g.level + 1
        left -= w
        heapq.heappush(heap, (clock + w, seq, g.idx, w, lv, ac + g.act_off))
        seq += 1
        return True

    def admit():
        nonlocal free
        while free > 0:
            g = pick()
            if g is None:
                return
            g.started = g.holding = True
            free -= 1
            if not start_call(g):
                release(g, True)

    def release(g: G, done: bool):
        nonlocal free
        g.holding = False
        free += 1
        g.done = g.done or done

    clock = 0.0
    admit()
    while heap:
        clock, _, i, w, lv, ac = heapq.heappop(heap)
        g = gs[i]
        g.spent += w
        c = g.tr.calls[g.k] if g.k < len(g.tr.calls) else ()
        if len(c) > 7 and c[7]:  # (a recorded level restart before this call)
            g.att, g.rec = 0.0, g.rec + 1
        if g.tokens_on_level >= 150_000.0 and g.level == 0:
            g.deep1 += w
        if g.tokens_on_level >= 150_000.0:
            g.deep += w
        g.tokens_on_level += w
        g.att += w
        lv0 = g.level
        g.apply(lv, ac)
        if g.level != lv0:
            g.att = g.on_shift = 0.0
        g.k += 1
        if left <= 0 or finished(g) or dropped(g):
            g.dropped = dropped(g) and g.level < g.tr.n_levels
            release(g, True)
            admit()
            continue
        if restart_at and g.att >= restart_at and (not restart_trim or g.tr.call(g.k)[3]):
            if g.rlevel != g.level:
                g.rlevel, g.rcount = g.level, 0
            if g.rcount < restart_max and restart(g, by_game, rng):
                g.rcount += 1
                release(g, False)  # (a new context, like a trim: the slot goes to the best game)
                admit()
                continue
        if getattr(g.tr, "hard", False) and g.att >= 168_000.0 and g.rcount < 2:
            # (a stuck game still gets the harness's 2 restarts at 150k generated: its attempt count starts again,
            # the level stays stuck)
            g.att, g.rcount, g.rec = 0.0, g.rcount + 1, g.rec + 1
            release(g, False)
            admit()
            continue
        if g.tr.call(g.k)[3]:  # its next call starts after a trim: the slot goes to the best game
            release(g, False)
            admit()
            continue
        if not start_call(g):
            release(g, True)
            admit()
    scores = [game_score(g.tr.game, g.level_actions) for g in gs]
    return {
        "score": st.mean(scores),
        "levels": sum(g.level for g in gs),
        "spliced": sum(1 for g in gs if g.spliced),
        "dropped": sum(1 for g in gs if g.dropped),
        "restarts": sum(g.restarts + g.rec for g in gs),
        "stalled": sum(g.stalled for g in gs) / pool,
        "deep": sum(g.deep for g in gs) / pool,
        "deep1": sum(g.deep1 for g in gs) / pool,
        "unused": left / pool,
    }


def draw(by_game: dict, n: int, rng: random.Random) -> list:
    games = sorted(by_game)
    return [rng.choice(by_game[games[i % len(games)]]) for i in range(n)]


def stuck(tr, level: int = 0):
    """(stress test: Kaggle's hidden games score far below the public ones) tr cut where it would finish `level`
    (0-based): the game never gets past it, spending at its trace's late rate (sim.Trace's extrapolation)."""
    k = next((k for k, c in enumerate(tr.calls) if c[1] > level), len(tr.calls))
    out = Trace(tr.game, tr.run, tr.calls[: max(1, k)], False, False, tr.n_levels)
    out.hard = True
    prep(out)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", default="", help="comma-separated run names to use (default: all share runs)")
    p.add_argument("--budgets", default="360000,455000,510000", help="work tokens per game")
    p.add_argument("--games", type=int, default=110)
    p.add_argument("--slots", type=int, default=38)
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--tail-hazards", default="0,0.08,0.16", help="past all data on a level: its win chance per 50k "
                   "work tokens (0 = stalled for good; the data for levels past 200k: ~0.16)")
    p.add_argument("--policies", default="", help="comma-separated POLICIES names (default: PICK)")
    p.add_argument("--check", action="store_true", help="each run replayed under share at 360k / 18 slots")
    p.add_argument("--gates", default="share", help="the runs' gates to load (the rst150 runs: priority)")
    p.add_argument("--open-ends", action="store_true", help="games of a stopped run (no end record) count, unwon")
    p.add_argument("--base", default="", help="the policy the others are compared with (default: the first)")
    p.add_argument("--no-share", action="store_true", help="no share reference")
    p.add_argument("--procs", type=int, default=1, help="draws simulated in parallel")
    p.add_argument("--restart-at", type=float, default=0, help="every policy with simulated restarts at this much "
                   "work in an attempt (max 2 a level)")
    p.add_argument("--restart-trim", action="store_true", help="(--restart-at) only where the trace trims next")
    p.add_argument("--hard", default="0", help="comma-separated shares of the drawn games stuck on level 1 for good")
    a = p.parse_args()
    runs = set(a.runs.split(",")) if a.runs else None
    global BY_GAME
    by_game = BY_GAME = load(lambda run: runs is None or run in runs, tuple(a.gates.split(",")), a.open_ends)
    for v in by_game.values():
        for tr in v:
            prep(tr)
    if a.check:
        for run in sorted({t.run for v in by_game.values() for t in v}):
            tr = [t for v in by_game.values() for t in v if t.run == run]
            r = simulate_share(tr, 360_000, 18, "share")
            print(f"  {run:18s} {len(tr)} games  replayed share 360k / 18 slots: {r['score']:5.2f}")
        return
    n_tr = sum(len(v) for v in by_game.values())
    print(f"{len(by_game)} games, {n_tr} traces; {a.games} games a draw, {a.slots} slots, {a.samples} draws; "
          f"H_ACTIONS {H_ACTIONS:.0f}")
    budgets, hazards = map(float, a.budgets.split(",")), map(float, a.tail_hazards.split(","))
    names = a.policies.split(",") if a.policies else PICK
    for b, h, hard in itertools.product(budgets, hazards, map(float, a.hard.split(","))):
        res = {k: [] for k in ([] if a.no_share else ["share (reference)"]) + names}
        rst = {"restart_at": a.restart_at, "restart_trim": a.restart_trim} if a.restart_at else {}
        jobs = [(s, b, h, a.games, a.slots, names, not a.no_share, rst, hard) for s in range(a.samples)]
        print(f"\n[{hard:.0%} of the games stuck on level 1 for good]", end="")
        if a.procs > 1:
            import multiprocessing as mp

            with mp.get_context("fork").Pool(a.procs) as pool:
                outs = pool.map(one_draw, jobs)
        else:
            outs = [one_draw(j) for j in jobs]
        for out in outs:
            for name, r in out.items():
                res[name].append(r)
        base = res[a.base or names[0]]
        print(f"\nbudget {b / 1e3:.0f}k work tokens a game ({b * a.games / 1e6:.1f}M in all); past all data on a level: "
              + (f"won at {h:.0%} per 50k" if h else "stalled") + " (share: always stalled)")
        for name, rs in res.items():
            d = [x["score"] - y["score"] for x, y in zip(rs, base)]
            se = st.pstdev(d) / math.sqrt(len(d)) if len(d) > 1 else 0.0
            extra = (
                f"  restarts {st.mean(r['restarts'] for r in rs):5.1f}  dropped {st.mean(r['dropped'] for r in rs):4.1f}"
                f"  past 150k {st.mean(r['deep'] for r in rs):5.1%} (L1 {st.mean(r['deep1'] for r in rs):4.1%})  stalled {st.mean(r['stalled'] for r in rs):5.1%}"
                f"  unused {st.mean(r['unused'] for r in rs):5.1%}"
                if "spliced" in rs[0]
                else f"  (stalled past trace ends; unused {st.mean(r['unused'] for r in rs) / (b * a.games):5.1%})"
            )
            print(f"  {name:28s} score {st.mean(r['score'] for r in rs):6.2f}  vs base {st.mean(d):+5.2f} "
                  f"(+-{se:.2f})  levels {st.mean(r['levels'] for r in rs):6.1f}{extra}")


BY_GAME: dict = {}


def one_draw(job) -> dict:
    """One draw of games, every policy on it (common random traces; hard: that share of the games stuck on level 1)."""
    s, b, h, n_games, slots, names, share, rst, hard = job
    tr = draw(BY_GAME, n_games, random.Random(s))
    rh = random.Random(10_000 + s)
    tr = [stuck(t) if rh.random() < hard else t for t in tr]
    out = {"share (reference)": simulate_share(tr, b, slots, "share")} if share else {}
    for name in names:
        fn, opts = POLICIES[name]
        out[name] = simulate(tr, b, slots, fn, BY_GAME, seed=s, tail_hazard=h, **{**opts, **rst})
    return out




# the grind's strength after a short level-1 pass (60k generated = 67k work): weight / (level work + c), c sets how
# long a stuck level keeps its slot against fresh ones; ^2 = faster
for _c in (25_000.0, 100_000.0, 200_000.0):
    POLICIES[f"L1 pass 60k then weight / (level + {_c / 1e3:.0f}k)"] = (
        lambda g, c=_c: cur_weight(g) / (g.tokens_on_level + c), {"l1_pass": 67_000.0})
POLICIES["L1 pass 60k then weight / (level + 50k)"] = (
    lambda g: cur_weight(g) / (g.tokens_on_level + 50_000.0), {"l1_pass": 67_000.0})
POLICIES["L1 pass 60k then weight / (level + 50k)^2"] = (
    lambda g: cur_weight(g) / ((g.tokens_on_level + 50_000.0) / 50_000.0) ** 2, {"l1_pass": 67_000.0})
POLICIES["L1 pass 60k then gauss on level + floor 0.07"] = (
    lambda g: cur_weight(g) * max(gauss(g.tokens_on_level), 0.07), {"l1_pass": 67_000.0})
POLICIES["L1 pass 60k then gate now"] = (lambda g: cur_weight(g) * gauss(g.att), {"l1_pass": 67_000.0})

for _c in (50_000.0, 200_000.0):
    POLICIES[f"L1 pass then weight / (level + {_c / 1e3:.0f}k)"] = (
        lambda g, c=_c: cur_weight(g) / (g.tokens_on_level + c), {"l1_pass": L1_PASS})
POLICIES["L1 pass then gate now"] = (lambda g: cur_weight(g) * gauss(g.att), {"l1_pass": L1_PASS})

# the user's final scheduler (2026-11-02 ~12:00): a level-1 pass until the first restart trim (~170k work), then the
# gate's weight x 0.5^((t/s)^2) on the level's work across restarts, with a slower decay s
for _s in (128_000.0, 160_000.0, 192_000.0, 256_000.0):
    POLICIES[f"L1 pass to restart then gauss on level s={_s / 1e3:.0f}k"] = (
        lambda g, s=_s: cur_weight(g) * gauss(g.tokens_on_level, s), {"l1_pass": 170_000.0})

# user 2026-11-02: a level not solved by the end of its 3rd attempt (~135k generated each, ~3 x 168k work) is dropped -
# behind every other game (value x 1e-9: a slot only when nobody else waits)
for _d in (450_000.0, 500_000.0, 600_000.0):
    POLICIES[f"final + drop at {_d / 1e3:.0f}k"] = (
        lambda g, d=_d: cur_weight(g) * gauss(g.tokens_on_level, 256_000.0) * (1e-9 if g.tokens_on_level >= d else 1.0),
        {"l1_pass": 170_000.0})


if __name__ == "__main__":
    main()
