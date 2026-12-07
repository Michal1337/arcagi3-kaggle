"""How many games at once? (2026-10-14; uv run python analysis/sim_kv.py DRAWS ["arm|arm"], KV_SCALE=1.05)
A Kaggle-like replay with a clock, a KV pool and slot policies. A Kaggle-like replay with a clock, a KV pool and slot policies.

110 games drawn from the 25 (long 2x traces at 110k context: hx_v29x2_a/b), the v37 priority gate
(tail from the level weights x 0.5, metric efficiency), a fixed time budget instead of a token pool:
time is measured so that one game alone in a 14-game batch does 1 work token per unit, and the run
lasts 290k x 110 / 14 units (the Kaggle share). With n games decoding, each game's speed is
TP(n) x 14 / n, TP from the RTX PRO 6000 decode-step times (TOKS_FINDINGS.md: 14 / 21 / 28 sequences ->
31.8 / 41.3 / 46.1 ms; the harness gained 0.8x the replay's gain at 20 slots: +11% vs +14%).
KV: a held game occupies its context (the recorded prompt of its next call); when the held games'
contexts exceed the pool, a call's prompt is re-prefilled in proportion (LRU eviction of the games
between calls): extra work = 0.056 x prompt x overflow / demand.
"""

import heapq
import json
import math
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sim import BASELINES, TRACES, G, Trace, W_PREFILL, game_score  # noqa: E402
STEP = [(14, 31.8), (21, 41.3), (28, 46.1)]
HARNESS_SHARE = 0.8  # the harness keeps this share of the replay's gain (+11% of +14% at 20 slots)
P_FP8, P_NVFP4 = 1_417_125, 2_250_000
FP4_ACCEPT = 2.724 / 2.779  # NVFP4 KV: MTP acceptance -2% -> tokens per step


def step_ms(n: float) -> float:
    if n <= STEP[0][0]:
        (a, ta), (b, tb) = STEP[0], STEP[1]
    elif n <= STEP[1][0]:
        (a, ta), (b, tb) = STEP[0], STEP[1]
    else:
        (a, ta), (b, tb) = STEP[1], STEP[2]
    return ta + (n - a) * (tb - ta) / (b - a)


def throughput(n: float) -> float:
    """Total decode throughput at n games, relative to 14 (harness-discounted)."""
    if n <= 0:
        return 0.0
    gain = (n / step_ms(n)) / (14 / step_ms(14)) - 1
    return 1 + HARNESS_SHARE * gain


def load_long(prefix="hx_v29x2_"):
    """The long (2x budget) traces at 110k context (analysis/extract_traces.py output, SIM_TRACES)."""
    by_game = {}
    d = json.loads(TRACES.read_text(encoding="utf-8"))
    for run, v in d.items():
        if not run.startswith(prefix):
            continue
        for g, t in v["games"].items():
            if t["calls"] and t["end"] and g in BASELINES:
                e = t["end"]
                by_game.setdefault(g, []).append(
                    Trace(g, run, t["calls"], bool(e["won"]), "actions" in (e["stop_reason"] or ""),
                          e["n_levels"] or len(BASELINES[g])))
    return by_game


def tail_weights(n, cur, disc=0.5):
    norm = 55.0 / (n * (n + 1) / 2)
    return sum(j * norm * disc ** (j - cur) for j in range(cur + 1, n + 1))


def value(g):
    """gate.priority_value as in v37 (014988f)."""
    n = g.tr.n_levels
    cur = min(g.level, n - 1) + 1
    aol = g.actions - g.actions_at_level_start
    eff = min((100.0 / max(aol, 1)) ** 2, 1.15)
    now = cur * eff * 55.0 / (n * (n + 1) / 2)
    tail = tail_weights(n, cur)
    chance = 0.25 * 0.5 ** ((aol / 115.0) ** 2) + 0.75 * 0.5 ** ((g.tokens_on_level / 62_000.0) ** 2)
    return (now + tail) * chance


KV_SCALE = 1.0  # (calibration: real KV use / the traces' prompt + reply tokens)


def context(g) -> float:
    """The KV a held game occupies: its current call's prompt + reply (the trace's tokens)."""
    k = g.k
    if k < len(g.tr.calls):
        c = g.tr.calls[k]
        return KV_SCALE * float((c[4] or 0) + (c[5] or 0))
    return KV_SCALE * float(g.tr.calls[-1][4] or 0)


def simulate(traces, n_max, pool_kv, policy="static", alpha=0.9, kappa=0.0, accept=1.0, per_game=290_000,
             ctx_cap=110_000, timeline=None):
    """policy static: up to n_max games; kv: admit while the held contexts (each at least kappa x
    ctx_cap: growth ahead) + the newcomer's fit alpha x pool."""
    gs = [G(i, t) for i, t in enumerate(traces)]
    T = per_game * len(gs) / 14.0
    heap, seq, clock = [], 0, 0.0
    held: set[int] = set()
    stats = {"t": 0.0, "n_t": 0.0, "d_t": 0.0, "over_t": 0.0, "evict_work": 0.0, "work": 0.0}
    last = [0.0]

    def demand():
        return sum(max(context(gs[i]), kappa * ctx_cap) if policy == "kv" else context(gs[i]) for i in held)

    def raw_demand():
        return sum(context(gs[i]) for i in held)

    def account(now):
        dt = now - last[0]
        if dt > 0:
            d = raw_demand()
            stats["t"] += dt
            stats["n_t"] += dt * len(held)
            stats["d_t"] += dt * d
            stats["over_t"] += dt * (d > pool_kv)
            if timeline is not None:
                timeline.append((last[0], now, len(held), d))
        last[0] = now

    def speed():
        n = len(held)
        return throughput(n) * accept * 14.0 / max(1, n)

    def start_call(g, now):
        nonlocal seq
        if g.tr.finished_at(g.k):
            return False
        w, lv, ac, tb, pr, unc = g.tr.call(g.k)
        if g.needs_prefill and not tb:
            w += max(0.0, W_PREFILL * pr - unc)
        g.needs_prefill = False
        d = raw_demand()
        if d > pool_kv:  # (evicted share of this prompt is prefilled again)
            extra = W_PREFILL * pr * (d - pool_kv) / d
            w += extra
            stats["evict_work"] += extra
        end = now + w / speed()
        if end > T:
            return False
        heapq.heappush(heap, (end, seq, g.idx, w, lv, ac))
        seq += 1
        return True

    def can_admit(g):
        if len(held) >= n_max:
            return False
        if policy == "kv":
            need = max(context(g), kappa * ctx_cap)
            return demand() + need <= alpha * pool_kv
        return True

    def pick():
        cands = [x for x in gs if not x.done and not x.holding]
        if not cands:
            return None
        un = [x for x in cands if not x.started]
        if un:
            return un[0]
        return max(cands, key=lambda x: (value(x), -x.idx))

    def admit(now):
        while True:
            g = pick()
            if g is None or not can_admit(g):
                return
            account(now)
            g.started = g.holding = True
            held.add(g.idx)
            if not start_call(g, now):
                g.holding = False
                held.discard(g.idx)
                g.done = True

    def release(g, now, fin):
        account(now)
        g.holding = False
        held.discard(g.idx)
        if fin:
            g.done = True

    admit(0.0)
    while heap:
        clock, _, i, w, lv, ac = heapq.heappop(heap)
        g = gs[i]
        account(clock)
        g.spent += w
        stats["work"] += w
        g.tokens_on_level += w
        g.apply(lv, ac)
        g.k += 1
        if g.tr.finished_at(g.k):
            release(g, clock, True)
            admit(clock)
            continue
        if g.tr.call(g.k)[3]:  # a trim: handover point
            release(g, clock, False)
            admit(clock)
            continue
        if not start_call(g, clock):
            release(g, clock, True)
            admit(clock)
    t = max(1e-9, stats["t"])
    return {
        "score": st.mean(game_score(g.tr.game, g.level_actions) for g in gs),
        "held": stats["n_t"] / t,
        "kv": stats["d_t"] / t / pool_kv,
        "over": stats["over_t"] / t,
        "evict": stats["evict_work"] / max(1.0, stats["work"]),
        "work_per_game": stats["work"] / len(gs),
    }


ARMS = {
    "fp8 14 (now)": dict(n_max=14, pool_kv=P_FP8),
    "fp8 16": dict(n_max=16, pool_kv=P_FP8),
    "fp8 18": dict(n_max=18, pool_kv=P_FP8),
    "fp8 20": dict(n_max=20, pool_kv=P_FP8),
    "fp8 kv<=28 a.9": dict(n_max=28, pool_kv=P_FP8, policy="kv", alpha=0.9),
    "fp8 kv<=28 a.9 k.6": dict(n_max=28, pool_kv=P_FP8, policy="kv", alpha=0.9, kappa=0.6),
    "fp8 kv<=20 a.9": dict(n_max=20, pool_kv=P_FP8, policy="kv", alpha=0.9),
    "fp4 14": dict(n_max=14, pool_kv=P_NVFP4, accept=FP4_ACCEPT),
    "fp4 18": dict(n_max=18, pool_kv=P_NVFP4, accept=FP4_ACCEPT),
    "fp4 20": dict(n_max=20, pool_kv=P_NVFP4, accept=FP4_ACCEPT),
    "fp4 22": dict(n_max=22, pool_kv=P_NVFP4, accept=FP4_ACCEPT),
    "fp4 24": dict(n_max=24, pool_kv=P_NVFP4, accept=FP4_ACCEPT),
    "fp4 28": dict(n_max=28, pool_kv=P_NVFP4, accept=FP4_ACCEPT),
    "fp4 kv<=28 a.9": dict(n_max=28, pool_kv=P_NVFP4, accept=FP4_ACCEPT, policy="kv", alpha=0.9),
    "fp4 kv<=28 a.9 k.6": dict(n_max=28, pool_kv=P_NVFP4, accept=FP4_ACCEPT, policy="kv", alpha=0.9, kappa=0.6),
    "fp4 kv<=28 a.9 k.8": dict(n_max=28, pool_kv=P_NVFP4, accept=FP4_ACCEPT, policy="kv", alpha=0.9, kappa=0.8),
    "fp4 kv<=24 a.9": dict(n_max=24, pool_kv=P_NVFP4, accept=FP4_ACCEPT, policy="kv", alpha=0.9),
    "fp4 kv<=36 a.9": dict(n_max=36, pool_kv=P_NVFP4, accept=FP4_ACCEPT, policy="kv", alpha=0.9),
    "fp4 kv<=40 a.9": dict(n_max=40, pool_kv=P_NVFP4, accept=FP4_ACCEPT, policy="kv", alpha=0.9),
    "fp4 kv<=28 a.8": dict(n_max=28, pool_kv=P_NVFP4, accept=FP4_ACCEPT, policy="kv", alpha=0.8),
    "fp4 kv<=28 a.95": dict(n_max=28, pool_kv=P_NVFP4, accept=FP4_ACCEPT, policy="kv", alpha=0.95),
    "fp8 14 +head": dict(n_max=14, pool_kv=P_FP8 + 45_000, accept=1.02),
    "fp4 kv<=28 a.9 +head": dict(n_max=28, pool_kv=P_NVFP4 + 70_000, accept=FP4_ACCEPT * 1.02, policy="kv", alpha=0.9),
}

if __name__ == "__main__":
    import os
    KV_SCALE = float(os.environ.get("KV_SCALE", "1.0"))
    bg = load_long()
    games = sorted(bg)
    print("traces:", sum(len(v) for v in bg.values()), "for", len(games), "games")
    for n in (14, 16, 18, 20, 22, 24, 28):
        print(f"  throughput({n}) = {throughput(n):.3f}  per game {throughput(n) * 14 / n:.3f}")
    rng = random.Random(7)
    draws = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    only = sys.argv[2].split("|") if len(sys.argv) > 2 else None
    res = {k: [] for k in ARMS if not only or k in only}
    for _ in range(draws):
        tr = [rng.choice(bg[g]) for g in [rng.choice(games) for _ in range(110)]]
        for k in res:
            res[k].append(simulate(tr, **ARMS[k]))
    base = res.get("fp8 14 (now)")
    print(f"110 games, {draws} draws (paired vs fp8 14)")
    for k, v in res.items():
        d = [a["score"] - b["score"] for a, b in zip(v, base)] if base else [0]
        m = lambda f: st.mean(r[f] for r in v)  # noqa: E731
        print(f"  {k:22} score {m('score'):5.2f} diff {st.mean(d):+5.2f} (se {st.pstdev(d) / math.sqrt(len(d)):4.2f})"
              f"  held {m('held'):5.1f}  kv {m('kv'):4.0%}  over {m('over'):4.0%}  evict {m('evict'):5.2%}"
              f"  work/game {m('work_per_game') / 1000:4.0f}k")
