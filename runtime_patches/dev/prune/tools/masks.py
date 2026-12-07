"""masks.py: build an expert-pruning mask from router statistics (dev-router-stats files).

    python3 masks.py --stats RUN [RUN ...] (--uniform K | --total T) --out MASK.json
                     [--prev PREV.json] [--by mass|count] [--bucket 32] [--keep-min 128]
                     [--guard-top1-share 0] [--guard-strong-share 0] [--guard-min-picks 50]
                     [--games DIR] [--game-min-rows 20000] [--protect FILE ...] [--save-guard GUARD.json]
                     [--json-report REPORT.json]

RUN: path prefix of a stats file (RUN.pt, RUN.start.pt subtracted). With --prev the RUNs come from a server pruned with
PREV (their columns = PREV's kept experts) and the new experts are added to PREV; without it the RUNs are unpruned.
Ranking (--by): router mass (default) or routing count, ascending = the coldest first. Mass and count pick ~93% of the
same experts; mass is the default because a pick's weight is its contribution.

Specialist guard, OFF by default (decision 2026-10-30: on rs2 it changes <= 1% of the experts and the cut by < 0.15
points at 3072-15360 pruned, and its thresholds have no data behind them; README.md). A share > 0 turns that test on
(needs the extended stats rows: top-1 picks and the pick-weight histogram) - an expert stays when it DOMINATES when
picked, with >= --guard-min-picks picks:
    top-1 in >= --guard-top1-share of its own picks (median expert on rs2 0.036; the rule tried: 0.3), or
    weight > 0.25 in >= --guard-strong-share of its own picks (median < 0.01; tried: 0.1),
on the pooled RUNs or (with --games, per-game stats from replay_games.py) on ANY single game with at least
--game-min-rows routed tokens; --protect FILE adds {layer: [ids]} lists (e.g. spikes.py's output).
--save-guard GUARD.json writes the protected set ({layer: [original ids]}): pass it as --protect to a run whose stats
lack the extended rows (e.g. --prev on 3-row stats of a pruned model).

Allocation, of NEW experts this step (the mask written = PREV + new):
    --uniform K   K per target layer
    --total T     T over all target layers, in units of --bucket experts per layer: a greedy pass takes, among all
                  layers, the next bucket with the least router mass (as a share of its layer's mass); within a layer the
                  buckets grow in mass, so the greedy pass is optimal for this cost. Per-layer counts are multiples of
                  --bucket (the SM12x MoE kernels compile once per distinct expert count: few distinct counts = fast start).
Every layer keeps >= --keep-min experts (protected ones count toward it). The MTP layer is never pruned.

Report: per-layer counts, the KV it frees (--mib-per-expert, measured 2.45 MiB per expert per layer; --bytes-per-token,
measured 11,320 B per KV token at the eval config), the new experts' share of the routings / mass in the pooled RUNs
(the pruned model's traffic when --prev), with 2+ RUNs the same allocation fit on one run and scored on another, with
--games the worst single game's share."""
import argparse
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rstats as R  # noqa: E402


def candidates(stats, prev, by):
    """{layer: original ids not in prev, coldest first}; stats in original ids."""
    row = R.ROW_MASS if by == "mass" else R.ROW_ROUTINGS
    out = {}
    for i, b in stats.items():
        pruned = set(prev.get(i, ()))
        order = torch.argsort(b[row], stable=True).tolist()
        out[i] = [e for e in order if e not in pruned]
    return out


def protected(stats, top1_share, strong_share, min_picks=50):
    """{layer: set of ids} the specialist guard keeps, from one stats dict (original ids, extended rows): experts that
    DOMINATE when picked - top-1 in >= top1_share of their own picks, or weight > 0.25 in >= strong_share of them -
    with >= min_picks picks (fewer is noise). The median expert on rs2: top-1 in 3.6% of its picks, weight > 0.25 in
    < 1%; the specialists found (layer 9 expert 144, ...) are top-1 in 45-66%. A share of 0 turns that test off."""
    out = {}
    if not R.has_extended(stats):
        return {i: set() for i in stats}
    for i, b in stats.items():
        picks = b[R.ROW_ROUTINGS]
        ok = picks >= min_picks
        keep = torch.zeros(b.shape[1], dtype=torch.bool)
        if top1_share > 0:
            keep |= ok & (b[R.ROW_TOP1] / picks.clamp(min=1) >= top1_share)
        if strong_share > 0:
            keep |= ok & ((b[6] + b[7]) / picks.clamp(min=1) >= strong_share)
        out[i] = set(keep.nonzero().flatten().tolist())
    return out


def add_guard_args(p):
    p.add_argument("--guard-top1-share", type=float, default=0.0)  # off (README.md, the 10-30 decision)
    p.add_argument("--guard-strong-share", type=float, default=0.0)
    p.add_argument("--guard-min-picks", type=float, default=50)


def guard_of(stats, a):
    return protected(stats, a.guard_top1_share, a.guard_strong_share, a.guard_min_picks)


def allocate(stats, cands, guard, prev, uniform, total, bucket, keep_min, n=R.N_EXPERTS):
    """{layer: [new original ids]}."""
    avail = {}
    for i, c in cands.items():
        room = n - len(prev.get(i, ())) - keep_min
        free = [e for e in c if e not in guard.get(i, set())]
        avail[i] = free[:max(room, 0)]
    if uniform is not None:
        return {i: a[:uniform] for i, a in avail.items()}
    layer_mass = {i: float(b[R.ROW_MASS].sum()) or 1.0 for i, b in stats.items()}
    taken = {i: 0 for i in avail}
    units = total // bucket
    for _ in range(units):
        best, cost = None, None
        for i, a in avail.items():
            nxt = a[taken[i]:taken[i] + bucket]
            if len(nxt) < bucket:
                continue
            c = float(stats[i][R.ROW_MASS, nxt].sum()) / layer_mass[i]
            if cost is None or c < cost:
                best, cost = i, c
        if best is None:
            break
        taken[best] += bucket
    return {i: avail[i][:taken[i]] for i in avail}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stats", nargs="+", required=True)
    p.add_argument("--stats-key", default="stats")  # "stats_decode": rank by the generated tokens' routing only
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--uniform", type=int)
    g.add_argument("--total", type=int)
    p.add_argument("--out", required=True)
    p.add_argument("--prev")
    p.add_argument("--by", choices=("mass", "count"), default="mass")
    p.add_argument("--bucket", type=int, default=32)
    p.add_argument("--keep-min", type=int, default=128)
    add_guard_args(p)
    p.add_argument("--games")
    p.add_argument("--game-min-rows", type=float, default=20000)
    p.add_argument("--protect", nargs="*", default=[])
    p.add_argument("--save-guard")
    p.add_argument("--mib-per-expert", type=float, default=2.453)
    p.add_argument("--bytes-per-token", type=float, default=11320)
    p.add_argument("--json-report")
    a = p.parse_args()

    prev = R.load_mask(a.prev) if a.prev else {}
    runs = []
    for s in a.stats:
        st = R.load_run(s, key=a.stats_key)
        runs.append(R.to_original(st, prev) if prev else st)
    pooled = R.pool(runs)
    layers = sorted(pooled)
    ext = R.has_extended(pooled)
    print(f"{len(runs)} run(s), {len(layers)} target layers, {min(R.rows_routed(pooled).values()) / 1e6:.1f}M routed "
          f"tokens per layer (pooled); extended rows: {ext}"
          + ("" if ext or not (a.guard_top1_share or a.guard_strong_share) else " - the specialist guard cannot run"))

    guard = guard_of(pooled, a)
    n_games = 0
    if a.games:
        for f in sorted(glob.glob(os.path.join(a.games, "game_*.pt"))):
            gs, _ = R.split_layers(R.load_file(f)["stats"])
            if prev:
                gs = R.to_original(gs, prev)
            if min(R.rows_routed(gs).values()) < a.game_min_rows:
                continue
            n_games += 1
            for i, ids in guard_of(gs, a).items():
                guard.setdefault(i, set()).update(ids)
    for f in a.protect:
        for i, ids in R.load_mask(f).items():
            guard.setdefault(i, set()).update(ids)
    if a.save_guard:
        R.save_mask({i: guard.get(i, ()) for i in layers}, a.save_guard)
    cands = candidates(pooled, prev, a.by)
    # experts the guard keeps that the plain ranking would have taken (the guard's effect)
    plain = allocate(pooled, cands, {}, prev, a.uniform, a.total, a.bucket, a.keep_min)
    new = allocate(pooled, cands, guard, prev, a.uniform, a.total, a.bucket, a.keep_min)
    saved = sum(len(set(plain[i]) - set(new[i])) for i in layers)
    mask = {i: sorted(set(prev.get(i, ())) | set(new[i])) for i in layers}
    R.save_mask(mask, a.out)

    counts = [len(new[i]) for i in layers]
    finals = [len(mask[i]) for i in layers]
    n_new = sum(counts)
    gib = sum(finals) * a.mib_per_expert / 1024
    gib_new = n_new * a.mib_per_expert / 1024
    rep = {
        "out": a.out, "runs": a.stats, "prev": a.prev, "by": a.by, "uniform": a.uniform, "total": a.total,
        "new_experts": n_new, "pruned_experts": sum(finals),
        "new_per_layer": {"min": min(counts), "median": sorted(counts)[len(counts) // 2], "max": max(counts),
                          "distinct": sorted(set(counts))},
        "pruned_per_layer_distinct": sorted(set(finals)),
        "kv_freed_gib_total": round(gib, 2), "kv_tokens_total": int(gib * 2**30 / a.bytes_per_token),
        "kv_tokens_new": int(gib_new * 2**30 / a.bytes_per_token),
        "guard": {"top1_share": a.guard_top1_share, "strong_share": a.guard_strong_share,
                  "min_picks": a.guard_min_picks, "games_used": n_games,
                  "protected_total": sum(len(guard.get(i, ())) for i in layers),
                  "kept_by_guard": saved},
    }
    sh = R.summarize_share(R.mass_share(pooled, new))
    rep["in_sample"] = {"routing_share": sh[0], "mass_share": sh[1], "worst_layer_mass_share": sh[2]}
    if len(runs) > 1:
        cross = []
        for k, ra in enumerate(runs):
            ca = candidates(ra, prev, a.by)
            ga = guard_of(ra, a)
            fit = allocate(ra, ca, ga, prev, a.uniform, a.total, a.bucket, a.keep_min)
            for m, rb in enumerate(runs):
                if m != k:
                    cross.append(R.summarize_share(R.mass_share(rb, fit)))
        rep["cross_run"] = {"routing_share": sum(c[0] for c in cross) / len(cross),
                            "mass_share": sum(c[1] for c in cross) / len(cross),
                            "worst_layer_mass_share": max(c[2] for c in cross)}
    if a.games:
        worst = (0.0, None)
        for f in sorted(glob.glob(os.path.join(a.games, "game_*.pt"))):
            gs, _ = R.split_layers(R.load_file(f)["stats"])
            if prev:
                gs = R.to_original(gs, prev)
            if min(R.rows_routed(gs).values()) < a.game_min_rows:
                continue
            s = R.summarize_share(R.mass_share(gs, new))
            if s[1] > worst[0]:
                worst = (s[1], os.path.basename(f))
        rep["worst_game"] = {"mass_share": worst[0], "game": worst[1]}

    print(f"wrote {a.out}: +{n_new} experts ({rep['new_per_layer']}), {sum(finals)} pruned in all "
          f"(per-layer counts {rep['pruned_per_layer_distinct']}) -> ~{rep['kv_freed_gib_total']} GiB, "
          f"~{rep['kv_tokens_total'] / 1e6:.2f}M KV tokens vs unpruned (+{rep['kv_tokens_new'] / 1e6:.2f}M this step)")
    print(f"  guard: {rep['guard']['protected_total']} experts protected ({n_games} games), "
          f"{saved} of them would otherwise have been pruned")
    print(f"  new experts' share in sample: {100 * sh[0]:.3f}% of routings, {100 * sh[1]:.3f}% of mass "
          f"(worst layer {100 * sh[2]:.2f}%)")
    if "cross_run" in rep:
        c = rep["cross_run"]
        print(f"  fit on one run, scored on another: {100 * c['routing_share']:.3f}% routings, "
              f"{100 * c['mass_share']:.3f}% mass (worst layer {100 * c['worst_layer_mass_share']:.2f}%)")
    if "worst_game" in rep:
        print(f"  worst single game: {100 * rep['worst_game']['mass_share']:.3f}% of its mass ({rep['worst_game']['game']})")
    if a.json_report:
        json.dump(rep, open(a.json_report, "w"), indent=1)


if __name__ == "__main__":
    main()
