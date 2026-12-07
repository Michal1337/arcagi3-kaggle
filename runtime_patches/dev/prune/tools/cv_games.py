"""cv_games.py: leave-games-out cross-validation of pruning masks - how much routing a mask fit on some games cuts on
games it never saw (the public 25 vs Kaggle's 110 hidden games).

    python3 cv_games.py --games DIR [--folds 5] [--repeats 3] [--uniform 32,64,96,128,160,192] [--totals 3072,6144]
                        [--by mass] [--guard-top1-share 0] [--guard-strong-share 0] [--guard-min-picks 50]
                        [--guard-games] [--min-rows 20000] [--json OUT]

DIR: game_<game>.pt files (replay_games.py), unpruned stats. Games with < --min-rows routed tokens are dropped. Each
repeat shuffles the games into --folds folds; per fold the mask is fit on the other folds' games (pooled; the specialist
guard - off by default, as in masks.py - on the pooled training games, and with --guard-games on each training game
too) and scored on the held-out games: their pooled mass share and the worst single held-out game. Table per mask size: in-sample (train) mass share, held-out
mass share (mean +- sd over folds x repeats), held-out / in-sample, worst held-out game, worst layer.
Read it as: the held-out column is the estimate for unseen games; pick the largest K whose held-out cut (+ a margin) is
acceptable, and expect the in-sample number to understate the cost on new games by the held-out / in-sample ratio."""
import argparse
import glob
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import masks as M  # noqa: E402
import rstats as R  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--games", required=True)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--uniform", default="32,64,96,128,160,192")
    p.add_argument("--totals", default="")
    p.add_argument("--by", choices=("mass", "count"), default="mass")
    p.add_argument("--bucket", type=int, default=32)
    p.add_argument("--keep-min", type=int, default=128)
    M.add_guard_args(p)
    p.add_argument("--guard-games", action="store_true")
    p.add_argument("--min-rows", type=float, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json")
    a = p.parse_args()
    games = {}
    for f in sorted(glob.glob(os.path.join(a.games, "game_*.pt"))):
        st = R.split_layers(R.load_file(f)["stats"])[0]
        if min(R.rows_routed(st).values()) >= a.min_rows:
            games[os.path.basename(f)[5:-3]] = st
    names = sorted(games)
    if len(names) < a.folds:
        sys.exit(f"{len(names)} games with >= {a.min_rows:.0f} tokens: fewer than --folds")
    sizes = [("uniform", int(k)) for k in a.uniform.split(",") if k] + [("total", int(t)) for t in a.totals.split(",") if t]
    res = {s: {"in": [], "out": [], "worst_game": [], "worst_layer": []} for s in sizes}
    rng = random.Random(a.seed)
    for rep in range(a.repeats):
        order = names[:]
        rng.shuffle(order)
        folds = [order[k::a.folds] for k in range(a.folds)]
        for k, held in enumerate(folds):
            train = [g for g in order if g not in held]
            tr = R.pool([games[g] for g in train])
            te = R.pool([games[g] for g in held])
            guard = M.guard_of(tr, a)
            if a.guard_games:
                for g in train:
                    for i, ids in M.guard_of(games[g], a).items():
                        guard.setdefault(i, set()).update(ids)
            cands = M.candidates(tr, {}, a.by)
            for kind, n in sizes:
                new = M.allocate(tr, cands, guard, {}, n if kind == "uniform" else None,
                                 n if kind == "total" else None, a.bucket, a.keep_min)
                res[(kind, n)]["in"].append(R.summarize_share(R.mass_share(tr, new))[1])
                o = R.summarize_share(R.mass_share(te, new))
                res[(kind, n)]["out"].append(o[1])
                res[(kind, n)]["worst_layer"].append(o[2])
                res[(kind, n)]["worst_game"].append(max(R.summarize_share(R.mass_share(games[g], new))[1] for g in held))
    print(f"{len(names)} games, {a.folds} folds x {a.repeats} repeats; mass shares cut (mean over layers)")
    print(f"{'mask':>14s} {'in-sample':>10s} {'held-out':>16s} {'ratio':>6s} {'worst game':>11s} {'worst layer':>12s}")
    out = {}
    for (kind, n), r in res.items():
        ins, outs = statistics.mean(r["in"]), statistics.mean(r["out"])
        sd = statistics.pstdev(r["out"])
        label = f"{kind} {n}"
        print(f"{label:>14s} {100 * ins:9.3f}% {100 * outs:8.3f}% +-{100 * sd:5.3f} {outs / max(ins, 1e-12):6.2f} "
              f"{100 * max(r['worst_game']):10.3f}% {100 * max(r['worst_layer']):11.2f}%")
        out[label] = {"in_sample": ins, "held_out": outs, "held_out_sd": sd, "ratio": outs / max(ins, 1e-12),
                      "worst_game": max(r["worst_game"]), "worst_layer": max(r["worst_layer"])}
    if a.json:
        json.dump({"games": names, "folds": a.folds, "repeats": a.repeats, "results": out}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
