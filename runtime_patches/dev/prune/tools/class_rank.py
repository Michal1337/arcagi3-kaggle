"""class_rank.py: a ranking for masks.py that also protects the experts generated tokens rely on - per layer and
expert, the larger of its share of the layer's router mass on all traffic and its share among the tokens of each
class in --protect-classes (token_classes.py: e.g. tool calls and reasoning, the tokens the model has to write).
No threshold: an expert is as hard to cut as its most important role.

    python3 class_rank.py --games-dir DIR [DIR ...] --games g1,g2,... --classes CLASSES.pt --prev PREV.json
                          [--protect-classes tool_call,think] --out STATS.pt [--report MASK.json ...]

--games-dir: replay_games.py per-game stats (game_<game>.pt) of the server pruned with --prev (kept-column layout),
pooled over --games (the training games; the dirs' files for one game are summed). CLASSES.pt: token_classes.py on
the same model. STATS.pt: rstats format in the pruned server's layout (--prev's kept experts, ascending), row 1 = the
ranking value in mass units (masks.py --stats STATS --prev PREV ranks by it; its "share" lines then report the
ranking value).
--report: per mask, what its experts beyond --prev carry - the share of all mass and of each class's mass, per layer
worst and in all."""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rstats as R  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--games-dir", nargs="+", required=True)
p.add_argument("--games", required=True)
p.add_argument("--classes", required=True)
p.add_argument("--prev", required=True)
p.add_argument("--protect-classes", default="tool_call,think")
p.add_argument("--out")
p.add_argument("--report", nargs="*", default=[])
a = p.parse_args()

prev = R.load_mask(a.prev)
runs = []
for g in a.games.split(","):
    for d in a.games_dir:
        f = os.path.join(d, f"game_{g}.pt")
        if os.path.exists(f):
            st, _ = R.split_layers(R.load_file(f)["stats"])
            runs.append(R.to_original(st, prev))
pooled = R.pool(runs)
layers = sorted(pooled)
print(f"{len(runs)} per-game files ({len(a.games.split(','))} games), {len(layers)} layers, "
      f"{min(R.rows_routed(pooled).values()) / 1e6:.1f}M routed tokens per layer")
C = torch.load(a.classes)
names = C["classes"]
print("class tokens: " + ", ".join(f"{c} {int(t)}" for c, t in zip(names, C["tokens"])) + f" ({C['requests']} requests)")
prot = [names.index(c) for c in a.protect_classes.split(",") if c]

share_all = {i: pooled[i][R.ROW_MASS] / pooled[i][R.ROW_MASS].sum().clamp(min=1e-30) for i in layers}
share_cls = {i: {c: C["mass"][c, i] / C["mass"][c, i].sum().clamp(min=1e-30) for c in range(len(names))} for i in layers}

if a.out:
    out = {}
    for i in layers:
        key = share_all[i].clone()
        for c in prot:
            key = torch.maximum(key, share_cls[i][c])
        b = pooled[i][:3].clone()
        b[R.ROW_MASS] = key * pooled[i][R.ROW_MASS].sum()
        meta = b[R.ROW_META, :2].clone()
        b = b[:, R.kept_ids(prev, i)]  # (the pruned server's layout: masks.py --prev maps it back)
        b[R.ROW_META] = 0
        b[R.ROW_META, :2] = meta
        out[f"model.layers.{i}.mlp.experts"] = b
    torch.save({"t": 0, "stats": out}, a.out)
    moved = sum(int((share_all[i] < torch.stack([share_cls[i][c] for c in prot]).max(0).values).sum()) for i in layers)
    print(f"wrote {a.out}: ranking = max(all, {a.protect_classes}) share; {moved} experts ranked up by a class")

for m in a.report:
    mk = R.load_mask(m)
    new = {i: sorted(set(mk.get(i, ())) - set(prev.get(i, ()))) for i in layers}
    n = sum(len(v) for v in new.values())

    def cut(share):
        per = [float(share[i][new[i]].sum()) if new[i] else 0.0 for i in layers]
        return sum(per) / len(per), max(per)

    parts = [f"all {100 * cut(share_all)[0]:.2f}% (worst layer {100 * cut(share_all)[1]:.2f}%)"]
    for c, nm in enumerate(names):
        s = {i: share_cls[i][c] for i in layers}
        parts.append(f"{nm} {100 * cut(s)[0]:.2f}% ({100 * cut(s)[1]:.2f}%)")
    print(f"{os.path.basename(m)}: {n} experts beyond {os.path.basename(a.prev)} cut - " + ", ".join(parts))
