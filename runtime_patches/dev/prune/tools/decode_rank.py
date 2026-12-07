"""decode_rank.py: a ranking for masks.py from eval stats with "stats_decode" (dev-router-stats since 10-31) - per layer
and expert, the larger of its share of the layer's router mass on all tokens and on the generated tokens (decode
batches): an expert the model's own output relies on is not cut for being cold on the prompts. No threshold.

    python3 decode_rank.py --stats RUN [RUN ...] --prev PREV.json [--out STATS.pt] [--report MASK.json ...]

RUN: path prefix of an eval's stats (RUN.pt, RUN.start.pt subtracted), of a server pruned with --prev. STATS.pt: rstats
format in that server's layout (--prev's kept experts), row 1 = the ranking value in mass units (masks.py --stats STATS
--prev PREV ranks by it). --report: per mask, what its experts beyond --prev carry of all and of decode mass (mean over
layers, worst layer)."""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rstats as R  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--stats", nargs="+", required=True)
p.add_argument("--prev", required=True)
p.add_argument("--out")
p.add_argument("--report", nargs="*", default=[])
a = p.parse_args()

prev = R.load_mask(a.prev)
allr = R.pool([R.to_original(R.load_run(s), prev) for s in a.stats])
dec = R.pool([R.to_original(R.load_run(s, key="stats_decode"), prev) for s in a.stats])
layers = sorted(allr)
rows_a = min(R.rows_routed(allr).values())
rows_d = min(R.rows_routed(dec).values())
print(f"{len(a.stats)} run(s), {len(layers)} layers: {rows_a / 1e6:.1f}M routed rows per layer, of them decode "
      f"{rows_d / 1e6:.2f}M ({100 * rows_d / max(rows_a, 1):.1f}%)")
sh_a = {i: allr[i][R.ROW_MASS] / allr[i][R.ROW_MASS].sum().clamp(min=1e-30) for i in layers}
sh_d = {i: dec[i][R.ROW_MASS] / dec[i][R.ROW_MASS].sum().clamp(min=1e-30) for i in layers}

if a.out:
    out, moved = {}, 0
    for i in layers:
        key = torch.maximum(sh_a[i], sh_d[i])
        moved += int((sh_d[i] > sh_a[i]).sum())
        b = allr[i][:3].clone()
        b[R.ROW_MASS] = key * allr[i][R.ROW_MASS].sum()
        meta = b[R.ROW_META, :2].clone()
        b = b[:, R.kept_ids(prev, i)]
        b[R.ROW_META] = 0
        b[R.ROW_META, :2] = meta
        out[f"model.layers.{i}.mlp.experts"] = b
    torch.save({"t": 0, "stats": out}, a.out)
    print(f"wrote {a.out}: ranking = max(all, decode) share; {moved} experts weigh more in decode")

for m in a.report:
    mk = R.load_mask(m)
    new = {i: sorted(set(mk.get(i, ())) - set(prev.get(i, ()))) for i in layers}

    def cut(sh):
        per = [float(sh[i][new[i]].sum()) if new[i] else 0.0 for i in layers]
        return 100 * sum(per) / len(per), 100 * max(per)

    ca, cd = cut(sh_a), cut(sh_d)
    print(f"{os.path.basename(m)}: {sum(len(v) for v in new.values())} experts beyond {os.path.basename(a.prev)} - "
          f"all {ca[0]:.2f}% (worst layer {ca[1]:.2f}%), decode {cd[0]:.2f}% ({cd[1]:.2f}%)")
