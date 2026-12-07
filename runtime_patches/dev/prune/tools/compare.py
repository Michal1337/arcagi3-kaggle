"""compare.py: compare pruning masks and ranking criteria on router statistics.

    python3 compare.py masks A.json B.json
        per-layer overlap (Jaccard mean / min) and how many experts differ
    python3 compare.py cut MASK.json RUN [RUN ...]
        the share of routings / router mass MASK's experts get in the (unpruned) RUNs, next to the same-size mask rebuilt
        from those RUNs now, and what the experts that differ carry (is an older mask still the coldest set?)
    python3 compare.py criteria RUN [RUN ...] [--k 64,128]
        ranking by router mass vs by routing count: overlap of the K-masks, what each cuts, and the pruned experts'
        weight WHEN PICKED (mass / count; a rare expert with a high weight when picked is a specialist)
RUN: stats path prefix (rstats.py). Masks: {"layer": [pruned original ids]}."""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rstats as R  # noqa: E402


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def cmd_masks(x):
    a, b = R.load_mask(x.a), R.load_mask(x.b)
    layers = sorted(set(a) | set(b))
    j = [jaccard(a.get(i, ()), b.get(i, ())) for i in layers]
    d = [len(set(a.get(i, ())) ^ set(b.get(i, ()))) for i in layers]
    print(f"{len(layers)} layers: Jaccard mean {sum(j) / len(j):.3f}, min {min(j):.3f}; experts in one mask only: mean "
          f"{sum(d) / len(d):.1f}, max {max(d)} per layer; sizes A {sum(len(v) for v in a.values())}, "
          f"B {sum(len(v) for v in b.values())}")


def cmd_cut(x):
    mask = R.load_mask(x.mask)
    stats = R.pool([R.load_run(s) for s in x.runs])
    layers = sorted(stats)
    now = {i: torch.argsort(stats[i][R.ROW_MASS])[:len(mask.get(i, ()))].tolist() for i in layers}
    print(f"stats: {min(R.rows_routed(stats).values()) / 1e6:.1f}M routed tokens per layer")
    for label, m in (("mask", mask), ("rebuilt now", now)):
        c, w, mx = R.summarize_share(R.mass_share(stats, m))
        print(f"  {label:12s}: {100 * c:.3f}% of routings, {100 * w:.3f}% of mass (worst layer {100 * mx:.2f}%)")
    j = [jaccard(mask.get(i, ()), now[i]) for i in layers]
    extra = {i: sorted(set(mask.get(i, ())) - set(now[i])) for i in layers}
    _, w, mx = R.summarize_share(R.mass_share(stats, extra))
    print(f"  overlap (Jaccard) mean {sum(j) / len(j):.3f}, min {min(j):.3f}; the mask's experts outside the rebuilt one "
          f"carry {100 * w:.3f}% of the mass (worst layer {100 * mx:.2f}%)")


def cmd_criteria(x):
    stats = R.pool([R.load_run(s) for s in x.runs])
    layers = sorted(stats)
    allw = torch.cat([stats[i][R.ROW_MASS] / stats[i][R.ROW_ROUTINGS].clamp(min=1) for i in layers])
    q = torch.quantile(allw.double(), torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64))
    print(f"all experts' weight when picked: p10 {q[0]:.3f}, median {q[1]:.3f}, p90 {q[2]:.3f} (uniform top-10: 0.100)")
    for k in [int(v) for v in x.k.split(",")]:
        by_mass = {i: torch.argsort(stats[i][R.ROW_MASS])[:k].tolist() for i in layers}
        by_cnt = {i: torch.argsort(stats[i][R.ROW_ROUTINGS])[:k].tolist() for i in layers}
        j = sum(jaccard(by_mass[i], by_cnt[i]) for i in layers) / len(layers)
        print(f"K={k}: mass-mask vs count-mask overlap (Jaccard) {j:.3f}")
        for label, m in (("by mass", by_mass), ("by count", by_cnt)):
            c, w, _ = R.summarize_share(R.mass_share(stats, m))
            mw = torch.cat([stats[i][R.ROW_MASS, m[i]] / stats[i][R.ROW_ROUTINGS, m[i]].clamp(min=1) for i in layers])
            qq = torch.quantile(mw.double(), torch.tensor([0.5, 0.99], dtype=torch.float64))
            line = (f"  {label:9s}: cuts {100 * c:.3f}% of routings, {100 * w:.3f}% of mass; weight when picked median "
                    f"{qq[0]:.3f}, p99 {qq[1]:.3f}, max {float(mw.max()):.3f}")
            if R.has_extended(stats):
                strong = sum(float((stats[i][6] + stats[i][7])[m[i]].sum()) for i in layers)
                top1 = sum(float(stats[i][R.ROW_TOP1, m[i]].sum()) for i in layers)
                picks = sum(float(stats[i][R.ROW_ROUTINGS, m[i]].sum()) for i in layers)
                line += f"; of their picks top-1 {100 * top1 / max(picks, 1):.2f}%, weight > 0.25 {100 * strong / max(picks, 1):.2f}%"
            print(line)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("masks")
    s.add_argument("a")
    s.add_argument("b")
    s = sub.add_parser("cut")
    s.add_argument("mask")
    s.add_argument("runs", nargs="+")
    s = sub.add_parser("criteria")
    s.add_argument("runs", nargs="+")
    s.add_argument("--k", default="64,128")
    x = p.parse_args()
    {"masks": cmd_masks, "cut": cmd_cut, "criteria": cmd_criteria}[x.cmd](x)


if __name__ == "__main__":
    main()
