"""prune_stats.py [STATS.pt]: per MoE layer, how skewed the routing is on our workload - the share of routings and of
router-weight mass that the coldest 12.5 / 25 / 37.5 / 50% of the 512 experts receive, and how many experts are never
routed; plus what pruning each fraction would free (2.76 MB per expert)."""
import sys

import torch

d = torch.load(sys.argv[1] if len(sys.argv) > 1 else "/home/user/arc3/fi071/router_stats.pt")
FR = (0.125, 0.25, 0.375, 0.5)
rows = []
for name, buf in sorted(d.items(), key=lambda kv: (len(kv[0]), kv[0])):
    cnt, mass, calls = buf[0], buf[1], int(buf[2, 0])
    tot, mtot = cnt.sum().item(), mass.sum().item()
    order = torch.argsort(mass)  # coldest by router-weight mass
    shares = []
    for f in FR:
        k = int(512 * f)
        shares.append((cnt[order[:k]].sum().item() / tot, mass[order[:k]].sum().item() / mtot))
    zero = int((cnt == 0).sum())
    rows.append((name, tot, calls, zero, shares))
print(f"{'layer':52s} {'routings':>10s} {'zero':>5s} " + " ".join(f"cold{int(f * 100):>3d}%(cnt/mass)" for f in FR))
agg = [[0.0, 0.0] for _ in FR]
for name, tot, calls, zero, shares in rows:
    print(f"{name[-52:]:52s} {int(tot):10d} {zero:5d} " + " ".join(f"{100 * c:7.3f}/{100 * m:6.3f}" for c, m in shares))
    for i, (c, m) in enumerate(shares):
        agg[i][0] += c / len(rows)
        agg[i][1] += m / len(rows)
print("mean over layers: " + "  ".join(f"cold {int(f * 100)}%: {100 * c:.3f}% of routings, {100 * m:.3f}% of mass, frees "
                                       f"{512 * f * 2.76 * 48 / 1024:.1f} GB" for f, (c, m) in zip(FR, agg)))
