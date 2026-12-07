"""spec_check.py DUMP_DIR OLD_MASK NEW_MASK: are the experts of NEW_MASK ever a token's dominant pick? Per-pick router data
from dev-router-dump files (DUMP_DIR/router_NNNN.pt: logits [rows, E] of one layer's router call, the calls in layer
order, 48 per forward) recorded on a server pruned with OLD_MASK (its kept experts numbered in ascending original id).
Per layer: top-10 with renormalized weights; for NEW_MASK's experts (those present) vs all experts: picks, top-1 picks,
picks with weight > 0.25 / > 0.4, and the largest weight they ever got."""
import glob
import json
import sys

import torch

files = sorted(glob.glob(f"{sys.argv[1]}/router_*.pt"))
old = {int(k): set(v) for k, v in json.load(open(sys.argv[2])).items()}
new = {int(k): set(v) for k, v in json.load(open(sys.argv[3])).items()}
L = 48
agg = {"new": [0, 0, 0, 0, 0.0], "all": [0, 0, 0, 0, 0.0]}  # picks, top1, >0.25, >0.4, max weight
present = absent = 0
tokens = 0
per_expert = []  # (layer, orig id, picks, top1, >0.25, max w) for NEW_MASK experts with any strong pick
for n, f in enumerate(files):
    d = torch.load(f)
    lg = d["logits"].float()
    if lg.shape[1] != 512 - len(old[n % L]):
        continue  # (an MTP-layer call or a layer mismatch)
    layer = n % L
    kept = [e for e in range(512) if e not in old[layer]]
    p = torch.softmax(lg, -1)
    w, ids = p.topk(d.get("k", 10), -1)
    w = w / w.sum(-1, keepdim=True)
    tokens += lg.shape[0]
    orig = torch.tensor(kept)[ids]  # [rows, 10] original ids
    for key, sel in (("all", None), ("new", new[layer])):
        if sel is None:
            m = torch.ones_like(orig, dtype=torch.bool)
        else:
            m = torch.isin(orig, torch.tensor(sorted(sel)))
        a = agg[key]
        a[0] += int(m.sum())
        a[1] += int(m[:, 0].sum())
        a[2] += int((m & (w > 0.25)).sum())
        a[3] += int((m & (w > 0.4)).sum())
        if m.any():
            a[4] = max(a[4], float(w[m].max()))
    if n < L:
        present += len(new[layer] - old[layer])
        absent += len(new[layer] & old[layer])
    for e in new[layer] - old[layer]:
        me = orig == e
        if me.any():
            s25 = int((me & (w > 0.25)).sum())
            if s25 or int(me[:, 0].sum()):
                per_expert.append((layer, e, int(me.sum()), int(me[:, 0].sum()), s25, float(w[me].max())))
print(f"{len(files)} router calls, ~{tokens // L} tokens per layer; NEW_MASK experts present in this (OLD_MASK) model: "
      f"{present} of {present + absent} (the rest were already pruned there)")
for key in ("all", "new"):
    picks, top1, s25, s40, mx = agg[key]
    print(f"  {key:4s} experts: {picks} picks, top-1 {100 * top1 / max(picks, 1):.2f}% of their picks, weight > 0.25 "
          f"{100 * s25 / max(picks, 1):.2f}%, > 0.4 {100 * s40 / max(picks, 1):.3f}%, max weight {mx:.3f}")
per_expert.sort(key=lambda r: -(r[3] + r[4]))
print(f"NEW_MASK experts with any top-1 or > 0.25 pick: {len(per_expert)}; the strongest:")
for layer, e, picks, top1, s25, mx in per_expert[:10]:
    print(f"  layer {layer:2d} expert {e:3d}: {picks} picks, {top1} top-1, {s25} with weight > 0.25, max {mx:.3f}")
