"""rstats.py: shared helpers for the router statistics written by the dev-router-stats runtime patch.

A stats file (torch.save) is {"t": epoch seconds, "stats": {layer name: float64 tensor [R, E]}} with, per MoE layer and
expert (E = the layer's expert count, 512 unpruned):
    row 0  routings (how many top-10 picks went to the expert)
    row 1  router mass (the sum of the renormalized top-10 weights of those picks)
    row 2  [calls, routed rows, 0, ...] (forward calls; tokens routed - padded rows excluded)
    row 3  top-1 picks (the expert had the row's largest weight)                       (R = 8 files only)
    rows 4-7  picks by weight: <= 0.1, (0.1, 0.25], (0.25, 0.4], > 0.4                 (R = 8 files only)
Files written before 2026-10-30 04:30 have R = 3 (no top-1 / histogram). Counts are cumulative since server start;
FILE.start.pt (a dump taken right after the server came up: startup runs + < 60 s of traffic) is subtracted.
Layer names: "...layers.N.mlp.experts" (target layers 0-47) and "mtp.layers.48.mlp.experts" (the MTP draft layer).

A server pruned with a mask ({layer: [pruned original ids]}) builds each pruned layer with its kept experts only,
numbered 0..E-1 in ascending original id: stat j of layer L is original expert kept_L[j] (see to_original).
"""
import json
import os
import re

import torch

N_EXPERTS = 512
ROW_ROUTINGS, ROW_MASS, ROW_META, ROW_TOP1 = 0, 1, 2, 3
ROWS_HIST = (4, 5, 6, 7)  # weight <= 0.1, <= 0.25, <= 0.4, > 0.4
_LAYER = re.compile(r"layers\.(\d+)\.mlp\.experts")


def load_file(path):
    """{"t", "stats"} of one stats file (or snapshot)."""
    return torch.load(path, map_location="cpu")


def split_layers(stats):
    """{name: buf} -> ({target layer index: buf}, {mtp layer index: buf})."""
    target, mtp = {}, {}
    for name, buf in stats.items():
        m = _LAYER.search(name)
        if m is None:
            continue
        (mtp if "mtp" in name else target)[int(m.group(1))] = buf.double()
    return target, mtp


def load_run(prefix, subtract_start=True, key="stats"):
    """A run's target-layer stats {layer: [R, E]} = PREFIX.pt minus PREFIX.start.pt (when present). PREFIX may also be
    a full path ending in .pt. key "stats_decode": the decode batches alone (the generated tokens; files written
    since 10-31 03:50 - older ones have no such key and raise)."""
    if prefix.endswith(".pt"):
        prefix = prefix[:-3]
    cur, _ = split_layers(load_file(prefix + ".pt")[key])
    if subtract_start and os.path.exists(prefix + ".start.pt"):
        start, _ = split_layers(load_file(prefix + ".start.pt").get(key, {}))
        cur = {i: b - start.get(i, torch.zeros_like(b)) for i, b in cur.items()}
    return cur


def pool(runs):
    """Sum of several {layer: [R, E]} (same layers / shapes); rows missing in some run are dropped."""
    out = {}
    rows = min(b.shape[0] for r in runs for b in r.values())
    for r in runs:
        for i, b in r.items():
            out[i] = out.get(i, 0) + b[:rows]
    return out


def has_extended(stats):
    """True when the stats carry the top-1 / histogram rows (R = 8)."""
    return all(b.shape[0] >= 8 for b in stats.values())


def rows_routed(stats):
    """Tokens routed per layer (row 2, column 1)."""
    return {i: float(b[ROW_META, 1]) for i, b in stats.items()}


def load_mask(path):
    """{layer: sorted list of pruned original ids} from a JSON mask ({"L": [ids]}) or a .pt ({L: bool[512]})."""
    if path.endswith(".json"):
        return {int(k): sorted(int(x) for x in v) for k, v in json.load(open(path)).items()}
    d = torch.load(path, map_location="cpu")
    return {int(k): sorted(v.nonzero().flatten().tolist()) for k, v in d.items()}


def save_mask(mask, path):
    """JSON {"L": [pruned original ids]} - the format VLLM_ARC3_EXPERT_PRUNE (and the inline notebook env) takes."""
    with open(path, "w") as f:
        json.dump({str(i): sorted(int(x) for x in mask[i]) for i in sorted(mask)}, f)


def kept_ids(mask, layer, n=N_EXPERTS):
    """Original ids a server pruned with `mask` keeps in `layer`, ascending (= its expert numbering)."""
    pruned = set(mask.get(layer, ()))
    return [e for e in range(n) if e not in pruned]


def to_original(stats, mask, n=N_EXPERTS):
    """Stats of a server pruned with `mask` (columns = kept experts) -> [R, n] in original ids (pruned columns = 0)."""
    out = {}
    for i, b in stats.items():
        kept = kept_ids(mask, i, n)
        assert b.shape[1] == len(kept), f"layer {i}: {b.shape[1]} experts in the stats, the mask keeps {len(kept)}"
        full = torch.zeros(b.shape[0], n, dtype=b.dtype)
        full[:, kept] = b
        full[ROW_META] = 0  # (row 2 is [calls, routed tokens], not per expert: copied as is)
        full[ROW_META, :b.shape[1]] = b[ROW_META]
        out[i] = full
    return out


def mass_share(stats, mask):
    """Per layer, the share of routings and of router mass that the experts in `mask` (original ids) got:
    {layer: (routing share, mass share)}; stats in original ids."""
    out = {}
    for i, b in stats.items():
        ids = list(mask.get(i, ()))
        if not ids:
            out[i] = (0.0, 0.0)
            continue
        out[i] = (float(b[ROW_ROUTINGS, ids].sum() / b[ROW_ROUTINGS].sum().clamp(min=1e-30)),
                  float(b[ROW_MASS, ids].sum() / b[ROW_MASS].sum().clamp(min=1e-30)))
    return out


def summarize_share(share):
    """(mean routing share, mean mass share, worst-layer mass share) over layers."""
    vals = list(share.values())
    return (sum(v[0] for v in vals) / len(vals), sum(v[1] for v in vals) / len(vals), max(v[1] for v in vals))
