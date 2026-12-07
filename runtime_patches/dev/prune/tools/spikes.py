"""spikes.py: experts whose use spikes in time - from the per-minute snapshots of a dev-router-stats run.

    python3 spikes.py STATS.pt.snaps [--start STATS.start.pt] [--min-rows 50000] [--ratio 5] [--min-share 0.002]
                      [--out protect.json]

Snapshots are cumulative; consecutive differences give per-minute windows, merged until each has >= --min-rows routed
tokens (a minute of 18 concurrent games is ~5-30k tokens; small windows are noise). Per layer and expert: the overall
mass share s, the largest window share m; an expert is SPIKY when m >= --min-share and m / s >= --ratio (it is rare
overall but heavy for a while - a game or a phase that needs it). With 18 games interleaved, one game's spike is diluted
~18x in a window, so this is a weak detector; per-game stats (replay_games.py) are the strong one.
--out: {"layer": [ids]} of the spiky experts (masks.py --protect takes it). The report also lists, per K, how many
spiky experts the plain K-coldest mask would have pruned."""
import argparse
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rstats as R  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("snaps")
    p.add_argument("--start")
    p.add_argument("--min-rows", type=float, default=50000)
    p.add_argument("--ratio", type=float, default=5.0)
    p.add_argument("--min-share", type=float, default=0.002)
    p.add_argument("--out")
    a = p.parse_args()
    files = sorted(glob.glob(os.path.join(a.snaps, "*.pt")), key=lambda f: int(os.path.basename(f)[:-3]))
    if len(files) < 3:
        sys.exit(f"{len(files)} snapshots in {a.snaps}: need at least 3")
    prev = R.split_layers(R.load_file(a.start)["stats"])[0] if a.start else None
    windows, acc = [], None
    for f in files:
        cur = R.split_layers(R.load_file(f)["stats"])[0]
        if prev is not None:
            d = {i: cur[i] - prev[i] for i in cur}
            acc = d if acc is None else {i: acc[i] + d[i] for i in d}
            if min(R.rows_routed(acc).values()) >= a.min_rows:
                windows.append(acc)
                acc = None
        prev = cur
    total = R.pool(windows) if windows else None
    if not windows:
        sys.exit("no window reached --min-rows")
    layers = sorted(total)
    spiky = {}
    peak_ratio = []
    for i in layers:
        s = total[i][R.ROW_MASS] / total[i][R.ROW_MASS].sum()
        m = torch.stack([w[i][R.ROW_MASS] / w[i][R.ROW_MASS].sum().clamp(min=1e-30) for w in windows]).max(0).values
        r = m / s.clamp(min=1e-12)
        sel = (m >= a.min_share) & (r >= a.ratio)
        spiky[i] = sel.nonzero().flatten().tolist()
        peak_ratio.append(r)
    n = sum(len(v) for v in spiky.values())
    print(f"{len(files)} snapshots -> {len(windows)} windows of >= {a.min_rows:.0f} routed tokens; {n} spiky experts "
          f"(window share >= {a.min_share}, >= {a.ratio}x their overall share) over {len(layers)} layers")
    for k in (64, 128, 192):
        hit = sum(len(set(spiky[i]) & set(torch.argsort(total[i][R.ROW_MASS])[:k].tolist())) for i in layers)
        print(f"  among the {k} coldest per layer: {hit} spiky experts")
    if a.out:
        json.dump({str(i): spiky[i] for i in layers if spiky[i]}, open(a.out, "w"))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
