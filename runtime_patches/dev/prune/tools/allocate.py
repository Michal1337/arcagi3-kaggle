"""allocate.py: spread a pruning budget over the layers by measured sensitivity (kl_sweep.py results).

    python3 allocate.py --sweep DIR/sweep.json [DIR2/sweep.json ...] --stats RUN [RUN ...] --total T --out MASK.json
                        [--bucket 32] [--keep-min 128] [--guard-top1-share 0.3] [--guard-strong-share 0.1] [--games GAMEDIR]
                        [--max-extrapolate 1.0]

Per layer, the single-layer sweep results give a cost curve: KL excess over the base floor (mean of the floor passes,
0 when none) at the measured K (and 0 at K = 0), linearly interpolated; beyond the largest measured K the last slope is
continued for up to --max-extrapolate x that K, and further buckets are not allowed. A greedy pass adds, among all layers,
the bucket of --bucket experts with the smallest cost increase, until T experts are pruned (T: the total over all
target layers; per-layer counts are multiples of --bucket). The experts themselves are masks.py's candidates (coldest by
mass, specialist guard). Prints the per-layer counts and the predicted total KL excess - the sum of the per-layer costs,
which assumes the layers' effects add up; measure the result with kl_sweep.py --plan to check that assumption."""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import masks as M  # noqa: E402
import rstats as R  # noqa: E402


def curves(sweeps):
    floor, pts = [], {}
    for s in sweeps:
        floor += [f["kl_t1"] for f in s.get("floor", [])]
        for r in s["results"]:
            if r.get("k") is not None and len(r["layers"]) == 1:
                pts.setdefault(r["layers"][0], {})[r["k"]] = r["kl_t1"]
    base = sum(floor) / len(floor) if floor else 0.0
    return base, {i: sorted([(0, 0.0)] + [(k, max(v - base, 0.0)) for k, v in d.items()]) for i, d in pts.items()}


def cost(curve, k, max_extra):
    """interpolated KL excess at k; None beyond the allowed extrapolation."""
    for (k0, c0), (k1, c1) in zip(curve, curve[1:]):
        if k0 <= k <= k1:
            return c0 + (c1 - c0) * (k - k0) / max(k1 - k0, 1)
    (k0, c0), (k1, c1) = curve[-2], curve[-1]
    if k > k1 * (1 + max_extra):
        return None
    return c1 + (c1 - c0) / max(k1 - k0, 1) * (k - k1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep", nargs="+", required=True)
    p.add_argument("--stats", nargs="+", required=True)
    p.add_argument("--total", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bucket", type=int, default=32)
    p.add_argument("--keep-min", type=int, default=128)
    M.add_guard_args(p)
    p.add_argument("--games")
    p.add_argument("--max-extrapolate", type=float, default=1.0)
    a = p.parse_args()
    base, cur = curves([json.load(open(s)) for s in a.sweep])
    stats = R.pool([R.load_run(s) for s in a.stats])
    missing = [i for i in stats if i not in cur or len(cur[i]) < 2]
    if missing:
        sys.exit(f"no sweep result for layers {missing}: sweep every layer first")
    guard = M.guard_of(stats, a)
    if a.games:
        for f in glob.glob(os.path.join(a.games, "game_*.pt")):
            for i, ids in M.guard_of(R.split_layers(R.load_file(f)["stats"])[0], a).items():
                guard.setdefault(i, set()).update(ids)
    cands = M.candidates(stats, {}, "mass")
    avail = {i: [e for e in c if e not in guard.get(i, set())][:R.N_EXPERTS - a.keep_min] for i, c in cands.items()}
    k = {i: 0 for i in stats}
    total_cost = 0.0
    while sum(k.values()) + a.bucket <= a.total:
        best, inc = None, None
        for i in stats:
            nk = k[i] + a.bucket
            if nk > len(avail[i]):
                continue
            c0, c1 = cost(cur[i], k[i], a.max_extrapolate), cost(cur[i], nk, a.max_extrapolate)
            if c1 is None:
                continue
            if inc is None or c1 - c0 < inc:
                best, inc = i, c1 - c0
        if best is None:
            print(f"stopped at {sum(k.values())}: no layer can take another bucket within the measured range")
            break
        k[best] += a.bucket
        total_cost += inc
    mask = {i: sorted(avail[i][:k[i]]) for i in stats}
    R.save_mask(mask, a.out)
    ks = sorted(k.values())
    print(f"floor KL {base:.5f}; {sum(ks)} experts over {len(ks)} layers (per layer {ks[0]}-{ks[-1]}, median "
          f"{ks[len(ks) // 2]}, distinct {sorted(set(ks))}); predicted KL excess (additive) {total_cost:.5f} -> {a.out}")
    print("  per layer: " + " ".join(f"L{i}:{k[i]}" for i in sorted(k)))


if __name__ == "__main__":
    main()
