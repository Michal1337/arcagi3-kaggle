"""kl_compare.py A.jsonl B.jsonl [--json OUT] [--boot 300]: how far server B's next-token distributions are from server
A's on the same teacher-forced replies (kl_probe.py output of each).

Over the reply positions both share (same reference token): KL(A || B) at temperature 1 and 0.6 (log-probabilities / T,
renormalized over A's top-k ids; an id missing from B's top-k gets B's smallest listed log-probability), top-1 agreement
and the mean change of the reference token's log-probability (B - A, T = 1). Standard errors: a bootstrap over replies
(positions inside a reply are correlated, so resampling positions would understate them).
Reference points (2026-10-27, 49k positions, 52 replies, the int stack): base vs base (two passes of the same server) KL
0.106 at T=1 - the run-to-run floor of the stack (QSA top-k ties over the INT keys, batch-dependent kernels); route-core
6 0.128, route-core 5 0.144. Compare a candidate to base against base vs base, not against 0."""
import argparse
import json
import math
import random
import sys


def load(path):
    return {r["file"]: r for r in (json.loads(line) for line in open(path).read().splitlines() if line.strip())}


def kl(a_ids, a_lps, b_map, b_floor, temp):
    xa = [lp / temp for lp in a_lps]
    xb = [b_map.get(i, b_floor) / temp for i in a_ids]
    za = max(xa) + math.log(sum(math.exp(x - max(xa)) for x in xa))
    zb = max(xb) + math.log(sum(math.exp(x - max(xb)) for x in xb))
    return sum(math.exp(x - za) * ((x - za) - (y - zb)) for x, y in zip(xa, xb))


def per_reply(A, B):
    """[(n positions, sum KL T=1, sum KL T=0.6, top-1 agreements, sum dlogprob, n dlogprob)] per shared reply."""
    out = []
    for f in sorted(set(A) & set(B)):
        pa, pb = A[f]["positions"], B[f]["positions"]
        if len(pa) != len(pb):
            continue
        n = k1 = k6 = t1 = dl = nd = 0
        for (ida, lpa, ta, la), (idb, lpb, tb, lb) in zip(pa, pb):
            if ida != idb or not ta or not tb:
                continue
            bm = dict(zip(tb, lb))
            n += 1
            k1 += kl(ta, la, bm, min(lb), 1.0)
            k6 += kl(ta, la, bm, min(lb), 0.6)
            t1 += ta[0] == tb[0]
            if lpa is not None and lpb is not None:
                dl += lpb - lpa
                nd += 1
        if n:
            out.append((n, k1, k6, t1, dl, nd))
    return out


def stats(rows):
    n = sum(r[0] for r in rows)
    nd = sum(r[5] for r in rows) or 1
    return {"kl_t1": sum(r[1] for r in rows) / n, "kl_t06": sum(r[2] for r in rows) / n,
            "top1": sum(r[3] for r in rows) / n, "dlogprob": sum(r[4] for r in rows) / nd}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--json")
    p.add_argument("--boot", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    x = p.parse_args()
    rows = per_reply(load(x.a), load(x.b))
    if not rows:
        sys.exit("no shared replies")
    est = stats(rows)
    rng = random.Random(x.seed)
    boots = [stats([rows[rng.randrange(len(rows))] for _ in rows]) for _ in range(x.boot)]
    se = {k: (sum((b[k] - est[k]) ** 2 for b in boots) / max(len(boots) - 1, 1)) ** 0.5 for k in est}
    res = {"positions": sum(r[0] for r in rows), "replies": len(rows),
           **{k: round(v, 6) for k, v in est.items()}, **{f"{k}_se": round(v, 6) for k, v in se.items()}}
    print(f"{res['positions']} positions over {res['replies']} replies: KL(T=1) {est['kl_t1']:.5f} +- {se['kl_t1']:.5f}, "
          f"KL(T=0.6) {est['kl_t06']:.5f} +- {se['kl_t06']:.5f}; top-1 agreement {est['top1']:.4f} +- {se['top1']:.4f}; "
          f"reference-token logprob change {est['dlogprob']:+.5f} +- {se['dlogprob']:.5f}")
    if x.json:
        json.dump(res, open(x.json, "w"))


if __name__ == "__main__":
    main()
