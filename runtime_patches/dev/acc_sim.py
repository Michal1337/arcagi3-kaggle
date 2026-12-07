"""acc_sim.py ACCLOG.npy: how much would an adaptive draft length gain? Rows (one per request per verify cycle, MTP4,
probabilistic drafting): q(x_1..4) = the draft's probability of its sampled token, max q_1..4, accepted (0..4).
P(accept_i | 1..i-1 accepted, q_i) is fitted by q-bins on half the rows, policies are scored on the other half:
fixed L = 1..4, and per-request L = the longest prefix whose predicted survival >= tau (drafting stays at 4 steps).
Step-time model from the replay25 MTP2/3/4 step times (35.79 / 39.27 / 44.72 ms at 25 contexts): one more draft
position = one more draft step (c_draft) + 25 more verify tokens; the draft-step share is a parameter."""
import sys

import numpy as np

d = np.load(sys.argv[1])
k = (d.shape[1] - 1) // 2
q, mx, acc = d[:, 0 : 2 * k : 2], d[:, 1 : 2 * k : 2], d[:, -1].astype(int)  # the logger interleaves q, max
n = len(d)
print(f"{n} verify cycles (requests x steps), k={k}; mean accepted {acc.mean():.4f} -> acceptance length {1 + acc.mean():.4f}")
print("per-position acceptance:", [round(float((acc > i).mean()), 4) for i in range(k)])
print("conditional P(acc_i | acc_<i):", [round(float((acc > i).sum() / max(1, (acc >= i).sum())), 4) for i in range(k)])
rng = np.random.default_rng(0)
idx = rng.permutation(n)
tr, te = idx[: n // 2], idx[n // 2 :]
BINS = np.array([0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001])


def fit(feat):
    """per position: P(accept | reached, feat bin) on the training rows"""
    tab = np.zeros((k, len(BINS) - 1))
    for i in range(k):
        reached = acc[tr] >= i
        b = np.clip(np.digitize(feat[tr, i], BINS) - 1, 0, len(BINS) - 2)
        for j in range(len(BINS) - 1):
            m = reached & (b == j)
            tab[i, j] = (acc[tr][m] > i).mean() if m.sum() > 20 else np.nan
        # fill sparse bins with the position's mean
        tab[i] = np.where(np.isnan(tab[i]), (acc[tr][reached] > i).mean(), tab[i])
    return tab


for fname, feat in (("q(x)", q), ("max q", mx)):
    tab = fit(feat)
    print(f"\nP(accept | reached, {fname} bin), position 1..{k}:")
    for j in range(len(BINS) - 1):
        cnt = int(((feat[te, 0] >= BINS[j]) & (feat[te, 0] < BINS[j + 1])).sum())
        print(f"  [{BINS[j]:.2f},{BINS[j + 1]:.2f}) " + " ".join(f"{tab[i, j]:.3f}" for i in range(k)) + f"   (pos1 test rows {cnt})")
    b = np.clip(np.digitize(feat[te], BINS) - 1, 0, len(BINS) - 2)
    p = np.take_along_axis(tab, b.T, axis=1).T  # [rows, k] predicted conditional acceptance
    surv = np.cumprod(p, axis=1)
    a = acc[te]
    steps = np.array([35.79, 39.27, 44.72])  # MTP2, 3, 4 at 25 contexts
    for c_draft in (0.5, 1.0, 1.5):
        # step(L verified, D drafted) = base + D * c_draft + L * c_ver(L); marginal verify cost per position from the
        # MTP2->3 / 3->4 increments minus one draft step
        inc = np.diff(steps)  # [3.48, 5.45]
        c_ver = np.array([inc[0], inc[0], inc[0], inc[1]]) - c_draft  # cost of verifying position 1..4 (25 requests)
        base = steps[1] - 3 * c_draft - c_ver[:3].sum()

        def step_ms(Lmean_per_pos, drafted):
            return base + drafted * c_draft + (Lmean_per_pos * c_ver).sum()

        res = []
        for L in range(1, k + 1):
            tok = 1 + np.minimum(a, L).mean()
            reach = np.array([1.0 if i < L else 0.0 for i in range(k)])
            res.append((f"fixed L={L}", tok, step_ms(reach, L)))
        for tau in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
            L = (surv >= tau).sum(axis=1)  # survival is non-increasing -> a prefix
            tok = 1 + np.minimum(a, L).mean()
            reach = np.array([(L > i).mean() for i in range(k)])
            res.append((f"adaptive tau={tau:.2f} (mean L {L.mean():.2f})", tok, step_ms(reach, k)))
        ref = [r for r in res if r[0] == "fixed L=3"][0]
        ref_tps = ref[1] / ref[2]
        print(f"\n[{fname}] draft step {c_draft} ms (base {base:.1f} ms, verify ms per position {np.round(c_ver, 2).tolist()}):")
        for name, tok, st in res:
            print(f"  {name:34s} tokens/cycle {tok:.4f}  step {st:6.2f} ms  tok/s vs fixed L=3 {100 * (tok / st / ref_tps - 1):+6.2f}%")
