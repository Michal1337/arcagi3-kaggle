"""test_exact.py: exactness of block verification (and token verification) by test, on toy autoregressive models.

Target / draft = fixed random conditional distributions over V tokens given the last k_t / k_d tokens (some
entries zeroed: a top-k-like target support, a draft-vocabulary-like draft support). G = 3 drafts. Chains are
iterated (draft G tokens, verify, append tau accepted + the next token) until they have L tokens; the empirical
joint of the first L tokens is chi-square tested against the exact target joint.

RNG modes:
  fresh  every draw independent (the algorithm as in the paper)
  poskey vLLM's keying: the acceptance uniform of the row at absolute position P is U[P] (tl.rand(seed, P)), the
         draft at position P is drawn with Gumbel noise G_d[P - 1] (murmur3(seed, P - 1 + salt, token)), the
         resampled token at row P with G_r[P] - one fixed stream per request, reused by the next step
  fixkey the block-verify patch's keying: U[(step start, i)], G_d[(source position, draft index)], G_r[P]
  fixeta / fixdraft  only one of the two keys changed (both are needed)
Also: E[tokens per step] = 1 + E[tau], exactly (all draft sequences enumerated, eta integrated out) per context.
"""
import itertools
import sys
import time

import numpy as np
import torch

from blockver_ref import block_verify, expected_tau_block, expected_tau_token, token_verify

G = 3


def chi2_sf(x2: float, df: int) -> float:
    return float(torch.special.gammaincc(torch.tensor(df / 2.0, dtype=torch.float64),
                                         torch.tensor(x2 / 2.0, dtype=torch.float64)))


def sparsify(rng, rows, frac):
    keep = rng.uniform(size=rows.shape) >= frac
    keep[np.arange(rows.shape[0]), rows.argmax(-1)] = True
    rows = rows * keep
    return rows / rows.sum(-1, keepdims=True)


class Toy:
    def __init__(self, seed, V, kt, kd, conc_t=0.5, conc_d=0.5, sp_t=0.3, sp_d=0.2, lam=0.5):
        rng = np.random.default_rng(seed)
        self.V, self.kt, self.kd, self.K = V, kt, kd, max(kt, kd)
        self.T = sparsify(rng, rng.dirichlet(np.full(V, conc_t), size=V ** kt), sp_t)
        # draft: lam * (target averaged over the context tokens it cannot see) + (1 - lam) * its own noise
        Tk = self.T.reshape((V,) * kt + (V,))
        if kd < kt:
            Tk = Tk.mean(axis=tuple(range(kt - kd)))
        elif kd > kt:
            Tk = np.broadcast_to(Tk, (V,) * (kd - kt) + Tk.shape)
        base = Tk.reshape(V ** kd, V)
        self.D = sparsify(rng, lam * base + (1 - lam) * rng.dirichlet(np.full(V, conc_d), size=V ** kd), sp_d)
        self.desc = f"V={V} k_t={kt} k_d={kd} conc={conc_t}/{conc_d} sparse={sp_t}/{sp_d} lam={lam}"

    def idx(self, toks, k):
        """toks [..., >= k] -> context index of the last k tokens."""
        out = np.zeros(toks.shape[:-1], dtype=np.int64)
        for j in range(k):
            out = out * self.V + toks[..., toks.shape[-1] - k + j]
        return out

    def joint(self, L):
        """Exact target probability of each first-L sequence (index = base-V number, first token most significant)."""
        seqs = np.array(list(itertools.product(range(self.V), repeat=L)))
        n = len(seqs)
        hist = np.concatenate([np.zeros((n, self.K), dtype=np.int64), seqs], 1)
        prob = np.ones(n)
        for j in range(L):
            ctx = self.idx(hist[:, : self.K + j], self.kt)
            prob *= self.T[ctx, hist[:, self.K + j]]
        return prob

    def exact_tokens_per_step(self):
        """1 + E[tau] for every context (the K last tokens), block and token, drafts enumerated."""
        V, K = self.V, self.K
        ctxs = np.array(list(itertools.product(range(V), repeat=K)))
        drafts = np.array(list(itertools.product(range(V), repeat=G)))
        res = []
        for c in ctxs:
            buf = np.concatenate([np.broadcast_to(c, (len(drafts), K)), drafts], 1)
            p = np.stack([self.T[self.idx(buf[:, : K + i], self.kt)] for i in range(G + 1)], 1)
            q = np.stack([self.D[self.idx(buf[:, : K + i], self.kd)] for i in range(G)], 1)
            px = np.prod(np.take_along_axis(q, drafts[:, :, None], -1)[..., 0], -1)
            eb = (px * expected_tau_block(p, q, drafts)).sum()
            et = (px * expected_tau_token(p, q, drafts)).sum()
            res.append((1 + et, 1 + eb))
        return np.array(res)


def gumbel(rng, shape):
    return -np.log(-np.log(rng.uniform(np.finfo(float).tiny, 1.0, size=shape)))


def simulate(toy, N, L, method, rng, mode="fresh"):
    """First L tokens of N chains; returns (tokens [N, L], total steps)."""
    V, K = toy.V, toy.K
    width = K + L + G + 1
    hist = np.zeros((N, width), dtype=np.int64)
    ln = np.zeros(N, dtype=np.int64)
    steps = 0
    first = None
    # keyed modes: (acceptance-uniform key, draft-noise key), "pos" = vLLM, "step" = the block-verify patch
    keys = {"poskey": ("pos", "pos"), "fixkey": ("step", "step"), "fixeta": ("step", "pos"),
            "fixdraft": ("pos", "step")}.get(mode)
    keyed = keys is not None
    if keyed:
        U = 1.0 - rng.uniform(size=(N, width) if keys[0] == "pos" else (N, width, G))  # (0, 1]
        Gd = gumbel(rng, (N, width, V) if keys[1] == "pos" else (N, width, G, V))
        Gr = gumbel(rng, (N, width, V))
    for _ in range(L):
        act = np.nonzero(ln < L)[0]
        if len(act) == 0:
            break
        n = len(act)
        steps += n
        base = K + ln[act]  # slot of the first new token; row 0's input token is at base - 1
        buf = np.zeros((n, K + G), dtype=np.int64)
        buf[:, :K] = hist[act[:, None], base[:, None] - K + np.arange(K)]
        p = np.empty((n, G + 1, V))
        q = np.empty((n, G, V))
        x = np.empty((n, G), dtype=np.int64)
        for i in range(G + 1):
            p[:, i] = toy.T[toy.idx(buf[:, : K + i], toy.kt)]
            if i < G:
                q[:, i] = toy.D[toy.idx(buf[:, : K + i], toy.kd)]
                if keyed:  # draft at slot base + i, keyed by its source slot base + i - 1 (and i: fixkey)
                    with np.errstate(divide="ignore"):
                        lq = np.log(q[:, i])
                    gd = Gd[act, base - 1 + i] if keys[1] == "pos" else Gd[act, base - 1 + i, i]
                    x[:, i] = np.argmax(lq + gd, -1)
                else:
                    c = np.cumsum(q[:, i], -1)
                    x[:, i] = np.minimum((c <= rng.uniform(size=n)[:, None] * c[:, -1:]).sum(-1), V - 1)
                buf[:, K + i] = x[:, i]
        if keyed:
            if keys[0] == "pos":
                eta = U[act[:, None], base[:, None] - 1 + np.arange(G)]
            else:
                eta = U[act, base - 1]
            tau0, _ = method(p, q, x, eta, rng.uniform(size=n))  # tau first, then the resample row's noise
            noise = Gr[act, base - 1 + tau0]
            tau, y = method(p, q, x, eta, noise)
            assert (tau == tau0).all()
        else:
            eta = 1.0 - rng.uniform(size=(n, G))
            tau, y = method(p, q, x, eta, rng.uniform(size=n))
        for j in range(G + 1):
            tok = np.where(j < tau, x[:, min(j, G - 1)], y)
            ok = j <= tau
            sl = np.minimum(base + j, width - 1)
            hist[act[ok], sl[ok]] = tok[ok]
        ln[act] += tau + 1
        if first is None:
            first = float((tau + 1).mean())
    return hist[:, K : K + L], steps, first


def chi2_test(toy, L, method, N, chunk, seed, mode="fresh"):
    rng = np.random.default_rng(seed)
    V = toy.V
    counts = np.zeros(V ** L, dtype=np.int64)
    done = 0
    while done < N:
        n = min(chunk, N - done)
        toks, _, _ = simulate(toy, n, L, method, rng, mode)
        idx = np.zeros(n, dtype=np.int64)
        for j in range(L):
            idx = idx * V + toks[:, j]
        counts += np.bincount(idx, minlength=V ** L)
        done += n
    pr = toy.joint(L)
    exp = pr * N
    bad = int(counts[pr == 0].sum())  # sequences of target probability 0 must never appear
    big = exp >= 5
    x2 = float((((counts[big] - exp[big]) ** 2) / exp[big]).sum())
    so, se = counts[~big].sum(), exp[~big].sum()
    df = int(big.sum()) - 1
    if se > 0:
        x2 += (so - se) ** 2 / se
        df += 1
    tv = 0.5 * np.abs(counts / N - pr).sum()
    return x2, df, chi2_sf(x2, df), bad, tv


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
    L = 4
    toys = [
        Toy(1, V=3, kt=1, kd=1),
        Toy(2, V=4, kt=2, kd=1, lam=0.3),
        Toy(3, V=5, kt=2, kd=2, conc_t=0.3, sp_t=0.4, lam=0.6),
        Toy(4, V=5, kt=1, kd=2, conc_t=1.0, conc_d=0.3, sp_d=0.4, lam=0.2),
    ]
    methods = {
        "block": block_verify,
        "token": token_verify,
        "block-wrong-residual": lambda p, q, x, e, nz: block_verify(p, q, x, e, nz, residual_weight=False),
    }
    print(f"chi-square of the first L={L} tokens vs the exact target joint, N={N} chains per row, G={G}")
    for t, toy in enumerate(toys):
        print(f"\n[toy {t}] {toy.desc}")
        for name, m in methods.items():
            modes = {"block": ("fresh", "poskey", "fixkey", "fixeta", "fixdraft"), "token": ("fresh", "poskey")}.get(
                name, ("fresh",))
            for mode in modes:
                t0 = time.time()
                x2, df, pv, bad, tv = chi2_test(toy, L, m, N, 100_000, 100 + t, mode)
                print(f"  {name:22s} {mode:6s} X2={x2:10.1f} df={df:4d} p={pv:.3g} impossible={bad} "
                      f"TV={tv:.5f} ({time.time() - t0:.0f}s)")
        tps = toy.exact_tokens_per_step()
        d = tps[:, 1] - tps[:, 0]
        print(f"  exact tokens/step over {len(tps)} contexts: token mean {tps[:, 0].mean():.4f}, block mean "
              f"{tps[:, 1].mean():.4f}, block - token: min {d.min():+.2e} mean {d.mean():+.4f} max {d.max():+.4f}")
        # Monte Carlo check of the exact numbers at the all-zero context (every chain's first step)
        rng = np.random.default_rng(7)
        mc = []
        for m in (token_verify, block_verify):
            _, _, first = simulate(toy, 400_000, 1, m, rng)
            mc.append(first)
        print(f"  first step (context 0): exact token {tps[0, 0]:.4f} block {tps[0, 1]:.4f} | Monte Carlo "
              f"token {mc[0]:.4f} block {mc[1]:.4f} (+-{2 * 1.0 / np.sqrt(400_000):.4f})")
    print("\nrandom model pairs: exact tokens/step, block - token (min over contexts must be >= 0)")
    worst = np.inf
    gains = []
    for s in range(200):
        r = np.random.default_rng(1000 + s)
        toy = Toy(1000 + s, V=int(r.integers(3, 6)), kt=int(r.integers(1, 3)), kd=int(r.integers(1, 3)),
                  conc_t=float(r.uniform(0.2, 2)), conc_d=float(r.uniform(0.2, 2)), sp_t=float(r.uniform(0, 0.5)),
                  sp_d=float(r.uniform(0, 0.5)), lam=float(r.uniform(0, 0.9)))
        tps = toy.exact_tokens_per_step()
        worst = min(worst, (tps[:, 1] - tps[:, 0]).min())
        gains.append(tps[:, 1].mean() / tps[:, 0].mean() - 1)
    gains = np.array(gains)
    print(f"  200 pairs: min over all contexts of (block - token) = {worst:+.3e}; mean-context gain "
          f"{gains.mean() * 100:.2f}% (min {gains.min() * 100:.2f}%, max {gains.max() * 100:.2f}%)")


if __name__ == "__main__":
    main()
