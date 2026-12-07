"""blockver_ref.py: numpy reference for one speculative-decoding verification step.

Block verification: Sun, Mendlovic, Leviathan, Aharoni, Beirami, Ro, Suresh, "Block Verification Accelerates
Speculative Decoding", arXiv 2403.10444, Algorithm 2. Token verification: Algorithm 1 of the same paper
(= Leviathan et al. 2023, the vLLM rejection sampler). Relaxed acceptance (lossy): token verification that also
accepts a draft outright when the target gives it probability >= thr.

All functions are batched over N independent requests (one request = N of 1). G = number of drafts.
  p     [N, G+1, V]  target distributions, p[:, i] = M_b(. | c, X^i), i = 0..G (p[:, G]: the bonus position)
  q     [N, G, V]    draft distributions,  q[:, i] = M_s(. | c, X^i), i = 0..G-1
  x     [N, G]       draft tokens, x[:, i] ~ q[:, i]  (paper's X_{i+1})
  eta   [N, G]       acceptance uniforms in (0, 1]; eta[:, i] tests draft i + 1 (paper's eta_{i+1})
  noise the next token's randomness: [N] uniforms in [0, 1) (inverse CDF) or [N, V] Gumbel noise
        (argmax of log(dist) + noise: the vLLM sampler's Gumbel-max)
Returns tau [N] (number of accepted drafts, 0..G) and y [N] (the next token).

Algorithm 2 (block), paper indices i = 1..G, w_0 = 1, tau = 0:
  w_i = min(w_{i-1} * M_b(X_i | X^{i-1}) / M_s(X_i | X^{i-1}), 1)
  S_i = sum_x max(w_i * M_b(x | X^i) - M_s(x | X^i), 0)                       (i < G)
  h_i = S_i / (S_i + 1 - w_i)  for i < G   (1 when the denominator is 0, i.e. w_i = 1 and S_i = 0)
  h_G = w_G
  if eta_i <= h_i: tau = i          (no break: every sub-block is tested, the longest accepted wins)
  y ~ M_b(. | X^G) if tau == G else  p_res(x) = max(w_tau * M_b(x | X^tau) - M_s(x | X^tau), 0) / S_tau
"""
import numpy as np


def _sample(dist: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """One token per row of dist [N, V] (unnormalized, >= 0)."""
    if noise.ndim == 1:  # inverse CDF with a uniform in [0, 1)
        c = np.cumsum(dist, axis=-1)
        thr = noise * c[:, -1]
        return np.minimum((c <= thr[:, None]).sum(-1), dist.shape[-1] - 1)
    with np.errstate(divide="ignore"):
        logd = np.where(dist > 0, np.log(np.where(dist > 0, dist, 1.0)), -np.inf)
    return np.argmax(logd + noise, axis=-1)


def _take(a: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """a [N, V], idx [N] -> a[n, idx[n]]."""
    return np.take_along_axis(a, idx[:, None], axis=-1)[:, 0]


def block_weights(p, q, x):
    """w [N, G+1] (w[:, 0] = 1) and h [N, G] of Algorithm 2."""
    n, g = x.shape
    w = np.ones((n, g + 1))
    h = np.empty((n, g))
    for i in range(1, g + 1):
        pb, ps = _take(p[:, i - 1], x[:, i - 1]), _take(q[:, i - 1], x[:, i - 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(ps > 0, pb / np.where(ps > 0, ps, 1.0), np.inf)
            w[:, i] = np.minimum(w[:, i - 1] * ratio, 1.0)
        w[:, i] = np.where(w[:, i - 1] == 0, 0.0, w[:, i])
        if i < g:
            s = np.maximum(w[:, i, None] * p[:, i] - q[:, i], 0.0).sum(-1)
            den = s + 1.0 - w[:, i]
            with np.errstate(divide="ignore", invalid="ignore"):
                h[:, i - 1] = np.where(den > 0, s / np.where(den > 0, den, 1.0), 1.0)
        else:
            h[:, i - 1] = w[:, i]
    return w, h


def block_verify(p, q, x, eta, noise, residual_weight=True):
    """Algorithm 2. residual_weight=False is a deliberately wrong variant (token residual) for the tests' power."""
    n, g = x.shape
    w, h = block_weights(p, q, x)
    tau = np.zeros(n, dtype=np.int64)
    for i in range(1, g + 1):
        tau = np.where(eta[:, i - 1] <= h[:, i - 1], i, tau)
    rows = np.arange(n)
    wt = w[rows, tau] if residual_weight else np.ones(n)
    pt = p[rows, tau]
    qt = q[rows, np.minimum(tau, g - 1)]
    res = np.maximum(wt[:, None] * pt - qt, 0.0)
    bonus = tau == g
    dist = np.where(bonus[:, None], pt, res)
    dist = np.where(dist.sum(-1, keepdims=True) > 0, dist, pt)  # never taken with positive probability
    return tau, _sample(dist, noise)


def token_verify(p, q, x, eta, noise, relaxed_thr=None):
    """Algorithm 1 as the vLLM kernel runs it: accept while p(x) > eta * q(x) (min(1, p / q) >= eta up to ties).
    relaxed_thr: also accept when p(x) >= relaxed_thr (lossy)."""
    n, g = x.shape
    tau = np.zeros(n, dtype=np.int64)
    going = np.ones(n, dtype=bool)
    for i in range(g):
        pb, ps = _take(p[:, i], x[:, i]), _take(q[:, i], x[:, i])
        acc = pb > eta[:, i] * ps
        if relaxed_thr is not None:
            acc |= pb >= relaxed_thr
        going &= acc
        tau += going
    rows = np.arange(n)
    pt = p[rows, tau]
    qt = q[rows, np.minimum(tau, g - 1)]
    res = np.maximum(pt - qt, 0.0)
    dist = np.where((tau == g)[:, None], pt, res)
    dist = np.where(dist.sum(-1, keepdims=True) > 0, dist, pt)
    return tau, _sample(dist, noise)


# ---- expectations over eta given the drafts (variance-free accepted lengths) ----

def expected_tau_token(p, q, x, relaxed_thr=None):
    """E[tau | drafts] = sum_i prod_{j <= i} a_j, a_j = min(1, p / q) (1 when relaxed and p >= thr)."""
    n, g = x.shape
    run = np.ones(n)
    tot = np.zeros(n)
    for i in range(g):
        pb, ps = _take(p[:, i], x[:, i]), _take(q[:, i], x[:, i])
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.minimum(np.where(ps > 0, pb / np.where(ps > 0, ps, 1.0), 1.0), 1.0)
        if relaxed_thr is not None:
            a = np.where(pb >= relaxed_thr, 1.0, a)
        run = run * a
        tot += run
    return tot


def expected_tau_block(p, q, x):
    """E[tau | drafts] = sum_i i * h_i * prod_{j > i} (1 - h_j)."""
    _, h = block_weights(p, q, x)
    n, g = x.shape
    tot = np.zeros(n)
    tail = np.ones(n)  # prod_{j > i} (1 - h_j)
    for i in range(g, 0, -1):
        tot += i * h[:, i - 1] * tail
        tail = tail * (1.0 - h[:, i - 1])
    return tot


def relaxed_first_token_tv(p0, q0, thr):
    """TV between the first emitted token's distribution under relaxed acceptance and p0 (rows [N, V])."""
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.minimum(np.where(q0 > 0, p0 / np.where(q0 > 0, q0, 1.0), 1.0), 1.0)
    a = np.where(p0 >= thr, 1.0, a)
    acc = q0 * a
    rej = 1.0 - acc.sum(-1, keepdims=True)
    res = np.maximum(p0 - q0, 0.0)
    z = res.sum(-1, keepdims=True)
    res = np.where(z > 0, res / np.where(z > 0, z, 1.0), p0)
    out = acc + rej * res
    return 0.5 * np.abs(out - p0).sum(-1)


if __name__ == "__main__":
    # smoke: G = 1 block == token; random cases agree in distribution with exact formulas
    rng = np.random.default_rng(0)
    n, g, v = 5, 3, 6
    p = rng.dirichlet(np.ones(v), size=(n, g + 1))
    q = rng.dirichlet(np.ones(v), size=(n, g))
    x = np.stack([[rng.choice(v, p=q[k, i]) for i in range(g)] for k in range(n)])
    eta = rng.uniform(size=(n, g))
    print("block", block_verify(p, q, x, eta, rng.uniform(size=n)))
    print("token", token_verify(p, q, x, eta, rng.uniform(size=n)))
    print("E tau block", expected_tau_block(p, q, x), "token", expected_tau_token(p, q, x))
