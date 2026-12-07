"""Equivalence test of runtime_patches "topk-verify" (MTP verification over each row's top-64
candidates) against the dense MRV2 path (FP32 copy + temperature + Qrita top-k/top-p +
rejection_sample), on fixed realistic logits.

    GPU=1 rt_env_g1.sh python3.12 -s scripts/test_topk_verify.py [--trials N] [--dtype bf16|fp32]

Needs a runtime with the patch applied (runtime_patches/apply.py SITE --only ...,topk-verify).
Checks: (1) the kept support (top-k then top-p) equals the dense path's finite set row by row;
(2) per-draw agreement of (num_sampled, tokens) between the two paths over many seeds;
(3) chi-square goodness of fit of both paths' outcome histograms to the exact distribution
implied by the dense path's processed logits (accept d1 w.p. p0(d1), ..., residual / bonus
draws); (4) greedy (temperature 0) requests bit-exact, mixed and all-greedy batches;
(5) timing of both paths at the server's verify shape.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch
import triton
import triton.language as tl

from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    ARC3_TOPK_CANDIDATES,
    _arc3_topk_support,
    arc3_topk_rejection_sample,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

V = 248320
NREQ, S = 14, 3  # 14 requests x (3 drafts + bonus) = 56 logits rows, as the server's decode step
MAXREQ = 16
dev = torch.device("cuda")


def make_logits(gen: torch.Generator, nrows: int, dtype: torch.dtype, tie_rows: bool = True) -> torch.Tensor:
    """Background N(0, 2.5) plus a peaked head of 40 tokens at 18..30 (top-1 prob at T 0.6 from
    ~0.3 to ~1); in BF16 the head's values tie often (0.125 spacing). Some rows get forced ties
    at the 20th/21st rank and around the top-p boundary."""
    x = torch.randn(nrows, V, generator=gen, device=dev) * 2.5
    for r in range(nrows):
        head = torch.randperm(V, generator=gen, device=dev)[:40]
        top = 24 + 6 * torch.rand((), generator=gen, device=dev)
        scale = 0.05 + 1.5 * float(torch.rand((), generator=gen, device=dev))
        gaps = -torch.log(torch.rand(40, generator=gen, device=dev)) * scale
        vals = top - torch.cumsum(gaps, 0)
        x[r, head] = vals
        if tie_rows and r % 3 == 0:
            # ties straddling the k = 20 cut, and a tied pair near the top
            order = torch.argsort(x[r], descending=True)
            x[r, order[18:23]] = x[r, order[19]].clone()
            x[r, order[2]] = x[r, order[1]].clone()
    return x.to(dtype)


def layout(gen):
    idx_mapping = (torch.randperm(MAXREQ, generator=gen, device=dev)[:NREQ]).to(torch.int32)
    expanded_idx_mapping = idx_mapping.repeat_interleave(S + 1)
    expanded_local_pos = torch.arange(S + 1, device=dev, dtype=torch.int32).repeat(NREQ)
    cu = torch.arange(0, NREQ * (S + 1) + 1, S + 1, device=dev, dtype=torch.int32)
    base = torch.randint(1000, 100000, (NREQ,), generator=gen, device=dev)
    pos = (base.repeat_interleave(S + 1) + expanded_local_pos).to(torch.int64)
    return idx_mapping, expanded_idx_mapping, expanded_local_pos, cu, pos


_HOST = {}


def host(t: torch.Tensor) -> np.ndarray:
    # the server reads these from host arrays (no device sync): cache per tensor version
    key = (id(t), t._version)
    if key not in _HOST:
        _HOST.clear() if len(_HOST) > 64 else None
        _HOST[key] = t.cpu().numpy()
    return _HOST[key]


def dense_processed(logits, expanded_idx_mapping, temp, top_k, top_p, temp_np, idx_np):
    """Sampler.apply_sampling_params for these requests (no logits processors)."""
    k_np, p_np = host(top_k)[idx_np], host(top_p)[idx_np]
    needs = (temp_np != 0) & ((temp_np != 1) | (k_np != V) | (p_np != 1))
    if not needs.any():
        return logits
    x = torch.empty_like(logits, dtype=torch.float32).copy_(logits)
    if not np.all((temp_np == 0) | (temp_np == 1)):
        apply_temperature(x, expanded_idx_mapping, temp)
    k = top_k[expanded_idx_mapping] if np.any(k_np != V) else None
    p = top_p[expanded_idx_mapping] if np.any(p_np != 1.0) else None
    if k is None and p is None:
        return x
    return apply_top_k_top_p(x, k, p)


def dense(logits, draft, cu, pos, idx_mapping, eim, elp, temp, top_k, top_p, seeds, temp_np, idx_np):
    x = dense_processed(logits, eim, temp, top_k, top_p, temp_np, idx_np)
    s, n = rejection_sample(x, None, draft, cu, pos, idx_mapping, eim, elp, temp, seeds, S)
    return s, n, x


def fast(logits, draft, cu, pos, idx_mapping, temp, top_k, top_p, seeds):
    return arc3_topk_rejection_sample(logits, draft, cu, pos, idx_mapping, temp, top_k, top_p, seeds, S)


@triton.jit
def _support_kernel(cv, cvs, ci, cis, eim_ptr, temp_ptr, k_ptr, p_ptr, keep_out, KC: tl.constexpr):
    row = tl.program_id(0)
    req = tl.load(eim_ptr + row)
    temp = tl.load(temp_ptr + req)
    vals, ids, keep = _arc3_topk_support(cv, cvs, ci, cis, row, temp, tl.load(k_ptr + req), tl.load(p_ptr + req), KC)
    tl.store(keep_out + row * KC + tl.arange(0, KC), keep.to(tl.int8))


def support_sets(logits, eim, temp, top_k, top_p):
    cv, ci = torch.topk(logits, ARC3_TOPK_CANDIDATES, dim=-1, sorted=False)
    keep = torch.empty(logits.shape[0], ARC3_TOPK_CANDIDATES, dtype=torch.int8, device=dev)
    _support_kernel[(logits.shape[0],)](cv, cv.stride(0), ci, ci.stride(0), eim, temp, top_k, top_p, keep, KC=ARC3_TOPK_CANDIDATES)
    return [set(ci[r][keep[r].bool()].tolist()) for r in range(logits.shape[0])]


def exact_outcome_probs(x: torch.Tensor, draft: torch.Tensor):
    """{req: {(accepted_len, token): prob}} from the dense processed logits (float64)."""
    p = torch.softmax(x.cpu().double(), dim=-1)
    d = draft.cpu()
    out = []
    for r in range(NREQ):
        rows = p[r * (S + 1) : (r + 1) * (S + 1)]
        drafts = [int(d[r * (S + 1) + i + 1]) for i in range(S)]
        probs = {}
        prefix = 1.0
        for a in range(S + 1):
            row = rows[a]
            if a < S:
                rej = drafts[a]
                nz = torch.nonzero(row > 0).flatten().tolist()
                for t in nz:
                    if t != rej:
                        probs[(a, t)] = probs.get((a, t), 0.0) + prefix * float(row[t])
                prefix *= float(row[rej]) if rej >= 0 else 0.0
            else:
                for t in torch.nonzero(row > 0).flatten().tolist():
                    probs[(a, t)] = probs.get((a, t), 0.0) + prefix * float(row[t])
        out.append(probs)
    return out


def chi2_sf(x: float, k: int) -> float:
    # survival function of chi-square(k) via the regularized upper incomplete gamma (series/CF)
    if x <= 0:
        return 1.0
    a, z = k / 2.0, x / 2.0
    if z < a + 1:
        s, term, n = 1.0 / a, 1.0 / a, 0
        while True:
            n += 1
            term *= z / (a + n)
            s += term
            if term < s * 1e-12:
                break
        return max(0.0, 1.0 - s * math.exp(-z + a * math.log(z) - math.lgamma(a)))
    b, c, d = z + 1 - a, 1e300, 1 / (z + 1 - a)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        h *= d * c
        if abs(d * c - 1) < 1e-12:
            break
    return math.exp(-z + a * math.log(z) - math.lgamma(a)) * h


def gof(counts: dict, probs: dict, n: int):
    """Chi-square GOF, cells with expected < 5 pooled into one."""
    stat, dof, pool_o, pool_e = 0.0, 0, 0, 0.0
    for key, pr in probs.items():
        e = pr * n
        o = counts.get(key, 0)
        if e >= 5:
            stat += (o - e) ** 2 / e
            dof += 1
        else:
            pool_o += o
            pool_e += e
    unknown = sum(c for k, c in counts.items() if k not in probs)
    pool_o += unknown
    if pool_e >= 5:
        stat += (pool_o - pool_e) ** 2 / pool_e
        dof += 1
    elif unknown:
        stat = float("inf")
    return stat, max(dof - 1, 1), chi2_sf(stat, max(dof - 1, 1)), unknown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20000)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--support-batches", type=int, default=60)
    a = ap.parse_args()
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    gen = torch.Generator(device=dev).manual_seed(1234)
    temp = torch.full((MAXREQ,), 0.6, device=dev)
    top_k = torch.full((MAXREQ,), 20, device=dev, dtype=torch.int32)
    top_p = torch.full((MAXREQ,), 0.95, device=dev)

    # (1) support equality over many rows
    mism, rows = 0, 0
    for b in range(a.support_batches):
        logits = make_logits(gen, NREQ * (S + 1), dtype)
        idx_mapping, eim, elp, cu, pos = layout(gen)
        idx_np = idx_mapping.cpu().numpy()
        x = dense_processed(logits, eim, temp, top_k, top_p, temp.cpu().numpy()[idx_np], idx_np)
        ours = support_sets(logits, eim, temp, top_k, top_p)
        for r in range(x.shape[0]):
            dense_set = set(torch.nonzero(torch.isfinite(x[r])).flatten().tolist())
            rows += 1
            if dense_set != ours[r]:
                mism += 1
                if mism <= 5:
                    print(f"  support mismatch row {r}: dense-only {sorted(dense_set - ours[r])[:8]} ours-only {sorted(ours[r] - dense_set)[:8]} (|dense| {len(dense_set)}, |ours| {len(ours[r])})")
    print(f"(1) support (top-k 20 then top-p 0.95 at T 0.6, {a.dtype} logits): {rows - mism}/{rows} rows identical")

    # fixed batch for the draw tests
    logits = make_logits(gen, NREQ * (S + 1), dtype)
    idx_mapping, eim, elp, cu, pos = layout(gen)
    idx_np = idx_mapping.cpu().numpy()
    temp_np = temp.cpu().numpy()[idx_np]
    x_ref = dense_processed(logits, eim, temp, top_k, top_p, temp_np, idx_np)
    # drafts: mostly from the target's top ranks, some outside the support, one placeholder
    draft = torch.zeros(NREQ * (S + 1), dtype=torch.int32, device=dev)
    pr = torch.softmax(x_ref, -1)
    for r in range(NREQ):
        for i in range(S):
            row = r * (S + 1) + i
            order = torch.argsort(pr[row], descending=True)
            choice = [0, 0, 1, 2, 4, 30][(r + i) % 6]
            draft[row + 1] = int(order[choice])
    draft[5 * (S + 1) + 2] = -1  # request 5, draft 2: a placeholder
    del pr
    probs = exact_outcome_probs(x_ref, draft)

    counts_d = [dict() for _ in range(NREQ)]
    counts_f = [dict() for _ in range(NREQ)]
    agree = total = 0
    seeds = torch.empty(MAXREQ, dtype=torch.int64, device=dev)
    t0 = time.time()
    for t in range(a.trials):
        seeds.random_(-(2**62), 2**62, generator=gen)
        sd, nd, _ = dense(logits, draft, cu, pos, idx_mapping, eim, elp, temp, top_k, top_p, seeds, temp_np, idx_np)
        sf, nf = fast(logits, draft, cu, pos, idx_mapping, temp, top_k, top_p, seeds)
        nd_c, nf_c, sd_c, sf_c = nd.cpu(), nf.cpu(), sd.cpu(), sf.cpu()
        for r in range(NREQ):
            kd = (int(nd_c[r]) - 1, int(sd_c[r, int(nd_c[r]) - 1]))
            kf = (int(nf_c[r]) - 1, int(sf_c[r, int(nf_c[r]) - 1]))
            counts_d[r][kd] = counts_d[r].get(kd, 0) + 1
            counts_f[r][kf] = counts_f[r].get(kf, 0) + 1
            same = int(nd_c[r]) == int(nf_c[r]) and torch.equal(sd_c[r, : int(nd_c[r])], sf_c[r, : int(nf_c[r])])
            agree += same
            total += 1
    print(f"(2) per-draw agreement dense vs top-k path: {agree}/{total} = {agree / total:.6f} ({time.time() - t0:.0f} s)")
    print("(3) chi-square GOF to the exact outcome distribution (accepted length, final token):")
    worst_d = worst_f = 1.0
    for r in range(NREQ):
        sdn, dofd, pd, ud = gof(counts_d[r], probs[r], a.trials)
        sfn, doff, pf, uf = gof(counts_f[r], probs[r], a.trials)
        worst_d, worst_f = min(worst_d, pd), min(worst_f, pf)
        mean_acc_exact = sum(k[0] * v for k, v in probs[r].items())
        mean_d = sum(k[0] * c for k, c in counts_d[r].items()) / a.trials
        mean_f = sum(k[0] * c for k, c in counts_f[r].items()) / a.trials
        print(f"  req {r:2d}: dense chi2 {sdn:8.1f} dof {dofd:3d} p {pd:.3f} | top-k chi2 {sfn:8.1f} dof {doff:3d} p {pf:.3f} | "
              f"mean accepted exact {mean_acc_exact:.4f} dense {mean_d:.4f} top-k {mean_f:.4f} | impossible outcomes {ud}/{uf}")
    # Fisher combination over the 14 requests
    def fisher(ps):
        stat = -2 * sum(math.log(max(p, 1e-300)) for p in ps)
        return chi2_sf(stat, 2 * len(ps))
    pds = [gof(counts_d[r], probs[r], a.trials)[2] for r in range(NREQ)]
    pfs = [gof(counts_f[r], probs[r], a.trials)[2] for r in range(NREQ)]
    print(f"  min p dense {worst_d:.3f}, top-k {worst_f:.3f}; Fisher combined p dense {fisher(pds):.3f}, top-k {fisher(pfs):.3f}")

    torch.cuda.empty_cache()
    # (4) greedy exactness: half the requests greedy, then all greedy (dense: raw logits)
    for label, greedy_mask in (("mixed", torch.arange(MAXREQ, device=dev) % 2 == 0), ("all-greedy", torch.ones(MAXREQ, dtype=torch.bool, device=dev))):
        tg = torch.where(greedy_mask, 0.0, temp)
        tg_np = tg.cpu().numpy()[idx_np]
        exact = tot = 0
        for t in range(500):
            seeds.random_(-(2**62), 2**62, generator=gen)
            lg = make_logits(gen, NREQ * (S + 1), dtype) if t % 50 == 0 else lg
            # drafts = the target argmax for some rows (so greedy accepts happen)
            dr = draft.clone()
            if t % 2 == 0:
                am = lg.float().argmax(-1).to(torch.int32)
                dr[1:] = torch.where(torch.arange(len(dr) - 1, device=dev) % 3 != 2, am[:-1], dr[1:])
            sd, nd, _ = dense(lg, dr, cu, pos, idx_mapping, eim, elp, tg, top_k, top_p, seeds, tg_np, idx_np)
            sf, nf = fast(lg, dr, cu, pos, idx_mapping, tg, top_k, top_p, seeds)
            g = torch.from_numpy(tg_np == 0)
            nd_c, nf_c, sd_c, sf_c = nd.cpu(), nf.cpu(), sd.cpu(), sf.cpu()
            for r in torch.nonzero(g).flatten().tolist():
                tot += 1
                exact += int(nd_c[r]) == int(nf_c[r]) and torch.equal(sd_c[r, : int(nd_c[r])], sf_c[r, : int(nf_c[r])])
        print(f"(4) greedy rows bit-exact ({label} batch): {exact}/{tot}")

    # (5) timing at the verify shape (56 rows), CUDA events, warm
    seeds.random_(-(2**62), 2**62, generator=gen)
    for name, fn in (
        ("dense", lambda: dense(logits, draft, cu, pos, idx_mapping, eim, elp, temp, top_k, top_p, seeds, temp_np, idx_np)),
        ("top-k", lambda: fast(logits, draft, cu, pos, idx_mapping, temp, top_k, top_p, seeds)),
        ("topk(64) alone", lambda: torch.topk(logits, ARC3_TOPK_CANDIDATES, dim=-1, sorted=False)),
    ):
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(200):
            fn()
        e1.record()
        torch.cuda.synchronize()
        print(f"(5) {name:15s} {e0.elapsed_time(e1) / 200 * 1000:7.1f} us per verify (GPU time incl. launch gaps)")


if __name__ == "__main__":
    main()
