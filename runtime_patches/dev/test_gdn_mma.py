"""test_gdn_mma.py: the CUDA DEFER verify (gdn_mma.cu) and the Triton DEFER verify against an fp64 torch reference.

The reference replays the same math sequentially in fp64 from the same bf16 state and fp32 history: REF_N without any
intermediate rounding (the new kernel's math), REF_R with the replayed state rounded to bf16 where round[j] != 0 (the
Triton kernel's math). Errors per quantity: rel_max = max|x - ref| / max|ref|, rel_mean = mean|x - ref| / mean|ref|,
over outputs (valid tokens of real rows), records written this step (corrections, gates, keys) and flushed states.
Also checks: padding rows give exact zeros, everything outside the written regions is untouched (equal to the Triton
run's), and a batched launch equals per-row launches bitwise (no cross-program race; the key double buffer).
Run in the patched runtime with VLLM_ARC3_GDN_DEFER=8; GDN_MMA_IMPL=patched routes through gr.gdn_recoverssm_verify
with VLLM_ARC3_GDN_VERIFY_MMA=1 (the integration check) instead of gdn_mma.verify.
"""
import itertools
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vllm.model_executor.layers.mamba.ops.arc3_gdn_recoverssm as gr  # noqa: E402

PATCHED = os.environ.get("GDN_MMA_IMPL", "") == "patched"
MMA_CALLS = [0]
if PATCHED:
    # the patched runtime (gdn-verify-mma): gr.gdn_recoverssm_verify dispatches to the CUDA op while
    # gr.ARC3_GDN_VERIFY_MMA is set (VLLM_ARC3_GDN_VERIFY_MMA=1); the Triton runs clear it
    assert getattr(gr, "ARC3_GDN_VERIFY_MMA", False), "set VLLM_ARC3_GDN_VERIFY_MMA=1 in a patched runtime"
    _op_loader = gr._arc3_mma_op

    def _counting_loader():
        MMA_CALLS[0] += 1
        return _op_loader()

    gr._arc3_mma_op = _counting_loader

    def _triton_verify(*args, **kw):
        gr.ARC3_GDN_VERIFY_MMA = False
        try:
            return gr.gdn_recoverssm_verify(*args, **kw)
        finally:
            gr.ARC3_GDN_VERIFY_MMA = True

    def new_verify(*args, **kw):
        return gr.gdn_recoverssm_verify(*args, **kw)
else:
    import gdn_mma  # noqa: E402

    gdn_mma.load()
    _triton_verify = gr.gdn_recoverssm_verify
    new_verify = gdn_mma.verify

assert gr.ARC3_DEFER_HIST == 8, "set VLLM_ARC3_GDN_DEFER=8"
dev = "cuda"
H, HV, K, V, W = 16, 48, 128, 128, 4
HIST = 8
G = HV // H
SCALE = K ** -0.5


def make_case(seed, rows, Ts, ns, pads, parities, rounding=True, dtb_bf16=False, slots=40, blocks=48, alog_shift=0.0):
    gen = torch.Generator(device=dev).manual_seed(seed)
    gr.ARC3_ROW_SLOT[0] = None
    gr.ARC3_HIST_LENGTHS.clear()
    hist = gr.allocate_gdn_defer_history(slots, H, HV, K, V, HIST, dev)
    hist.correction.copy_(torch.randn(hist.correction.shape, generator=gen, device=dev) * 0.2)
    key = torch.randn(hist.key.shape, generator=gen, device=dev)
    hist.key.copy_(key / key.norm(dim=-1, keepdim=True))
    hist.gate.copy_(-torch.rand(hist.gate.shape, generator=gen, device=dev) * 0.3)
    slot_of_row = torch.randperm(slots, generator=gen, device=dev)[:rows].to(torch.int32)
    gr.ARC3_ROW_SLOT[0][:rows] = slot_of_row
    for i in range(rows):
        s = int(slot_of_row[i])
        hist.length[s] = ns[i]
        hist.parity[s] = parities[i]
    if rounding:
        hist.round.copy_(torch.randint(0, 2, hist.round.shape, generator=gen, device=dev, dtype=torch.uint8))
    blk = (torch.randperm(blocks - 1, generator=gen, device=dev)[:rows] + 1).to(torch.int32)
    for i in range(rows):
        if pads[i]:
            blk[i] = 0
    state = (torch.randn(blocks, HV, V, K, generator=gen, device=dev) * 0.05).to(torch.bfloat16)
    qsl = torch.tensor([0] + list(itertools.accumulate(Ts)), dtype=torch.int32, device=dev)
    nt = int(qsl[-1])
    # q/k/v as strided views of one mixed qkv buffer, like the layer's spec path
    mixed = torch.randn(nt, 2 * H * K + HV * V, generator=gen, device=dev).to(torch.bfloat16)
    q = mixed[:, : H * K].view(1, nt, H, K)
    k = mixed[:, H * K : 2 * H * K].view(1, nt, H, K)
    v = mixed[:, 2 * H * K :].view(1, nt, HV, V)
    ab = torch.randn(nt, 2 * HV, generator=gen, device=dev).to(torch.bfloat16)
    a, b = ab[:, :HV], ab[:, HV:]
    A_log = torch.randn(HV, generator=gen, device=dev) * 0.5 + alog_shift
    dt_bias = torch.randn(HV, generator=gen, device=dev) * 0.5
    if dtb_bf16:
        dt_bias = dt_bias.to(torch.bfloat16)
    rec = gr.allocate_gdn_recoverssm_records(slots, H, HV, K, V, W, dev)
    return dict(hist=hist, slot_of_row=slot_of_row, blk=blk, state=state, qsl=qsl, q=q, k=k, v=v, a=a, b=b,
                A_log=A_log, dt_bias=dt_bias, rec=rec, rows=rows, Ts=list(Ts))


def clone_hist(h):
    return gr.GDNDeferHistory(*(getattr(h, f).clone() for f in ("correction", "key", "gate", "length", "round",
                                                                 "parity")))


def run(fn, c, state, hist):
    return fn(c["q"], c["k"], c["v"], c["a"], c["b"], c["A_log"], c["dt_bias"], state, c["qsl"], c["blk"], c["rec"],
              hist=hist)


def reference(c, rounding):
    """fp64 sequential replay + window; returns per-row dicts of the expected written quantities."""
    hist = c["hist"]
    out = []
    A = c["A_log"].double()
    dtb = c["dt_bias"].double()
    for i in range(c["rows"]):
        T = c["Ts"][i]
        bos = int(c["qsl"][i])
        sidx = int(c["blk"][i])
        if sidx <= 0:
            out.append(None)
            continue
        slot = int(c["slot_of_row"][i])
        n = int(hist.length[slot])
        flush = n + T > HIST
        w_off = 0 if flush else n
        kb = int(hist.parity[slot])
        h = c["state"][sidx].double()
        Ch = hist.correction[slot, :, :n].double()
        Kh = hist.key[slot, kb, :, :n].double().repeat_interleave(G, dim=0)
        gh = hist.gate[slot, :, :n].double()
        for j in range(n):
            h = h * torch.exp(gh[:, j])[:, None, None] + Ch[:, j, :, None] * Kh[:, j, None, :]
            if rounding and int(hist.round[slot, j]):
                h = h.to(torch.bfloat16).double()
        flushed = h.clone() if (flush and n > 0) else None
        qw = c["q"][0, bos : bos + T].double()
        kw = c["k"][0, bos : bos + T].double()
        vw = c["v"][0, bos : bos + T].double()
        x = c["a"][bos : bos + T].double() + dtb
        sp = torch.where(x <= 20, torch.log1p(torch.exp(x)), x)
        gam = -torch.exp(A) * sp
        beta = torch.sigmoid(c["b"][bos : bos + T].double())
        kn = kw / torch.sqrt((kw * kw).sum(-1, keepdim=True) + 1e-6)
        qn = qw / torch.sqrt((qw * qw).sum(-1, keepdim=True) + 1e-6) * SCALE
        kh = kn.repeat_interleave(G, dim=1)
        qh = qn.repeat_interleave(G, dim=1)
        outs, us = [], []
        for t in range(T):
            h = h * torch.exp(gam[t])[:, None, None]
            u = beta[t][:, None] * (vw[t] - torch.einsum("hvk,hk->hv", h, kh[t]))
            h = h + u[:, :, None] * kh[t][:, None, :]
            outs.append(torch.einsum("hvk,hk->hv", h, qh[t]))
            us.append(u)
        out.append(dict(slot=slot, sidx=sidx, w_off=w_off, kwb=(1 - kb) if flush else kb, T=T, bos=bos,
                        o=torch.stack(outs), u=torch.stack(us, 1), gam=gam.t(), kn=kn.transpose(0, 1),
                        flushed=flushed))
    return out


def gather(c, refs, o, state, hist):
    """Concatenate (kernel, reference) values per quantity over the rows; plus the written-region masks."""
    acc = {q: ([], []) for q in ("out", "corr", "gate", "key", "state")}
    for r in refs:
        if r is None:
            continue
        T, s, w = r["T"], r["slot"], r["w_off"]
        acc["out"][0].append(o[0, r["bos"] : r["bos"] + T].double().flatten())
        acc["out"][1].append(r["o"].flatten())
        acc["corr"][0].append(hist.correction[s, :, w : w + T].double().flatten())
        acc["corr"][1].append(r["u"].flatten())
        acc["gate"][0].append(hist.gate[s, :, w : w + T].double().flatten())
        acc["gate"][1].append(r["gam"].flatten())
        acc["key"][0].append(hist.key[s, r["kwb"], :, w : w + T].double().flatten())
        acc["key"][1].append(r["kn"].flatten())
        if r["flushed"] is not None:
            acc["state"][0].append(state[r["sidx"]].double().flatten())
            acc["state"][1].append(r["flushed"].flatten())
    return {q: (torch.cat(a), torch.cat(b)) for q, (a, b) in acc.items() if a}


def errs(pair):
    x, ref = pair
    d = (x - ref).abs()
    return (d.max() / ref.abs().max()).item(), (d.mean() / ref.abs().mean()).item()


def written_masks(c, refs):
    hist = c["hist"]
    mc = torch.zeros(hist.correction.shape[:3], dtype=torch.bool, device=dev)
    mg = torch.zeros(hist.gate.shape, dtype=torch.bool, device=dev)
    mk = torch.zeros(hist.key.shape[:4], dtype=torch.bool, device=dev)
    ms = torch.zeros(c["state"].shape[0], dtype=torch.bool, device=dev)
    for r in refs:
        if r is None:
            continue
        T, s, w = r["T"], r["slot"], r["w_off"]
        mc[s, :, w : w + T] = True
        mg[s, :, w : w + T] = True
        mk[s, r["kwb"], :, w : w + T] = True
        if r["flushed"] is not None:
            ms[r["sidx"]] = True
    return mc, mg, mk, ms


def check_case(name, c, stats, verbose=False):
    st_t, st_n = c["state"].clone(), c["state"].clone()
    h_t, h_n = clone_hist(c["hist"]), clone_hist(c["hist"])
    o_t = run(_triton_verify, c, st_t, h_t)
    o_n = run(new_verify, c, st_n, h_n)
    torch.cuda.synchronize()
    ok = True
    # padding rows: exact zeros
    for i in range(c["rows"]):
        if int(c["blk"][i]) <= 0:
            b0, T = int(c["qsl"][i]), c["Ts"][i]
            if o_n[0, b0 : b0 + T].abs().max().item() != 0:
                print(f"  {name}: padding row {i} not zero")
                ok = False
    # untouched regions equal the Triton run's
    for rounding in (False, True):
        refs = reference(c, rounding)
        if not rounding:
            mc, mg, mk, ms = written_masks(c, refs)
            for nm, a_, b_, m in (("correction", h_t.correction, h_n.correction, mc),
                                  ("gate", h_t.gate, h_n.gate, mg), ("key", h_t.key, h_n.key, mk),
                                  ("state", st_t, st_n, ms)):
                mm = m
                while mm.dim() < a_.dim():
                    mm = mm.unsqueeze(-1)
                diff = (a_ != b_) & ~mm.expand_as(a_)
                if diff.any():
                    print(f"  {name}: {nm} differs outside the written region ({int(diff.sum())} elements)")
                    ok = False
            for nm in ("length", "round", "parity"):
                if not torch.equal(getattr(h_n, nm), getattr(c["hist"], nm)):
                    print(f"  {name}: {nm} modified")
                    ok = False
        tag = "R" if rounding else "N"
        for kern, o, st, hh in (("triton", o_t, st_t, h_t), ("mma", o_n, st_n, h_n)):
            for qn, pair in gather(c, refs, o, st, hh).items():
                mx, mn = errs(pair)
                stats.setdefault((tag, kern, qn), []).append((mx, mn))
                if verbose:
                    print(f"    {name} ref{tag} {kern:6s} {qn:5s} max {mx:.3e} mean {mn:.3e}")
    return ok


def race_check(rows, seed):
    """All rows flushing in one launch vs one-row launches (request_indices), bitwise, for the new kernel."""
    gen = torch.Generator().manual_seed(seed)
    Ts = [W] * rows
    ns = [int(x) for x in torch.randint(HIST - W + 1, HIST + 1, (rows,), generator=gen)]
    par = [int(x) for x in torch.randint(0, 2, (rows,), generator=gen)]
    c = make_case(seed, rows, Ts, ns, [False] * rows, par, slots=max(40, rows + 8), blocks=max(48, rows + 8))
    st_all, st_one = c["state"].clone(), c["state"].clone()
    h_all, h_one = clone_hist(c["hist"]), clone_hist(c["hist"])
    o_all = run(new_verify, c, st_all, h_all)
    o_one = torch.empty_like(o_all)
    qsl1 = torch.tensor([0, W], dtype=torch.int32, device=dev)
    for r in range(rows):
        tok = slice(r * W, (r + 1) * W)
        o_one[:, tok] = new_verify(c["q"][:, tok], c["k"][:, tok], c["v"][:, tok], c["a"][tok], c["b"][tok],
                                   c["A_log"], c["dt_bias"], st_one, qsl1, c["blk"][r : r + 1], c["rec"],
                                   hist=h_one, request_indices=torch.tensor([r], dtype=torch.int32, device=dev))
    torch.cuda.synchronize()
    same = (torch.equal(o_all, o_one) and torch.equal(st_all, st_one) and torch.equal(h_all.correction, h_one.correction)
            and torch.equal(h_all.key, h_one.key) and torch.equal(h_all.gate, h_one.gate))
    print(f"  race {rows} rows (all flushing, {rows * HV} CTAs) vs one-row launches: "
          f"{'bit-identical' if same else 'MISMATCH'}")
    return same


def main():
    ok = True
    stats = {}
    stats_noround = {}
    seed = 1
    # 1) coverage: every (history length 0..8, T 1..4) pair, both parities, with and without padding rows
    combos = [(n, T) for n in range(HIST + 1) for T in range(1, W + 1)]
    for par in (0, 1):
        rows = len(combos)
        Ts = [T for _, T in combos]
        ns = [n for n, _ in combos]
        pads = [(i % 9 == 4) for i in range(rows)]
        c = make_case(seed, rows, Ts, ns, pads, [par] * rows, slots=48, blocks=48)
        seed += 1
        ok &= check_case(f"coverage parity={par}", c, stats)
    # 2) the batch sizes asked for, random lengths/T/parity/padding, random round flags, bf16 and fp32 dt_bias
    for rows in (1, 8, 22, 32):
        for rep in range(3):
            gen = torch.Generator().manual_seed(seed)
            Ts = [int(x) for x in torch.randint(1, W + 1, (rows,), generator=gen)]
            Ts = [W if torch.rand(1, generator=gen).item() < 0.6 else t for t in Ts]  # decode: mostly full windows
            ns = [int(x) for x in torch.randint(0, HIST + 1, (rows,), generator=gen)]
            pads = [bool(torch.rand(1, generator=gen).item() < 0.1) and rows > 1 for _ in range(rows)]
            par = [int(x) for x in torch.randint(0, 2, (rows,), generator=gen)]
            c = make_case(seed, rows, Ts, ns, pads, par, dtb_bf16=(rep == 1))
            seed += 1
            ok &= check_case(f"rows={rows} rep={rep}", c, stats)
            # the same case without round flags: REF_N == REF_R, an apples-to-apples arithmetic comparison
            c2 = make_case(seed, rows, Ts, ns, pads, par, rounding=False, dtb_bf16=(rep == 1))
            seed += 1
            ok &= check_case(f"rows={rows} rep={rep} noround", c2, stats_noround)
    # 2b) extreme gates: strong decay (A_log + 3: g down to ~-100, e^G underflows) and almost none (A_log - 6)
    stats_gate = {}
    for shift in (3.0, -6.0):
        for rounding in (False, True):
            gen = torch.Generator().manual_seed(seed)
            rows = 22
            Ts = [W] * rows
            ns = [int(x) for x in torch.randint(0, HIST + 1, (rows,), generator=gen)]
            par = [int(x) for x in torch.randint(0, 2, (rows,), generator=gen)]
            c = make_case(seed, rows, Ts, ns, [False] * rows, par, rounding=rounding, alog_shift=shift)
            seed += 1
            ok &= check_case(f"A_log shift {shift} rounding={rounding}", c, stats_gate)

    def table(st, title):
        print(title)
        print(f"  {'ref':4s} {'qty':5s} | {'triton max':>10s} {'mma max':>10s} {'ratio':>6s} | "
              f"{'triton mean':>11s} {'mma mean':>10s} {'ratio':>6s}")
        worst = 0.0
        for tag in ("N", "R"):
            for qn in ("out", "corr", "gate", "key", "state"):
                if (tag, "triton", qn) not in st:
                    continue
                t = torch.tensor(st[(tag, "triton", qn)])
                m = torch.tensor(st[(tag, "mma", qn)])
                tmax, mmax = t[:, 0].max().item(), m[:, 0].max().item()
                tmean, mmean = t[:, 1].mean().item(), m[:, 1].mean().item()
                rmax, rmean = mmax / max(tmax, 1e-30), mmean / max(tmean, 1e-30)
                if tag == "N":
                    worst = max(worst, rmax, rmean)
                print(f"  {tag:4s} {qn:5s} | {tmax:10.3e} {mmax:10.3e} {rmax:6.2f} | {tmean:11.3e} {mmean:10.3e} "
                      f"{rmean:6.2f}")
        return worst

    w1 = table(stats, "errors vs fp64 (random round flags; max over cases of rel-max, mean over cases of rel-mean)")
    w2 = table(stats_noround, "errors vs fp64 (no round flags: REF_N == REF_R)")
    w3 = table(stats_gate, "errors vs fp64 (extreme gates, A_log +3 / -6, with and without round flags)")
    print(f"worst mma/triton ratio vs REF_N: random flags {w1:.2f}, no flags {w2:.2f}, extreme gates {w3:.2f}")
    # 3) cross-program race: batched vs per-row launches with every row flushing
    for rows in (22, 25, 28, 32):
        ok &= race_check(rows, 100 + rows)
    if PATCHED:
        print(f"patched runtime: op loaded at history allocation: {bool(gr._ARC3_MMA[0])}; "
              f"CUDA-op dispatches through gr.gdn_recoverssm_verify: {MMA_CALLS[0]}")
        ok &= bool(gr._ARC3_MMA[0]) and MMA_CALLS[0] > 0
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
