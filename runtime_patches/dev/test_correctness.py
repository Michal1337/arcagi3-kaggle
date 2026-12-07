"""Correctness of pr-62596 (PR verbatim, PR + our fix) vs the stock kernel vs an exact torch reference (top-k then
top-p), on synthetic logits.

    cd /tmp && RT=$HOME/arc3/lord_runtime_topkfix GPU=2 ~/arc3/rt_env_job.sh python3 ~/arc3/fi071/port/topk_fix/test_correctness.py

Per case: rows whose kept set differs from the reference; for stock, split into boundary ties (the kept / dropped
boundary falls between equal logits: the kernel's top-p tie handling compares a log/exp round-tripped logit with a 1e-9
tolerance, so it keeps all tied tokens), "min" (the reference keeps the row's minimum finite logit: pivots are strict
`>` from min_logit, pre-existing), float32 near-ties (|mass before - p| < 1e-5) and other. For pr / fix: rows whose
kept set differs from stock's ("chg"), of those how many are now wrong ("worse") and the largest over-keep.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tk_common as tc  # noqa: E402

dev = torch.device("cuda")
mods = tc.modules(with_fb=True)
imods = tc.instrumented_modules(with_fb=True)
keep = tc.subset_keep(dev)
print(f"vocab {tc.VOCAB}, subset keeps {int(keep.sum())} ids ({int(keep[:8192].sum())} of tile 0; PR quarter segments "
      f"{[int(keep[q * (tc.VOCAB // 4):q * (tc.VOCAB // 4) + 2048].sum()) for q in range(4)]} of 2048 finite)")
NEAR = 1e-5
TOT = {v: {"bad": 0, "worse": 0, "overkeep": 0, "other": 0} for v in mods}


def classify_stock(x, kk, ref_keep, margin, rows):
    out = {"tie": 0, "min": 0, "near": 0, "other": 0}
    for r in rows:
        xr = x[r]
        fin = xr > float("-inf")
        nfin = int(fin.sum())
        srt = torch.sort(xr[fin], descending=True).values
        L = int(ref_keep[r].sum())
        diff = kk[r] != ref_keep[r]
        if 0 < L < nfin and srt[L - 1] == srt[L]:
            out["tie"] += 1
        elif L == nfin and int(kk[r].sum()) < L:
            out["min"] += 1
        elif float(margin[r][diff].min()) < NEAR:
            out["near"] += 1
        else:
            out["other"] += 1
    return out


def case(name, x, k, p):
    ref_keep, margin = tc.reference_keep(x, k, p)
    kept = {}
    for v, mod in mods.items():
        out = mod.apply_top_k_top_p_triton(x.clone(), k, p)
        kk = out > float("-inf")
        assert torch.equal(out[kk], x[kk]), f"{name}/{v}: kept logits modified"
        kept[v] = kk
    dbg = {}
    for v, mod in imods.items():
        o = x.clone()
        dbg[v] = tc.run_instr(mod, o, k, p).cpu()
        assert torch.equal(o > float("-inf"), kept[v]), f"{name}/{v}: instrumented kernel differs from the public API"
    bad = {v: (kept[v] != ref_keep).any(dim=1) for v in mods}
    st_rows = bad["stock"].nonzero().flatten().tolist()
    cs = classify_stock(x, kept["stock"], ref_keep, margin, st_rows)
    TOT["stock"]["bad"] += len(st_rows)
    TOT["stock"]["other"] += cs["other"]
    parts = [f"stock bad {len(st_rows):2d} (tie {cs['tie']}, min {cs['min']}, near {cs['near']}, other {cs['other']})"]
    for v in ("pr", "fix", "fb"):
        chg = (kept[v] != kept["stock"]).any(dim=1)
        worse = chg & bad[v]
        rows_w = worse.nonzero().flatten().tolist()
        cw = classify_stock(x, kept[v], ref_keep, margin, rows_w)
        over = int((kept[v].sum(1) - ref_keep.sum(1))[worse].max()) if rows_w else 0
        TOT[v]["bad"] += int(bad[v].sum())
        TOT[v]["worse"] += len(rows_w)
        TOT[v]["other"] += cw["other"]
        TOT[v]["overkeep"] = max(TOT[v]["overkeep"], over)
        parts.append(f"{v}: chg {int(chg.sum()):2d} worse {len(rows_w):2d}"
                     + (f" (tie {cw['tie']} near {cw['near']} other {cw['other']}, max over-keep {over})" if rows_w else ""))
    kc = k.cpu()
    elig = (dbg["stock"][:, 0] >= 0) & (dbg["stock"][:, 1] > kc)
    fs = int(((dbg["stock"][:, 0] <= kc) & elig).sum())
    fp = int(((dbg["fix"][:, 0] <= kc) & elig).sum())
    net = int(((dbg["fix"][:, 2] >= 0) & (dbg["fix"][:, 2] <= kc) & elig).sum())
    rg = dbg["fix"][:, 3][(dbg["fix"][:, 3] >= 0) & elig]
    rgs = f"{int(rg.median())}/{int(rg.max())}" if rg.numel() else "-"
    parts.append(f"gather<=k: stock {fs:2d} pr {fp:2d} (net {net}, buffer med/max {rgs})")
    print(f"{name:34s} " + " | ".join(parts))


g = torch.Generator(device=dev).manual_seed(1234)
B = 88
k20 = torch.full((B,), 20, device=dev, dtype=torch.int32)
p95 = torch.full((B,), 0.95, device=dev, dtype=torch.float32)
pmix = p95.clone()
pmix[::2] = 1.0  # half the rows: top-k only inside a top-k + top-p batch
kmix = torch.tensor([1, 2, 5, 20, 50, 64, 200, 1000], device=dev, dtype=torch.int32).repeat(B // 8)

kinds = ["llm", "llm_noid", "llm_flat", "gauss", "zipf_sorted", "two_modes", "left_skew", "uniform", "int_ties"]
for kind in kinds:
    for sub in (True, False):
        x = tc.gen(kind, B, tc.VOCAB, g, dev, keep if sub else None)
        tag = f"{kind}{'+subset' if sub else ''}"
        for pname, pp in (("k20", None), ("k20 p.95", p95), ("k20 p.95/1.0", pmix)):
            case(f"{tag} {pname}", x, k20, pp)
    x = tc.gen(kind, B, tc.VOCAB, g, dev, keep)
    case(f"{kind}+subset kmix p.95", x, kmix, p95)
    case(f"{kind}+subset kmix", x, kmix, None)

x = tc.gen("grammar_sparse", B, tc.VOCAB, g, dev)
for pname, pp in (("k20", None), ("k20 p.95", p95)):
    case(f"grammar_sparse {pname}", x, k20, pp)
case("grammar_sparse k200 p.95", x, torch.full((B,), 200, device=dev, dtype=torch.int32), p95)

# rows with 0..few finite logits (around k = 20), the rest -inf
x = torch.full((B, tc.VOCAB), float("-inf"), device=dev)
counts = [0, 1, 5, 19, 20, 21, 22, 40, 100, 3000, 20000, 40000]
for r in range(B):
    c = counts[r % len(counts)]
    idx = torch.randperm(tc.VOCAB, device=dev, generator=g)[:c]
    x[r, idx] = tc.bf16(torch.randn(c, device=dev, generator=g))
for pname, pp in (("k20", None), ("k20 p.95", p95), ("k20 p.95/1.0", pmix)):
    case(f"few_finite {pname}", x, k20, pp)
# ties: 30 equal logits at the top, the rest equal (subset); and two-valued rows (the PR's over-keep trigger)
x = torch.zeros(B, tc.VOCAB, device=dev)
x[:, 1000:1030] = 1.0
x = torch.where(keep[None], x, torch.full_like(x, float("-inf")))
for pname, pp in (("k20", None), ("k20 p.95", p95)):
    case(f"tied_top30+subset {pname}", x, k20, pp)
# 1% of the row tied at the max over a short-tailed bulk: the Gaussian gather fails, the strided sample holds ~20
# plateau values, so the order-statistic pivot lands just below the plateau and the buffer is all ties
plateau = torch.rand(B, tc.VOCAB, device=dev, generator=g) < 0.01
x = torch.where(plateau, 1.0, tc.bf16(0.95 * torch.rand(B, tc.VOCAB, device=dev, generator=g)))
for pname, pp in (("k20", None), ("k20 p.95", p95)):
    case(f"top_plateau {pname}", x, k20, pp)

print("\ntotals (rows):")
for v, t in TOT.items():
    extra = "" if v == "stock" else f", worse than stock {t['worse']} (not tie/near: {t['other']}), max over-keep {t['overkeep']}"
    print(f"  {v:5s}: differ from reference {t['bad']}{extra}" + (f" (stock not tie/min/near: {t['other']})" if v == "stock" else ""))
