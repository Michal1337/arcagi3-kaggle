"""bench_fp8gemm.py: arc3_fp8_gemm plans for the FP8 projections at decode M (default 88 = 22 contexts x 4) with cold
weights (copies > L2): the current plan vs a sweep of tiles / splits / warps / stages / swap; reports the best plans,
whether each is bit-identical to the current plan, and the max |diff| in BF16 ulps otherwise."""
import itertools
import sys

import torch

import vllm.models.qwen4_exp.nvidia.arc3_sm120_gemm as G

dev = "cuda"
M = int(sys.argv[1]) if len(sys.argv) > 1 else 88
SHAPES = [(2560, 6144), (16384, 2560), (13312, 2560)]
torch.manual_seed(0)


def gt(fn, ncopy, it=20):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for i in range(2):
            fn(i)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(ncopy):
            fn(i)
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(it):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / (it * ncopy)


def run(a, w, sa, sb, plan):
    saved = dict(G.ARC3_FP8_PLANS)
    G.ARC3_FP8_PLANS[(w.shape[1], a.shape[1])] = ((10**6, plan),)
    try:
        return G.arc3_fp8_scaled_mm(a, w, sa, sb)
    finally:
        G.ARC3_FP8_PLANS.clear()
        G.ARC3_FP8_PLANS.update(saved)


for N, K in SHAPES:
    ncopy = max(4, int(300e6 // (N * K)))
    ws = [(torch.randn(N, K, device=dev) * 0.05).to(torch.float8_e4m3fn).t() for _ in range(ncopy)]  # [K, N] col-major
    sb = torch.rand(N, 1, device=dev) * 0.01 + 0.001
    a = (torch.randn(M, K, device=dev) * 3).to(torch.float8_e4m3fn)
    sa = torch.rand(M, 1, device=dev) * 0.02 + 0.001
    cur = G.arc3_fp8_plan(M, N, K)
    ref = run(a, ws[0], sa, sb, cur)
    t0 = gt(lambda i: run(a, ws[i], sa, sb, cur), ncopy)
    print(f"[{N} x {K}] M {M}: current {cur} {t0:.2f} us ({N * K / t0 / 1e6:.2f} TB/s)", flush=True)
    res = []
    for bm, bn, bk, sp, nw, ns, sw in itertools.product((64, 128), (32, 64, 128), (128, 256), (1, 2, 3, 4, 5, 6),
                                                        (4, 8), (3, 4), (0, 1)):
        if K % sp or (K // sp) % bk or N % bn or bm * bn > 128 * 128 or bn * bk > 256 * 256:
            continue
        if (N // bn) * sp * -(-M // bm) > 4096 or (sp > 1 and (N // bn) * -(-M // bm) > 4096):
            continue
        plan = (bn, bk, sp, nw, ns, sw, bm)
        try:
            t = gt(lambda i: run(a, ws[i], sa, sb, plan), ncopy, it=8)
            out = run(a, ws[0], sa, sb, plan)
        except Exception:  # noqa: BLE001
            continue
        same = torch.equal(out, ref)
        ulp = 0.0 if same else float(((out.float() - ref.float()).abs() / ref.float().abs().clamp_min(1e-30)).max() * 128)
        res.append((t, plan, same, ulp))
    res.sort(key=lambda r: r[0])
    for r in res[:8]:
        print(f"   {r[0]:.2f} us {r[1]} identical={r[2]} max~{r[3]:.1f} ulp", flush=True)
    best_same = next((r for r in res if r[2]), None)
    print(f"   best identical: {best_same[0]:.2f} us {best_same[1]}" if best_same else "   none identical", flush=True)
