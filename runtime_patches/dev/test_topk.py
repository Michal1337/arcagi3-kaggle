"""test_topk.py: the router top-k (router-topk-triton / -any: softmax over E logits, top-10, renormalize) - the
shipped kernel at 4 warps vs fewer warps and a packed-key variant (value and index in one int64, one max per pass):
identical ids / weights on real-like logits, and time at 88 rows x 480 / 512 experts, alone and next to a
concurrent GEMM on another stream (as in the server, where the shared expert's gate_up runs beside it)."""
import torch
import triton
import triton.language as tl

import vllm.model_executor.layers.fused_moe.router.fused_topk_router as R

dev = "cuda"
ship = R._arc3_router_kernel()


@triton.jit
def packed(logits_ptr, w_ptr, ids_ptr, tei_ptr, pad_ptr, stride, rows,
           E: tl.constexpr, K: tl.constexpr, KP: tl.constexpr, RENORM: tl.constexpr,
           HAS_PAD: tl.constexpr, EP: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, EP)
    x = tl.load(logits_ptr + row * stride + offs, mask=offs < E, other=float("-inf")).to(tl.float32)
    m = tl.max(x, 0)
    bits = x.to(tl.int32, bitcast=True)
    # order-preserving int32 of the float (-inf lowest), then (ordered << 32) | (EP - 1 - index): one max per pass
    # picks the largest value and, among equal values, the smallest index (as the shipped min-index tie-break)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    key = (ordered.to(tl.int64) << 32) | (EP - 1 - offs).to(tl.int64)
    kk = tl.arange(0, KP)
    vals = tl.zeros([KP], dtype=tl.float32)
    idxs = tl.zeros([KP], dtype=tl.int32)
    for k in tl.static_range(K):
        best = tl.max(key, 0)
        i = (EP - 1 - (best & 0xFFFFFFFF)).to(tl.int32)
        o = (best >> 32).to(tl.int32)
        v = tl.where(o < 0, o ^ 0x7FFFFFFF, o).to(tl.float32, bitcast=True)
        vals = tl.where(kk == k, v, vals)
        idxs = tl.where(kk == k, i, idxs)
        key = tl.where(offs == i, -9223372036854775807 - 1, key)
    p = tl.where(kk < K, tl.exp(vals - m), 0.0)
    if RENORM:
        p = p / tl.sum(p, 0)
    else:
        p = p / tl.sum(tl.exp(x - m), 0)
    tl.store(w_ptr + row * K + kk, p, mask=kk < K)
    if HAS_PAD:
        idxs = tl.where(tl.load(pad_ptr + row).to(tl.int1), -1, idxs)
    tl.store(ids_ptr + row * K + kk, idxs, mask=kk < K)
    tl.store(tei_ptr + row * K + kk, kk * rows + row, mask=kk < K)


def run(kern, logits, warps, K=10):
    rows, E = logits.shape
    w = torch.empty(rows, K, device=dev, dtype=torch.float32)
    ids = torch.empty(rows, K, device=dev, dtype=torch.int32)
    tei = torch.empty(rows, K, device=dev, dtype=torch.int32)
    kern[(rows,)](logits, w, ids, tei, logits, logits.stride(0), rows, E=E, K=K, KP=16, RENORM=True, HAS_PAD=False,
                  EP=1 << (E - 1).bit_length(), num_warps=warps)
    return w, ids


AUX = torch.cuda.Stream()


def gt(fn, side=None, it=200):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    if side is not None:  # cuBLAS handle / workspace for the side stream before capture
        AUX.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(AUX):
            side()
        torch.cuda.current_stream().wait_stream(AUX)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    aux = AUX
    with torch.cuda.graph(g):
        for _ in range(10):
            if side is not None:
                aux.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(aux):
                    side()
            fn()
            if side is not None:
                torch.cuda.current_stream().wait_stream(aux)
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(it):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / (it * 10)


torch.manual_seed(0)
for E in (480, 512):
    bad = {}
    for t in range(200):
        lg = (torch.randn(88, E, device=dev) * (0.5 + t % 5)).to(torch.bfloat16)
        if t % 7 == 0:
            lg[:, ::37] = lg[:, :1]  # ties
        rw, ri = run(ship, lg, 4)
        for name, kern, warps in (("ship w1", ship, 1), ("ship w2", ship, 2), ("packed w1", packed, 1),
                                  ("packed w2", packed, 2), ("packed w4", packed, 4)):
            w, i = run(kern, lg, warps)
            b = bad.setdefault(name, [0, 0])
            b[0] += int((i != ri).sum())
            b[1] += int((w != rw).sum())
    print(f"E {E}: mismatches vs shipped (ids, weights) over 200 x 88 rows: {bad}")
    lg = torch.randn(88, E, device=dev).to(torch.bfloat16)
    xa = torch.randn(88, 2560, device=dev, dtype=torch.bfloat16)
    wa = torch.randn(2560, 2048, device=dev, dtype=torch.bfloat16)
    side = lambda: torch.mm(xa, wa)  # noqa: E731
    line = []
    for name, kern, warps in (("ship w4", ship, 4), ("ship w1", ship, 1), ("ship w2", ship, 2),
                              ("packed w1", packed, 1), ("packed w2", packed, 2), ("packed w4", packed, 4)):
        line.append(f"{name} {gt(lambda: run(kern, lg, warps)):.2f}/{gt(lambda: run(kern, lg, warps), side):.2f}")
    t_side = gt(side)
    print(f"E {E} 88 rows: us alone / with a concurrent GEMM ({t_side:.1f} us alone): " + ", ".join(line))
