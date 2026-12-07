"""tune_fp8_table.py: the stock FP8 QSA read (qsa_sparse_paged_attention, decode config path) at every row count
the server runs - draft steps (rows = seqs) and verify (rows = 4 x seqs) - sweeping (block_n, splits, warps) per
row count; prints the table entry vs the best."""
import itertools

import torch
import vllm.models.qwen4_exp.nvidia.ops.qsa as ops

dev = "cuda"
HQ, HKV, D, TOPK, PAGE, CTX = 24, 2, 256, 2048, 128, 6000


def gt(fn, it=30):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10):
            fn()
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
R = 28
ppr = (CTX + PAGE - 1) // PAGE
nblocks = R * ppr + 4
bt = (torch.randperm(nblocks - 1, device=dev)[: R * ppr].view(R, ppr) + 1).to(torch.int32)
pos = torch.arange(CTX, device=dev)
slots = torch.stack([bt[r, pos // PAGE].long() * PAGE + pos % PAGE for r in range(R)])
kc = torch.zeros(nblocks, PAGE, HKV, D, dtype=torch.float8_e4m3fn, device=dev)
vc = torch.zeros_like(kc)
for r in range(R):
    kc.view(-1, HKV, D)[slots[r]] = torch.randn(CTX, HKV, D, device=dev).to(torch.float8_e4m3fn)
    vc.view(-1, HKV, D)[slots[r]] = torch.randn(CTX, HKV, D, device=dev).to(torch.float8_e4m3fn)
orig = ops._select_sm120_config
for rows, per in ((4, 1), (8, 1), (14, 1), (16, 1), (24, 1), (28, 1), (8, 4), (16, 4), (32, 4), (40, 4), (56, 4), (64, 4), (80, 4), (96, 4), (112, 4)):
    seqs = rows // per
    idx = torch.full((rows, TOPK + 1), -1, dtype=torch.int32, device=dev)
    for i in range(rows):
        idx[i, :TOPK] = torch.sort(torch.randperm(CTX, device=dev)[:TOPK]).values.to(torch.int32)
        idx[i, TOPK] = TOPK
    t2r = torch.arange(seqs, device=dev, dtype=torch.int32).repeat_interleave(per)
    q = torch.randn(rows, HQ, D, device=dev, dtype=torch.bfloat16)
    gate = torch.randn(rows, HQ * D, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    run = lambda: ops.qsa_sparse_paged_attention(q, kc, vc, idx, bt[:seqs], t2r, False, out, 1.0, 1.0, output_gate=gate)
    ops._select_sm120_config = orig
    base = gt(run)
    ref = out.clone()
    res = []
    for bn, splits, warps in itertools.product((32, 64, 128), (1, 2, 4, 8, 16, 32, 64), (2, 4, 8)):
        ops._select_sm120_config = lambda bp, pf, f8, c=(bn, splits, warps): c
        try:
            t = gt(run)
            err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
            if err < 1e-2:
                res.append((t, bn, splits, warps))
        except Exception:  # noqa: BLE001
            pass
    res.sort()
    print(f"rows {rows:4d} (bp {2 * rows:4d}): table {orig(2 * rows, False, True)} {base:6.1f} us; best "
          + "  ".join(f"{t:.1f}/{a}/{b}/{c}" for t, a, b, c in res[:4]), flush=True)
