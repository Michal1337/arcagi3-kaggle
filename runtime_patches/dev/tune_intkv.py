"""tune_intkv.py: CUDA-graph timing sweep of the qsa-kv-int reader configs (block_n, warps, splits, stages,
compact loads) and of the stock FP8 kernel's sm_120 config, at 56 and 112 decode rows (14 / 28 requests x 4),
6000-token contexts, 2048 selected tokens per row."""
import itertools
import os
import sys

import torch
import vllm.models.qwen4_exp.nvidia.ops.qsa as ops

SRC = "/home/user/arc3/fi071/port/intkv_src.py"
exec(compile(open(SRC).read(), SRC, "exec"), ops.__dict__)
dev = "cuda"
HQ, HKV, D, TOPK, PAGE, CTX = 24, 2, 256, 2048, 128, 6000
FORMATS = [(5, 5, True), (4, 6, True)]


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
for R in (14, 28):
    rows = R * 4
    ppr = (CTX + PAGE - 1) // PAGE
    nblocks = R * ppr + 4
    bt = (torch.randperm(nblocks - 1, device=dev)[: R * ppr].view(R, ppr) + 1).to(torch.int32)
    pos = torch.arange(CTX, device=dev)
    slots = torch.stack([bt[r, pos // PAGE].long() * PAGE + pos % PAGE for r in range(R)])
    idx = torch.full((rows, TOPK + 1), -1, dtype=torch.int32, device=dev)
    for i in range(rows):
        idx[i, :TOPK] = torch.sort(torch.randperm(CTX, device=dev)[:TOPK]).values.to(torch.int32)
        idx[i, TOPK] = TOPK
    t2r = torch.arange(R, device=dev, dtype=torch.int32).repeat_interleave(4)
    q = torch.randn(rows, HQ, D, device=dev, dtype=torch.bfloat16)
    gate = torch.randn(rows, HQ * D, device=dev, dtype=torch.bfloat16)
    K = torch.randn(R, CTX, HKV, D, device=dev, dtype=torch.bfloat16)
    V = torch.randn(R, CTX, HKV, D, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    # stock FP8 kernel: its table config, then alternatives through a patched _select_sm120_config
    kc = torch.zeros(nblocks, PAGE, HKV, D, dtype=torch.float8_e4m3fn, device=dev)
    vc = torch.zeros_like(kc)
    for r in range(R):
        kc.view(-1, HKV, D)[slots[r]] = K[r].to(torch.float8_e4m3fn)
        vc.view(-1, HKV, D)[slots[r]] = V[r].to(torch.float8_e4m3fn)
    run8 = lambda: ops.qsa_sparse_paged_attention(q, kc, vc, idx, bt, t2r, False, out, 1.0, 1.0, output_gate=gate)
    ref = out.clone() if run8() is None else out.clone()
    base8 = gt(run8)
    print(f"[{rows} rows] FP8 stock table {ops._select_sm120_config(rows * 2, False, True)}: {base8:.1f} us", flush=True)
    orig = ops._select_sm120_config
    res = []
    for bn, splits, warps in itertools.product((32, 64, 128), (2, 4, 8, 16), (2, 4, 8)):
        ops._select_sm120_config = lambda bp, pf, f8, c=(bn, splits, warps): c
        try:
            t = gt(run8)
        except Exception as e:  # noqa: BLE001 (shared memory etc.)
            t = float("inf")
        res.append((t, bn, splits, warps))
    ops._select_sm120_config = orig
    res.sort()
    print(f"[{rows} rows] FP8 best (us, block_n, splits, warps): " + "  ".join(f"{t:.1f}/{a}/{b}/{c}" for t, a, b, c in res[:6]), flush=True)
    # INT formats
    for kb, vb, rot in FORMATS:
        C = ops.intkv_part_bytes(kb) + ops.intkv_part_bytes(vb)
        cache = torch.zeros(nblocks, HKV, PAGE, C, dtype=torch.uint8, device=dev)
        for r in range(R):
            ops.qsa_write_cache_int(K[r], V[r], cache, slots[r], 1.0, 1.0, kb, vb, rot)
        run = lambda: ops.qsa_sparse_paged_attention_int(
            q, cache, idx, bt, t2r, False, out, 1.0, 1.0, kb, vb, rot, output_gate=gate)
        res = []
        for bn, warps, splits, stages, compact in itertools.product((16, 32, 64), (2, 4, 8), (4, 8, 16), (1, 2), (0, 1)):
            os.environ["ARC3_INTKV_CFG"] = f"{bn},{warps},{splits},{stages},{compact}"
            try:
                t = gt(run)
            except Exception as e:  # noqa: BLE001
                t = float("inf")
            res.append((t, bn, warps, splits, stages, compact))
        del os.environ["ARC3_INTKV_CFG"]
        res.sort()
        print(f"[{rows} rows] K{kb}V{vb}{'H' if rot else ''} best (us, block_n, warps, splits, stages, compact): "
              + "  ".join(f"{t:.1f}/{a}/{b}/{c}/{d}/{e}" for t, a, b, c, d, e in res[:6]), flush=True)
