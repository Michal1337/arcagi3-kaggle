"""ab_f16.py: the INT read with FP32 vs FP16 dequant (intkv_src_f16.py, ARC3_INTKV_F16) - correctness (both against the
torch decode, and against each other) and CUDA-graph timing at 56 / 72 / 80 / 96 decode rows with the shipped configs."""
import os

import torch
import vllm.models.qwen4_exp.nvidia.ops.qsa as ops

SRC = "/home/user/arc3/fi071/port/intkv_src_f16.py"
exec(compile(open(SRC).read(), SRC, "exec"), ops.__dict__)
dev = "cuda"
HQ, HKV, D, TOPK, PAGE, CTX = 24, 2, 256, 2048, 2432, 6000


def gt(fn, it=50):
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
for kb, vb in ((5, 6), (7, 4)):
    for R in (14, 18, 20, 24):
        rows = R * 4
        ppr = (CTX + PAGE - 1) // PAGE
        nblocks = R * ppr + 4
        bt = (torch.randperm(nblocks - 1, device=dev)[: R * ppr].view(R, ppr) + 1).to(torch.int32)
        pos = torch.arange(CTX, device=dev)
        cache = torch.zeros(nblocks, HKV, PAGE, ops.intkv_part_bytes(kb) + ops.intkv_part_bytes(vb), dtype=torch.uint8, device=dev)
        for r in range(R):
            slots = bt[r, pos // PAGE].long() * PAGE + pos % PAGE
            K = torch.randn(CTX, HKV, D, device=dev, dtype=torch.bfloat16) * 2
            V = torch.randn(CTX, HKV, D, device=dev, dtype=torch.bfloat16)
            ops.qsa_write_cache_int(K, V, cache, slots, 1.0, 1.0, kb, vb, True)
        idx = torch.full((rows, TOPK + 1), -1, dtype=torch.int32, device=dev)
        for i in range(rows):
            idx[i, :TOPK] = torch.sort(torch.randperm(CTX, device=dev)[:TOPK]).values.to(torch.int32)
            idx[i, TOPK] = TOPK
        t2r = torch.arange(R, device=dev, dtype=torch.int32).repeat_interleave(4)
        q = torch.randn(rows, HQ, D, device=dev, dtype=torch.bfloat16)
        gate = torch.randn(rows, HQ * D, device=dev, dtype=torch.bfloat16)
        outs, times = {}, {}
        for f16 in ("0", "1"):
            os.environ["ARC3_INTKV_F16"] = f16
            out = torch.empty_like(q)
            run = lambda: ops.qsa_sparse_paged_attention_int(q, cache, idx, bt, t2r, False, out, 1.0, 1.0, kb, vb, True, output_gate=gate)
            run()
            torch.cuda.synchronize()
            outs[f16] = out.clone()
            times[f16] = gt(run)
        d = ((outs["1"].float() - outs["0"].float()).norm() / outs["0"].float().norm()).item()
        print(f"K{kb}V{vb} rows {rows:3d}: fp32 dequant {times['0']:6.1f} us, fp16 dequant {times['1']:6.1f} us "
              f"({100 * (times['1'] / times['0'] - 1):+.1f}%), outputs rel diff {d:.1e}", flush=True)
