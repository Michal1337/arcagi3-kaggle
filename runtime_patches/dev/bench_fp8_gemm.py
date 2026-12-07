"""bench_fp8_gemm.py: the SM120 FP8 W8A8 projections (arc3_sm120_gemm.ARC3_FP8_PLANS shapes) at M = 56 / 80 / 96 / 112
decode rows: vLLM's CUTLASS scaled_mm (the fallback above 64 rows) vs arc3_fp8_gemm with a plan sweep."""
import itertools

import torch
import triton
import vllm._custom_ops as ops
import vllm.models.qwen4_exp.nvidia.arc3_sm120_gemm as g

dev = "cuda"
BW = 1.79e12


def gt(fn, it=50):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(20):
            fn()
    gr.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(it):
        gr.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / (it * 20)


counters = torch.zeros(4096, dtype=torch.int32, device=dev)


def run(a, w, sa, sb, plan, block_m):
    rows, inner = a.shape
    columns = w.shape[0]
    block_n, block_k, splits, warps, stages, swap = plan
    grid = (columns // block_n, splits, triton.cdiv(rows, block_m))
    out = torch.empty((rows, columns), dtype=torch.bfloat16, device=dev)
    partials = out if splits == 1 else torch.empty((splits, rows, columns), dtype=torch.float32, device=dev)
    g.arc3_fp8_gemm[grid](a, w, sa, sb, out, partials, counters if splits > 1 else out, rows, columns, inner,
                          block_m, block_n, block_k, splits, bool(swap), num_warps=warps, num_stages=stages)
    return out


torch.manual_seed(0)
for (N, K), plans in g.ARC3_FP8_PLANS.items():
    w = (torch.randn(N, K, device=dev) * 0.05).to(torch.float8_e4m3fn)  # layer.weight [N, K]; b = w.t()
    sb = torch.rand(N, 1, device=dev) * 0.01 + 0.005
    bound = N * K / BW * 1e6
    for M in (64, 80, 112):
        a = (torch.randn(M, K, device=dev)).to(torch.float8_e4m3fn)
        sa = torch.rand(M, 1, device=dev) * 0.1 + 0.05
        ref = ops.cutlass_scaled_mm(a, w.t(), sa, sb, torch.bfloat16)
        t_cut = gt(lambda: ops.cutlass_scaled_mm(a, w.t(), sa, sb, torch.bfloat16))
        cur = g.arc3_fp8_plan(M, N, K)
        t_cur = gt(lambda: g.arc3_fp8_scaled_mm(a, w.t(), sa, sb)) if cur else float("nan")
        res = []
        for bn, bk, splits, warps, stages, swap, bm in itertools.product(
                (64, 128), (128, 256), (1, 2, 4), (4, 8), (3, 4), (0, 1), (32, 64, 128)):
            if N % bn or K % (bk * splits) or (swap and bm > 64):
                continue
            try:
                o = run(a, w, sa, sb, (bn, bk, splits, warps, stages, swap), bm)
                if ((o.float() - ref.float()).norm() / ref.float().norm()).item() > 1e-2:
                    continue
                res.append((gt(lambda: run(a, w, sa, sb, (bn, bk, splits, warps, stages, swap), bm), it=20), bn, bk, splits, warps, stages, swap, bm))
            except Exception:  # noqa: BLE001
                pass
        res.sort()
        print(f"fp8 {N:5d}x{K:5d} M={M:3d}: bound {bound:5.1f} us, CUTLASS {t_cut:5.1f}, current plan {t_cur:5.1f}, "
              f"best {res[0][0]:5.1f} {res[0][1:]}  2nd {res[1][0]:5.1f} {res[1][1:]}", flush=True)
