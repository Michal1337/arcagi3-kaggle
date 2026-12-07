"""bench_sm120_gemm.py: the overlay's SM120 BF16 projection plans (arc3_sm120_gemm.PROJECTIONS) vs cuBLAS
(F.linear) vs a plan sweep (column tile, K tile, splits, row tile, warps, stages) at M = 56 / 80 / 112 decode rows,
CUDA-graph timed, against the weight-read bound (1.79 TB/s)."""
import itertools

import torch
import torch.nn.functional as F
import triton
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


def run_plan(x, w, plan, warps, stages):
    rows, inner = x.shape
    columns = w.shape[0]
    bc, bi, splits, br = plan
    out = torch.empty((rows, columns), device=dev, dtype=x.dtype)
    partials = out if splits == 1 else torch.empty((splits, rows, columns), device=dev, dtype=torch.float32)
    g.compute_partial_gemm[(triton.cdiv(rows, br), triton.cdiv(columns, bc), splits)](
        x, w, partials, rows, columns, inner, br, bc, bi, splits, num_warps=warps, num_stages=stages)
    if splits > 1:
        g.reduce_partial_gemm[(triton.cdiv(rows * columns, 256),)](partials, out, rows * columns, splits, 256)
    return out


torch.manual_seed(0)
seen = set()
for name, ((cols, inner), plan) in g.PROJECTIONS.items():
    if (cols, inner) in seen:
        continue
    seen.add((cols, inner))
    w = torch.randn(cols, inner, device=dev, dtype=torch.bfloat16) * 0.02
    bound = cols * inner * 2 / BW * 1e6
    for M in (56, 80, 112):
        x = torch.randn(M, inner, device=dev, dtype=torch.bfloat16)
        ref = F.linear(x, w)
        t_cublas = gt(lambda: F.linear(x, w))
        t_plan = gt(lambda: g.run_gemm(x, w, plan))
        res = []
        for bc, bi, splits, br, warps, stages in itertools.product(
                (32, 64, 128), (64, 128, 256), (1, 2, 4, 8, 16, 32), (16, 32, 64, 128), (4, 8), (1, 2, 3)):
            if br > max(16, triton.next_power_of_2(M)) or bi * splits > inner * 2:
                continue
            try:
                o = run_plan(x, w, (bc, bi, splits, br), warps, stages)
                if ((o.float() - ref.float()).norm() / ref.float().norm()).item() > 1e-2:
                    continue
                res.append((gt(lambda: run_plan(x, w, (bc, bi, splits, br), warps, stages), it=20), bc, bi, splits, br, warps, stages))
            except Exception:  # noqa: BLE001
                pass
        res.sort()
        print(f"{name:58s} {cols:5d}x{inner:5d} M={M:3d}: bound {bound:5.1f} us, cuBLAS {t_cublas:5.1f}, plan {t_plan:5.1f}, "
              f"best {res[0][0]:5.1f} {res[0][1:]}  2nd {res[1][0]:5.1f} {res[1][1:]}", flush=True)
