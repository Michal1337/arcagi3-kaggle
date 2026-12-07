"""bench_hcgemm.py: the HC mix GEMMs at decode M = 88 (22 requests x 4) with cold weights (32 copies, > L2):
down (compute_partial_gemm split-K [88, 10240] x [336, 10240]^T + hc_reduce_silu) and hc_up_gate_mix
([88, 320] x [10240, 320]^T + gate mix). Current launch vs warps / stages (bit-identical) and tile / split variants."""
import itertools

import torch
import triton
import triton.language as tl

import vllm.models.qwen4_exp.nvidia.arc3_sm120_gemm as G

dev = "cuda"
M, INNER, DOWN_COLS, LORA, HC = 88, 10240, 336, 320, 4
HC_DIM = INNER // HC
NCOPY = 32
torch.manual_seed(0)
xn = torch.randn(M, INNER, device=dev, dtype=torch.bfloat16)
w_down = [torch.randn(DOWN_COLS, INNER, device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(NCOPY)]
w_up = [torch.randn(INNER, LORA, device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(NCOPY)]
lora = torch.randn(M, LORA, device=dev, dtype=torch.bfloat16)


def gt(fn, it=20):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for i in range(2):
            fn(i)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(NCOPY):
            fn(i)
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(it):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / (it * NCOPY)


def down(i, plan, warps, stages, out=None):
    bc, bi, splits, br = plan
    partials = torch.empty((splits, M, DOWN_COLS), device=dev, dtype=torch.float32)
    G.compute_partial_gemm[(triton.cdiv(M, br), triton.cdiv(DOWN_COLS, bc), splits)](
        xn, w_down[i % NCOPY], partials, M, DOWN_COLS, INNER, br, bc, bi, splits, num_warps=warps, num_stages=stages)
    down_out = torch.empty((M, DOWN_COLS), device=dev, dtype=torch.bfloat16) if out is None else out
    lo = torch.empty((M, LORA), device=dev, dtype=torch.bfloat16)
    G.hc_reduce_silu[(triton.cdiv(M * DOWN_COLS, 256),)](partials, down_out, lo, M * DOWN_COLS, splits, DOWN_COLS, LORA, HC, 256)
    return down_out


def up(i, br, bc, bi, warps, stages, out=None):
    block_input = torch.empty((M, HC_DIM), device=dev, dtype=torch.bfloat16) if out is None else out
    G.hc_up_gate_mix[(triton.cdiv(M, br), triton.cdiv(HC_DIM, bc))](
        lora, w_up[i % NCOPY], xn, block_input, M, LORA, HC_DIM, HC, br, bc, bi, tl.bfloat16,
        num_warps=warps, num_stages=stages)
    return block_input


cur_plan = G.PROJECTIONS_LARGE[(336, 10240)]
ref_d = down(0, cur_plan, 4, 3)
ref_u = up(0, 64, 16, 64, 4, 3)
t0 = gt(lambda i: down(i, cur_plan, 4, 3))
print(f"down current plan {cur_plan} warps 4 stages 3: {t0:.2f} us  ({DOWN_COLS * INNER * 2 / t0 / 1e6:.2f} TB/s weights)")
res = []
for bc, bi, splits, br, warps, stages in itertools.product((16, 32, 64), (64, 128, 256), (8, 16, 32), (32, 64, 128),
                                                           (2, 4, 8), (2, 3, 4)):
    if br < 32 or bc * bi > 64 * 256:
        continue
    try:
        t = gt(lambda i: down(i, (bc, bi, splits, br), warps, stages))
    except Exception:  # noqa: BLE001
        continue
    same = torch.equal(down(0, (bc, bi, splits, br), warps, stages), ref_d)
    res.append((t, bc, bi, splits, br, warps, stages, same))
res.sort()
print("down best (us, bc, bi, splits, br, warps, stages, bit-identical):")
for r in res[:8]:
    print("   %.2f %s" % (r[0], r[1:]))
print("   best bit-identical:", next((("%.2f" % r[0],) + r[1:] for r in res if r[-1]), None))

t1 = gt(lambda i: up(i, 64, 16, 64, 4, 3))
print(f"up_gate_mix current (64, 16, 64) warps 4 stages 3: {t1:.2f} us  ({INNER * LORA * 2 / t1 / 1e6:.2f} TB/s weights)")
res = []
for br, bc, bi, warps, stages in itertools.product((32, 64, 128), (8, 16, 32, 64), (32, 64, 128, 320), (2, 4, 8), (1, 2, 3, 4)):
    if bi == 320 and br * bc > 64 * 32:
        continue
    try:
        t = gt(lambda i: up(i, br, bc, bi, warps, stages))
    except Exception:  # noqa: BLE001
        continue
    same = torch.equal(up(0, br, bc, bi, warps, stages), ref_u)
    res.append((t, br, bc, bi, warps, stages, same))
res.sort()
print("up best (us, br, bc, bi, warps, stages, bit-identical):")
for r in res[:8]:
    print("   %.2f %s" % (r[0], r[1:]))
print("   best bit-identical:", next((("%.2f" % r[0],) + r[1:] for r in res if r[-1]), None))
