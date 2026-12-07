"""test_fp8q.py: a one-pass Triton per-token FP8 quant vs vLLM's dynamic_per_token_scaled_fp8_quant (bit-identity of
the FP8 bytes and scales on heavy-tailed rows, both scale formulations) and its time at the decode row counts."""
import torch
import triton
import triton.language as tl
from vllm import _custom_ops as ops

dev = "cuda"


@triton.jit
def _q(x, out, scale, K: tl.constexpr, BLOCK: tl.constexpr, DIV: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < K
    v = tl.load(x + r * K + offs, mask=m, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(v), 0)
    s = tl.maximum(tl.math.div_rn(amax, 448.0), 1.0 / (448.0 * 512.0))
    tl.store(scale + r, s)
    if DIV == 1:
        q = tl.math.div_rn(v, s)
    else:
        q = v * tl.math.div_rn(1.0, s)
    q = tl.minimum(tl.maximum(q, -448.0), 448.0)
    tl.store(out + r * K + offs, q.to(tl.float8e4nv), mask=m)


def tq(x, div, warps):
    M, K = x.shape
    out = torch.empty((M, K), device=dev, dtype=torch.float8_e4m3fn)
    s = torch.empty((M, 1), device=dev, dtype=torch.float32)
    _q[(M,)](x, out, s, K, triton.next_power_of_2(K), div, num_warps=warps)
    return out, s


def gt(fn, it=200):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(20):
            fn()
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(it):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / (it * 20)


torch.manual_seed(0)
for K in (2560, 6144):
    for div in (1, 0):
        bad_q = bad_s = 0
        n = 0
        for t in range(60):
            x = (torch.randn(256, K, device=dev) * torch.exp(torch.randn(256, K, device=dev) * (t % 4))).to(torch.bfloat16)
            if t % 10 == 0:
                x[0] = 0
            rq, rs = ops.scaled_fp8_quant(x, None, use_per_token_if_dynamic=True)
            q, s = tq(x, div, 8)
            bad_q += int((rq.view(torch.uint8) != q.view(torch.uint8)).sum())
            bad_s += int((rs != s).sum())
            n += x.numel()
        print(f"K {K} {'x / s' if div else 'x * (1 / s)'}: fp8 byte mismatches {bad_q} / {n}, scale mismatches {bad_s}")
    x = torch.randn(88, K, device=dev, dtype=torch.bfloat16)
    t_ref = gt(lambda: ops.scaled_fp8_quant(x, None, use_per_token_if_dynamic=True))
    ts = {w: gt(lambda: tq(x, 1, w)) for w in (4, 8, 16)}
    print(f"K {K} M 88: vLLM {t_ref:.2f} us, triton " + ", ".join(f"{w} warps {t:.2f} us" for w, t in ts.items()))
