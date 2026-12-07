"""test_normq.py: a fused GDN gated RMSNorm + per-token FP8 quant (one program per token: the 48 heads' 128-wide rows
normalized with the stock kernel's per-row reduction, gated, rounded to BF16, then the row's absmax scale and x / s
to FP8) vs the stock path (gdn-copy-free's layer_norm_fwd_kernel launch, then vLLM's dynamic per-token quant):
identical FP8 bytes and scales?, and the time at 88 rows."""
import torch
import triton
import triton.language as tl
from vllm import _custom_ops as ops
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import calc_rows_per_block, layer_norm_fwd_kernel
from vllm.utils.math_utils import cdiv, next_power_of_2

dev = "cuda"
HV, V, EPS = 48, 128, 1e-6


@triton.jit
def norm_quant(x_ptr, z_ptr, w_ptr, q_ptr, s_ptr, y_ptr, stride_x, stride_z, eps,
               HV: tl.constexpr, V: tl.constexpr, HP: tl.constexpr, STORE_Y: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, HP)
    c = tl.arange(0, V)
    mask = (h < HV)[:, None] & (c < V)[None, :]
    offs = h[:, None] * V + c[None, :]
    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    xbar = tl.where(mask, x, 0.0)
    var = tl.sum(xbar * xbar, axis=1) / V
    rstd = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = x * rstd[:, None]
    y = y * w
    z = tl.load(z_ptr + row * stride_z + offs, mask=mask, other=0.0).to(tl.float32)
    y *= z * tl.sigmoid(z)
    yb = y.to(tl.bfloat16)
    if STORE_Y:
        tl.store(y_ptr + row * HV * V + offs, yb, mask=mask)
    yf = tl.where(mask, yb.to(tl.float32), 0.0)
    amax = tl.max(tl.max(tl.abs(yf), axis=1), axis=0)
    s = tl.maximum(tl.math.div_rn(amax, 448.0), 1.0 / (448.0 * 512.0))
    tl.store(s_ptr + row, s)
    qv = tl.minimum(tl.maximum(tl.math.div_rn(yf, s), -448.0), 448.0)
    tl.store(q_ptr + row * HV * V + offs, qv.to(tl.float8e4nv), mask=mask)


def stock(x, z, w):
    T = x.shape[0]
    xx = x.view(T, HV * V)
    gate = z
    out = torch.empty_like(xx)
    rstd = torch.empty((HV * T,), dtype=torch.float32, device=dev)
    rpb = calc_rows_per_block(T * HV, xx.device)
    layer_norm_fwd_kernel[(cdiv(T, rpb), HV)](
        xx, out, w, None, gate, None, rstd, xx.stride(0), out.stride(0), gate.stride(0), T, V, EPS,
        BLOCK_N=next_power_of_2(V), ROWS_PER_BLOCK=rpb, HAS_BIAS=False, HAS_Z=True, NORM_BEFORE_GATE=True,
        IS_RMS_NORM=True, ACTIVATION="silu", num_warps=min(max(next_power_of_2(V) // 256, 1), 8))
    q, s = ops.scaled_fp8_quant(out, None, use_per_token_if_dynamic=True)
    return out, q, s


def fused(x, z, w, warps=8, store_y=False):
    T = x.shape[0]
    q = torch.empty((T, HV * V), device=dev, dtype=torch.float8_e4m3fn)
    s = torch.empty((T, 1), device=dev, dtype=torch.float32)
    y = torch.empty((T, HV * V), device=dev, dtype=torch.bfloat16) if store_y else q
    norm_quant[(T,)](x, z, w, q, s, y, HV * V, z.stride(0), EPS, HV, V, 64, store_y, num_warps=warps)
    return (y if store_y else None), q, s


def gt(fn, it=100):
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
for warps in (4, 8):
    bad_y = bad_q = bad_s = n = 0
    for t in range(40):
        T = (1, 7, 56, 88, 112)[t % 5]
        qkvz = (torch.randn(T, 16384, device=dev) * (0.5 + t % 4)).to(torch.bfloat16)
        z = qkvz[:, 10240:]
        x = (torch.randn(T, HV, V, device=dev) * torch.exp(torch.randn(T, HV, 1, device=dev))).to(torch.bfloat16)
        w = (torch.rand(HV * V, device=dev) + 0.5).to(torch.bfloat16)
        ry, rq, rs = stock(x, z, w)
        y, q, s = fused(x, z, w, warps, store_y=True)
        bad_y += int((ry != y).sum())
        bad_q += int((rq.view(torch.uint8) != q.view(torch.uint8)).sum())
        bad_s += int((rs != s).sum())
        n += ry.numel()
    print(f"{warps} warps: mismatches vs stock: norm output {bad_y}, fp8 bytes {bad_q} (of {n}), scales {bad_s}")
T = 88
qkvz = torch.randn(T, 16384, device=dev).to(torch.bfloat16)
z = qkvz[:, 10240:]
x = torch.randn(T, HV, V, device=dev).to(torch.bfloat16)
w = (torch.rand(HV * V, device=dev) + 0.5).to(torch.bfloat16)
print(f"88 rows: stock norm + quant {gt(lambda: stock(x, z, w)):.2f} us, fused 4 warps {gt(lambda: fused(x, z, w, 4)):.2f} us, "
      f"8 warps {gt(lambda: fused(x, z, w, 8)):.2f} us, 16 warps {gt(lambda: fused(x, z, w, 16)):.2f} us")
