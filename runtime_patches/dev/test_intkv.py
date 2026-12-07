"""test_intkv.py [K_BITS V_BITS V_ROT ...]: the qsa-kv-int writer + split-K reader (intkv_src.py, exec'd into the
stock ops module) against (a) torch attention over a torch decode of the written cache (must match to rounding),
(b) the exact K/V on real dumped QSA chunks (the format's error; FP8 kernel alongside), (c) CUDA-graph timing at
56 and 112 decode rows vs the FP8 kernel."""
import glob
import math
import sys

import torch
import vllm.models.qwen4_exp.nvidia.ops.qsa as ops

SRC = "/home/user/arc3/fi071/port/intkv_src.py"
exec(compile(open(SRC).read(), SRC, "exec"), ops.__dict__)
dev = "cuda"
HQ, HKV, D, TOPK, PAGE = 24, 2, 256, 2048, 128
args = sys.argv[1:] or ["5", "5", "1"]
FORMATS = [(int(args[i]), int(args[i + 1]), args[i + 2] == "1") for i in range(0, len(args), 3)]


def hadamard(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return (h / math.sqrt(n)).to(dev)


H = hadamard(256)


def deq_part(cache, off, bits):  # [B, n, N, C] uint8 -> [B, N, n, 256] float
    c = cache[..., off: off + ops.intkv_part_bytes(bits)].contiguous()
    if bits == 8:
        out = c.view(torch.float8_e4m3fn).float()
    else:
        cl = c.long()
        nib = cl[..., :128]
        lo, hi = nib & 15, nib >> 4
        b = torch.arange(128, device=dev)
        for p in range(bits - 4):
            # plane byte b % 32, bits 2 (b // 32) (element 2b) and 2 (b // 32) + 1 (element 2b + 1)
            pl = cl[..., 128 + 32 * p: 160 + 32 * p][..., b % 32]
            lo |= ((pl >> (2 * (b // 32))) & 1) << (4 + p)
            hi |= ((pl >> (2 * (b // 32) + 1)) & 1) << (4 + p)
        u = torch.stack((lo, hi), -1).flatten(-2)
        sc = c[..., 128 + 32 * (bits - 4):].contiguous().view(torch.float8_e4m3fn).float()
        out = ((u - 2 ** (bits - 1)).float().unflatten(-1, (16, 16)) * sc[..., None]).flatten(-2)
    return out.transpose(1, 2)


def setup(K, V, R, CTX):
    """block table, slots for R requests of CTX tokens; K/V [R, CTX, n, 256]."""
    ppr = (CTX + PAGE - 1) // PAGE
    nblocks = R * ppr + 4
    bt = (torch.randperm(nblocks - 1, device=dev)[: R * ppr].view(R, ppr) + 1).to(torch.int32)
    pos = torch.arange(CTX, device=dev)
    slots = torch.stack([bt[r, pos // PAGE].long() * PAGE + pos % PAGE for r in range(R)])
    return nblocks, bt, slots


def make_inputs(R, MTP, CTX, K, V, q=None):
    rows = R * MTP
    nblocks, bt, slots = setup(K, V, R, CTX)
    idx = torch.full((rows, TOPK + 1), -1, dtype=torch.int32, device=dev)
    for i in range(rows):
        sel = torch.sort(torch.randperm(CTX, device=dev)[:TOPK]).values
        idx[i, : sel.numel()] = sel.to(torch.int32)
        idx[i, TOPK] = sel.numel()
    t2r = torch.arange(R, device=dev, dtype=torch.int32).repeat_interleave(MTP)
    if q is None:
        q = torch.randn(rows, HQ, D, device=dev, dtype=torch.bfloat16)
    gate = torch.randn(rows, HQ * D, device=dev, dtype=torch.bfloat16)
    return dict(rows=rows, nblocks=nblocks, bt=bt, slots=slots, idx=idx, t2r=t2r, q=q, gate=gate)


def write_int(I, K, V, kb, vb, rot):
    C = ops.intkv_part_bytes(kb) + ops.intkv_part_bytes(vb)
    cache = torch.zeros(I["nblocks"], HKV, PAGE, C, dtype=torch.uint8, device=dev)
    for r in range(K.shape[0]):
        ops.qsa_write_cache_int(K[r], V[r], cache, I["slots"][r], 1.0, 1.0, kb, vb, rot)
    return cache


def write_fp8(I, K, V):
    kc = torch.zeros(I["nblocks"], PAGE, HKV, D, dtype=torch.float8_e4m3fn, device=dev)
    vc = torch.zeros_like(kc)
    for r in range(K.shape[0]):
        kc.view(-1, HKV, D)[I["slots"][r]] = K[r].to(torch.float8_e4m3fn)
        vc.view(-1, HKV, D)[I["slots"][r]] = V[r].to(torch.float8_e4m3fn)
    return kc, vc


def attend(I, Kc, Vc, src_k=None, src_v=None):
    """torch reference: Kc/Vc [B, N, n, 256] cache tensors (or the source [R, CTX, n, 256])."""
    q, idx, bt, t2r = I["q"], I["idx"], I["bt"], I["t2r"]
    res = torch.empty(I["rows"], HQ, D, device=dev)
    for i in range(I["rows"]):
        r = int(t2r[i])
        tok = idx[i, : int(idx[i, TOPK])].long()
        if src_k is not None:
            k, v = src_k[r, tok].float(), src_v[r, tok].float()
        else:
            pg, off = bt[r, tok // PAGE].long(), tok % PAGE
            k, v = Kc[pg, off].float(), Vc[pg, off].float()
        for h in range(HKV):
            qs = q[i, h * 12:(h + 1) * 12].float()
            p = torch.softmax(qs @ k[:, h].t() / 16.0, -1)
            res[i, h * 12:(h + 1) * 12] = p @ v[:, h]
    return res.to(torch.bfloat16).float() * torch.sigmoid(I["gate"].view_as(q).float())


def run_int(I, cache, kb, vb, rot, out):
    return lambda: ops.qsa_sparse_paged_attention_int(
        I["q"], cache, I["idx"], I["bt"], I["t2r"], False, out, 1.0, 1.0, kb, vb, rot, output_gate=I["gate"])


def run_fp8(I, kc, vc, out):
    return lambda: ops.qsa_sparse_paged_attention(
        I["q"], kc, vc, I["idx"], I["bt"], I["t2r"], False, out, 1.0, 1.0, output_gate=I["gate"])


rel = lambda a, b: ((a.float() - b).norm() / b.norm()).item()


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
# (a) exactness of the kernel against a torch decode, random data, 4 requests x 3000 tokens
R, MTP, CTX = 4, 4, 3000
K = torch.randn(R, CTX, HKV, D, device=dev, dtype=torch.bfloat16)
V = torch.randn(R, CTX, HKV, D, device=dev, dtype=torch.bfloat16)
I = make_inputs(R, MTP, CTX, K, V)
for kb, vb, rot in FORMATS:
    cache = write_int(I, K, V, kb, vb, rot)
    out = torch.empty_like(I["q"])
    run_int(I, cache, kb, vb, rot, out)()
    Kd = deq_part(cache, 0, kb)
    Vd = deq_part(cache, ops.intkv_part_bytes(kb), vb)
    if rot:
        Vd = Vd @ H
    ref = attend(I, Kd, Vd)
    # the writer against a torch quantizer of the same rule (amax / qmax scale, round half away from 0)
    def tq(x, bits):
        if bits == 8:
            return x.float().to(torch.float8_e4m3fn).float()
        qm = 2 ** (bits - 1) - 1
        g = x.float().unflatten(-1, (16, 16))
        s = (g.abs().amax(-1, keepdim=True) / qm).clamp(max=448).to(torch.float8_e4m3fn).float()
        r = g / torch.where(s > 0, s, torch.ones_like(s))
        return (torch.clamp(torch.floor(r.abs() + 0.5), max=qm) * r.sign() * s).flatten(-2)
    pg, off = I["bt"][0, 5 // PAGE].long(), 5 % PAGE
    kq = tq(K[0, 5], kb)
    vsrc = V[0, 5].float() @ H if rot else V[0, 5].float()
    vq = tq(vsrc, vb)
    wk = (Kd[pg, off] - kq).abs().max().item()
    wv = (deq_part(cache, ops.intkv_part_bytes(kb), vb)[pg, off] - vq).abs().max().item()
    print(f"K{kb} V{vb} rot={int(rot)}: kernel vs torch decode rel {rel(out, ref):.1e}; "
          f"writer vs torch quantizer max diff K {wk:.1e} V {wv:.1e}")

# (b) error on real QSA K/V (12 dumped chunks), 56 query rows per chunk, the selection = all tokens (<= 2048)
errs = {f: [] for f in FORMATS + ["fp8"]}
for f in sorted(glob.glob("/home/user/arc3/fi071/kvdump/*.pt")):
    d = torch.load(f, map_location=dev)
    k, v, q = d["k"].to(torch.bfloat16), d["v"].to(torch.bfloat16), d["q"].to(torch.bfloat16)
    T = min(k.shape[0], TOPK)
    k, v = k[:T][None], v[:T][None]
    rows = torch.randperm(q.shape[0], device=dev)[:56]
    Ir = make_inputs(1, 56, T, k, v, q=q[rows].contiguous())
    exact = attend(Ir, None, None, k, v)
    kc, vc = write_fp8(Ir, k, v)
    o8 = torch.empty_like(Ir["q"])
    run_fp8(Ir, kc, vc, o8)()
    errs["fp8"].append(rel(o8, exact))
    for kb, vb, rot in FORMATS:
        cache = write_int(Ir, k, v, kb, vb, rot)
        o = torch.empty_like(Ir["q"])
        run_int(Ir, cache, kb, vb, rot, o)()
        errs[(kb, vb, rot)].append(rel(o, exact))
mean = lambda x: sum(x) / len(x)
print(f"real QSA K/V, gated attention output error vs exact: FP8 kernel {100 * mean(errs['fp8']):.2f}%", end="")
for fm in FORMATS:
    print(f", K{fm[0]}V{fm[1]}{'H' if fm[2] else ''} {100 * mean(errs[fm]):.2f}%", end="")
print()

# (c) timing at 56 / 112 decode rows (14 / 28 requests x 4), 6000-token contexts
for R in (14, 28):
    CTX = 6000
    K = torch.randn(R, CTX, HKV, D, device=dev, dtype=torch.bfloat16)
    V = torch.randn(R, CTX, HKV, D, device=dev, dtype=torch.bfloat16)
    I = make_inputs(R, 4, CTX, K, V)
    kc, vc = write_fp8(I, K, V)
    o8 = torch.empty_like(I["q"])
    line = f"timing {R * 4} rows: FP8 {gt(run_fp8(I, kc, vc, o8)):.1f} us"
    for kb, vb, rot in FORMATS:
        cache = write_int(I, K, V, kb, vb, rot)
        o = torch.empty_like(I["q"])
        line += f", K{kb}V{vb}{'H' if rot else ''} {gt(run_int(I, cache, kb, vb, rot, o)):.1f} us"
    slots = I["slots"][0, :56]
    cache = write_int(I, K, V, *FORMATS[0])
    line += f"; writer 56 tokens {gt(lambda: ops.qsa_write_cache_int(K[0, :56], V[0, :56], cache, slots, 1.0, 1.0, *FORMATS[0])):.1f} us"
    print(line, flush=True)
