"""test_intkv_server.py K V ROT: the qsa-kv-int writer/reader at the server's geometry - 2432-token pages, a cache of
~19 GB (byte offsets far beyond 2^31), decode (56 rows) and prefill-config (2048 rows) reads - against torch
attention over a torch decode of the same cache."""
import math
import sys

import torch
import vllm.models.qwen4_exp.nvidia.ops.qsa as ops

SRC = "/home/user/arc3/fi071/port/intkv_src.py"
exec(compile(open(SRC).read(), SRC, "exec"), ops.__dict__)
dev = "cuda"
HQ, HKV, D, TOPK, PAGE = 24, 2, 256, 2048, 2432
kb, vb, rot = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "1"
C = ops.intkv_part_bytes(kb) + ops.intkv_part_bytes(vb)
NB = int(18e9 // (HKV * PAGE * C))
cache = torch.zeros(NB, HKV, PAGE, C, dtype=torch.uint8, device=dev)
print(f"cache {tuple(cache.shape)} {cache.numel() / 1e9:.1f} GB, last block byte offset {cache.stride(0) * (NB - 1) / 2**31:.1f} x 2^31")


def hadamard(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return (h / math.sqrt(n)).to(dev)


H = hadamard(256)


def deq_part(c, off, bits):  # [..., C] uint8 -> [..., 256]
    c = c[..., off: off + ops.intkv_part_bytes(bits)].contiguous()
    if bits == 8:
        return c.view(torch.float8_e4m3fn).float()
    cl = c.long()
    nib = cl[..., :128]
    lo, hi = nib & 15, nib >> 4
    b = torch.arange(128, device=dev)
    for p in range(bits - 4):
        pl = cl[..., 128 + 32 * p: 160 + 32 * p][..., b % 32]
        lo |= ((pl >> (2 * (b // 32))) & 1) << (4 + p)
        hi |= ((pl >> (2 * (b // 32) + 1)) & 1) << (4 + p)
    u = torch.stack((lo, hi), -1).flatten(-2)
    sc = c[..., 128 + 32 * (bits - 4):].contiguous().view(torch.float8_e4m3fn).float()
    return ((u - 2 ** (bits - 1)).float().unflatten(-1, (16, 16)) * sc[..., None]).flatten(-2)


torch.manual_seed(0)
for R, per, CTX, pf in ((14, 4, 9000, False), (1, 2048, 30000, True)):
    ppr = (CTX + PAGE - 1) // PAGE
    # requests' blocks spread over the whole cache, the last ones near its end
    bt = torch.stack([torch.randperm(NB, device=dev)[:ppr] for _ in range(R)]).to(torch.int32)
    bt[0, -1] = NB - 1
    pos = torch.arange(CTX, device=dev)
    K = torch.randn(R, CTX, HKV, D, device=dev, dtype=torch.bfloat16) * 2
    V = torch.randn(R, CTX, HKV, D, device=dev, dtype=torch.bfloat16)
    for r in range(R):
        slots = bt[r, pos // PAGE].long() * PAGE + pos % PAGE
        # the writer gets strided K/V views like the server's (slices of a wider buffer)
        wide = torch.cat((K[r].flatten(1), V[r].flatten(1), K[r].flatten(1)), 1)
        k_view = wide[:, : HKV * D].view(CTX, HKV, D)
        v_view = wide[:, HKV * D: 2 * HKV * D].view(CTX, HKV, D)
        ops.qsa_write_cache_int(k_view, v_view, cache, slots, 1.0, 1.0, kb, vb, rot)
    rows = R * per
    idx = torch.full((rows, TOPK + 1), -1, dtype=torch.int32, device=dev)
    for i in range(rows):
        n = TOPK if i % 7 else 700  # some rows with short selections
        idx[i, :n] = torch.sort(torch.randperm(CTX, device=dev)[:n]).values.to(torch.int32)
        idx[i, TOPK] = n
    t2r = torch.arange(R, device=dev, dtype=torch.int32).repeat_interleave(per)
    q = torch.randn(rows, HQ, D, device=dev, dtype=torch.bfloat16)
    gate = torch.randn(rows, HQ * D, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    ops.qsa_sparse_paged_attention_int(q, cache, idx, bt, t2r, pf, out, 1.0, 1.0, kb, vb, rot, output_gate=gate)
    ref = torch.empty(rows, HQ, D, device=dev)
    for i in range(0, rows, max(1, rows // 64)):  # 64 sampled rows
        r = int(t2r[i])
        tok = idx[i, : int(idx[i, TOPK])].long()
        cells = cache[bt[r, tok // PAGE].long(), :, tok % PAGE]  # [n, HKV, C]
        k = deq_part(cells, 0, kb)
        v = deq_part(cells, ops.intkv_part_bytes(kb), vb)
        if rot:
            v = v @ H
        for h in range(HKV):
            p = torch.softmax(q[i, h * 12:(h + 1) * 12].float() @ k[:, h].t() / 16.0, -1)
            ref[i, h * 12:(h + 1) * 12] = p @ v[:, h]
    sel = torch.arange(0, rows, max(1, rows // 64), device=dev)
    refg = ref[sel].to(torch.bfloat16).float() * torch.sigmoid(gate.view_as(q)[sel].float())
    err = ((out[sel].float() - refg).norm() / refg.norm()).item()
    print(f"{'prefill' if pf else 'decode'} rows {rows}: kernel vs torch decode of the cache rel {err:.1e}")
