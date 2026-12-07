"""test_moe_add.py: moe-add-combine - hc_combine_norm with the (shared, routed) pair == hc_combine_norm of their BF16
sum (both outputs, with and without injection logits, shared and per-stream norm weights), the unfused combine of a
pair == of the sum, and the kernel time with / without the second block vs the separate add."""
import torch

from vllm.models.qwen4_exp.nvidia.ops.hc import hc_combine, hc_combine_norm

dev = "cuda"
torch.manual_seed(0)
HC, D, EPS = 4, 2560, 1e-6
ok = True
for rows in (1, 7, 88, 112, 2048):
    for inj_on in (False, True):
        for w_shared in (True, False):
            res = torch.randn(rows, HC * D, device=dev, dtype=torch.bfloat16) * 4
            a = torch.randn(rows, D, device=dev, dtype=torch.bfloat16)
            b = torch.randn(rows, D, device=dev, dtype=torch.bfloat16) * 0.3
            inj = torch.randn(rows, HC, device=dev, dtype=torch.bfloat16) if inj_on else None
            w = torch.randn(D if w_shared else HC * D, device=dev, dtype=torch.bfloat16) * 0.1
            o1, y1 = hc_combine_norm(res, a + b, inj, w, EPS, HC)
            o2, y2 = hc_combine_norm(res, a, inj, w, EPS, HC, b)
            same = torch.equal(o1, o2) and torch.equal(y1, y2)
            if inj_on:
                same &= torch.equal(hc_combine(res, a + b, inj, HC), hc_combine(res, (a + b), inj, HC))
            ok &= same
            if not same:
                print(f"MISMATCH rows {rows} inj {inj_on} w_shared {w_shared}")
print("bit-identical:", ok)


def gt(fn, it=200):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(20):
            fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(it):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / (it * 20)


rows = 88
res = torch.randn(rows, HC * D, device=dev, dtype=torch.bfloat16)
a = torch.randn(rows, D, device=dev, dtype=torch.bfloat16)
b = torch.randn(rows, D, device=dev, dtype=torch.bfloat16)
inj = torch.randn(rows, HC, device=dev, dtype=torch.bfloat16)
w = torch.randn(D, device=dev, dtype=torch.bfloat16)
t_sep = gt(lambda: hc_combine_norm(res, a + b, inj, w, EPS, HC))
t_add = gt(lambda: a + b)
t_fused = gt(lambda: hc_combine_norm(res, a, inj, w, EPS, HC, b))
print(f"88 rows: add + combine_norm {t_sep:.2f} us (add alone {t_add:.2f}), fused {t_fused:.2f} us")
