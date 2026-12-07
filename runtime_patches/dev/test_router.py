"""test_router.py: the patched Triton router vs vLLM's CUDA topk_softmax at E = 512 / 480 / 448 and 8-128 rows: identical
ids, weights to 1e-6; CUDA-graph timing of both."""
import torch
import vllm._custom_ops as ops
import vllm.model_executor.layers.fused_moe.router.fused_topk_router as r

dev = "cuda"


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
for E in (512, 480, 448):
    for rows in (8, 56, 100, 128):
        x = torch.randn(rows, E, device=dev, dtype=torch.bfloat16)
        w1 = torch.empty(rows, 10, device=dev, dtype=torch.float32); i1 = torch.empty(rows, 10, device=dev, dtype=torch.int32); t1 = torch.empty_like(i1)
        w2 = torch.empty_like(w1); i2 = torch.empty_like(i1); t2 = torch.empty_like(i1)
        cuda = lambda: ops.topk_softmax(w1, i1, t1, x, True, is_padding=None)
        tri = lambda: r.vllm_topk_softmax(w2, i2, t2, x, True)
        cuda(); tri(); torch.cuda.synchronize()
        same = bool((i1 == i2).all())
        dw = (w1 - w2).abs().max().item()
        print(f"E={E} rows={rows:3d}: ids equal {same}, max weight diff {dw:.1e}, applies {r._arc3_router_applies(w2, i2, t2, x)}, "
              f"CUDA op {gt(cuda):.1f} us, patched {gt(tri):.1f} us")
