"""bench_defer.py: GDN verify kernel time at 21 rows: stock (+ the per-step commit) vs deferred with n history entries."""
from types import SimpleNamespace

import torch

import vllm.model_executor.layers.mamba.ops.arc3_gdn_recoverssm as gr

dev = "cuda"
H, HV, K, V, W, N = 16, 48, 128, 128, 4, 21
SLOTS = 28
gr.ARC3_ROW_SLOT[0] = None
gr.ARC3_HIST_LENGTHS.clear()
hist = gr.allocate_gdn_defer_history(SLOTS, H, HV, K, V, 8, dev)
gr.ARC3_ROW_SLOT[0][:N] = torch.arange(N, dtype=torch.int32, device=dev)
rec = gr.allocate_gdn_recoverssm_records(SLOTS, H, HV, K, V, W, dev)
state = (torch.randn(64, HV, V, K, device=dev) * 0.05).to(torch.bfloat16)
running = torch.arange(2, 2 + N, dtype=torch.int32, device=dev)
qsl = torch.arange(0, (N + 1) * W, W, dtype=torch.int32, device=dev)
T = N * W
q = torch.randn(1, T, H, K, device=dev).to(torch.bfloat16)
k = torch.randn(1, T, H, K, device=dev).to(torch.bfloat16)
v = torch.randn(1, T, HV, V, device=dev).to(torch.bfloat16)
a = torch.randn(T, HV, device=dev).to(torch.bfloat16)
b = torch.randn(T, HV, device=dev).to(torch.bfloat16)
A_log = torch.randn(HV, device=dev) * 0.5
dt_bias = torch.randn(HV, device=dev) * 0.5
ctx = gr.GDNRecoverSSMCommitContext.create([SimpleNamespace(kv_cache=(None, state), recoverssm_records=rec, arc3_defer_hist=None)])
ns = torch.full((N,), 3, dtype=torch.int32, device=dev)


def timed(fn, iters=200):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000 / iters


t_v = timed(lambda: gr.gdn_recoverssm_verify(q, k, v, a, b, A_log, dt_bias, state, qsl, running, rec))
t_c = timed(lambda: ctx.commit(ns, running, qsl))
print(f"stock: verify {t_v:6.1f} us + commit (1 layer) {t_c:6.1f} us = {t_v + t_c:6.1f} us per layer")
for n in (0, 2, 4, 6):
    hist.length[:N] = n
    hist.round[:N] = 0
    if n:
        hist.round[:N, n - 1] = 1
    t_d = timed(lambda: gr.gdn_recoverssm_verify(q, k, v, a, b, A_log, dt_bias, state, qsl, running, rec, hist=hist))
    hist.length[:N] = n
    print(f"deferred, {n} history entries (no flush): verify {t_d:6.1f} us")
