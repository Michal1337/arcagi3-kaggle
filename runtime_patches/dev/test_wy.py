"""test_wy.py: numerics of the WY deferred verify (VLLM_ARC3_GDN_DEFER_WY=1) over many steps. Three paths on the
same random inputs: F = stock verify + per-step commit with an FP32 state (the exact recurrence), A = the same with the
BF16 state (production), W = the WY deferred path (BF16 checkpoint). Reports W vs F, A vs F, W vs A per step range:
max |diff| / max |F|, mean |diff| / mean |F|, share of BF16 output elements that differ."""
import sys
from types import SimpleNamespace

import torch

import vllm.model_executor.layers.mamba.ops.arc3_gdn_recoverssm as gr

assert gr.ARC3_DEFER_HIST > 0 and gr.ARC3_DEFER_WY, "set VLLM_ARC3_GDN_DEFER and VLLM_ARC3_GDN_DEFER_WY=1"
torch.manual_seed(0)
dev = "cuda"
H, HV, K, V, W = 16, 48, 128, 128, 4
SLOTS, BLOCKS, N, STEPS = 8, 32, 4, 60
gr.ARC3_ROW_SLOT[0] = None
gr.ARC3_HIST_LENGTHS.clear()
hist = gr.allocate_gdn_defer_history(SLOTS, H, HV, K, V, gr.ARC3_DEFER_HIST, dev)
slots = [3, 5, 0, 6]
gr.ARC3_ROW_SLOT[0][:N] = torch.tensor(slots, dtype=torch.int32, device=dev)
state0 = torch.randn(BLOCKS, HV, V, K, device=dev) * 0.05
s_f, s_a, s_w = state0.clone(), state0.to(torch.bfloat16), state0.to(torch.bfloat16)
rec_f, rec_a, rec_w = (gr.allocate_gdn_recoverssm_records(SLOTS, H, HV, K, V, W, dev) for _ in range(3))
ctx_f = gr.GDNRecoverSSMCommitContext.create([SimpleNamespace(kv_cache=(None, s_f), recoverssm_records=rec_f, arc3_defer_hist=None)])
ctx_a = gr.GDNRecoverSSMCommitContext.create([SimpleNamespace(kv_cache=(None, s_a), recoverssm_records=rec_a, arc3_defer_hist=None)])
ctx_w = gr.GDNRecoverSSMCommitContext.create([SimpleNamespace(kv_cache=(None, s_w), recoverssm_records=rec_w, arc3_defer_hist=hist)])
running = torch.tensor([2 + 3 * i for i in range(N)], dtype=torch.int32, device=dev)
qsl = torch.arange(0, (N + 1) * W, W, dtype=torch.int32, device=dev)
A_log = torch.randn(HV, device=dev) * 0.5
dt_bias = torch.randn(HV, device=dev) * 0.5


def stats(x, ref):
    d = (x.float() - ref.float()).abs()
    return (d.max() / ref.float().abs().max()).item(), (d.mean() / ref.float().abs().mean()).item(), \
        (x.to(torch.bfloat16) != ref.to(torch.bfloat16)).float().mean().item()


acc = {"W-F": [], "A-F": [], "W-A": []}
for step in range(STEPS):
    T = N * W
    q, k = (torch.randn(1, T, H, K, device=dev).to(torch.bfloat16) for _ in range(2))
    v = torch.randn(1, T, HV, V, device=dev).to(torch.bfloat16)
    a, b = (torch.randn(T, HV, device=dev).to(torch.bfloat16) for _ in range(2))
    o_f = gr.gdn_recoverssm_verify(q, k, v, a, b, A_log, dt_bias, s_f, qsl, running, rec_f).float()
    o_a = gr.gdn_recoverssm_verify(q, k, v, a, b, A_log, dt_bias, s_a, qsl, running, rec_a).float()
    o_w = gr.gdn_recoverssm_verify(q, k, v, a, b, A_log, dt_bias, s_w, qsl, running, rec_w, hist=hist).float()
    ns = torch.randint(1, W + 1, (N,), dtype=torch.int32, device=dev)
    for ctx in (ctx_f, ctx_a, ctx_w):
        ctx.commit(ns, running, qsl)
    torch.cuda.synchronize()
    # only the accepted window positions matter downstream; compare every position anyway (all are outputs)
    acc["W-F"].append(stats(o_w, o_f))
    acc["A-F"].append(stats(o_a, o_f))
    acc["W-A"].append(stats(o_w, o_a))
    if not torch.isfinite(o_w).all():
        print(f"step {step}: non-finite WY output")
        sys.exit(1)
for name, rows in acc.items():
    r = torch.tensor(rows)
    print(f"{name}: max rel {r[:, 0].max():.2e}  mean rel {r[:, 1].mean():.2e}  bf16 elements differing {100 * r[:, 2].mean():.2f}% "
          f"(last 10 steps {100 * r[-10:, 2].mean():.2f}%)")
