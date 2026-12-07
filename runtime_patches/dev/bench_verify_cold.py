"""bench_verify_cold.py: the deferred GDN verify as the server runs it - 36 layers' state pools and histories rotated
in one CUDA graph (each launch reads its layer's states cold from DRAM), 22 requests x 4 window tokens, history
lengths cycling 0 / 3 / 6 over the rows (6 + 4 > 8: a flush that also writes the state). Per-launch time hot (one
layer repeated, L2-resident) vs cold, and the DRAM bytes a launch moves. Run with VLLM_ARC3_GDN_DEFER=8."""
import torch

import vllm.model_executor.layers.mamba.ops.arc3_gdn_recoverssm as gr

assert gr.ARC3_DEFER_HIST == 8, "set VLLM_ARC3_GDN_DEFER=8"
dev = "cuda"
H, HV, K, V, W, N, L = 16, 48, 128, 128, 4, 22, 36
SLOTS = 28
torch.manual_seed(0)
gr.ARC3_ROW_SLOT[0] = None
gr.ARC3_HIST_LENGTHS.clear()
hists, recs, states = [], [], []
for _ in range(L):
    h = gr.allocate_gdn_defer_history(SLOTS, H, HV, K, V, 8, dev)
    h.correction.normal_(0, 0.02)
    h.key.normal_(0, 0.08)
    h.gate.uniform_(-0.2, -0.01)
    lens = torch.tensor([(0, 3, 6)[r % 3] for r in range(SLOTS)], dtype=torch.int32, device=dev)
    h.length.copy_(lens)
    h.round.zero_()
    for r in range(SLOTS):
        n = int(lens[r])
        for j in range(2, n, 3):
            h.round[r, j] = 1
    hists.append(h)
    recs.append(gr.allocate_gdn_recoverssm_records(SLOTS, H, HV, K, V, W, dev))
    states.append((torch.randn(N + 2, HV, V, K, device=dev) * 0.05).to(torch.bfloat16))
gr.ARC3_ROW_SLOT[0][:N] = torch.arange(N, dtype=torch.int32, device=dev)
running = torch.arange(1, 1 + N, dtype=torch.int32, device=dev)
qsl = torch.arange(0, (N + 1) * W, W, dtype=torch.int32, device=dev)
T = N * W
q = torch.randn(1, T, H, K, device=dev).to(torch.bfloat16)
k = torch.randn(1, T, H, K, device=dev).to(torch.bfloat16)
v = torch.randn(1, T, HV, V, device=dev).to(torch.bfloat16)
a = torch.randn(T, HV, device=dev).to(torch.bfloat16)
b = torch.randn(T, HV, device=dev).to(torch.bfloat16)
A_log = torch.randn(HV, device=dev) * 0.5
dt_bias = torch.randn(HV, device=dev) * 0.5


def verify(i):
    return gr.gdn_recoverssm_verify(q, k, v, a, b, A_log, dt_bias, states[i], qsl, running, recs[i], hist=hists[i])


def gt(layers, it=20):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for i in layers[:2]:
            verify(i)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in layers:
            verify(i)
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(it):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / (it * len(layers))


state_mb = N * HV * V * K * 2 / 1e6
flush_rows = sum(1 for r in range(N) if (0, 3, 6)[r % 3] + W > 8)
hist_mb = N * HV * 8 * (V + K) * 4 / 1e6 * (3 / 6)  # mean 3 entries of 8: corrections + keys (fp32)
print(f"per launch: state read {state_mb:.1f} MB, state write on flush {state_mb * flush_rows / N:.1f} MB, "
      f"history ~{hist_mb:.1f} MB")
t_hot = gt([0] * L)
t_cold = gt(list(range(L)))
print(f"verify per launch: hot (one layer, L2) {t_hot:.1f} us, cold (36 layers rotated) {t_cold:.1f} us; "
      f"cold effective {(state_mb * (1 + flush_rows / N) + hist_mb) / t_cold:.2f} TB/s")
