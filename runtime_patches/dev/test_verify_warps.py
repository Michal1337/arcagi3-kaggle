"""test_verify_warps.py: the deferred GDN verify with 8 / 16 warps instead of 4 (BV 128): bit-identical outputs,
correction / key / gate records and flushed states vs 4 warps on random inputs with history lengths 0..7 (flushes
included)?, and the hot / cold time per launch (bench_verify_cold.py's setup). VLLM_ARC3_GDN_DEFER=8."""
import torch

import vllm.model_executor.layers.mamba.ops.arc3_gdn_recoverssm as gr

assert gr.ARC3_DEFER_HIST == 8
dev = "cuda"
H, HV, K, V, W, N, L = 16, 48, 128, 128, 4, 22, 36
SLOTS = 28
torch.manual_seed(0)
gr.ARC3_ROW_SLOT[0] = None
gr.ARC3_HIST_LENGTHS.clear()


def make_hist(lens):
    h = gr.allocate_gdn_defer_history(SLOTS, H, HV, K, V, 8, dev)
    h.correction.normal_(0, 0.02)
    h.key.normal_(0, 0.08)
    h.gate.uniform_(-0.2, -0.01)
    h.length.copy_(lens)
    h.round.copy_((torch.rand(SLOTS, 8, device=dev) < 0.4).to(torch.uint8))
    return h


make_hist(torch.zeros(SLOTS, dtype=torch.int32, device=dev))  # allocates the row -> slot map
gr.ARC3_ROW_SLOT[0][:N] = torch.arange(N, dtype=torch.int32, device=dev)
running = torch.arange(1, 1 + N, dtype=torch.int32, device=dev)
qsl = torch.arange(0, (N + 1) * W, W, dtype=torch.int32, device=dev)
A_log = torch.randn(HV, device=dev) * 0.5
dt_bias = torch.randn(HV, device=dev) * 0.5
T = N * W


def inputs():
    return (torch.randn(1, T, H, K, device=dev).to(torch.bfloat16), torch.randn(1, T, H, K, device=dev).to(torch.bfloat16),
            torch.randn(1, T, HV, V, device=dev).to(torch.bfloat16), torch.randn(T, HV, device=dev).to(torch.bfloat16),
            torch.randn(T, HV, device=dev).to(torch.bfloat16))


def run(warps, x, state, hist):
    gr.VERIFY_NUM_WARPS = warps
    rec = gr.allocate_gdn_recoverssm_records(SLOTS, H, HV, K, V, W, dev)
    st = state.clone()
    snap = (hist.correction.clone(), hist.key.clone(), hist.gate.clone())
    o = gr.gdn_recoverssm_verify(*x, A_log, dt_bias, st, qsl, running, rec, hist=hist)
    after = (hist.correction.clone(), hist.key.clone(), hist.gate.clone())
    hist.correction.copy_(snap[0]); hist.key.copy_(snap[1]); hist.gate.copy_(snap[2])
    return o, st, after


bad = {8: 0, 16: 0}
for t in range(30):
    lens = torch.randint(0, 8, (SLOTS,), dtype=torch.int32, device=dev)
    hist = make_hist(lens)
    state = (torch.randn(N + 2, HV, V, K, device=dev) * 0.05).to(torch.bfloat16)
    x = inputs()
    ref = run(4, x, state, hist)
    for w in (8, 16):
        got = run(w, x, state, hist)
        same = torch.equal(ref[0], got[0]) and torch.equal(ref[1], got[1]) and all(
            torch.equal(p, q) for p, q in zip(ref[2], got[2]))
        bad[w] += 0 if same else 1
print("trials (of 30) not bit-identical to 4 warps:", bad)

# timing: server-like history (0 / 3 / 6 cycling), 36 layers rotated (cold) or one layer (hot)
lens = torch.tensor([(0, 3, 6)[r % 3] for r in range(SLOTS)], dtype=torch.int32, device=dev)
hists = [make_hist(lens) for _ in range(L)]
recs = [gr.allocate_gdn_recoverssm_records(SLOTS, H, HV, K, V, W, dev) for _ in range(L)]
states = [(torch.randn(N + 2, HV, V, K, device=dev) * 0.05).to(torch.bfloat16) for _ in range(L)]
x = inputs()


def gt(layers, it=20):
    def body():
        for i in layers:
            gr.gdn_recoverssm_verify(*x, A_log, dt_bias, states[i], qsl, running, recs[i], hist=hists[i])
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        body()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(it):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / (it * len(layers))


for w in (4, 8, 16):
    gr.VERIFY_NUM_WARPS = w
    print(f"{w} warps: hot {gt([0] * L):.1f} us, cold {gt(list(range(L))):.1f} us per launch")
