"""bench_gdn_mma.py: DEFER verify time per launch, Triton vs the CUDA kernel (gdn_mma.cu), real shapes.

Rows 14 / 22 / 28, 4 window tokens, history lengths drawn like decode (~1/3 of rows flushing: length 5..8, else 0..4),
q/k/v strided views of one mixed-qkv buffer. Each measurement is a CUDA graph of L launches; warm = one layer's
tensors L times (state L2-resident), cold = L layer copies rotated (> 128 MB L2: states read from DRAM, like the
server's 36 layers). Graph replays of the two kernels are interleaved; per-launch medians over the repeats.
argv: [rows ...]; env BENCH_REPS (default 25), BENCH_LAYERS (default 12).
"""
import functools
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vllm.model_executor.layers.mamba.ops.arc3_gdn_recoverssm as gr  # noqa: E402

import gdn_mma  # noqa: E402

gdn_mma.load()
# BENCH_VARIANTS="tag:flag flag;tag2:flag": extra builds of gdn_mma.cu timed alongside (torch.ops.arc3_gdn_mma_<tag>)
VARIANTS = {}
for spec in filter(None, os.environ.get("BENCH_VARIANTS", "").split(";")):
    tag, _, fl = spec.partition(":")
    VARIANTS[tag] = functools.partial(gdn_mma.verify, op=gdn_mma.load(tag=tag, flags=fl.split()))
dev = "cuda"
H, HV, K, V, W, HIST = 16, 48, 128, 128, 4, 8
REPS = int(os.environ.get("BENCH_REPS", "25"))
LAYERS = int(os.environ.get("BENCH_LAYERS", "12"))


def make_layer(gen, rows, slots, lens, parity):
    hist = gr.allocate_gdn_defer_history(slots, H, HV, K, V, HIST, dev)
    hist.correction.copy_(torch.randn(hist.correction.shape, generator=gen, device=dev) * 0.2)
    key = torch.randn(hist.key.shape, generator=gen, device=dev)
    hist.key.copy_(key / key.norm(dim=-1, keepdim=True))
    hist.gate.copy_(-torch.rand(hist.gate.shape, generator=gen, device=dev) * 0.3)
    hist.length[:rows] = lens
    hist.parity[:rows] = parity
    hist.round.copy_(torch.randint(0, 2, hist.round.shape, generator=gen, device=dev, dtype=torch.uint8))
    state = (torch.randn(rows + 1, HV, V, K, generator=gen, device=dev) * 0.05).to(torch.bfloat16)
    return hist, state


def bench(rows):
    gen = torch.Generator(device=dev).manual_seed(rows)
    gr.ARC3_ROW_SLOT[0] = None
    gr.ARC3_HIST_LENGTHS.clear()
    slots = rows + 4
    flush = torch.rand(rows, generator=gen, device=dev) < 1 / 3
    lens = torch.where(flush, torch.randint(5, 9, (rows,), generator=gen, device=dev),
                       torch.randint(0, 5, (rows,), generator=gen, device=dev)).to(torch.int32)
    parity = torch.randint(0, 2, (rows,), generator=gen, device=dev, dtype=torch.int32)
    layers = [make_layer(gen, rows, slots, lens, parity) for _ in range(LAYERS)]
    gr.ARC3_ROW_SLOT[0][:rows] = torch.arange(rows, dtype=torch.int32, device=dev)
    rec = gr.allocate_gdn_recoverssm_records(slots, H, HV, K, V, W, dev)
    nt = rows * W
    mixed = torch.randn(nt, 2 * H * K + HV * V, generator=gen, device=dev).to(torch.bfloat16)
    q = mixed[:, : H * K].view(1, nt, H, K)
    k = mixed[:, H * K : 2 * H * K].view(1, nt, H, K)
    v = mixed[:, 2 * H * K :].view(1, nt, HV, V)
    ab = torch.randn(nt, 2 * HV, generator=gen, device=dev).to(torch.bfloat16)
    a, b = ab[:, :HV], ab[:, HV:]
    A_log = torch.randn(HV, generator=gen, device=dev) * 0.5
    dt_bias = (torch.randn(HV, generator=gen, device=dev) * 0.5).to(torch.bfloat16)
    qsl = torch.arange(0, (rows + 1) * W, W, dtype=torch.int32, device=dev)
    sidx = torch.arange(1, rows + 1, dtype=torch.int32, device=dev)
    out = torch.empty(1, nt, HV, V, dtype=torch.bfloat16, device=dev)

    def launch(fn, i):
        hist, state = layers[i]
        fn(q, k, v, a, b, A_log, dt_bias, state, qsl, sidx, rec, out=out, hist=hist)

    def graph(fn, order):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for i in order[:2]:
                launch(fn, i)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for i in order:
                launch(fn, i)
        g.replay()
        torch.cuda.synchronize()
        return g

    res = {}
    for mode, order in (("warm", [0] * LAYERS), ("cold", list(range(LAYERS)))):
        graphs = {"triton": graph(gr.gdn_recoverssm_verify, order), "mma": graph(gdn_mma.verify, order)}
        graphs.update({tag: graph(fn, order) for tag, fn in VARIANTS.items()})
        times = {kname: [] for kname in graphs}
        for _ in range(3):
            for g in graphs.values():
                g.replay()
        for _ in range(REPS):
            for kname, g in graphs.items():
                e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
                e0.record()
                g.replay()
                e1.record()
                e1.synchronize()
                times[kname].append(e0.elapsed_time(e1) * 1000 / len(order))
        res[mode] = {kname: statistics.median(t) for kname, t in times.items()}
        del graphs
    nflush = int(flush.sum())
    st_mb = rows * HV * V * K * 2 / 1e6
    print(f"rows {rows:2d} ({nflush} flushing, lengths {sorted(lens.tolist())}): "
          f"warm triton {res['warm']['triton']:6.1f} us  mma {res['warm']['mma']:6.1f} us  "
          f"({res['warm']['triton'] / res['warm']['mma']:.2f}x) | cold triton {res['cold']['triton']:6.1f} us  "
          f"mma {res['cold']['mma']:6.1f} us  ({res['cold']['triton'] / res['cold']['mma']:.2f}x)  "
          f"saving x36 layers: warm {36 * (res['warm']['triton'] - res['warm']['mma']) / 1000:.2f} ms, "
          f"cold {36 * (res['cold']['triton'] - res['cold']['mma']) / 1000:.2f} ms; "
          f"cold mma {st_mb * (1 + nflush / rows) / res['cold']['mma']:.2f} TB/s state")
    for tag in VARIANTS:
        print(f"    variant {tag:10s}: warm {res['warm'][tag]:6.1f} us  cold {res['cold'][tag]:6.1f} us "
              f"(base mma {res['warm']['mma']:6.1f} / {res['cold']['mma']:6.1f})")
    return res


if __name__ == "__main__":
    for r in [int(x) for x in sys.argv[1:]] or [14, 22, 28]:
        bench(r)
