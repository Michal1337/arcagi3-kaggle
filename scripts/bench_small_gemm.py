"""The small BF16 projections of a decode step, alone: cuBLAS (F.linear, what unpatched layers run)
against the overlay's Triton split-K GEMM (models/qwen4_exp/nvidia/arc3_sm120_gemm.py) over a grid of
plans (column tile, K tile, split count, row tile), each timed under CUDA graph replay.

    rt_env.sh python3.12 -s scripts/bench_small_gemm.py [--set drafter|main|all]

drafter: the MTP head's BF16 layers at M = 14 (one row per sequence, three draft steps a decode
step); main: the target model's BF16 projections at M = 56 with the overlay's own plan. Prints, per
shape, cuBLAS, the overlay plan (main), the best plan found, and the weight bandwidth of each.
"""

from __future__ import annotations

import argparse
import itertools

import torch
import torch.nn.functional as F

from vllm.models.qwen4_exp.nvidia.arc3_sm120_gemm import PROJECTIONS, run_gemm

DRAFTER = {  # name: (out, in); BF16 in the checkpoint (ignored by its quantization config)
    "self_attn.qkv_proj": (13312, 2560),
    "self_attn.o_proj": (2560, 6144),
    "fc_embedding": (2560, 2560),
    "fc_hidden": (2560, 2560),
    "hyper_connection.input_mix_weight_down": (336, 10240),
    "hyper_connection.input_mix_weight_up": (10240, 320),
    "mlp.shared_expert.gate_up_proj": (1280, 2560),
    "mlp.shared_expert.down_proj": (2560, 640),
    "mlp.gate": (512, 2560),
    "self_attn.indexer.index_qk_proj": (640, 2560),
}
PEAK_TBPS = 1.79
COLD_MB = 512


def time_us(fn, calls: int, iters=50) -> float:
    """Mean time of one call; fn runs `calls` calls (one per weight copy) inside one CUDA graph."""
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    for _ in range(5):
        graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / (iters * calls)


def plans(rows: int):
    row_tiles = [16] if rows <= 16 else [32]
    for bc, bk, splits, br in itertools.product((32, 64, 128), (64, 128), (1, 2, 4, 8, 16), row_tiles):
        yield (bc, bk, splits, br)


def bench(name, shape, rows, overlay_plan=None):
    out, inner = shape
    x = torch.randn(rows, inner, device="cuda", dtype=torch.bfloat16)
    mb = out * inner * 2 / 1e6
    # enough weight copies to overflow L2 (~128 MB here): every call reads its weight from DRAM,
    # as in the server, where ~25 GB of other weights pass between two uses of one
    copies = max(4, -(-COLD_MB // max(1, int(mb))))
    ws = [torch.randn(out, inner, device="cuda", dtype=torch.bfloat16) * 0.02 for _ in range(copies)]
    ref = F.linear(x, ws[0])
    tbps = lambda us: mb / us  # MB / us = TB/s

    def all_calls(f):
        def run():
            for w in ws:
                f(w)
        return run

    cublas = time_us(all_calls(lambda w: F.linear(x, w)), copies)
    best = (float("inf"), None)
    for plan in plans(rows):
        if plan[1] * plan[2] > max(inner, plan[1]) * 2:  # more splits than K chunks
            continue
        try:
            got = run_gemm(x, ws[0], plan)
            if not torch.allclose(got.float(), ref.float(), rtol=2e-2, atol=2e-2):
                continue
            us = time_us(all_calls(lambda w, p=plan: run_gemm(x, w, p)), copies)
        except Exception:  # noqa: BLE001 - plans a shape cannot compile
            continue
        best = min(best, (us, plan))
    line = f"{name:42s} M={rows:3d} {mb:6.1f} MB | cuBLAS {cublas:6.1f} us {tbps(cublas):4.2f} TB/s"
    if overlay_plan is not None:
        ov = time_us(all_calls(lambda w: run_gemm(x, w, overlay_plan)), copies)
        line += f" | overlay {overlay_plan} {ov:6.1f} us {tbps(ov):4.2f}"
    line += f" | best {best[1]} {best[0]:6.1f} us {tbps(best[0]):4.2f} TB/s"
    print(line, flush=True)
    del ws
    torch.cuda.empty_cache()
    return cublas, best[0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="all", choices=("drafter", "main", "all"))
    a = p.parse_args()
    if a.set in ("drafter", "all"):
        tot_c = tot_b = 0.0
        for name, shape in DRAFTER.items():
            c, b = bench("mtp." + name, shape, 14)
            n = 3 if name.startswith("hyper_connection") else 1  # mixer + attn + mlp
            tot_c += c * n * 3
            tot_b += min(c, b) * n * 3
        print(f"drafter, 3 draft steps a decode step: cuBLAS {tot_c:.0f} us -> best {tot_b:.0f} us")
    if a.set in ("main", "all"):
        for name, (shape, plan) in PROJECTIONS.items():
            bench(name, shape, 56, plan)


if __name__ == "__main__":
    main()
