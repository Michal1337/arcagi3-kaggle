"""Programmatic Dependent Launch (PDL) for the overlay's small BF16 split-K GEMMs, prototype.

A decode step runs ~613 of these tiny GEMMs (models/qwen4_exp/nvidia/arc3_sm120_gemm.py) at ~38% of
DRAM bandwidth: each kernel pays launch + ramp latency in turn. With PDL a kernel lets the next one
launch early (gdc_launch_dependents) and the next one waits (gdc_wait) only before it reads data
the previous kernel may have written. The weights never depend on the previous kernel, so the
"prefetch" variant first pulls its weight lines into L2, then waits.

The chain: the overlay's per-layer projections (its PROJECTIONS table, one decoder layer's worth)
for 48 layers with separate weights (cold L2), M = 56 rows, in one CUDA graph:
    rt_env.sh python3.12 -s scripts/bench_pdl_chain.py [--layers 48]
Prints us per decode step for: the overlay kernels as they are; PDL; PDL + L2 weight prefetch;
and checks the outputs are bit-identical to the overlay's.

Result (2026-10-04, GPU 3, 48 layers, 432 GEMMs, 2.07 GB): overlay 2720 us per step; PDL releasing
the next kernel at the start 3167 us (+16%: the waiting dependents take SM slots from the current
grid's later waves); releasing after the main loop 2765 us (+2%); plus an L2 prefetch of the weight
lines 3996 us. Bit-identical in every case. The ~3.6 us a GEMM pays over its weight read is in-kernel
latency (first DRAM round trips, the last partial wave), not launch gaps, which CUDA graphs already
keep small - PDL does not recover it; fewer, merged kernels are the lever.
"""

from __future__ import annotations

import argparse

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from vllm.models.qwen4_exp.nvidia.arc3_sm120_gemm import PROJECTIONS, run_gemm

ROWS = 56


@triton.jit
def _prefetch_l2(ptrs, mask):
    tl.inline_asm_elementwise(
        "prefetch.global.L2 [$1]; mov.u32 $0, 0;",
        "=r,l",
        [ptrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def partial_gemm_pdl(
    inputs, weights, partials,
    ROWS: tl.constexpr, COLUMNS: tl.constexpr, INNER: tl.constexpr,
    BLOCK_ROWS: tl.constexpr, BLOCK_COLUMNS: tl.constexpr, BLOCK_INNER: tl.constexpr,
    SPLITS: tl.constexpr, PREFETCH: tl.constexpr, CHUNKS_P2: tl.constexpr, EARLY: tl.constexpr,
):
    row_indices = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    column_indices = tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    split_index = tl.program_id(2)
    inner_indices = split_index * BLOCK_INNER + tl.arange(0, BLOCK_INNER)
    if PREFETCH:
        # one 128-byte line per (column, chunk): BLOCK_INNER bf16 = 128 B when BLOCK_INNER = 64
        chunk = tl.arange(0, CHUNKS_P2)
        starts = split_index * BLOCK_INNER + chunk * BLOCK_INNER * SPLITS
        for sub in tl.static_range(0, BLOCK_INNER, 64):
            addr = weights + column_indices[:, None] * INNER + (starts[None, :] + sub)
            ok = (column_indices[:, None] < COLUMNS) & (starts[None, :] + sub < INNER)
            _prefetch_l2(tl.where(ok, addr, weights), ok)
    if EARLY:
        gdc_launch_dependents()
    gdc_wait()
    accumulator = tl.full((BLOCK_ROWS, BLOCK_COLUMNS), 0, tl.float32)
    for chunk_i in range(tl.cdiv(INNER, BLOCK_INNER * SPLITS)):
        positions = inner_indices + chunk_i * BLOCK_INNER * SPLITS
        input_values = tl.load(
            inputs + row_indices[:, None] * INNER + positions[None, :],
            (row_indices[:, None] < ROWS) & (positions[None, :] < INNER), 0)
        weight_values = tl.load(
            weights + column_indices[None, :] * INNER + positions[:, None],
            (column_indices[None, :] < COLUMNS) & (positions[:, None] < INNER), 0)
        accumulator = tl.dot(input_values, weight_values, accumulator)
    if not EARLY:
        gdc_launch_dependents()
    offsets = split_index * ROWS * COLUMNS + row_indices[:, None] * COLUMNS + column_indices[None, :]
    tl.store(partials + offsets, accumulator,
             (row_indices[:, None] < ROWS) & (column_indices[None, :] < COLUMNS))


@triton.jit
def reduce_pdl(partials, output, ELEMENTS: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    gdc_launch_dependents()
    gdc_wait()
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    accumulator = tl.full((BLOCK,), 0, tl.float32)
    for split_index in range(SPLITS):
        accumulator += tl.load(partials + split_index * ELEMENTS + offsets, offsets < ELEMENTS, 0)
    tl.store(output + offsets, accumulator, offsets < ELEMENTS)


def run_gemm_pdl(x, w, plan, prefetch, early):
    rows, inner = x.shape
    columns = w.shape[0]
    bc, bk, splits, br = plan
    out = torch.empty((rows, columns), device=x.device, dtype=x.dtype)
    partials = out if splits == 1 else torch.empty((splits, rows, columns), device=x.device, dtype=torch.float32)
    chunks = triton.cdiv(inner, bk * splits)
    partial_gemm_pdl[(triton.cdiv(rows, br), triton.cdiv(columns, bc), splits)](
        x, w, partials, rows, columns, inner, br, bc, bk, splits, prefetch,
        triton.next_power_of_2(chunks), early, num_warps=4, launch_pdl=True)
    if splits > 1:
        reduce_pdl[(triton.cdiv(rows * columns, 256),)](partials, out, rows * columns, splits, 256,
                                                       launch_pdl=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--layers", type=int, default=48)
    p.add_argument("--iters", type=int, default=30)
    a = p.parse_args()
    torch.manual_seed(0)
    specs = list(PROJECTIONS.items())
    layers = []
    for _ in range(a.layers):
        layer = []
        for name, (shape, plan) in specs:
            w = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.02
            x = torch.randn(ROWS, shape[1], device="cuda", dtype=torch.bfloat16)
            layer.append((name, x, w, plan))
        layers.append(layer)
    mb = sum(w.numel() * 2 for layer in layers for _, _, w, _ in layer) / 1e6
    n_calls = sum(len(layer) for layer in layers)

    def chain(kind):
        outs = []
        for layer in layers:
            for _, x, w, plan in layer:
                if kind == "overlay":
                    outs.append(run_gemm(x, w, plan))
                else:
                    outs.append(run_gemm_pdl(x, w, plan, "prefetch" in kind, "early" in kind))
        return outs

    ref = chain("overlay")
    torch.cuda.synchronize()
    results = {}
    for kind in ("overlay", "pdl-early", "pdl-late", "pdl-late+prefetch"):
        got = chain(kind)
        torch.cuda.synchronize()
        same = all(torch.equal(g, r) for g, r in zip(got, ref))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            chain(kind)
        for _ in range(3):
            graph.replay()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        s.record()
        for _ in range(a.iters):
            graph.replay()
        e.record()
        torch.cuda.synchronize()
        us = s.elapsed_time(e) * 1000 / a.iters
        results[kind] = us
        print(f"{kind:14s} {us:8.1f} us per step ({n_calls} GEMMs, {mb:.0f} MB) -> {mb / us:.2f} TB/s"
              f" | bit-identical to overlay: {same}", flush=True)
    print("saving per step vs overlay: " + ", ".join(
        f"{k} {results['overlay'] - v:.1f} us" for k, v in results.items() if k != "overlay"))


if __name__ == "__main__":
    main()
