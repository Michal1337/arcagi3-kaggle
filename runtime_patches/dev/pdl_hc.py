"""pdl_hc.py: PDL (programmatic dependent launch) on the HyperConnection mix chain at decode M = 88 with cold weights:
combine_norm -> down split-K GEMM -> reduce_silu -> up_gate_mix, the shipped kernels vs PDL copies (launched with
launch_pdl; each GEMM L2-prefetches its weight slice before griddepcontrol.wait, then runs the same math; the small
kernels trigger their dependents early). Checks bit-identity and the time per chain."""
import sys

import torch
import triton
import triton.language as tl

import vllm.models.qwen4_exp.nvidia.arc3_sm120_gemm as G
from vllm.models.qwen4_exp.nvidia.ops.hc import _hc_combine_norm

dev = "cuda"
M = int(sys.argv[1]) if len(sys.argv) > 1 else 88
HC, D, LORA, DOWN = 4, 2560, 320, 336
INNER = HC * D
NCOPY = 24
torch.manual_seed(0)


@triton.jit
def _prefetch(ptrs):
    return tl.inline_asm_elementwise("prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;", "=r,l", [ptrs], dtype=tl.int32,
                                     is_pure=False, pack=1)


@triton.jit
def cpg_pdl(inputs, weights, partials, ROWS: tl.constexpr, COLUMNS: tl.constexpr, INNER: tl.constexpr,
            BLOCK_ROWS: tl.constexpr, BLOCK_COLUMNS: tl.constexpr, BLOCK_INNER: tl.constexpr, SPLITS: tl.constexpr,
            PREFETCH: tl.constexpr):
    row_indices = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    column_indices = tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    split_index = tl.program_id(2)
    inner_indices = split_index * BLOCK_INNER + tl.arange(0, BLOCK_INNER)
    NCHUNK: tl.constexpr = (INNER + BLOCK_INNER * SPLITS - 1) // (BLOCK_INNER * SPLITS)
    if PREFETCH:
        # one 128-byte line per (column, chunk): the weight slice this program reads, into L2
        NCP: tl.constexpr = triton.next_power_of_2(NCHUNK)
        LINE: tl.constexpr = 64  # bf16 per 128-byte line
        chunks = tl.arange(0, NCP)
        for part in tl.static_range(0, BLOCK_INNER, LINE):
            pos = split_index * BLOCK_INNER + chunks[:, None] * BLOCK_INNER * SPLITS + part
            col = tl.minimum(column_indices, COLUMNS - 1)
            ok = (chunks[:, None] < NCHUNK) & (pos < INNER)
            _prefetch(weights + col[None, :] * INNER + tl.where(ok, pos, 0))
    tl.extra.cuda.gdc_wait()
    accumulator = tl.full((BLOCK_ROWS, BLOCK_COLUMNS), 0, tl.float32)
    for chunk in range(tl.cdiv(INNER, BLOCK_INNER * SPLITS)):
        positions = inner_indices + chunk * BLOCK_INNER * SPLITS
        input_values = tl.load(inputs + row_indices[:, None] * INNER + positions[None, :],
                               (row_indices[:, None] < ROWS) & (positions[None, :] < INNER), 0)
        weight_values = tl.load(weights + column_indices[None, :] * INNER + positions[:, None],
                                (column_indices[None, :] < COLUMNS) & (positions[:, None] < INNER), 0)
        accumulator = tl.dot(input_values, weight_values, accumulator)
    tl.extra.cuda.gdc_launch_dependents()
    offsets = split_index * ROWS * COLUMNS + row_indices[:, None] * COLUMNS + column_indices[None, :]
    tl.store(partials + offsets, accumulator, (row_indices[:, None] < ROWS) & (column_indices[None, :] < COLUMNS))


@triton.jit
def rs_pdl(partials, output, lora_out, ELEMENTS: tl.constexpr, SPLITS: tl.constexpr, COLUMNS: tl.constexpr,
           LORA: tl.constexpr, HC: tl.constexpr, BLOCK: tl.constexpr):
    tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    accumulator = tl.full((BLOCK,), 0, tl.float32)
    for split_index in range(SPLITS):
        accumulator += tl.load(partials + split_index * ELEMENTS + offsets, offsets < ELEMENTS, 0)
    tl.store(output + offsets, accumulator, offsets < ELEMENTS)
    row = offsets // COLUMNS
    column = offsets % COLUMNS
    x = accumulator.to(output.dtype.element_ty).to(tl.float32) / HC
    y = x * tl.sigmoid(x)
    tl.store(lora_out + row * LORA + column, y, (offsets < ELEMENTS) & (column < LORA))


@triton.jit
def up_pdl(lora, weights, xn, out, ROWS: tl.constexpr, INNER: tl.constexpr, HC_DIM: tl.constexpr, HC: tl.constexpr,
           BLOCK_ROWS: tl.constexpr, BLOCK_COLUMNS: tl.constexpr, BLOCK_INNER: tl.constexpr, OUT_DTYPE: tl.constexpr,
           PREFETCH: tl.constexpr):
    row_indices = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    inner_columns = tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    row_mask = row_indices < ROWS
    column_mask = inner_columns < HC_DIM
    if PREFETCH:
        LINE: tl.constexpr = 64
        NL: tl.constexpr = triton.next_power_of_2((INNER + LINE - 1) // LINE)
        lines = tl.arange(0, NL) * LINE
        col = tl.minimum(inner_columns, HC_DIM - 1)
        for s in tl.static_range(HC):
            _prefetch(weights + (s * HC_DIM + col)[None, :] * INNER + tl.where(lines < INNER, lines, 0)[:, None])
    tl.extra.cuda.gdc_wait()
    a0 = tl.full((BLOCK_ROWS, BLOCK_COLUMNS), 0, tl.float32)
    a1 = tl.full((BLOCK_ROWS, BLOCK_COLUMNS), 0, tl.float32)
    a2 = tl.full((BLOCK_ROWS, BLOCK_COLUMNS), 0, tl.float32)
    a3 = tl.full((BLOCK_ROWS, BLOCK_COLUMNS), 0, tl.float32)
    for chunk in range(tl.cdiv(INNER, BLOCK_INNER)):
        positions = chunk * BLOCK_INNER + tl.arange(0, BLOCK_INNER)
        input_values = tl.load(lora + row_indices[:, None] * INNER + positions[None, :],
                               row_mask[:, None] & (positions[None, :] < INNER), 0)
        weight_mask = column_mask[None, :] & (positions[:, None] < INNER)
        w0 = tl.load(weights + (0 * HC_DIM + inner_columns)[None, :] * INNER + positions[:, None], weight_mask, 0)
        w1 = tl.load(weights + (1 * HC_DIM + inner_columns)[None, :] * INNER + positions[:, None], weight_mask, 0)
        w2 = tl.load(weights + (2 * HC_DIM + inner_columns)[None, :] * INNER + positions[:, None], weight_mask, 0)
        w3 = tl.load(weights + (3 * HC_DIM + inner_columns)[None, :] * INNER + positions[:, None], weight_mask, 0)
        a0 = tl.dot(input_values, w0, a0)
        a1 = tl.dot(input_values, w1, a1)
        a2 = tl.dot(input_values, w2, a2)
        a3 = tl.dot(input_values, w3, a3)
    tl.extra.cuda.gdc_launch_dependents()
    x_mask = row_mask[:, None] & column_mask[None, :]
    x_base = xn + row_indices[:, None] * (HC * HC_DIM) + inner_columns[None, :]
    mix = tl.zeros((BLOCK_ROWS, BLOCK_COLUMNS), tl.float32)
    mix += tl.sigmoid(a0.to(OUT_DTYPE).to(tl.float32)) * tl.load(x_base + 0 * HC_DIM, x_mask, 0.0).to(tl.float32)
    mix += tl.sigmoid(a1.to(OUT_DTYPE).to(tl.float32)) * tl.load(x_base + 1 * HC_DIM, x_mask, 0.0).to(tl.float32)
    mix += tl.sigmoid(a2.to(OUT_DTYPE).to(tl.float32)) * tl.load(x_base + 2 * HC_DIM, x_mask, 0.0).to(tl.float32)
    mix += tl.sigmoid(a3.to(OUT_DTYPE).to(tl.float32)) * tl.load(x_base + 3 * HC_DIM, x_mask, 0.0).to(tl.float32)
    mix /= HC
    tl.store(out + row_indices[:, None] * HC_DIM + inner_columns[None, :], mix, x_mask)


res = torch.randn(M, INNER, device=dev, dtype=torch.bfloat16)
blk = torch.randn(M, D, device=dev, dtype=torch.bfloat16)
inj = torch.randn(M, HC, device=dev, dtype=torch.bfloat16)
nw = torch.randn(D, device=dev, dtype=torch.bfloat16) * 0.1
wd = [torch.randn(DOWN, INNER, device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(NCOPY)]
wu = [torch.randn(INNER, LORA, device=dev, dtype=torch.bfloat16) * 0.02 for _ in range(NCOPY)]
bc, bi, sp, br = G.PROJECTIONS_LARGE[(DOWN, INNER)] if M > 64 else (32, 64, 16, 64)


def chain(i, mode):
    """mode 0: shipped kernels; 1: PDL launches without prefetch; 2: PDL + L2 weight prefetch."""
    _, xn = _hc_combine_norm(res, blk, inj, nw, 1e-6, HC)
    partials = torch.empty((sp, M, DOWN), device=dev, dtype=torch.float32)
    grid = (triton.cdiv(M, br), triton.cdiv(DOWN, bc), sp)
    if mode == 0:
        G.compute_partial_gemm[grid](xn, wd[i], partials, M, DOWN, INNER, br, bc, bi, sp, num_warps=4)
    else:
        cpg_pdl[grid](xn, wd[i], partials, M, DOWN, INNER, br, bc, bi, sp, mode == 2, num_warps=4, launch_pdl=True)
    down_out = torch.empty((M, DOWN), device=dev, dtype=torch.bfloat16)
    lora = torch.empty((M, LORA), device=dev, dtype=torch.bfloat16)
    rgrid = (triton.cdiv(M * DOWN, 256),)
    if mode == 0:
        G.hc_reduce_silu[rgrid](partials, down_out, lora, M * DOWN, sp, DOWN, LORA, HC, 256)
    else:
        rs_pdl[rgrid](partials, down_out, lora, M * DOWN, sp, DOWN, LORA, HC, 256, launch_pdl=True)
    out = torch.empty((M, D), device=dev, dtype=torch.bfloat16)
    ugrid = (triton.cdiv(M, 64), triton.cdiv(D, 16))
    if mode == 0:
        G.hc_up_gate_mix[ugrid](lora, wu[i], xn, out, M, LORA, D, HC, 64, 16, 64, tl.bfloat16, num_warps=4)
    else:
        up_pdl[ugrid](lora, wu[i], xn, out, M, LORA, D, HC, 64, 16, 64, tl.bfloat16, mode == 2, num_warps=4,
                      launch_pdl=True)
    return out, down_out


def gt(mode, it=30):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for i in range(2):
            chain(i, mode)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(NCOPY):
            chain(i, mode)
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(it):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / (it * NCOPY)


ref = chain(3, 0)
for mode in (1, 2):
    o = chain(3, mode)
    print(f"mode {mode} identical: {torch.equal(o[0], ref[0]) and torch.equal(o[1], ref[1])}")
for rep in range(2):
    print(f"M {M}: per chain (combine_norm + down + reduce_silu + up_gate_mix): shipped {gt(0):.2f} us, "
          f"PDL {gt(1):.2f} us, PDL + L2 prefetch {gt(2):.2f} us")
