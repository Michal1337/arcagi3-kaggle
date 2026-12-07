

# arcagi3 runtime_patches qsa-kv-int: the QSA main K/V cache as group-quantized integers. Per KV head and token
# one slot [K part | V part]; a part of BITS 4..7 holds a nibble plane (128 bytes, elements 2b / 2b + 1 in the
# low / high nibble of byte b), BITS - 4 bit planes (32 bytes each; bits 2j / 2j + 1 of byte i are the next bit
# of elements 2b / 2b + 1, b = i + 32 j) and 16 E4M3 group scales (value = (code - 2^(BITS-1)) * scale, codes
# symmetric around the middle); BITS 8 is the FP8 cache's 256 E4M3 bytes. The reader decodes the even and the
# odd elements as two [N, 128] halves (q split the same way), which needs no reshapes: the bit planes and the
# scales are loaded straight into that layout (repeated bytes come from L1). V can be stored Hadamard-rotated (V_ROT; the error spreads evenly over the 256 dims: -9% attention
# error at 5 bits on real QSA K/V), the attention output is rotated back in the split-K merge (the rotation is
# linear and orthonormal, so the softmax weights are unchanged).
def intkv_part_bytes(bits: int) -> int:
    return 256 if bits == 8 else 128 + (bits - 4) * 32 + 16


@triton.jit
def _arc3_fwht256(x):
    # unnormalized Walsh-Hadamard transform (Sylvester order) of a [256] fp32 vector: 8 butterfly stages, each
    # transforms the top index bit and rotates it to the bottom, so the 8th restores the order
    for _ in tl.static_range(8):
        a, b = tl.split(tl.permute(tl.reshape(x, (2, 128)), (1, 0)))
        x = tl.reshape(tl.join(a + b, a - b), (256,))
    return x


@triton.jit
def _arc3_intkv_store_part(ptr, x, BITS: tl.constexpr):
    if BITS == 8:
        x = tl.minimum(tl.maximum(x, -448.0), 448.0)
        tl.store(ptr + tl.arange(0, 256), tl.cast(x.to(tl.float8e4nv), tl.uint8, bitcast=True))
    else:
        QMAX: tl.constexpr = (1 << (BITS - 1)) - 1
        xg = tl.reshape(x, (16, 16))
        amax = tl.max(tl.abs(xg), axis=1)
        s = tl.minimum(amax / QMAX, 448.0).to(tl.float8e4nv).to(tl.float32)
        r = xg / tl.where(s > 0, s, 1.0)[:, None]
        mag = tl.minimum((tl.abs(r) + 0.5).to(tl.int32), QMAX)
        u = tl.reshape(tl.where(r < 0, -mag, mag) + (QMAX + 1), (256,))
        lo, hi = tl.split(tl.reshape(u, (128, 2)))  # elements 2b, 2b + 1
        tl.store(ptr + tl.arange(0, 128), ((lo & 15) | ((hi & 15) << 4)).to(tl.uint8))
        shift = (2 * tl.arange(0, 4))[:, None]
        for p in tl.static_range(BITS - 4):
            lo_bit = tl.reshape((lo >> (4 + p)) & 1, (4, 32))  # [j, i], b = i + 32 j
            hi_bit = tl.reshape((hi >> (4 + p)) & 1, (4, 32))
            byte = tl.sum((lo_bit << shift) | (hi_bit << (shift + 1)), axis=0)
            tl.store(ptr + (128 + 32 * p) + tl.arange(0, 32), byte.to(tl.uint8))
        tl.store(
            ptr + (128 + 32 * (BITS - 4)) + tl.arange(0, 16),
            tl.cast(s.to(tl.float8e4nv), tl.uint8, bitcast=True),
        )


@triton.jit
def _arc3_intkv_write_kernel(
    k_ptr, v_ptr, slot_ptr, cache_ptr, inv_k_scale, inv_v_scale,
    stride_k_tok, stride_k_head, stride_v_tok, stride_v_head, c_blk, c_head, c_tok,
    PAGE: tl.constexpr, K_BITS: tl.constexpr, V_BITS: tl.constexpr, V_PART: tl.constexpr,
    V_ROT: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    slot = tl.load(slot_ptr + t).to(tl.int64)
    if slot < 0:
        return
    base = cache_ptr + (slot // PAGE) * c_blk + h * c_head + (slot % PAGE) * c_tok
    dims = tl.arange(0, 256)
    k = tl.load(k_ptr + t * stride_k_tok + h * stride_k_head + dims).to(tl.float32) * inv_k_scale
    _arc3_intkv_store_part(base, k, K_BITS)
    v = tl.load(v_ptr + t * stride_v_tok + h * stride_v_head + dims).to(tl.float32) * inv_v_scale
    if V_ROT:
        v = _arc3_fwht256(v) * 0.0625
    _arc3_intkv_store_part(base + V_PART, v, V_BITS)


def qsa_write_cache_int(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_scale: float,
    v_scale: float,
    k_bits: int,
    v_bits: int,
    v_rot: bool,
) -> None:
    """The qsa-kv-int cache writer: key / value [T, kv_heads, 256] into the uint8 slots of
    cache [blocks, kv_heads, page, slot bytes] (any strides), slot = page * page_size + offset,
    negative slots skipped."""
    num_tokens = key.shape[0]
    if num_tokens == 0:
        return
    _arc3_intkv_write_kernel[(num_tokens, key.shape[1])](
        key, value, slot_mapping, cache, 1.0 / float(k_scale), 1.0 / float(v_scale),
        key.stride(0), key.stride(1), value.stride(0), value.stride(1),
        cache.stride(0), cache.stride(1), cache.stride(2),
        PAGE=cache.shape[2], K_BITS=k_bits, V_BITS=v_bits, V_PART=intkv_part_bytes(k_bits),
        V_ROT=v_rot, num_warps=2,
    )


@triton.jit
def _arc3_intkv_tile(
    cache_ptr, page, offset, kv_head, c_blk, c_head, c_tok, valid,
    PART: tl.constexpr, BITS: tl.constexpr, BLOCK_N: tl.constexpr, COMPACT: tl.constexpr = 0,
    F16DQ: tl.constexpr = 0,
):
    # -> (elements 2b, elements 2b + 1), each [BLOCK_N, 128] fp16 (exact: the dot operands)
    base = cache_ptr + page[:, None] * c_blk + kv_head * c_head + offset[:, None] * c_tok + PART
    b = tl.arange(0, 128)[None, :]
    m = valid[:, None]
    if BITS == 8:
        even = tl.load(base + 2 * b, mask=m, other=0)
        odd = tl.load(base + 2 * b + 1, mask=m, other=0)
        return (
            tl.cast(even, tl.float8e4nv, bitcast=True).to(tl.float16),
            tl.cast(odd, tl.float8e4nv, bitcast=True).to(tl.float16),
        )
    packed = tl.load(base + b, mask=m, other=0).to(tl.int32)
    lo = packed & 15
    hi = packed >> 4
    for p in tl.static_range(BITS - 4):
        if COMPACT:
            plane = tl.load(base + (128 + 32 * p) + tl.arange(0, 32)[None, :], mask=m, other=0).to(tl.int32)
            plane = tl.reshape(tl.broadcast_to(plane[:, None, :], (BLOCK_N, 4, 32)), (BLOCK_N, 128))
        else:
            plane = tl.load(base + (128 + 32 * p) + b % 32, mask=m, other=0).to(tl.int32)
        shift = 2 * (b // 32)
        lo = lo | (((plane >> shift) & 1) << (4 + p))
        hi = hi | (((plane >> (shift + 1)) & 1) << (4 + p))
    if COMPACT:
        sc = tl.load(base + (128 + 32 * (BITS - 4)) + tl.arange(0, 16)[None, :], mask=m, other=0)
        sc = tl.cast(sc, tl.float8e4nv, bitcast=True).to(tl.float32)
        sc = tl.reshape(tl.broadcast_to(sc[:, :, None], (BLOCK_N, 16, 8)), (BLOCK_N, 128))
    else:
        sc = tl.load(base + (128 + 32 * (BITS - 4)) + b // 8, mask=m, other=0)
        sc = tl.cast(sc, tl.float8e4nv, bitcast=True).to(tl.float32)
    if F16DQ:
        # in FP16 (packed half2 math, half the registers): the FP16 with the bits of 1024 + code, minus 1024 + bias,
        # times the scale - every step exact (a <= 6-bit code x a 4-bit-mantissa E4M3 scale fits FP16's 11 bits)
        BIAS16: tl.constexpr = 1024.0 + (1 << (BITS - 1))
        sc16 = sc.to(tl.float16)
        lo_v = ((lo | 0x6400).to(tl.int16).to(tl.float16, bitcast=True) - BIAS16) * sc16
        hi_v = ((hi | 0x6400).to(tl.int16).to(tl.float16, bitcast=True) - BIAS16) * sc16
        return lo_v, hi_v
    # exact integer -> float without a conversion: the fp32 with the bits of 2^23 + code, minus 2^23 + bias
    BIAS: tl.constexpr = 8388608.0 + (1 << (BITS - 1))
    lo_v = (((lo | 0x4B000000).to(tl.float32, bitcast=True) - BIAS) * sc).to(tl.float16)
    hi_v = (((hi | 0x4B000000).to(tl.float32, bitcast=True) - BIAS) * sc).to(tl.float16)
    return lo_v, hi_v


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _arc3_qsa_int_splitk_kernel(
    q_ptr, cache_ptr, indices_ptr, block_table_ptr, token_to_req_ptr,
    partial_output_ptr, partial_lse_ptr, softmax_scale, output_scale,
    stride_q_row, stride_q_head, c_blk, c_head, c_tok,
    stride_indices_row, stride_table_req, num_rows, num_cache_blocks, num_requests,
    TOPK: tl.constexpr, PAGE_SIZE: tl.constexpr, PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr, NUM_QUERY_HEADS: tl.constexpr, NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    K_BITS: tl.constexpr, V_BITS: tl.constexpr, V_PART: tl.constexpr, COMPACT: tl.constexpr,
    F16DQ: tl.constexpr = 0,
) -> None:
    HEAD_DIM: tl.constexpr = 256
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)
    head_offsets = tl.arange(0, BLOCK_M)
    even_dims = 2 * tl.arange(0, HEAD_DIM // 2)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    head_mask = head_offsets[:, None] < GROUP_SIZE
    q_rows = q_ptr + row * stride_q_row + (first_head + head_offsets[:, None]) * stride_q_head
    # FP16 operands for the score dot: the dequantized INT codes x E4M3 scales are exact in FP16 (11 bits), not BF16
    q_even = tl.load(q_rows + even_dims[None, :], mask=head_mask, other=0.0).to(tl.float16)
    q_odd = tl.load(q_rows + even_dims[None, :] + 1, mask=head_mask, other=0.0).to(tl.float16)
    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_even = tl.zeros((BLOCK_M, HEAD_DIM // 2), dtype=tl.float32)
    acc_odd = tl.zeros((BLOCK_M, HEAD_DIM // 2), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634
    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))
    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        logical_token = tl.load(
            indices_ptr + row * stride_indices_row + columns, mask=columns < TOPK, other=-1
        )
        safe_token = tl.maximum(logical_token, 0)
        logical_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid = (
            (request >= 0) & (request < num_requests) & (logical_token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr + safe_request * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=valid, other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        k_even, k_odd = _arc3_intkv_tile(
            cache_ptr, safe_page, page_offset, kv_head, c_blk, c_head, c_tok, valid,
            0, K_BITS, BLOCK_N, COMPACT, F16DQ,
        )
        scores = tl.dot(q_even, tl.trans(k_even.to(tl.float16)))
        scores = tl.dot(q_odd, tl.trans(k_odd.to(tl.float16)), acc=scores) * score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)
        v_even, v_odd = _arc3_intkv_tile(
            cache_ptr, safe_page, page_offset, kv_head, c_blk, c_head, c_tok, valid,
            V_PART, V_BITS, BLOCK_N, COMPACT, F16DQ,
        )
        p16 = probabilities.to(tl.float16)
        acc_even = tl.dot(p16, v_even.to(tl.float16), acc=acc_even * alpha[:, None])
        acc_odd = tl.dot(p16, v_odd.to(tl.float16), acc=acc_odd * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max
    has_values = normalizer > 0
    factor = tl.where(has_values, output_scale / tl.maximum(normalizer, 1.0e-20), 0.0)[:, None]
    lse = tl.where(
        has_values, max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf")
    )
    partial_row = (split_id * num_rows + row).to(tl.int64)
    out_rows = (
        partial_output_ptr
        + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None]) * HEAD_DIM
    )
    tl.store(out_rows + even_dims[None, :], acc_even * factor, mask=head_mask)
    tl.store(out_rows + even_dims[None, :] + 1, acc_odd * factor, mask=head_mask)
    tl.store(
        partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
        lse, mask=head_offsets < GROUP_SIZE,
    )


@triton.jit(do_not_specialize=["num_rows"])
def _arc3_qsa_merge_rot_kernel(
    partial_output_ptr, partial_lse_ptr, output_ptr, output_gate_ptr,
    stride_output_row, stride_output_head, stride_output_gate_row, stride_output_gate_head,
    num_rows, NUM_QUERY_HEADS: tl.constexpr, NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr, V_ROT: tl.constexpr,
) -> None:
    # _qsa_merge_splitk_kernel + the inverse V rotation before the BF16 rounding and the gate
    HEAD_DIM: tl.constexpr = 256
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    lse = tl.load(
        partial_lse_ptr + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,
        mask=split_mask, other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    split_rows = split_offsets.to(tl.int64) * num_rows + row
    partial_output = tl.load(
        partial_output_ptr + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None], other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    if V_ROT:
        merged = _arc3_fwht256(merged) * 0.0625
    merged = merged.to(output_ptr.dtype.element_ty)
    output_gate = tl.load(
        output_gate_ptr + row * stride_output_gate_row + head * stride_output_gate_head + dim_offsets
    ).to(tl.float32)
    merged = merged.to(tl.float32) * tl.sigmoid(output_gate)
    tl.store(output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets, merged)


def qsa_sparse_paged_attention_int(
    q: torch.Tensor,
    cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor,
    k_scale: float,
    v_scale: float,
    k_bits: int,
    v_bits: int,
    v_rot: bool,
    *,
    output_gate: torch.Tensor,
) -> torch.Tensor:
    """qsa_sparse_paged_attention over a qsa-kv-int cache [blocks, kv_heads, page, slot bytes]
    (uint8, any strides). Always split-K + the merge (which rotates V back)."""
    if not q.shape[0]:
        return out
    rows, num_heads, head_dim = q.shape
    assert head_dim == 256
    kv_heads = cache.shape[1]
    group_size = num_heads // kv_heads
    selection_width = logical_indices.shape[1] - 1
    # (block_n, warps, splits, stages, compact) measured on the RTX PRO 6000 Max-Q (2048 selected tokens): decode
    # verify rows of <= 16 sequences 68 us at 56 rows (fp8 50-53), 18-24 sequences 100 / 101 / 130 us at 72 / 80 /
    # 96 rows (fp8 65 / 66 / 102), 28 sequences 140-145 us at 112 rows (fp8 121), a 2048-row prefill chunk 2.1-2.4 ms
    # (fp8 1.4-1.6); the software pipeline only pays off at 112 rows
    base_programs = rows * kv_heads
    if not use_prefill_config and base_programs <= 128:
        block_n, warps, num_splits, stages, compact = 32, 4, 8, 1, 0
    elif not use_prefill_config and base_programs <= 192:
        block_n, warps, num_splits, stages, compact = 64, 4, 8, 1, 0
    elif not use_prefill_config and base_programs <= 512:
        block_n, warps, num_splits, stages, compact = 32, 2, 4, 2, 1
    else:
        splits = 1 if base_programs >= 1024 else 2 if base_programs >= 256 else 4
        block_n, warps, num_splits, stages, compact = 32, 4, splits, 1, 0
    import os

    if os.environ.get("ARC3_INTKV_CFG"):  # (tuning) block_n,warps,splits,stages,compact
        block_n, warps, num_splits, stages, compact = map(int, os.environ["ARC3_INTKV_CFG"].split(","))
    num_tiles = triton.cdiv(selection_width, block_n)
    num_splits = min(num_splits, num_tiles)
    partial_output = torch.empty(
        (num_splits, rows, num_heads, head_dim), dtype=torch.float32, device=q.device
    )
    partial_lse = torch.empty((num_splits, rows, num_heads), dtype=torch.float32, device=q.device)
    _arc3_qsa_int_splitk_kernel[(rows, kv_heads, num_splits)](
        q, cache, logical_indices, block_table, token_to_req, partial_output, partial_lse,
        (head_dim**-0.5) * float(k_scale), float(v_scale), q.stride(0), q.stride(1),
        cache.stride(0), cache.stride(1), cache.stride(2),
        logical_indices.stride(0), block_table.stride(0), rows, cache.shape[0],
        block_table.shape[0],
        TOPK=selection_width, PAGE_SIZE=cache.shape[2], PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size, NUM_QUERY_HEADS=num_heads, NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles, BLOCK_M=triton.next_power_of_2(group_size), BLOCK_N=block_n,
        K_BITS=k_bits, V_BITS=v_bits, V_PART=intkv_part_bytes(k_bits), COMPACT=compact,
        F16DQ=int(os.environ.get("ARC3_INTKV_F16", "1")),  # (A/B) 0 = FP32 dequant (bit-identical, 5-11% slower)
        num_warps=warps, num_stages=stages,
    )
    gate = output_gate.view_as(q)
    _arc3_qsa_merge_rot_kernel[(rows, num_heads)](
        partial_output, partial_lse, out, gate, out.stride(0), out.stride(1),
        gate.stride(0), gate.stride(1), rows, NUM_QUERY_HEADS=num_heads,
        NUM_SPLITS=num_splits, BLOCK_SPLITS=triton.next_power_of_2(num_splits), V_ROT=v_rot,
        num_warps=2, num_stages=1,
    )
    return out
