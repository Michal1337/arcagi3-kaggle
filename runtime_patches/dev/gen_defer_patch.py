"""gen_defer_patch.py APPLY_PY: the gdn-deferred-commit runtime patch (on the ARC3 RecoverSSM GDN path).

RecoverSSM verifies the MTP window from the running state without writing it and, after sampling, every step reads
the running state again, replays the accepted tokens and writes it back (36 layers x 1.5 MB per request: ~1.8 ms per
decode cycle at 21 requests, on top of the verify's read). With VLLM_ARC3_GDN_DEFER=N (history length, e.g. 8) the
accepted tokens' records (correction, normalized key, gate) stay in a per-request history instead; the next verify
replays them onto the state it loads anyway, with the commit's arithmetic and a BF16 (state dtype) rounding after
each step's last token - the state it starts the window from is bit for bit the one the per-step commits would have
written. The verify writes the replayed state back only when the history would overflow (about every 3 steps at
N = 8). After sampling, only the requests that cross a mamba block boundary in align mode (prefix-caching checkpoints,
once per block) replay their history into the checkpoint and the running block (as the stock commit); a small kernel
updates the history lengths. Same as TensorRT-LLM's GDN cached replay in effect (deferred commit), exact here.
The key history is per key head, shared by its 3 value heads (other programs of the verify launch), so it has two
buffers: a flushing verify writes this step's keys to the other one (2026-10-28 fix: writing over the shared buffer
raced with sibling programs that had not read it yet - with more programs than are resident, e.g. batch row 7's
value heads 40/41 replayed this step's keys as history, dev/test_defer_race.py).
Memory: per GDN layer and request slot N x (48 x 128 + 2 x 16 x 128 + 48) FP32 (~320 MB at N = 8, 28 slots, 36 layers).
"""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_gen/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
OPS = "vllm/model_executor/layers/mamba/ops/arc3_gdn_recoverssm.py"
LAYER = "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
RUNNER = "vllm/v1/worker/gpu/model_runner.py"
MH = "vllm/v1/worker/gpu/model_states/mamba_hybrid.py"

NEW_CODE = r'''
# ---------------------------------------------------------------------------------------------------------------
# arcagi3 runtime_patches gdn-deferred-commit: per-request histories of accepted, not yet committed tokens


@dataclass
class GDNDeferHistory:
    """One layer's deferred-commit history, indexed by request slot.

    ``correction`` [slots, HV, N, V], ``key`` [slots, 2, H, N, K], ``gate`` [slots, HV, N] (FP32, the verify's
    record layout with N history entries), ``length`` [slots] int32 (entries not yet in the running state block),
    ``round`` [slots, N] uint8 (1 after a step's last token: the per-step commit rounded the state to its dtype
    there), ``parity`` [slots] int32 (the key buffer in use: a key head's value heads share its keys, and a flushing
    verify writes this step's keys to the other buffer, never over keys a sibling program has not read yet).
    """

    correction: torch.Tensor
    key: torch.Tensor
    gate: torch.Tensor
    length: torch.Tensor
    round: torch.Tensor
    parity: torch.Tensor

    @property
    def size(self) -> int:

        return self.correction.shape[2]

    @property
    def num_bytes(self) -> int:

        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (self.correction, self.key, self.gate, self.length, self.round, self.parity)
        )


def allocate_gdn_defer_history(
    num_slots: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    size: int,
    device: torch.device | str | int,
) -> GDNDeferHistory:
    """Allocate one layer's history (and, once, the row -> request slot map)."""
    if ARC3_ROW_SLOT[0] is None:
        ARC3_ROW_SLOT[0] = torch.zeros(num_slots + 64, dtype=torch.int32, device=device)
    history = GDNDeferHistory(
        correction=torch.zeros((num_slots, num_v_heads, size, head_v_dim), dtype=torch.float32, device=device),
        key=torch.zeros((num_slots, 2, num_k_heads, size, head_k_dim), dtype=torch.float32, device=device),
        gate=torch.zeros((num_slots, num_v_heads, size), dtype=torch.float32, device=device),
        length=torch.zeros((num_slots,), dtype=torch.int32, device=device),
        round=torch.zeros((num_slots, size), dtype=torch.uint8, device=device),
        parity=torch.zeros((num_slots,), dtype=torch.int32, device=device),
    )
    ARC3_HIST_LENGTHS.append(history.length)

    return history


def reset_gdn_defer_history(slot: int) -> None:
    """A request (re)starts in ``slot``: its state comes from prefill, nothing is deferred."""
    for length in ARC3_HIST_LENGTHS:
        length[slot] = 0


@triton.heuristics(
    {
        "HAS_REQUEST_INDICES": lambda args: args["request_indices"] is not None,
        "ALIGN_MODE": lambda args: args["block_table"] is not None,
    }
)
@triton.jit(do_not_specialize=["num_rows"])
def _gdn_defer_commit_kernel(
    state_reference,
    state_base_addrs,
    state_block_strides,
    correction_reference,
    correction_base_addrs,
    key_reference,
    key_base_addrs,
    gate_reference,
    gate_base_addrs,
    length_reference,
    length_base_addrs,
    round_reference,
    round_base_addrs,
    parity_reference,
    parity_base_addrs,
    row_slot,
    source_blocks,
    query_start_loc,
    num_sampled,
    request_indices,
    num_computed_tokens,
    block_table,
    stride_source_blocks,
    stride_block_table_row,
    block_table_width,
    num_rows,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    HIST: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    RECORD_ROWS: tl.constexpr,
    MAMBA_BLOCK_SIZE: tl.constexpr,
    HAS_REQUEST_INDICES: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
):
    """Flush the rows that cross a mamba block boundary (align mode): replay the history and this step's accepted
    tokens from the running block, store the boundary checkpoint and the running state, as the stock commit."""
    i_v, row, i_lh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    layer = i_lh // HV
    i_hv = i_lh % HV
    i_h = i_hv // (HV // H)
    source_block = tl.load(source_blocks + row * stride_source_blocks).to(tl.int64)
    if (source_block <= 0) | (row >= RECORD_ROWS):

        return
    query_len = tl.load(query_start_loc + row + 1) - tl.load(query_start_loc + row)
    batch_row = row
    if HAS_REQUEST_INDICES:
        batch_row = tl.load(request_indices + row).to(tl.int64)
    commit_len = tl.load(num_sampled + batch_row).to(tl.int32)
    commit_len = tl.minimum(tl.maximum(commit_len, 0), query_len)
    commit_len = tl.minimum(commit_len, SPEC_QUERY_LEN)
    if commit_len <= 0:

        return
    computed = tl.load(num_computed_tokens + batch_row).to(tl.int64)
    boundary_col = computed // MAMBA_BLOCK_SIZE
    boundary_len = ((boundary_col + 1) * MAMBA_BLOCK_SIZE - computed).to(tl.int32)
    if (boundary_len > commit_len) | (boundary_col >= block_table_width):

        return
    target_block = tl.load(block_table + batch_row * stride_block_table_row + boundary_col).to(tl.int64)
    slot = tl.load(row_slot + batch_row).to(tl.int64)
    length_pointer = tl.load(length_base_addrs + layer).to(tl.pointer_type(length_reference.dtype.element_ty))
    n_old = tl.load(length_pointer + slot).to(tl.int32)
    base = tl.where((n_old + query_len) > HIST, 0, n_old)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]
    state_pointer = tl.load(state_base_addrs + layer).to(tl.pointer_type(state_reference.dtype.element_ty))
    block_stride = tl.load(state_block_strides + layer)
    head_offsets = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    p_source = state_pointer + source_block * block_stride + head_offsets
    p_target = state_pointer + target_block * block_stride + head_offsets
    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    h_raw = tl.load(p_source, mask=mask_h, other=0)
    b_h += h_raw.to(tl.float32)
    correction_pointer = tl.load(correction_base_addrs + layer).to(
        tl.pointer_type(correction_reference.dtype.element_ty)
    )
    key_pointer = tl.load(key_base_addrs + layer).to(tl.pointer_type(key_reference.dtype.element_ty))
    gate_pointer = tl.load(gate_base_addrs + layer).to(tl.pointer_type(gate_reference.dtype.element_ty))
    round_pointer = tl.load(round_base_addrs + layer).to(tl.pointer_type(round_reference.dtype.element_ty))
    parity_pointer = tl.load(parity_base_addrs + layer).to(tl.pointer_type(parity_reference.dtype.element_ty))
    # the keys replayed here are in the buffer the verify wrote: the other one if it flushed (then base = 0)
    key_buf = tl.load(parity_pointer + slot).to(tl.int64)
    key_buf = tl.where((n_old + query_len) > HIST, 1 - key_buf, key_buf)
    p_correction = correction_pointer + ((slot * HV + i_hv) * HIST) * V + o_v
    p_key = key_pointer + (((slot * 2 + key_buf) * H + i_h) * HIST) * K + o_k
    p_gate = gate_pointer + (slot * HV + i_hv) * HIST
    p_round = round_pointer + slot * HIST
    checkpoint_at = base + boundary_len - 1
    for j in range(0, base + commit_len):
        b_g = tl.load(p_gate + j)
        b_v = tl.load(p_correction + j * V, mask=mask_v, other=0)
        b_k = tl.load(p_key + j * K, mask=mask_k, other=0)
        b_h = b_h * tl.exp(b_g)
        b_h = tl.fma(b_v[:, None], b_k[None, :], b_h)
        if j < base:
            if tl.load(p_round + j) != 0:
                b_h = b_h.to(h_raw.dtype).to(tl.float32)
        if j == checkpoint_at:
            if (target_block > 0) & (target_block != source_block):
                tl.store(p_target, b_h.to(p_target.dtype.element_ty), mask=mask_h)
    tl.store(p_source, b_h.to(p_source.dtype.element_ty), mask=mask_h)


@triton.heuristics(
    {
        "HAS_REQUEST_INDICES": lambda args: args["request_indices"] is not None,
        "ALIGN_MODE": lambda args: args["block_table"] is not None,
    }
)
@triton.jit(do_not_specialize=["num_rows"])
def _gdn_defer_count_kernel(
    length_reference,
    length_base_addrs,
    round_reference,
    round_base_addrs,
    parity_reference,
    parity_base_addrs,
    row_slot,
    source_blocks,
    query_start_loc,
    num_sampled,
    request_indices,
    num_computed_tokens,
    block_table,
    stride_source_blocks,
    block_table_width,
    num_rows,
    HIST: tl.constexpr,
    BH: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    RECORD_ROWS: tl.constexpr,
    MAMBA_BLOCK_SIZE: tl.constexpr,
    HAS_REQUEST_INDICES: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
):
    """After the flush kernel: each row's new history length (0 after a flush) and step-end rounding flag."""
    row, layer = tl.program_id(0), tl.program_id(1)
    source_block = tl.load(source_blocks + row * stride_source_blocks).to(tl.int64)
    if (source_block <= 0) | (row >= RECORD_ROWS):

        return
    query_len = tl.load(query_start_loc + row + 1) - tl.load(query_start_loc + row)
    batch_row = row
    if HAS_REQUEST_INDICES:
        batch_row = tl.load(request_indices + row).to(tl.int64)
    commit_len = tl.load(num_sampled + batch_row).to(tl.int32)
    commit_len = tl.minimum(tl.maximum(commit_len, 0), query_len)
    commit_len = tl.minimum(commit_len, SPEC_QUERY_LEN)
    slot = tl.load(row_slot + batch_row).to(tl.int64)
    length_pointer = tl.load(length_base_addrs + layer).to(tl.pointer_type(length_reference.dtype.element_ty))
    round_pointer = tl.load(round_base_addrs + layer).to(tl.pointer_type(round_reference.dtype.element_ty))
    n_old = tl.load(length_pointer + slot).to(tl.int32)
    base = tl.where((n_old + query_len) > HIST, 0, n_old)
    if (n_old + query_len) > HIST:
        # the verify flushed and wrote this step's keys to the other key buffer: it is the one in use now
        parity_pointer = tl.load(parity_base_addrs + layer).to(tl.pointer_type(parity_reference.dtype.element_ty))
        tl.store(parity_pointer + slot, 1 - tl.load(parity_pointer + slot))
    new_len = base + tl.maximum(commit_len, 0)
    if ALIGN_MODE:
        if commit_len > 0:
            computed = tl.load(num_computed_tokens + batch_row).to(tl.int64)
            boundary_col = computed // MAMBA_BLOCK_SIZE
            boundary_len = ((boundary_col + 1) * MAMBA_BLOCK_SIZE - computed).to(tl.int32)
            if (boundary_len <= commit_len) & (boundary_col < block_table_width):
                new_len = 0  # flushed by the commit kernel
    tl.store(length_pointer + slot, new_len)
    o_j = tl.arange(0, BH)
    in_step = (o_j >= base) & (o_j < new_len)
    flags = (o_j == new_len - 1).to(tl.uint8)
    tl.store(round_pointer + slot * HIST + o_j, flags, mask=in_step & (o_j < HIST))
'''

# (a WY / TensorRT-LLM-style verify was tried: dev/wy_kernel.py + dev/test_wy.py - 4x closer to an FP32 recurrence
# than the per-step BF16 commit, but 112 us vs the 26 us stock verify per layer on SM120 (16-row padded tiles for the
# 4-token window): not used)

ops_edits = [
    (
        "from vllm.v1.attention.backends.utils import NULL_BLOCK_ID\n",
        "from vllm.v1.attention.backends.utils import NULL_BLOCK_ID\n"
        "\n"
        "# arcagi3 runtime_patches gdn-deferred-commit: VLLM_ARC3_GDN_DEFER = history length (0 = off)\n"
        "import os as _arc3_os\n"
        "\n"
        "ARC3_DEFER_HIST = int(_arc3_os.environ.get(\"VLLM_ARC3_GDN_DEFER\", \"0\") or 0)\n"
        "ARC3_ROW_SLOT: list = [None]  # [rows] int32 batch row -> request slot (model runner, before each forward)\n"
        "ARC3_HIST_LENGTHS: list = []  # every layer's history lengths (reset when a request starts)\n",
    ),
    (
        "    gate_records,\n    scale,\n",
        "    gate_records,\n    hist_length,\n    hist_round,\n    hist_parity,\n    row_slot,\n    request_indices,\n"
        "    scale,\n",
    ),
    (
        "    stride_state_indices: tl.constexpr,\n):\n",
        "    stride_state_indices: tl.constexpr,\n"
        "    HIST: tl.constexpr = 1,\n"
        "    DEFER: tl.constexpr = False,\n"
        "    HAS_REQUEST_INDICES: tl.constexpr = False,\n"
        "):\n",
    ),
    (
        "    p_correction = correction_records + ((i_n * HV + i_hv) * SPEC_QUERY_LEN) * V + o_v\n"
        "    p_key = key_records + ((i_n * H + i_h) * SPEC_QUERY_LEN) * K + o_k\n"
        "    p_gate = gate_records + (i_n * HV + i_hv) * SPEC_QUERY_LEN\n",
        "    if DEFER:\n"
        "        # arcagi3 runtime_patches gdn-deferred-commit: records go to the request's history after its\n"
        "        # deferred entries (or to its start when the history flushes in this verify)\n"
        "        batch_row = i_n\n"
        "        if HAS_REQUEST_INDICES:\n"
        "            batch_row = tl.load(request_indices + i_n).to(tl.int64)\n"
        "        slot = tl.load(row_slot + batch_row).to(tl.int64)\n"
        "        n_hist = tl.load(hist_length + slot).to(tl.int32)\n"
        "        flush = (n_hist + T) > HIST\n"
        "        w_off = tl.where(flush, 0, n_hist)\n"
        "        # the key history is shared by the key head's value heads (other programs, which may not have read it\n"
        "        # yet): a flush writes this step's keys to the other of its two buffers (the count kernel switches)\n"
        "        key_buf = tl.load(hist_parity + slot).to(tl.int64)\n"
        "        key_wbuf = tl.where(flush, 1 - key_buf, key_buf)\n"
        "        p_correction = correction_records + ((slot * HV + i_hv) * HIST + w_off) * V + o_v\n"
        "        p_key = key_records + (((slot * 2 + key_wbuf) * H + i_h) * HIST + w_off) * K + o_k\n"
        "        p_gate = gate_records + (slot * HV + i_hv) * HIST + w_off\n"
        "        # every history entry's loads issued together, in flight with the state load (a load per replay step\n"
        "        # would wait a memory round trip each)\n"
        "        p_hc = correction_records + ((slot * HV + i_hv) * HIST) * V + o_v\n"
        "        p_hk = key_records + (((slot * 2 + key_buf) * H + i_h) * HIST) * K + o_k\n"
        "        p_hg = gate_records + (slot * HV + i_hv) * HIST\n"
        "        p_hr = hist_round + slot * HIST\n"
        "        hist_c = ()\n"
        "        hist_k = ()\n"
        "        hist_g = ()\n"
        "        hist_r = ()\n"
        "        for j in tl.static_range(HIST):\n"
        "            use = j < n_hist\n"
        "            hist_c = hist_c + (tl.load(p_hc + j * V, mask=mask_v & use, other=0),)\n"
        "            hist_k = hist_k + (tl.load(p_hk + j * K, mask=mask_k & use, other=0),)\n"
        "            hist_g = hist_g + (tl.load(p_hg + j, mask=use, other=0),)\n"
        "            hist_r = hist_r + (tl.load(p_hr + j, mask=use, other=0),)\n"
        "    else:\n"
        "        p_correction = correction_records + ((i_n * HV + i_hv) * SPEC_QUERY_LEN) * V + o_v\n"
        "        p_key = key_records + ((i_n * H + i_h) * SPEC_QUERY_LEN) * K + o_k\n"
        "        p_gate = gate_records + (i_n * HV + i_hv) * SPEC_QUERY_LEN\n",
    ),
    (
        "    b_h += h_raw.to(tl.float32)\n",
        "    b_h += h_raw.to(tl.float32)\n"
        "    if DEFER:\n"
        "        # arcagi3 runtime_patches gdn-deferred-commit: replay the deferred tokens with the commit's arithmetic,\n"
        "        # rounding to the state dtype after each step's last token (= the per-step commits' stores)\n"
        "        for j in tl.static_range(HIST):\n"
        "            if j < n_hist:\n"
        "                b_h = b_h * tl.exp(hist_g[j])\n"
        "                b_h = tl.fma(hist_c[j][:, None], hist_k[j][None, :], b_h)\n"
        "                if hist_r[j] != 0:\n"
        "                    b_h = b_h.to(h_raw.dtype).to(tl.float32)\n"
        "        if flush & (n_hist > 0):\n"
        "            tl.store(p_h0, b_h.to(h_raw.dtype), mask=mask_h)\n",
    ),
    (
        "    records: GDNRecoverSSMRecords,\n"
        "    scale: float | None = None,\n"
        "    out: torch.Tensor | None = None,\n"
        ") -> torch.Tensor:\n",
        "    records: GDNRecoverSSMRecords,\n"
        "    scale: float | None = None,\n"
        "    out: torch.Tensor | None = None,\n"
        "    hist: \"GDNDeferHistory | None\" = None,\n"
        "    request_indices: torch.Tensor | None = None,\n"
        ") -> torch.Tensor:\n",
    ),
    (
        "        state_indices,\n"
        "        records.correction,\n"
        "        records.key,\n"
        "        records.gate,\n",
        "        state_indices,\n"
        "        records.correction if hist is None else hist.correction,\n"
        "        records.key if hist is None else hist.key,\n"
        "        records.gate if hist is None else hist.gate,\n"
        "        records.gate if hist is None else hist.length,\n"
        "        records.gate if hist is None else hist.round,\n"
        "        records.gate if hist is None else hist.parity,\n"
        "        records.gate if hist is None else ARC3_ROW_SLOT[0],\n"
        "        request_indices if hist is not None and request_indices is not None else records.gate,\n",
    ),
    (
        "        RECORD_ROWS=records.num_rows,\n"
        "        stride_state_block=state.stride(0),\n"
        "        stride_state_indices=state_indices.stride(0),\n",
        "        RECORD_ROWS=records.num_rows if hist is None else hist.correction.shape[0],\n"
        "        stride_state_block=state.stride(0),\n"
        "        stride_state_indices=state_indices.stride(0),\n"
        "        HIST=1 if hist is None else hist.size,\n"
        "        DEFER=hist is not None,\n"
        "        HAS_REQUEST_INDICES=hist is not None and request_indices is not None,\n",
    ),
    # the commit context: the layers' histories; commit() runs the deferred kernels when they exist
    (
        "    gate_base_addrs: torch.Tensor\n"
        "\n"
        "    @classmethod\n",
        "    gate_base_addrs: torch.Tensor\n"
        "    defer: tuple | None = None  # arcagi3 gdn-deferred-commit: (histories, address tensors...)\n"
        "\n"
        "    @classmethod\n",
    ),
    (
        "            gate_base_addrs=collect_base_addresses(\n"
        "                [record.gate for record in records], device\n"
        "            ),\n"
        "        )\n",
        "            gate_base_addrs=collect_base_addresses(\n"
        "                [record.gate for record in records], device\n"
        "            ),\n"
        "            defer=_arc3_defer_context(layers, device),\n"
        "        )\n",
    ),
    (
        "        reference_state = self.states[0]\n"
        "        _, num_v_heads, head_v_dim, head_k_dim = reference_state.shape\n"
        "        num_k_heads = reference_records.key.shape[1]\n",
        "        reference_state = self.states[0]\n"
        "        _, num_v_heads, head_v_dim, head_k_dim = reference_state.shape\n"
        "        num_k_heads = reference_records.key.shape[1]\n"
        "        if self.defer is not None:  # arcagi3 runtime_patches gdn-deferred-commit\n"
        "            _arc3_defer_commit(\n"
        "                self, num_sampled, source_blocks, query_start_loc, request_indices,\n"
        "                num_computed_tokens, block_table, mamba_block_size,\n"
        "            )\n"
        "\n"
        "            return\n",
    ),
    (
        "__all__ = [\n",
        NEW_CODE.lstrip("\n")
        + "\n\n"
        "def _arc3_defer_context(layers, device):\n"
        "    \"\"\"The layers' histories and their address tensors, or None (deferred commit off).\"\"\"\n"
        "    histories = tuple(getattr(layer, \"arc3_defer_hist\", None) for layer in layers)\n"
        "    if not histories or any(history is None for history in histories):\n"
        "\n"
        "        return None\n"
        "\n"
        "    return (\n"
        "        histories,\n"
        "        collect_base_addresses([h.correction for h in histories], device),\n"
        "        collect_base_addresses([h.key for h in histories], device),\n"
        "        collect_base_addresses([h.gate for h in histories], device),\n"
        "        collect_base_addresses([h.length for h in histories], device),\n"
        "        collect_base_addresses([h.round for h in histories], device),\n"
        "        collect_base_addresses([h.parity for h in histories], device),\n"
        "    )\n"
        "\n"
        "\n"
        "def _arc3_defer_commit(\n"
        "    context, num_sampled, source_blocks, query_start_loc, request_indices,\n"
        "    num_computed_tokens, block_table, mamba_block_size,\n"
        ") -> None:\n"
        "    \"\"\"Post-sampling: flush the rows crossing a mamba block boundary (align mode), then the history lengths.\"\"\"\n"
        "    histories, corr_addrs, key_addrs, gate_addrs, len_addrs, round_addrs, parity_addrs = context.defer\n"
        "    reference = histories[0]\n"
        "    reference_state = context.states[0]\n"
        "    _, num_v_heads, head_v_dim, head_k_dim = reference_state.shape\n"
        "    num_k_heads = reference.key.shape[2]\n"
        "    num_rows = source_blocks.shape[0]\n"
        "    spec_query_len = context.records[0].spec_query_len\n"
        "    record_rows = reference.correction.shape[0]\n"
        "    row_slot = ARC3_ROW_SLOT[0]\n"
        "    if block_table is not None:\n"
        "        block_v = min(triton.next_power_of_2(head_v_dim), COMMIT_BLOCK_V)\n"
        "        _gdn_defer_commit_kernel[\n"
        "            (triton.cdiv(head_v_dim, block_v), num_rows, len(context.states) * num_v_heads)\n"
        "        ](\n"
        "            reference_state, context.state_base_addrs, context.state_block_strides,\n"
        "            reference.correction, corr_addrs, reference.key, key_addrs, reference.gate, gate_addrs,\n"
        "            reference.length, len_addrs, reference.round, round_addrs, reference.parity, parity_addrs, row_slot,\n"
        "            source_blocks, query_start_loc, num_sampled, request_indices, num_computed_tokens, block_table,\n"
        "            source_blocks.stride(0), block_table.stride(0), block_table.shape[1], num_rows,\n"
        "            H=num_k_heads, HV=num_v_heads, K=head_k_dim, V=head_v_dim,\n"
        "            BK=triton.next_power_of_2(head_k_dim), BV=block_v, HIST=reference.size,\n"
        "            SPEC_QUERY_LEN=spec_query_len, RECORD_ROWS=record_rows,\n"
        "            MAMBA_BLOCK_SIZE=mamba_block_size or 1, num_warps=COMMIT_NUM_WARPS, num_stages=2,\n"
        "        )\n"
        "    _gdn_defer_count_kernel[(num_rows, len(context.states))](\n"
        "        reference.length, len_addrs, reference.round, round_addrs, reference.parity, parity_addrs, row_slot,\n"
        "        source_blocks, query_start_loc, num_sampled, request_indices, num_computed_tokens, block_table,\n"
        "        source_blocks.stride(0), 0 if block_table is None else block_table.shape[1], num_rows,\n"
        "        HIST=reference.size, BH=triton.next_power_of_2(reference.size), SPEC_QUERY_LEN=spec_query_len,\n"
        "        RECORD_ROWS=record_rows, MAMBA_BLOCK_SIZE=mamba_block_size or 1, num_warps=1,\n"
        "    )\n"
        "\n"
        "\n"
        "__all__ = [\n",
    ),
]
layer_edits = [
    (
        "        self.recoverssm_records = self._allocate_recoverssm_records(vllm_config)\n",
        "        self.recoverssm_records = self._allocate_recoverssm_records(vllm_config)\n"
        "        # arcagi3 runtime_patches gdn-deferred-commit: this layer's per-request history\n"
        "        from vllm.model_executor.layers.mamba.ops import arc3_gdn_recoverssm as _arc3_gr\n"
        "\n"
        "        self.arc3_defer_hist = None\n"
        "        if self.recoverssm_records is not None and _arc3_gr.ARC3_DEFER_HIST > 0:\n"
        "            self.arc3_defer_hist = _arc3_gr.allocate_gdn_defer_history(\n"
        "                num_slots=vllm_config.scheduler_config.max_num_seqs,\n"
        "                num_k_heads=self.num_k_heads // self.tp_size,\n"
        "                num_v_heads=self.num_v_heads // self.tp_size,\n"
        "                head_k_dim=self.head_k_dim,\n"
        "                head_v_dim=self.head_v_dim,\n"
        "                size=max(_arc3_gr.ARC3_DEFER_HIST, self.num_spec + 1),\n"
        "                device=current_platform.current_device(),\n"
        "            )\n",
    ),
    (
        "                records=self.recoverssm_records,\n"
        "                out=(\n",
        "                records=self.recoverssm_records,\n"
        "                hist=self.arc3_defer_hist,  # arcagi3 gdn-deferred-commit\n"
        "                request_indices=(\n"
        "                    attn_metadata.recoverssm_commit.request_indices\n"
        "                    if getattr(attn_metadata, \"recoverssm_commit\", None) is not None\n"
        "                    else None\n"
        "                ),\n"
        "                out=(\n",
    ),
]
runner_edits = [
    (
        "        # Run model.\n",
        "        # arcagi3 runtime_patches gdn-deferred-commit: batch row -> request slot for the GDN histories\n"
        "        from vllm.model_executor.layers.mamba.ops import arc3_gdn_recoverssm as _arc3_gr\n"
        "\n"
        "        if _arc3_gr.ARC3_ROW_SLOT[0] is not None and input_batch.num_reqs > 0:\n"
        "            _arc3_gr.ARC3_ROW_SLOT[0][: input_batch.num_reqs].copy_(\n"
        "                input_batch.idx_mapping[: input_batch.num_reqs]\n"
        "            )\n"
        "\n"
        "        # Run model.\n",
    ),
]
mh_edits = [
    (
        "        self.num_accepted_tokens_gpu[req_index].fill_(1)\n",
        "        self.num_accepted_tokens_gpu[req_index].fill_(1)\n"
        "        # arcagi3 runtime_patches gdn-deferred-commit: the slot's GDN histories start empty\n"
        "        from vllm.model_executor.layers.mamba.ops import arc3_gdn_recoverssm as _arc3_gr\n"
        "\n"
        "        _arc3_gr.reset_gdn_defer_history(req_index)\n",
    ),
]
for path, edits in ((OPS, ops_edits), (LAYER, layer_edits), (RUNNER, runner_edits), (MH, mh_edits)):
    text = open(SITE + path).read()
    for old, new in edits:
        c = text.count(old)
        if c != 1:
            sys.exit(f"{path}: old text occurs {c} times: {old[:90]!r}")
print("all anchors unique in the patched runtime")
entry = {
    "id": "gdn-deferred-commit",
    "default": False,
    "why": (
        "Deferred RecoverSSM commit (VLLM_ARC3_GDN_DEFER=N history entries, e.g. 8): the accepted tokens' records stay "
        "in a per-request history and the next verify replays them onto the state it loads anyway (the commit's "
        "arithmetic, the state-dtype rounding after each step's last token: bit-exact vs the per-step commit); the "
        "state is written back when the history would overflow or (align mode) at a mamba block boundary. Saves most "
        "of the commit's read + write of 1.5 MB per request per GDN layer per step (~1.8 ms per decode cycle at 21 "
        "requests). TensorRT-LLM's GDN cached replay in effect. The shared per-key-head key history is double-buffered "
        "(parity per slot): a flushing verify used to write this step's keys over history its sibling value heads' "
        "programs had not read yet (fixed 2026-10-28, dev/test_defer_race.py)."
    ),
    "files": [
        {"file": OPS, "edits": ops_edits},
        {"file": LAYER, "edits": layer_edits},
        {"file": RUNNER, "edits": runner_edits},
        {"file": MH, "edits": mh_edits},
    ],
}
s = open(APPLY).read()
old_entry = re.compile(r"(?m)^    \{'id': 'gdn-deferred-commit'.*\},\n")
if old_entry.search(s):  # in place: later patches (decode-ckpt) are written against it
    s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
else:
    marker = "\n]\n\n\ndef patch_files("
    assert s.count(marker) == 1, "apply.py marker"
    s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"gdn-deferred-commit written to {APPLY}")
