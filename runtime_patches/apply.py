"""Our patches to the serving runtime (vLLM e9757321 + the 2nd-place overlay), applied on top.

    python3 runtime_patches/apply.py SITE_PACKAGES [--only ID,ID,...] [--check] [--revert]

SITE_PACKAGES is the runtime's dist-packages (host mode: $LORD_RUNTIME/usr/local/lib/python3.12/
dist-packages). Each patch replaces exact texts in one or more files and is idempotent: a file that
already has the new text is left alone, a file with neither text stops the run (the runtime is not
the one these patches were written against). Without --only the patches marked "default" are
applied and the others reverted; --only applies exactly the listed ones and reverts the rest
(empty = none), so one runtime copy holds one patch set (make copies with cp -al: files are
replaced, never written in place). --revert reverts all; --check only reports. A patch may list
"requires": ids that must be applied with it (the run stops otherwise). All edits are computed in
memory first and the files written only if every patch went through (each via a new file renamed
over the old one). cluster/lord_serve.sh reverts ours before the overlay applier (it checks its
files' hashes) and applies them after, with RUNTIME_PATCHES as --only.
The patches are plain data below, so the Kaggle notebook's runtime cell can apply the same list.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PATCHES = [
    {
        "id": "b12x-shared-workspace",
        "default": True,
        "why": (
            "FlashInfer's b12x NVFP4 MoE (--moe-backend flashinfer_b12x, SM120) built one "
            "B12xMoEWrapper per MoE layer, each with its own static + dynamic workspace and "
            "output buffer sized for max_num_tokens, lazily on the first forward - after the KV "
            "cache had been sized: 48 layers ran the GPU out of memory at GPU_UTIL 0.98. The "
            "layers run one after another and apply() copies the result out at once, so one set "
            "of buffers serves all of them; each layer keeps its own wrapper (its folded-alpha "
            "and weight-view caches are keyed by its weights). The first wrapper is built right "
            "after the weights are processed, so the memory profile sees the buffers."
        ),
        "file": "vllm/model_executor/layers/fused_moe/experts/flashinfer_b12x_moe.py",
        "edits": [
            (
                '''    def _ensure_wrapper(self) -> None:
        """Lazily create B12xMoEWrapper on first use."""
        if self._wrapper is not None:
            return

        from flashinfer.fused_moe import B12xMoEWrapper

        self._wrapper = B12xMoEWrapper(
            num_experts=self.global_num_experts,
            top_k=self.topk,
            hidden_size=self.hidden_dim,
            intermediate_size=self.intermediate_size_per_partition,
            use_cuda_graph=True,
            max_num_tokens=self.max_num_tokens,
            num_local_experts=self.num_local_experts,
            activation=self._activation_str,
        )
''',
                '''    # One set of b12x buffers per shape, shared by every MoE layer (arcagi3
    # runtime_patches: b12x-shared-workspace).
    _SHARED_WRAPPERS: dict = {}

    def _ensure_wrapper(self) -> None:
        """Create this layer's B12xMoEWrapper; all layers share one set of buffers."""
        if self._wrapper is not None:
            return

        from flashinfer.fused_moe import B12xMoEWrapper

        key = (
            self.global_num_experts,
            self.topk,
            self.hidden_dim,
            self.intermediate_size_per_partition,
            self.max_num_tokens,
            self.num_local_experts,
            self._activation_str,
            torch.cuda.current_device(),
        )
        shared = type(self)._SHARED_WRAPPERS.get(key)
        wrapper = B12xMoEWrapper(
            num_experts=self.global_num_experts,
            top_k=self.topk,
            hidden_size=self.hidden_dim,
            intermediate_size=self.intermediate_size_per_partition,
            use_cuda_graph=shared is None,
            max_num_tokens=self.max_num_tokens,
            num_local_experts=self.num_local_experts,
            activation=self._activation_str,
        )
        if shared is None:
            type(self)._SHARED_WRAPPERS[key] = wrapper
        else:
            wrapper.use_cuda_graph = True
            wrapper._static_workspace = shared._static_workspace
            wrapper._dynamic_workspace = shared._dynamic_workspace
            wrapper._moe_output = shared._moe_output
        self._wrapper = wrapper
''',
            ),
            (
                '''        self.w2_sf_mma = flashinfer_convert_sf_to_mma_layout(
            self.w2_scale.reshape(num_experts_w2 * m2, k2_sf),
            m=m2,
            k=k2,
            num_groups=num_experts_w2,
        )
''',
                '''        self.w2_sf_mma = flashinfer_convert_sf_to_mma_layout(
            self.w2_scale.reshape(num_experts_w2 * m2, k2_sf),
            m=m2,
            k=k2,
            num_groups=num_experts_w2,
        )
        # Build the wrapper (and, for the first layer, the shared buffers) now, before
        # the memory profile sizes the KV cache.
        self._ensure_wrapper()
''',
            ),
        ],
    },
    {
        "id": "gdn-verify-v2",
        "default": False,
        "why": (
            "The overlay's RecoverSSM verify (_gdn_recoverssm_verify_kernel, 36 GDN layers per "
            "decode cycle, ~32-35 us each) loaded each window token's q/k/v/a/b only inside the "
            "recurrence loop, behind the previous token's reductions, and so read the "
            "48x128x128 BF16 running state at ~0.63 TB/s. The gdn-verify track's version "
            "issues the state load first, then every window token's inputs, computes the "
            "state-independent part (gate, beta, q/k L2 norms) while the state is in flight, "
            "then runs the unchanged recurrence (the same operations in the same order: "
            "bit-identical outputs and records), with VERIFY_BLOCK_V 128 (4 warps): ~28 us per "
            "launch, ~0.23-0.25 ms per cycle, never slower at 1-14 rows (independent "
            "verification). The verify also takes runtime token strides for q, k, v, a, b and "
            "the output (plain ints, not constexpr: views and contiguous copies share one "
            "compiled kernel) and an optional out= buffer, so gdn-copy-free can pass views and "
            "have it write core_attn_out directly; called as before it behaves as before. The "
            "track's single-launch commit fold (COMMIT_BLOCK_V 32) is left out: at the "
            "server's acceptance it saves only ~20-35 us and loses ~60 us at full acceptance."
        ),
        "file": "vllm/model_executor/layers/mamba/ops/arc3_gdn_recoverssm.py",
        "edits": [
            (
                r'''from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

VERIFY_BLOCK_V = 64
VERIFY_NUM_WARPS = 4
VERIFY_NUM_STAGES = 3
''',
                r'''from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

VERIFY_BLOCK_V = 128
VERIFY_NUM_WARPS = 4
VERIFY_NUM_STAGES = 3
''',
            ),
            (
                r'''    softplus_threshold,
    num_rows,
    H: tl.constexpr,
    HV: tl.constexpr,
''',
                r'''    softplus_threshold,
    num_rows,
    stride_q_token,
    stride_k_token,
    stride_v_token,
    stride_a_token,
    stride_b_token,
    stride_o_token,
    H: tl.constexpr,
    HV: tl.constexpr,
''',
            ),
            (
                r'''    it stores the correction (after beta), the L2-normalized key and the gate,
    which is all the recovery kernel needs to replay the accepted tokens.
    """
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
''',
                r'''    it stores the correction (after beta), the L2-normalized key and the gate,
    which is all the recovery kernel needs to replay the accepted tokens.

    Only the issue order differs from the stock loop: the state read first,
    then every window token's inputs, then their state-independent part (gate,
    beta, q/k L2 norms) while the state is in flight, then the recurrence.
    Tokens past a row's length run on zeros and store nothing; tokens past
    SPEC_QUERY_LEN (none at decode) keep the original loop, unrecorded.
    q, k, v, a, b and the output may be strided along tokens (runtime token
    strides, so one compiled kernel serves views and contiguous copies); the
    heads of each token stay contiguous.
    """
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
''',
            ),
            (
                r'''    mask_h = mask_v[:, None] & mask_k[None, :]

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    p_a = a + bos * HV + i_hv
    p_b = b + bos * HV + i_hv
    p_o = o + (bos * HV + i_hv) * V + o_v

    state_idx = tl.load(state_indices + i_n * stride_state_indices).to(tl.int64)
''',
                r'''    mask_h = mask_v[:, None] & mask_k[None, :]

    p_q = q + bos * stride_q_token + i_h * K + o_k
    p_k = k + bos * stride_k_token + i_h * K + o_k
    p_v = v + bos * stride_v_token + i_hv * V + o_v
    p_a = a + bos * stride_a_token + i_hv
    p_b = b + bos * stride_b_token + i_hv
    p_o = o + bos * stride_o_token + i_hv * V + o_v

    state_idx = tl.load(state_indices + i_n * stride_state_indices).to(tl.int64)
''',
            ),
            (
                r'''        for _ in range(0, T):
            tl.store(p_o, zero, mask=mask_v)
            p_o += HV * V

        return
''',
                r'''        for _ in range(0, T):
            tl.store(p_o, zero, mask=mask_v)
            p_o += stride_o_token

        return
''',
            ),
            (
                r'''    p_h0 = state + state_idx * stride_state_block
    p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    p_correction = correction_records + ((i_n * HV + i_hv) * SPEC_QUERY_LEN) * V + o_v
''',
                r'''    p_h0 = state + state_idx * stride_state_block
    p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    h_raw = tl.load(p_h0, mask=mask_h, other=0)

    p_correction = correction_records + ((i_n * HV + i_hv) * SPEC_QUERY_LEN) * V + o_v
''',
            ),
            (
                r'''    writes_key_records = writes_head_records & (i_hv % (HV // H) == 0)

    for i_t in range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
''',
                r'''    writes_key_records = writes_head_records & (i_hv % (HV // H) == 0)

    b_dt = tl.load(dt_bias + i_hv).to(tl.float32)
    b_A = tl.load(A_log + i_hv).to(tl.float32)
    # Every load before the first reduction, whose barrier would hold later loads back.
    window_q = ()
    window_k = ()
    window_v = ()
    window_a = ()
    window_b = ()
    for i_t in tl.static_range(SPEC_QUERY_LEN):
        valid = i_t < T
        window_q = window_q + (
            tl.load(p_q + i_t * stride_q_token, mask=mask_k & valid, other=0),
        )
        window_k = window_k + (
            tl.load(p_k + i_t * stride_k_token, mask=mask_k & valid, other=0),
        )
        window_v = window_v + (
            tl.load(p_v + i_t * stride_v_token, mask=mask_v & valid, other=0),
        )
        window_a = window_a + (
            tl.load(p_a + i_t * stride_a_token, mask=valid, other=0),
        )
        window_b = window_b + (
            tl.load(p_b + i_t * stride_b_token, mask=valid, other=0),
        )
    window_g = ()
    window_beta = ()
    window_qn = ()
    window_kn = ()
    for i_t in tl.static_range(SPEC_QUERY_LEN):
        x = window_a[i_t].to(tl.float32) + b_dt
        softplus_x = tl.where(
            softplus_beta * x <= softplus_threshold,
            (1 / softplus_beta) * tl.log(1 + tl.exp(softplus_beta * x)),
            x,
        )
        window_g = window_g + (-tl.exp(b_A) * softplus_x,)
        window_beta = window_beta + (tl.sigmoid(window_b[i_t].to(tl.float32)),)
    for i_t in tl.static_range(SPEC_QUERY_LEN):
        b_q = window_q[i_t].to(tl.float32)
        b_k = window_k[i_t].to(tl.float32)
        b_q = b_q * (tl.rsqrt(tl.sum(b_q * b_q) + 1e-6))
        b_k = b_k * (tl.rsqrt(tl.sum(b_k * b_k) + 1e-6))
        b_q = b_q * scale
        window_qn = window_qn + (b_q,)
        window_kn = window_kn + (b_k,)

    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    b_h += h_raw.to(tl.float32)
    for i_t in tl.static_range(SPEC_QUERY_LEN):
        valid = i_t < T
        b_k = window_kn[i_t]
        b_v = window_v[i_t].to(tl.float32)
        b_g = window_g[i_t]
        b_h *= tl.exp(b_g)
        b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= window_beta[i_t]
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * window_qn[i_t][None, :], 1)
        tl.store(
            p_o + i_t * stride_o_token,
            b_o.to(p_o.dtype.element_ty),
            mask=mask_v & valid,
        )
        tl.store(p_correction + i_t * V, b_v, mask=mask_v & valid)
        if writes_head_records & valid:
            tl.store(p_gate + i_t, b_g)
        if writes_key_records & valid:
            tl.store(p_key + i_t * K, b_k, mask=mask_k)

    p_q += SPEC_QUERY_LEN * stride_q_token
    p_k += SPEC_QUERY_LEN * stride_k_token
    p_o += SPEC_QUERY_LEN * stride_o_token
    p_v += SPEC_QUERY_LEN * stride_v_token
    p_b += SPEC_QUERY_LEN * stride_b_token
    p_a += SPEC_QUERY_LEN * stride_a_token
    for _ in range(SPEC_QUERY_LEN, T):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
''',
            ),
            (
                r'''        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        record_slot = i_t < SPEC_QUERY_LEN
        tl.store(p_correction + i_t * V, b_v, mask=mask_v & record_slot)
        if writes_head_records & record_slot:
            tl.store(p_gate + i_t, b_g)
        if writes_key_records & record_slot:
            tl.store(p_key + i_t * K, b_k, mask=mask_k)

        p_q += H * K
        p_k += H * K
        p_o += HV * V
        p_v += HV * V
        p_b += HV
        p_a += HV


''',
                r'''        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        p_q += stride_q_token
        p_k += stride_k_token
        p_o += stride_o_token
        p_v += stride_v_token
        p_b += stride_b_token
        p_a += stride_a_token


''',
            ),
            (
                r'''

def gdn_recoverssm_verify(
    q: torch.Tensor,
''',
                r'''

def _token_rows(tensor: torch.Tensor) -> torch.Tensor:
    """``[1, tokens, heads, dim]`` with contiguous heads; token rows may be strided."""
    if tensor.stride(3) == 1 and tensor.stride(2) == tensor.shape[3]:

        return tensor

    return tensor.contiguous()


def _gate_rows(tensor: torch.Tensor) -> torch.Tensor:
    """``[tokens, HV]`` with contiguous heads; token rows may be strided."""
    if tensor.stride(1) == 1:

        return tensor

    return tensor.contiguous()


def _writable_output(out: torch.Tensor, like: torch.Tensor, shape: tuple) -> bool:
    """Whether ``out`` can take the verify output in place (token rows may be strided)."""

    return (
        tuple(out.shape) == shape
        and out.dtype == like.dtype
        and out.device == like.device
        and out.stride(3) == 1
        and out.stride(2) == shape[3]
    )


def gdn_recoverssm_verify(
    q: torch.Tensor,
''',
            ),
            (
                r'''    records: GDNRecoverSSMRecords,
    scale: float | None = None,
) -> torch.Tensor:
    """Verify speculative windows against their running states.
''',
                r'''    records: GDNRecoverSSMRecords,
    scale: float | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Verify speculative windows against their running states.
''',
            ),
            (
                r'''    and leaves ``state`` unmodified. Rows with a null state index produce
    zeros; tokens past a row's record length are verified but not recorded,
    and the commit never replays them.
    """
    check_verify_inputs(q, k, v, a, b, state, query_start_loc, state_indices, records)
''',
                r'''    and leaves ``state`` unmodified. Rows with a null state index produce
    zeros; tokens past a row's record length are verified but not recorded,
    and the commit never replays them. With ``out`` (``[1, tokens, HV, V]``,
    heads contiguous, token rows may be strided) the output is written there
    and ``out`` is returned.
    """
    check_verify_inputs(q, k, v, a, b, state, query_start_loc, state_indices, records)
''',
            ),
            (
                r'''    num_v_heads, head_v_dim = v.shape[2], v.shape[3]
    num_rows = state_indices.shape[0]
    output = q.new_empty(1, num_tokens, num_v_heads, head_v_dim)
    if num_tokens == 0 or num_rows == 0:

        return output
    block_k = triton.next_power_of_2(head_k_dim)
    block_v = min(triton.next_power_of_2(head_v_dim), VERIFY_BLOCK_V)
    grid = (triton.cdiv(head_v_dim, block_v), num_rows * num_v_heads)
    _gdn_recoverssm_verify_kernel[grid](
        A_log,
        a.contiguous(),
        b.contiguous(),
        dt_bias,
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        output,
        state,
''',
                r'''    num_v_heads, head_v_dim = v.shape[2], v.shape[3]
    num_rows = state_indices.shape[0]
    shape = (1, num_tokens, num_v_heads, head_v_dim)
    if out is not None and _writable_output(out, q, shape):
        output = out
    else:
        output = q.new_empty(shape)
    if num_tokens == 0 or num_rows == 0:

        return output if out is None else out
    block_k = triton.next_power_of_2(head_k_dim)
    block_v = min(triton.next_power_of_2(head_v_dim), VERIFY_BLOCK_V)
    grid = (triton.cdiv(head_v_dim, block_v), num_rows * num_v_heads)
    q, k, v = (_token_rows(tensor) for tensor in (q, k, v))
    a, b = _gate_rows(a), _gate_rows(b)
    _gdn_recoverssm_verify_kernel[grid](
        A_log,
        a,
        b,
        dt_bias,
        q,
        k,
        v,
        output,
        state,
''',
            ),
            (
                r'''        SOFTPLUS_THRESHOLD,
        num_rows,
        H=num_k_heads,
        HV=num_v_heads,
''',
                r'''        SOFTPLUS_THRESHOLD,
        num_rows,
        q.stride(1),
        k.stride(1),
        v.stride(1),
        a.stride(0),
        b.stride(0),
        output.stride(1),
        H=num_k_heads,
        HV=num_v_heads,
''',
            ),
            (
                r'''        num_stages=VERIFY_NUM_STAGES,
    )

    return output
''',
                r'''        num_stages=VERIFY_NUM_STAGES,
    )
    if out is not None and output is not out:
        out.copy_(output)

        return out

    return output
''',
            ),
        ],
    },
    {
        "id": "gdn-copy-free",
        "default": False,
        "requires": ["gdn-verify-v2"],
        "why": (
            "The pure speculative-decode GDN step (every row an MTP window on the RecoverSSM "
            "verify, no prefill and no plain decode rows: the C14 x 4 decode graphs) copied "
            "its inputs and outputs around the verify: b/a .contiguous() (2 launches), the "
            "q/k/v rearrange split+cat (3), the spec output copy into core_attn_out (1) and "
            "input_guard's z.contiguous() in the gated RMSNorm (1) - 7-8 small launches per "
            "GDN layer, ~0.55 ms per decode cycle of 36 layers. On that path only, b/a stay "
            "views of the ba projection, q/k/v are views of the convolved mixed_qkv rows "
            "(the conv1d update writes in place), the verify writes straight into "
            "core_attn_out (gdn-verify-v2 takes token strides for all of them, hence "
            "requires), and the gated norm runs the same layer_norm_fwd_kernel over "
            "[tokens, HV*V] with one group per head and z read in place, launched with the "
            "stock path's ROWS_PER_BLOCK (calc_rows_per_block of tokens*HV rows) so each "
            "row reduces in the stock tile layout (a [tokens, 6144] layer_norm_fwd call "
            "picks fewer rows per program and differs by 1 ULP). Every other batch takes "
            "the old code. The decision is made from the forward context, which in a FULL "
            "CUDA graph is the captured uniform-decode batch; the op re-checks its own "
            "metadata and copies b/a if a captured mixed graph ever gets them as views. "
            "The 48x-tiled norm weight is cached per layer outside graph capture (keyed by "
            "the weight's data pointer and version; an in-place .data reload is not seen)."
        ),
        "files": [
            {
                "file": "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
                "edits": [
                    (
                        r'''        output, _ = self.out_proj(core_attn_out.flatten(-2))
        return output

    def forward_hip(
''',
                        r'''        output, _ = self.out_proj(core_attn_out.flatten(-2))
        return output

    # arcagi3 runtime_patches gdn-copy-free: the pure-decode RecoverSSM path reads b/a,
    # q/k/v and z where the projections put them and the verify writes core_attn_out.
    def _arc3_copy_free(self, attn_metadata) -> bool:
        """A batch of MTP windows only, verified by RecoverSSM (no prefill, no decode)."""
        return (
            self.recoverssm_records is not None
            and not self.gqa_interleaved_layout
            and isinstance(attn_metadata, GDNAttentionMetadata)
            and attn_metadata.spec_sequence_masks is not None
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decodes == 0
        )

    def _arc3_copy_free_batch(self) -> bool:
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return False
        return self._arc3_copy_free(attn_metadata.get(self.prefix))

    def _arc3_norm_weight_tiled(self) -> torch.Tensor | None:
        """The norm weight repeated per v-head, rebuilt outside graph capture only."""
        weight = self.norm.weight
        num_heads = self.num_v_heads // self.tp_size
        key = (weight.data_ptr(), weight._version, num_heads)
        cached = getattr(self, "_arc3_norm_tile", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        if torch.cuda.is_current_stream_capturing():
            return None
        tile = weight.detach().repeat(num_heads).contiguous()
        self._arc3_norm_tile = (key, tile)
        return tile

    def _arc3_gated_norm_grouped(
        self, core_attn_out: torch.Tensor, z: torch.Tensor
    ) -> torch.Tensor | None:
        """RMSNormGated as [tokens, HV*V] with one group per head, z read in place.

        The stock call normalizes [tokens*HV, V] rows (z made contiguous first);
        this launches the same kernel on the same rows with the same rows per
        program, so the output is identical. None: use the stock call.
        """
        from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
            calc_rows_per_block,
            layer_norm_fwd_kernel,
        )
        from vllm.utils.math_utils import cdiv, next_power_of_2

        norm = self.norm
        if (
            getattr(norm, "_forward_method", None) != norm.forward_cuda
            or norm.group_size is not None
            or norm.bias is not None
            or core_attn_out.dim() != 3
            or not core_attn_out.is_contiguous()
            or z.shape != core_attn_out.shape
            or z.stride(-1) != 1
            or z.stride(-2) != z.shape[-1]
            or core_attn_out.shape[-1] != self.head_v_dim
            or core_attn_out.shape[-1] > 65536 // core_attn_out.element_size()
        ):
            return None
        weight = self._arc3_norm_weight_tiled()
        num_tokens, num_heads, head_dim = core_attn_out.shape
        if weight is None or weight.numel() != num_heads * head_dim:
            return None
        x = core_attn_out.view(num_tokens, num_heads * head_dim)
        gate = z.flatten(-2)
        out = torch.empty_like(x)
        rstd = torch.empty(
            (num_heads * num_tokens,), dtype=torch.float32, device=x.device
        )
        block_n = next_power_of_2(head_dim)
        rows_per_block = calc_rows_per_block(num_tokens * num_heads, x.device)
        layer_norm_fwd_kernel[(cdiv(num_tokens, rows_per_block), num_heads)](
            x,
            out,
            weight,
            None,
            gate,
            None,
            rstd,
            x.stride(0),
            out.stride(0),
            gate.stride(0),
            num_tokens,
            head_dim,
            norm.eps,
            BLOCK_N=block_n,
            ROWS_PER_BLOCK=rows_per_block,
            HAS_BIAS=False,
            HAS_Z=True,
            NORM_BEFORE_GATE=norm.norm_before_gate,
            IS_RMS_NORM=True,
            ACTIVATION=norm.activation,
            num_warps=min(max(block_n // 256, 1), 8),
        )
        return out

    def forward_hip(
''',
                    ),
                    (
                        r'''        torch.ops.vllm.qwen_gdn_attention_core(
            mixed_qkv,
            b.contiguous(),
            a.contiguous(),
            core_attn_out,
            layer_name=_encode_layer_name(self.prefix),
        )

        # ============================================================
        # Part 3: Output Projection
        # ============================================================
        return self._output_projection(core_attn_out, z)
''',
                        r'''        # arcagi3 runtime_patches gdn-copy-free: b/a stay views on the pure-decode
        # RecoverSSM path (the verify reads them strided); copies as before otherwise.
        copy_free = self._arc3_copy_free_batch()
        torch.ops.vllm.qwen_gdn_attention_core(
            mixed_qkv,
            b if copy_free else b.contiguous(),
            a if copy_free else a.contiguous(),
            core_attn_out,
            layer_name=_encode_layer_name(self.prefix),
        )

        # ============================================================
        # Part 3: Output Projection
        # ============================================================
        if copy_free:
            normed = self._arc3_gated_norm_grouped(core_attn_out, z)
            if normed is not None:
                output, _ = self.out_proj(normed)
                return output
        return self._output_projection(core_attn_out, z)
''',
                    ),
                    (
                        r'''        assert isinstance(attn_metadata, GDNAttentionMetadata)

        if (
            self.enable_packed_recurrent_decode
''',
                        r'''        assert isinstance(attn_metadata, GDNAttentionMetadata)

        # arcagi3 runtime_patches gdn-copy-free: b/a may arrive as views only for a
        # pure-decode RecoverSSM batch; every other batch gets its contiguous copies.
        recover_only = self._arc3_copy_free(attn_metadata)
        if not recover_only:
            b = b.contiguous()
            a = a.contiguous()

        if (
            self.enable_packed_recurrent_decode
''',
                    ),
                    (
                        r'''        query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(mixed_qkv_spec)
''',
                        r'''        if recover_only:
            # views of the convolved rows (the conv1d update wrote them in place)
            qk_dim = self.key_dim // self.tp_size
            num_spec_tokens = mixed_qkv_spec.shape[0]
            query_spec = mixed_qkv_spec[:, :qk_dim].view(
                1, num_spec_tokens, -1, self.head_k_dim
            )
            key_spec = mixed_qkv_spec[:, qk_dim : 2 * qk_dim].view(
                1, num_spec_tokens, -1, self.head_k_dim
            )
            value_spec = mixed_qkv_spec[:, 2 * qk_dim :].view(
                1, num_spec_tokens, -1, self.head_v_dim
            )
        else:
            query_spec, key_spec, value_spec = self.rearrange_mixed_qkv(
                mixed_qkv_spec
            )
''',
                    ),
                    (
                        r'''                records=self.recoverssm_records,
            )
        elif spec_sequence_masks is not None:
''',
                        r'''                records=self.recoverssm_records,
                out=(
                    core_attn_out[:num_actual_tokens].unsqueeze(0)
                    if recover_only
                    else None
                ),
            )
        elif spec_sequence_masks is not None:
''',
                    ),
                    (
                        r'''        elif spec_sequence_masks is not None:
            core_attn_out[:num_actual_tokens] = core_attn_out_spec.squeeze(0)
''',
                        r'''        elif spec_sequence_masks is not None:
            if not recover_only:  # (the verify wrote core_attn_out itself)
                core_attn_out[:num_actual_tokens] = core_attn_out_spec.squeeze(0)
''',
                    ),
                ],
            },
        ],
    },
    {
        "id": "hc-mix-fused",
        "default": False,
        "why": (
            "Every HyperConnection mix (96 per decode cycle: attn + mlp of 48 layers) ran 5 "
            "launches at the decode row counts: the down+inject split-K GEMM "
            "(compute_partial_gemm + reduce_partial_gemm), _hc_silu, the up GEMM "
            "(compute_partial_gemm, 1 split) and _hc_gate_mix. Now 3: the same split-K "
            "partial GEMM, one reduce kernel that also applies the silu to the first "
            "lora_rank columns (from the bf16-rounded sum, as _hc_silu read it), and one up "
            "GEMM whose 4 stream tiles feed the gated mean in its epilogue (bf16-rounded gate "
            "logits, streams summed in order, / HC) - the same tl.dot K-chunks (BLOCK_INNER "
            "64, 1 split; 16-column tiles), so block_input and the injection logits are "
            "bit-identical (checked on the real HC weights of all 48 layers). Only when the "
            "overlay's SM120 GEMMs serve both projections at these rows (M in GEMM_ROWS, "
            "Arc3Sm120LinearMethod on both, BF16 contiguous, no bias, hc_count 4, the up plan "
            "(64, 64, 1, 64), use_combine, not VLLM_BATCH_INVARIANT); otherwise the old "
            "launches. Kernel-level: 17.35 -> 15.48 us per mix with a cold xn, ~126 us per "
            "cycle with the server's L2-hot xn."
        ),
        "files": [
            {
                "file": "vllm/models/qwen4_exp/nvidia/arc3_sm120_gemm.py",
                "edits": [
                    (
                        r'''        installed,
    )

    return installed
''',
                        r'''        installed,
    )

    return installed


# arcagi3 runtime_patches hc-mix-fused: GatedResidual's down GEMM -> silu -> up GEMM ->
# gate mix in 3 launches instead of 5, bit-identical to the unfused kernels.
@triton.jit
def hc_reduce_silu(
    partials,
    output,
    lora_out,
    ELEMENTS: tl.constexpr,
    SPLITS: tl.constexpr,
    COLUMNS: tl.constexpr,
    LORA: tl.constexpr,
    HC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # reduce_partial_gemm, plus ops.hc._hc_silu on the first LORA columns of each row
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    accumulator = tl.full((BLOCK,), 0, tl.float32)
    for split_index in range(SPLITS):
        accumulator += tl.load(
            partials + split_index * ELEMENTS + offsets, offsets < ELEMENTS, 0
        )
    tl.store(output + offsets, accumulator, offsets < ELEMENTS)
    row = offsets // COLUMNS
    column = offsets % COLUMNS
    x = accumulator.to(output.dtype.element_ty).to(tl.float32) / HC
    y = x * tl.sigmoid(x)
    tl.store(lora_out + row * LORA + column, y, (offsets < ELEMENTS) & (column < LORA))


@triton.jit
def hc_up_gate_mix(
    lora,
    weights,
    xn,
    out,
    ROWS: tl.constexpr,
    INNER: tl.constexpr,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
    BLOCK_INNER: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    # compute_partial_gemm (1 split) for the 4 stream tiles of the up GEMM, rounded to
    # OUT_DTYPE, then ops.hc._hc_gate_mix's gated mean over the streams in stream order
    tl.static_assert(HC == 4)
    row_indices = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    inner_columns = tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    row_mask = row_indices < ROWS
    column_mask = inner_columns < HC_DIM
    a0 = tl.full((BLOCK_ROWS, BLOCK_COLUMNS), 0, tl.float32)
    a1 = tl.full((BLOCK_ROWS, BLOCK_COLUMNS), 0, tl.float32)
    a2 = tl.full((BLOCK_ROWS, BLOCK_COLUMNS), 0, tl.float32)
    a3 = tl.full((BLOCK_ROWS, BLOCK_COLUMNS), 0, tl.float32)
    for chunk in range(tl.cdiv(INNER, BLOCK_INNER)):
        positions = chunk * BLOCK_INNER + tl.arange(0, BLOCK_INNER)
        input_values = tl.load(
            lora + row_indices[:, None] * INNER + positions[None, :],
            row_mask[:, None] & (positions[None, :] < INNER),
            0,
        )
        weight_mask = column_mask[None, :] & (positions[:, None] < INNER)
        w0 = tl.load(
            weights + (0 * HC_DIM + inner_columns)[None, :] * INNER + positions[:, None],
            weight_mask,
            0,
        )
        w1 = tl.load(
            weights + (1 * HC_DIM + inner_columns)[None, :] * INNER + positions[:, None],
            weight_mask,
            0,
        )
        w2 = tl.load(
            weights + (2 * HC_DIM + inner_columns)[None, :] * INNER + positions[:, None],
            weight_mask,
            0,
        )
        w3 = tl.load(
            weights + (3 * HC_DIM + inner_columns)[None, :] * INNER + positions[:, None],
            weight_mask,
            0,
        )
        a0 = tl.dot(input_values, w0, a0)
        a1 = tl.dot(input_values, w1, a1)
        a2 = tl.dot(input_values, w2, a2)
        a3 = tl.dot(input_values, w3, a3)
    x_mask = row_mask[:, None] & column_mask[None, :]
    x_base = xn + row_indices[:, None] * (HC * HC_DIM) + inner_columns[None, :]
    mix = tl.zeros((BLOCK_ROWS, BLOCK_COLUMNS), tl.float32)
    mix += tl.sigmoid(a0.to(OUT_DTYPE).to(tl.float32)) * tl.load(
        x_base + 0 * HC_DIM, x_mask, 0.0
    ).to(tl.float32)
    mix += tl.sigmoid(a1.to(OUT_DTYPE).to(tl.float32)) * tl.load(
        x_base + 1 * HC_DIM, x_mask, 0.0
    ).to(tl.float32)
    mix += tl.sigmoid(a2.to(OUT_DTYPE).to(tl.float32)) * tl.load(
        x_base + 2 * HC_DIM, x_mask, 0.0
    ).to(tl.float32)
    mix += tl.sigmoid(a3.to(OUT_DTYPE).to(tl.float32)) * tl.load(
        x_base + 3 * HC_DIM, x_mask, 0.0
    ).to(tl.float32)
    mix /= HC
    tl.store(
        out + row_indices[:, None] * HC_DIM + inner_columns[None, :], mix, x_mask
    )


def arc3_hc_mix(hc, xn):
    """GatedResidual's mix tail from xn: (block_input, injection logits), or None.

    None (run the old launches) unless the SM120 GEMMs serve both projections
    of ``hc`` at these rows exactly as Arc3Sm120LinearMethod.apply would.
    """
    if envs.VLLM_BATCH_INVARIANT or not getattr(hc, "use_combine", False):
        return None
    down = hc.input_mix_weight_down_block_inject
    up = hc.input_mix_weight_up
    down_method = getattr(down, "quant_method", None)
    up_method = getattr(up, "quant_method", None)
    if not (
        isinstance(down_method, Arc3Sm120LinearMethod)
        and isinstance(up_method, Arc3Sm120LinearMethod)
    ):
        return None
    hc_count, lora_rank = hc.hc_count, hc.lora_rank
    down_weight, up_weight = down.weight, up.weight
    block_columns, block_inner, splits, block_rows = down_method.arc3_plan
    if (
        hc_count != 4
        or xn.ndim != 2
        or xn.shape[0] not in GEMM_ROWS
        or xn.dtype != torch.bfloat16
        or not xn.is_cuda
        or not xn.is_contiguous()
        or tuple(down_weight.shape) != down_method.arc3_shape
        or tuple(up_weight.shape) != up_method.arc3_shape
        or xn.shape[1] != down_weight.shape[1]
        or tuple(up_weight.shape) != (xn.shape[1], lora_rank)
        or down_weight.shape[0] < lora_rank + hc_count
        or down_weight.dtype != torch.bfloat16
        or up_weight.dtype != torch.bfloat16
        or not down_weight.is_contiguous()
        or not up_weight.is_contiguous()
        or down_weight.device != xn.device
        or up_weight.device != xn.device
        or getattr(down, "bias", None) is not None
        or getattr(up, "bias", None) is not None
        or splits == 1
        or tuple(up_method.arc3_plan[1:]) != (64, 1, 64)
    ):
        return None
    rows, inner = xn.shape
    columns = down_weight.shape[0]
    hc_dim = inner // hc_count
    partials = torch.empty(
        (splits, rows, columns), device=xn.device, dtype=torch.float32
    )
    compute_partial_gemm[
        (triton.cdiv(rows, block_rows), triton.cdiv(columns, block_columns), splits)
    ](
        xn,
        down_weight,
        partials,
        rows,
        columns,
        inner,
        block_rows,
        block_columns,
        block_inner,
        splits,
        num_warps=4,
    )
    down_out = torch.empty((rows, columns), device=xn.device, dtype=xn.dtype)
    lora = torch.empty((rows, lora_rank), device=xn.device, dtype=xn.dtype)
    hc_reduce_silu[(triton.cdiv(rows * columns, 256),)](
        partials, down_out, lora, rows * columns, splits, columns, lora_rank, hc_count, 256
    )
    block_input = torch.empty((rows, hc_dim), device=xn.device, dtype=xn.dtype)
    hc_up_gate_mix[(triton.cdiv(rows, 64), triton.cdiv(hc_dim, 16))](
        lora,
        up_weight,
        xn,
        block_input,
        rows,
        lora_rank,
        hc_dim,
        hc_count,
        64,
        16,
        64,
        tl.bfloat16,
        num_warps=4,
    )

    return block_input, down_out[:, lora_rank : lora_rank + hc_count]
''',
                    ),
                ],
            },
            {
                "file": "vllm/models/qwen4_exp/nvidia/hyperconnection.py",
                "edits": [
                    (
                        r'''    hc_gate_mix,
    hc_silu,
)
''',
                        r'''    hc_gate_mix,
    hc_silu,
)
from .arc3_sm120_gemm import arc3_hc_mix  # arcagi3 runtime_patches hc-mix-fused
''',
                    ),
                    (
                        r'''        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )
''',
                        r'''        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )
        fused = arc3_hc_mix(self, xn)  # arcagi3 runtime_patches hc-mix-fused
        if fused is not None:
            return hidden_states, fused[0], fused[1]
''',
                    ),
                    (
                        r'''            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )
''',
                        r'''            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )
        fused = arc3_hc_mix(self, xn)  # arcagi3 runtime_patches hc-mix-fused
        if fused is not None:
            return hidden_states, fused[0], fused[1]
''',
                    ),
                ],
            },
        ],
    },
    {
        "id": "aux-stream-proj",
        "default": False,
        "why": (
            "The GDN layer's in_proj_ba (96x2560 BF16, overlay split-K GEMM + reduce, ~3.9 us) "
            "and the QSA layer's indexer.index_qk_proj (640x2560, ~6 us) only read the block "
            "input, but ran on the main stream next to the big FP8 input projection (qkvz / "
            "qkv), adding their time to the critical path of 36 + 12 layers. They now run on "
            "vLLM's aux stream (the one the MoE shared experts use, never at the same time: "
            "the shared chain is joined inside the MoE layer) between a fork event recorded "
            "on the current stream before the FP8 projection and a join the current stream "
            "waits on before the first consumer (GDN: right after in_proj_qkvz; QSA: before "
            "the _run_qsa eager break, so no graph segment ends with the side stream "
            "unjoined). Same kernels on the same inputs: outputs identical. Per-layer event "
            "pairs are created once; without an aux stream, under torch.compile, or above "
            "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD tokens (as the shared experts) the "
            "old sequential code runs. Kernel-level: -2.98 us per GDN layer, -2.83 us per "
            "QSA layer (~0.14-0.16 ms per decode cycle)."
        ),
        "files": [
            {
                "file": "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
                "edits": [
                    (
                        r'''from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
''',
                        r'''from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.utils.torch_utils import aux_stream as _arc3_aux_stream
from vllm.utils.torch_utils import current_stream as _arc3_current_stream
''',
                    ),
                    (
                        r'''        self.recoverssm_records = self._allocate_recoverssm_records(vllm_config)
''',
                        r'''        self.recoverssm_records = self._allocate_recoverssm_records(vllm_config)
        # arcagi3 runtime_patches aux-stream-proj: this layer's fork/join events
        self._arc3_proj_events = (
            (torch.cuda.Event(), torch.cuda.Event())
            if current_platform.is_cuda()
            else None
        )
''',
                    ),
                    (
                        r'''    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self._forward_method(hidden_states)
''',
                        r'''    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self._forward_method(hidden_states)

    def _arc3_input_projections(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """arcagi3 runtime_patches aux-stream-proj: in_proj_ba on the aux stream
        under the FP8 in_proj_qkvz (same kernels, same inputs)."""
        stream = _arc3_aux_stream()
        events = getattr(self, "_arc3_proj_events", None)
        if (
            stream is None
            or events is None
            or torch.compiler.is_compiling()
            or hidden_states.shape[0] > envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
        ):
            mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
            ba, _ = self.in_proj_ba(hidden_states)
            return mixed_qkvz, ba
        fork, join = events
        main = _arc3_current_stream()
        fork.record(main)
        with torch.cuda.stream(stream):
            stream.wait_event(fork)
            ba, _ = self.in_proj_ba(hidden_states)
            join.record(stream)
        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
        main.wait_event(join)
        return mixed_qkvz, ba
''',
                    ),
                    (
                        r'''        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)

        use_fused_gdn_decode = (
''',
                        r'''        mixed_qkvz, ba = self._arc3_input_projections(hidden_states)

        use_fused_gdn_decode = (
''',
                    ),
                ],
            },
            {
                "file": "vllm/models/qwen4_exp/nvidia/qsa.py",
                "edits": [
                    (
                        r'''        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
''',
                        r'''        # arcagi3 runtime_patches aux-stream-proj: the indexer projection on the
        # aux stream under the FP8 qkv_proj, joined before the _run_qsa break
        side = self._arc3_fork_index_proj(hidden_states)
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
''',
                    ),
                    (
                        r'''        # Keep the index projection outside the eager break.
        projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
        self._run_qsa(
''',
                        r'''        # Keep the index projection outside the eager break.
        if side is None:
            projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
        else:
            projected_qk, join = side
            _arc3_current_stream().wait_event(join)
        self._run_qsa(
''',
                    ),
                    (
                        r'''        flat_output = attn_output.view(num_tokens, -1)
        output, _ = self.o_proj(flat_output)
        return output
''',
                        r'''        flat_output = attn_output.view(num_tokens, -1)
        output, _ = self.o_proj(flat_output)
        return output

    def _arc3_fork_index_proj(self, hidden_states: torch.Tensor):
        """arcagi3 runtime_patches aux-stream-proj: start index_qk_proj on the aux
        stream; returns (projected_qk, join event), or None for the old order."""
        from vllm import envs
        from vllm.utils.torch_utils import aux_stream

        stream = aux_stream()
        if (
            stream is None
            or torch.compiler.is_compiling()
            or hidden_states.shape[0] > envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
        ):
            return None
        events = getattr(self, "_arc3_proj_events", None)
        if events is None:
            events = (torch.cuda.Event(), torch.cuda.Event())
            self._arc3_proj_events = events
        fork, join = events
        fork.record(_arc3_current_stream())
        with torch.cuda.stream(stream):
            stream.wait_event(fork)
            projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
            join.record(stream)
        return projected_qk, join
''',
                    ),
                    (
                        r'''from vllm.utils.torch_utils import (
    kv_cache_dtype_str_to_dtype,
)
''',
                        r'''from vllm.utils.torch_utils import (
    kv_cache_dtype_str_to_dtype,
)
from vllm.utils.torch_utils import current_stream as _arc3_current_stream
''',
                    ),
                ],
            },
        ],
    },
    {
        "id": "shared-after-router",
        "default": False,
        "why": (
            "The MoE runner forked the shared-expert chain onto the aux stream before the "
            "router GEMM (mlp.gate, an overlay split-K GEMM), so the shared gate_up split-K "
            "GEMM overlapped 96% of the router GEMM, which is on the critical path (router "
            "GEMM -> top-k -> FlashInfer prep -> routed GEMMs): router GEMM start -> top-k "
            "end took 15.60 us with the shared chain forked first vs 10.11 us alone, 11.42 "
            "us with the fork after the router GEMM (real weights of 48 MoE layers, CUDA "
            "graph), ~4 us x 48 layers. The router GEMM is now issued first and the shared "
            "chain forked right after it (still before routed-expert dispatch; it is joined "
            "at the same place). Only the order and stream placement change: identical "
            "outputs. The shared chain then overlaps the top-k / FlashInfer prep / GEMM1 "
            "instead, which only an end-to-end screen can price."
        ),
        "file": "vllm/model_executor/layers/fused_moe/runner/moe_runner.py",
        "edits": [
            (
                r'''        # If using multi-stream overlap for shared experts, we must launch it
        # before routed expert dispatch.
        shared_experts_overlapping = False
        if self._shared_experts is not None:
            shared_experts_overlapping = self._shared_experts.maybe_forward_async(
                shared_experts_input
            )

        # If the Runner holds the gate, apply it after the stream sync,
        # so it can run overlapped with the
        # NOTE: in future PR, MoE runner will always hold the gate.
        if self.gate is not None:
            if self._fse_fuse_gate:
                self._maybe_fuse_gate_weights()
                router_logits = dispatch_unquantized_gemm()(
                    self, hidden_states, self._combined_gate_weight, None
                )
            else:
                router_logits, _ = self.gate(hidden_states)
''',
                r'''        # arcagi3 runtime_patches shared-after-router: the router GEMM first, then
        # the shared experts forked onto the aux stream (still before routed expert
        # dispatch), so the shared gate_up GEMM no longer competes with the router
        # GEMM on the critical path.
        # NOTE: in future PR, MoE runner will always hold the gate.
        if self.gate is not None:
            if self._fse_fuse_gate:
                self._maybe_fuse_gate_weights()
                router_logits = dispatch_unquantized_gemm()(
                    self, hidden_states, self._combined_gate_weight, None
                )
            else:
                router_logits, _ = self.gate(hidden_states)

        # If using multi-stream overlap for shared experts, we must launch it
        # before routed expert dispatch.
        shared_experts_overlapping = False
        if self._shared_experts is not None:
            shared_experts_overlapping = self._shared_experts.maybe_forward_async(
                shared_experts_input
            )
''',
            ),
        ],
    },
{
    "id": "arc3-sm120-fp8-gemm",
    "default": False,  # opt in: RUNTIME_PATCHES=b12x-shared-workspace,arc3-sm120-fp8-gemm
    "why": (
        "The 96 FP8 W8A8 projections of a decode step (GDN in_proj_qkvz [16384, 2560] and "
        "out_proj [2560, 6144], attention qkv_proj [13312, 2560] and o_proj [2560, 6144]) ran "
        "cutlass_scaled_mm, whose SM120 M <= 64 config is a 64x64 tile with the full K per CTA "
        "(40 CTAs for the output projections on 188 SMs). At M <= 64 they now run a Triton FP8 "
        "GEMM planned per (M, N, K) on RTX PRO 6000 Max-Q, bit-identical to cutlass (SPLITS 1: "
        "same K order, same epilogue). Decode-step emulation on the real weights at 1.93 GHz: "
        "the 96 projections 2486 -> 2226 us at M=56 (-260 us), -295..-356 us at M=40..52, -239 "
        "us at M=14. See arc3/scratch/fp8-dense-gemm."
    ),
    "file": "vllm/models/qwen4_exp/nvidia/arc3_sm120_gemm.py",
    "edits": [
        (
            '''from vllm.platforms import current_platform
''',
            '''from vllm.platforms import current_platform
from vllm.model_executor.kernels.linear.scaled_mm.cutlass import (
    CutlassFP8ScaledMMLinearKernel,
)
''',
        ),
        (
            '''def install_sm120_projections(decoder, vllm_config, prefix):
    enabled = os.environ.get("VLLM_ARC3_SM120_GEMM", "1")
''',
            '''# ---- ARC3 SM120 FP8 W8A8 projections (arcagi3 runtime_patches: arc3-sm120-fp8-gemm) ----------
# The compressed-tensors FP8 projections (FP8 E4M3 weight with a per-output-channel FP32 scale,
# activation quantized per token by QuantFP8, BF16 out) run vLLM's cutlass_scaled_mm, whose SM120
# config at M <= 64 puts one 64x64 tile with the full K on each CTA: 40 CTAs on 188 SMs for the
# [2560, 6144] output projections, 1.36 / 1.1 waves for the [16384, 2560] / [13312, 2560] input
# projections. At the decode row counts (M <= 64) these shapes run arc3_fp8_gemm below instead,
# with the same math and the same epilogue, out = bf16(scale_a[m] * (scale_b[n] * acc)).
# SPLITS == 1 plans accumulate over K in the same order as cutlass and are bit-identical to it.
# SPLITS > 1 plans (one launch; the last split of a tile adds the fp32 partials in fixed order,
# deterministic) differ from cutlass by 1 BF16 ulp on ~0.02% of the outputs.
# Other shapes, M > 64, a bias or other scale layouts keep cutlass_scaled_mm.
# Set VLLM_ARC3_SM120_FP8_GEMM=0 before server startup to keep cutlass for everything.

# (N, K) -> ((max rows, (BLOCK_N, BLOCK_K, SPLITS, num_warps, num_stages, SWAP)), ...), ascending
# rows; BLOCK_M is 16 / 32 / 64 for M <= 16 / 32 / 64.
ARC3_FP8_PLANS = {
    (16384, 2560): (
        (16, (32, 128, 1, 4, 4, 1)),
        (32, (128, 256, 1, 4, 3, 1)),
        (64, (128, 128, 1, 4, 4, 1)),
    ),
    (13312, 2560): (
        (16, (32, 128, 1, 4, 4, 1)),
        (32, (128, 256, 1, 4, 3, 1)),
        (64, (128, 128, 1, 4, 4, 1)),
    ),
    (2560, 6144): (
        (16, (32, 512, 1, 2, 4, 0)),
        (32, (32, 512, 1, 4, 4, 0)),
        (64, (32, 512, 1, 4, 3, 0)),
    ),
}


@triton.jit
def arc3_fp8_gemm(
    x,
    w,
    x_scale,
    w_scale,
    out,
    partials,
    counters,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLITS: tl.constexpr,
    SWAP: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_m = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    K_PER: tl.constexpr = K // SPLITS
    m_ok = rm < M
    if SWAP:
        # the weight tile is the MMA's A operand (BLOCK_N rows), x^T the B operand
        x_ptrs = x + rm[None, :] * K + (pid_s * K_PER + rk)[:, None]
        w_ptrs = w + rn[:, None] * K + (pid_s * K_PER + rk)[None, :]
        acc_t = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for _ in range(K_PER // BLOCK_K):
            b = tl.load(w_ptrs)
            a = tl.load(x_ptrs, mask=m_ok[None, :], other=0.0)
            acc_t = tl.dot(b, a, acc_t)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K
        acc = tl.trans(acc_t)
    else:
        x_ptrs = x + rm[:, None] * K + (pid_s * K_PER + rk)[None, :]
        w_ptrs = w + rn[None, :] * K + (pid_s * K_PER + rk)[:, None]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(K_PER // BLOCK_K):
            a = tl.load(x_ptrs, mask=m_ok[:, None], other=0.0)
            b = tl.load(w_ptrs)
            acc = tl.dot(a, b, acc)
            x_ptrs += BLOCK_K
            w_ptrs += BLOCK_K
    mask = m_ok[:, None] & (rn[None, :] < N)
    offs = rm[:, None] * N + rn[None, :]
    if SPLITS == 1:
        sb = tl.load(w_scale + rn)
        sa = tl.load(x_scale + rm, mask=m_ok, other=0.0)
        res = sa[:, None] * (sb[None, :] * acc)
        tl.store(out + offs, res.to(out.dtype.element_ty), mask=mask)
    else:
        tl.store(partials + pid_s * M * N + offs, acc, mask=mask)
        tl.debug_barrier()
        tile = pid_m * tl.num_programs(0) + pid_n
        ticket = tl.atomic_add(counters + tile, 1, sem="acq_rel", scope="gpu")
        if ticket == SPLITS - 1:
            total = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for s in tl.static_range(SPLITS):
                total += tl.load(
                    partials + s * M * N + offs, mask=mask, other=0.0, cache_modifier=".cg"
                )
            sb = tl.load(w_scale + rn)
            sa = tl.load(x_scale + rm, mask=m_ok, other=0.0)
            res = sa[:, None] * (sb[None, :] * total)
            tl.store(out + offs, res.to(out.dtype.element_ty), mask=mask)
            # re-arm the tile's counter for the next launch (CUDA graph replays)
            tl.atomic_xchg(counters + tile, 0, sem="relaxed", scope="gpu")


ARC3_FP8_COUNTERS: dict = {}


def arc3_fp8_plan(rows: int, columns: int, inner: int):
    for max_rows, plan in ARC3_FP8_PLANS.get((columns, inner), ()):
        if rows <= max_rows:
            return plan
    return None


def arc3_fp8_scaled_mm(
    a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor
) -> torch.Tensor:
    """a [M, K] fp8 row-major, b [K, N] fp8 column-major (layer.weight), scale_a [M, 1] and
    scale_b [N, 1] fp32; BF16 [M, N] out. Planned (M, N, K) only (see arc3_fp8_applies)."""
    rows, inner = a.shape
    columns = b.shape[1]
    block_n, block_k, splits, num_warps, num_stages, swap = arc3_fp8_plan(rows, columns, inner)
    block_m = 16 if rows <= 16 else 32 if rows <= 32 else 64
    grid = (columns // block_n, splits, triton.cdiv(rows, block_m))
    out = torch.empty((rows, columns), dtype=torch.bfloat16, device=a.device)
    if splits == 1:
        partials = counters = out
    else:
        partials = torch.empty((splits, rows, columns), dtype=torch.float32, device=a.device)
        # zeroed once; every launch leaves them zeroed (the projections run one after another
        # on the model's stream)
        counters = ARC3_FP8_COUNTERS.get(a.device)
        if counters is None:
            counters = torch.zeros(4096, dtype=torch.int32, device=a.device)
            ARC3_FP8_COUNTERS[a.device] = counters
        assert grid[0] * grid[2] <= counters.numel()
    arc3_fp8_gemm[grid](
        a,
        b.t(),
        scale_a,
        scale_b,
        out,
        partials,
        counters,
        rows,
        columns,
        inner,
        block_m,
        block_n,
        block_k,
        splits,
        bool(swap),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def arc3_fp8_applies(a, b, out_dtype, scale_a, scale_b, bias) -> bool:
    rows, inner = a.shape if a.dim() == 2 else (0, 0)
    return (
        bias is None
        and out_dtype == torch.bfloat16
        and a.dim() == 2
        and rows > 0
        and a.dtype == torch.float8_e4m3fn
        and b.dtype == torch.float8_e4m3fn
        and a.stride(1) == 1
        and a.stride(0) == inner
        and b.shape[0] == inner
        and b.stride(0) == 1
        and b.stride(1) == inner
        and scale_a.dtype == torch.float32
        and scale_b.dtype == torch.float32
        and scale_a.numel() == rows
        and scale_b.numel() == b.shape[1]
        and scale_a.is_contiguous()
        and scale_b.is_contiguous()
        and arc3_fp8_plan(rows, b.shape[1], inner) is not None
    )


class Arc3Sm120Fp8ScaledMMKernel(CutlassFP8ScaledMMLinearKernel):
    """CutlassFP8ScaledMMLinearKernel; the planned decode (M, N, K) run arc3_fp8_gemm."""

    def apply_scaled_mm(self, *, A, B, out_dtype, As, Bs, bias, output_shape):
        if self.logical_output_size == B.shape[1] and arc3_fp8_applies(
            A, B, out_dtype, As, Bs, bias
        ):
            # (the NVIDIA Qwen4Exp model runs eager + CUDA graphs, like Arc3Sm120LinearMethod)
            output = arc3_fp8_scaled_mm(A, B, As, Bs)
            return output.view(*output_shape[:-1], B.shape[1])
        return super().apply_scaled_mm(
            A=A,
            B=B,
            out_dtype=out_dtype,
            As=As,
            Bs=Bs,
            bias=bias,
            output_shape=output_shape,
        )


def install_sm120_fp8_projections(decoder, vllm_config, prefix):
    enabled = os.environ.get("VLLM_ARC3_SM120_FP8_GEMM", "1")
    if enabled not in ("0", "1"):
        raise ValueError("VLLM_ARC3_SM120_FP8_GEMM must be 0 or 1")
    parallel = vllm_config.parallel_config
    if (
        enabled == "0"
        or envs.VLLM_BATCH_INVARIANT
        or parallel.tensor_parallel_size != 1
        or not current_platform.is_cuda()
        or current_platform.get_device_capability() != (12, 0)
    ):
        return 0
    installed = 0
    for _, layer in decoder.named_modules():
        kernel = getattr(getattr(layer, "scheme", None), "fp8_linear", None)
        weight = getattr(layer, "weight", None)
        if (
            type(kernel) is not CutlassFP8ScaledMMLinearKernel
            or weight is None
            or weight.dim() != 2
            # [N, K] here: process_weights_after_loading transposes it later
            or tuple(weight.shape) not in ARC3_FP8_PLANS
        ):
            continue
        kernel.__class__ = Arc3Sm120Fp8ScaledMMKernel
        installed += 1
    logger.info_once(
        "ARC3 SM120 FP8 GEMM enabled for M <= 64 on %s; first decoder installs %d "
        "projections; set VLLM_ARC3_SM120_FP8_GEMM=0 before startup for cutlass_scaled_mm",
        ", ".join(f"{n}x{k}" for n, k in sorted(ARC3_FP8_PLANS)),
        installed,
    )
    return installed


def install_sm120_projections(decoder, vllm_config, prefix):
    install_sm120_fp8_projections(decoder, vllm_config, prefix)
    enabled = os.environ.get("VLLM_ARC3_SM120_GEMM", "1")
''',
        ),
    ],
},
    {
        "id": "qsa-fused-prepare",
        "default": False,
        "why": (
            "vllm#57097 (merged upstream 2026-10-01, after our e9757321 base): one Triton "
            "launch per QSA layer call does the indexer prepare, the main attention's "
            "QK-norm/RoPE/gate and the main K/V cache write (3 launches before: "
            "qsa_pre_indexer, _project_qkv_gate's fused norm/rope/gate, do_kv_cache_update). "
            "The PR's ops/qsa_prepare.py replaces ops/qsa_pre_indexer.py in place (same "
            "file name, nothing else imports it). Only when the attention uses the fused "
            "qk-norm/rope/gate and the indexer the fused pre-indexer, as upstream."
        ),
        "files": [
            {
                "file": "vllm/models/qwen4_exp/nvidia/indexer_qsa.py",
                "edits": [
                    (
                        r'''from typing import cast
''',
                        r'''from typing import TYPE_CHECKING, cast
''',
                    ),
                    (
                        r'''from .ops.qsa_pre_indexer import qsa_pre_indexer
''',
                        r'''from .ops.qsa_pre_indexer import qsa_prepare

if TYPE_CHECKING:
    from .qsa import Qwen4ExpQSAAttention
''',
                    ),
                    (
                        r'''    ) -> torch.Tensor:
''',
                        r'''        *,
        attn: "Qwen4ExpQSAAttention",
        qkv: torch.Tensor | None = None,
        slot_mapping: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
''',
                    ),
                    (
                        r'''        index).
        """
''',
                        r'''        index).

        With ``attn.use_fused_qsa_prepare``, the same launch also writes
        ``attn``'s K/V into ``attn.kv_cache`` at ``slot_mapping`` and prepares
        its Q and gate from ``qkv``, returned as the second element (None
        otherwise). ``qkv`` and ``slot_mapping`` are only read in that mode.
        """
''',
                    ),
                    (
                        r'''            if self.skip_topk and out is not None:
                return out
            result = torch.full(
''',
                        r'''            if self.skip_topk and out is not None:
                return out, None
            result = torch.full(
''',
                    ),
                    (
                        r'''                return out
            return result
''',
                        r'''                return out, None
            return result, None
''',
                    ),
                    (
                        r'''        if self.use_fused_pre_indexer:
''',
                        r'''        main_outputs: tuple[torch.Tensor, torch.Tensor] | None = None
        if attn.use_fused_qsa_prepare:
            if qkv is None or slot_mapping is None:
                raise ValueError("fused QSA prepare requires qkv and slot_mapping")
''',
                    ),
                    (
                        r'''            qsa_pre_indexer(
''',
                        r'''            main_kv_cache = attn.kv_cache.transpose(1, 2)
            if attn.kv_cache_dtype in ("fp8", "fp8_e4m3"):
                main_kv_cache = main_kv_cache.view(torch.float8_e4m3fn)
            main_outputs = qsa_prepare(
''',
                    ),
                    (
                        r'''                ),
            )
''',
                        r'''                ),
                main_qkv=qkv[:num_tokens],
                main_q_norm_weight=attn.q_norm.weight,
                main_k_norm_weight=attn.k_norm.weight,
                main_eps=attn.q_norm.variance_epsilon,
                main_kv_cache=main_kv_cache,
                main_slot_mapping=slot_mapping[:num_tokens],
                main_k_scale=attn._k_scale_float,
                main_v_scale=attn._v_scale_float,
            )
''',
                    ),
                    (
                        r'''                raise RuntimeError("QSA top-k reuse requires an output buffer")
            return out

''',
                        r'''                raise RuntimeError("QSA top-k reuse requires an output buffer")
            return out, main_outputs

''',
                    ),
                    (
                        r'''        )
        return out

''',
                        r'''        )
        return out, main_outputs

''',
                    ),
                ],
            },
            {
                "file": "vllm/models/qwen4_exp/nvidia/qsa.py",
                "edits": [
                    (
                        r'''        )
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
''',
                        r'''        )
        # One launch does the indexer prepare, the main QK-norm/RoPE/gate and
        # the main K/V cache write (see QSAIndexer.forward); otherwise all of
        # them take the separate kernels.
        self.use_fused_qsa_prepare = (
            self.use_fused_qk_norm_rope_gate and self.indexer.use_fused_pre_indexer
        )
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
''',
                    ),
                    (
                        r'''        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
''',
                        r'''        positions: torch.Tensor,
        query: torch.Tensor | None,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        output: torch.Tensor,
''',
                    ),
                    (
                        r'''        output: torch.Tensor,
        output_gate: torch.Tensor,
    ) -> None:
''',
                        r'''        output: torch.Tensor,
        output_gate: torch.Tensor | None,
        qkv: torch.Tensor,
    ) -> None:
''',
                    ),
                    (
                        r'''    ) -> None:
        metadata = get_forward_context().attn_metadata
''',
                        r'''    ) -> None:
        # query/key/value/output_gate are None when the fused prepare runs
        # inside the indexer launch.
        metadata = get_forward_context().attn_metadata
''',
                    ),
                    (
                        r'''        selected = self.indexer(
''',
                        r'''        selected, main_outputs = self.indexer(
''',
                    ),
                    (
                        r'''            self.topk_indices_buffer[:num_tokens],
        )
''',
                        r'''            self.topk_indices_buffer[:num_tokens],
            attn=self,
            qkv=qkv,
            slot_mapping=main_metadata.slot_mapping,
        )
''',
                    ),
                    (
                        r'''        impl.do_kv_cache_update(
            self,
            key,
            value,
            self.kv_cache,
            main_metadata.slot_mapping,
        )
''',
                        r'''        if main_outputs is None:
            assert key is not None and value is not None
            impl.do_kv_cache_update(
                self,
                key,
                value,
                self.kv_cache,
                main_metadata.slot_mapping,
            )
        else:
            query, output_gate = main_outputs
        assert query is not None and output_gate is not None
''',
                    ),
                    (
                        r'''        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        assert gate is not None
        num_tokens = hidden_states.shape[0]
''',
                        r'''        qkv, _ = self.qkv_proj(hidden_states)
        num_tokens = hidden_states.shape[0]
''',
                    ),
                    (
                        r'''        query = q.view(num_tokens, self.num_heads, self.head_dim)
        key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        attn_output = torch.empty_like(query)
''',
                        r'''        if not self.use_fused_qsa_prepare:
            q, k, v, gate = self._project_qkv_gate(qkv, positions)
            assert gate is not None
            query = q.view(num_tokens, self.num_heads, self.head_dim)
            key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
            value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        else:
            # Norm/RoPE/gate and the K/V cache write happen inside _run_qsa.
            query = key = value = gate = None
        attn_output = qkv.new_empty(num_tokens, self.num_heads, self.head_dim)
''',
                    ),
                    (
                        r'''            gate,
        )
''',
                        r'''            gate,
            qkv,
        )
''',
                    ),
                ],
            },
            {
                "file": "vllm/models/qwen4_exp/nvidia/ops/qsa_pre_indexer.py",
                "edits": [
                    (
                        r'''"""Fused QSA pre-indexer kernel for Qwen4Exp."""
''',
                        r'''"""Fused QSA prepare kernel for Qwen4Exp."""
''',
                    ),
                    (
                        r'''
@triton.jit(
''',
                        r'''
@triton.jit
def _to_dst_dtype(x, dst, scale):
    """Round to BF16 like the unfused path, then scale for an FP8 destination."""
    out_ty = dst.dtype.element_ty
    x = x.to(tl.bfloat16)
    if out_ty == tl.float8e4nv:
        x = x.to(tl.float32) / scale
    return x.to(out_ty)


@triton.jit
def _store_rotated(dst, y, o1, o2, scale):
    """Store a normalized head whose first ``2 * len(o1)`` dims are rotated."""
    HALF: tl.constexpr = o1.shape[0]
    dims = tl.arange(0, y.shape[0])
    rot = tl.arange(0, HALF)
    tl.store(dst + dims, _to_dst_dtype(y, dst, scale), mask=dims >= 2 * HALF)
    tl.store(dst + rot, _to_dst_dtype(o1, dst, scale))
    tl.store(dst + HALF + rot, _to_dst_dtype(o2, dst, scale))


@triton.jit(
''',
                    ),
                    (
                        r'''def _qsa_pre_indexer_kernel(
''',
                        r'''def _qsa_prepare_kernel(
''',
                    ),
                    (
                        r'''    MROPE_H: tl.constexpr,
    MROPE_W: tl.constexpr,
):
    pid = tl.program_id(0)
''',
                        r'''    MROPE_H: tl.constexpr,
    MROPE_W: tl.constexpr,
    main_qkv_ptr,
    main_q_norm_weight_ptr,
    main_k_norm_weight_ptr,
    main_eps,
    main_q_out_ptr,
    main_gate_out_ptr,
    main_cache_ptr,
    main_cache_stride_block,
    main_cache_stride_token,
    main_cache_stride_head,
    main_slots_ptr,
    main_k_scale,
    main_v_scale,
    MAIN_HQ: tl.constexpr,
    MAIN_HK: tl.constexpr,
    MAIN_D: tl.constexpr,
    MAIN_PAGE_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
''',
                    ),
                    (
                        r'''    pid = tl.program_id(0)
    # K work occupies the first programs; the remaining programs tile Q. This
''',
                        r'''    pid = tl.program_id(0)
    num_index_work = num_k_work + tl.cdiv(num_tokens, TILE_T_Q) * tl.cdiv(HQ, TILE_H_Q)
    if pid >= num_index_work:
        # Main attention: one program per (token, Q or KV head) after the
        # indexer work. RoPE covers the first D // 2 dims, the width of the
        # shared cos/sin table.
        main_pid = pid - num_index_work
        token = main_pid // (MAIN_HQ + MAIN_HK)
        head = main_pid % (MAIN_HQ + MAIN_HK)
        HALF: tl.constexpr = D // 4
        dims = tl.arange(0, MAIN_D)
        rot = tl.arange(0, HALF)
        row = main_qkv_ptr + token * (2 * (MAIN_HQ + MAIN_HK) * MAIN_D)
        is_k = head >= MAIN_HQ
        kv_head = head - MAIN_HQ
        if is_k:
            src = row + (2 * MAIN_HQ + kv_head) * MAIN_D
            weight_ptr = main_k_norm_weight_ptr
        else:
            src = row + 2 * head * MAIN_D
            weight_ptr = main_q_norm_weight_ptr
        x = tl.load(src + dims).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / MAIN_D + main_eps)
        w = tl.load(weight_ptr + dims).to(tl.float32) + 1.0
        y = x * inv_rms * w
        x1 = tl.load(src + rot).to(tl.float32)
        x2 = tl.load(src + HALF + rot).to(tl.float32)
        w1 = tl.load(weight_ptr + rot).to(tl.float32) + 1.0
        w2 = tl.load(weight_ptr + HALF + rot).to(tl.float32) + 1.0
        x1 = (x1 * inv_rms * w1).to(tl.bfloat16).to(tl.float32)
        x2 = (x2 * inv_rms * w2).to(tl.bfloat16).to(tl.float32)
        pos = tl.load(pos_ptr + token * pos_stride_token).to(tl.int64)
        if IS_2D_POSITIONS:
            pos_h = tl.load(pos_ptr + pos_stride_axis + token * pos_stride_token)
            pos_w = tl.load(pos_ptr + 2 * pos_stride_axis + token * pos_stride_token)
            is_h = (rot % 3 == 1) & (rot < 3 * MROPE_H)
            is_w = (rot % 3 == 2) & (rot < 3 * MROPE_W)
            pos = tl.where(
                is_h, pos_h.to(tl.int64), tl.where(is_w, pos_w.to(tl.int64), pos)
            )
        cos = tl.load(cos_sin_ptr + pos * (D // 2) + rot).to(tl.float32)
        sin = tl.load(cos_sin_ptr + pos * (D // 2) + HALF + rot).to(tl.float32)
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        if is_k:
            slot = tl.load(main_slots_ptr + token).to(tl.int64)
            if slot >= 0:
                dst = (
                    main_cache_ptr
                    + (slot // MAIN_PAGE_SIZE) * main_cache_stride_block
                    + (slot % MAIN_PAGE_SIZE) * main_cache_stride_token
                    + kv_head * main_cache_stride_head
                )
                _store_rotated(dst, y, o1, o2, main_k_scale)
                v = tl.load(src + MAIN_HK * MAIN_D + dims)
                tl.store(dst + MAIN_D + dims, _to_dst_dtype(v, dst, main_v_scale))
        else:
            out = (token * MAIN_HQ + head) * MAIN_D
            _store_rotated(main_q_out_ptr + out, y, o1, o2, None)
            gate = tl.load(src + MAIN_D + dims)
            tl.store(main_gate_out_ptr + out + dims, gate)
        return
    # K work occupies the first programs; the remaining programs tile Q. This
''',
                    ),
                    (
                        r'''def qsa_pre_indexer(
''',
                        r'''def qsa_prepare(
''',
                    ),
                    (
                        r''') -> None:
    """Normalize Q, compress K, then update the circular raw state."""
''',
                        r'''    main_qkv: torch.Tensor,
    main_q_norm_weight: torch.Tensor,
    main_k_norm_weight: torch.Tensor,
    main_eps: float,
    main_kv_cache: torch.Tensor,
    main_slot_mapping: torch.Tensor,
    main_k_scale: float,
    main_v_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize Q, compress K, then update the circular raw state.

    Also prepares the main attention (QK-norm/RoPE, gate copy, K/V cache write)
    and returns its Q and gate.
    """
''',
                    ),
                    (
                        r'''    num_tokens = q.shape[0]
    if num_tokens == 0:
''',
                        r'''    num_tokens = q.shape[0]
    main_head_dim = main_kv_cache.shape[-1] // 2
    num_main_kv_heads = main_kv_cache.shape[2]
    num_main_q_heads = main_qkv.shape[1] // (2 * main_head_dim) - num_main_kv_heads
    main_q_out = main_qkv.new_empty(num_tokens, num_main_q_heads, main_head_dim)
    main_gate_out = torch.empty_like(main_q_out)
    if num_tokens == 0:
''',
                    ),
                    (
                        r'''    if num_tokens == 0:
        return
    num_q_heads, head_dim = q_out.shape[1:]
''',
                        r'''    if num_tokens == 0:
        return main_q_out, main_gate_out
    num_q_heads, head_dim = q_out.shape[1:]
''',
                    ),
                    (
                        r'''    assert len(section) == 3

''',
                        r'''    assert len(section) == 3
    qkv_width = 2 * (num_main_q_heads + num_main_kv_heads) * main_head_dim
    assert main_qkv.shape == (num_tokens, qkv_width) and main_qkv.is_contiguous()
    assert main_slot_mapping.shape == (num_tokens,)

''',
                    ),
                    (
                        r'''    _qsa_pre_indexer_kernel[(num_k_work + num_q_work,)](
''',
                        r'''    num_main_work = num_tokens * (num_main_q_heads + num_main_kv_heads)
    _qsa_prepare_kernel[(num_k_work + num_q_work + num_main_work,)](
''',
                    ),
                    (
                        r'''        MROPE_W=section[2],
        num_warps=1,
''',
                        r'''        MROPE_W=section[2],
        main_qkv_ptr=main_qkv,
        main_q_norm_weight_ptr=main_q_norm_weight,
        main_k_norm_weight_ptr=main_k_norm_weight,
        main_eps=main_eps,
        main_q_out_ptr=main_q_out,
        main_gate_out_ptr=main_gate_out,
        main_cache_ptr=main_kv_cache,
        main_cache_stride_block=main_kv_cache.stride(0),
        main_cache_stride_token=main_kv_cache.stride(1),
        main_cache_stride_head=main_kv_cache.stride(2),
        main_slots_ptr=main_slot_mapping,
        main_k_scale=main_k_scale,
        main_v_scale=main_v_scale,
        MAIN_HQ=num_main_q_heads,
        MAIN_HK=num_main_kv_heads,
        MAIN_D=main_head_dim,
        MAIN_PAGE_SIZE=main_kv_cache.shape[1],
        num_warps=1,
''',
                    ),
                    (
                        r'''        num_warps=1,
    )


''',
                        r'''        num_warps=1,
    )
    return main_q_out, main_gate_out


''',
                    ),
                    (
                        r'''__all__ = ["qsa_pre_indexer"]
''',
                        r'''__all__ = ["qsa_prepare"]  # (arcagi3: vllm#57097, file kept)
''',
                    ),
                ],
            },
        ],
    },
    {
        "id": "draft-head-fp8",
        "default": False,
        "why": (
            "The MTP draft-vocabulary head (the 32k-row slice of the LM head, 164 MB BF16) is read "
            "3x per decode cycle by the draft steps at M <= 14, ~119 us each at ~1.4 TB/s. Now "
            "E4M3 rows with a per-row FP32 scale (amax / 448), read by a W8A16 Triton GEMM "
            "(the tile converted to BF16 for tl.dot, the scale applied to the FP32 sum, BF16 "
            "logits as before), then the same argmax + id map. Half the bytes; the BF16 copy is "
            "dropped (82 MB more for the KV cache). Only the drafts can change (argmax ties "
            "under FP8 rounding); verification keeps the full BF16 target head, so the target "
            "outputs do not. VLLM_ARC3_DRAFT_HEAD_FP8=0 keeps the BF16 head."
        ),
        "file": "vllm/models/qwen4_exp/nvidia/mtp.py",
        "edits": [
            (
                r'''class Qwen4ExpDraftVocabHead(nn.Module):
''',
                r'''# arcagi3 runtime_patches draft-head-fp8: the draft head's rows in E4M3 + per-row scale
ARC3_DRAFT_HEAD_PLAN = (64, 128, 8, 3)  # BLOCK_N, BLOCK_K, warps, stages (RTX PRO 6000, M <= 16)


def _arc3_draft_head_kernel():
    from vllm.triton_utils import tl, triton

    @triton.jit
    def kernel(
        x_ptr, w_ptr, scale_ptr, out_ptr, M, N, stride_xm, stride_om,
        K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        rn = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        rm = tl.arange(0, BLOCK_M)
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for k0 in range(0, K, BLOCK_K):
            rk = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(
                x_ptr + rm[:, None] * stride_xm + rk[None, :],
                mask=rm[:, None] < M, other=0.0,
            )
            w = tl.load(
                w_ptr + rn[None, :] * K + rk[:, None], mask=rn[None, :] < N, other=0.0
            )
            acc = tl.dot(x, w.to(tl.bfloat16), acc)
        s = tl.load(scale_ptr + rn, mask=rn < N, other=0.0)
        tl.store(
            out_ptr + rm[:, None] * stride_om + rn[None, :],
            (acc * s[None, :]).to(tl.bfloat16),
            mask=(rm[:, None] < M) & (rn[None, :] < N),
        )

    return kernel


_ARC3_DRAFT_HEAD_KERNEL = None


def arc3_draft_head_fp8_logits(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """BF16 logits of x [M, K] against E4M3 rows weight [N, K] scaled per row."""
    global _ARC3_DRAFT_HEAD_KERNEL
    if _ARC3_DRAFT_HEAD_KERNEL is None:
        _ARC3_DRAFT_HEAD_KERNEL = _arc3_draft_head_kernel()
    from vllm.triton_utils import triton

    x = x.contiguous()
    m, k = x.shape
    n = weight.shape[0]
    block_n, block_k, warps, stages = ARC3_DRAFT_HEAD_PLAN
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    if m == 0:
        return out
    block_m = max(16, triton.next_power_of_2(m))
    _ARC3_DRAFT_HEAD_KERNEL[(triton.cdiv(n, block_n),)](
        x, weight, scale, out, m, n, x.stride(0), out.stride(0),
        K=k, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=warps, num_stages=stages,
    )
    return out


class Qwen4ExpDraftVocabHead(nn.Module):
''',
            ),
            (
                r'''        self.register_buffer(
            "weight", lm_head_weight.index_select(0, token_ids), persistent=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = F.linear(hidden_states.to(self.weight.dtype), self.weight)
        return self.token_ids[logits.argmax(dim=-1)]
''',
                r'''        weight = lm_head_weight.index_select(0, token_ids)
        # arcagi3 runtime_patches draft-head-fp8: E4M3 rows + per-row scale, half the bytes
        import os

        self.arc3_fp8 = (
            os.environ.get("VLLM_ARC3_DRAFT_HEAD_FP8", "1") != "0"
            and weight.is_cuda
            and weight.dtype == torch.bfloat16
            and weight.shape[1] % ARC3_DRAFT_HEAD_PLAN[1] == 0
        )
        if self.arc3_fp8:
            scale = weight.float().abs().amax(dim=1).clamp_min(1e-12) / 448.0
            weight_fp8 = (
                (weight.float() / scale[:, None])
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
            )
            self.register_buffer("weight_fp8", weight_fp8.contiguous(), persistent=False)
            self.register_buffer("weight_scale", scale.contiguous(), persistent=False)
            del weight
        else:
            self.register_buffer("weight", weight, persistent=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.arc3_fp8:
            logits = arc3_draft_head_fp8_logits(
                hidden_states.to(torch.bfloat16), self.weight_fp8, self.weight_scale
            )
            return self.token_ids[logits.argmax(dim=-1)]
        logits = F.linear(hidden_states.to(self.weight.dtype), self.weight)
        return self.token_ids[logits.argmax(dim=-1)]
''',
            ),
        ],
    },
    {
        "id": "topk-compact-verify",
        "default": False,
        "why": (
            "The speculative verification ran apply_sampling_params on the full vocabulary (an FP32 copy "
            "of the [56, 248320] logits, the temperature kernel, the top-k/top-p kernel - one program per "
            "row on 188 SMs) and then the rejection kernels swept the full rows again: ~0.32 ms per "
            "decode cycle. Every request samples from its top_k <= 32 tokens (the agents send top_k 20, "
            "top_p 0.95, T 0.6), so the rows are cut to their 32 largest logits first (torch.topk) and one "
            "Triton kernel does temperature, top-k (every value >= the k-th) and top-p (ascending "
            "cumulative softmax <= 1 - p dropped, the largest kept) on them, placing each draft in its "
            "verifying row's list; the stock rejection_sample kernels then run on [rows, 33] and the "
            "sampled list positions map back to token ids: 0.32 -> 0.11 ms. Same distribution: the "
            "acceptance test draws the same uniforms (27955/28000 identical acceptance lengths over 2000 "
            "seeds x 14 requests, the rest float ties; accepted tokens identical), a resampled token uses "
            "its list position for the Gumbel noise (total variation vs stock 0.044, stock vs stock 0.057). "
            "Only when every request qualifies (T > 0, top_k <= 32, no min_p, no bias / penalties / bad "
            "words / custom processors / thinking budget, no logprobs, one-hot drafts, standard test); "
            "VLLM_ARC3_TOPK_VERIFY=0 turns it off."
        ),
        "files": [
            {
                "file": "vllm/v1/worker/gpu/sample/sampler.py",
                "edits": [
                    (
                        r'''            TraceReplayState(req_states) if enable_trace_replay else None
        )
        self.needs_logits_processing = np.zeros(max_num_reqs, dtype=bool)
        self.num_speculative_tokens = num_speculative_tokens
        self.return_sampling_mask = return_sampling_mask
        self.use_flashinfer = (
''',
                        r'''            TraceReplayState(req_states) if enable_trace_replay else None
        )
        self.needs_logits_processing = np.zeros(max_num_reqs, dtype=bool)
        # arcagi3 runtime_patches topk-compact-verify: requests whose logits anything
        # but temperature / min_p / top-k / top-p changes (bias, penalties, bad words,
        # custom processors, a thinking budget)
        self.arc3_other_processing = np.zeros(max_num_reqs, dtype=bool)
        self.num_speculative_tokens = num_speculative_tokens
        self.return_sampling_mask = return_sampling_mask
        self.use_flashinfer = (
''',
                    ),
                    (
                        r'''
    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        needs_processing = self.sampling_states.add_request(req_idx, sampling_params)
        needs_processing |= self.thinking_budget_state.add_request(
            req_idx, sampling_params
        )
        for processor in self.logits_processors:
            needs_processing |= processor.add_request(req_idx, sampling_params)
        self.needs_logits_processing[req_idx] = needs_processing

        self.logprob_token_ids_state.add_request(req_idx, sampling_params)
        if self.trace_replay_state is not None:
''',
                        r'''
    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        needs_processing = self.sampling_states.add_request(req_idx, sampling_params)
        other_processing = self.thinking_budget_state.add_request(
            req_idx, sampling_params
        )
        for processor in self.logits_processors:
            other_processing |= processor.add_request(req_idx, sampling_params)
        self.arc3_other_processing[req_idx] = other_processing
        self.needs_logits_processing[req_idx] = needs_processing | other_processing

        self.logprob_token_ids_state.add_request(req_idx, sampling_params)
        if self.trace_replay_state is not None:
''',
                    ),
                ],
            },
            {
                "file": "vllm/v1/worker/gpu/spec_decode/rejection_sampler.py",
                "edits": [
                    (
                        r'''from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    rejection_sample,
)

# Cap on the FP32 target-logits buffer materialized by apply_sampling_params.
# TODO(mgoin): Chunking is a workaround. The rejection kernels already upcast
''',
                        r'''from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    rejection_sample,
)

# arcagi3 runtime_patches topk-compact-verify: every request samples from at most this
# many candidates (top_k <= 32), so the verification runs on them only
ARC3_TOPK_MAX = 32

# Cap on the FP32 target-logits buffer materialized by apply_sampling_params.
# TODO(mgoin): Chunking is a workaround. The rejection kernels already upcast
''',
                    ),
                    (
                        r'''    return draft_sampled, pos


class RejectionSampler:
    def __init__(
        self,
''',
                        r'''    return draft_sampled, pos



@triton.jit
def _arc3_compact_rows_kernel(
    values_ptr,  # [num_logits, KMAX] the row's largest logits, descending
    ids_ptr,  # [num_logits, KMAX] their token ids
    compact_ptr,  # [num_logits, KMAX + 1] out: processed logits, last column -inf
    position_ptr,  # [num_logits] out: draft position in the verifying row's list
    draft_sampled_ptr,  # [num_logits]
    expanded_idx_mapping_ptr,  # [num_logits]
    temp_ptr,
    top_k_ptr,
    top_p_ptr,
    num_logits,
    KMAX: tl.constexpr,
):
    """arcagi3 topk-compact-verify: one row of apply_sampling_params on its top KMAX.

    logits / T; top-k keeps every value >= the k-th; top-p drops the values whose
    ascending cumulative probability is <= 1 - p (never the largest). Row j also
    places draft_sampled[j + 1] (which it verifies) in its list: its index, KMAX
    (the -inf column) when it is not there, -1 for a placeholder.
    """
    row = tl.program_id(0).to(tl.int64)
    req = tl.load(expanded_idx_mapping_ptr + row).to(tl.int64)
    temp = tl.load(temp_ptr + req).to(tl.float32)
    top_k = tl.load(top_k_ptr + req)
    top_p = tl.load(top_p_ptr + req).to(tl.float32)
    offs = tl.arange(0, KMAX)
    v = tl.load(values_ptr + row * KMAX + offs).to(tl.float32) / temp
    kth = tl.sum(tl.where(offs == top_k - 1, v, 0.0), axis=0)
    v = tl.where(v < kth, float("-inf"), v)
    m = tl.max(v, axis=0)
    e = tl.exp(v - m)
    probs = e / tl.sum(e, axis=0)
    # cumulative probability from the smallest value up to each one
    ascending_cum = tl.flip(tl.cumsum(tl.flip(probs, 0), axis=0), 0)
    keep = (ascending_cum > 1.0 - top_p) | (offs == 0)
    v = tl.where(keep, v, float("-inf"))
    tl.store(compact_ptr + row * (KMAX + 1) + offs, v)
    tl.store(compact_ptr + row * (KMAX + 1) + KMAX, float("-inf"))
    prev_req = tl.load(expanded_idx_mapping_ptr + tl.maximum(row - 1, 0)).to(tl.int64)
    if (row == 0) | (prev_req != req):
        tl.store(position_ptr + row, 0)  # a request's first row holds no draft
    nxt = row + 1
    if nxt < num_logits:
        if tl.load(expanded_idx_mapping_ptr + nxt).to(tl.int64) == req:
            draft = tl.load(draft_sampled_ptr + nxt).to(tl.int64)
            ids = tl.load(ids_ptr + row * KMAX + offs)
            hit = tl.min(tl.where(ids == draft, offs, KMAX), axis=0)
            hit = tl.where(draft < 0, -1, hit)
            tl.store(position_ptr + nxt, hit.to(position_ptr.dtype.element_ty))


@triton.jit
def _arc3_compact_tokens_kernel(
    tokens_ptr,  # [num_reqs, STEPS] out: token ids
    sampled_ptr,  # [num_reqs, STEPS] positions in the rows' lists
    ids_ptr,  # [num_logits, KMAX]
    cu_num_logits_ptr,
    stride,
    STEPS: tl.constexpr,
    STEPS_P2: tl.constexpr,
    KMAX: tl.constexpr,
):
    """arcagi3 topk-compact-verify: sampled[r, i] is a position in row cu[r] + i's list."""
    req = tl.program_id(0)
    start = tl.load(cu_num_logits_ptr + req).to(tl.int64)
    end = tl.load(cu_num_logits_ptr + req + 1).to(tl.int64)
    steps = tl.arange(0, STEPS_P2)
    valid = steps < STEPS
    rows = tl.minimum(start + steps, end - 1)
    at = tl.load(sampled_ptr + req * stride + steps, mask=valid, other=0)
    at = tl.minimum(tl.maximum(at, 0), KMAX - 1)
    tok = tl.load(ids_ptr + rows * KMAX + at, mask=valid, other=0)
    tl.store(tokens_ptr + req * stride + steps, tok, mask=valid)


class RejectionSampler:
    def __init__(
        self,
''',
                    ),
                    (
                        r'''        expanded_local_pos: torch.Tensor,
        seq_lens_upper_bound_np: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        processed_logits = self.sampler.apply_sampling_params(
            logits,
            expanded_idx_mapping,
''',
                        r'''        expanded_local_pos: torch.Tensor,
        seq_lens_upper_bound_np: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if getattr(self, "_arc3_compact", False):
            return self._arc3_verify_compact(
                logits,
                draft_sampled,
                pos,
                cu_num_logits,
                idx_mapping,
                expanded_idx_mapping,
                expanded_local_pos,
            )
        processed_logits = self.sampler.apply_sampling_params(
            logits,
            expanded_idx_mapping,
''',
                    ),
                    (
                        r'''            ),
        )
        return processed_logits, sampled, num_sampled

    def _verify_in_chunks(
        self,
''',
                        r'''            ),
        )
        return processed_logits, sampled, num_sampled

    def _arc3_compact_ok(
        self,
        idx_mapping_np: np.ndarray,
        max_num_logprobs: int,
        draft_logits: torch.Tensor | None,
    ) -> bool:
        """Whether every request of the batch samples from its top-k only.

        Temperature > 0, top_k <= ARC3_TOPK_MAX, any top_p, no min_p, nothing
        else changing the logits (bias, penalties, bad words, custom processors,
        a thinking budget), no logprobs, one-hot drafts and the standard
        rejection test. VLLM_ARC3_TOPK_VERIFY=0 turns it off.
        """
        import os

        sampler = self.sampler
        if (
            os.environ.get("VLLM_ARC3_TOPK_VERIFY", "1") == "0"
            or draft_logits is not None
            or self.synthetic_conditional_rates is not None
            or self.use_block_verification
            or self.watermark_key is not None
            or max_num_logprobs != NO_LOGPROBS
            or sampler.return_sampling_mask
            or getattr(sampler, "trace_replay_state", None) is not None
        ):
            return False
        other = getattr(sampler, "arc3_other_processing", None)
        if other is None or bool(other[idx_mapping_np].any()):
            return False
        states = sampler.sampling_states
        top_k = states.top_k.np[idx_mapping_np]
        return bool(
            (states.temperature.np[idx_mapping_np] > 0.0).all()
            and (states.min_p.np[idx_mapping_np] == 0.0).all()
            and (top_k >= 1).all()
            and (top_k <= ARC3_TOPK_MAX).all()
        )

    def _arc3_verify_compact(
        self,
        logits: torch.Tensor,
        draft_sampled: torch.Tensor,
        pos: torch.Tensor,
        cu_num_logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        expanded_local_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The verification on each row's top-ARC3_TOPK_MAX candidates only.

        The same steps as apply_sampling_params (temperature as logits / T, then
        top-k keeping every logit >= the k-th, then top-p on the ascending
        cumulative softmax) and the same rejection_sample kernels, on a
        [rows, ARC3_TOPK_MAX + 1] tensor: column j holds the row's j-th largest
        logit, the last column is always -inf (where a draft outside the top-k
        points, so the test rejects it). Draft ids become positions in the
        verifying row's (the previous row's) list and the sampled positions
        become ids again. The acceptance test draws the same uniforms (seed,
        position); a resampled token is drawn from the same distribution with
        the noise of its list position instead of its token id.
        """
        states = self.sampler.sampling_states
        num_logits = logits.shape[0]
        kmax = ARC3_TOPK_MAX
        values, ids = torch.topk(logits, kmax, dim=-1)
        compact = torch.empty((num_logits, kmax + 1), dtype=torch.float32, device=logits.device)
        position = torch.empty_like(draft_sampled)
        _arc3_compact_rows_kernel[(num_logits,)](
            values,
            ids,
            compact,
            position,
            draft_sampled,
            expanded_idx_mapping,
            states.temperature.gpu,
            states.top_k.gpu,
            states.top_p.gpu,
            num_logits,
            KMAX=kmax,
        )
        sampled, num_sampled = rejection_sample(
            compact,
            None,
            position,
            cu_num_logits,
            pos,
            idx_mapping,
            expanded_idx_mapping,
            expanded_local_pos,
            states.temperature.gpu,
            states.seeds.gpu,
            self.num_speculative_steps,
            None,
            use_fp64=self.sampler.use_fp64_gumbel,
            use_block_verification=False,
        )
        tokens = torch.empty_like(sampled)
        _arc3_compact_tokens_kernel[(sampled.shape[0],)](
            tokens,
            sampled,
            ids,
            cu_num_logits,
            sampled.stride(0),
            STEPS=sampled.shape[1],
            STEPS_P2=triton.next_power_of_2(sampled.shape[1]),
            KMAX=kmax,
        )
        return compact, tokens, num_sampled

    def _verify_in_chunks(
        self,
''',
                    ),
                    (
                        r'''        max_num_logprobs = self.sampler.sampling_states.max_num_logprobs(
            input_batch.idx_mapping_np
        )
        chunk_logit_limit = get_max_chunk_logits(logits.shape[1])
        sampled, num_sampled, logprobs_tensors = self._verify_in_chunks(
            logits,
''',
                        r'''        max_num_logprobs = self.sampler.sampling_states.max_num_logprobs(
            input_batch.idx_mapping_np
        )
        # arcagi3 runtime_patches topk-compact-verify
        self._arc3_compact = self._arc3_compact_ok(
            input_batch.idx_mapping_np, max_num_logprobs, draft_logits
        )
        chunk_logit_limit = get_max_chunk_logits(logits.shape[1])
        sampled, num_sampled, logprobs_tensors = self._verify_in_chunks(
            logits,
''',
                    ),
                ],
            },
        ],
    },
    {
        "id": "sm12x-moe",
        "default": False,
        "why": (
            "The routed-expert MoE (~59% of a decode cycle, 49 layers x 366 us at 56 tokens on the "
            "CUTLASS NVFP4 grouped GEMMs + 1.8 ms of routing glue) on FlashInfer >= 0.7.1's SM12x "
            "CuTe-DSL NVFP4 MoE: one fused W4A4 op (in-kernel BF16->NVFP4 activation quant, both "
            "GEMMs, SwiGLU, top-k weighted finalize). Microbenchmark at the server's routing "
            "(56 tokens, ~183 experts touched): 331 us vs 349 us (FlashInfer 0.6.18 CUTLASS, "
            "tuned tactics) per layer. Numerics on real layer 0/30 weights: W4A4 rel. err 0.145 / "
            "0.160 vs an exact FP32 reference, = an emulated ideal NVFP4-activation W4A4 (0.145 / "
            "0.159), i.e. the same quantization as the CUTLASS path. Opt-in at run time: "
            "VLLM_ARC3_SM12X_MOE=1 with --moe-backend flashinfer_b12x (the oracle then reorders "
            "w13 to [up; gate] = the SM12x prepare's input order); the layer's w13 / block scales "
            "are replaced by the prepared views (no second copy of the expert weights). Decode calls (<= 64 rows) "
            "run the kernel at the exact token count into vLLM's output: the runner pads to the next "
            "power of two (56 -> 64: three cats, a fresh output, a copy back), -9 us per layer (rel. diff "
            "1.4e-3 vs the padded path: another accumulation order, ~100x below the W4A4 error)."
        ),
        "file": "vllm/model_executor/layers/fused_moe/experts/flashinfer_b12x_moe.py",
        "edits": [
            (
                '''from vllm.platforms import current_platform
''',
                '''from vllm.platforms import current_platform
import os

# arcagi3 runtime_patches: sm12x-moe (FlashInfer SM12x NVFP4 MoE instead of b12x)
_ARC3_SM12X_MOE = os.environ.get("VLLM_ARC3_SM12X_MOE", "0") == "1"
''',
            ),
            (
                '''    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Normalise block scales to absorb the per-expert weight global scale
''',
                '''    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if _ARC3_SM12X_MOE:
            self._arc3_sm12x_prepare(layer)
            return
        # Normalise block scales to absorb the per-expert weight global scale
''',
            ),
            (
                '''        assert self.w1_scale is not None and self.w2_scale is not None, (
            "w1_scale and w2_scale must not be None for FlashInferB12xExperts"
        )
''',
                '''        if _ARC3_SM12X_MOE:
            runner = self._arc3_runner
            if (
                hidden_states.shape[0] <= 64
                and hidden_states.is_contiguous()
                and output.is_contiguous()
            ):
                # decode sizes: the kernel at the exact token count, straight into output
                # (pack_inputs pads to the next power of two - 56 -> 64 - with three cats, a
                # fresh output and a copy back: ~9 us per layer)
                runner._run(
                    hidden_states,
                    topk_ids.to(torch.int32),
                    topk_weights.to(torch.float32),
                    *self._arc3_direct,
                    output,
                    runner._workspace(hidden_states.shape[0], hidden_states.shape[1]),
                )
                return
            inputs = self._arc3_runner.pack_inputs(
                self._arc3_act_pack(
                    hidden_states_q=hidden_states,
                    hidden_states_scale=None,
                    topk_ids=topk_ids.to(torch.int32),
                    topk_weights=topk_weights.to(torch.float32),
                ),
                self._arc3_weights,
            )
            output.copy_(self._arc3_runner.forward(inputs, tactic=-1))
            return
        assert self.w1_scale is not None and self.w2_scale is not None, (
            "w1_scale and w2_scale must not be None for FlashInferB12xExperts"
        )
''',
            ),
            (
                '''    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
''',
                '''    _ARC3_SM12X_WORKSPACES: dict = {}

    def _arc3_sm12x_prepare(self, layer: torch.nn.Module) -> None:
        """Build the SM12x NVFP4 view from the oracle's FlashInfer-prepared weights: w13 as
        [up; gate] packed FP4, CUTLASS-swizzled E4M3 block scales (unswizzled here), the
        per-expert dequant multipliers w*_weight_scale_2 (modelopt convention). The view's
        tensors replace the layer's, so the expert weights are held once."""
        from flashinfer.fused_moe import (
            BackendOptions,
            ExecutionConfig,
            ExpertConfig,
            MoEActivationPack,
            MoEConfig,
            MoEFinalizeConfig,
            MoELayer,
            MoEWeightPack,
            QuantConfig,
            QuantFormat,
            RoutingConfig,
            SM12xNvfp4Config,
            SwiGLU,
        )

        num_experts, w13_rows, _ = layer.w13_weight.shape
        hidden, inter = self.hidden_dim, self.intermediate_size_per_partition

        def unswizzle(scale: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
            # inverse of nvfp4_utils.swizzle_blockscale (its permute swaps two axes)
            b, rows_p, cols_p = scale.shape
            return (
                scale.reshape(b, rows_p // 128, cols_p // 4, 32, 4, 4)
                .permute(0, 1, 4, 3, 2, 5)
                .reshape(b, rows_p, cols_p)[:, :rows, :cols]
                .contiguous()
            )

        w13_gs = layer.w13_weight_scale_2.data.float().reshape(num_experts, -1)[:, 0]
        view = SM12xNvfp4Config.prepare_weights(
            layer.w13_weight.data,
            unswizzle(layer.w13_weight_scale.data, w13_rows, hidden // 16),
            w13_gs.contiguous(),
            layer.w2_weight.data,
            unswizzle(layer.w2_weight_scale.data, hidden, inter // 16),
            layer.w2_weight_scale_2.data.float().reshape(num_experts).contiguous(),
            num_local_experts=num_experts,
            hidden_size=hidden,
            intermediate_size=inter,
            activation=SwiGLU(),
            source_format="modelopt",
            device=layer.w13_weight.device,
        )
        # hold the expert weights once: the layer's tensors become the prepared ones
        layer.w13_weight.data = view["w1"]
        layer.w13_weight_scale.data = view["w1_scale"]
        layer.w2_weight.data = view["w2"]
        layer.w2_weight_scale.data = view["w2_scale"]
        config = MoEConfig(
            routing=RoutingConfig(num_experts=num_experts, top_k=self.topk),
            quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            experts=ExpertConfig(intermediate_size=inter),
            activation=SwiGLU(),
            backend=BackendOptions((SM12xNvfp4Config(),)),
            finalize=MoEFinalizeConfig(do_finalize=True, use_fused_finalize=True),
            execution=ExecutionConfig(
                enable_pdl=False, tune_max_num_tokens=max(self.max_num_tokens, 1)
            ),
        )
        self._arc3_runner = MoELayer(config, device=layer.w13_weight.device).runners[0]
        # one set of per-token-bucket scratch buffers for all MoE layers (they run one after
        # another on one stream and the output is copied out at once); per layer, the lazily
        # allocated buckets grew past the memory profile and ran the GPU out of memory
        key = (num_experts, self.topk, hidden, inter, layer.w13_weight.device.index)
        self._arc3_runner._workspaces = type(self)._ARC3_SM12X_WORKSPACES.setdefault(key, {})
        weights = MoEWeightPack()
        weights.prepare_for(self._arc3_runner.backend_key, view)
        self._arc3_weights = weights
        view_ = self._arc3_runner._weight_view(weights)
        self._arc3_direct = (
            *self._arc3_runner._canonical_weights(view_, hidden),
            self._arc3_runner._activation_global_scale(view_, "w1_input_global_scale"),
            self._arc3_runner._activation_global_scale(view_, "w2_input_global_scale"),
        )
        self._arc3_act_pack = MoEActivationPack

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
''',
            ),
        ],
    },
    {
        "id": "lm-head-fp8",
        "default": False,
        "why": (
            "The target LM head (248320 x 2560 BF16, 1.27 GB) is read once per decode cycle at "
            "M = 56: 846 us in the server profile (cutlass_80 bf16 256x64), 838 us for torch.mm "
            "alone. As E4M3 rows + a per-row FP32 scale (amax / 448) through a W8A16 Triton GEMM "
            "(the draft-head-fp8 kernel, retuned: BN 256 BK 128 at M > 16, BN 64 BK 256 at "
            "M <= 16): 479 us at M = 56 (-359 us, ~1.2% of a cycle), 398 us at M = 14. NOT "
            "output-preserving: the target logits change (random hidden states: logits rel. err. "
            "0.027, sampling distribution at T 0.6 / top-k 20 moves by TV 0.043 on average) - a "
            "quality A/B decides. Opt-in at run time: VLLM_ARC3_LM_HEAD_FP8=1. The FP8 copy is "
            "built on the first logits call (the memory profile's dummy run); the BF16 head stays "
            "(the MTP draft head is built from it) unless VLLM_ARC3_LM_HEAD_FP8_FREE_BF16=1 frees it (+0.63 GB net vs the BF16 head); calls run in 64-row chunks."
        ),
        "file": "vllm/models/qwen4_exp/nvidia/model.py",
        "edits": [
            (
                '''from vllm.model_executor.layers.logits_processor import LogitsProcessor
''',
                '''from vllm.model_executor.layers.logits_processor import LogitsProcessor
import os as _arc3_os

# arcagi3 runtime_patches lm-head-fp8: the target LM head as E4M3 rows + per-row scale
_ARC3_LM_HEAD_FP8 = _arc3_os.environ.get("VLLM_ARC3_LM_HEAD_FP8", "0") == "1"
_ARC3_LM_HEAD_KERNEL = None


def _arc3_lm_head_kernel():
    from vllm.triton_utils import tl, triton

    @triton.jit
    def kernel(
        x_ptr, w_ptr, s_ptr, o_ptr, M, N, stride_xm, stride_om,
        K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        rn = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        rm = tl.arange(0, BLOCK_M)
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for k0 in range(0, K, BLOCK_K):
            rk = k0 + tl.arange(0, BLOCK_K)
            x = tl.load(
                x_ptr + rm[:, None] * stride_xm + rk[None, :],
                mask=rm[:, None] < M, other=0.0,
            )
            w = tl.load(
                w_ptr + rn[None, :] * K + rk[:, None], mask=rn[None, :] < N, other=0.0
            )
            acc = tl.dot(x, w.to(tl.bfloat16), acc)
        s = tl.load(s_ptr + rn, mask=rn < N, other=0.0)
        tl.store(
            o_ptr + rm[:, None] * stride_om + rn[None, :],
            (acc * s[None, :]).to(tl.bfloat16),
            mask=(rm[:, None] < M) & (rn[None, :] < N),
        )

    return kernel


class _Arc3Fp8LmHead:
    """Stands in for the ParallelLMHead in LogitsProcessor (TP 1): quant_method.apply runs
    the W8A16 GEMM over the E4M3 copy of the head."""

    tp_size = 1

    def __init__(self, lm_head) -> None:
        # in row chunks: whole-head FP32 temporaries (2.5 GB each) land in the memory
        # profile's peak and cost ~0.33M KV-cache tokens
        weight = lm_head.weight.data
        rows = weight.shape[0]
        self.weight_fp8 = torch.empty(
            weight.shape, dtype=torch.float8_e4m3fn, device=weight.device
        )
        self.weight_scale = torch.empty(rows, dtype=torch.float32, device=weight.device)
        for i in range(0, rows, 16384):
            chunk = weight[i : i + 16384].float()
            scale = chunk.abs().amax(dim=1).clamp_min(1e-12) / 448.0
            self.weight_scale[i : i + 16384] = scale
            self.weight_fp8[i : i + 16384] = (
                (chunk / scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            )
        self.quant_method = self
        if _arc3_os.environ.get("VLLM_ARC3_LM_HEAD_FP8_FREE_BF16", "0") == "1":
            # the BF16 head (1.27 GB) is no longer read: every logits call takes this path and
            # the MTP draft-vocab head was built from it at load time
            lm_head.weight.data = torch.empty(
                (0, weight.shape[1]), dtype=weight.dtype, device=weight.device
            )
            del weight
            torch.cuda.empty_cache()

    def apply(self, layer, x: torch.Tensor, bias=None) -> torch.Tensor:
        global _ARC3_LM_HEAD_KERNEL
        if _ARC3_LM_HEAD_KERNEL is None:
            _ARC3_LM_HEAD_KERNEL = _arc3_lm_head_kernel()
        from vllm.triton_utils import triton

        shape = x.shape
        x = x.reshape(-1, shape[-1]).to(torch.bfloat16).contiguous()
        m, k = x.shape
        n = self.weight_fp8.shape[0]
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        for r0 in range(0, m, 64):  # decode rows are <= 56; larger calls in 64-row chunks
            rows = min(64, m - r0)
            block_n, block_k, warps, stages = (64, 256, 4, 3) if rows <= 16 else (256, 128, 8, 3)
            block_m = max(16, triton.next_power_of_2(rows))
            _ARC3_LM_HEAD_KERNEL[(triton.cdiv(n, block_n),)](
                x[r0:], self.weight_fp8, self.weight_scale, out[r0:], rows, n, x.stride(0), out.stride(0),
                K=k, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
                num_warps=warps, num_stages=stages,
            )
        if bias is not None:
            out = out + bias
        return out.reshape(*shape[:-1], n)
''',
            ),
            (
                '''        return self.logits_processor(self.lm_head, hidden_states)
''',
                '''        if _ARC3_LM_HEAD_FP8:
            head = getattr(self, "_arc3_fp8_head", None)
            if head is None:
                head = self._arc3_fp8_head = _Arc3Fp8LmHead(self.lm_head)
            return self.logits_processor(head, hidden_states)
        return self.logits_processor(self.lm_head, hidden_states)
''',
            ),
            (
                '''    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None},
            orig_to_new_prefix={"visual.": None} if self.language_model_only else {},
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)
''',
                '''    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None},
            orig_to_new_prefix={"visual.": None} if self.language_model_only else {},
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=mapper)
        # arcagi3 runtime_patches lm-head-fp8: build the FP8 head at load time, so freeing the
        # BF16 head (VLLM_ARC3_LM_HEAD_FP8_FREE_BF16=1) is credited to the KV cache
        language_model = getattr(self, "language_model", None)
        if (
            _ARC3_LM_HEAD_FP8
            and language_model is not None
            and getattr(language_model, "_arc3_fp8_head", None) is None
            and hasattr(language_model, "lm_head")
        ):
            language_model._arc3_fp8_head = _Arc3Fp8LmHead(language_model.lm_head)
        return loaded
''',
            ),
        ],
    },
    {
        "id": "router-topk-triton",
        "default": False,
        "why": (
            "The MoE router (softmax over the 512 expert logits, top-10, renormalize), 51 calls per "
            "decode cycle: vLLM's topk_softmax CUDA op (topkGating<16, 512, ...>) 5.2 us alone at "
            "14-112 rows, 11.4 us in the server next to the shared-expert chain. One Triton program "
            "per row (the 512 logits in registers, ten max passes, softmax over the selected set): "
            "3.7 us, identical expert ids, weights within 1e-7. Only when the router has 512 experts, "
            "<= 64 rows; otherwise the CUDA op. Padded rows (VLLM_MOE_SKIP_PADDING, on by default under "
            "CUDA graphs) get expert id -1, token_expert_indices k * rows + row, as the CUDA op writes them."
        ),
        "file": "vllm/model_executor/layers/fused_moe/router/fused_topk_router.py",
        "edits": [
            (
                '''def vllm_topk_softmax(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
) -> tuple[torch.Tensor, ...]:
    ops.topk_softmax(
''',
                '''_ARC3_ROUTER_KERNEL = None


def _arc3_router_kernel():
    from vllm.triton_utils import tl, triton

    @triton.jit
    def kernel(
        logits_ptr, w_ptr, ids_ptr, tei_ptr, pad_ptr, stride, rows,
        E: tl.constexpr, K: tl.constexpr, KP: tl.constexpr, RENORM: tl.constexpr,
        HAS_PAD: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, E)
        x = tl.load(logits_ptr + row * stride + offs).to(tl.float32)
        m = tl.max(x, 0)
        kk = tl.arange(0, KP)
        vals = tl.zeros([KP], dtype=tl.float32)
        idxs = tl.zeros([KP], dtype=tl.int32)
        cur = x
        for k in tl.static_range(K):
            v = tl.max(cur, 0)
            i = tl.min(tl.where(cur == v, offs, E), 0)
            vals = tl.where(kk == k, v, vals)
            idxs = tl.where(kk == k, i, idxs)
            cur = tl.where(offs == i, float("-inf"), cur)
        p = tl.where(kk < K, tl.exp(vals - m), 0.0)
        if RENORM:
            p = p / tl.sum(p, 0)
        else:
            p = p / tl.sum(tl.exp(x - m), 0)
        tl.store(w_ptr + row * K + kk, p, mask=kk < K)
        if HAS_PAD:
            # as the CUDA op: padded rows (CUDA graph padding) get expert id -1
            idxs = tl.where(tl.load(pad_ptr + row).to(tl.int1), -1, idxs)
        tl.store(ids_ptr + row * K + kk, idxs, mask=kk < K)
        tl.store(tei_ptr + row * K + kk, kk * rows + row, mask=kk < K)

    return kernel


def _arc3_router_applies(topk_weights, topk_indices, token_expert_indices, gating_output) -> bool:
    return (
        gating_output.is_cuda
        and gating_output.dim() == 2
        and gating_output.shape[1] == 512
        and 0 < gating_output.shape[0] <= 64
        and gating_output.stride(1) == 1
        and topk_weights.dtype == torch.float32
        and topk_indices.dtype == torch.int32
        and token_expert_indices.dtype == torch.int32
        and topk_weights.is_contiguous()
        and topk_indices.is_contiguous()
        and token_expert_indices.is_contiguous()
        and topk_indices.shape[1] <= 16
    )


def vllm_topk_softmax(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
) -> tuple[torch.Tensor, ...]:
    # arcagi3 runtime_patches router-topk-triton: 512 experts, decode rows
    arc3_padding = _get_padding_mask(topk_indices.shape[0])
    if (arc3_padding is None or arc3_padding.is_contiguous()) and _arc3_router_applies(
        topk_weights, topk_indices, token_expert_indices, gating_output
    ):
        global _ARC3_ROUTER_KERNEL
        if _ARC3_ROUTER_KERNEL is None:
            _ARC3_ROUTER_KERNEL = _arc3_router_kernel()
        rows = gating_output.shape[0]
        _ARC3_ROUTER_KERNEL[(rows,)](
            gating_output, topk_weights, topk_indices, token_expert_indices,
            arc3_padding if arc3_padding is not None else gating_output,
            gating_output.stride(0), rows,
            E=512, K=topk_indices.shape[1], KP=16, RENORM=bool(renormalize),
            HAS_PAD=arc3_padding is not None, num_warps=4,
        )
        return topk_weights, topk_indices
    ops.topk_softmax(
''',
            ),
        ],
    },
    {'id': 'pr-58400', 'default': False, 'why': 'vllm#58400 (in v0.31.0, after our e9757321 base): MRV2: FULL decode CUDA graphs for one-token prompt tails. Converted hunk by hunk from the PR diff (tests excluded; edge context trimmed to a unique match).', 'files': [{'file': 'vllm/v1/worker/gpu/input_batch.py', 'edits': [('    is_prefilling_np: np.ndarray\n    # == np.any(is_prefilling_np)\n    has_prefill: bool\n\n    # [num_tokens_after_padding]\n    input_ids: torch.Tensor\n', '    is_prefilling_np: np.ndarray\n    # == np.any(is_prefilling_np)\n    has_prefill: bool\n    # No prefills, or only prefill rows that run as decodes.\n    decode_graph_eligible: bool\n\n    # [num_tokens_after_padding]\n    input_ids: torch.Tensor\n'), ('    # [num_reqs] set only under PCP+DCP (see CommonAttentionMetadata).\n    dcp_local_seq_lens_cpu_upper_bound: torch.Tensor | None = None\n\n    @classmethod\n    def make_dummy(\n        cls,\n', '    # [num_reqs] set only under PCP+DCP (see CommonAttentionMetadata).\n    dcp_local_seq_lens_cpu_upper_bound: torch.Tensor | None = None\n\n    # [num_reqs] prefilling rows that schedule one new prompt token (excluding\n    # drafts) over existing context and so compute exactly like decodes.\n    # None if there are no prefills.\n    prefill_runs_as_decode_np: np.ndarray | None = None\n\n    @classmethod\n    def make_dummy(\n        cls,\n'), ('            num_computed_prefill_tokens_np=np.zeros(num_reqs, dtype=np.int32),\n            is_prefilling_np=np.zeros(num_reqs, dtype=np.bool_),\n            has_prefill=False,\n            input_ids=input_ids,\n            positions=positions,\n            is_padding=is_padding,\n', '            num_computed_prefill_tokens_np=np.zeros(num_reqs, dtype=np.int32),\n            is_prefilling_np=np.zeros(num_reqs, dtype=np.bool_),\n            has_prefill=False,\n            decode_graph_eligible=True,\n            input_ids=input_ids,\n            positions=positions,\n            is_padding=is_padding,\n')]}, {'file': 'vllm/v1/worker/gpu/model_runner.py', 'edits': [('        if dummy_run:\n            # Dummy batches are uniform by construction.\n            return None, get_uniform_decode_token_count(\n                num_reqs, num_toks, max_query_len, has_prefill=False\n            )\n\n        draft_tokens = scheduler_output.scheduled_spec_decode_tokens\n', '        if dummy_run:\n            # Dummy batches are uniform by construction.\n            return None, get_uniform_decode_token_count(\n                num_reqs, num_toks, max_query_len, decode_graph_eligible=True\n            )\n\n        draft_tokens = scheduler_output.scheduled_spec_decode_tokens\n'), ('            idx_mapping_np\n        ]\n        is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np\n\n        if self.adaptive_verification is not None and draft_tokens:\n            num_toks = self.adaptive_verification.get_num_tokens(\n                num_tokens_per_req, draft_tokens\n            )\n\n        batch_state = BatchReqState(\n            req_ids=req_ids,\n            num_scheduled_tokens=num_scheduled_tokens,\n            num_tokens=num_toks,\n            idx_mapping_np=idx_mapping_np,\n            prefill_len_np=prefill_len_np,\n            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,\n            is_prefilling_np=is_prefilling_np,\n            has_prefill=bool(is_prefilling_np.any()),\n        )\n        return batch_state, get_uniform_decode_token_count(\n            num_reqs, num_toks, max_query_len, batch_state.has_prefill\n        )\n\n', '            idx_mapping_np\n        ]\n        is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np\n        has_prefill = bool(is_prefilling_np.any())\n\n        num_draft_tokens_np = None\n        if draft_tokens:\n            num_drafts_iter = (len(draft_tokens.get(req_id, ())) for req_id in req_ids)\n            num_draft_tokens_np = np.fromiter(\n                num_drafts_iter, dtype=np.int32, count=num_reqs\n            )\n            if self.adaptive_verification is not None:\n                num_toks = self.adaptive_verification.get_num_tokens(\n                    num_tokens_per_req, draft_tokens\n                )\n\n        prefill_runs_as_decode_np = None\n        decode_graph_eligible = not has_prefill\n        if has_prefill and self.pcp_manager is None:\n            # One new prompt token over existing context (possibly padded with\n            # placeholder drafts) runs as a decode. PCP partitions prefill rows.\n            num_new_tokens = num_scheduled_tokens\n            if num_draft_tokens_np is not None:\n                num_new_tokens = num_new_tokens - num_draft_tokens_np\n            one_token_ext = (num_new_tokens == 1) & (num_computed_prefill_tokens_np > 0)\n            prefill_runs_as_decode_np = is_prefilling_np & one_token_ext\n            decode_graph_eligible = bool(\n                (prefill_runs_as_decode_np | ~is_prefilling_np).all()\n            )\n\n        batch_state = BatchReqState(\n            req_ids=req_ids,\n            num_scheduled_tokens=num_scheduled_tokens,\n            num_tokens=num_toks,\n            num_draft_tokens_np=num_draft_tokens_np,\n            idx_mapping_np=idx_mapping_np,\n            prefill_len_np=prefill_len_np,\n            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,\n            is_prefilling_np=is_prefilling_np,\n            has_prefill=has_prefill,\n            prefill_runs_as_decode_np=prefill_runs_as_decode_np,\n            decode_graph_eligible=decode_graph_eligible,\n        )\n        return batch_state, get_uniform_decode_token_count(\n            num_reqs, num_toks, max_query_len, decode_graph_eligible\n        )\n\n'), ('                num_reqs, dtype=torch.int32, device=self.device\n            )\n        else:\n            num_draft_tokens_per_req = np.fromiter(\n                (len(draft_tokens.get(req_id, ())) for req_id in req_ids),\n                dtype=np.int32,\n                count=num_reqs,\n            )\n            num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step\n            total_num_draft_tokens = int(num_draft_tokens_per_req.sum())\n            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens\n', '                num_reqs, dtype=torch.int32, device=self.device\n            )\n        else:\n            num_draft_tokens_per_req = batch_req_state.num_draft_tokens_np\n            if num_draft_tokens_per_req is None:\n                num_draft_tokens_per_req = np.zeros(num_reqs, dtype=np.int32)\n            num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step\n            total_num_draft_tokens = int(num_draft_tokens_per_req.sum())\n            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens\n'), ('            num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,\n            is_prefilling_np=batch_req_state.is_prefilling_np,\n            has_prefill=batch_req_state.has_prefill,\n            input_ids=self.input_buffers.input_ids[:num_tokens_after_padding],\n            positions=self.input_buffers.positions[:num_tokens_after_padding],\n            is_padding=is_padding,\n', '            num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,\n            is_prefilling_np=batch_req_state.is_prefilling_np,\n            has_prefill=batch_req_state.has_prefill,\n            prefill_runs_as_decode_np=batch_req_state.prefill_runs_as_decode_np,\n            decode_graph_eligible=batch_req_state.decode_graph_eligible,\n            input_ids=self.input_buffers.input_ids[:num_tokens_after_padding],\n            positions=self.input_buffers.positions[:num_tokens_after_padding],\n            is_padding=is_padding,\n'), ('    # May be less than scheduler_output.total_num_scheduled_tokens:\n    # adaptive verification trims the draft budget before running.\n    num_tokens: int\n    idx_mapping_np: np.ndarray  # [num_reqs]\n    prefill_len_np: np.ndarray  # [num_reqs]\n    num_computed_prefill_tokens_np: np.ndarray  # [num_reqs]\n    is_prefilling_np: np.ndarray  # [num_reqs]\n    has_prefill: bool\n\n\ndef sort_batch_req_ids(\n', '    # May be less than scheduler_output.total_num_scheduled_tokens:\n    # adaptive verification trims the draft budget before running.\n    num_tokens: int\n    num_draft_tokens_np: np.ndarray | None  # [num_reqs], None if no drafts\n    idx_mapping_np: np.ndarray  # [num_reqs]\n    prefill_len_np: np.ndarray  # [num_reqs]\n    num_computed_prefill_tokens_np: np.ndarray  # [num_reqs]\n    is_prefilling_np: np.ndarray  # [num_reqs]\n    has_prefill: bool\n    prefill_runs_as_decode_np: np.ndarray | None  # [num_reqs]\n    decode_graph_eligible: bool\n\n\ndef sort_batch_req_ids(\n')]}, {'file': 'vllm/v1/worker/gpu/model_states/mamba_hybrid.py', 'edits': [('        else:\n            max_seq_len = seq_lens_cpu_upper_bound[:num_reqs].max().item()\n\n        is_prefilling = torch.zeros(num_reqs, dtype=torch.bool, device="cpu")\n        is_prefilling[: input_batch.num_reqs] = torch.from_numpy(\n            input_batch.is_prefilling_np\n        )\n        # During CUDAGraph capture, num_decode_draft_tokens_cpu and num_accepted_tokens\n        # are created by attn_metadata_builder.build_for_cudagraph_capture, so we only\n        # compute them during actual (non-capture) forward execution.\n', '        else:\n            max_seq_len = seq_lens_cpu_upper_bound[:num_reqs].max().item()\n\n        is_prefilling_np = input_batch.is_prefilling_np\n        if input_batch.prefill_runs_as_decode_np is not None:\n            # A prompt tail the scheduler padded with placeholder drafts must run\n            # as a spec-decode row: the prefill kernels can\'t roll them back.\n            is_prefilling_np = is_prefilling_np & ~input_batch.prefill_runs_as_decode_np\n        is_prefilling = torch.zeros(num_reqs, dtype=torch.bool, device="cpu")\n        is_prefilling[: input_batch.num_reqs] = torch.from_numpy(is_prefilling_np)\n        # During CUDAGraph capture, num_decode_draft_tokens_cpu and num_accepted_tokens\n        # are created by attn_metadata_builder.build_for_cudagraph_capture, so we only\n        # compute them during actual (non-capture) forward execution.\n'), ("                # Test request state, not num_scheduled_tokens == draft_count+1:\n                # adaptive rewrites num_scheduled_tokens to an even split, so that\n                # equality rarely holds and would demote every verify row to decode.\n                # A one-token prompt tail over prior state that the scheduler padded\n                # with placeholder drafts is also a spec-decode row: the prefill\n                # kernels can't roll the placeholders back.\n                num_computed = input_batch.num_computed_prefill_tokens_np\n                is_prompt_tail = (num_computed > 0) & (\n                    input_batch.prefill_len_np - num_computed == 1\n                )\n                is_decode = (~input_batch.is_prefilling_np | is_prompt_tail) & (\n                    input_batch.num_scheduled_tokens > 0\n                )\n                spec_decode_mask = (num_draft_tokens_per_req > 0) & is_decode\n                num_decode_draft_tokens_np[: input_batch.num_reqs] = np.where(\n                    spec_decode_mask, num_draft_tokens_per_req, -1\n", '                # Test request state, not num_scheduled_tokens == draft_count+1:\n                # adaptive rewrites num_scheduled_tokens to an even split, so that\n                # equality rarely holds and would demote every verify row to decode.\n                is_decode = ~is_prefilling_np & (input_batch.num_scheduled_tokens > 0)\n                spec_decode_mask = (num_draft_tokens_per_req > 0) & is_decode\n                num_decode_draft_tokens_np[: input_batch.num_reqs] = np.where(\n                    spec_decode_mask, num_draft_tokens_per_req, -1\n')]}, {'file': 'vllm/v1/worker/gpu/pcp_manager.py', 'edits': [('        )\n        local_is_prefilling_np = np.zeros(num_reqs_after_padding, dtype=np.bool_)\n        local_is_prefilling_np[:num_local_reqs] = real_local_is_prefilling_np\n        seq_lens_cpu_upper_bound_np = np.zeros(num_reqs_after_padding, dtype=np.int32)\n        seq_lens_cpu_upper_bound_np[:num_local_reqs] = (\n            local_start_pos_np + local_num_scheduled_tokens\n', '        )\n        local_is_prefilling_np = np.zeros(num_reqs_after_padding, dtype=np.bool_)\n        local_is_prefilling_np[:num_local_reqs] = real_local_is_prefilling_np\n        local_has_prefill = bool(local_is_prefilling_np.any())\n        seq_lens_cpu_upper_bound_np = np.zeros(num_reqs_after_padding, dtype=np.int32)\n        seq_lens_cpu_upper_bound_np[:num_local_reqs] = (\n            local_start_pos_np + local_num_scheduled_tokens\n'), ('            prefill_len_np=local_prefill_len_np,\n            num_computed_prefill_tokens_np=local_num_computed_prefill_tokens_np,\n            is_prefilling_np=local_is_prefilling_np,\n            has_prefill=bool(local_is_prefilling_np.any()),\n            input_ids=input_buffers.input_ids[:num_local_tokens_padded],\n            positions=input_buffers.positions[:num_local_tokens_padded],\n            is_padding=is_padding,\n', '            prefill_len_np=local_prefill_len_np,\n            num_computed_prefill_tokens_np=local_num_computed_prefill_tokens_np,\n            is_prefilling_np=local_is_prefilling_np,\n            has_prefill=local_has_prefill,\n            decode_graph_eligible=not local_has_prefill,\n            prefill_runs_as_decode_np=None,\n            input_ids=input_buffers.input_ids[:num_local_tokens_padded],\n            positions=input_buffers.positions[:num_local_tokens_padded],\n            is_padding=is_padding,\n')]}, {'file': 'vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py', 'edits': [('            # the target model during FULL cudagraph.\n            num_tokens,\n            max_query_len,\n            input_batch.has_prefill,\n        )\n        prefill_batch_desc, prefill_batch_sync = dispatch_cg_and_sync_dp(\n            self.prefill_cudagraph_manager,\n', '            # the target model during FULL cudagraph.\n            num_tokens,\n            max_query_len,\n            input_batch.decode_graph_eligible,\n        )\n        prefill_batch_desc, prefill_batch_sync = dispatch_cg_and_sync_dp(\n            self.prefill_cudagraph_manager,\n')]}, {'file': 'vllm/v1/worker/gpu/spec_decode/multi_module_mtp/speculator.py', 'edits': [('        # When all requests are decoding (no true prefills), each has\n        # num_speculative_steps + 1 tokens, enabling FULL graph replay.\n        uniform_token_count = get_uniform_decode_token_count(\n            num_reqs, num_tokens, max_query_len, input_batch.has_prefill\n        )\n        batch_desc, batch_sync = dispatch_cg_and_sync_dp(\n            self.cudagraph_manager,\n', '        # When all requests are decoding (no true prefills), each has\n        # num_speculative_steps + 1 tokens, enabling FULL graph replay.\n        uniform_token_count = get_uniform_decode_token_count(\n            num_reqs, num_tokens, max_query_len, input_batch.decode_graph_eligible\n        )\n        batch_desc, batch_sync = dispatch_cg_and_sync_dp(\n            self.cudagraph_manager,\n')]}, {'file': 'vllm/v1/worker/gpu/ubatch_utils.py', 'edits': [('            req_start:req_stop\n        ],\n        is_prefilling_np=input_batch.is_prefilling_np[req_start:req_stop],\n        input_ids=input_batch.input_ids[tok_start:tok_stop],\n        positions=input_batch.positions[tok_start:tok_stop],\n        is_padding=input_batch.is_padding[tok_start:tok_stop],\n', '            req_start:req_stop\n        ],\n        is_prefilling_np=input_batch.is_prefilling_np[req_start:req_stop],\n        prefill_runs_as_decode_np=(\n            None\n            if input_batch.prefill_runs_as_decode_np is None\n            else input_batch.prefill_runs_as_decode_np[req_start:req_stop]\n        ),\n        input_ids=input_batch.input_ids[tok_start:tok_stop],\n        positions=input_batch.positions[tok_start:tok_stop],\n        is_padding=input_batch.is_padding[tok_start:tok_stop],\n')]}, {'file': 'vllm/v1/worker/utils.py', 'edits': [('\n\ndef get_uniform_decode_token_count(\n    num_reqs: int, num_tokens: int, max_query_len: int, has_prefill: bool\n) -> int | None:\n    """Per-request token count of a uniform decode batch, or None."""\n    if not has_prefill and is_uniform_query_len(num_reqs, num_tokens, max_query_len):\n        return max_query_len\n    return None\n\n', '\n\ndef get_uniform_decode_token_count(\n    num_reqs: int, num_tokens: int, max_query_len: int, decode_graph_eligible: bool\n) -> int | None:\n    """Per-request token count of a uniform decode batch, or None."""\n    if decode_graph_eligible and is_uniform_query_len(\n        num_reqs, num_tokens, max_query_len\n    ):\n        return max_query_len\n    return None\n\n')]}]},
    {'id': 'pr-58275', 'default': False, 'why': 'vllm#58275 (in v0.31.0, after our e9757321 base): capture prefill kernels for mixed FULL CUDA graphs. Converted hunk by hunk from the PR diff (tests excluded; edge context trimmed to a unique match).', 'files': [{'file': 'vllm/v1/worker/gpu/cudagraph_utils.py', 'edits': [('                attn_groups,\n                kv_cache_config,\n                full_cudagraph=desc.cg_mode == CUDAGraphMode.FULL,\n                max_query_len=desc.max_query_len,\n                pcp_manager=pcp_manager,\n            )\n\n', '                attn_groups,\n                kv_cache_config,\n                full_cudagraph=desc.cg_mode == CUDAGraphMode.FULL,\n                max_query_len=desc.max_query_len or desc.uniform_token_count,\n                pcp_manager=pcp_manager,\n            )\n\n'), ('    max_query_len: int | None = None,\n    pcp_manager: "PCPManager | None" = None,\n) -> AttentionState:\n    input_batch = InputBatch.make_dummy(\n        num_reqs, num_tokens, input_buffers, max_query_len=max_query_len\n    )\n', '    max_query_len: int | None = None,\n    pcp_manager: "PCPManager | None" = None,\n) -> AttentionState:\n    if full_cudagraph and max_query_len is None:\n        # Mixed graphs can replay a single prefill spanning the entire batch,\n        # even when the dummy batch distributes one token to each request.\n        max_query_len = num_tokens\n    input_batch = InputBatch.make_dummy(\n        num_reqs, num_tokens, input_buffers, max_query_len=max_query_len\n    )\n')]}, {'file': 'vllm/v1/worker/gpu/spec_decode/autoregressive/cudagraph_utils.py', 'edits': [('                attn_groups,\n                kv_cache_config,\n                full_cudagraph=desc.cg_mode == CUDAGraphMode.FULL,\n            )\n\n            return lambda cg_mode: forward_fn(\n', '                attn_groups,\n                kv_cache_config,\n                full_cudagraph=desc.cg_mode == CUDAGraphMode.FULL,\n                max_query_len=desc.max_query_len or desc.uniform_token_count,\n            )\n\n            return lambda cg_mode: forward_fn(\n')]}]},
    {'id': 'pr-57105', 'default': False, 'why': 'vllm#57105 (in v0.31.0, after our e9757321 base): QSA indexer: avoid logits workspace memory fragmentation. Converted hunk by hunk from the PR diff (tests excluded; edge context trimmed to a unique match).', 'files': [{'file': 'vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py', 'edits': [('    page_table: torch.Tensor,\n    query_start_loc: torch.Tensor,\n    visible_blocks: torch.Tensor,\n    max_query_len: int,\n    logits_width: int,\n    query_offset: int,\n', '    page_table: torch.Tensor,\n    query_start_loc: torch.Tensor,\n    visible_blocks: torch.Tensor,\n    logits_workspace: torch.Tensor,\n    max_query_len: int,\n    logits_width: int,\n    query_offset: int,\n'), ('    assert visible_blocks.shape == (q.shape[0],)\n    assert 0 <= query_offset <= query_offset + num_queries <= q.shape[0]\n    assert 0 < logits_width <= page_table.shape[1] * k_cache.shape[1]\n\n    logits = torch.empty(\n        (num_queries, logits_width), dtype=torch.float32, device=q.device\n    )\n    # tuned on GB300\n    if k_cache.dtype == torch.float8_e4m3fn:\n        TILE_R, STAGES, num_warps = 32, 2, 8\n', '    assert visible_blocks.shape == (q.shape[0],)\n    assert 0 <= query_offset <= query_offset + num_queries <= q.shape[0]\n    assert 0 < logits_width <= page_table.shape[1] * k_cache.shape[1]\n    assert logits_workspace.is_contiguous()\n    assert logits_workspace.numel() >= num_queries * logits_width\n\n    # slice from pre-allocated workspace\n    logits = logits_workspace[: num_queries * logits_width].view(\n        num_queries, logits_width\n    )\n\n    # tuned on GB300\n    if k_cache.dtype == torch.float8_e4m3fn:\n        TILE_R, STAGES, num_warps = 32, 2, 8\n'), ('    logits_width = min(max(64, logits_width), page_table.shape[1] * k_cache.shape[1])\n\n    # chunk the inputs to keep temp logits below VLLM_SPARSE_INDEXER_MAX_LOGITS_MB\n    max_logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024\n    rows_per_chunk = max(1, max_logits_bytes // (logits_width * 4))\n    topk_workspace = torch.empty(\n        (_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device\n    )\n', '    logits_width = min(max(64, logits_width), page_table.shape[1] * k_cache.shape[1])\n\n    # chunk the inputs to keep temp logits below VLLM_SPARSE_INDEXER_MAX_LOGITS_MB\n    # always allocate the worst case to avoid memory fragmentation.\n    max_logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024\n    rows_per_chunk = max(1, max_logits_bytes // (logits_width * 4))\n\n    budget_bytes = max(max_logits_bytes, page_table.shape[1] * k_cache.shape[1] * 4)\n    logits_workspace = q.new_empty(budget_bytes // 4, dtype=torch.float32)\n\n    topk_workspace = torch.empty(\n        (_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device\n    )\n'), ('            page_table,\n            query_start_loc,\n            visible_blocks,\n            max_query_len,\n            logits_width,\n            query_offset=query_start,\n', '            page_table,\n            query_start_loc,\n            visible_blocks,\n            logits_workspace,\n            max_query_len,\n            logits_width,\n            query_offset=query_start,\n')]}]},
    {'id': 'pr-57107', 'default': False, 'why': 'vllm#57107 (in v0.31.0, after our e9757321 base): spec decode: avoid Triton recompiles in the acceptance estimator. Converted hunk by hunk from the PR diff (tests excluded; edge context trimmed to a unique match).', 'files': [{'file': 'vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py', 'edits': [('_INIT_BIAS = -0.2\n\n\n@triton.jit\ndef _accumulate_kernel(\n    info_ptr,\n    grad_ptr,\n', '_INIT_BIAS = -0.2\n\n\n@triton.jit(do_not_specialize=["num_reqs"])\ndef _accumulate_kernel(\n    info_ptr,\n    grad_ptr,\n'), ('    tl.store(counts_ptr + k, 0.0, mask=mask)\n\n\n@triton.jit\ndef _local_max_sumexp_kernel(\n    local_max_ptr,\n    local_max_stride,\n', '    tl.store(counts_ptr + k, 0.0, mask=mask)\n\n\n@triton.jit(do_not_specialize=["num_tokens"])\ndef _local_max_sumexp_kernel(\n    local_max_ptr,\n    local_max_stride,\n'), ('    )\n\n\n@triton.jit\ndef _predict_kernel(\n    features_ptr,\n    features_stride,\n', '    )\n\n\n@triton.jit(do_not_specialize=["num_tokens"])\ndef _predict_kernel(\n    features_ptr,\n    features_stride,\n'), ('            self.predictions.stride(0),\n            self.counts,\n            num_reqs,\n            BLOCK_R=triton.next_power_of_2(max(num_reqs, 1)),\n        )\n\n        self._steps_since_refit += 1\n', '            self.predictions.stride(0),\n            self.counts,\n            num_reqs,\n            BLOCK_R=max(256, triton.next_power_of_2(num_reqs)),\n            num_warps=1 if num_reqs <= 256 else 4,\n        )\n\n        self._steps_since_refit += 1\n')]}]},
    {'id': 'kv-copy-chunked', 'default': False, 'why': 'copy_kv_cache_blocks_inplace (copy-on-write for partial prefix-cache hits) gathered all block copies at once: with a block-compact KV layout a block spans every layer, and 25 new requests needed a 1.08 GiB temporary that the memory profile never saw (OOM on the NVFP4 KV server). Now in slices of 4 blocks; same result (destinations are fresh blocks).', 'file': 'vllm/v1/worker/utils.py', 'edits': [('        blocks[dst] = blocks[src]\n', '        # arcagi3 runtime_patches kv-copy-chunked: copy in slices of 4 blocks. Under a block-compact\n        # layout a block spans every layer, and one gather of all copies took > 1 GiB that the memory\n        # profile never saw (25 new requests with partial prefix hits ran the GPU out of memory). The\n        # destinations are freshly allocated blocks, never a source in the same batch.\n        for i in range(0, src.numel(), 4):\n            blocks[dst[i : i + 4]] = blocks[src[i : i + 4]]\n')]},
    {'id': 'qsa-kv-nvfp4', 'default': False, 'why': "The QSA main K/V cache in NVFP4 (serve with --kv-cache-dtype nvfp4; qsa-fused-prepare must be off: it writes the fp8 cache itself). A port of vllm#54846 onto our base: the QSA backend accepts nvfp4, its customize_spec / the owner's get_kv_cache_spec give K and V separate head slots of 128 data + 16 scale bytes (576 B per token per layer vs 1024 for fp8), the page layout is forced head-major (serve with VLLM_KV_CACHE_LAYOUT=BLHNC; asserted), vLLM's reshape_and_cache_flash writes it (K scales linear, V scales swizzled, checked against the source), and the read is our split-K sparse kernel with the sm_120a E2M1x2 hardware conversion (66 vs 60 us for fp8 at 56 decode rows). Changes outputs: on real Q/K/V of layers 3 and 27 the attention error is 6.1% vs 1.8% for fp8; vllm#54846 measured +0.37-0.59% perplexity and 1.62x KV tokens at equal memory on this model.", 'files': [{'file': 'vllm/models/qwen4_exp/nvidia/qsa.py', 'edits': [('from vllm.utils.torch_utils import (\n    kv_cache_dtype_str_to_dtype,\n)\n', 'from vllm.utils.torch_utils import (\n    get_dtype_size,\n    kv_cache_dtype_str_to_dtype,\n    nvfp4_kv_cache_full_dim,\n    nvfp4_split_data_scale,\n)\n'), ('from vllm.v1.kv_cache_interface import (\n    FullAttentionSpec,\n    KVCacheSpec,\n    get_kv_quant_mode,\n)\n', 'from vllm.v1.kv_cache_interface import (\n    FullAttentionSpec,\n    KVCacheSpec,\n    get_kv_quant_mode,\n)\nfrom vllm.v1.kv_cache_layout import KVCacheLayout\n\n\ndef _arc3_nvfp4_attention_spec(spec):\n    """arcagi3 runtime_patches qsa-kv-nvfp4: the NVFP4 page geometry of a QSA main-cache spec - K and V\n    in separate head slots (all K heads, then all V heads) of head_size // 2 + head_size // 16 bytes\n    (fp4 data + fp8 block scales). Idempotent."""\n    if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_nvfp4:\n        return spec\n    from dataclasses import replace\n\n    return replace(\n        spec,\n        num_head_slots=2 * spec.num_kv_heads,\n        state_content_bytes=nvfp4_kv_cache_full_dim(spec.head_size) * get_dtype_size(spec.dtype),\n    )\n\n\ndef _arc3_nvfp4_cache_views(kv_cache, num_kv_heads):\n    """Split a packed NVFP4 QSA cache [B, 2 * H, N, 144] into (k_data, k_scales, v_data, v_scales),\n    each [B, N, H, 128 | 16], with the byte arithmetic of nvfp4_split_data_scale (the writer side)."""\n    if kv_cache.stride(1) != kv_cache.shape[2] * kv_cache.stride(2):\n        raise RuntimeError(\n            "QSA NVFP4 needs a head-major KV cache layout (VLLM_KV_CACHE_LAYOUT=BLHNC)"\n        )\n    k_data, k_scales = nvfp4_split_data_scale(kv_cache[:, :num_kv_heads].transpose(1, 2))\n    v_data, v_scales = nvfp4_split_data_scale(kv_cache[:, num_kv_heads:].transpose(1, 2))\n    return k_data, k_scales, v_data, v_scales\n'), ('        "fp8",\n        "fp8_e4m3",\n    ]\n\n    @classmethod\n    def supports_kv_cache_dtype', '        "fp8",\n        "fp8_e4m3",\n        "nvfp4",\n    ]\n\n    @classmethod\n    def supports_kv_cache_dtype'), ('    @classmethod\n    def is_sparse(cls) -> bool:\n        return True\n', '    @classmethod\n    def is_sparse(cls) -> bool:\n        return True\n\n    @classmethod\n    def customize_spec(cls, spec):\n        # arcagi3 runtime_patches qsa-kv-nvfp4: the hybrid page planner sizes pages through this hook\n        return _arc3_nvfp4_attention_spec(super().customize_spec(spec))\n\n    @classmethod\n    def supported_kv_cache_layouts(cls):\n        # arcagi3 runtime_patches qsa-kv-nvfp4: an NVFP4 page is [K data | K scales | V data | V scales],\n        # which needs a head-major block interior (token-major interleaves the K and V slots per token)\n        from vllm.config import get_current_vllm_config_or_none\n\n        cfg = get_current_vllm_config_or_none()\n        dtype = getattr(getattr(cfg, "cache_config", None), "cache_dtype", "auto")\n        if isinstance(dtype, str) and dtype.startswith("nvfp4"):\n            return (KVCacheLayout.LBHNC, KVCacheLayout.BLHNC)\n        return super().supported_kv_cache_layouts()\n'), ('        if kv_cache_dtype in ("fp8", "fp8_e4m3"):\n            kv_cache_dtype = "auto"\n', '        if kv_cache_dtype in ("fp8", "fp8_e4m3", "nvfp4"):\n            kv_cache_dtype = "auto"\n'), ('        if self.kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3"):\n            raise NotImplementedError(\n                "Qwen4Exp QSA requires a BF16 or FP8-e4m3 main KV cache"\n            )\n        self.supports_quant_query_input = False\n', '        if self.kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3", "nvfp4"):\n            raise NotImplementedError(\n                "Qwen4Exp QSA requires a BF16, FP8-e4m3 or NVFP4 main KV cache"\n            )\n        self.supports_quant_query_input = False\n        # arcagi3 runtime_patches qsa-kv-nvfp4: strided views on the packed cache, built once per buffer\n        self._arc3_nvfp4_views = None\n\n    def _arc3_nvfp4_views_for(self, kv_cache):\n        cached = self._arc3_nvfp4_views\n        if cached is None or cached[0] != kv_cache.data_ptr():\n            cached = (kv_cache.data_ptr(), _arc3_nvfp4_cache_views(kv_cache, self.num_kv_heads))\n            self._arc3_nvfp4_views = cached\n        return cached[1]\n\n    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):\n        if self.kv_cache_dtype != "nvfp4":\n            return super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)\n        n = self.num_kv_heads\n        import os\n\n        if os.environ.get("VLLM_ARC3_NVFP4_SEARCH_WRITER", "0") == "1":\n            # arcagi3 runtime_patches qsa-kv-nvfp4: the writer with per-group scale search\n            from .ops.qsa import qsa_write_cache_nvfp4\n\n            key_data, key_scale, value_data, value_scale = self._arc3_nvfp4_views_for(kv_cache)\n            qsa_write_cache_nvfp4(\n                key.view(key.shape[0], n, -1),\n                value.view(value.shape[0], n, -1),\n                key_data,\n                key_scale,\n                value_data,\n                value_scale,\n                slot_mapping,\n                layer._k_scale_float,\n                layer._v_scale_float,\n            )\n            return None\n        # arcagi3 runtime_patches qsa-kv-nvfp4: K and V live in separate head slots of the packed\n        # [B, 2n, N, 144] cache; reshape_and_cache_flash takes the [B, N, n, 144] views for nvfp4\n        from vllm.v1.attention.backends.fa_utils import reshape_and_cache_flash\n\n        reshape_and_cache_flash(\n            key,\n            value,\n            kv_cache[:, :n].transpose(1, 2),\n            kv_cache[:, n:].transpose(1, 2),\n            slot_mapping,\n            self.kv_cache_dtype,\n            layer._k_scale,\n            layer._v_scale,\n        )\n        return None\n'), ('        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)\n        k_scale = v_scale = None\n', '        if self.kv_cache_dtype == "nvfp4":\n            # arcagi3 runtime_patches qsa-kv-nvfp4: the NVFP4 read (hardware E2M1 decode, split-K)\n            key_data, key_scale, value_data, value_scale = self._arc3_nvfp4_views_for(kv_cache)\n            from .ops.qsa import qsa_sparse_paged_attention_nvfp4\n\n            qsa_sparse_paged_attention_nvfp4(\n                query[:num_tokens],\n                key_data,\n                key_scale,\n                value_data,\n                value_scale,\n                logical_indices,\n                attn_metadata.block_table,\n                token_to_req,\n                use_prefill_config,\n                output[:num_tokens],\n                layer._k_scale_float,\n                layer._v_scale_float,\n                output_gate=output_gate[:num_tokens],\n            )\n            return output\n        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)\n        k_scale = v_scale = None\n'), ('            "fp8",\n            "fp8_e4m3",\n        ):\n            raise NotImplementedError(\n                "Qwen4Exp QSA requires a BF16 or FP8-e4m3 main KV cache"\n            )\n', '            "fp8",\n            "fp8_e4m3",\n            "nvfp4",\n        ):\n            raise NotImplementedError(\n                "Qwen4Exp QSA requires a BF16, FP8-e4m3 or NVFP4 main KV cache"\n            )\n'), ('    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:\n        return FullAttentionSpec(\n            block_size=vllm_config.cache_config.block_size,\n            num_kv_heads=self.num_kv_heads,\n            head_size=self.head_dim,\n            head_size_v=self.head_dim,\n            dtype=self.kv_cache_torch_dtype,\n            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),\n        )\n', '    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:\n        # arcagi3 runtime_patches qsa-kv-nvfp4: the NVFP4 geometry here as well as in customize_spec\n        return _arc3_nvfp4_attention_spec(\n            FullAttentionSpec(\n                block_size=vllm_config.cache_config.block_size,\n                num_kv_heads=self.num_kv_heads,\n                head_size=self.head_dim,\n                head_size_v=self.head_dim,\n                dtype=self.kv_cache_torch_dtype,\n                kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),\n            )\n        )\n')]}, {'file': 'vllm/models/qwen4_exp/nvidia/ops/qsa.py', 'edits': [('\n\ndef qsa_store_cache_rows(', '\n\n\n# arcagi3 runtime_patches qsa-kv-nvfp4 (port of vllm#54846\'s read branch): the QSA main K/V cache in NVFP4 as\n# vLLM\'s reshape_and_cache_flash writes it - per K/V head slot 128 bytes of E2M1 pairs (even element in the low\n# nibble) in a data plane and 16 E4M3 block scales in a scale plane (nvfp4_split_data_scale); K scales linear,\n# V scales swizzled within groups of 4 rows: (t, s) -> ((t // 4) * 4 + s // 4, (s % 4) * 4 + t % 4). E2M1 pairs\n# are decoded by the sm_120a hardware conversion (cvt.rn.f16x2.e2m1x2).\n@triton.jit\ndef _arc3_e2m1_value(mag):\n    # E2M1 magnitude code 0..7 -> 0, .5, 1, 1.5, 2, 3, 4, 6\n    v = (0x3F000000 + (mag.to(tl.int32) << 22)).to(tl.float32, bitcast=True)\n    return tl.where(mag == 0, 0.0, tl.where(mag == 1, 0.5, v))\n\n\n@triton.jit\ndef _arc3_e2m1_code(a):\n    # |x| / scale -> nearest E2M1 magnitude code\n    return (\n        (a > 0.25).to(tl.int32) + (a > 0.75).to(tl.int32) + (a > 1.25).to(tl.int32)\n        + (a > 1.75).to(tl.int32) + (a > 2.5).to(tl.int32) + (a > 3.5).to(tl.int32)\n        + (a > 5.0).to(tl.int32)\n    )\n\n\n@triton.jit\ndef _arc3_nvfp4_write_kernel(\n    src_ptr, slot_ptr, data_ptr, scale_ptr, inv_global, stride_src_tok, stride_src_head,\n    sd_blk, sd_tok, sd_head, ss_blk, ss_tok, ss_head,\n    PAGE: tl.constexpr, HEAD_DIM: tl.constexpr, SWIZZLED: tl.constexpr,\n):\n    # One (token, kv head): per 16-element group the E4M3 block scale amax / f, f in 6, 5.5, .., 4,\n    # with the least squared error after rounding (f = 6 is vLLM\'s writer, so never worse).\n    t = tl.program_id(0)\n    h = tl.program_id(1)\n    slot = tl.load(slot_ptr + t).to(tl.int64)\n    if slot < 0:\n        return\n    page = slot // PAGE\n    off = slot % PAGE\n    G: tl.constexpr = HEAD_DIM // 16\n    x = tl.load(src_ptr + t * stride_src_tok + h * stride_src_head + tl.arange(0, HEAD_DIM))\n    xg = tl.reshape(x.to(tl.float32) * inv_global, (G, 16))\n    a = tl.abs(xg)\n    amax = tl.max(a, axis=1)\n    best_err = tl.full((G,), float("inf"), tl.float32)\n    best_s = tl.zeros((G,), tl.float32)\n    for i in tl.static_range(5):\n        s = tl.minimum(amax / (6.0 - 0.5 * i), 448.0).to(tl.float8e4nv).to(tl.float32)\n        s_div = tl.where(s > 0, s, 1.0)\n        q = _arc3_e2m1_value(_arc3_e2m1_code(a / s_div[:, None])) * s[:, None]\n        err = tl.sum((q - a) * (q - a), axis=1)\n        take = err < best_err\n        best_err = tl.where(take, err, best_err)\n        best_s = tl.where(take, s, best_s)\n    s_div = tl.where(best_s > 0, best_s, 1.0)\n    mag = tl.where(best_s[:, None] > 0, _arc3_e2m1_code(a / s_div[:, None]), 0)\n    code = mag | (((xg < 0) & (mag > 0)).to(tl.int32) << 3)\n    even, odd = tl.split(tl.reshape(code, (HEAD_DIM // 2, 2)))\n    tl.store(\n        data_ptr + page * sd_blk + off * sd_tok + h * sd_head + tl.arange(0, HEAD_DIM // 2),\n        (even | (odd << 4)).to(tl.uint8),\n    )\n    g = tl.arange(0, G)\n    if SWIZZLED:\n        row = (off // 4) * 4 + g // 4\n        col = (g % 4) * 4 + off % 4\n    else:\n        row = off + g * 0\n        col = g\n    tl.store(\n        scale_ptr + page * ss_blk + row * ss_tok + h * ss_head + col,\n        tl.cast(best_s.to(tl.float8e4nv), tl.uint8, bitcast=True),\n    )\n\n\ndef qsa_write_cache_nvfp4(\n    key: torch.Tensor,\n    value: torch.Tensor,\n    key_data: torch.Tensor,\n    key_scale: torch.Tensor,\n    value_data: torch.Tensor,\n    value_scale: torch.Tensor,\n    slot_mapping: torch.Tensor,\n    k_scale: float,\n    v_scale: float,\n) -> None:\n    """The NVFP4 QSA cache writer with per-group scale search: key / value [T, kv_heads, head_dim]\n    into the planes of _arc3_nvfp4_cache_views (K scales linear, V scales swizzled, as\n    reshape_and_cache_flash), slot = page * page_size + offset, negative slots skipped."""\n    num_tokens = key.shape[0]\n    if num_tokens == 0:\n        return\n    key_scale = key_scale.view(torch.uint8)\n    value_scale = value_scale.view(torch.uint8)\n    for src, data, scale, glob, swizzled in (\n        (key, key_data, key_scale, k_scale, False),\n        (value, value_data, value_scale, v_scale, True),\n    ):\n        _arc3_nvfp4_write_kernel[(num_tokens, src.shape[1])](\n            src, slot_mapping, data, scale, 1.0 / float(glob), src.stride(0), src.stride(1),\n            data.stride(0), data.stride(1), data.stride(2),\n            scale.stride(0), scale.stride(1), scale.stride(2),\n            PAGE=data.shape[1], HEAD_DIM=src.shape[2], SWIZZLED=swizzled, num_warps=1,\n        )\n\n\n@triton.jit\ndef _arc3_cvt_e2m1x2(packed):\n    return tl.inline_asm_elementwise(\n        """\n        {\n        .reg .b8 t;\n        .reg .b32 r;\n        cvt.u8.u32 t, $2;\n        cvt.rn.f16x2.e2m1x2 r, t;\n        mov.b32 {$0, $1}, r;\n        }\n        """,\n        "=h,=h,r",\n        [packed.to(tl.int32)],\n        dtype=(tl.float16, tl.float16),\n        is_pure=True,\n        pack=1,\n    )\n\n\n@triton.jit\ndef _arc3_nvfp4_tile(\n    data_ptr, scale_ptr, page, offset, kv_head,\n    sd_blk, sd_tok, sd_head, ss_blk, ss_tok, ss_head, valid,\n    BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr, SWIZZLED: tl.constexpr,\n):\n    packed = tl.load(\n        data_ptr + page[:, None] * sd_blk + offset[:, None] * sd_tok + kv_head * sd_head\n        + tl.arange(0, HEAD_DIM // 2)[None, :],\n        mask=valid[:, None], other=0,\n    )\n    lo, hi = _arc3_cvt_e2m1x2(packed)\n    vals = tl.reshape(tl.join(lo, hi), (BLOCK_N, HEAD_DIM)).to(tl.float32)\n    groups = tl.arange(0, HEAD_DIM // 16)[None, :]\n    if SWIZZLED:\n        rows = (offset[:, None] // 4) * 4 + groups // 4\n        cols = (groups % 4) * 4 + offset[:, None] % 4\n    else:\n        rows = offset[:, None] + groups * 0\n        cols = groups + offset[:, None] * 0\n    sc = tl.load(\n        scale_ptr + page[:, None] * ss_blk + rows * ss_tok + kv_head * ss_head + cols,\n        mask=valid[:, None], other=0,\n    )\n    sc = tl.cast(sc, tl.float8e4nv, bitcast=True).to(tl.float32)\n    return tl.reshape(\n        tl.reshape(vals, (BLOCK_N, HEAD_DIM // 16, 16)) * sc[:, :, None], (BLOCK_N, HEAD_DIM)\n    )\n\n\n@triton.jit(do_not_specialize=["num_rows", "num_requests"])\ndef _arc3_qsa_nvfp4_splitk_kernel(\n    q_ptr, kd_ptr, ks_ptr, vd_ptr, vs_ptr, indices_ptr, block_table_ptr, token_to_req_ptr,\n    partial_output_ptr, partial_lse_ptr, softmax_scale, output_scale,\n    stride_q_row, stride_q_head,\n    kd_blk, kd_tok, kd_head, ks_blk, ks_tok, ks_head,\n    vd_blk, vd_tok, vd_head, vs_blk, vs_tok, vs_head,\n    stride_indices_row, stride_table_req, num_rows, num_cache_blocks, num_requests,\n    TOPK: tl.constexpr, PAGE_SIZE: tl.constexpr, PAGE_TABLE_WIDTH: tl.constexpr,\n    GROUP_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr, NUM_QUERY_HEADS: tl.constexpr,\n    NUM_SPLITS: tl.constexpr, NUM_TILES: tl.constexpr, BLOCK_M: tl.constexpr,\n    BLOCK_N: tl.constexpr,\n) -> None:\n    row = tl.program_id(0)\n    kv_head = tl.program_id(1)\n    split_id = tl.program_id(2)\n    request = tl.load(token_to_req_ptr + row)\n    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)\n    valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)\n    head_offsets = tl.arange(0, BLOCK_M)\n    dim_offsets = tl.arange(0, HEAD_DIM)\n    column_offsets = tl.arange(0, BLOCK_N)\n    first_head = kv_head * GROUP_SIZE\n    query = tl.load(\n        q_ptr + row * stride_q_row + (first_head + head_offsets[:, None]) * stride_q_head\n        + dim_offsets[None, :],\n        mask=head_offsets[:, None] < GROUP_SIZE, other=0.0,\n    )\n    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)\n    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)\n    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)\n    score_scale = softmax_scale * 1.4426950408889634\n    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))\n    for tile in range(split_id, tile_end, NUM_SPLITS):\n        columns = tile * BLOCK_N + column_offsets\n        logical_token = tl.load(\n            indices_ptr + row * stride_indices_row + columns, mask=columns < TOPK, other=-1\n        )\n        safe_token = tl.maximum(logical_token, 0)\n        logical_page = safe_token // PAGE_SIZE\n        page_offset = safe_token % PAGE_SIZE\n        valid = (\n            (request >= 0) & (request < num_requests) & (logical_token >= 0)\n            & (logical_page < PAGE_TABLE_WIDTH)\n        )\n        physical_page = tl.load(\n            block_table_ptr + safe_request * stride_table_req\n            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),\n            mask=valid, other=-1,\n        )\n        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)\n        safe_page = tl.maximum(physical_page, 0).to(tl.int64)\n        keys = _arc3_nvfp4_tile(\n            kd_ptr, ks_ptr, safe_page, page_offset, kv_head, kd_blk, kd_tok, kd_head,\n            ks_blk, ks_tok, ks_head, valid, BLOCK_N, HEAD_DIM, False,\n        )\n        scores = tl.dot(query, tl.trans(keys.to(query.dtype))) * score_scale\n        scores = tl.where(valid[None, :], scores, -1.0e20)\n        next_max = tl.maximum(max_value, tl.max(scores, axis=1))\n        alpha = tl.math.exp2(max_value - next_max)\n        probabilities = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)\n        values = _arc3_nvfp4_tile(\n            vd_ptr, vs_ptr, safe_page, page_offset, kv_head, vd_blk, vd_tok, vd_head,\n            vs_blk, vs_tok, vs_head, valid, BLOCK_N, HEAD_DIM, True,\n        )\n        accumulator = tl.dot(\n            probabilities.to(tl.float16), values.to(tl.float16), acc=accumulator * alpha[:, None]\n        )\n        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)\n        max_value = next_max\n    has_values = normalizer > 0\n    normalized = tl.where(\n        has_values[:, None],\n        accumulator * (output_scale / tl.maximum(normalizer, 1.0e-20))[:, None],\n        0.0,\n    )\n    lse = tl.where(\n        has_values, max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf")\n    )\n    partial_row = (split_id * num_rows + row).to(tl.int64)\n    tl.store(\n        partial_output_ptr\n        + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None]) * HEAD_DIM\n        + dim_offsets[None, :],\n        normalized, mask=head_offsets[:, None] < GROUP_SIZE,\n    )\n    tl.store(\n        partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,\n        lse, mask=head_offsets < GROUP_SIZE,\n    )\n\n\ndef qsa_sparse_paged_attention_nvfp4(\n    q: torch.Tensor,\n    key_data: torch.Tensor,\n    key_scale: torch.Tensor,\n    value_data: torch.Tensor,\n    value_scale: torch.Tensor,\n    logical_indices: torch.Tensor,\n    block_table: torch.Tensor,\n    token_to_req: torch.Tensor,\n    use_prefill_config: bool,\n    out: torch.Tensor,\n    k_scale: float,\n    v_scale: float,\n    *,\n    output_gate: torch.Tensor,\n) -> torch.Tensor:\n    """qsa_sparse_paged_attention over an NVFP4 main cache: data / scale planes\n    [blocks, page, kv_heads, 128 | 16] (K scales linear, V scales swizzled), the\n    per-layer global scales as host floats. Always split-K + the shared merge."""\n    if not q.shape[0]:\n        return out\n    rows, num_heads, head_dim = q.shape\n    kv_heads = key_data.shape[2]\n    group_size = num_heads // kv_heads\n    selection_width = logical_indices.shape[1] - 1\n    block_n, warps, num_tiles, num_splits = _select_config(\n        rows, kv_heads, use_prefill_config, selection_width, True\n    )\n    # BLOCK_N 32 everywhere: the fastest NVFP4 tile on RTX PRO 6000 (vllm#54846 measured 1.7x over 64),\n    # and the fp8 table\'s 128-wide prefill tiles exceed SM120\'s shared memory with the FP4 decode\n    block_n = 32\n    if not use_prefill_config and rows * kv_heads <= 128:\n        # decode rows: measured best for the NVFP4 read\n        warps = 4\n        num_splits = min(8, triton.cdiv(selection_width, block_n))\n    num_tiles = triton.cdiv(selection_width, block_n)\n    num_splits = min(num_splits, num_tiles)\n    partial_output = torch.empty(\n        (num_splits, rows, num_heads, head_dim), dtype=torch.float32, device=q.device\n    )\n    partial_lse = torch.empty((num_splits, rows, num_heads), dtype=torch.float32, device=q.device)\n    key_scale = key_scale.view(torch.uint8)\n    value_scale = value_scale.view(torch.uint8)\n    _arc3_qsa_nvfp4_splitk_kernel[(rows, kv_heads, num_splits)](\n        q, key_data, key_scale, value_data, value_scale, logical_indices, block_table,\n        token_to_req, partial_output, partial_lse, (head_dim**-0.5) * float(k_scale),\n        float(v_scale), q.stride(0), q.stride(1),\n        key_data.stride(0), key_data.stride(1), key_data.stride(2),\n        key_scale.stride(0), key_scale.stride(1), key_scale.stride(2),\n        value_data.stride(0), value_data.stride(1), value_data.stride(2),\n        value_scale.stride(0), value_scale.stride(1), value_scale.stride(2),\n        logical_indices.stride(0), block_table.stride(0), rows, key_data.shape[0],\n        block_table.shape[0],\n        TOPK=selection_width, PAGE_SIZE=key_data.shape[1],\n        PAGE_TABLE_WIDTH=block_table.shape[1], GROUP_SIZE=group_size, HEAD_DIM=head_dim,\n        NUM_QUERY_HEADS=num_heads, NUM_SPLITS=num_splits, NUM_TILES=num_tiles,\n        BLOCK_M=triton.next_power_of_2(group_size), BLOCK_N=block_n,\n        num_warps=warps, num_stages=2,\n    )\n    gate = output_gate.view_as(q)\n    _qsa_merge_splitk_kernel[(rows, num_heads)](\n        partial_output, partial_lse, out, gate, out.stride(0), out.stride(1),\n        gate.stride(0), gate.stride(1), rows, HEAD_DIM=head_dim, NUM_QUERY_HEADS=num_heads,\n        NUM_SPLITS=num_splits, BLOCK_SPLITS=triton.next_power_of_2(num_splits),\n        num_warps=2, num_stages=1,\n    )\n    return out\n\n\ndef qsa_store_cache_rows(')]}, {'file': 'vllm/platforms/interface.py', 'edits': [('            attn_page_size_1_token = backend_cls.customize_spec(\n                attn_spec\n            ).page_size_bytes\n', '            aligned_spec = backend_cls.customize_spec(attn_spec)\n            if aligned_spec.state_content_bytes is None and kv_quant_mode.is_nvfp4:\n                # arcagi3 runtime_patches qsa-kv-nvfp4 (vllm#54846): a backend that does not customize\n                # the nvfp4 page geometry would size the block against a page that does not exist\n                from dataclasses import replace\n\n                from vllm.utils.torch_utils import get_dtype_size, nvfp4_kv_cache_full_dim\n\n                aligned_spec = replace(\n                    aligned_spec,\n                    num_head_slots=2 * aligned_spec.num_kv_heads,\n                    state_content_bytes=(\n                        nvfp4_kv_cache_full_dim(aligned_spec.head_size)\n                        * get_dtype_size(aligned_spec.dtype)\n                    ),\n                )\n            attn_page_size_1_token = aligned_spec.page_size_bytes\n')]}, {'file': 'vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py', 'edits': [('    kv_cache = owner.kv_cache\n    assert kv_cache.numel()\n    attention_profiles = warmup_qsa_sparse_paged_attention(\n', '    kv_cache = owner.kv_cache\n    assert kv_cache.numel()\n    if getattr(owner, "kv_cache_dtype", None) == "nvfp4":\n        # arcagi3 runtime_patches qsa-kv-nvfp4: the NVFP4 read compiles on first use (dummy runs)\n        return\n    attention_profiles = warmup_qsa_sparse_paged_attention(\n')]}]},
    {
        "id": "qsa-kv-nvfp4-sm90",
        "default": False,
        "requires": ["qsa-kv-nvfp4"],
        "why": (
            "qsa-kv-nvfp4 on Hopper (the cluster's H100 / H200 / GH200), for quality A/Bs at equal "
            "work tokens: the read's cvt.rn.f16x2.e2m1x2 exists only on sm_100a / sm_120a, and vLLM's "
            "NVFP4 cache writer is Blackwell-only. Below sm100 the read decodes the E2M1 codes in "
            "arithmetic (exact: every E2M1 value is an fp16; slower, which a work-token budget does "
            "not see) and the cache is written by the Triton writer with the scale search off (f = 6 "
            "only: vLLM's amax / 6 block scale, so the cache holds what the RTX writer writes). On "
            "sm100+ nothing changes (hardware decode, vLLM's writer; VLLM_ARC3_NVFP4_SEARCH_WRITER as "
            "before)."
        ),
        "files": [
            {
                "file": "vllm/models/qwen4_exp/nvidia/ops/qsa.py",
                "edits": [
                    (
                        "    PAGE: tl.constexpr, HEAD_DIM: tl.constexpr, SWIZZLED: tl.constexpr,\n"
                        "):\n    # One (token, kv head)",
                        "    PAGE: tl.constexpr, HEAD_DIM: tl.constexpr, SWIZZLED: tl.constexpr,\n"
                        "    STEPS: tl.constexpr,\n):\n    # One (token, kv head)",
                    ),
                    (
                        "    for i in tl.static_range(5):\n        s = tl.minimum(amax / (6.0 - 0.5 * i), 448.0)",
                        "    for i in tl.static_range(STEPS):  # (1: f = 6 only)\n"
                        "        s = tl.minimum(amax / (6.0 - 0.5 * i), 448.0)",
                    ),
                    (
                        "    k_scale: float,\n    v_scale: float,\n) -> None:\n"
                        '    """The NVFP4 QSA cache writer with per-group scale search:',
                        "    k_scale: float,\n    v_scale: float,\n    search: bool = True,\n) -> None:\n"
                        '    """(qsa-kv-nvfp4-sm90: search=False = f = 6 only, vLLM\'s writer)\n'
                        "    The NVFP4 QSA cache writer with per-group scale search:",
                    ),
                    (
                        "            PAGE=data.shape[1], HEAD_DIM=src.shape[2], SWIZZLED=swizzled, num_warps=1,\n",
                        "            PAGE=data.shape[1], HEAD_DIM=src.shape[2], SWIZZLED=swizzled,\n"
                        "            STEPS=5 if search else 1, num_warps=1,\n",
                    ),
                    (
                        "\n\n@triton.jit\ndef _arc3_nvfp4_tile(\n",
                        "\n\n@triton.jit\ndef _arc3_e2m1_decode(code):\n"
                        "    # (qsa-kv-nvfp4-sm90: no E2M1 conversion instruction below sm100) a 4-bit E2M1 code\n"
                        "    # (sign in bit 3) -> its exact value\n"
                        "    c = code.to(tl.int32)\n"
                        "    v = _arc3_e2m1_value(c & 7)\n"
                        "    return tl.where((c & 8) != 0, -v, v)\n"
                        "\n\n@triton.jit\ndef _arc3_nvfp4_tile(\n",
                    ),
                    (
                        "    BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr, SWIZZLED: tl.constexpr,\n"
                        "):\n    packed = tl.load(",
                        "    BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr, SWIZZLED: tl.constexpr,\n"
                        "    HW_CVT: tl.constexpr,\n):\n    packed = tl.load(",
                    ),
                    (
                        "    lo, hi = _arc3_cvt_e2m1x2(packed)\n",
                        "    if HW_CVT:\n"
                        "        lo, hi = _arc3_cvt_e2m1x2(packed)\n"
                        "    else:  # (the even element is in the low nibble)\n"
                        "        lo = _arc3_e2m1_decode(packed & 15).to(tl.float16)\n"
                        "        hi = _arc3_e2m1_decode(packed >> 4).to(tl.float16)\n",
                    ),
                    (
                        "            ks_blk, ks_tok, ks_head, valid, BLOCK_N, HEAD_DIM, False,\n",
                        "            ks_blk, ks_tok, ks_head, valid, BLOCK_N, HEAD_DIM, False, HW_CVT,\n",
                    ),
                    (
                        "            vs_blk, vs_tok, vs_head, valid, BLOCK_N, HEAD_DIM, True,\n",
                        "            vs_blk, vs_tok, vs_head, valid, BLOCK_N, HEAD_DIM, True, HW_CVT,\n",
                    ),
                    (
                        "    vd_blk, vd_tok, vd_head, vs_blk, vs_tok, vs_head,\n"
                        "    stride_indices_row, stride_table_req, num_rows, num_cache_blocks, num_requests,\n",
                        "    vd_blk, vd_tok, vd_head, vs_blk, vs_tok, vs_head,\n"
                        "    stride_indices_row, stride_table_req, num_rows, num_cache_blocks, num_requests,\n"
                        "    HW_CVT: tl.constexpr,\n",
                    ),
                    (
                        "        value_scale.stride(0), value_scale.stride(1), value_scale.stride(2),\n"
                        "        logical_indices.stride(0), block_table.stride(0), rows, key_data.shape[0],\n"
                        "        block_table.shape[0],\n"
                        "        TOPK=selection_width,",
                        "        value_scale.stride(0), value_scale.stride(1), value_scale.stride(2),\n"
                        "        logical_indices.stride(0), block_table.stride(0), rows, key_data.shape[0],\n"
                        "        block_table.shape[0],\n"
                        "        HW_CVT=torch.cuda.get_device_capability(q.device)[0] >= 10,  # (qsa-kv-nvfp4-sm90)\n"
                        "        TOPK=selection_width,",
                    ),
                ],
            },
            {
                "file": "vllm/models/qwen4_exp/nvidia/qsa.py",
                "edits": [
                    (
                        '        if os.environ.get("VLLM_ARC3_NVFP4_SEARCH_WRITER", "0") == "1":\n',
                        '        search = os.environ.get("VLLM_ARC3_NVFP4_SEARCH_WRITER", "0") == "1"\n'
                        "        # (qsa-kv-nvfp4-sm90: below sm100 always this writer, without the search unless asked)\n"
                        "        if search or torch.cuda.get_device_capability(key.device)[0] < 10:\n",
                    ),
                    (
                        "                layer._k_scale_float,\n                layer._v_scale_float,\n"
                        "            )\n            return None\n",
                        "                layer._k_scale_float,\n                layer._v_scale_float,\n"
                        "                search=search,\n            )\n            return None\n",
                    ),
                ],
            },
        ],
    },
    {'id': 'qsa-fp8-retune', 'default': False, 'why': "The fp8 QSA sparse-attention read's sm_120 config table (block_n, splits, warps per base_programs = rows x kv heads) re-measured on the RTX PRO 6000 Max-Q at the row counts the server runs; the stock table's 128-wide tiles were up to 2x slower: MTP draft steps at 14-16 sequences 38 -> 18 us, verify at 20 / 24 / 28 sequences 136 -> 68, 170 -> 100, 190 -> 122 us, 128-row mixed batches 202 -> 105 us, 14 sequences 53 -> 50 us, mid-size prefills -4%. Same kernel, only the split of the work changes (outputs equal up to the fp32 summation order of the split-K merge).", 'files': [{'file': 'vllm/models/qwen4_exp/nvidia/ops/qsa.py', 'edits': [('    if is_fp8:\n        if base_programs > 2048:\n            return (32, 2, 1) if use_prefill_config else (64, 1, 2)\n        if base_programs <= 24:\n            return 64, 64, 8\n        if base_programs <= 32:\n            return 128, 8, 4\n        if base_programs <= 64:\n            return 64, 8, 4\n        if base_programs <= 128:\n            return 32, 4, 4\n        if base_programs <= 256:\n            return 128, 4, 4\n        if base_programs <= 512:\n            return 64, 4, 4\n        return 32, 2, 1\n', "    if is_fp8:\n        # arcagi3 runtime_patches qsa-fp8-retune: re-measured on the RTX PRO 6000 Max-Q at the server's row\n        # counts (MTP3: draft steps = seqs rows, verify = 4 x seqs; 2048 selected tokens, CUDA graphs). The\n        # 128-wide tiles were up to 2x slower: 14 rows 38 -> 18 us, 80 rows 136 -> 68 us, 112 rows\n        # 190 -> 122 us, 128 rows 202 -> 105 us; mid-size prefills -4%; 2048-row chunks as before\n        if base_programs > 2048:\n            return (32, 2, 1) if use_prefill_config else (64, 1, 2)\n        if base_programs <= 8:\n            return 64, 64, 8\n        if base_programs <= 16:\n            return 32, 32, 4\n        if base_programs <= 32:\n            return 32, 16, 4\n        if base_programs <= 64:\n            return 32, 8, 4\n        if base_programs <= 80:\n            return 64, 4, 4\n        if base_programs <= 112:\n            return 32, 8, 4\n        if base_programs <= 128:\n            return 32, 4, 4\n        if base_programs <= 160:\n            return 64, 2, 4\n        if base_programs <= 192:\n            return 32, 4, 4\n        if base_programs <= 256:\n            return 32, 2, 4\n        if base_programs <= 384:\n            return 32, 4, 1\n        if base_programs <= 512:\n            return 64, 4, 4\n        return 32, 1, 1\n")]}]},
    {'id': 'sm120-gemm-m128', 'default': False, 'requires': ['hc-mix-fused', 'arc3-sm120-fp8-gemm'], 'why': "The overlay's SM120 BF16 projection GEMMs (router, shared expert, indexer qk, GDN ba, HyperConnection down/up) and hc-mix-fused's HC tail only ran at M = 40-64 (MTP3 verify rows of <= 16 sequences); above that every projection fell back to cuBLAS and the unfused HC launches. Adds plans for M 65-128 (17-32 sequences; cuBLAS -> plan at M = 80 / 112: router 6.2 / 6.3 -> 4.4 / 4.8 us, shared gate_up 7.4 / 9.0 -> 6.6 / 7.2, indexer qk 6.6 / 6.8 -> 4.8 / 5.1, HC down 8.5 / 9.0 -> 7.3 / 8.3) and retunes 3 M <= 64 plans (router 4.4 -> 3.8, shared gate_up 5.6 -> 5.2, indexer qk 4.7 -> 3.9 us at M = 56). The FP8 projections (arc3-sm120-fp8-gemm) likewise get M 65-128 plans (cutlass -> plan at M = 80 / 112: GDN in_proj 32.2 / 33.2 -> ~25.8 / 27.2 us, QSA in_proj 28.5 / 29.4 -> ~23.5 / 24.5, out_proj 15.3 -> ~13 / 14.6) and the output projection at M 33-64 a split-K plan (15.3 -> 10.4 us). Same math; the split counts change the fp32 summation order (outputs within BF16 rounding).", 'files': [{'file': 'vllm/models/qwen4_exp/nvidia/arc3_sm120_gemm.py', 'edits': [('    "mlp.gate": ((512, 2560), (32, 64, 16, 32)),\n    "mlp.shared_expert.gate_up_proj": ((1280, 2560), (64, 64, 8, 32)),\n    "mlp.shared_expert.down_proj": ((2560, 640), (32, 64, 1, 32)),\n    "self_attn.indexer.index_qk_proj": ((640, 2560), (32, 128, 8, 32)),\n    "linear_attn.in_proj_ba": ((96, 2560), (32, 64, 16, 32)),\n}\n', '    # arcagi3 runtime_patches sm120-gemm-m128: router / shared gate_up / indexer qk retuned at M = 56\n    # (4.4 -> 3.8, 5.6 -> 5.2, 4.7 -> 3.9 us)\n    "mlp.gate": ((512, 2560), (32, 64, 8, 64)),\n    "mlp.shared_expert.gate_up_proj": ((1280, 2560), (64, 64, 8, 64)),\n    "mlp.shared_expert.down_proj": ((2560, 640), (32, 64, 1, 32)),\n    "self_attn.indexer.index_qk_proj": ((640, 2560), (64, 64, 8, 32)),\n    "linear_attn.in_proj_ba": ((96, 2560), (32, 64, 16, 32)),\n}\n# arcagi3 runtime_patches sm120-gemm-m128: plans for M 65-128 (the MTP3 verify rows of 17-32\n# sequences), by weight shape; cuBLAS -> plan at M = 80 / 112 on the RTX PRO 6000 Max-Q (us): router\n# 6.2 / 6.3 -> 4.4 / 4.8, shared gate_up 7.4 / 9.0 -> 6.6 / 7.2, shared down 4.6 / 4.7 -> 4.0 / 4.4,\n# indexer qk 6.6 / 6.8 -> 4.8 / 5.1, HC down 8.5 / 9.0 -> 7.3 / 8.3, HC up 5.8 / 5.8 -> 5.2 / 5.5,\n# GDN ba 4.7 -> 3.0. The HC up plan keeps (64, 1, 64) for arc3_hc_mix.\nLARGE_ROWS = 128\nPROJECTIONS_LARGE = {\n    (336, 10240): (32, 64, 16, 128),\n    (10240, 320): (128, 64, 1, 64),\n    (512, 2560): (64, 64, 8, 64),\n    (1280, 2560): (64, 64, 4, 64),\n    (2560, 640): (32, 64, 1, 64),\n    (640, 2560): (64, 64, 8, 64),\n    (96, 2560): (32, 64, 16, 32),\n}\n\n\ndef _arc3_rows_ok(rows: int) -> bool:\n    return rows in GEMM_ROWS or 64 < rows <= LARGE_ROWS\n\n\ndef _arc3_plan_for(method, rows: int):\n    if rows > 64:\n        return PROJECTIONS_LARGE.get(method.arc3_shape, method.arc3_plan)\n    return method.arc3_plan\n'), ('            and x.shape[0] in GEMM_ROWS\n', '            and _arc3_rows_ok(x.shape[0])\n'), ('            return run_gemm(x, weight, self.arc3_plan)\n', '            return run_gemm(x, weight, _arc3_plan_for(self, x.shape[0]))\n'), ('    block_columns, block_inner, splits, block_rows = down_method.arc3_plan\n', '    block_columns, block_inner, splits, block_rows = _arc3_plan_for(down_method, xn.shape[0])\n'), ('        or xn.shape[0] not in GEMM_ROWS\n', '        or not _arc3_rows_ok(xn.shape[0])\n'), ('        "ARC3 rc3 SM120 GEMM enabled for target M=40/44/48/52/56/64; ', '        "ARC3 rc3 SM120 GEMM enabled for target M=40/44/48/52/56/64 and 65-128 (sm120-gemm-m128); '), ('# rows; BLOCK_M is 16 / 32 / 64 for M <= 16 / 32 / 64.\nARC3_FP8_PLANS = {\n    (16384, 2560): (\n        (16, (32, 128, 1, 4, 4, 1)),\n        (32, (128, 256, 1, 4, 3, 1)),\n        (64, (128, 128, 1, 4, 4, 1)),\n    ),\n    (13312, 2560): (\n        (16, (32, 128, 1, 4, 4, 1)),\n        (32, (128, 256, 1, 4, 3, 1)),\n        (64, (128, 128, 1, 4, 4, 1)),\n    ),\n    (2560, 6144): (\n        (16, (32, 512, 1, 2, 4, 0)),\n        (32, (32, 512, 1, 4, 4, 0)),\n        (64, (32, 512, 1, 4, 3, 0)),\n    ),\n}\n', '# rows; BLOCK_M is 16 / 32 / 64 for M <= 16 / 32 / 64, or a 7th plan entry.\n# arcagi3 runtime_patches sm120-gemm-m128: plans for M 65-128 (17-32 sequences, MTP3) - cutlass at M = 80 /\n# 112 took 32.2 / 33.2 us (16384x2560), 28.5 / 29.4 (13312x2560), 15.3 / 15.3 (2560x6144), the plans\n# ~25.8 / 27.2, ~23.5 / 24.5, ~13 / 14.6 - and the output projection at M 33-64 retuned (15.3 -> 10.4 us)\nARC3_FP8_PLANS = {\n    (16384, 2560): (\n        (16, (32, 128, 1, 4, 4, 1)),\n        (32, (128, 256, 1, 4, 3, 1)),\n        (64, (128, 128, 1, 4, 4, 1)),\n        (128, (128, 128, 1, 8, 3, 0, 128)),\n    ),\n    (13312, 2560): (\n        (16, (32, 128, 1, 4, 4, 1)),\n        (32, (128, 256, 1, 4, 3, 1)),\n        (64, (128, 128, 1, 4, 4, 1)),\n        (128, (128, 128, 1, 8, 3, 0, 128)),\n    ),\n    (2560, 6144): (\n        (16, (32, 512, 1, 2, 4, 0)),\n        (32, (32, 512, 1, 4, 4, 0)),\n        (64, (64, 128, 4, 4, 4, 1)),\n        (128, (64, 128, 2, 4, 4, 0, 64)),\n    ),\n}\n'), ('    block_n, block_k, splits, num_warps, num_stages, swap = arc3_fp8_plan(rows, columns, inner)\n    block_m = 16 if rows <= 16 else 32 if rows <= 32 else 64\n', '    block_n, block_k, splits, num_warps, num_stages, swap, *tile_m = arc3_fp8_plan(rows, columns, inner)\n    block_m = tile_m[0] if tile_m else 16 if rows <= 16 else 32 if rows <= 32 else 64\n'), ('# Other shapes, M > 64, a bias or other scale layouts keep cutlass_scaled_mm.\n', '# Other shapes, M > 128 (sm120-gemm-m128; M > 64 without it), a bias or other scale layouts keep\n# cutlass_scaled_mm.\n'), ('        "ARC3 SM120 FP8 GEMM enabled for M <= 64 on %s; ', '        "ARC3 SM120 FP8 GEMM enabled for M <= 128 on %s; ')]}]},
    {'id': 'lm-head-subset', 'default': False, 'why': "The target LM head (248320 x 2560 BF16, 1.27 GB, read every decode cycle: ~0.85 ms at 56 rows) restricted to K token ids (VLLM_ARC3_LM_HEAD_SUBSET=K, e.g. 96000): the draft vocabulary's ids (generated in Flash-Next transcripts), the added / special ids, then the lowest remaining ids. The model emitted only 6,465 distinct ids in 422k output tokens of recorded harness runs; 96k ids miss 0.0017% of them (64k: 0.035%). Logits of the kept ids are the same BF16 GEMM, the others -inf, so the output distribution changes only by the (renormalized) mass of the dropped ids. Built at load time; the full head is freed (+~0.78 GB for the KV cache at 96k). Mutually exclusive with lm-head-fp8.", 'files': [{'file': 'vllm/models/qwen4_exp/nvidia/model.py', 'edits': [('from vllm.model_executor.layers.logits_processor import LogitsProcessor\n', 'from vllm.model_executor.layers.logits_processor import LogitsProcessor\nimport os as _arc3_subset_os\n'), ('\n\nclass Qwen4ExpPinnedHostEmbeddingMethod(QuantizeMethodBase):\n', '\n\n# arcagi3 runtime_patches lm-head-subset: the target LM head over the K tokens the model emits\n_ARC3_LM_HEAD_SUBSET = int(_arc3_subset_os.environ.get("VLLM_ARC3_LM_HEAD_SUBSET", "0") or 0)\n_ARC3_ADDED_TOKENS_FROM = 248044  # the end-of-text id: added / special tokens fill the top of the vocabulary\n\n\ndef _arc3_subset_token_ids(vocab: int, size: int) -> torch.Tensor:\n    """Sorted ids: the draft vocabulary (23853 ids generated in 125 Flash-Next transcripts + fill), the added /\n    special ids, then the lowest remaining ids up to ``size``. On 422k output tokens of recorded harness runs\n    (an independent sample) 96k ids miss 0.0017% of the tokens, 64k 0.035%."""\n    from .mtp import load_draft_vocab_token_ids\n\n    path = _arc3_subset_os.environ.get("VLLM_ARC3_LM_HEAD_SUBSET_VOCAB") or _arc3_subset_os.environ.get(\n        "VLLM_QWEN4_EXP_DRAFT_VOCAB", ""\n    )\n    if not path:\n        raise ValueError(\n            "VLLM_ARC3_LM_HEAD_SUBSET needs the draft vocabulary file (VLLM_QWEN4_EXP_DRAFT_VOCAB or "\n            "VLLM_ARC3_LM_HEAD_SUBSET_VOCAB)"\n        )\n    keep = torch.zeros(vocab, dtype=torch.bool)\n    keep[load_draft_vocab_token_ids(path, vocab)] = True\n    keep[min(_ARC3_ADDED_TOKENS_FROM, vocab) :] = True\n    missing = size - int(keep.sum())\n    if missing > 0:\n        keep[(~keep).nonzero().flatten()[:missing]] = True\n    return keep.nonzero().flatten()\n\n\nclass _Arc3SubsetLmHead:\n    """Stands in for the ParallelLMHead in LogitsProcessor (TP 1): one BF16 GEMM over the kept rows, -inf for\n    the other ids (sampling never picks them, their prompt logprobs are -inf). The full head (1.27 GB) is\n    freed - the MTP draft-vocab head holds its own rows, built from the MTP model\'s copy of the head."""\n\n    tp_size = 1\n\n    def __init__(self, lm_head, size: int) -> None:\n        weight = lm_head.weight.data\n        self.vocab = weight.shape[0]\n        self.ids = _arc3_subset_token_ids(self.vocab, size).to(weight.device)\n        self.weight = weight.index_select(0, self.ids)\n        self.quant_method = self\n        lm_head.weight.data = torch.empty((0, weight.shape[1]), dtype=weight.dtype, device=weight.device)\n        del weight\n        torch.cuda.empty_cache()\n\n    def apply(self, layer, x: torch.Tensor, bias=None) -> torch.Tensor:\n        shape = x.shape\n        x = x.reshape(-1, shape[-1])\n        sub = torch.mm(x, self.weight.t())\n        out = torch.full((x.shape[0], self.vocab), float("-inf"), dtype=sub.dtype, device=sub.device)\n        out.index_copy_(1, self.ids, sub)\n        if bias is not None:\n            out = out + bias\n        return out.reshape(*shape[:-1], self.vocab)\n\n\nclass Qwen4ExpPinnedHostEmbeddingMethod(QuantizeMethodBase):\n'), ('        return self.logits_processor(self.lm_head, hidden_states)\n', '        head = getattr(self, "_arc3_subset_head", None)  # arcagi3 runtime_patches lm-head-subset\n        if head is not None:\n            return self.logits_processor(head, hidden_states)\n        return self.logits_processor(self.lm_head, hidden_states)\n'), ('    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n        mapper = self.hf_to_vllm_mapper | WeightsMapper(\n            orig_to_new_substr={"mtp.": None},\n            orig_to_new_prefix={"visual.": None} if self.language_model_only else {},\n        )\n        loader = AutoWeightsLoader(\n            self,\n            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),\n        )\n        return loader.load_weights(weights, mapper=mapper)\n', '    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n        mapper = self.hf_to_vllm_mapper | WeightsMapper(\n            orig_to_new_substr={"mtp.": None},\n            orig_to_new_prefix={"visual.": None} if self.language_model_only else {},\n        )\n        loader = AutoWeightsLoader(\n            self,\n            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),\n        )\n        loaded = loader.load_weights(weights, mapper=mapper)\n        # arcagi3 runtime_patches lm-head-subset: at load time, so the freed head goes to the KV cache\n        language_model = getattr(self, "language_model", None)\n        if (\n            _ARC3_LM_HEAD_SUBSET\n            and language_model is not None\n            and getattr(language_model, "_arc3_subset_head", None) is None\n            and hasattr(language_model, "lm_head")\n        ):\n            language_model._arc3_subset_head = _Arc3SubsetLmHead(\n                language_model.lm_head, _ARC3_LM_HEAD_SUBSET\n            )\n        return loaded\n')]}]},
    {'id': 'expert-mask', 'default': False, 'why': '(Experimental, for expert-pruning tests.) VLLM_ARC3_EXPERT_MASK=path to {layer index: bool[512]}: the listed MoE blocks (target layers 0-47, the MTP layer 48) never route to the masked experts (router gate bias -3e4; the top-10 renormalizes over the kept experts). Measures the drift / MTP acceptance of pruning cold experts before their memory is freed.', 'files': [{'file': 'vllm/models/qwen4_exp/nvidia/model.py', 'edits': [('class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):\n', 'def _arc3_expert_mask(block, prefix: str) -> None:\n    """arcagi3 runtime_patches expert-mask: VLLM_ARC3_EXPERT_MASK=path to {layer index: bool[512], True = pruned}.\n    The block\'s router gate (a ReplicatedLinear without bias) gets a non-persistent bias buffer of -3e4 on the\n    pruned experts, so they never enter the top-k and the kept experts\' weights renormalize - pruning semantics\n    without touching the expert weights (the drift test before freeing their memory)."""\n    import os\n    import re\n\n    path = os.environ.get("VLLM_ARC3_EXPERT_MASK", "")\n    m = re.search(r"layers\\.(\\d+)\\.mlp$", prefix)\n    if not path or m is None:\n        return\n    masks = _arc3_expert_masks(path)\n    mask = masks.get(int(m.group(1)))\n    if mask is None:\n        return\n    gate = block.gate\n    bias = torch.zeros(gate.weight.shape[0], dtype=gate.weight.dtype, device=gate.weight.device)\n    bias[mask.to(bias.device)] = -3.0e4\n    del gate._parameters["bias"]\n    gate.register_buffer("bias", bias, persistent=False)\n\n\n_ARC3_EXPERT_MASKS: dict = {}\n\n\ndef _arc3_expert_masks(path: str) -> dict:\n    if path not in _ARC3_EXPERT_MASKS:\n        _ARC3_EXPERT_MASKS[path] = {int(k): v.bool() for k, v in torch.load(path).items()}\n    return _ARC3_EXPERT_MASKS[path]\n\n\nclass Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):\n'), ('        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)\n', '        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)\n        _arc3_expert_mask(self, prefix)  # arcagi3 runtime_patches expert-mask\n')]}]},
    {'id': 'router-topk-any', 'default': False, 'requires': ['router-topk-triton'], 'why': "router-topk-triton for any expert count 64-512 (expert-prune's 480 / 448-expert layers fell back to the CUDA op's generic path: decode step +1-1.6%) and up to 128 rows (the MTP3 verify rows of 17-32 sequences, which fell back to the 5.2 us CUDA op). Same selection: the logits are padded to a power of two with -inf.", 'files': [{'file': 'vllm/model_executor/layers/fused_moe/router/fused_topk_router.py', 'edits': [('        E: tl.constexpr, K: tl.constexpr, KP: tl.constexpr, RENORM: tl.constexpr,\n        HAS_PAD: tl.constexpr,\n    ):\n        row = tl.program_id(0)\n        offs = tl.arange(0, E)\n        x = tl.load(logits_ptr + row * stride + offs).to(tl.float32)\n', '        E: tl.constexpr, K: tl.constexpr, KP: tl.constexpr, RENORM: tl.constexpr,\n        HAS_PAD: tl.constexpr, EP: tl.constexpr,\n    ):\n        row = tl.program_id(0)\n        # arcagi3 runtime_patches router-topk-any: E experts in a power-of-two block, the rest -inf\n        offs = tl.arange(0, EP)\n        x = tl.load(\n            logits_ptr + row * stride + offs, mask=offs < E, other=float("-inf")\n        ).to(tl.float32)\n'), ('        and gating_output.shape[1] == 512\n        and 0 < gating_output.shape[0] <= 64\n', '        and 64 <= gating_output.shape[1] <= 512  # arcagi3 runtime_patches router-topk-any\n        and 0 < gating_output.shape[0] <= 128\n'), ('            E=512, K=topk_indices.shape[1], KP=16, RENORM=bool(renormalize),\n            HAS_PAD=arc3_padding is not None, num_warps=4,\n', '            E=gating_output.shape[1], K=topk_indices.shape[1], KP=16, RENORM=bool(renormalize),\n            HAS_PAD=arc3_padding is not None, EP=1 << (gating_output.shape[1] - 1).bit_length(),\n            num_warps=4,\n')]}]},
    {'id': 'qsa-kv-int', 'default': False, 'requires': ['qsa-kv-nvfp4'], 'why': 'The QSA main K/V cache as group-quantized integers with a Hadamard-rotated V - more KV tokens than fp8 at fp8-like attention error, unlike NVFP4 (6.1% vs 1.8%). Rides on qsa-kv-nvfp4 (serve with KV_DTYPE=nvfp4, VLLM_KV_CACHE_LAYOUT=BLHNC, without qsa-fused-prepare) and switches with VLLM_ARC3_QSA_KV_INT=K_BITS,V_BITS,V_ROT: one slot per KV head [K | V], a part = 4-bit plane + extra bit planes + 16 E4M3 scales per 256 (BITS 8 = fp8 bytes). On real Q/K/V of layers 3 and 27 (gated attention output vs exact): fp8 1.79%, 5,6,1 1.71% (768 B per token per layer vs 1024, ~1.26x KV tokens), 4,6,1 2.54% and 5,5,1 2.61% (704 B, ~1.35x). V dominates the error, the rotation helps V only.', 'files': [{'file': 'vllm/models/qwen4_exp/nvidia/qsa.py', 'edits': [('def _arc3_nvfp4_attention_spec(spec):\n', 'import functools\n\n\ndef _arc3_int_format(layer=None):\n    """arcagi3 runtime_patches qsa-kv-int: VLLM_ARC3_QSA_KV_INT="K_BITS,V_BITS,V_ROT" (e.g. 5,6,1) turns the\n    nvfp4 QSA cache into the group-quantized integer format of ops.qsa.qsa_write_cache_int; None when\n    unset (plain NVFP4). VLLM_ARC3_QSA_KV_INT_MTP: another format of the same slot size for the MTP\n    draft layer (its KV errors compound over the draft steps), e.g. 6,5,1 next to 5,6,1."""\n    import os\n\n    is_mtp = layer is not None and "mtp" in getattr(layer, "layer_name", "")\n    return _arc3_parse_int_format(os.environ.get("VLLM_ARC3_QSA_KV_INT", ""),\n                                  os.environ.get("VLLM_ARC3_QSA_KV_INT_MTP", "") if is_mtp else "")\n\n\n@functools.lru_cache\ndef _arc3_parse_int_format(value, mtp_value):\n    if not value:\n        return None\n    from .ops.qsa import intkv_part_bytes\n\n    fmts = []\n    for v in (value, mtp_value or value):\n        k_bits, v_bits, v_rot = (int(x) for x in v.split(","))\n        if not (4 <= k_bits <= 8 and 4 <= v_bits <= 8):\n            raise ValueError(f"VLLM_ARC3_QSA_KV_INT(_MTP): bits 4..8, got {v}")\n        fmts.append((k_bits, v_bits, bool(v_rot)))\n    size = [intkv_part_bytes(f[0]) + intkv_part_bytes(f[1]) for f in fmts]\n    if size[0] != size[1]:\n        raise ValueError(f"VLLM_ARC3_QSA_KV_INT_MTP {mtp_value}: slot {size[1]} B != the main {size[0]} B")\n    return fmts[1]\n\n\ndef _arc3_int_cache(kv_cache, num_kv_heads):\n    """The qsa-kv-int cache as [blocks, kv heads, page, slot bytes] uint8 (head-major)."""\n    if kv_cache.shape[1] != num_kv_heads or kv_cache.stride(1) != kv_cache.shape[2] * kv_cache.stride(2):\n        raise RuntimeError(\n            f"qsa-kv-int needs a head-major [B, {num_kv_heads}, N, C] cache (VLLM_KV_CACHE_LAYOUT=BLHNC), "\n            f"got {tuple(kv_cache.shape)} {kv_cache.stride()}"\n        )\n    return kv_cache.view(torch.uint8)\n\n\ndef _arc3_nvfp4_attention_spec(spec):\n'), ('    from dataclasses import replace\n\n    return replace(\n        spec,\n        num_head_slots=2 * spec.num_kv_heads,\n', '    from dataclasses import replace\n\n    fmt = _arc3_int_format()\n    if fmt is not None:\n        # arcagi3 runtime_patches qsa-kv-int: one slot per KV head, [K part | V part]\n        from .ops.qsa import intkv_part_bytes\n\n        return replace(\n            spec,\n            num_head_slots=spec.num_kv_heads,\n            state_content_bytes=intkv_part_bytes(fmt[0]) + intkv_part_bytes(fmt[1]),\n        )\n    return replace(\n        spec,\n        num_head_slots=2 * spec.num_kv_heads,\n'), ('        n = self.num_kv_heads\n        import os\n\n        if os.environ.get("VLLM_ARC3_NVFP4_SEARCH_WRITER", "0") == "1":\n', '        n = self.num_kv_heads\n        import os\n\n        fmt = _arc3_int_format(layer)\n        if fmt is not None:\n            # arcagi3 runtime_patches qsa-kv-int: the group-quantized integer writer\n            from .ops.qsa import qsa_write_cache_int\n\n            qsa_write_cache_int(\n                key.view(key.shape[0], n, -1),\n                value.view(value.shape[0], n, -1),\n                _arc3_int_cache(kv_cache, n),\n                slot_mapping,\n                layer._k_scale_float,\n                layer._v_scale_float,\n                *fmt,\n            )\n            return None\n        if os.environ.get("VLLM_ARC3_NVFP4_SEARCH_WRITER", "0") == "1":\n'), ('        if self.kv_cache_dtype == "nvfp4":\n            # arcagi3 runtime_patches qsa-kv-nvfp4: the NVFP4 read (hardware E2M1 decode, split-K)\n', '        if self.kv_cache_dtype == "nvfp4" and _arc3_int_format(layer) is not None:\n            # arcagi3 runtime_patches qsa-kv-int: the integer read (split-K, V rotated back in the merge)\n            from .ops.qsa import qsa_sparse_paged_attention_int\n\n            qsa_sparse_paged_attention_int(\n                query[:num_tokens],\n                _arc3_int_cache(kv_cache, self.num_kv_heads),\n                logical_indices,\n                attn_metadata.block_table,\n                token_to_req,\n                use_prefill_config,\n                output[:num_tokens],\n                layer._k_scale_float,\n                layer._v_scale_float,\n                *_arc3_int_format(layer),\n                output_gate=output_gate[:num_tokens],\n            )\n            return output\n        if self.kv_cache_dtype == "nvfp4":\n            # arcagi3 runtime_patches qsa-kv-nvfp4: the NVFP4 read (hardware E2M1 decode, split-K)\n')]}, {'file': 'vllm/models/qwen4_exp/nvidia/ops/qsa.py', 'edits': [('\n\ndef qsa_store_cache_rows(', '\n\n# arcagi3 runtime_patches qsa-kv-int: the QSA main K/V cache as group-quantized integers. Per KV head and token\n# one slot [K part | V part]; a part of BITS 4..7 holds a nibble plane (128 bytes, elements 2b / 2b + 1 in the\n# low / high nibble of byte b), BITS - 4 bit planes (32 bytes each; bits 2j / 2j + 1 of byte i are the next bit\n# of elements 2b / 2b + 1, b = i + 32 j) and 16 E4M3 group scales (value = (code - 2^(BITS-1)) * scale, codes\n# symmetric around the middle); BITS 8 is the FP8 cache\'s 256 E4M3 bytes. The reader decodes the even and the\n# odd elements as two [N, 128] halves (q split the same way), which needs no reshapes: the bit planes and the\n# scales are loaded straight into that layout (repeated bytes come from L1). V can be stored Hadamard-rotated (V_ROT; the error spreads evenly over the 256 dims: -9% attention\n# error at 5 bits on real QSA K/V), the attention output is rotated back in the split-K merge (the rotation is\n# linear and orthonormal, so the softmax weights are unchanged).\ndef intkv_part_bytes(bits: int) -> int:\n    return 256 if bits == 8 else 128 + (bits - 4) * 32 + 16\n\n\n@triton.jit\ndef _arc3_fwht256(x):\n    # unnormalized Walsh-Hadamard transform (Sylvester order) of a [256] fp32 vector: 8 butterfly stages, each\n    # transforms the top index bit and rotates it to the bottom, so the 8th restores the order\n    for _ in tl.static_range(8):\n        a, b = tl.split(tl.permute(tl.reshape(x, (2, 128)), (1, 0)))\n        x = tl.reshape(tl.join(a + b, a - b), (256,))\n    return x\n\n\n@triton.jit\ndef _arc3_intkv_store_part(ptr, x, BITS: tl.constexpr):\n    if BITS == 8:\n        x = tl.minimum(tl.maximum(x, -448.0), 448.0)\n        tl.store(ptr + tl.arange(0, 256), tl.cast(x.to(tl.float8e4nv), tl.uint8, bitcast=True))\n    else:\n        QMAX: tl.constexpr = (1 << (BITS - 1)) - 1\n        xg = tl.reshape(x, (16, 16))\n        amax = tl.max(tl.abs(xg), axis=1)\n        s = tl.minimum(amax / QMAX, 448.0).to(tl.float8e4nv).to(tl.float32)\n        r = xg / tl.where(s > 0, s, 1.0)[:, None]\n        mag = tl.minimum((tl.abs(r) + 0.5).to(tl.int32), QMAX)\n        u = tl.reshape(tl.where(r < 0, -mag, mag) + (QMAX + 1), (256,))\n        lo, hi = tl.split(tl.reshape(u, (128, 2)))  # elements 2b, 2b + 1\n        tl.store(ptr + tl.arange(0, 128), ((lo & 15) | ((hi & 15) << 4)).to(tl.uint8))\n        shift = (2 * tl.arange(0, 4))[:, None]\n        for p in tl.static_range(BITS - 4):\n            lo_bit = tl.reshape((lo >> (4 + p)) & 1, (4, 32))  # [j, i], b = i + 32 j\n            hi_bit = tl.reshape((hi >> (4 + p)) & 1, (4, 32))\n            byte = tl.sum((lo_bit << shift) | (hi_bit << (shift + 1)), axis=0)\n            tl.store(ptr + (128 + 32 * p) + tl.arange(0, 32), byte.to(tl.uint8))\n        tl.store(\n            ptr + (128 + 32 * (BITS - 4)) + tl.arange(0, 16),\n            tl.cast(s.to(tl.float8e4nv), tl.uint8, bitcast=True),\n        )\n\n\n@triton.jit\ndef _arc3_intkv_write_kernel(\n    k_ptr, v_ptr, slot_ptr, cache_ptr, inv_k_scale, inv_v_scale,\n    stride_k_tok, stride_k_head, stride_v_tok, stride_v_head, c_blk, c_head, c_tok,\n    PAGE: tl.constexpr, K_BITS: tl.constexpr, V_BITS: tl.constexpr, V_PART: tl.constexpr,\n    V_ROT: tl.constexpr,\n):\n    t = tl.program_id(0)\n    h = tl.program_id(1)\n    slot = tl.load(slot_ptr + t).to(tl.int64)\n    if slot < 0:\n        return\n    base = cache_ptr + (slot // PAGE) * c_blk + h * c_head + (slot % PAGE) * c_tok\n    dims = tl.arange(0, 256)\n    k = tl.load(k_ptr + t * stride_k_tok + h * stride_k_head + dims).to(tl.float32) * inv_k_scale\n    _arc3_intkv_store_part(base, k, K_BITS)\n    v = tl.load(v_ptr + t * stride_v_tok + h * stride_v_head + dims).to(tl.float32) * inv_v_scale\n    if V_ROT:\n        v = _arc3_fwht256(v) * 0.0625\n    _arc3_intkv_store_part(base + V_PART, v, V_BITS)\n\n\ndef qsa_write_cache_int(\n    key: torch.Tensor,\n    value: torch.Tensor,\n    cache: torch.Tensor,\n    slot_mapping: torch.Tensor,\n    k_scale: float,\n    v_scale: float,\n    k_bits: int,\n    v_bits: int,\n    v_rot: bool,\n) -> None:\n    """The qsa-kv-int cache writer: key / value [T, kv_heads, 256] into the uint8 slots of\n    cache [blocks, kv_heads, page, slot bytes] (any strides), slot = page * page_size + offset,\n    negative slots skipped."""\n    num_tokens = key.shape[0]\n    if num_tokens == 0:\n        return\n    _arc3_intkv_write_kernel[(num_tokens, key.shape[1])](\n        key, value, slot_mapping, cache, 1.0 / float(k_scale), 1.0 / float(v_scale),\n        key.stride(0), key.stride(1), value.stride(0), value.stride(1),\n        cache.stride(0), cache.stride(1), cache.stride(2),\n        PAGE=cache.shape[2], K_BITS=k_bits, V_BITS=v_bits, V_PART=intkv_part_bytes(k_bits),\n        V_ROT=v_rot, num_warps=2,\n    )\n\n\n@triton.jit\ndef _arc3_intkv_tile(\n    cache_ptr, page, offset, kv_head, c_blk, c_head, c_tok, valid,\n    PART: tl.constexpr, BITS: tl.constexpr, BLOCK_N: tl.constexpr, COMPACT: tl.constexpr = 0,\n    F16DQ: tl.constexpr = 0,\n):\n    # -> (elements 2b, elements 2b + 1), each [BLOCK_N, 128] fp16 (exact: the dot operands)\n    base = cache_ptr + page[:, None] * c_blk + kv_head * c_head + offset[:, None] * c_tok + PART\n    b = tl.arange(0, 128)[None, :]\n    m = valid[:, None]\n    if BITS == 8:\n        even = tl.load(base + 2 * b, mask=m, other=0)\n        odd = tl.load(base + 2 * b + 1, mask=m, other=0)\n        return (\n            tl.cast(even, tl.float8e4nv, bitcast=True).to(tl.float16),\n            tl.cast(odd, tl.float8e4nv, bitcast=True).to(tl.float16),\n        )\n    packed = tl.load(base + b, mask=m, other=0).to(tl.int32)\n    lo = packed & 15\n    hi = packed >> 4\n    for p in tl.static_range(BITS - 4):\n        if COMPACT:\n            plane = tl.load(base + (128 + 32 * p) + tl.arange(0, 32)[None, :], mask=m, other=0).to(tl.int32)\n            plane = tl.reshape(tl.broadcast_to(plane[:, None, :], (BLOCK_N, 4, 32)), (BLOCK_N, 128))\n        else:\n            plane = tl.load(base + (128 + 32 * p) + b % 32, mask=m, other=0).to(tl.int32)\n        shift = 2 * (b // 32)\n        lo = lo | (((plane >> shift) & 1) << (4 + p))\n        hi = hi | (((plane >> (shift + 1)) & 1) << (4 + p))\n    if COMPACT:\n        sc = tl.load(base + (128 + 32 * (BITS - 4)) + tl.arange(0, 16)[None, :], mask=m, other=0)\n        sc = tl.cast(sc, tl.float8e4nv, bitcast=True).to(tl.float32)\n        sc = tl.reshape(tl.broadcast_to(sc[:, :, None], (BLOCK_N, 16, 8)), (BLOCK_N, 128))\n    else:\n        sc = tl.load(base + (128 + 32 * (BITS - 4)) + b // 8, mask=m, other=0)\n        sc = tl.cast(sc, tl.float8e4nv, bitcast=True).to(tl.float32)\n    if F16DQ:\n        # in FP16 (packed half2 math, half the registers): the FP16 with the bits of 1024 + code, minus 1024 + bias,\n        # times the scale - every step exact (a <= 6-bit code x a 4-bit-mantissa E4M3 scale fits FP16\'s 11 bits)\n        BIAS16: tl.constexpr = 1024.0 + (1 << (BITS - 1))\n        sc16 = sc.to(tl.float16)\n        lo_v = ((lo | 0x6400).to(tl.int16).to(tl.float16, bitcast=True) - BIAS16) * sc16\n        hi_v = ((hi | 0x6400).to(tl.int16).to(tl.float16, bitcast=True) - BIAS16) * sc16\n        return lo_v, hi_v\n    # exact integer -> float without a conversion: the fp32 with the bits of 2^23 + code, minus 2^23 + bias\n    BIAS: tl.constexpr = 8388608.0 + (1 << (BITS - 1))\n    lo_v = (((lo | 0x4B000000).to(tl.float32, bitcast=True) - BIAS) * sc).to(tl.float16)\n    hi_v = (((hi | 0x4B000000).to(tl.float32, bitcast=True) - BIAS) * sc).to(tl.float16)\n    return lo_v, hi_v\n\n\n@triton.jit(do_not_specialize=["num_rows", "num_requests"])\ndef _arc3_qsa_int_splitk_kernel(\n    q_ptr, cache_ptr, indices_ptr, block_table_ptr, token_to_req_ptr,\n    partial_output_ptr, partial_lse_ptr, softmax_scale, output_scale,\n    stride_q_row, stride_q_head, c_blk, c_head, c_tok,\n    stride_indices_row, stride_table_req, num_rows, num_cache_blocks, num_requests,\n    TOPK: tl.constexpr, PAGE_SIZE: tl.constexpr, PAGE_TABLE_WIDTH: tl.constexpr,\n    GROUP_SIZE: tl.constexpr, NUM_QUERY_HEADS: tl.constexpr, NUM_SPLITS: tl.constexpr,\n    NUM_TILES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,\n    K_BITS: tl.constexpr, V_BITS: tl.constexpr, V_PART: tl.constexpr, COMPACT: tl.constexpr,\n    F16DQ: tl.constexpr = 0,\n) -> None:\n    HEAD_DIM: tl.constexpr = 256\n    row = tl.program_id(0)\n    kv_head = tl.program_id(1)\n    split_id = tl.program_id(2)\n    request = tl.load(token_to_req_ptr + row)\n    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)\n    valid_count = tl.load(indices_ptr + row * stride_indices_row + TOPK)\n    head_offsets = tl.arange(0, BLOCK_M)\n    even_dims = 2 * tl.arange(0, HEAD_DIM // 2)\n    column_offsets = tl.arange(0, BLOCK_N)\n    first_head = kv_head * GROUP_SIZE\n    head_mask = head_offsets[:, None] < GROUP_SIZE\n    q_rows = q_ptr + row * stride_q_row + (first_head + head_offsets[:, None]) * stride_q_head\n    # FP16 operands for the score dot: the dequantized INT codes x E4M3 scales are exact in FP16 (11 bits), not BF16\n    q_even = tl.load(q_rows + even_dims[None, :], mask=head_mask, other=0.0).to(tl.float16)\n    q_odd = tl.load(q_rows + even_dims[None, :] + 1, mask=head_mask, other=0.0).to(tl.float16)\n    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)\n    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)\n    acc_even = tl.zeros((BLOCK_M, HEAD_DIM // 2), dtype=tl.float32)\n    acc_odd = tl.zeros((BLOCK_M, HEAD_DIM // 2), dtype=tl.float32)\n    score_scale = softmax_scale * 1.4426950408889634\n    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))\n    for tile in range(split_id, tile_end, NUM_SPLITS):\n        columns = tile * BLOCK_N + column_offsets\n        logical_token = tl.load(\n            indices_ptr + row * stride_indices_row + columns, mask=columns < TOPK, other=-1\n        )\n        safe_token = tl.maximum(logical_token, 0)\n        logical_page = safe_token // PAGE_SIZE\n        page_offset = safe_token % PAGE_SIZE\n        valid = (\n            (request >= 0) & (request < num_requests) & (logical_token >= 0)\n            & (logical_page < PAGE_TABLE_WIDTH)\n        )\n        physical_page = tl.load(\n            block_table_ptr + safe_request * stride_table_req\n            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),\n            mask=valid, other=-1,\n        )\n        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)\n        safe_page = tl.maximum(physical_page, 0).to(tl.int64)\n        k_even, k_odd = _arc3_intkv_tile(\n            cache_ptr, safe_page, page_offset, kv_head, c_blk, c_head, c_tok, valid,\n            0, K_BITS, BLOCK_N, COMPACT, F16DQ,\n        )\n        scores = tl.dot(q_even, tl.trans(k_even.to(tl.float16)))\n        scores = tl.dot(q_odd, tl.trans(k_odd.to(tl.float16)), acc=scores) * score_scale\n        scores = tl.where(valid[None, :], scores, -1.0e20)\n        next_max = tl.maximum(max_value, tl.max(scores, axis=1))\n        alpha = tl.math.exp2(max_value - next_max)\n        probabilities = tl.where(valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0)\n        v_even, v_odd = _arc3_intkv_tile(\n            cache_ptr, safe_page, page_offset, kv_head, c_blk, c_head, c_tok, valid,\n            V_PART, V_BITS, BLOCK_N, COMPACT, F16DQ,\n        )\n        p16 = probabilities.to(tl.float16)\n        acc_even = tl.dot(p16, v_even.to(tl.float16), acc=acc_even * alpha[:, None])\n        acc_odd = tl.dot(p16, v_odd.to(tl.float16), acc=acc_odd * alpha[:, None])\n        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)\n        max_value = next_max\n    has_values = normalizer > 0\n    factor = tl.where(has_values, output_scale / tl.maximum(normalizer, 1.0e-20), 0.0)[:, None]\n    lse = tl.where(\n        has_values, max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)), -float("inf")\n    )\n    partial_row = (split_id * num_rows + row).to(tl.int64)\n    out_rows = (\n        partial_output_ptr\n        + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None]) * HEAD_DIM\n    )\n    tl.store(out_rows + even_dims[None, :], acc_even * factor, mask=head_mask)\n    tl.store(out_rows + even_dims[None, :] + 1, acc_odd * factor, mask=head_mask)\n    tl.store(\n        partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,\n        lse, mask=head_offsets < GROUP_SIZE,\n    )\n\n\n@triton.jit(do_not_specialize=["num_rows"])\ndef _arc3_qsa_merge_rot_kernel(\n    partial_output_ptr, partial_lse_ptr, output_ptr, output_gate_ptr,\n    stride_output_row, stride_output_head, stride_output_gate_row, stride_output_gate_head,\n    num_rows, NUM_QUERY_HEADS: tl.constexpr, NUM_SPLITS: tl.constexpr,\n    BLOCK_SPLITS: tl.constexpr, V_ROT: tl.constexpr,\n) -> None:\n    # _qsa_merge_splitk_kernel + the inverse V rotation before the BF16 rounding and the gate\n    HEAD_DIM: tl.constexpr = 256\n    row = tl.program_id(0)\n    head = tl.program_id(1)\n    split_offsets = tl.arange(0, BLOCK_SPLITS)\n    dim_offsets = tl.arange(0, HEAD_DIM)\n    split_mask = split_offsets < NUM_SPLITS\n    lse = tl.load(\n        partial_lse_ptr + (split_offsets * num_rows + row) * NUM_QUERY_HEADS + head,\n        mask=split_mask, other=-float("inf"),\n    )\n    lse_max = tl.max(lse, axis=0)\n    has_values = lse_max > -float("inf")\n    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))\n    weights = tl.math.exp2(shifted)\n    denominator = tl.sum(weights, axis=0)\n    split_rows = split_offsets.to(tl.int64) * num_rows + row\n    partial_output = tl.load(\n        partial_output_ptr + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM\n        + dim_offsets[None, :],\n        mask=split_mask[:, None], other=0.0,\n    )\n    merged = tl.sum(partial_output * weights[:, None], axis=0)\n    merged = tl.where(denominator > 0, merged / denominator, 0.0)\n    if V_ROT:\n        merged = _arc3_fwht256(merged) * 0.0625\n    merged = merged.to(output_ptr.dtype.element_ty)\n    output_gate = tl.load(\n        output_gate_ptr + row * stride_output_gate_row + head * stride_output_gate_head + dim_offsets\n    ).to(tl.float32)\n    merged = merged.to(tl.float32) * tl.sigmoid(output_gate)\n    tl.store(output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets, merged)\n\n\ndef qsa_sparse_paged_attention_int(\n    q: torch.Tensor,\n    cache: torch.Tensor,\n    logical_indices: torch.Tensor,\n    block_table: torch.Tensor,\n    token_to_req: torch.Tensor,\n    use_prefill_config: bool,\n    out: torch.Tensor,\n    k_scale: float,\n    v_scale: float,\n    k_bits: int,\n    v_bits: int,\n    v_rot: bool,\n    *,\n    output_gate: torch.Tensor,\n) -> torch.Tensor:\n    """qsa_sparse_paged_attention over a qsa-kv-int cache [blocks, kv_heads, page, slot bytes]\n    (uint8, any strides). Always split-K + the merge (which rotates V back)."""\n    if not q.shape[0]:\n        return out\n    rows, num_heads, head_dim = q.shape\n    assert head_dim == 256\n    kv_heads = cache.shape[1]\n    group_size = num_heads // kv_heads\n    selection_width = logical_indices.shape[1] - 1\n    # (block_n, warps, splits, stages, compact) measured on the RTX PRO 6000 Max-Q (2048 selected tokens): decode\n    # verify rows of <= 16 sequences 68 us at 56 rows (fp8 50-53), 18-24 sequences 100 / 101 / 130 us at 72 / 80 /\n    # 96 rows (fp8 65 / 66 / 102), 28 sequences 140-145 us at 112 rows (fp8 121), a 2048-row prefill chunk 2.1-2.4 ms\n    # (fp8 1.4-1.6); the software pipeline only pays off at 112 rows\n    base_programs = rows * kv_heads\n    if not use_prefill_config and base_programs <= 128:\n        block_n, warps, num_splits, stages, compact = 32, 4, 8, 1, 0\n    elif not use_prefill_config and base_programs <= 192:\n        block_n, warps, num_splits, stages, compact = 64, 4, 8, 1, 0\n    elif not use_prefill_config and base_programs <= 512:\n        block_n, warps, num_splits, stages, compact = 32, 2, 4, 2, 1\n    else:\n        splits = 1 if base_programs >= 1024 else 2 if base_programs >= 256 else 4\n        block_n, warps, num_splits, stages, compact = 32, 4, splits, 1, 0\n    import os\n\n    if os.environ.get("ARC3_INTKV_CFG"):  # (tuning) block_n,warps,splits,stages,compact\n        block_n, warps, num_splits, stages, compact = map(int, os.environ["ARC3_INTKV_CFG"].split(","))\n    num_tiles = triton.cdiv(selection_width, block_n)\n    num_splits = min(num_splits, num_tiles)\n    partial_output = torch.empty(\n        (num_splits, rows, num_heads, head_dim), dtype=torch.float32, device=q.device\n    )\n    partial_lse = torch.empty((num_splits, rows, num_heads), dtype=torch.float32, device=q.device)\n    _arc3_qsa_int_splitk_kernel[(rows, kv_heads, num_splits)](\n        q, cache, logical_indices, block_table, token_to_req, partial_output, partial_lse,\n        (head_dim**-0.5) * float(k_scale), float(v_scale), q.stride(0), q.stride(1),\n        cache.stride(0), cache.stride(1), cache.stride(2),\n        logical_indices.stride(0), block_table.stride(0), rows, cache.shape[0],\n        block_table.shape[0],\n        TOPK=selection_width, PAGE_SIZE=cache.shape[2], PAGE_TABLE_WIDTH=block_table.shape[1],\n        GROUP_SIZE=group_size, NUM_QUERY_HEADS=num_heads, NUM_SPLITS=num_splits,\n        NUM_TILES=num_tiles, BLOCK_M=triton.next_power_of_2(group_size), BLOCK_N=block_n,\n        K_BITS=k_bits, V_BITS=v_bits, V_PART=intkv_part_bytes(k_bits), COMPACT=compact,\n        F16DQ=int(os.environ.get("ARC3_INTKV_F16", "1")),  # (A/B) 0 = FP32 dequant (bit-identical, 5-11% slower)\n        num_warps=warps, num_stages=stages,\n    )\n    gate = output_gate.view_as(q)\n    _arc3_qsa_merge_rot_kernel[(rows, num_heads)](\n        partial_output, partial_lse, out, gate, out.stride(0), out.stride(1),\n        gate.stride(0), gate.stride(1), rows, NUM_QUERY_HEADS=num_heads,\n        NUM_SPLITS=num_splits, BLOCK_SPLITS=triton.next_power_of_2(num_splits), V_ROT=v_rot,\n        num_warps=2, num_stages=1,\n    )\n    return out\n\n\ndef qsa_store_cache_rows(')]}, {'file': 'vllm/platforms/interface.py', 'edits': [('            attn_page_size_1_token = aligned_spec.page_size_bytes\n', '            if kv_quant_mode.is_nvfp4 and os.environ.get("VLLM_ARC3_QSA_KV_INT"):\n                # arcagi3 runtime_patches qsa-kv-int: the QSA integer page (one [K | V] slot per KV\n                # head), not the nvfp4 page of the generic backend above - else the block is sized for\n                # 576 bytes per token and the mamba pages are padded 22%\n                from dataclasses import replace\n\n                k_bits, v_bits = (int(x) for x in os.environ["VLLM_ARC3_QSA_KV_INT"].split(",")[:2])\n                part = lambda bits: 256 if bits == 8 else 128 + (bits - 4) * 32 + 16  # noqa: E731\n                aligned_spec = replace(\n                    attn_spec,\n                    num_head_slots=attn_spec.num_kv_heads,\n                    state_content_bytes=part(k_bits) + part(v_bits),\n                )\n                # the hybrid block (a multiple of this) must stay divisible by the prefix match unit\n                cache_config.block_size = max(cache_config.block_size, 128)\n            attn_page_size_1_token = aligned_spec.page_size_bytes\n')]}]},
    {'id': 'expert-prune', 'default': False, 'why': "Expert pruning for memory (VLLM_ARC3_EXPERT_PRUNE=path to {layer: bool[512]}, e.g. the 32 / 64 experts per layer with the least router mass on recorded harness traffic, ~/arc3/fi071/mask_target_k*.pt): the pruned layers are built with their kept experts only, the checkpoint's pruned experts are skipped, the router gate keeps the kept rows (softmax / top-10 over the kept experts), the freed memory goes to the KV cache (2.76 MB per expert per layer: 32 / layer = 4.2 GB). Drift test with the same masks (expert-mask): 32 / layer +0.06% perplexity vs the unpruned FP8 server (se 0.05%).", 'files': [{'file': 'vllm/models/qwen4_exp/nvidia/model.py', 'edits': [('class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):\n', 'def _arc3_prune_kept(layer_idx: int):\n    """arcagi3 runtime_patches expert-prune: the kept expert ids (sorted) of a pruned MoE layer, else None.\n    VLLM_ARC3_EXPERT_PRUNE: a torch file {layer: bool[512], True = pruned}, a JSON file or inline JSON text\n    {"layer": [pruned expert ids]} (inline: no extra file, e.g. for a notebook)."""\n    import json\n    import os\n\n    path = os.environ.get("VLLM_ARC3_EXPERT_PRUNE", "")\n    if not path:\n        return None\n    if path not in _ARC3_PRUNE_MASKS:\n        spec = path.strip()\n        if spec.startswith("{") or spec.endswith(".json"):\n            ids = json.loads(spec if spec.startswith("{") else open(spec).read())\n            masks = {}\n            for layer, pruned in ids.items():\n                mask = torch.zeros(512, dtype=torch.bool)\n                mask[torch.tensor(sorted(int(e) for e in pruned), dtype=torch.long)] = True\n                masks[int(layer)] = mask\n        else:\n            masks = {int(k): v.bool() for k, v in torch.load(path).items()}\n        _ARC3_PRUNE_MASKS[path] = masks\n    mask = _ARC3_PRUNE_MASKS[path].get(int(layer_idx))\n    return None if mask is None else (~mask).nonzero().flatten()\n\n\n_ARC3_PRUNE_MASKS: dict = {}\n\n\ndef _arc3_prune_weights(weights, mtp_layer_offset: int | None = None):\n    """arcagi3 runtime_patches expert-prune: drop the pruned experts\' checkpoint tensors, renumber the kept experts\n    0..n-1, keep the router gate\'s kept rows. mtp_layer_offset: the MTP model\'s checkpoint layer i is layer\n    offset + i."""\n    import os\n    import re\n\n    if not os.environ.get("VLLM_ARC3_EXPERT_PRUNE", ""):\n        yield from weights\n        return\n    pattern = re.compile(r"layers\\.(\\d+)\\.mlp\\.(?:experts\\.(\\d+)\\.|gate\\.weight$)")\n    tables: dict = {}\n    for name, weight in weights:\n        m = pattern.search(name)\n        if m is None:\n            yield name, weight\n            continue\n        layer = int(m.group(1))\n        if mtp_layer_offset is not None and layer < mtp_layer_offset:\n            layer += mtp_layer_offset\n        kept = _arc3_prune_kept(layer)\n        if kept is None:\n            yield name, weight\n            continue\n        if m.group(2) is None:  # the router gate [num_experts, hidden]\n            yield name, weight[kept.to(weight.device)]\n            continue\n        table = tables.get(layer)\n        if table is None:\n            table = tables[layer] = {int(e): i for i, e in enumerate(kept.tolist())}\n        compact = table.get(int(m.group(2)))\n        if compact is None:\n            continue\n        yield name[: m.start(2)] + str(compact) + name[m.end(2) :], weight\n\n\nclass Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):\n'), ('        super().__init__(vllm_config=vllm_config, prefix=prefix)\n        config = vllm_config.model_config.hf_text_config\n', '        # arcagi3 runtime_patches expert-prune: build a pruned layer with only its kept experts\n        import re as _re\n\n        _m = _re.search(r"layers\\.(\\d+)\\.mlp$", prefix)\n        _kept = _arc3_prune_kept(int(_m.group(1))) if _m else None\n        _cfg = vllm_config.model_config.hf_text_config\n        _saved = _cfg.num_experts\n        if _kept is not None:\n            _cfg.num_experts = int(_kept.numel())\n        try:\n            super().__init__(vllm_config=vllm_config, prefix=prefix)\n        finally:\n            _cfg.num_experts = _saved\n        config = vllm_config.model_config.hf_text_config\n'), ('    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n        weights = (\n            (\n                _remap_qsa_cache_scale_name(name, self._qsa_layer_ids),\n', '    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n        weights = _arc3_prune_weights(weights)  # arcagi3 runtime_patches expert-prune\n        weights = (\n            (\n                _remap_qsa_cache_scale_name(name, self._qsa_layer_ids),\n')]}, {'file': 'vllm/models/qwen4_exp/nvidia/mtp.py', 'edits': [('    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n        weights = maybe_fuse_shared_experts(\n', '    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n        from .model import _arc3_prune_weights  # arcagi3 runtime_patches expert-prune\n\n        weights = _arc3_prune_weights(\n            weights,\n            mtp_layer_offset=getattr(self, "mtp_start_layer_idx", None)\n            or getattr(self.config, "num_hidden_layers", 48),\n        )\n        weights = maybe_fuse_shared_experts(\n')]}]},
    {'id': 'mtp-prob-draft-vocab', 'default': False, 'requires': ['draft-head-fp8'], 'why': "Probabilistic MTP drafting (serve with DRAFT_SAMPLE=probabilistic -> draft_sample_method) through the 32k draft-vocabulary head instead of the full LM head: q = softmax of the draft head's logits over its ids (-inf elsewhere; the alignment padding's repeated ids masked), sampled with the request's temperature / top-k / top-p; the standard rejection sampler's min(1, p / q) keeps the target distribution exact. Greedy drafting (the default) is accepted with p(draft argmax), probabilistic with sum(min(p, q)).", 'files': [{'file': 'vllm/models/qwen4_exp/nvidia/mtp.py', 'edits': [('        padding = -token_ids.numel() % self.ROW_ALIGNMENT\n', '        padding = -token_ids.numel() % self.ROW_ALIGNMENT\n        # arcagi3 runtime_patches mtp-prob-draft-vocab: the real ids (before the alignment padding)\n        self._arc3_num_real = int(token_ids.numel())\n'), ('            return self.token_ids[logits.argmax(dim=-1)]\n        logits = F.linear(hidden_states.to(self.weight.dtype), self.weight)\n        return self.token_ids[logits.argmax(dim=-1)]\n', '            return self.token_ids[logits.argmax(dim=-1)]\n        logits = F.linear(hidden_states.to(self.weight.dtype), self.weight)\n        return self.token_ids[logits.argmax(dim=-1)]\n\n    def full_vocab_logits(self, hidden_states: torch.Tensor, vocab_size: int) -> torch.Tensor:\n        # arcagi3 runtime_patches mtp-prob-draft-vocab: the draft head\'s logits scattered into a\n        # [rows, vocab] FP32 tensor, -inf outside the draft vocabulary; the alignment padding repeats\n        # the last id, so only its first copy is kept (no double-counted probability)\n        if self.arc3_fp8:\n            logits = arc3_draft_head_fp8_logits(\n                hidden_states.to(torch.bfloat16), self.weight_fp8, self.weight_scale\n            )\n        else:\n            logits = F.linear(hidden_states.to(self.weight.dtype), self.weight)\n        n = self._arc3_num_real\n        out = torch.full(\n            (logits.shape[0], vocab_size), float("-inf"), dtype=torch.float32, device=logits.device\n        )\n        sub = logits[:, :n].float()\n        topk = getattr(self, "_arc3_draft_topk", None)\n        if topk is None:\n            import os\n\n            topk = self._arc3_draft_topk = int(os.environ.get("VLLM_ARC3_DRAFT_TOPK", "0") or 0)\n            # (A/B) VLLM_ARC3_DRAFT_SCALE: q from the draft logits x scale (> 1 sharper, < 1 flatter); any q\n            # keeps the min(1, p / q) test exact, the scale only moves the acceptance\n            self._arc3_draft_scale = float(os.environ.get("VLLM_ARC3_DRAFT_SCALE", "1") or 1)\n        if self._arc3_draft_scale != 1.0:\n            sub = sub * self._arc3_draft_scale\n        if topk > 0:\n            # q restricted to the draft\'s own top-k (the target samples from its top-k only, so draft\n            # mass outside it is always rejected); any q keeps the min(1, p / q) test exact\n            kth = sub.topk(topk, dim=-1).values[:, -1:]\n            sub = sub.masked_fill(sub < kth, float("-inf"))\n        out.index_copy_(1, self.token_ids[:n], sub)\n        return out\n'), ('    def get_top_tokens(\n        self, hidden_states: torch.Tensor, spec_step_idx: int = 0\n    ) -> torch.Tensor:\n', '    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:\n        """arcagi3 runtime_patches mtp-prob-draft-vocab: probabilistic drafting\'s logits over the draft\n        vocabulary (None without one: the proposer then uses compute_logits)."""\n        if self.draft_vocab_head is None:\n            return None\n        return self.draft_vocab_head.full_vocab_logits(hidden_states, self.config.vocab_size)\n\n    def get_top_tokens(\n        self, hidden_states: torch.Tensor, spec_step_idx: int = 0\n    ) -> torch.Tensor:\n')]}, {'file': 'vllm/v1/spec_decode/llm_base_proposer.py', 'edits': [('        if not self._enable_probabilistic_draft_probs or sampling_metadata.all_greedy:\n            return self._greedy_sample(hidden_states), None\n        logits = self.model.compute_logits(hidden_states)\n', '        if not self._enable_probabilistic_draft_probs or sampling_metadata.all_greedy:\n            return self._greedy_sample(hidden_states), None\n        # arcagi3 runtime_patches mtp-prob-draft-vocab: a draft-vocabulary head samples over its ids\n        model = self.model.unwrap() if hasattr(self.model, "unwrap") else self.model\n        logits = None\n        if self.use_local_argmax_reduction and hasattr(model, "compute_draft_logits"):\n            logits = model.compute_draft_logits(hidden_states)\n        if logits is None:\n            logits = self.model.compute_logits(hidden_states)\n')]}, {'file': 'vllm/v1/worker/gpu/spec_decode/speculator.py', 'edits': [('        if self.speculative_config.draft_sample_method == "probabilistic":\n            raise ValueError(\n                "use_local_argmax_reduction is not compatible with "\n', '        if self.speculative_config.draft_sample_method == "probabilistic" and not hasattr(\n            self.model, "compute_draft_logits"\n        ):  # arcagi3 runtime_patches mtp-prob-draft-vocab: a draft-vocab head samples over its ids\n            raise ValueError(\n                "use_local_argmax_reduction is not compatible with "\n'), ('        if draft_logits is not None:\n            logits = self.model.compute_logits(hidden_states)\n', '        if draft_logits is not None:\n            # arcagi3 runtime_patches mtp-prob-draft-vocab: q over the draft vocabulary (-inf elsewhere)\n            logits = None\n            if self.use_local_argmax_reduction and hasattr(self.model, "compute_draft_logits"):\n                logits = self.model.compute_draft_logits(hidden_states)\n            if logits is None:\n                logits = self.model.compute_logits(hidden_states)\n')]}]},
    {'id': 'gdn-commit-overlap', 'default': False, 'why': "The RecoverSSM GDN state commit (~1.8 ms per decode cycle at 21 contexts: 6 launches writing back the accepted states) ran on the main stream between the target's sampling and the MTP draft, which never reads the target's GDN states. With VLLM_ARC3_GDN_COMMIT_OVERLAP=1 the commit and the align bookkeeping run on a side stream concurrent with the draft; the main stream waits for them after the drafts are enqueued. Same results.", 'files': [{'file': 'vllm/v1/worker/gpu/model_states/mamba_hybrid.py', 'edits': [('        if self.recoverssm is not None:\n            self.recoverssm.commit_step(\n                num_sampled,\n                idx_mapping,\n                state_indices=(self._mamba_state_idx_gpu if self._align_mode else None),\n                num_accepted_tokens=self.num_accepted_tokens_gpu,\n            )\n\n        if not num_reqs:\n            return\n\n        # Align: save the running state to the block-aligned position when\n        # spec-decode acceptance leaves the sequence non-block-aligned (mirrors\n        # the V1 align postprocess). num_computed_tokens already holds the\n        # post-step advanced count.\n        if (\n            self._align_mode\n            and num_computed_tokens is not None\n            and self._mamba_ctx is not None\n        ):\n            self._mamba_ctx.run_fused_postprocess_align(\n                num_reqs,\n                self.num_accepted_tokens_gpu,\n                self._mamba_state_idx_gpu,\n                num_computed_tokens,\n                idx_mapping,\n            )\n', "        def _arc3_body() -> None:\n            if self.recoverssm is not None:\n                self.recoverssm.commit_step(\n                    num_sampled,\n                    idx_mapping,\n                    state_indices=(self._mamba_state_idx_gpu if self._align_mode else None),\n                    num_accepted_tokens=self.num_accepted_tokens_gpu,\n                )\n\n            if not num_reqs:\n                return\n\n            # Align: save the running state to the block-aligned position when\n            # spec-decode acceptance leaves the sequence non-block-aligned (mirrors\n            # the V1 align postprocess). num_computed_tokens already holds the\n            # post-step advanced count.\n            if (\n                self._align_mode\n                and num_computed_tokens is not None\n                and self._mamba_ctx is not None\n            ):\n                self._mamba_ctx.run_fused_postprocess_align(\n                    num_reqs,\n                    self.num_accepted_tokens_gpu,\n                    self._mamba_state_idx_gpu,\n                    num_computed_tokens,\n                    idx_mapping,\n                )\n\n        # arcagi3 runtime_patches gdn-commit-overlap: the commit + align on a side stream, concurrent with the\n        # MTP draft (it never reads the target's GDN states); the model runner makes the main stream wait\n        # for _arc3_commit_event after enqueuing the drafts\n        side = _arc3_commit_stream(self)\n        if side is None or isinstance(num_sampled, int) or not num_reqs or self.recoverssm is None:\n            _arc3_body()\n            return\n        held = (self.recoverssm._step, num_sampled, idx_mapping, num_computed_tokens)\n        side.wait_stream(torch.cuda.current_stream())\n        with torch.cuda.stream(side):\n            _arc3_body()\n        event = torch.cuda.Event()\n        event.record(side)\n        self._arc3_commit_event = event\n        self._arc3_commit_held = held\n"), ('@triton.jit\ndef _scatter_num_accepted_kernel(', 'def _arc3_commit_stream(state):\n    """arcagi3 runtime_patches gdn-commit-overlap: the side stream (VLLM_ARC3_GDN_COMMIT_OVERLAP=1), else None."""\n    stream = getattr(state, "_arc3_commit_stream_obj", None)\n    if stream is None:\n        import os\n\n        stream = False\n        if os.environ.get("VLLM_ARC3_GDN_COMMIT_OVERLAP", "0") == "1":\n            stream = torch.cuda.Stream()\n        state._arc3_commit_stream_obj = stream\n    return stream or None\n\n\n@triton.jit\ndef _scatter_num_accepted_kernel(')]}, {'file': 'vllm/v1/worker/gpu/model_runner.py', 'edits': [('                self.pp_handler.broadcast_drafts(\n                    self.req_states.draft_tokens, input_batch\n                )\n\n        # Post-step KV connector related operations.\n', '                self.pp_handler.broadcast_drafts(\n                    self.req_states.draft_tokens, input_batch\n                )\n\n        # arcagi3 runtime_patches gdn-commit-overlap: the next step\'s GPU work after the side-stream commit\n        _arc3_event = getattr(self.model_state, "_arc3_commit_event", None)\n        if _arc3_event is not None:\n            torch.cuda.current_stream().wait_event(_arc3_event)\n            self.model_state._arc3_commit_event = None\n            self.model_state._arc3_commit_held = None\n\n        # Post-step KV connector related operations.\n')]}]},
    {'id': 'qsa-shared-topk', 'default': False, 'why': "The 12 target QSA layers share one top-k selection buffer: each registered its own [max_num_batched_tokens, 2049] int32 (16 MiB per layer at chunk 2048, 64 MiB at 8192), written by the layer's indexer and read by its attention within the layer; the MTP layer keeps its own (its skip_topk draft steps reuse step 0's rows). Found with the memory profile's allocator snapshot: +176 MiB KV at chunk 2048. Same results.", 'files': [{'file': 'vllm/models/qwen4_exp/nvidia/qsa.py', 'edits': [('class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):\n', '# arcagi3 runtime_patches prefill-mem: one top-k selection buffer for all target QSA layers\n_ARC3_SHARED_TOPK_BUFFERS: dict = {}\n\n\nclass Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):\n'), ('        self.register_buffer(\n            "topk_indices_buffer",\n            torch.empty(\n                max_tokens,\n                self.indexer.packed_output_width,\n                dtype=torch.int32,\n            ),\n            persistent=False,\n        )\n', '        # arcagi3 runtime_patches prefill-mem: the target layers share one buffer (written by the layer\'s\n        # indexer, read by its attention, within the layer); the MTP layer (layer_id >= num_hidden_layers)\n        # keeps its own: its skip_topk draft steps reuse the rows of step 0\n        _arc3_mtp = layer_id >= getattr(config, "num_hidden_layers", 1 << 30)\n        _arc3_key = (max_tokens, self.indexer.packed_output_width)\n        _arc3_buf = None if _arc3_mtp else _ARC3_SHARED_TOPK_BUFFERS.get(_arc3_key)\n        if _arc3_buf is None:\n            _arc3_buf = torch.empty(\n                max_tokens,\n                self.indexer.packed_output_width,\n                dtype=torch.int32,\n            )\n            if not _arc3_mtp:\n                _ARC3_SHARED_TOPK_BUFFERS[_arc3_key] = _arc3_buf\n        self.register_buffer("topk_indices_buffer", _arc3_buf, persistent=False)\n')]}]},
    {'id': 'prefill-mem', 'default': False, 'requires': ['qsa-shared-topk'], 'why': "For larger prefill chunks (max_num_batched_tokens): the MTP layer's 4-stream pre-FC norm runs in 512-row chunks (its native path made three FP32 [T, 10240] temporaries: 960 MiB at chunk 8192), and the indexer's prefill logits (up to VLLM_SPARSE_INDEXER_MAX_LOGITS_MB = 512), which the memory profile never saw (its dummy pass has short contexts; those norm temporaries happened to cover them - removing them alone OOMs at 8192), get one workspace of min(cap, max_tokens x max_model_len / compress_ratio) FP32 allocated at init. Chunk 8192 on the int stack: +12% prefill, KV -6.4% vs chunk 2048 (the MTP layer's other 4-stream FP32 ops remain).", 'files': [{'file': 'vllm/models/qwen4_exp/nvidia/qsa.py', 'edits': [('        self.register_buffer("topk_indices_buffer", _arc3_buf, persistent=False)\n', '        self.register_buffer("topk_indices_buffer", _arc3_buf, persistent=False)\n        # arcagi3 runtime_patches prefill-mem: the indexer\'s prefill logits workspace, allocated here so the\n        # memory profile counts it (its dummy pass has short contexts: the runtime logits, up to\n        # VLLM_SPARSE_INDEXER_MAX_LOGITS_MB, were never profiled); shared by all QSA layers\n        from .ops import qsa_indexer as _arc3_qi\n\n        if _arc3_qi._ARC3_LOGITS_WS[0] is None:\n            import os as _arc3_os\n\n            _arc3_ratio = max(1, int(getattr(config, "indexer_compress_ratio", 1)))\n            _arc3_cols = -(-vllm_config.model_config.max_model_len // _arc3_ratio)\n            _arc3_cols = -(-_arc3_cols // 64) * 64\n            _arc3_cap = int(_arc3_os.environ.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "512")) * 1024 * 1024 // 4\n            _arc3_qi._ARC3_LOGITS_WS[0] = torch.empty(\n                min(_arc3_cap, max_tokens * _arc3_cols), dtype=torch.float32\n            )\n')]}, {'file': 'vllm/models/qwen4_exp/nvidia/mtp.py', 'edits': [('            hidden_states = self.pre_fc_norm_hidden(hidden_states.flatten(-2)).view(\n', "            # arcagi3 runtime_patches prefill-mem: the [T, hc_count * H] norm in 512-row chunks (its native\n            # path makes three FP32 [T, hc_count * H] temporaries: the memory profile's activation peak)\n            _arc3_flat = hidden_states.flatten(-2)\n            if num_tokens > 512:\n                _arc3_normed = torch.cat(\n                    [self.pre_fc_norm_hidden(_c) for _c in _arc3_flat.split(512)]\n                )\n            else:\n                _arc3_normed = self.pre_fc_norm_hidden(_arc3_flat)\n            hidden_states = _arc3_normed.view(\n")]}, {'file': 'vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py', 'edits': [('def _prefill_logits(\n', '# arcagi3 runtime_patches prefill-mem: the prefill logits workspace (allocated by the QSA layer at init)\n_ARC3_LOGITS_WS: list = [None]\n\n\ndef _prefill_logits(\n'), ('    logits = torch.empty(\n        (num_queries, logits_width), dtype=torch.float32, device=q.device\n    )\n', '    _arc3_ws = _ARC3_LOGITS_WS[0]\n    if _arc3_ws is not None and num_queries * logits_width <= _arc3_ws.numel():\n        logits = _arc3_ws[: num_queries * logits_width].view(num_queries, logits_width)\n    else:\n        logits = torch.empty(\n            (num_queries, logits_width), dtype=torch.float32, device=q.device\n        )\n'), ('    rows_per_chunk = max(1, max_logits_bytes // (logits_width * 4))\n', '    rows_per_chunk = max(1, max_logits_bytes // (logits_width * 4))\n    if _ARC3_LOGITS_WS[0] is not None:  # arcagi3 runtime_patches prefill-mem: chunks fit the workspace\n        rows_per_chunk = max(1, min(rows_per_chunk, _ARC3_LOGITS_WS[0].numel() // logits_width))\n')]}]},
    {'id': 'adaptive-verify', 'default': False, 'requires': ['mtp-prob-draft-vocab', 'router-topk-triton'], 'why': "Lossless adaptive verify length (VLLM_ARC3_ADAPTIVE_VERIFY=tau): each request verifies the prefix of its MTP drafts whose predicted survival (cumulative P(accept | position, draft q(x)), fitted on 97k logged verify cycles: q >= 0.99 -> 95% accepted, q < 0.05 -> 26%) stays >= tau; the trimmed drafts' verify tokens load no MoE experts (router expert id -1, as CUDA-graph padding rows) and become -1 placeholders in the rejection sampler (stop; next token from the target distribution). Fixed batch shape. MEASURED A LOSS (replay25, 2026-10-16): MTP3 tau 0.25 -2.7%, tau 0.35 -4.2%, MTP4 + trimming tau 0.25 -7.7% tok/s - the MoE time follows the distinct experts touched, and trimming a few scattered low-confidence tokens of ~100 hardly reduces them (masking a whole position of every request saves 1.6-2.5 ms, but that is MTP2 vs MTP3), while every trimmed draft loses its acceptance. Kept for reference; do not enable.", 'files': [{'file': 'vllm/v1/worker/gpu/spec_decode/speculator.py', 'edits': [('        self.draft_watermarker: DraftWatermarker | None = None\n', '        # arcagi3 runtime_patches adaptive-verify: per-request verify length from the draft confidence\n        import os as _arc3_os\n\n        self._arc3_tau = float(_arc3_os.environ.get("VLLM_ARC3_ADAPTIVE_VERIFY", "0") or 0)\n        self._arc3_conf = None\n        if self._arc3_tau > 0 and self.num_speculative_steps > 0:\n            self._arc3_conf = torch.ones(\n                (self.max_num_reqs, self.num_speculative_steps), dtype=torch.float32, device=device\n            )\n            self._arc3_verify_len = torch.full(\n                (self.max_num_reqs,), self.num_speculative_steps, dtype=torch.int32, device=device\n            )\n            self._arc3_edges = torch.tensor([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99], dtype=torch.float32, device=device)\n            self._arc3_table = torch.tensor([[0.261, 0.379, 0.441, 0.425, 0.477, 0.47, 0.51, 0.55, 0.564, 0.605, 0.667, 0.755, 0.952], [0.226, 0.364, 0.385, 0.412, 0.426, 0.455, 0.478, 0.5, 0.527, 0.556, 0.625, 0.702, 0.946], [0.225, 0.34, 0.382, 0.411, 0.428, 0.455, 0.457, 0.468, 0.497, 0.544, 0.603, 0.673, 0.93], [0.261, 0.267, 0.317, 0.398, 0.392, 0.391, 0.401, 0.493, 0.457, 0.543, 0.608, 0.652, 0.938]], dtype=torch.float32, device=device)\n            # the router\'s token mask exists before the CUDA graphs are captured (the router decides at\n            # capture time whether its masking ops are in the graph)\n            from vllm.model_executor.layers.fused_moe.router import fused_topk_router as _arc3_rt\n\n            if _arc3_rt._ARC3_VERIFY_MASK is None:\n                _arc3_rt._ARC3_VERIFY_MASK = torch.zeros(\n                    vllm_config.scheduler_config.max_num_batched_tokens + 1024, dtype=torch.bool, device=device\n                )\n        self.draft_watermarker: DraftWatermarker | None = None\n'), ('            if self.draft_watermarker is not None:\n                sampled = self.draft_watermarker.sample(\n', '            if self._arc3_conf is not None:  # arcagi3 runtime_patches adaptive-verify: q(x) of each draft\n                _t = temperature[idx_mapping].float().clamp_min(1e-5).unsqueeze(1)\n                _q = torch.softmax(logits.float() / _t, dim=-1).gather(1, sampled.view(-1, 1)).view(-1)\n                self._arc3_conf.index_put_(\n                    (idx_mapping, draft_step.view(1).expand(idx_mapping.shape[0])), _q\n                )\n            if self.draft_watermarker is not None:\n                sampled = self.draft_watermarker.sample(\n'), ('    def sample_draft(\n', '    def _arc3_update_verify_len(self, idx_mapping: torch.Tensor) -> None:\n        """arcagi3 runtime_patches adaptive-verify: the verify length of the requests just drafted."""\n        conf = self._arc3_conf[idx_mapping]\n        k = conf.shape[1]\n        bins = torch.bucketize(conf, self._arc3_edges)\n        rows = torch.arange(k, device=conf.device).clamp_max(self._arc3_table.shape[0] - 1)\n        survival = torch.cumprod(self._arc3_table[rows.unsqueeze(0), bins], dim=1)\n        self._arc3_verify_len[idx_mapping] = (survival >= self._arc3_tau).sum(dim=1).to(torch.int32)\n\n    def sample_draft(\n')]}, {'file': 'vllm/v1/worker/gpu/model_runner.py', 'edits': [('            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens\n', '            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens\n            if getattr(self.speculator, "_arc3_conf", None) is not None:  # arcagi3 adaptive-verify\n                self.speculator._arc3_update_verify_len(input_batch.idx_mapping)\n'), ('        # Run model.\n', '        # arcagi3 runtime_patches adaptive-verify: mark the verify tokens past each request\'s verify length\n        # (read by the target MoE router and the rejection sampler)\n        if getattr(self.speculator, "_arc3_conf", None) is not None:\n            from vllm.model_executor.layers.fused_moe.router import fused_topk_router as _arc3_rt\n\n            if _arc3_rt._ARC3_VERIFY_MASK is None:\n                _arc3_rt._ARC3_VERIFY_MASK = torch.zeros(\n                    self.max_num_tokens + 1024, dtype=torch.bool, device=self.device\n                )\n            _arc3_mask = _arc3_rt._ARC3_VERIFY_MASK\n            _arc3_mask.zero_()\n            _arc3_n, _arc3_r = input_batch.num_tokens, input_batch.num_reqs\n            if _arc3_n > 0 and _arc3_r > 0:\n                _qsl = input_batch.query_start_loc[: _arc3_r + 1]\n                _tok = torch.arange(_arc3_n, device=_arc3_mask.device)\n                _req = torch.searchsorted(_qsl[1:], _tok, right=True).clamp_max(_arc3_r - 1)\n                _local = _tok - _qsl[_req]\n                _qlen = _qsl[_req + 1] - _qsl[_req]\n                _len = self.speculator._arc3_verify_len[input_batch.idx_mapping[:_arc3_r][_req]]\n                _arc3_mask[:_arc3_n] = (_qlen == self.num_speculative_steps + 1) & (_local > _len)\n\n        # Run model.\n')]}, {'file': 'vllm/v1/worker/gpu/spec_decode/rejection_sampler.py', 'edits': [('            self.sampler.req_states.prefill_len.gpu,\n        )\n\n        max_num_logprobs = self.sampler.sampling_states.max_num_logprobs(\n', '            self.sampler.req_states.prefill_len.gpu,\n        )\n        # arcagi3 runtime_patches adaptive-verify: trimmed drafts become -1 placeholders (verification stops;\n        # the next token is sampled from the target distribution)\n        from vllm.model_executor.layers.fused_moe.router import fused_topk_router as _arc3_rt\n\n        if _arc3_rt._ARC3_VERIFY_MASK is not None:\n            draft_sampled = draft_sampled.masked_fill(\n                _arc3_rt._ARC3_VERIFY_MASK[input_batch.logits_indices], -1\n            )\n\n        max_num_logprobs = self.sampler.sampling_states.max_num_logprobs(\n')]}, {'file': 'vllm/model_executor/layers/fused_moe/router/fused_topk_router.py', 'edits': [('def _arc3_router_applies(', '# arcagi3 runtime_patches adaptive-verify: [tokens] bool, the verify tokens of trimmed drafts (model runner)\n_ARC3_VERIFY_MASK = None\n_ARC3_VERIFY_E = int(__import__("os").environ.get("VLLM_ARC3_ADAPTIVE_VERIFY_E", "480") or 480)\n\n\ndef _arc3_router_applies('), ('            HAS_PAD=arc3_padding is not None, EP=1 << (gating_output.shape[1] - 1).bit_length(),\n            num_warps=4,\n        )\n        return topk_weights, topk_indices\n', '            HAS_PAD=arc3_padding is not None, EP=1 << (gating_output.shape[1] - 1).bit_length(),\n            num_warps=4,\n        )\n        if _ARC3_VERIFY_MASK is not None and gating_output.shape[1] == _ARC3_VERIFY_E:\n            # arcagi3 runtime_patches adaptive-verify: trimmed verify tokens load no experts\n            _m = _ARC3_VERIFY_MASK[:rows].unsqueeze(1)\n            topk_indices.masked_fill_(_m, -1)\n            topk_weights.masked_fill_(_m, 0.0)\n        return topk_weights, topk_indices\n')]}]},
    {'id': 'gdn-deferred-commit', 'default': False, 'why': "Deferred RecoverSSM commit (VLLM_ARC3_GDN_DEFER=N history entries, e.g. 8): the accepted tokens' records stay in a per-request history and the next verify replays them onto the state it loads anyway (the commit's arithmetic, the state-dtype rounding after each step's last token: bit-exact vs the per-step commit); the state is written back when the history would overflow or (align mode) at a mamba block boundary. Saves most of the commit's read + write of 1.5 MB per request per GDN layer per step (~1.8 ms per decode cycle at 21 requests). TensorRT-LLM's GDN cached replay in effect. The shared per-key-head key history is double-buffered (parity per slot): a flushing verify used to write this step's keys over history its sibling value heads' programs had not read yet (fixed 2026-10-28, dev/test_defer_race.py).", 'files': [{'file': 'vllm/model_executor/layers/mamba/ops/arc3_gdn_recoverssm.py', 'edits': [('from vllm.v1.attention.backends.utils import NULL_BLOCK_ID\n', 'from vllm.v1.attention.backends.utils import NULL_BLOCK_ID\n\n# arcagi3 runtime_patches gdn-deferred-commit: VLLM_ARC3_GDN_DEFER = history length (0 = off)\nimport os as _arc3_os\n\nARC3_DEFER_HIST = int(_arc3_os.environ.get("VLLM_ARC3_GDN_DEFER", "0") or 0)\nARC3_ROW_SLOT: list = [None]  # [rows] int32 batch row -> request slot (model runner, before each forward)\nARC3_HIST_LENGTHS: list = []  # every layer\'s history lengths (reset when a request starts)\n'), ('    gate_records,\n    scale,\n', '    gate_records,\n    hist_length,\n    hist_round,\n    hist_parity,\n    row_slot,\n    request_indices,\n    scale,\n'), ('    stride_state_indices: tl.constexpr,\n):\n', '    stride_state_indices: tl.constexpr,\n    HIST: tl.constexpr = 1,\n    DEFER: tl.constexpr = False,\n    HAS_REQUEST_INDICES: tl.constexpr = False,\n):\n'), ('    p_correction = correction_records + ((i_n * HV + i_hv) * SPEC_QUERY_LEN) * V + o_v\n    p_key = key_records + ((i_n * H + i_h) * SPEC_QUERY_LEN) * K + o_k\n    p_gate = gate_records + (i_n * HV + i_hv) * SPEC_QUERY_LEN\n', "    if DEFER:\n        # arcagi3 runtime_patches gdn-deferred-commit: records go to the request's history after its\n        # deferred entries (or to its start when the history flushes in this verify)\n        batch_row = i_n\n        if HAS_REQUEST_INDICES:\n            batch_row = tl.load(request_indices + i_n).to(tl.int64)\n        slot = tl.load(row_slot + batch_row).to(tl.int64)\n        n_hist = tl.load(hist_length + slot).to(tl.int32)\n        flush = (n_hist + T) > HIST\n        w_off = tl.where(flush, 0, n_hist)\n        # the key history is shared by the key head's value heads (other programs, which may not have read it\n        # yet): a flush writes this step's keys to the other of its two buffers (the count kernel switches)\n        key_buf = tl.load(hist_parity + slot).to(tl.int64)\n        key_wbuf = tl.where(flush, 1 - key_buf, key_buf)\n        p_correction = correction_records + ((slot * HV + i_hv) * HIST + w_off) * V + o_v\n        p_key = key_records + (((slot * 2 + key_wbuf) * H + i_h) * HIST + w_off) * K + o_k\n        p_gate = gate_records + (slot * HV + i_hv) * HIST + w_off\n        # every history entry's loads issued together, in flight with the state load (a load per replay step\n        # would wait a memory round trip each)\n        p_hc = correction_records + ((slot * HV + i_hv) * HIST) * V + o_v\n        p_hk = key_records + (((slot * 2 + key_buf) * H + i_h) * HIST) * K + o_k\n        p_hg = gate_records + (slot * HV + i_hv) * HIST\n        p_hr = hist_round + slot * HIST\n        hist_c = ()\n        hist_k = ()\n        hist_g = ()\n        hist_r = ()\n        for j in tl.static_range(HIST):\n            use = j < n_hist\n            hist_c = hist_c + (tl.load(p_hc + j * V, mask=mask_v & use, other=0),)\n            hist_k = hist_k + (tl.load(p_hk + j * K, mask=mask_k & use, other=0),)\n            hist_g = hist_g + (tl.load(p_hg + j, mask=use, other=0),)\n            hist_r = hist_r + (tl.load(p_hr + j, mask=use, other=0),)\n    else:\n        p_correction = correction_records + ((i_n * HV + i_hv) * SPEC_QUERY_LEN) * V + o_v\n        p_key = key_records + ((i_n * H + i_h) * SPEC_QUERY_LEN) * K + o_k\n        p_gate = gate_records + (i_n * HV + i_hv) * SPEC_QUERY_LEN\n"), ('    b_h += h_raw.to(tl.float32)\n', "    b_h += h_raw.to(tl.float32)\n    if DEFER:\n        # arcagi3 runtime_patches gdn-deferred-commit: replay the deferred tokens with the commit's arithmetic,\n        # rounding to the state dtype after each step's last token (= the per-step commits' stores)\n        for j in tl.static_range(HIST):\n            if j < n_hist:\n                b_h = b_h * tl.exp(hist_g[j])\n                b_h = tl.fma(hist_c[j][:, None], hist_k[j][None, :], b_h)\n                if hist_r[j] != 0:\n                    b_h = b_h.to(h_raw.dtype).to(tl.float32)\n        if flush & (n_hist > 0):\n            tl.store(p_h0, b_h.to(h_raw.dtype), mask=mask_h)\n"), ('    records: GDNRecoverSSMRecords,\n    scale: float | None = None,\n    out: torch.Tensor | None = None,\n) -> torch.Tensor:\n', '    records: GDNRecoverSSMRecords,\n    scale: float | None = None,\n    out: torch.Tensor | None = None,\n    hist: "GDNDeferHistory | None" = None,\n    request_indices: torch.Tensor | None = None,\n) -> torch.Tensor:\n'), ('        state_indices,\n        records.correction,\n        records.key,\n        records.gate,\n', '        state_indices,\n        records.correction if hist is None else hist.correction,\n        records.key if hist is None else hist.key,\n        records.gate if hist is None else hist.gate,\n        records.gate if hist is None else hist.length,\n        records.gate if hist is None else hist.round,\n        records.gate if hist is None else hist.parity,\n        records.gate if hist is None else ARC3_ROW_SLOT[0],\n        request_indices if hist is not None and request_indices is not None else records.gate,\n'), ('        RECORD_ROWS=records.num_rows,\n        stride_state_block=state.stride(0),\n        stride_state_indices=state_indices.stride(0),\n', '        RECORD_ROWS=records.num_rows if hist is None else hist.correction.shape[0],\n        stride_state_block=state.stride(0),\n        stride_state_indices=state_indices.stride(0),\n        HIST=1 if hist is None else hist.size,\n        DEFER=hist is not None,\n        HAS_REQUEST_INDICES=hist is not None and request_indices is not None,\n'), ('    gate_base_addrs: torch.Tensor\n\n    @classmethod\n', '    gate_base_addrs: torch.Tensor\n    defer: tuple | None = None  # arcagi3 gdn-deferred-commit: (histories, address tensors...)\n\n    @classmethod\n'), ('            gate_base_addrs=collect_base_addresses(\n                [record.gate for record in records], device\n            ),\n        )\n', '            gate_base_addrs=collect_base_addresses(\n                [record.gate for record in records], device\n            ),\n            defer=_arc3_defer_context(layers, device),\n        )\n'), ('        reference_state = self.states[0]\n        _, num_v_heads, head_v_dim, head_k_dim = reference_state.shape\n        num_k_heads = reference_records.key.shape[1]\n', '        reference_state = self.states[0]\n        _, num_v_heads, head_v_dim, head_k_dim = reference_state.shape\n        num_k_heads = reference_records.key.shape[1]\n        if self.defer is not None:  # arcagi3 runtime_patches gdn-deferred-commit\n            _arc3_defer_commit(\n                self, num_sampled, source_blocks, query_start_loc, request_indices,\n                num_computed_tokens, block_table, mamba_block_size,\n            )\n\n            return\n'), ('__all__ = [\n', '# ---------------------------------------------------------------------------------------------------------------\n# arcagi3 runtime_patches gdn-deferred-commit: per-request histories of accepted, not yet committed tokens\n\n\n@dataclass\nclass GDNDeferHistory:\n    """One layer\'s deferred-commit history, indexed by request slot.\n\n    ``correction`` [slots, HV, N, V], ``key`` [slots, 2, H, N, K], ``gate`` [slots, HV, N] (FP32, the verify\'s\n    record layout with N history entries), ``length`` [slots] int32 (entries not yet in the running state block),\n    ``round`` [slots, N] uint8 (1 after a step\'s last token: the per-step commit rounded the state to its dtype\n    there), ``parity`` [slots] int32 (the key buffer in use: a key head\'s value heads share its keys, and a flushing\n    verify writes this step\'s keys to the other buffer, never over keys a sibling program has not read yet).\n    """\n\n    correction: torch.Tensor\n    key: torch.Tensor\n    gate: torch.Tensor\n    length: torch.Tensor\n    round: torch.Tensor\n    parity: torch.Tensor\n\n    @property\n    def size(self) -> int:\n\n        return self.correction.shape[2]\n\n    @property\n    def num_bytes(self) -> int:\n\n        return sum(\n            tensor.numel() * tensor.element_size()\n            for tensor in (self.correction, self.key, self.gate, self.length, self.round, self.parity)\n        )\n\n\ndef allocate_gdn_defer_history(\n    num_slots: int,\n    num_k_heads: int,\n    num_v_heads: int,\n    head_k_dim: int,\n    head_v_dim: int,\n    size: int,\n    device: torch.device | str | int,\n) -> GDNDeferHistory:\n    """Allocate one layer\'s history (and, once, the row -> request slot map)."""\n    if ARC3_ROW_SLOT[0] is None:\n        ARC3_ROW_SLOT[0] = torch.zeros(num_slots + 64, dtype=torch.int32, device=device)\n    history = GDNDeferHistory(\n        correction=torch.zeros((num_slots, num_v_heads, size, head_v_dim), dtype=torch.float32, device=device),\n        key=torch.zeros((num_slots, 2, num_k_heads, size, head_k_dim), dtype=torch.float32, device=device),\n        gate=torch.zeros((num_slots, num_v_heads, size), dtype=torch.float32, device=device),\n        length=torch.zeros((num_slots,), dtype=torch.int32, device=device),\n        round=torch.zeros((num_slots, size), dtype=torch.uint8, device=device),\n        parity=torch.zeros((num_slots,), dtype=torch.int32, device=device),\n    )\n    ARC3_HIST_LENGTHS.append(history.length)\n\n    return history\n\n\ndef reset_gdn_defer_history(slot: int) -> None:\n    """A request (re)starts in ``slot``: its state comes from prefill, nothing is deferred."""\n    for length in ARC3_HIST_LENGTHS:\n        length[slot] = 0\n\n\n@triton.heuristics(\n    {\n        "HAS_REQUEST_INDICES": lambda args: args["request_indices"] is not None,\n        "ALIGN_MODE": lambda args: args["block_table"] is not None,\n    }\n)\n@triton.jit(do_not_specialize=["num_rows"])\ndef _gdn_defer_commit_kernel(\n    state_reference,\n    state_base_addrs,\n    state_block_strides,\n    correction_reference,\n    correction_base_addrs,\n    key_reference,\n    key_base_addrs,\n    gate_reference,\n    gate_base_addrs,\n    length_reference,\n    length_base_addrs,\n    round_reference,\n    round_base_addrs,\n    parity_reference,\n    parity_base_addrs,\n    row_slot,\n    source_blocks,\n    query_start_loc,\n    num_sampled,\n    request_indices,\n    num_computed_tokens,\n    block_table,\n    stride_source_blocks,\n    stride_block_table_row,\n    block_table_width,\n    num_rows,\n    H: tl.constexpr,\n    HV: tl.constexpr,\n    K: tl.constexpr,\n    V: tl.constexpr,\n    BK: tl.constexpr,\n    BV: tl.constexpr,\n    HIST: tl.constexpr,\n    SPEC_QUERY_LEN: tl.constexpr,\n    RECORD_ROWS: tl.constexpr,\n    MAMBA_BLOCK_SIZE: tl.constexpr,\n    HAS_REQUEST_INDICES: tl.constexpr,\n    ALIGN_MODE: tl.constexpr,\n):\n    """Flush the rows that cross a mamba block boundary (align mode): replay the history and this step\'s accepted\n    tokens from the running block, store the boundary checkpoint and the running state, as the stock commit."""\n    i_v, row, i_lh = tl.program_id(0), tl.program_id(1), tl.program_id(2)\n    layer = i_lh // HV\n    i_hv = i_lh % HV\n    i_h = i_hv // (HV // H)\n    source_block = tl.load(source_blocks + row * stride_source_blocks).to(tl.int64)\n    if (source_block <= 0) | (row >= RECORD_ROWS):\n\n        return\n    query_len = tl.load(query_start_loc + row + 1) - tl.load(query_start_loc + row)\n    batch_row = row\n    if HAS_REQUEST_INDICES:\n        batch_row = tl.load(request_indices + row).to(tl.int64)\n    commit_len = tl.load(num_sampled + batch_row).to(tl.int32)\n    commit_len = tl.minimum(tl.maximum(commit_len, 0), query_len)\n    commit_len = tl.minimum(commit_len, SPEC_QUERY_LEN)\n    if commit_len <= 0:\n\n        return\n    computed = tl.load(num_computed_tokens + batch_row).to(tl.int64)\n    boundary_col = computed // MAMBA_BLOCK_SIZE\n    boundary_len = ((boundary_col + 1) * MAMBA_BLOCK_SIZE - computed).to(tl.int32)\n    if (boundary_len > commit_len) | (boundary_col >= block_table_width):\n\n        return\n    target_block = tl.load(block_table + batch_row * stride_block_table_row + boundary_col).to(tl.int64)\n    slot = tl.load(row_slot + batch_row).to(tl.int64)\n    length_pointer = tl.load(length_base_addrs + layer).to(tl.pointer_type(length_reference.dtype.element_ty))\n    n_old = tl.load(length_pointer + slot).to(tl.int32)\n    base = tl.where((n_old + query_len) > HIST, 0, n_old)\n\n    o_k = tl.arange(0, BK)\n    o_v = i_v * BV + tl.arange(0, BV)\n    mask_k = o_k < K\n    mask_v = o_v < V\n    mask_h = mask_v[:, None] & mask_k[None, :]\n    state_pointer = tl.load(state_base_addrs + layer).to(tl.pointer_type(state_reference.dtype.element_ty))\n    block_stride = tl.load(state_block_strides + layer)\n    head_offsets = i_hv * V * K + o_v[:, None] * K + o_k[None, :]\n    p_source = state_pointer + source_block * block_stride + head_offsets\n    p_target = state_pointer + target_block * block_stride + head_offsets\n    b_h = tl.zeros([BV, BK], dtype=tl.float32)\n    h_raw = tl.load(p_source, mask=mask_h, other=0)\n    b_h += h_raw.to(tl.float32)\n    correction_pointer = tl.load(correction_base_addrs + layer).to(\n        tl.pointer_type(correction_reference.dtype.element_ty)\n    )\n    key_pointer = tl.load(key_base_addrs + layer).to(tl.pointer_type(key_reference.dtype.element_ty))\n    gate_pointer = tl.load(gate_base_addrs + layer).to(tl.pointer_type(gate_reference.dtype.element_ty))\n    round_pointer = tl.load(round_base_addrs + layer).to(tl.pointer_type(round_reference.dtype.element_ty))\n    parity_pointer = tl.load(parity_base_addrs + layer).to(tl.pointer_type(parity_reference.dtype.element_ty))\n    # the keys replayed here are in the buffer the verify wrote: the other one if it flushed (then base = 0)\n    key_buf = tl.load(parity_pointer + slot).to(tl.int64)\n    key_buf = tl.where((n_old + query_len) > HIST, 1 - key_buf, key_buf)\n    p_correction = correction_pointer + ((slot * HV + i_hv) * HIST) * V + o_v\n    p_key = key_pointer + (((slot * 2 + key_buf) * H + i_h) * HIST) * K + o_k\n    p_gate = gate_pointer + (slot * HV + i_hv) * HIST\n    p_round = round_pointer + slot * HIST\n    checkpoint_at = base + boundary_len - 1\n    for j in range(0, base + commit_len):\n        b_g = tl.load(p_gate + j)\n        b_v = tl.load(p_correction + j * V, mask=mask_v, other=0)\n        b_k = tl.load(p_key + j * K, mask=mask_k, other=0)\n        b_h = b_h * tl.exp(b_g)\n        b_h = tl.fma(b_v[:, None], b_k[None, :], b_h)\n        if j < base:\n            if tl.load(p_round + j) != 0:\n                b_h = b_h.to(h_raw.dtype).to(tl.float32)\n        if j == checkpoint_at:\n            if (target_block > 0) & (target_block != source_block):\n                tl.store(p_target, b_h.to(p_target.dtype.element_ty), mask=mask_h)\n    tl.store(p_source, b_h.to(p_source.dtype.element_ty), mask=mask_h)\n\n\n@triton.heuristics(\n    {\n        "HAS_REQUEST_INDICES": lambda args: args["request_indices"] is not None,\n        "ALIGN_MODE": lambda args: args["block_table"] is not None,\n    }\n)\n@triton.jit(do_not_specialize=["num_rows"])\ndef _gdn_defer_count_kernel(\n    length_reference,\n    length_base_addrs,\n    round_reference,\n    round_base_addrs,\n    parity_reference,\n    parity_base_addrs,\n    row_slot,\n    source_blocks,\n    query_start_loc,\n    num_sampled,\n    request_indices,\n    num_computed_tokens,\n    block_table,\n    stride_source_blocks,\n    block_table_width,\n    num_rows,\n    HIST: tl.constexpr,\n    BH: tl.constexpr,\n    SPEC_QUERY_LEN: tl.constexpr,\n    RECORD_ROWS: tl.constexpr,\n    MAMBA_BLOCK_SIZE: tl.constexpr,\n    HAS_REQUEST_INDICES: tl.constexpr,\n    ALIGN_MODE: tl.constexpr,\n):\n    """After the flush kernel: each row\'s new history length (0 after a flush) and step-end rounding flag."""\n    row, layer = tl.program_id(0), tl.program_id(1)\n    source_block = tl.load(source_blocks + row * stride_source_blocks).to(tl.int64)\n    if (source_block <= 0) | (row >= RECORD_ROWS):\n\n        return\n    query_len = tl.load(query_start_loc + row + 1) - tl.load(query_start_loc + row)\n    batch_row = row\n    if HAS_REQUEST_INDICES:\n        batch_row = tl.load(request_indices + row).to(tl.int64)\n    commit_len = tl.load(num_sampled + batch_row).to(tl.int32)\n    commit_len = tl.minimum(tl.maximum(commit_len, 0), query_len)\n    commit_len = tl.minimum(commit_len, SPEC_QUERY_LEN)\n    slot = tl.load(row_slot + batch_row).to(tl.int64)\n    length_pointer = tl.load(length_base_addrs + layer).to(tl.pointer_type(length_reference.dtype.element_ty))\n    round_pointer = tl.load(round_base_addrs + layer).to(tl.pointer_type(round_reference.dtype.element_ty))\n    n_old = tl.load(length_pointer + slot).to(tl.int32)\n    base = tl.where((n_old + query_len) > HIST, 0, n_old)\n    if (n_old + query_len) > HIST:\n        # the verify flushed and wrote this step\'s keys to the other key buffer: it is the one in use now\n        parity_pointer = tl.load(parity_base_addrs + layer).to(tl.pointer_type(parity_reference.dtype.element_ty))\n        tl.store(parity_pointer + slot, 1 - tl.load(parity_pointer + slot))\n    new_len = base + tl.maximum(commit_len, 0)\n    if ALIGN_MODE:\n        if commit_len > 0:\n            computed = tl.load(num_computed_tokens + batch_row).to(tl.int64)\n            boundary_col = computed // MAMBA_BLOCK_SIZE\n            boundary_len = ((boundary_col + 1) * MAMBA_BLOCK_SIZE - computed).to(tl.int32)\n            if (boundary_len <= commit_len) & (boundary_col < block_table_width):\n                new_len = 0  # flushed by the commit kernel\n    tl.store(length_pointer + slot, new_len)\n    o_j = tl.arange(0, BH)\n    in_step = (o_j >= base) & (o_j < new_len)\n    flags = (o_j == new_len - 1).to(tl.uint8)\n    tl.store(round_pointer + slot * HIST + o_j, flags, mask=in_step & (o_j < HIST))\n\n\ndef _arc3_defer_context(layers, device):\n    """The layers\' histories and their address tensors, or None (deferred commit off)."""\n    histories = tuple(getattr(layer, "arc3_defer_hist", None) for layer in layers)\n    if not histories or any(history is None for history in histories):\n\n        return None\n\n    return (\n        histories,\n        collect_base_addresses([h.correction for h in histories], device),\n        collect_base_addresses([h.key for h in histories], device),\n        collect_base_addresses([h.gate for h in histories], device),\n        collect_base_addresses([h.length for h in histories], device),\n        collect_base_addresses([h.round for h in histories], device),\n        collect_base_addresses([h.parity for h in histories], device),\n    )\n\n\ndef _arc3_defer_commit(\n    context, num_sampled, source_blocks, query_start_loc, request_indices,\n    num_computed_tokens, block_table, mamba_block_size,\n) -> None:\n    """Post-sampling: flush the rows crossing a mamba block boundary (align mode), then the history lengths."""\n    histories, corr_addrs, key_addrs, gate_addrs, len_addrs, round_addrs, parity_addrs = context.defer\n    reference = histories[0]\n    reference_state = context.states[0]\n    _, num_v_heads, head_v_dim, head_k_dim = reference_state.shape\n    num_k_heads = reference.key.shape[2]\n    num_rows = source_blocks.shape[0]\n    spec_query_len = context.records[0].spec_query_len\n    record_rows = reference.correction.shape[0]\n    row_slot = ARC3_ROW_SLOT[0]\n    if block_table is not None:\n        block_v = min(triton.next_power_of_2(head_v_dim), COMMIT_BLOCK_V)\n        _gdn_defer_commit_kernel[\n            (triton.cdiv(head_v_dim, block_v), num_rows, len(context.states) * num_v_heads)\n        ](\n            reference_state, context.state_base_addrs, context.state_block_strides,\n            reference.correction, corr_addrs, reference.key, key_addrs, reference.gate, gate_addrs,\n            reference.length, len_addrs, reference.round, round_addrs, reference.parity, parity_addrs, row_slot,\n            source_blocks, query_start_loc, num_sampled, request_indices, num_computed_tokens, block_table,\n            source_blocks.stride(0), block_table.stride(0), block_table.shape[1], num_rows,\n            H=num_k_heads, HV=num_v_heads, K=head_k_dim, V=head_v_dim,\n            BK=triton.next_power_of_2(head_k_dim), BV=block_v, HIST=reference.size,\n            SPEC_QUERY_LEN=spec_query_len, RECORD_ROWS=record_rows,\n            MAMBA_BLOCK_SIZE=mamba_block_size or 1, num_warps=COMMIT_NUM_WARPS, num_stages=2,\n        )\n    _gdn_defer_count_kernel[(num_rows, len(context.states))](\n        reference.length, len_addrs, reference.round, round_addrs, reference.parity, parity_addrs, row_slot,\n        source_blocks, query_start_loc, num_sampled, request_indices, num_computed_tokens, block_table,\n        source_blocks.stride(0), 0 if block_table is None else block_table.shape[1], num_rows,\n        HIST=reference.size, BH=triton.next_power_of_2(reference.size), SPEC_QUERY_LEN=spec_query_len,\n        RECORD_ROWS=record_rows, MAMBA_BLOCK_SIZE=mamba_block_size or 1, num_warps=1,\n    )\n\n\n__all__ = [\n')]}, {'file': 'vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py', 'edits': [('        self.recoverssm_records = self._allocate_recoverssm_records(vllm_config)\n', "        self.recoverssm_records = self._allocate_recoverssm_records(vllm_config)\n        # arcagi3 runtime_patches gdn-deferred-commit: this layer's per-request history\n        from vllm.model_executor.layers.mamba.ops import arc3_gdn_recoverssm as _arc3_gr\n\n        self.arc3_defer_hist = None\n        if self.recoverssm_records is not None and _arc3_gr.ARC3_DEFER_HIST > 0:\n            self.arc3_defer_hist = _arc3_gr.allocate_gdn_defer_history(\n                num_slots=vllm_config.scheduler_config.max_num_seqs,\n                num_k_heads=self.num_k_heads // self.tp_size,\n                num_v_heads=self.num_v_heads // self.tp_size,\n                head_k_dim=self.head_k_dim,\n                head_v_dim=self.head_v_dim,\n                size=max(_arc3_gr.ARC3_DEFER_HIST, self.num_spec + 1),\n                device=current_platform.current_device(),\n            )\n"), ('                records=self.recoverssm_records,\n                out=(\n', '                records=self.recoverssm_records,\n                hist=self.arc3_defer_hist,  # arcagi3 gdn-deferred-commit\n                request_indices=(\n                    attn_metadata.recoverssm_commit.request_indices\n                    if getattr(attn_metadata, "recoverssm_commit", None) is not None\n                    else None\n                ),\n                out=(\n')]}, {'file': 'vllm/v1/worker/gpu/model_runner.py', 'edits': [('        # Run model.\n', '        # arcagi3 runtime_patches gdn-deferred-commit: batch row -> request slot for the GDN histories\n        from vllm.model_executor.layers.mamba.ops import arc3_gdn_recoverssm as _arc3_gr\n\n        if _arc3_gr.ARC3_ROW_SLOT[0] is not None and input_batch.num_reqs > 0:\n            _arc3_gr.ARC3_ROW_SLOT[0][: input_batch.num_reqs].copy_(\n                input_batch.idx_mapping[: input_batch.num_reqs]\n            )\n\n        # Run model.\n')]}, {'file': 'vllm/v1/worker/gpu/model_states/mamba_hybrid.py', 'edits': [('        self.num_accepted_tokens_gpu[req_index].fill_(1)\n', "        self.num_accepted_tokens_gpu[req_index].fill_(1)\n        # arcagi3 runtime_patches gdn-deferred-commit: the slot's GDN histories start empty\n        from vllm.model_executor.layers.mamba.ops import arc3_gdn_recoverssm as _arc3_gr\n\n        _arc3_gr.reset_gdn_defer_history(req_index)\n")]}]},
    {'id': 'pruned-router-gemm', 'default': False, 'requires': ['sm120-gemm-m128', 'expert-prune'], 'why': "With expert-prune the router gate is [480, 2560], not the [512, 2560] of the overlay's SM120 GEMM plans, so it fell back to cuBLAS (SM80 GEMM + split-K reduce, ~8.3 us at 88 rows vs ~4.4 us on the plan; on the critical path router -> top-k -> MoE, 48 layers per decode step). A pruned router keeps the router's plans.", 'file': 'vllm/models/qwen4_exp/nvidia/arc3_sm120_gemm.py', 'edits': [('        shape, plan = specification\n        if tuple(layer.weight.shape) != shape or layer.weight.dtype != torch.bfloat16:\n            continue\n', '        shape, plan = specification\n        # arcagi3 runtime_patches pruned-router-gemm: a pruned router (expert-prune: fewer experts, same input\n        # width) keeps the router\'s plans\n        if (\n            name == "mlp.gate"\n            and layer.weight.ndim == 2\n            and layer.weight.shape[1] == shape[1]\n            and 0 < layer.weight.shape[0] < shape[0]\n        ):\n            if shape in PROJECTIONS_LARGE:\n                PROJECTIONS_LARGE.setdefault(tuple(layer.weight.shape), PROJECTIONS_LARGE[shape])\n            shape = tuple(layer.weight.shape)\n        if tuple(layer.weight.shape) != shape or layer.weight.dtype != torch.bfloat16:\n            continue\n')]},
    {'id': 'sm12x-direct-graph', 'default': False, 'requires': ['sm12x-moe'], 'why': "sm12x-moe ran the MoE kernel at the exact token count only up to 64 rows; above, FlashInfer's runner pads to the next power of two (88 -> 128 at 22 contexts: three fills + three cats, a fresh output and a copy back, ~11 us per layer on the critical path). With mixed batches CUDA-graphed (FULL_AND_PIECEWISE) every batch up to max_cudagraph_capture_size is padded to a capture size, warmed up (so compiled) before capture, so the direct path is safe up to that size; larger (eager) batches keep the padded path.", 'file': 'vllm/model_executor/layers/fused_moe/experts/flashinfer_b12x_moe.py', 'edits': [('        self._arc3_act_pack = MoEActivationPack\n', '        self._arc3_act_pack = MoEActivationPack\n        # arcagi3 runtime_patches sm12x-direct-graph: with mixed batches CUDA-graphed, every batch up to the\n        # max capture size is padded to a capture size (warmed up, so compiled, before capture)\n        from vllm.config import CUDAGraphMode, get_current_vllm_config\n\n        _cc = get_current_vllm_config().compilation_config\n        self._arc3_direct_max = 64\n        if _cc.cudagraph_mode is not None and _cc.cudagraph_mode.mixed_mode() != CUDAGraphMode.NONE:\n            self._arc3_direct_max = max(64, _cc.max_cudagraph_capture_size or 0)\n'), ('                hidden_states.shape[0] <= 64\n', '                hidden_states.shape[0] <= self._arc3_direct_max\n')]},
    {'id': 'moe-add-combine', 'default': False, 'why': "TensorRT-LLM's hc_moe_finalize_combine_norm idea: the MoE runner returned shared + routed from a separate BF16 add kernel (2.7 us per MoE layer on the decode critical path, before the next HyperConnection combine-norm); with this patch it hands the (shared, routed) pair to the next combine-norm, whose kernel adds them with the same rounding (bf16(f32(shared) + f32(routed))): bit-identical. Only at TP = EP = 1 without sequence parallelism, zero experts or hidden-size padding; the unfused combine (PLE, pipeline, deepstack) materializes the sum as before. VLLM_ARC3_MOE_ADD_COMBINE=0 turns it off.", 'files': [{'file': 'vllm/model_executor/layers/fused_moe/runner/moe_runner.py', 'edits': [('        if shared_output is not None:\n            result = shared_output + fused_output\n        else:\n            result = fused_output\n', '        if shared_output is not None:\n            # arcagi3 runtime_patches moe-add-combine: the (shared, routed) pair goes to the next HC combine-norm,\n            # which adds them with the same rounding\n            if (\n                getattr(self, "_arc3_defer_add", False)\n                and og_hidden_dim_post_xform is None\n                and not self.moe_config.is_sequence_parallel\n                and self.moe_config.tp_size == 1\n                and self.moe_config.ep_size == 1\n                and not isinstance(self.router, ZeroExpertRouter)\n                and shared_output.shape == fused_output.shape\n                and shared_output.dtype == fused_output.dtype\n            ):\n                return (shared_output, fused_output)\n            result = shared_output + fused_output\n        else:\n            result = fused_output\n')]}, {'file': 'vllm/models/qwen4_exp/nvidia/model.py', 'edits': [('from collections.abc import Iterable\n', 'import os  # arcagi3 runtime_patches moe-add-combine\nfrom collections.abc import Iterable\n'), ('        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)\n', '        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)\n        # arcagi3 runtime_patches moe-add-combine: the runner returns the (shared, routed) pair, added by the next\n        # HyperConnection combine-norm\n        self.experts._arc3_defer_add = (\n            os.environ.get("VLLM_ARC3_MOE_ADD_COMBINE", "1") == "1"\n            and not self.is_sequence_parallel\n            and not self.replicate_shared_expert\n        )\n\n    def forward(\n        self, hidden_states: torch.Tensor, already_sequence_parallel: bool = False\n    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:\n        if getattr(self.experts, "_arc3_defer_add", False):\n            if hidden_states.dim() == 2:\n                return self.experts(hidden_states=hidden_states, router_logits=hidden_states)\n            self.experts._arc3_defer_add = False\n            try:\n                return super().forward(hidden_states, already_sequence_parallel)\n            finally:\n                self.experts._arc3_defer_add = True\n        return super().forward(hidden_states, already_sequence_parallel)\n')]}, {'file': 'vllm/models/qwen4_exp/nvidia/hyperconnection.py', 'edits': [('        hidden_states, xn = hc_combine_norm(\n            hidden_states,\n            prev_block_output,\n            prev_injection,\n            self.hc_norm.weight,\n            self.config.rms_norm_eps,\n            self.hc_count,\n        )\n', '        # arcagi3 runtime_patches moe-add-combine: a (shared, routed) MoE output pair is added in the kernel\n        prev_block_output2 = None\n        if isinstance(prev_block_output, tuple):\n            prev_block_output, prev_block_output2 = prev_block_output\n        hidden_states, xn = hc_combine_norm(\n            hidden_states,\n            prev_block_output,\n            prev_injection,\n            self.hc_norm.weight,\n            self.config.rms_norm_eps,\n            self.hc_count,\n            prev_block_output2,\n        )\n'), ('        return hc_combine(hidden_states, block_output, injection, self.hc_count)\n', '        if isinstance(block_output, tuple):  # arcagi3 runtime_patches moe-add-combine: (shared, routed)\n            block_output = block_output[0] + block_output[1]\n        return hc_combine(hidden_states, block_output, injection, self.hc_count)\n')]}, {'file': 'vllm/models/qwen4_exp/nvidia/ops/hc.py', 'edits': [('def _hc_combine_norm_kernel(\n    block_ptr,\n    res_ptr,\n    inj_ptr,\n    w_ptr,\n    out_ptr,\n    y_ptr,\n    stride_block,\n    stride_res,\n    stride_inj,\n    stride_out,\n    stride_y,\n', 'def _hc_combine_norm_kernel(\n    block_ptr,\n    res_ptr,\n    inj_ptr,\n    w_ptr,\n    out_ptr,\n    y_ptr,\n    block2_ptr,\n    stride_block,\n    stride_res,\n    stride_inj,\n    stride_out,\n    stride_y,\n    stride_block2,\n'), ('    block = tl.load(\n        block_ptr + row * stride_block + offs_inner,\n        mask_inner,\n        other=0.0,\n    )\n    if inj_ptr is not None:\n        inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)\n', "    block = tl.load(\n        block_ptr + row * stride_block + offs_inner,\n        mask_inner,\n        other=0.0,\n    )\n    if block2_ptr is not None:\n        # arcagi3 runtime_patches moe-add-combine: the block output is the sum of two (the MoE's shared and\n        # routed outputs), rounded as the unfused BF16 add\n        block2 = tl.load(\n            block2_ptr + row * stride_block2 + offs_inner, mask_inner, other=0.0\n        )\n        block = (block.to(tl.float32) + block2.to(tl.float32)).to(\n            block_ptr.dtype.element_ty\n        )\n    if inj_ptr is not None:\n        inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)\n"), ('def _hc_combine_norm(\n    residual: torch.Tensor,\n    block_output: torch.Tensor,\n    injection_logits: torch.Tensor | None,\n    norm_weight: torch.Tensor,\n    eps: float,\n    hc_count: int,\n) -> tuple[torch.Tensor, torch.Tensor]:\n    N, DIM = residual.shape\n', 'def _hc_combine_norm(\n    residual: torch.Tensor,\n    block_output: torch.Tensor,\n    injection_logits: torch.Tensor | None,\n    norm_weight: torch.Tensor,\n    eps: float,\n    hc_count: int,\n    block_output2: torch.Tensor | None = None,\n) -> tuple[torch.Tensor, torch.Tensor]:\n    N, DIM = residual.shape\n    if block_output2 is not None:  # arcagi3 runtime_patches moe-add-combine\n        assert block_output2.shape == block_output.shape\n        assert block_output2.dtype == block_output.dtype\n        assert block_output2.stride(1) == 1\n'), ('        out,\n        y,\n        block_output.stride(0),\n        residual.stride(0),\n        stride_injection,\n        out.stride(0),\n        y.stride(0),\n', '        out,\n        y,\n        block_output2,\n        block_output.stride(0),\n        residual.stride(0),\n        stride_injection,\n        out.stride(0),\n        y.stride(0),\n        block_output2.stride(0) if block_output2 is not None else 0,\n'), ('def _hc_combine_norm_fake(\n    residual: torch.Tensor,\n    block_output: torch.Tensor,\n    injection_logits: torch.Tensor | None,\n    norm_weight: torch.Tensor,\n    eps: float,\n    hc_count: int,\n) -> tuple[torch.Tensor, torch.Tensor]:\n    del block_output, injection_logits, norm_weight, eps, hc_count\n', 'def _hc_combine_norm_fake(\n    residual: torch.Tensor,\n    block_output: torch.Tensor,\n    injection_logits: torch.Tensor | None,\n    norm_weight: torch.Tensor,\n    eps: float,\n    hc_count: int,\n    block_output2: torch.Tensor | None = None,\n) -> tuple[torch.Tensor, torch.Tensor]:\n    del block_output, injection_logits, norm_weight, eps, hc_count, block_output2\n'), ('def hc_combine_norm(\n    residual: torch.Tensor,\n    block_output: torch.Tensor,\n    injection_logits: torch.Tensor | None,\n    norm_weight: torch.Tensor,\n    eps: float,\n    hc_count: int,\n) -> tuple[torch.Tensor, torch.Tensor]:\n    return torch.ops.vllm.qwen4_exp_hc_combine_norm(\n        residual,\n        block_output,\n        injection_logits,\n        norm_weight,\n        eps,\n        hc_count,\n    )\n', 'def hc_combine_norm(\n    residual: torch.Tensor,\n    block_output: torch.Tensor,\n    injection_logits: torch.Tensor | None,\n    norm_weight: torch.Tensor,\n    eps: float,\n    hc_count: int,\n    block_output2: torch.Tensor | None = None,\n) -> tuple[torch.Tensor, torch.Tensor]:\n    return torch.ops.vllm.qwen4_exp_hc_combine_norm(\n        residual,\n        block_output,\n        injection_logits,\n        norm_weight,\n        eps,\n        hc_count,\n        block_output2,\n    )\n')]}]},
    {'id': 'decode-retune', 'default': False, 'requires': ['router-topk-triton', 'hc-mix-fused', 'sm120-gemm-m128'], 'why': 'Bit-identical launch retunes for 65-128 decode rows (17-32 contexts with MTP3), measured at 88 rows with cold weights: the router top-k on one warp (3.69 -> 2.87 us: the ten max passes reduce in-warp), the HyperConnection down GEMM with 4 stages (8.58 -> 8.26 us) and up-gate-mix on 32-column tiles / 32-wide K chunks with 4 stages (7.69 -> 7.18 us), the FP8 input projections with the swapped MMA and 4 stages (16384x2560 31.5 -> 30.6 us, 13312x2560 27.7 -> 26.7 us). Identical outputs.', 'files': [{'file': 'vllm/model_executor/layers/fused_moe/router/fused_topk_router.py', 'edits': [('            HAS_PAD=arc3_padding is not None, EP=1 << (gating_output.shape[1] - 1).bit_length(),\n            num_warps=4,\n', '            HAS_PAD=arc3_padding is not None, EP=1 << (gating_output.shape[1] - 1).bit_length(),\n            num_warps=1,  # arcagi3 runtime_patches decode-retune: in-warp reductions (3.69 -> 2.87 us at 88 rows)\n')]}, {'file': 'vllm/models/qwen4_exp/nvidia/arc3_sm120_gemm.py', 'edits': [('        block_inner,\n        splits,\n        num_warps=4,\n    )\n    down_out = torch.empty((rows, columns), device=xn.device, dtype=xn.dtype)\n', '        block_inner,\n        splits,\n        num_warps=4,\n        num_stages=4 if rows > 64 else 3,  # arcagi3 runtime_patches decode-retune\n    )\n    down_out = torch.empty((rows, columns), device=xn.device, dtype=xn.dtype)\n'), ('    hc_up_gate_mix[(triton.cdiv(rows, 64), triton.cdiv(hc_dim, 16))](\n        lora,\n        up_weight,\n        xn,\n        block_input,\n        rows,\n        lora_rank,\n        hc_dim,\n        hc_count,\n        64,\n        16,\n        64,\n        tl.bfloat16,\n        num_warps=4,\n    )\n', '    # arcagi3 runtime_patches decode-retune: 32-column tiles, 32-wide K chunks and 4 stages above 64 rows (the same MMA\n    # sequence along K: bit-identical)\n    up_columns, up_inner, up_stages = (32, 32, 4) if rows > 64 else (16, 64, 3)\n    hc_up_gate_mix[(triton.cdiv(rows, 64), triton.cdiv(hc_dim, up_columns))](\n        lora,\n        up_weight,\n        xn,\n        block_input,\n        rows,\n        lora_rank,\n        hc_dim,\n        hc_count,\n        64,\n        up_columns,\n        up_inner,\n        tl.bfloat16,\n        num_warps=4,\n        num_stages=up_stages,\n    )\n'), ('        (128, (128, 128, 1, 8, 3, 0, 128)),\n    ),\n    (13312, 2560): (\n', '        (128, (128, 128, 1, 8, 4, 1, 128)),  # arcagi3 runtime_patches decode-retune (31.5 -> 30.6 us at 88 rows)\n    ),\n    (13312, 2560): (\n'), ('        (128, (128, 128, 1, 8, 3, 0, 128)),\n    ),\n    (2560, 6144): (\n', '        (128, (128, 128, 1, 8, 4, 1, 128)),  # arcagi3 runtime_patches decode-retune (27.7 -> 26.7 us at 88 rows)\n    ),\n    (2560, 6144): (\n')]}]},
    {'id': 'aux-stream-priority', 'default': False, 'why': "vLLM's global aux stream (shared experts; with aux-stream-proj also the GDN / QSA input projections) at the highest stream priority. With the routing glue gone (sm12x-direct-graph) the routed MoE's GEMM1 (4840 CTAs) started while the shared expert was still running and took every SM, so the shared expert's tail (down GEMM, gate GEMV, sigmoid, mul: ~17.6 us per layer) ran after the MoE, on the critical path. A high-priority aux stream gets SMs first as MoE CTAs retire.", 'file': 'vllm/utils/torch_utils.py', 'edits': [('    if _aux_stream is None and current_platform.is_cuda_alike():\n        _aux_stream = torch.cuda.Stream()\n', "    if _aux_stream is None and current_platform.is_cuda_alike():\n        # arcagi3 runtime_patches aux-stream-priority: the side branches (shared experts, input\n        # projections) get SMs before the main stream's large MoE grids (clamped to the highest priority)\n        _aux_stream = torch.cuda.Stream(priority=-5)\n")]},
    {'id': 'qsa-tables', 'default': False, 'requires': ['qsa-kv-int'], 'why': "qsa-kv-int's INT read takes its (block_n, warps, splits, stages, compact) from a table tuned on the serving GPU (VLLM_ARC3_QSA_TABLES=<json>, written by runtime_patches/dev/tune_qsa.py; the Kaggle probe: build_notebook.py --tune-qsa) instead of its built-in one (measured on the RTX PRO 6000 Max-Q at 300 W); per kind (int_k5v6 = the main layers, int_k7v4 = the MTP draft layer) and phase, rows by base_programs (= rows x KV heads). Unset, or a kind / phase the file lacks: the built-in choice. ARC3_INTKV_CFG still overrides (tuning). The configs only change the read's schedule: every tuned config's output was checked against the built-in one's (2% of the output's scale). After the L4 probe's qsa_tables_patch.py (INT part).", 'files': [{'file': 'vllm/models/qwen4_exp/nvidia/ops/qsa.py', 'edits': [('\ndef qsa_sparse_paged_attention_int(\n    q: torch.Tensor,\n    cache: torch.Tensor,\n', '\n_ARC3_QSA_TABLES = None  # arcagi3 runtime_patches qsa-tables: VLLM_ARC3_QSA_TABLES, read once\n\n\ndef _arc3_qsa_table(kind, base_programs, use_prefill_config):\n    """arcagi3 runtime_patches qsa-tables: the tuned (block_n, warps, splits, stages, compact) of this INT read\n    ("int_k5v6", "int_k7v4", ...) and batch from VLLM_ARC3_QSA_TABLES (a JSON file {kind: {"decode" | "prefill":\n    [[max_base_programs, *config], ...]}} sorted by max_base_programs: the first row that covers base_programs,\n    the last one above them all), or None - the built-in choice (also for a kind or phase the file lacks).\n    runtime_patches/dev/tune_qsa.py measures it on the serving GPU."""\n    global _ARC3_QSA_TABLES\n    if _ARC3_QSA_TABLES is None:\n        import json\n        import os\n\n        path = os.environ.get("VLLM_ARC3_QSA_TABLES", "")\n        _ARC3_QSA_TABLES = json.load(open(path)) if path else {}\n    rows = (_ARC3_QSA_TABLES.get(kind) or {}).get("prefill" if use_prefill_config else "decode")\n    if not rows:\n        return None\n    for row in rows:\n        if base_programs <= row[0]:\n            return tuple(int(x) for x in row[1:])\n    return tuple(int(x) for x in rows[-1][1:])\n\n\ndef qsa_sparse_paged_attention_int(\n    q: torch.Tensor,\n    cache: torch.Tensor,\n'), ('    import os\n\n    if os.environ.get("ARC3_INTKV_CFG"):  # (tuning) block_n,warps,splits,stages,compact\n', '    import os\n\n    tuned = _arc3_qsa_table(f"int_k{k_bits}v{v_bits}", base_programs, use_prefill_config)\n    if tuned is not None:  # (arcagi3 qsa-tables: a table tuned on the serving GPU)\n        block_n, warps, num_splits, stages, compact = tuned\n    if os.environ.get("ARC3_INTKV_CFG"):  # (tuning) block_n,warps,splits,stages,compact\n')]}]},
    {'id': 'dflash-capture', 'default': False, 'why': "Qwen4Exp did not serve vLLM's EAGLE-3 / DFlash auxiliary hidden states (Qwen4ExpModel was no EagleModelMixin), so a DFlash drafter could not run on it. vLLM asks for layers L = target_layer_ids + 1, the completed output of layer L-1; the DFlash2 drafter for Qwen3.8-Flash-Next was trained on SGLang's capture: that completed multi-stream state averaged over the hyper-connection streams (BF16). The layer's pending combine is materialized with its own HC module for the capture (5 extra combines per forward).", 'files': [{'file': 'vllm/models/qwen4_exp/nvidia/model.py', 'edits': [('from vllm.model_executor.models.interfaces import (\n', 'from vllm.model_executor.models.interfaces import (\n    EagleModelMixin,  # arcagi3 runtime_patches dflash-capture\n'), ('class Qwen4ExpModel(nn.Module):\n', 'class Qwen4ExpModel(nn.Module, EagleModelMixin):  # arcagi3 runtime_patches dflash-capture\n'), ('        block_output = None\n        injection = None\n        last_layer = None\n', '        block_output = None\n        injection = None\n        last_layer = None\n        aux_hidden_states: list[torch.Tensor] = []  # arcagi3 runtime_patches dflash-capture\n'), ('                ngram_context=ngram_context,\n            )\n            if deepstack_input_embeds is not None and layer_idx < len(\n', '                ngram_context=ngram_context,\n            )\n            if layer_idx + 1 in self.aux_hidden_state_layers:\n                # arcagi3 runtime_patches dflash-capture: the completed multi-stream state after this layer (its pending\n                # combine materialized), averaged over the hyper-connection streams\n                completed = (\n                    layer.mlp_hyper_connection.combine(hidden_states, block_output, injection)\n                    if block_output is not None\n                    else hidden_states\n                )\n                aux_hidden_states.append(\n                    completed.unflatten(-1, (self.config.hc_count, self.config.hidden_size)).mean(dim=-2)\n                )\n            if deepstack_input_embeds is not None and layer_idx < len(\n'), ('            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n        return sample_hidden_states\n', '            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n        if aux_hidden_states:  # arcagi3 runtime_patches dflash-capture\n            return sample_hidden_states, aux_hidden_states\n        return sample_hidden_states\n')]}, {'file': 'vllm/model_executor/models/config.py', 'edits': [('        if spec_config is not None and spec_config.method not in {\n            "mtp",\n            "ngram",\n            "ngram_gpu",\n        }:\n', '        if spec_config is not None and spec_config.method not in {\n            "mtp",\n            "ngram",\n            "ngram_gpu",\n            "dflash",  # arcagi3 runtime_patches dflash-capture: a linear block draft, verified like MTP\n        }:\n')]}, {'file': 'vllm/v1/worker/gpu/model_runner.py', 'edits': [('                pre_hc_hidden_states = self.model.get_mtp_target_hidden_states()\n                spec_hidden_states = pre_hc_hidden_states[: hidden_states.shape[0]]  # type: ignore[union-attr]\n', '                pre_hc_hidden_states = self.model.get_mtp_target_hidden_states()\n                if pre_hc_hidden_states is not None:  # arcagi3 runtime_patches dflash-capture: None without an MTP drafter\n                    spec_hidden_states = pre_hc_hidden_states[: hidden_states.shape[0]]  # type: ignore[union-attr]\n'), ('                pre_hc_hidden_states = self.model.get_mtp_target_hidden_states()\n                spec_hidden_states = pre_hc_hidden_states[: draft_hidden_states.size(0)]\n', '                pre_hc_hidden_states = self.model.get_mtp_target_hidden_states()\n                if pre_hc_hidden_states is not None:  # arcagi3 runtime_patches dflash-capture: None without an MTP drafter\n                    spec_hidden_states = pre_hc_hidden_states[: draft_hidden_states.size(0)]\n')]}]},
    {'id': 'dev-kvgroups-log', 'default': False, 'why': 'dev only: log the packed KV cache buckets and groups', 'file': 'vllm/v1/core/kv_cache_utils.py', 'edits': [('    groups = []\n    for spec, page_size_layers, balanced in bucketed:\n        num_groups = num_groups_for(spec, balanced)\n', '    # arcagi3 runtime_patches dev-kvgroups-log\n    for _s, _psl, _bal in bucketed:\n        logger.info(\n            "ARC3 kv bucket %s: %d layers, pages %s, block %s, balanced %s, state %s, first %s",\n            type(_s.first_spec).__name__, len(_s.kv_cache_specs),\n            {p: len(n) for p, n in _psl.items()}, _s.first_spec.block_size, _bal,\n            is_state_bucket(_s), next(iter(_s.kv_cache_specs)),\n        )\n    logger.info("ARC3 kv anchor_bytes %d repeats_per_group %s", anchor_bytes, repeats_per_group)\n    groups = []\n    for spec, page_size_layers, balanced in bucketed:\n        num_groups = num_groups_for(spec, balanced)\n'), ('    _annotate_eagle_groups(\n        vllm_config,\n        kv_cache_spec,\n        groups,\n        use_trailing_layer_fallback=_uses_trailing_mtp_layers(vllm_config),\n    )\n    _warn_if_unannotated_eagle_mamba(vllm_config, groups)\n    return groups\n\n\ndef _uses_trailing_mtp_layers(', '    for _g in groups:  # arcagi3 runtime_patches dev-kvgroups-log\n        logger.info(\n            "ARC3 kv group %s x%d block %d first %s",\n            type(_g.kv_cache_spec.first_spec).__name__ if hasattr(_g.kv_cache_spec, "first_spec") else\n            type(_g.kv_cache_spec).__name__, len(_g.layer_names), _g.kv_cache_spec.block_size, _g.layer_names[0],\n        )\n    _annotate_eagle_groups(\n        vllm_config,\n        kv_cache_spec,\n        groups,\n        use_trailing_layer_fallback=_uses_trailing_mtp_layers(vllm_config),\n    )\n    _warn_if_unannotated_eagle_mamba(vllm_config, groups)\n    return groups\n\n\ndef _uses_trailing_mtp_layers(')]},
    {'id': 'kv-packed-state-groups', 'default': False, 'why': 'In the block-outermost (BLHNC) packed KV layout a state bucket (GDN / PLE mamba states, which with align-mode prefix caching take a block per 2304 context tokens like attention) is split so each group fits the attention anchor. Qwen3.8-Flash-Next has 37 state layers: next to 13 QSA layers (with MTP) the anchor holds 13 states (3 groups, 5 blocks per 2304 tokens); without the MTP layer (DFlash drafter) it holds 12 and 37 states took 4 groups (6 blocks per 2304 tokens, -17.5% KV tokens). A state bucket now takes one group fewer when that widens the block by at most 10% (3 x 13 states: a 22.1 -> 23.0 MB stride). No change for the MTP configuration.', 'file': 'vllm/v1/core/kv_cache_utils.py', 'edits': [('        if anchor_bytes and is_state_bucket(spec):\n            states_per_block = max(anchor_bytes // spec.first_spec.page_size_bytes, 1)\n            num_groups = max(\n                num_groups, cdiv(len(spec.kv_cache_specs), states_per_block)\n            )\n', '        if anchor_bytes and is_state_bucket(spec):\n            states_per_block = max(anchor_bytes // spec.first_spec.page_size_bytes, 1)\n            num_groups = max(\n                num_groups, cdiv(len(spec.kv_cache_specs), states_per_block)\n            )\n            # arcagi3 runtime_patches kv-packed-state-groups: one group fewer when that widens the block by <= 10%\n            # (every state group takes a block per prefix-cache block of context, like attention)\n            arc3_fewer = num_groups - 1\n            if arc3_fewer >= 1 and (\n                cdiv(len(spec.kv_cache_specs), arc3_fewer) * spec.first_spec.page_size_bytes\n                <= anchor_bytes * 1.10\n            ):\n                num_groups = arc3_fewer\n')]},
    {'id': 'dflash-draft-block', 'default': False, 'why': "A sliding-window drafter (DFlash2: 5 BF16 layers, 4 KiB per token per layer) next to the hybrid target took the primary 2304-token block: a ~9.4 MB page, ~6x the target's unified ~1.6 MB page, so unify_kv_cache_spec_page_size padded every GDN / QSA page up to it (the KV pool collapse of vllm#59117 / #62558). The drafter now takes the largest logical block that divides the primary block, is a multiple of the backend's kernel block and fits the primary page (padded to exactly it): nothing else is padded.", 'file': 'vllm/model_executor/layers/attention/attention.py', 'edits': [('            page_budget = shared_page or sw_per_token * block_size\n', '            # arcagi3 runtime_patches dflash-draft-block: next to a hybrid target (a primary page fixed by the mamba\n            # padding) a sliding-window drafter takes the largest logical block dividing the primary block, aligned\n            # to the backend\'s kernel block, whose page fits the primary page - padded to it, so unify pads nothing\n            arc3_page = vllm_config.cache_config.mamba_page_size_padded\n            # VLLM_ARC3_DFLASH_DRAFT_BLOCK: an explicit drafter block (tokens, dividing the primary block) with its\n            # natural page - in the block-outermost packed layout pages may differ, and a drafter block filling the\n            # packed stride holds its window in fewer stride-sized slots\n            import os as _arc3_os\n\n            arc3_block = int(_arc3_os.environ.get("VLLM_ARC3_DFLASH_DRAFT_BLOCK", "0") or 0)\n            if shared_page is None and arc3_page and arc3_block and block_size % arc3_block == 0:\n                return SlidingWindowSpec(\n                    block_size=arc3_block,\n                    num_kv_heads=self.num_kv_heads,\n                    head_size=self.head_size,\n                    head_size_v=self.head_size_v,\n                    dtype=self.kv_cache_torch_dtype,\n                    kv_quant_mode=quant_mode,\n                    sliding_window=self.sliding_window,\n                )\n            if shared_page is None and arc3_page:\n                from vllm.v1.attention.backend import MultipleOf as _Arc3MultipleOf\n\n                arc3_kernel = max(\n                    s.base if isinstance(s, _Arc3MultipleOf) else int(s)\n                    for s in self.attn_backend.get_supported_kernel_block_sizes()\n                )\n                arc3_blocks = [\n                    b\n                    for b in range(arc3_kernel, block_size + 1, arc3_kernel)\n                    if block_size % b == 0 and b * sw_per_token <= arc3_page\n                ]\n                if arc3_blocks:\n                    return SlidingWindowSpec(\n                        block_size=max(arc3_blocks),\n                        num_kv_heads=self.num_kv_heads,\n                        head_size=self.head_size,\n                        head_size_v=self.head_size_v,\n                        dtype=self.kv_cache_torch_dtype,\n                        kv_quant_mode=quant_mode,\n                        sliding_window=self.sliding_window,\n                        page_size_padded=arc3_page,\n                    )\n            page_budget = shared_page or sw_per_token * block_size\n')]},
    {'id': 'dflash-subset-head', 'default': False, 'requires': ['lm-head-subset'], 'why': "With lm-head-subset the target's ParallelLMHead keeps an empty (0, hidden) weight and its logits come from language_model._arc3_subset_head (kept rows, -inf elsewhere). A DFlash drafter shared the emptied head module, so its candidate top-k ran over a 0-token vocabulary (FlashInfer radix top-k: SIGFPE in the profile run). The drafter now shares the subset head, so its candidates come from the ids the target can emit.", 'file': 'vllm/v1/worker/gpu/spec_decode/dflash/utils.py', 'edits': [('        if draft_lm_head is not None:\n            del dflash_model.lm_head\n        dflash_model.lm_head = target_lm_head\n', '        if draft_lm_head is not None:\n            del dflash_model.lm_head\n        dflash_model.lm_head = target_lm_head\n        # arcagi3 runtime_patches dflash-subset-head: lm-head-subset emptied the target\'s head; its logits come\n        # from the subset head (kept rows, -inf elsewhere): the drafter\'s candidates use the same one\n        arc3_subset = getattr(target_language_model, "_arc3_subset_head", None)\n        if arc3_subset is not None:\n            if not hasattr(arc3_subset, "shard_indices"):\n                arc3_subset.shard_indices = target_lm_head.shard_indices\n            del dflash_model.lm_head\n            dflash_model.lm_head = arc3_subset\n            # VLLM_ARC3_DFLASH_DRAFT_VOCAB: candidates from the draft vocabulary only (as the MTP head drafts):\n            # its rows of the subset head, a ~3x smaller GEMM per draft step\n            import os as _arc3_os\n\n            import torch\n\n            arc3_vocab_file = _arc3_os.environ.get("VLLM_ARC3_DFLASH_DRAFT_VOCAB", "")\n            if arc3_vocab_file:\n                from vllm.models.qwen4_exp.nvidia.mtp import load_draft_vocab_token_ids\n\n                arc3_dev = arc3_subset.ids.device\n                arc3_draft = load_draft_vocab_token_ids(arc3_vocab_file, arc3_subset.vocab).to(arc3_dev)\n                arc3_lut = torch.full((arc3_subset.vocab,), -1, dtype=torch.long, device=arc3_dev)\n                arc3_lut[arc3_subset.ids] = torch.arange(arc3_subset.ids.numel(), device=arc3_dev)\n                arc3_pos = arc3_lut[arc3_draft.long()]\n                arc3_keep = arc3_pos >= 0\n                arc3_head = object.__new__(type(arc3_subset))\n                arc3_head.vocab = arc3_subset.vocab\n                arc3_head.ids = arc3_draft.long()[arc3_keep]\n                arc3_head.weight = arc3_subset.weight.index_select(0, arc3_pos[arc3_keep])\n                arc3_head.quant_method = arc3_head\n                arc3_head.shard_indices = arc3_subset.shard_indices\n                dflash_model.lm_head = arc3_head\n')]},
    {'id': 'embed-hot-row', 'default': False, 'why': "The pinned-host input embedding reads one row per token over PCIe (UVA). It can now keep one hot token's row on the GPU; a DFlash drafter registers its mask token (4 of the 5 query tokens per request: ~100 identical host reads per step, a 77 us lookup).", 'files': [{'file': 'vllm/models/qwen4_exp/nvidia/model.py', 'edits': [('def _lookup_embedding_from_pinned_kernel(\n    weight_ptr,\n    ids_ptr,\n    output_ptr,\n    embedding_dim,\n    BLOCK_D: tl.constexpr,\n):\n    """Copy one embedding row per program through a CUDA view of pinned host memory."""\n    row_id = tl.program_id(0)\n    token_id = tl.load(ids_ptr + row_id)\n    offsets = tl.arange(0, BLOCK_D)\n    mask = offsets < embedding_dim\n    values = tl.load(weight_ptr + token_id * embedding_dim + offsets, mask=mask)\n', 'def _lookup_embedding_from_pinned_kernel(\n    weight_ptr,\n    ids_ptr,\n    output_ptr,\n    embedding_dim,\n    BLOCK_D: tl.constexpr,\n    hot_id=-1,\n    hot_row_ptr=None,\n):\n    """Copy one embedding row per program through a CUDA view of pinned host memory."""\n    row_id = tl.program_id(0)\n    token_id = tl.load(ids_ptr + row_id)\n    offsets = tl.arange(0, BLOCK_D)\n    mask = offsets < embedding_dim\n    if hot_row_ptr is not None:  # arcagi3 runtime_patches embed-hot-row: the hot token\'s row from device memory\n        is_hot = token_id == hot_id\n        values = tl.load(weight_ptr + token_id * embedding_dim + offsets, mask=mask & (token_id != hot_id))\n        hot = tl.load(hot_row_ptr + offsets, mask=mask & is_hot)\n        values = tl.where(is_hot, hot, values)\n    else:\n        values = tl.load(weight_ptr + token_id * embedding_dim + offsets, mask=mask)\n'), ('            _lookup_embedding_from_pinned_kernel[(flat_ids.numel(),)](\n                layer.uva_weight,\n                flat_ids,\n                output,\n                layer.embedding_dim,\n                BLOCK_D=layer.lookup_block_size,\n            )\n', '            _lookup_embedding_from_pinned_kernel[(flat_ids.numel(),)](\n                layer.uva_weight,\n                flat_ids,\n                output,\n                layer.embedding_dim,\n                BLOCK_D=layer.lookup_block_size,\n                hot_id=getattr(layer, "arc3_hot_id", -1),  # arcagi3 runtime_patches embed-hot-row\n                hot_row_ptr=getattr(layer, "arc3_hot_row", None),\n            )\n')]}, {'file': 'vllm/v1/worker/gpu/spec_decode/dflash/utils.py', 'edits': [('    maybe_share_target_embed(dflash_model, draft_inner, target_inner)\n', '    maybe_share_target_embed(dflash_model, draft_inner, target_inner)\n    # arcagi3 runtime_patches embed-hot-row: the drafter\'s mask token (4 of 5 query tokens) read from a device copy of its row\n    arc3_embed = getattr(target_inner, "embed_tokens", None)\n    arc3_mask = (getattr(draft_model_config.hf_config, "dflash_config", None) or {}).get("mask_token_id")\n    if arc3_embed is not None and hasattr(arc3_embed, "uva_weight") and arc3_mask is not None:\n        arc3_embed.arc3_hot_id = int(arc3_mask)\n        arc3_embed.arc3_hot_row = arc3_embed.weight.data[int(arc3_mask)].to(arc3_embed.uva_weight.device).contiguous()\n')]}]},
    {'id': 'dflash-fp8', 'default': False, 'why': 'A DFlash drafter quantized to FP8 (speculative_config quantization=fp8, halving its dense weight reads) crashed in the context K/V precompute: the fused K/V weight slices the K/V rows of qkv_proj.weight, which FP8 stores transposed ([in, out], per-tensor scale), so the slice was empty. Those rows are now dequantized to the activation dtype for the fused GEMM; the per-layer projections run in FP8.', 'file': 'vllm/model_executor/models/qwen3_dflash.py', 'edits': [('        kv_weights = [a.qkv_proj.weight[a.q_size :] for a in layers_attn]\n', '        # arcagi3 runtime_patches dflash-fp8: an FP8 qkv_proj stores its weight transposed ([in, out]) with a\n        # per-tensor (or per-channel) scale: take the K/V rows dequantized to the norm\'s dtype\n        def _arc3_dense_weight(proj):\n            w = proj.weight\n            if w.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):\n                return w\n            wf = w.float()\n            if wf.shape[0] != proj.output_size_per_partition:\n                wf = wf.t()\n            scale = getattr(proj, "weight_scale", None)\n            if scale is not None:\n                scale = scale.float().reshape(-1)\n                wf = wf * (scale.view(-1, 1) if scale.numel() == wf.shape[0] else scale[0])\n            return wf.to(self.hidden_norm.weight.dtype)\n\n        kv_weights = [_arc3_dense_weight(a.qkv_proj)[a.q_size :] for a in layers_attn]\n')]},
    {'id': 'dflash-eagle-group', 'default': False, 'why': "The KV cache planner flags the drafter's groups for the EAGLE last-block drop on prefix hits; a DFlash drafter was never identified, so every group, the GDN / Mamba groups too, took the drop and hybrid prefix reuse collapsed (e2e: prefix hits 58% vs 92%, gen tok/s halved; fixed upstream by vllm#61455's explicit draft-layer tags, newer than this build). DFlash drafter layers register after the target's like MTP's, so the positional rule now covers dflash: only the drafter's group drops its last block.", 'file': 'vllm/v1/core/kv_cache_utils.py', 'edits': [('    if spec_config.method == "mtp":\n        return True\n', '    # arcagi3 runtime_patches dflash-eagle-group: DFlash drafter layers also register after the target\'s (vllm#61455\'s\n    # explicit tags are newer than this build); unflagged, every group took the EAGLE drop\n    if spec_config.method in ("mtp", "dflash"):\n        return True\n')]},
    {'id': 'dev-hit-log', 'default': False, 'why': "Dev only: logs the hybrid coordinator's fixed-point cache-hit search per group visit and the final hit.", 'file': 'vllm/v1/core/kv_cache_coordinator.py', 'edits': [('        eagle_verified: set[int] = set()\n\n        while True:\n            curr_hit_length = hit_length\n', '        eagle_verified: set[int] = set()\n        _arc3_trace = []  # arcagi3 runtime_patches dev-hit-log\n\n        while True:\n            curr_hit_length = hit_length\n'), ('                curr_hit_length = _new_hit_length\n                for group_id, blocks in zip(group_ids, hit_blocks):\n', '                _arc3_trace.append(\n                    f"{type(spec).__name__[:5]}{len(group_ids)}"\n                    f"{\'E\' if use_eagle else \'\'}{\'d\' if drop_eagle_block else \'\'}"\n                    f":{_max_length}->{_new_hit_length}"\n                )\n                curr_hit_length = _new_hit_length\n                for group_id, blocks in zip(group_ids, hit_blocks):\n'), ('        num_uncached_common_prefix_tokens = longest_hit_length - hit_length\n        cache_hit_blocks = tuple(\n', '        num_uncached_common_prefix_tokens = longest_hit_length - hit_length\n        if max_cache_hit_length > 2048:\n            logger.info(\n                "ARC3HIT max=%d hit=%d %s", max_cache_hit_length, hit_length, " ".join(_arc3_trace)\n            )\n        cache_hit_blocks = tuple(\n')]},
    {'id': 'swa-fine-hits', 'default': False, 'why': "Fine-grained (hash_block_size) prefix-cache hits for sliding-window groups. The hybrid coordinator turns fine-grained hits off for the whole model when one group's manager needs block-aligned lookups; a DFlash drafter's sliding-window group was that group, so every hit fell back to the 2304-token scheduler block (e2e prefix hits 75% vs MTP's 93%, gen tok/s 725 vs 1317). The sliding-window manager now probes hits like full attention: the tail block is a cached full block or a partial entry registered at the prompt end, the blocks back to the window start must be cached, the EAGLE drop takes one hash unit, and the shared tail goes through the existing copy-on-write; with no partial entry at the hit, the cached full block covering it serves (a partial entry is dropped once its block fills during decode, and unlike full attention the sliding-window lookup is redone at each shorter candidate). Only the blocks a hit at a reachable boundary reads are cached (as the block-aligned mask does): caching every block the window frees filled the LRU free queue and evicted the blocks a next turn needs (replay: resent prompts hit 0.5% vs 70%).", 'file': 'vllm/v1/core/single_type_kv_cache_manager.py', 'edits': [('class SlidingWindowManager(SingleTypeKVCacheManager):\n    def __init__(self, kv_cache_spec: SlidingWindowSpec, **kwargs) -> None:\n', 'class SlidingWindowManager(SingleTypeKVCacheManager):\n    # arcagi3 runtime_patches swa-fine-hits: hits on hash_block_size boundaries (see\n    # _arc3_find_fine_grained_hit); without it one sliding-window group turned\n    # fine-grained hits off for every group of a hybrid model\n    supports_fine_grained_hash_lookup: ClassVar[bool] = True\n\n    def __init__(self, kv_cache_spec: SlidingWindowSpec, **kwargs) -> None:\n'), ('        self.extra_retained_tokens = kv_cache_spec.extra_retained_tokens\n\n    @classmethod\n    def _contiguous_blocks_for_hit(\n', "        self.extra_retained_tokens = kv_cache_spec.extra_retained_tokens\n\n    def cache_blocks(\n        self,\n        request: Request,\n        num_tokens: int,\n        retention_interval: int | None = None,\n        *,\n        replay_boundaries: Sequence[int],\n    ) -> None:\n        super().cache_blocks(\n            request,\n            num_tokens,\n            retention_interval=retention_interval,\n            replay_boundaries=replay_boundaries,\n        )\n        # arcagi3 runtime_patches swa-fine-hits: register the prompt tail as a partial entry, as full\n        # attention does, so the next turn can hit inside the tail block\n        if self.cache_hit_alignment_tokens < self.block_size:\n            FullAttentionManager._cache_partial_tail_block(self, request, num_tokens)\n\n    @classmethod\n    def _arc3_find_fine_grained_hit(\n        cls,\n        block_hashes: BlockHashList,\n        max_length: int,\n        kv_cache_group_ids: list[int],\n        block_pool: BlockPool,\n        kv_cache_spec: SlidingWindowSpec,\n        drop_eagle_block: bool,\n        alignment_tokens: int,\n    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:\n        # arcagi3 runtime_patches swa-fine-hits: the longest hit on an alignment_tokens boundary whose\n        # tail block is a cached full block or a partial entry and whose earlier\n        # blocks back to the window start are cached. The EAGLE drop takes one\n        # unit (the tail's KV is append-only), so the window reaches one unit further.\n        assert isinstance(block_hashes, Sequence)\n        block_size = kv_cache_spec.block_size\n        scale = block_size // alignment_tokens\n        full_hashes = BlockHashListWithBlockSize(\n            block_hashes, alignment_tokens, block_size\n        )\n        need = kv_cache_spec.sliding_window - 1\n        if drop_eagle_block:\n            need += alignment_tokens\n        end = min(max_length // alignment_tokens, len(block_hashes))\n        while end > 0:\n            hit_length = end * alignment_tokens\n            tail_idx = (hit_length - 1) // block_size\n            tail = block_pool.get_cached_block(\n                full_hashes[tail_idx] if end % scale == 0 else block_hashes[end - 1],\n                kv_cache_group_ids,\n            )\n            if not tail and end % scale and (tail_idx + 1) * scale <= len(block_hashes):\n                # the full block covering the hit: its first tokens are this hit's\n                # (a partial entry is dropped once its block fills during decode)\n                tail = block_pool.get_cached_block(full_hashes[tail_idx], kv_cache_group_ids)\n            if not tail:\n                end -= 1\n                continue\n            first_idx = max(0, hit_length - need) // block_size\n            run = []\n            miss = -1\n            for i in range(tail_idx - 1, first_idx - 1, -1):\n                cached = block_pool.get_cached_block(full_hashes[i], kv_cache_group_ids)\n                if not cached:\n                    miss = i\n                    break\n                run.append(cached)\n            if miss >= 0:\n                # every longer candidate's window still needs block `miss`\n                end = min(end - 1, (miss + 1) * scale)\n                continue\n            run.reverse()\n            computed_blocks = tuple(\n                [block_pool.null_block] * first_idx\n                + [cached[g] for cached in run]\n                + [tail[g]]\n                for g in range(len(kv_cache_group_ids))\n            )\n            if drop_eagle_block:\n                hit_length -= alignment_tokens\n                num_blocks = cdiv(hit_length, block_size)\n                for computed in computed_blocks:\n                    del computed[num_blocks:]\n            return computed_blocks, hit_length\n        return tuple([] for _ in range(len(kv_cache_group_ids))), 0\n\n    @classmethod\n    def _contiguous_blocks_for_hit(\n"), ('            supports_fine_grained_hash_lookup=cls.supports_fine_grained_hash_lookup,\n            alignment_tokens=alignment_tokens,\n        )\n\n        # The number of contiguous blocks needed for a prefix cache hit.\n        sliding_window_contiguous_blocks = cls._contiguous_blocks_for_hit(\n', '            supports_fine_grained_hash_lookup=cls.supports_fine_grained_hash_lookup,\n            alignment_tokens=alignment_tokens,\n        )\n        # arcagi3 runtime_patches swa-fine-hits: fine-grained mode keeps the raw hash list\n        if (\n            alignment_tokens < kv_cache_spec.block_size\n            and kv_cache_spec.block_size % alignment_tokens == 0\n        ):\n            return cls._arc3_find_fine_grained_hit(\n                block_hashes,\n                max_length,\n                kv_cache_group_ids,\n                block_pool,\n                kv_cache_spec,\n                drop_eagle_block,\n                alignment_tokens,\n            )\n\n        # The number of contiguous blocks needed for a prefix cache hit.\n        sliding_window_contiguous_blocks = cls._contiguous_blocks_for_hit(\n'), ('        assert isinstance(kv_cache_spec, SlidingWindowSpec)\n        if alignment_tokens is None:\n            # Fast path: when the coordinator imposes no alignment constraint.\n            return None\n        block_size = kv_cache_spec.block_size * dcp_world_size\n', '        assert isinstance(kv_cache_spec, SlidingWindowSpec)\n        if alignment_tokens is None:\n            # Fast path: when the coordinator imposes no alignment constraint.\n            return None\n        # arcagi3 runtime_patches swa-fine-hits: with fine-grained hits keep only the blocks a hit at a\n        # reachable boundary (or segment end) reads: the window behind it plus the\n        # EAGLE lookahead unit. Caching every block hashes everything the window\n        # frees, and those LRU entries evicted the blocks a next turn needs.\n        if alignment_tokens < kv_cache_spec.block_size:\n            if retention_interval is None:\n                return None\n            block_size = kv_cache_spec.block_size * dcp_world_size\n            lookahead = alignment_tokens if use_eagle else 0\n            ends = list(reachable_boundaries)\n            if retention_interval > 0:\n                ends.extend(\n                    range(retention_interval, end_block * block_size + 1, retention_interval)\n                )\n            mask = [False] * (end_block - start_block)\n            for b in ends:\n                if b + lookahead <= 0:\n                    continue\n                lo = max(0, b - kv_cache_spec.sliding_window + 1) // block_size\n                hi = (b + lookahead - 1) // block_size\n                for j in range(max(start_block, lo), min(end_block, hi + 1)):\n                    mask[j - start_block] = True\n            return mask\n        block_size = kv_cache_spec.block_size * dcp_world_size\n')]},
    {'id': 'dev-swa-debug', 'default': False, 'why': 'Dev only (on top of swa-fine-hits): VLLM_ARC3_SWA_HIT_DEBUG=1 logs why sliding-window fine-grained hits fail.', 'file': 'vllm/v1/core/single_type_kv_cache_manager.py', 'edits': [('        end = min(max_length // alignment_tokens, len(block_hashes))\n        while end > 0:\n', '        end = min(max_length // alignment_tokens, len(block_hashes))\n        import os as _os\n\n        _dbg = max_length > 8192 and _os.environ.get("VLLM_ARC3_SWA_HIT_DEBUG") == "1"\n        _first = None\n        _end0 = end\n\n        def _arc3_log(h):\n            nb = (_end0 * alignment_tokens) // block_size\n            near = "".join(\n                "1" if block_pool.get_cached_block(full_hashes[i], kv_cache_group_ids) else "0"\n                for i in range(max(0, nb - 6), nb)\n            )\n            part = _end0 > 0 and bool(\n                block_pool.get_cached_block(block_hashes[_end0 - 1], kv_cache_group_ids)\n            )\n            logger.info(\n                "ARC3SWA max=%d hit=%d first_fail=%s full_before_end=%s partial_at_end=%s",\n                max_length, h, _first, near, part,\n            )\n\n        while end > 0:\n'), ("            if miss >= 0:\n                # every longer candidate's window still needs block `miss`\n", "            if miss >= 0:\n                if _dbg and _first is None:\n                    _first = (hit_length, tail_idx, first_idx, miss)\n                # every longer candidate's window still needs block `miss`\n"), ('            return computed_blocks, hit_length\n        return tuple([] for _ in range(len(kv_cache_group_ids))), 0\n', '            if _dbg:\n                _arc3_log(hit_length)\n            return computed_blocks, hit_length\n        if _dbg:\n            _arc3_log(0)\n        return tuple([] for _ in range(len(kv_cache_group_ids))), 0\n')]},
    {'id': 'attn-block-align', 'default': False, 'why': 'VLLM_ARC3_ATTN_BLOCK_ALIGN rounds the hybrid attention block (sized so the attention page covers the mamba page) up to a multiple of the given tokens. With 7 speculative tokens the block became 2432, which the QSA ring capacity (compress 4 + 7 drafts -> 12) does not divide; 384 gives 2688.', 'file': 'vllm/platforms/interface.py', 'edits': [('            indexer_align = cls._get_indexer_block_alignment(vllm_config)\n            if indexer_align:\n                attn_block_size = indexer_align * cdiv(attn_block_size, indexer_align)\n', '            indexer_align = cls._get_indexer_block_alignment(vllm_config)\n            if indexer_align:\n                attn_block_size = indexer_align * cdiv(attn_block_size, indexer_align)\n            # arcagi3 runtime_patches attn-block-align: round up to a multiple of\n            # VLLM_ARC3_ATTN_BLOCK_ALIGN tokens (e.g. one the QSA ring capacity divides)\n            import os as _os\n\n            _arc3_align = int(_os.environ.get("VLLM_ARC3_ATTN_BLOCK_ALIGN") or 0)\n            if _arc3_align:\n                attn_block_size = _arc3_align * cdiv(attn_block_size, _arc3_align)\n')]},
    {'id': 'gdn-wy-verify', 'default': False, 'why': "The deferred GDN commit with FlashInfer's WY output-only MTP verify (as Penny Royal / sglang#30967): the history keeps raw tokens, every slot's [history | window] goes through one tensor-core WY launch (the running state read once by TMA: ~23 us vs 34-45 us at boost, bandwidth- not latency-bound under the power cap), and the post-sampling commit replays the raw history into the running state when a row's next window would not fit or it crosses a mamba block boundary. Opt-in VLLM_ARC3_GDN_WY=1 with VLLM_ARC3_GDN_DEFER > 0; VLLM_ARC3_GDN_WY_HIST (12). Not bit-identical (~0.4% vs FP32 against ~0.2%).", 'files': [{'file': 'vllm/model_executor/layers/mamba/ops/arc3_gdn_recoverssm.py', 'edits': [('    check_verify_inputs(q, k, v, a, b, state, query_start_loc, state_indices, records)\n    _, num_tokens, num_k_heads, head_k_dim = q.shape\n', '    check_verify_inputs(q, k, v, a, b, state, query_start_loc, state_indices, records)\n    if isinstance(hist, GDNWYHistory):  # arcagi3 runtime_patches gdn-wy-verify\n        return _arc3_wy_verify(\n            q, k, v, a, b, A_log, dt_bias, state, query_start_loc, state_indices, hist, request_indices, out\n        )\n    _, num_tokens, num_k_heads, head_k_dim = q.shape\n'), ('    histories = tuple(getattr(layer, "arc3_defer_hist", None) for layer in layers)\n    if not histories or any(history is None for history in histories):\n\n        return None\n', '    histories = tuple(getattr(layer, "arc3_defer_hist", None) for layer in layers)\n    if not histories or any(history is None for history in histories):\n\n        return None\n    if isinstance(histories[0], GDNWYHistory):  # arcagi3 runtime_patches gdn-wy-verify\n        return _arc3_wy_context(layers, histories, device)\n'), ('    """Post-sampling: flush the rows crossing a mamba block boundary (align mode), then the history lengths."""\n', '    """Post-sampling: flush the rows crossing a mamba block boundary (align mode), then the history lengths."""\n    if isinstance(context.defer, Arc3WYContext):  # arcagi3 runtime_patches gdn-wy-verify\n        return _arc3_wy_commit(\n            context, num_sampled, source_blocks, query_start_loc, request_indices,\n            num_computed_tokens, block_table, mamba_block_size,\n        )\n'), ('__all__ = [\n    "GDNRecoverSSMCommitContext",\n', '# ---------------------------------------------------------------------------------------------------------------\n# arcagi3 runtime_patches gdn-wy-verify: the deferred commit with FlashInfer\'s WY output-only MTP verify. The\n# history keeps each slot\'s raw tokens in [slots, 16, ...] buffers laid out [history | window | stale]; the forward\n# copies the window to the rows after the history, runs one WY launch over every slot (output-only: the running\n# state is read, never written) and gathers the window rows\' outputs. The post-sampling commit replays the raw\n# history into the running state (and the boundary checkpoint) when a row\'s next window would not fit or it\n# crosses a mamba block boundary. Not bit-identical to the stock recurrence.\nARC3_GDN_WY = _arc3_os.environ.get("VLLM_ARC3_GDN_WY", "0") == "1"\nARC3_WY_ROWS = 16  # the WY kernel\'s token rows\nARC3_WY_SCRATCH: dict = {}  # (device, slots) -> (q16, out16, slot_state, slot_base), shared by the layers\n_ARC3_WY_COMPILED: dict = {}\n_ARC3_WY_LAUNCH: dict = {}\n\n\nclass GDNWYHistory:\n    """One layer\'s WY history: k [slots, 16, H, K], v [slots, 16, HV, V], a / b [slots, 16, HV] (BF16 raw tokens,\n    rows [0, length) not yet in the running state), ``length`` [slots] int32, ``size`` the history capacity and\n    ``scratch`` the layers\' shared (q16, out16, slot_state, slot_base)."""\n\n    def __init__(self, k, v, a, b, length, size, scratch):\n        self.k, self.v, self.a, self.b, self.length, self.hist_size, self.scratch = k, v, a, b, length, size, scratch\n\n    @property\n    def size(self) -> int:\n\n        return self.hist_size\n\n    @property\n    def num_bytes(self) -> int:\n\n        return sum(t.numel() * t.element_size() for t in (self.k, self.v, self.a, self.b, self.length))\n\n\ndef allocate_gdn_wy_history(\n    num_slots: int,\n    num_k_heads: int,\n    num_v_heads: int,\n    head_k_dim: int,\n    head_v_dim: int,\n    size: int,\n    device: torch.device | str | int,\n) -> GDNWYHistory:\n    """Allocate one layer\'s WY history (``size`` is ignored: VLLM_ARC3_GDN_WY_HIST, default 12, sets it)."""\n    device = torch.device(device if not isinstance(device, int) else f"cuda:{device}")\n    if device.type == "cuda" and device.index is None:\n        device = torch.device("cuda", torch.cuda.current_device())\n    if ARC3_ROW_SLOT[0] is None:\n        ARC3_ROW_SLOT[0] = torch.zeros(num_slots + 64, dtype=torch.int32, device=device)\n    rows = ARC3_WY_ROWS\n\n    def zeros(*shape, dtype=torch.bfloat16):\n\n        return torch.zeros(shape, dtype=dtype, device=device)\n\n    key = (str(device), num_slots)\n    if key not in ARC3_WY_SCRATCH:\n        ARC3_WY_SCRATCH[key] = (\n            zeros(num_slots, rows, num_k_heads, head_k_dim),\n            zeros(num_slots, rows, num_v_heads, head_v_dim),\n            zeros(num_slots, dtype=torch.int32),\n            zeros(num_slots, dtype=torch.int32),\n        )\n    history = GDNWYHistory(\n        k=zeros(num_slots, rows, num_k_heads, head_k_dim),\n        v=zeros(num_slots, rows, num_v_heads, head_v_dim),\n        a=zeros(num_slots, rows, num_v_heads),\n        b=zeros(num_slots, rows, num_v_heads),\n        length=zeros(num_slots, dtype=torch.int32),\n        size=int(_arc3_os.environ.get("VLLM_ARC3_GDN_WY_HIST", "12")),\n        scratch=ARC3_WY_SCRATCH[key],\n    )\n    ARC3_HIST_LENGTHS.append(history.length)\n\n    return history\n\n\n@triton.heuristics({"HAS_REQUEST_INDICES": lambda args: args["request_indices"] is not None})\n@triton.jit\ndef _gdn_wy_prepare_kernel(\n    q, k, v, a, b, q16, k16, v16, a16, b16, slot_state, slot_base, length, row_slot, state_indices,\n    query_start_loc, request_indices, stride_q, stride_k, stride_v, stride_a, stride_b, stride_state_indices,\n    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, ROWS: tl.constexpr,\n    BLOCK: tl.constexpr, BH: tl.constexpr, HAS_REQUEST_INDICES: tl.constexpr,\n):\n    """Copy each speculative row\'s window token ``t`` to its slot\'s row ``length + t``; point the slot at the row\'s\n    running state."""\n    row, t, part = tl.program_id(0), tl.program_id(1), tl.program_id(2)\n    source = tl.load(state_indices + row * stride_state_indices).to(tl.int32)\n    start = tl.load(query_start_loc + row)\n    query_len = tl.load(query_start_loc + row + 1) - start\n    if (source <= 0) | (t >= query_len):\n\n        return\n    batch_row = row\n    if HAS_REQUEST_INDICES:\n        batch_row = tl.load(request_indices + row)\n    slot = tl.load(row_slot + batch_row).to(tl.int64)\n    base = tl.load(length + slot)\n    if (t == 0) & (part == 0):\n        tl.store(slot_state + slot, source)\n        tl.store(slot_base + slot, base)\n    token = (start + t).to(tl.int64)\n    dst = slot * ROWS + base + t\n    o = tl.arange(0, BLOCK)\n    if part == 0:\n        x = tl.load(q + token * stride_q + o, mask=o < H * K)\n        tl.store(q16 + dst * (H * K) + o, x, mask=o < H * K)\n    elif part == 1:\n        x = tl.load(k + token * stride_k + o, mask=o < H * K)\n        tl.store(k16 + dst * (H * K) + o, x, mask=o < H * K)\n    elif part == 2:\n        for c in tl.static_range(0, HV * V, BLOCK):\n            x = tl.load(v + token * stride_v + c + o, mask=(c + o) < HV * V)\n            tl.store(v16 + dst * (HV * V) + c + o, x, mask=(c + o) < HV * V)\n    else:\n        oh = tl.arange(0, BH)\n        tl.store(a16 + dst * HV + oh, tl.load(a + token * stride_a + oh, mask=oh < HV), mask=oh < HV)\n        tl.store(b16 + dst * HV + oh, tl.load(b + token * stride_b + oh, mask=oh < HV), mask=oh < HV)\n\n\n@triton.heuristics({"HAS_REQUEST_INDICES": lambda args: args["request_indices"] is not None})\n@triton.jit\ndef _gdn_wy_gather_kernel(\n    out16, out, slot_state, slot_base, row_slot, state_indices, query_start_loc, request_indices,\n    stride_out, stride_state_indices, HV: tl.constexpr, V: tl.constexpr, ROWS: tl.constexpr,\n    BLOCK: tl.constexpr, HAS_REQUEST_INDICES: tl.constexpr,\n):\n    """The window rows\' outputs to the layer output (zeros for null rows); reset the slot\'s state index."""\n    row, t, part = tl.program_id(0), tl.program_id(1), tl.program_id(2)\n    start = tl.load(query_start_loc + row)\n    query_len = tl.load(query_start_loc + row + 1) - start\n    if t >= query_len:\n\n        return\n    token = (start + t).to(tl.int64)\n    o = part * BLOCK + tl.arange(0, BLOCK)\n    mask = o < HV * V\n    source = tl.load(state_indices + row * stride_state_indices).to(tl.int32)\n    if source <= 0:\n        tl.store(out + token * stride_out + o, tl.zeros([BLOCK], out.dtype.element_ty), mask=mask)\n\n        return\n    batch_row = row\n    if HAS_REQUEST_INDICES:\n        batch_row = tl.load(request_indices + row)\n    slot = tl.load(row_slot + batch_row).to(tl.int64)\n    base = tl.load(slot_base + slot)\n    x = tl.load(out16 + (slot * ROWS + base + t) * (HV * V) + o, mask=mask)\n    tl.store(out + token * stride_out + o, x, mask=mask)\n    if (t == 0) & (part == 0):\n        tl.store(slot_state + slot, 0)\n\n\ndef _arc3_wy_launch(layer_key, q16, k16, v16, a16, b16, A_log, dt_bias, state, slot_state, out16) -> None:\n    """FlashInfer\'s WY output-only gated_delta_rule_mtp for 16 rows per slot, on the strided state pool as is\n    (static layout: one compile, no .contiguous() copy of the pool); arguments cached per layer and stream."""\n    stream = torch.cuda.current_stream(q16.device).cuda_stream\n    launch = _ARC3_WY_LAUNCH.get((layer_key, stream))\n    if launch is None:\n        import math\n\n        import cuda.bindings.driver as cuda_driver\n        import cutlass.cute as cute\n        from cutlass.cute.runtime import from_dlpack\n\n        import flashinfer.gdn_kernels.gdn_decode_bf16_wy_output_only as wym\n\n        slots, num_v_heads, head_k_dim = q16.shape[0], v16.shape[2], q16.shape[3]\n        target = wym.gdn_device_target(q16.device)\n        mbp = max(1, min(math.ceil(num_v_heads * slots / target.num_sms) + 1, 8))\n\n        def dynamic(tensor):\n\n            return from_dlpack(tensor, 16).mark_compact_shape_dynamic(\n                mode=0, stride_order=tuple(range(tensor.dim())), divisibility=1\n            )\n\n        args = [\n            dynamic(q16), dynamic(k16), dynamic(v16), dynamic(a16), dynamic(b16),\n            from_dlpack(wym._cached_bf16(A_log), 16), from_dlpack(wym._cached_bf16(dt_bias), 16),\n            from_dlpack(state, 16), dynamic(slot_state), dynamic(out16), 1.0 / math.sqrt(head_k_dim),\n            num_v_heads, v16.shape[3], q16.shape[2], cuda_driver.CUstream(stream),\n        ]\n        compile_key = (target.compile_key, mbp, slots, tuple(state.shape), tuple(state.stride()))\n        compiled = _ARC3_WY_COMPILED.get(compile_key)\n        if compiled is None:\n            kernel = wym.GdnDecodeKernel(\n                disable_state_update=True, min_blocks_per_mp=mbp, t_input=ARC3_WY_ROWS, n_valid=ARC3_WY_ROWS,\n                qkv_row_stride=0, ab_native=False,\n            )\n            compiled = cute.compile[wym.gdn_compile_options(q16.device)](kernel, *args)\n            _ARC3_WY_COMPILED[compile_key] = compiled\n        launch = (compiled, args)\n        _ARC3_WY_LAUNCH[(layer_key, stream)] = launch\n    compiled, args = launch\n    compiled(*args)\n\n\ndef _arc3_wy_verify(\n    q, k, v, a, b, A_log, dt_bias, state, query_start_loc, state_indices, hist, request_indices, out\n) -> torch.Tensor:\n    """gdn_recoverssm_verify with a GDNWYHistory: prepare, one WY launch over every slot, gather."""\n    _, num_tokens, num_k_heads, head_k_dim = q.shape\n    num_v_heads, head_v_dim = v.shape[2], v.shape[3]\n    num_rows = state_indices.shape[0]\n    shape = (1, num_tokens, num_v_heads, head_v_dim)\n    if out is not None and _writable_output(out, q, shape):\n        output = out\n    else:\n        output = q.new_empty(shape)\n    if num_tokens == 0 or num_rows == 0:\n\n        return output\n    q16, out16, slot_state, slot_base = hist.scratch\n    q, k, v = (_token_rows(tensor) for tensor in (q, k, v))\n    a, b = _gate_rows(a), _gate_rows(b)\n    window = ARC3_WY_ROWS - hist.size\n    _gdn_wy_prepare_kernel[(num_rows, window, 4)](\n        q, k, v, a, b, q16, hist.k, hist.v, hist.a, hist.b, slot_state, slot_base, hist.length, ARC3_ROW_SLOT[0],\n        state_indices, query_start_loc, request_indices, q.stride(1), k.stride(1), v.stride(1), a.stride(0),\n        b.stride(0), state_indices.stride(0), H=num_k_heads, HV=num_v_heads, K=head_k_dim, V=head_v_dim,\n        ROWS=ARC3_WY_ROWS, BLOCK=triton.next_power_of_2(num_k_heads * head_k_dim),\n        BH=triton.next_power_of_2(num_v_heads), num_warps=4,\n    )\n    _arc3_wy_launch(id(hist), q16, hist.k, hist.v, hist.a, hist.b, A_log, dt_bias, state, slot_state, out16)\n    block = 2048\n    _gdn_wy_gather_kernel[(num_rows, window, triton.cdiv(num_v_heads * head_v_dim, block))](\n        out16, output, slot_state, slot_base, ARC3_ROW_SLOT[0], state_indices, query_start_loc, request_indices,\n        output.stride(1), state_indices.stride(0), HV=num_v_heads, V=head_v_dim, ROWS=ARC3_WY_ROWS, BLOCK=block,\n        num_warps=4,\n    )\n\n    return output\n\n\n@dataclass\nclass Arc3WYContext:\n    """The layers\' WY histories, their address tensors and the stacked A_log / dt_bias [layers, HV] (FP32)."""\n\n    histories: tuple\n    k_addrs: torch.Tensor\n    v_addrs: torch.Tensor\n    a_addrs: torch.Tensor\n    b_addrs: torch.Tensor\n    length_addrs: torch.Tensor\n    a_log: torch.Tensor\n    dt_bias: torch.Tensor\n\n\ndef _arc3_wy_context(layers, histories, device) -> Arc3WYContext:\n\n    return Arc3WYContext(\n        histories=histories,\n        k_addrs=collect_base_addresses([h.k for h in histories], device),\n        v_addrs=collect_base_addresses([h.v for h in histories], device),\n        a_addrs=collect_base_addresses([h.a for h in histories], device),\n        b_addrs=collect_base_addresses([h.b for h in histories], device),\n        length_addrs=collect_base_addresses([h.length for h in histories], device),\n        a_log=torch.stack([layer.A_log.detach().float().reshape(-1) for layer in layers]).contiguous(),\n        dt_bias=torch.stack([layer.dt_bias.detach().float().reshape(-1) for layer in layers]).contiguous(),\n    )\n\n\n@triton.heuristics(\n    {\n        "HAS_REQUEST_INDICES": lambda args: args["request_indices"] is not None,\n        "ALIGN_MODE": lambda args: args["block_table"] is not None,\n    }\n)\n@triton.jit(do_not_specialize=["num_rows"])\ndef _gdn_wy_commit_kernel(\n    state_reference, state_base_addrs, state_block_strides, k_reference, k_addrs, v_reference, v_addrs,\n    a_reference, a_addrs, b_reference, b_addrs, length_reference, length_addrs, a_log, dt_bias, row_slot,\n    source_blocks, query_start_loc, num_sampled, request_indices, num_computed_tokens, block_table,\n    stride_source_blocks, stride_block_table_row, block_table_width, num_rows,\n    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr,\n    HIST: tl.constexpr, ROWS: tl.constexpr, SPEC_QUERY_LEN: tl.constexpr, MAMBA_BLOCK_SIZE: tl.constexpr,\n    HAS_REQUEST_INDICES: tl.constexpr, ALIGN_MODE: tl.constexpr,\n):\n    """Replay a row\'s raw history and accepted tokens into its running state (and the boundary checkpoint) when\n    its next window would not fit or it crosses a mamba block boundary (align mode)."""\n    i_v, row, i_lh = tl.program_id(0), tl.program_id(1), tl.program_id(2)\n    layer = i_lh // HV\n    i_hv = i_lh % HV\n    i_h = i_hv // (HV // H)\n    source_block = tl.load(source_blocks + row * stride_source_blocks).to(tl.int64)\n    if source_block <= 0:\n\n        return\n    query_len = tl.load(query_start_loc + row + 1) - tl.load(query_start_loc + row)\n    batch_row = row\n    if HAS_REQUEST_INDICES:\n        batch_row = tl.load(request_indices + row).to(tl.int64)\n    commit_len = tl.load(num_sampled + batch_row).to(tl.int32)\n    commit_len = tl.minimum(tl.maximum(commit_len, 0), query_len)\n    commit_len = tl.minimum(commit_len, SPEC_QUERY_LEN)\n    if commit_len <= 0:\n\n        return\n    slot = tl.load(row_slot + batch_row).to(tl.int64)\n    length_pointer = tl.load(length_addrs + layer).to(tl.pointer_type(length_reference.dtype.element_ty))\n    n_old = tl.load(length_pointer + slot).to(tl.int32)\n    new_len = n_old + commit_len\n    do_flush = ((new_len + SPEC_QUERY_LEN) > HIST).to(tl.int32)\n    checkpoint_at = n_old * 0 - 1\n    target_block = source_block * 0\n    if ALIGN_MODE:\n        computed = tl.load(num_computed_tokens + batch_row).to(tl.int64)\n        boundary_col = computed // MAMBA_BLOCK_SIZE\n        boundary_len = ((boundary_col + 1) * MAMBA_BLOCK_SIZE - computed).to(tl.int32)\n        cross = (boundary_len <= commit_len) & (boundary_col < block_table_width)\n        do_flush = do_flush | cross.to(tl.int32)\n        checkpoint_at = tl.where(cross, n_old + boundary_len - 1, checkpoint_at)\n        target_block = tl.load(\n            block_table + batch_row * stride_block_table_row + boundary_col, mask=cross, other=0\n        ).to(tl.int64)\n    if do_flush == 0:\n\n        return\n    o_k = tl.arange(0, BK)\n    o_v = i_v * BV + tl.arange(0, BV)\n    mask_k = o_k < K\n    mask_v = o_v < V\n    mask_h = mask_v[:, None] & mask_k[None, :]\n    state_pointer = tl.load(state_base_addrs + layer).to(tl.pointer_type(state_reference.dtype.element_ty))\n    block_stride = tl.load(state_block_strides + layer)\n    head_offsets = i_hv * V * K + o_v[:, None] * K + o_k[None, :]\n    p_source = state_pointer + source_block * block_stride + head_offsets\n    p_target = state_pointer + target_block * block_stride + head_offsets\n    b_h = tl.load(p_source, mask=mask_h, other=0).to(tl.float32)\n    k_pointer = tl.load(k_addrs + layer).to(tl.pointer_type(k_reference.dtype.element_ty))\n    v_pointer = tl.load(v_addrs + layer).to(tl.pointer_type(v_reference.dtype.element_ty))\n    a_pointer = tl.load(a_addrs + layer).to(tl.pointer_type(a_reference.dtype.element_ty))\n    b_pointer = tl.load(b_addrs + layer).to(tl.pointer_type(b_reference.dtype.element_ty))\n    b_A = tl.load(a_log + layer * HV + i_hv)\n    b_dt = tl.load(dt_bias + layer * HV + i_hv)\n    for j in range(0, new_len):\n        row_j = slot * ROWS + j\n        b_k = tl.load(k_pointer + (row_j * H + i_h) * K + o_k, mask=mask_k, other=0).to(tl.float32)\n        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)\n        b_v = tl.load(v_pointer + (row_j * HV + i_hv) * V + o_v, mask=mask_v, other=0).to(tl.float32)\n        x = tl.load(a_pointer + row_j * HV + i_hv).to(tl.float32) + b_dt\n        softplus_x = tl.where(x <= 20.0, tl.log(1 + tl.exp(x)), x)\n        b_beta = tl.sigmoid(tl.load(b_pointer + row_j * HV + i_hv).to(tl.float32))\n        b_h = b_h * tl.exp(-tl.exp(b_A) * softplus_x)\n        b_u = b_beta * (b_v - tl.sum(b_h * b_k[None, :], axis=1))\n        b_h = b_h + b_u[:, None] * b_k[None, :]\n        if j == checkpoint_at:\n            if (target_block > 0) & (target_block != source_block):\n                tl.store(p_target, b_h.to(p_target.dtype.element_ty), mask=mask_h)\n    tl.store(p_source, b_h.to(p_source.dtype.element_ty), mask=mask_h)\n\n\n@triton.heuristics(\n    {\n        "HAS_REQUEST_INDICES": lambda args: args["request_indices"] is not None,\n        "ALIGN_MODE": lambda args: args["block_table"] is not None,\n    }\n)\n@triton.jit(do_not_specialize=["num_rows"])\ndef _gdn_wy_count_kernel(\n    length_reference, length_addrs, row_slot, source_blocks, query_start_loc, num_sampled, request_indices,\n    num_computed_tokens, block_table, stride_source_blocks, block_table_width, num_rows,\n    HIST: tl.constexpr, SPEC_QUERY_LEN: tl.constexpr, MAMBA_BLOCK_SIZE: tl.constexpr,\n    HAS_REQUEST_INDICES: tl.constexpr, ALIGN_MODE: tl.constexpr,\n):\n    """After the commit: each row\'s new history length (0 after a replay)."""\n    row, layer = tl.program_id(0), tl.program_id(1)\n    source_block = tl.load(source_blocks + row * stride_source_blocks).to(tl.int64)\n    if source_block <= 0:\n\n        return\n    query_len = tl.load(query_start_loc + row + 1) - tl.load(query_start_loc + row)\n    batch_row = row\n    if HAS_REQUEST_INDICES:\n        batch_row = tl.load(request_indices + row).to(tl.int64)\n    commit_len = tl.load(num_sampled + batch_row).to(tl.int32)\n    commit_len = tl.minimum(tl.maximum(commit_len, 0), query_len)\n    commit_len = tl.minimum(commit_len, SPEC_QUERY_LEN)\n    slot = tl.load(row_slot + batch_row).to(tl.int64)\n    length_pointer = tl.load(length_addrs + layer).to(tl.pointer_type(length_reference.dtype.element_ty))\n    n_old = tl.load(length_pointer + slot).to(tl.int32)\n    new_len = n_old + commit_len\n    if commit_len > 0:\n        if (new_len + SPEC_QUERY_LEN) > HIST:\n            new_len = 0\n        if ALIGN_MODE:\n            computed = tl.load(num_computed_tokens + batch_row).to(tl.int64)\n            boundary_col = computed // MAMBA_BLOCK_SIZE\n            boundary_len = ((boundary_col + 1) * MAMBA_BLOCK_SIZE - computed).to(tl.int32)\n            if (boundary_len <= commit_len) & (boundary_col < block_table_width):\n                new_len = 0\n    tl.store(length_pointer + slot, new_len)\n\n\ndef _arc3_wy_commit(\n    context, num_sampled, source_blocks, query_start_loc, request_indices,\n    num_computed_tokens, block_table, mamba_block_size,\n) -> None:\n    """Post-sampling WY commit: replay the rows that must flush, then the history lengths."""\n    wy = context.defer\n    reference = wy.histories[0]\n    reference_state = context.states[0]\n    _, num_v_heads, head_v_dim, head_k_dim = reference_state.shape\n    num_k_heads = reference.k.shape[2]\n    num_rows = source_blocks.shape[0]\n    spec_query_len = context.records[0].spec_query_len\n    if spec_query_len > ARC3_WY_ROWS - reference.size:\n        raise ValueError("gdn-wy-verify: the window does not fit after a full history")\n    block_v = min(triton.next_power_of_2(head_v_dim), COMMIT_BLOCK_V)\n    _gdn_wy_commit_kernel[(triton.cdiv(head_v_dim, block_v), num_rows, len(context.states) * num_v_heads)](\n        reference_state, context.state_base_addrs, context.state_block_strides, reference.k, wy.k_addrs,\n        reference.v, wy.v_addrs, reference.a, wy.a_addrs, reference.b, wy.b_addrs, reference.length,\n        wy.length_addrs, wy.a_log, wy.dt_bias, ARC3_ROW_SLOT[0], source_blocks, query_start_loc, num_sampled,\n        request_indices, num_computed_tokens, block_table, source_blocks.stride(0),\n        0 if block_table is None else block_table.stride(0), 0 if block_table is None else block_table.shape[1],\n        num_rows, H=num_k_heads, HV=num_v_heads, K=head_k_dim, V=head_v_dim,\n        BK=triton.next_power_of_2(head_k_dim), BV=block_v, HIST=reference.size, ROWS=ARC3_WY_ROWS,\n        SPEC_QUERY_LEN=spec_query_len, MAMBA_BLOCK_SIZE=mamba_block_size or 1,\n        num_warps=COMMIT_NUM_WARPS, num_stages=2,\n    )\n    _gdn_wy_count_kernel[(num_rows, len(context.states))](\n        reference.length, wy.length_addrs, ARC3_ROW_SLOT[0], source_blocks, query_start_loc, num_sampled,\n        request_indices, num_computed_tokens, block_table, source_blocks.stride(0),\n        0 if block_table is None else block_table.shape[1], num_rows, HIST=reference.size,\n        SPEC_QUERY_LEN=spec_query_len, MAMBA_BLOCK_SIZE=mamba_block_size or 1, num_warps=1,\n    )\n\n\n__all__ = [\n    "GDNRecoverSSMCommitContext",\n')]}, {'file': 'vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py', 'edits': [('            self.arc3_defer_hist = _arc3_gr.allocate_gdn_defer_history(\n', '            # arcagi3 runtime_patches gdn-wy-verify: VLLM_ARC3_GDN_WY=1 keeps raw tokens for the WY verify\n            self.arc3_defer_hist = (\n                _arc3_gr.allocate_gdn_wy_history if _arc3_gr.ARC3_GDN_WY else _arc3_gr.allocate_gdn_defer_history\n            )(\n')]}]},
    {'id': 'w8a16-fp8', 'default': False, 'why': "Weight-only FP8 (W8A16, as Penny Royal's online FP8 does): FP8 E4M3 weights with one FP32 scale per output row, converted to BF16 in registers, for decode-size GEMMs that are weight-read bound. Opt-in knobs: VLLM_ARC3_HC_FP8=1 (hyper-connection mix down/up), VLLM_ARC3_PROJ_FP8=1 (shared expert gate_up/down), VLLM_ARC3_LM_HEAD_FP8=1 (the subset LM head; its BF16 copy is freed). HC / projection BF16 weights stay for prefill. Not bit-identical: weights rounded to E4M3.", 'files': [{'file': 'vllm/models/qwen4_exp/nvidia/arc3_sm120_gemm.py', 'edits': [('class Arc3Sm120LinearMethod(UnquantizedLinearMethod):\n    def __init__(self, original, shape, plan):\n        self._gemm_impl = original._gemm_impl\n        self.arc3_shape = shape\n        self.arc3_plan = plan\n', 'class Arc3Sm120LinearMethod(UnquantizedLinearMethod):\n    def __init__(self, original, shape, plan):\n        self._gemm_impl = original._gemm_impl\n        self.arc3_shape = shape\n        self.arc3_plan = plan\n        self.arc3_fp8_knob = None  # arcagi3 runtime_patches w8a16-fp8: the env knob that gives this weight an FP8 copy\n\n    def process_weights_after_loading(self, layer):\n        super().process_weights_after_loading(layer)\n        # arcagi3 runtime_patches w8a16-fp8: an FP8 E4M3 copy with one FP32 scale per output row for the decode\n        # sizes; the BF16 weight stays for prefill\n        if self.arc3_fp8_knob and os.environ.get(self.arc3_fp8_knob, "0") == "1":\n            layer.arc3_w_fp8, layer.arc3_w_scale = arc3_fp8_rows(layer.weight.data)\n'), ('            return run_gemm(x, weight, _arc3_plan_for(self, x.shape[0]))\n', '            w8 = getattr(layer, "arc3_w_fp8", None)  # arcagi3 runtime_patches w8a16-fp8\n            if w8 is not None:\n                return run_gemm_fp8(x, w8, layer.arc3_w_scale, _arc3_plan_for(self, x.shape[0]))\n            return run_gemm(x, weight, _arc3_plan_for(self, x.shape[0]))\n'), ('        layer.quant_method = Arc3Sm120LinearMethod(layer.quant_method, shape, plan)\n        installed += 1\n', '        layer.quant_method = Arc3Sm120LinearMethod(layer.quant_method, shape, plan)\n        # arcagi3 runtime_patches w8a16-fp8: which weights may take an FP8 copy (the router stays BF16)\n        if name.endswith(("input_mix_weight_down_block_inject", "input_mix_weight_up")):\n            layer.quant_method.arc3_fp8_knob = "VLLM_ARC3_HC_FP8"\n        elif name.startswith("mlp.shared_expert."):\n            layer.quant_method.arc3_fp8_knob = "VLLM_ARC3_PROJ_FP8"\n        installed += 1\n'), ('def arc3_hc_mix(hc, xn):\n', '# arcagi3 runtime_patches w8a16-fp8: weight-only FP8 (W8A16) - FP8 E4M3 weights with one FP32 scale per\n# output row, converted to BF16 in registers (BF16 activations, FP32 accumulation). Halves the weight bytes of the\n# decode-size GEMMs, which are weight-read bound. Not bit-identical: the weights are rounded to E4M3.\ndef arc3_fp8_rows(weight):\n    scale = weight.float().abs().amax(dim=1).clamp(min=1e-12) / 448.0\n    # stored as uint8: masked loads fill 0x00 (+0.0 in E4M3) and the kernels bitcast to FP8\n    w8 = (weight.float() / scale[:, None]).to(torch.float8_e4m3fn)\n    return w8.view(torch.uint8).contiguous(), scale.contiguous()\n\n\n@triton.jit\ndef arc3_w8a16_gemm(\n    inputs,\n    weights,\n    scales,\n    partials,\n    ROWS,\n    COLUMNS: tl.constexpr,\n    INNER: tl.constexpr,\n    BLOCK_ROWS: tl.constexpr,\n    BLOCK_COLUMNS: tl.constexpr,\n    BLOCK_INNER: tl.constexpr,\n    SPLITS: tl.constexpr,\n    APPLY_SCALE: tl.constexpr,\n):\n    # compute_partial_gemm with FP8 weights; APPLY_SCALE scales the columns here (one split), else the reduce does\n    row_indices = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)\n    column_indices = tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)\n    split_index = tl.program_id(2)\n    inner_indices = split_index * BLOCK_INNER + tl.arange(0, BLOCK_INNER)\n    accumulator = tl.full((BLOCK_ROWS, BLOCK_COLUMNS), 0, tl.float32)\n    for chunk in range(tl.cdiv(INNER, BLOCK_INNER * SPLITS)):\n        positions = inner_indices + chunk * BLOCK_INNER * SPLITS\n        input_values = tl.load(\n            inputs + row_indices[:, None] * INNER + positions[None, :],\n            (row_indices[:, None] < ROWS) & (positions[None, :] < INNER),\n            0,\n        )\n        weight_values = tl.load(\n            weights + column_indices[None, :] * INNER + positions[:, None],\n            (column_indices[None, :] < COLUMNS) & (positions[:, None] < INNER),\n            0,\n        ).to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)\n        accumulator = tl.dot(input_values, weight_values, accumulator)\n    if APPLY_SCALE:\n        accumulator *= tl.load(scales + column_indices, column_indices < COLUMNS, 0.0)[None, :]\n    offsets = split_index * ROWS * COLUMNS + row_indices[:, None] * COLUMNS + column_indices[None, :]\n    tl.store(\n        partials + offsets,\n        accumulator,\n        (row_indices[:, None] < ROWS) & (column_indices[None, :] < COLUMNS),\n    )\n\n\n@triton.jit\ndef reduce_partial_gemm_scaled(\n    partials,\n    scales,\n    output,\n    ELEMENTS: tl.constexpr,\n    SPLITS: tl.constexpr,\n    COLUMNS: tl.constexpr,\n    BLOCK: tl.constexpr,\n):\n    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n    accumulator = tl.full((BLOCK,), 0, tl.float32)\n    for split_index in range(SPLITS):\n        accumulator += tl.load(\n            partials + split_index * ELEMENTS + offsets, offsets < ELEMENTS, 0\n        )\n    accumulator *= tl.load(scales + offsets % COLUMNS, offsets < ELEMENTS, 0.0)\n    tl.store(output + offsets, accumulator, offsets < ELEMENTS)\n\n\ndef run_gemm_fp8(inputs, weights, scales, plan):\n    rows, inner = inputs.shape\n    columns = weights.shape[0]\n    block_columns, block_inner, splits, block_rows = plan\n    output = torch.empty((rows, columns), device=inputs.device, dtype=inputs.dtype)\n    partials = (\n        output\n        if splits == 1\n        else torch.empty(\n            (splits, rows, columns), device=inputs.device, dtype=torch.float32\n        )\n    )\n    arc3_w8a16_gemm[\n        (triton.cdiv(rows, block_rows), triton.cdiv(columns, block_columns), splits)\n    ](\n        inputs, weights, scales, partials, rows, columns, inner, block_rows, block_columns, block_inner, splits,\n        splits == 1, num_warps=4,\n    )\n    if splits > 1:\n        reduce_partial_gemm_scaled[(triton.cdiv(rows * columns, 256),)](\n            partials, scales, output, rows * columns, splits, columns, 256\n        )\n    return output\n\n\ndef arc3_w8a16_mm(x, weights, scales):\n    """x [M, K] BF16 @ (scales[:, None] * weights [N, K] FP8).T -> [M, N] BF16, one split (lm-head-fp8)."""\n    x = x.contiguous()\n    rows, inner = x.shape\n    columns = weights.shape[0]\n    out = torch.empty((rows, columns), device=x.device, dtype=x.dtype)\n    block_rows = 16 if rows <= 16 else 32 if rows <= 32 else 64 if rows <= 64 else 128\n    arc3_w8a16_gemm[(triton.cdiv(rows, block_rows), triton.cdiv(columns, 64), 1)](\n        x, weights, scales, out, rows, columns, inner, block_rows, 64, 128, 1, True, num_warps=4, num_stages=3\n    )\n    return out\n\n\n@triton.jit\ndef hc_reduce_silu_scaled(\n    partials,\n    scales,\n    output,\n    lora_out,\n    ELEMENTS: tl.constexpr,\n    SPLITS: tl.constexpr,\n    COLUMNS: tl.constexpr,\n    LORA: tl.constexpr,\n    HC: tl.constexpr,\n    BLOCK: tl.constexpr,\n):\n    # hc_reduce_silu with the down weight\'s row scales\n    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n    accumulator = tl.full((BLOCK,), 0, tl.float32)\n    for split_index in range(SPLITS):\n        accumulator += tl.load(\n            partials + split_index * ELEMENTS + offsets, offsets < ELEMENTS, 0\n        )\n    row = offsets // COLUMNS\n    column = offsets % COLUMNS\n    accumulator *= tl.load(scales + column, offsets < ELEMENTS, 0.0)\n    tl.store(output + offsets, accumulator, offsets < ELEMENTS)\n    x = accumulator.to(output.dtype.element_ty).to(tl.float32) / HC\n    y = x * tl.sigmoid(x)\n    tl.store(lora_out + row * LORA + column, y, (offsets < ELEMENTS) & (column < LORA))\n\n\n@triton.jit\ndef hc_up_gate_mix_fp8(\n    lora,\n    weights,\n    scales,\n    xn,\n    out,\n    ROWS: tl.constexpr,\n    INNER: tl.constexpr,\n    HC_DIM: tl.constexpr,\n    HC: tl.constexpr,\n    BLOCK_ROWS: tl.constexpr,\n    BLOCK_COLUMNS: tl.constexpr,\n    BLOCK_INNER: tl.constexpr,\n    OUT_DTYPE: tl.constexpr,\n):\n    # hc_up_gate_mix with FP8 weights and their row scales\n    tl.static_assert(HC == 4)\n    row_indices = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)\n    inner_columns = tl.program_id(1) * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)\n    row_mask = row_indices < ROWS\n    column_mask = inner_columns < HC_DIM\n    a0 = tl.full((BLOCK_ROWS, BLOCK_COLUMNS), 0, tl.float32)\n    a1 = tl.full((BLOCK_ROWS, BLOCK_COLUMNS), 0, tl.float32)\n    a2 = tl.full((BLOCK_ROWS, BLOCK_COLUMNS), 0, tl.float32)\n    a3 = tl.full((BLOCK_ROWS, BLOCK_COLUMNS), 0, tl.float32)\n    for chunk in range(tl.cdiv(INNER, BLOCK_INNER)):\n        positions = chunk * BLOCK_INNER + tl.arange(0, BLOCK_INNER)\n        input_values = tl.load(\n            lora + row_indices[:, None] * INNER + positions[None, :],\n            row_mask[:, None] & (positions[None, :] < INNER),\n            0,\n        )\n        weight_mask = column_mask[None, :] & (positions[:, None] < INNER)\n        w0 = tl.load(weights + (0 * HC_DIM + inner_columns)[None, :] * INNER + positions[:, None], weight_mask, 0)\n        w1 = tl.load(weights + (1 * HC_DIM + inner_columns)[None, :] * INNER + positions[:, None], weight_mask, 0)\n        w2 = tl.load(weights + (2 * HC_DIM + inner_columns)[None, :] * INNER + positions[:, None], weight_mask, 0)\n        w3 = tl.load(weights + (3 * HC_DIM + inner_columns)[None, :] * INNER + positions[:, None], weight_mask, 0)\n        a0 = tl.dot(input_values, w0.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16), a0)\n        a1 = tl.dot(input_values, w1.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16), a1)\n        a2 = tl.dot(input_values, w2.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16), a2)\n        a3 = tl.dot(input_values, w3.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16), a3)\n    a0 *= tl.load(scales + 0 * HC_DIM + inner_columns, column_mask, 0.0)[None, :]\n    a1 *= tl.load(scales + 1 * HC_DIM + inner_columns, column_mask, 0.0)[None, :]\n    a2 *= tl.load(scales + 2 * HC_DIM + inner_columns, column_mask, 0.0)[None, :]\n    a3 *= tl.load(scales + 3 * HC_DIM + inner_columns, column_mask, 0.0)[None, :]\n    x_mask = row_mask[:, None] & column_mask[None, :]\n    x_base = xn + row_indices[:, None] * (HC * HC_DIM) + inner_columns[None, :]\n    mix = tl.zeros((BLOCK_ROWS, BLOCK_COLUMNS), tl.float32)\n    mix += tl.sigmoid(a0.to(OUT_DTYPE).to(tl.float32)) * tl.load(x_base + 0 * HC_DIM, x_mask, 0.0).to(tl.float32)\n    mix += tl.sigmoid(a1.to(OUT_DTYPE).to(tl.float32)) * tl.load(x_base + 1 * HC_DIM, x_mask, 0.0).to(tl.float32)\n    mix += tl.sigmoid(a2.to(OUT_DTYPE).to(tl.float32)) * tl.load(x_base + 2 * HC_DIM, x_mask, 0.0).to(tl.float32)\n    mix += tl.sigmoid(a3.to(OUT_DTYPE).to(tl.float32)) * tl.load(x_base + 3 * HC_DIM, x_mask, 0.0).to(tl.float32)\n    mix /= HC\n    tl.store(out + row_indices[:, None] * HC_DIM + inner_columns[None, :], mix, x_mask)\n\n\ndef arc3_hc_mix(hc, xn):\n'), ('    partials = torch.empty(\n        (splits, rows, columns), device=xn.device, dtype=torch.float32\n    )\n    compute_partial_gemm[\n        (triton.cdiv(rows, block_rows), triton.cdiv(columns, block_columns), splits)\n    ](\n        xn,\n        down_weight,\n        partials,\n', '    partials = torch.empty(\n        (splits, rows, columns), device=xn.device, dtype=torch.float32\n    )\n    # arcagi3 runtime_patches w8a16-fp8: the FP8 copies when VLLM_ARC3_HC_FP8 made them\n    fp8 = getattr(down, "arc3_w_fp8", None) is not None and getattr(up, "arc3_w_fp8", None) is not None\n    if fp8:\n        arc3_w8a16_gemm[\n            (triton.cdiv(rows, block_rows), triton.cdiv(columns, block_columns), splits)\n        ](\n            xn, down.arc3_w_fp8, down.arc3_w_scale, partials, rows, columns, inner, block_rows, block_columns,\n            block_inner, splits, False, num_warps=4, num_stages=4 if rows > 64 else 3,\n        )\n    else:\n      compute_partial_gemm[\n        (triton.cdiv(rows, block_rows), triton.cdiv(columns, block_columns), splits)\n      ](\n        xn,\n        down_weight,\n        partials,\n'), ('    hc_reduce_silu[(triton.cdiv(rows * columns, 256),)](\n        partials, down_out, lora, rows * columns, splits, columns, lora_rank, hc_count, 256\n    )\n', '    if fp8:  # arcagi3 runtime_patches w8a16-fp8\n        hc_reduce_silu_scaled[(triton.cdiv(rows * columns, 256),)](\n            partials, down.arc3_w_scale, down_out, lora, rows * columns, splits, columns, lora_rank, hc_count, 256\n        )\n    else:\n        hc_reduce_silu[(triton.cdiv(rows * columns, 256),)](\n            partials, down_out, lora, rows * columns, splits, columns, lora_rank, hc_count, 256\n        )\n'), ('    hc_up_gate_mix[(triton.cdiv(rows, 64), triton.cdiv(hc_dim, up_columns))](\n        lora,\n        up_weight,\n        xn,\n', '    # arcagi3 runtime_patches w8a16-fp8: the FP8 up weight and its row scales\n    up_kernel, up_args = (\n        (hc_up_gate_mix_fp8, (lora, up.arc3_w_fp8, up.arc3_w_scale)) if fp8 else (hc_up_gate_mix, (lora, up_weight))\n    )\n    up_kernel[(triton.cdiv(rows, 64), triton.cdiv(hc_dim, up_columns))](\n        *up_args,\n        xn,\n')]}, {'file': 'vllm/models/qwen4_exp/nvidia/model.py', 'edits': [('        self.weight = weight.index_select(0, self.ids)\n        self.quant_method = self\n', '        self.weight = weight.index_select(0, self.ids)\n        # arcagi3 runtime_patches w8a16-fp8: VLLM_ARC3_LM_HEAD_FP8=1 keeps the rows as FP8 E4M3 with one\n        # FP32 scale per row and frees the BF16 copy; the logits GEMM runs W8A8 (per-token FP8 activations, cutlass):\n        # at ~100 rows it is MMA-bound, so FP8 tensor cores (392 -> 276 us) beat weight-only FP8 (no gain)\n        self.fp8 = None\n        if os.environ.get("VLLM_ARC3_LM_HEAD_FP8", "0") == "1":\n            from .arc3_sm120_gemm import arc3_fp8_rows\n\n            w8, scale = arc3_fp8_rows(self.weight)\n            self.fp8 = (w8.view(torch.float8_e4m3fn), scale.reshape(-1, 1).contiguous())\n            self.weight = None\n        self.quant_method = self\n'), ('        x = x.reshape(-1, shape[-1])\n        sub = torch.mm(x, self.weight.t())\n', '        x = x.reshape(-1, shape[-1])\n        if self.fp8 is not None:  # arcagi3 runtime_patches w8a16-fp8\n            from vllm import _custom_ops as _arc3_ops\n\n            w8, w_scale = self.fp8\n            xq, x_scale = _arc3_ops.scaled_fp8_quant(x.contiguous(), use_per_token_if_dynamic=True)\n            sub = _arc3_ops.cutlass_scaled_mm(xq, w8.t(), scale_a=x_scale, scale_b=w_scale, out_dtype=x.dtype)\n        else:\n            sub = torch.mm(x, self.weight.t())\n')]}]},
    {'id': 'dev-qsa-idx-dump', 'default': False, 'why': "Dev only: ARC3_QSA_IDX_DUMP=DIR (eager server) saves the INT QSA attention's selected indices of the first decode calls, to measure the verify rows' selection overlap.", 'file': 'vllm/models/qwen4_exp/nvidia/ops/qsa.py', 'edits': [('    if os.environ.get("ARC3_INTKV_CFG"):  # (tuning) block_n,warps,splits,stages,compact\n        block_n, warps, num_splits, stages, compact = map(int, os.environ["ARC3_INTKV_CFG"].split(","))\n', '    # arcagi3 runtime_patches dev-qsa-idx-dump\n    if os.environ.get("ARC3_QSA_IDX_DUMP") and not use_prefill_config and rows >= 64:\n        _n = globals().setdefault("_ARC3_QSA_DUMPS", [0])\n        if _n[0] < int(os.environ.get("ARC3_QSA_IDX_DUMP_N", "26")):\n            os.makedirs(os.environ["ARC3_QSA_IDX_DUMP"], exist_ok=True)\n            torch.save(\n                {"indices": logical_indices.cpu(), "token_to_req": token_to_req.cpu(), "rows": rows},\n                os.path.join(os.environ["ARC3_QSA_IDX_DUMP"], f"qsa_idx_{_n[0]:03d}.pt"),\n            )\n            _n[0] += 1\n    if os.environ.get("ARC3_INTKV_CFG"):  # (tuning) block_n,warps,splits,stages,compact\n        block_n, warps, num_splits, stages, compact = map(int, os.environ["ARC3_INTKV_CFG"].split(","))\n')]},
    {'id': 'route-core', 'default': False, 'why': "Batch-aware expert routing for decode-size batches: the MoE is weight-read bound, so its cost follows the distinct experts a step loads (~243 per layer at 84-100 rows, top-10 of 480). VLLM_ARC3_ROUTE_CORE=c keeps each token's top c experts and a lower pick only if a token of the batch has it in its top c; a dropped pick goes to the token's top-1 expert with weight 0 and the kept weights are renormalized (router dumps: c=6 reads 25% fewer experts, dropping 5.8% of the routing weight). VLLM_ARC3_ROUTE_CORE_ONLY_E=N limits it to routers over N experts (512: the MTP draft layer, output-neutral). Prefill routing unchanged. Changes outputs. VLLM_ARC3_ROUTE_SINGLE=tau (with VLLM_ARC3_ROUTE_SINGLE_PROTECT=m, default 1; alone or with the core rule): singleton pruning - a pick below the token's top m weighing < tau whose expert no other pick of the batch loads is dropped the same way (router dumps: tau 0.12, m 3: -24.8% experts / 4.3% weight; + core 6, m 4: -30.4% / 6.85%). VLLM_ARC3_ROUTE_SUBST=1 (with ROUTE_SINGLE): a dropped singleton pick is substituted instead - the token's best-scored expert among those >= 2 picks of the batch load (loaded anyway) and the token does not use; weights = softmax over the final picks' logits (the eval of the drop rule: -9 points).", 'file': 'vllm/model_executor/layers/fused_moe/router/fused_topk_router.py', 'edits': [('        HAS_PAD: tl.constexpr, EP: tl.constexpr,\n    ):\n        row = tl.program_id(0)\n', '        HAS_PAD: tl.constexpr, EP: tl.constexpr, core_ptr, S, C: tl.constexpr, SINGLE: tl.constexpr = False,\n    ):\n        row = tl.program_id(0)\n'), ('        tl.store(ids_ptr + row * K + kk, idxs, mask=kk < K)\n        tl.store(tei_ptr + row * K + kk, kk * rows + row, mask=kk < K)\n\n    return kernel\n', '        tl.store(ids_ptr + row * K + kk, idxs, mask=kk < K)\n        tl.store(tei_ptr + row * K + kk, kk * rows + row, mask=kk < K)\n        if C > 0:\n            # arcagi3 runtime_patches route-core: this token\'s top C experts are loaded by the batch (by its group of\n            # rows row % S when a prefill call emulates decode batches)\n            tl.store(core_ptr + (row % S) * EP + tl.maximum(idxs, 0), 1, mask=(kk < C) & (idxs >= 0))\n        if SINGLE:\n            # arcagi3 runtime_patches route-core singleton pruning: how many picks of the batch (group) load each expert\n            tl.atomic_add(core_ptr + (S + row % S) * EP + tl.maximum(idxs, 0), 1, mask=(kk < K) & (idxs >= 0))\n\n    return kernel\n\n\n_ARC3_ROUTE_CORE_KERNEL = None\n_ARC3_ROUTE_CORE = None\n\n\ndef _arc3_route_cfg() -> tuple:\n    """arcagi3 runtime_patches route-core: (core, only_e, tau, prefill group, singleton tau, singleton protect, substitute),\n    read once."""\n    global _ARC3_ROUTE_CORE\n    if _ARC3_ROUTE_CORE is None:\n        import os\n\n        _ARC3_ROUTE_CORE = (\n            int(os.environ.get("VLLM_ARC3_ROUTE_CORE", "0") or 0),\n            int(os.environ.get("VLLM_ARC3_ROUTE_CORE_ONLY_E", "0") or 0),\n            float(os.environ.get("VLLM_ARC3_ROUTE_CORE_TAU", "0") or 0),\n            int(os.environ.get("VLLM_ARC3_ROUTE_CORE_PREFILL_GROUP", "0") or 0),\n            float(os.environ.get("VLLM_ARC3_ROUTE_SINGLE", "0") or 0),\n            int(os.environ.get("VLLM_ARC3_ROUTE_SINGLE_PROTECT", "1") or 1),\n            int(os.environ.get("VLLM_ARC3_ROUTE_SUBST", "0") or 0),\n        )\n\n    return _ARC3_ROUTE_CORE\n\n\ndef _arc3_route_core(num_experts: int, top_k: int) -> int:\n    """arcagi3 runtime_patches route-core: the core size c for this router (0 = off)."""\n    core, only_e = _arc3_route_cfg()[:2]\n    if core <= 0 or core >= top_k or (only_e and num_experts != only_e):\n\n        return 0\n\n    return core\n\n\ndef _arc3_route_single(num_experts: int, top_k: int) -> float:\n    """arcagi3 runtime_patches route-core: the singleton-pruning weight threshold for this router (0 = off)."""\n    cfg = _arc3_route_cfg()\n    if cfg[4] <= 0 or cfg[5] >= top_k or (cfg[1] and num_experts != cfg[1]):\n\n        return 0.0\n\n    return cfg[4]\n\n\ndef _arc3_route_core_prefill(num_experts: int, top_k: int) -> int:\n    """arcagi3 runtime_patches route-core (quality probes): VLLM_ARC3_ROUTE_CORE_PREFILL_GROUP=G applies the policy to\n    prefill-size router calls too, per strided group of ~G rows (row % S), as a decode batch mixes requests."""\n    if not (_arc3_route_core(num_experts, top_k) or _arc3_route_single(num_experts, top_k)):\n\n        return 0\n\n    return _arc3_route_cfg()[3]\n\n\ndef _arc3_route_core_kernel():\n    from vllm.triton_utils import tl, triton\n\n    @triton.jit\n    def kernel(\n        w_ptr, ids_ptr, core_ptr, S, K: tl.constexpr, KP: tl.constexpr, C: tl.constexpr, RENORM: tl.constexpr,\n        TAU: tl.constexpr, EP: tl.constexpr, g_ptr, g_stride, E, STAU: tl.constexpr = 0.0,\n        PROTECT: tl.constexpr = 1, SUBST: tl.constexpr = False,\n    ):\n        # arcagi3 runtime_patches route-core: keep the top C, the picks the batch loads anyway and (TAU > 0) the picks\n        # weighing >= TAU; (STAU > 0) drop a pick below the top PROTECT weighing < STAU whose expert no other pick\n        # of the batch loads; a dropped pick goes to the token\'s top-1 expert with weight 0; the kept weights\n        # renormalized. (SUBST) a dropped pick instead takes the token\'s best-scored expert among those >= 2 picks\n        # of the batch load (never a singleton, so loaded anyway) that the token does not use, and the weights\n        # become the softmax over the final picks\' router logits (= the router\'s renormalized top-k weights)\n        row = tl.program_id(0)\n        kk = tl.arange(0, KP)\n        m = kk < K\n        ids = tl.load(ids_ptr + row * K + kk, mask=m, other=-1)\n        w = tl.load(w_ptr + row * K + kk, mask=m, other=0.0)\n        keep = kk >= 0\n        if C > 0:\n            in_core = tl.load(core_ptr + (row % S) * EP + tl.maximum(ids, 0), mask=m & (ids >= 0), other=0) != 0\n            keep = (kk < C) | in_core | (ids < 0)\n            if TAU > 0:\n                keep = keep | (w >= TAU)\n        if STAU > 0:\n            picks = tl.load(core_ptr + (S + row % S) * EP + tl.maximum(ids, 0), mask=m & (ids >= 0), other=2)\n            keep = keep & ~((picks == 1) & (w < STAU) & (kk >= PROTECT) & (ids >= 0))\n        top1 = tl.sum(tl.where(kk == 0, ids, 0), 0)\n        if SUBST:\n            ee = tl.arange(0, EP)\n            me = ee < E\n            cnt = tl.load(core_ptr + (S + row % S) * EP + ee, mask=me, other=0)\n            lg = tl.load(g_ptr + row * g_stride + ee, mask=me, other=-float("inf")).to(tl.float32)\n            mine = tl.where(keep & m & (ids >= 0), ids, -1)\n            used = tl.sum((ee[:, None] == mine[None, :]).to(tl.int32), 1) > 0\n            cand = me & (cnt >= 2) & ~used\n            for j in tl.static_range(KP):\n                dj = tl.sum(tl.where((kk == j) & ~keep & m & (ids >= 0), 1, 0), 0) > 0\n                score = tl.where(cand, lg, -float("inf"))\n                best = tl.max(score, 0)\n                pick = tl.min(tl.where(cand & (score == best), ee, EP), 0)\n                upd = dj & (pick < EP)\n                ids = tl.where((kk == j) & upd, pick, ids)\n                keep = keep | ((kk == j) & upd)\n                cand = cand & ~((ee == pick) & upd)\n            lk = tl.load(g_ptr + row * g_stride + tl.maximum(ids, 0), mask=keep & m & (ids >= 0),\n                         other=-float("inf")).to(tl.float32)\n            ex = tl.exp(lk - tl.max(lk, 0))\n            w = ex / tl.maximum(tl.sum(ex, 0), 1e-20)\n        else:\n            w = tl.where(keep & m, w, 0.0)\n            if RENORM:\n                w = w / tl.maximum(tl.sum(w, 0), 1e-20)\n        tl.store(ids_ptr + row * K + kk, tl.where(keep, ids, top1), mask=m)\n        tl.store(w_ptr + row * K + kk, w, mask=m)\n\n    return kernel\n'), ('        rows = gating_output.shape[0]\n        _ARC3_ROUTER_KERNEL[(rows,)](\n            gating_output, topk_weights, topk_indices, token_expert_indices,\n            arc3_padding if arc3_padding is not None else gating_output,\n            gating_output.stride(0), rows,\n            E=gating_output.shape[1], K=topk_indices.shape[1], KP=16, RENORM=bool(renormalize),\n            HAS_PAD=arc3_padding is not None, EP=1 << (gating_output.shape[1] - 1).bit_length(),\n', '        rows = gating_output.shape[0]\n        arc3_core = _arc3_route_core(gating_output.shape[1], topk_indices.shape[1])  # route-core\n        arc3_single = _arc3_route_single(gating_output.shape[1], topk_indices.shape[1])\n        arc3_ep = 1 << (gating_output.shape[1] - 1).bit_length()\n        arc3_groups = 1\n        if (arc3_core or arc3_single) and rows > 128:\n            arc3_group = _arc3_route_core_prefill(gating_output.shape[1], topk_indices.shape[1])\n            arc3_groups = max(1, (rows + arc3_group - 1) // arc3_group)\n        arc3_core_bits = (  # [core bits | singleton pick counts] per group\n            torch.zeros(2 * arc3_groups * arc3_ep, dtype=torch.int32, device=gating_output.device)\n            if arc3_core or arc3_single\n            else topk_indices\n        )\n        _ARC3_ROUTER_KERNEL[(rows,)](\n            gating_output, topk_weights, topk_indices, token_expert_indices,\n            arc3_padding if arc3_padding is not None else gating_output,\n            gating_output.stride(0), rows,\n            E=gating_output.shape[1], K=topk_indices.shape[1], KP=16, RENORM=bool(renormalize),\n            HAS_PAD=arc3_padding is not None, EP=1 << (gating_output.shape[1] - 1).bit_length(),\n            core_ptr=arc3_core_bits, S=arc3_groups, C=arc3_core, SINGLE=arc3_single > 0,\n'), ('            num_warps=1,  # arcagi3 runtime_patches decode-retune: in-warp reductions (3.69 -> 2.87 us at 88 rows)\n        )\n        return topk_weights, topk_indices\n', '            num_warps=1,  # arcagi3 runtime_patches decode-retune: in-warp reductions (3.69 -> 2.87 us at 88 rows)\n        )\n        if arc3_core or arc3_single:\n            global _ARC3_ROUTE_CORE_KERNEL\n            if _ARC3_ROUTE_CORE_KERNEL is None:\n                _ARC3_ROUTE_CORE_KERNEL = _arc3_route_core_kernel()\n            _ARC3_ROUTE_CORE_KERNEL[(rows,)](\n                topk_weights, topk_indices, arc3_core_bits, arc3_groups, K=topk_indices.shape[1], KP=16, C=arc3_core,\n                RENORM=bool(renormalize), TAU=_ARC3_ROUTE_CORE[2], EP=arc3_ep, STAU=arc3_single,\n                PROTECT=_ARC3_ROUTE_CORE[5], g_ptr=gating_output, g_stride=gating_output.stride(0),\n                E=gating_output.shape[1], SUBST=bool(_ARC3_ROUTE_CORE[6] and arc3_single > 0 and renormalize),\n                num_warps=1,\n            )\n        return topk_weights, topk_indices\n'), ('        and 0 < gating_output.shape[0] <= 128\n', '        and (\n            0 < gating_output.shape[0] <= 128\n            # arcagi3 runtime_patches route-core: prefill-size calls only for quality probes (VLLM_ARC3_ROUTE_CORE_PREFILL_GROUP)\n            or _arc3_route_core_prefill(gating_output.shape[1], topk_indices.shape[1]) > 0\n        )\n')]},
    {'id': 'dev-router-dump', 'default': False, 'why': 'Dev only: ARC3_ROUTER_DUMP=DIR (eager server) saves the router logits of the first decode-batch calls, to simulate expert-selection policies offline.', 'file': 'vllm/model_executor/layers/fused_moe/router/fused_topk_router.py', 'edits': [('    # arcagi3 runtime_patches router-topk-triton: 512 experts, decode rows\n    arc3_padding = _get_padding_mask(topk_indices.shape[0])\n', '    # arcagi3 runtime_patches dev-router-dump\n    import os as _os\n\n    _lo, _hi = map(int, _os.environ.get("ARC3_ROUTER_DUMP_ROWS", "64,128").split(","))\n    _gate = _os.environ.get("ARC3_ROUTER_DUMP_GATE")  # dump only while this file exists (skips startup runs)\n    if (\n        _os.environ.get("ARC3_ROUTER_DUMP") and _lo <= gating_output.shape[0] <= _hi\n        and (not _gate or _os.path.exists(_gate))\n    ):\n        _n = globals().setdefault("_ARC3_ROUTER_DUMPS", [0])\n        if _n[0] < int(_os.environ.get("ARC3_ROUTER_DUMP_N", "240")):\n            _os.makedirs(_os.environ["ARC3_ROUTER_DUMP"], exist_ok=True)\n            torch.save(\n                {"logits": gating_output.float().cpu(), "k": topk_indices.shape[1], "renorm": bool(renormalize)},\n                _os.path.join(_os.environ["ARC3_ROUTER_DUMP"], f"router_{_n[0]:04d}.pt"),\n            )\n            _n[0] += 1\n    # arcagi3 runtime_patches router-topk-triton: 512 experts, decode rows\n    arc3_padding = _get_padding_mask(topk_indices.shape[0])\n')]},
    {'id': 'decode-ckpt', 'default': False, 'requires': ['gdn-deferred-commit'], 'why': "Multi-turn prefix reuse of the reply (VLLM_ARC3_DECODE_CKPT=128, the prefix-match unit): align-mode Mamba caching leaves states only at the prompt tail, so every turn re-prefilled the previous reply (~1250 tokens per game turn). Each running request gets a decode-checkpoint state block per mamba group; when a decode step crosses a unit boundary the deferred RecoverSSM commit flushes the row and stores the recurrent state there (bit-exact, the stock checkpoint arithmetic) and the align postprocess copies the conv windows; a request that finishes (stop / length) registers the block under its last decode boundary's prefix hash and the attention tails there as extra keys, with the lookahead token so MTP hits keep that unit.", 'files': [{'file': 'vllm/v1/core/block_pool.py', 'edits': [('        self.cached_block_hashes_by_block: dict[int, set[BlockHashWithGroupId]] = {}\n', '        self.cached_block_hashes_by_block: dict[int, set[BlockHashWithGroupId]] = {}\n        # arcagi3 runtime_patches decode-ckpt: block id -> {prefix length: the token after it} of the decode-end\n        # tails registered on the block (an EAGLE/MTP hit there may keep its last unit)\n        self.arc3_lookahead: dict[int, dict[int, int]] = {}\n        # the mamba blocks registered as decode-end tails, and the cached blocks a free puts at the front of the\n        # free queue (superseded: a decode-end tail the next turn copied, a released prompt tail)\n        self.arc3_decode_tails: set[int] = set()\n        self.arc3_evict_first: set[int] = set()\n        # decode-checkpoint block id -> the [(block, cache key)] prompt-tail states it supersedes once a next turn\n        # resumed from it\n        self.arc3_superseded: dict[int, list] = {}\n'), ('        block_hashes: list[BlockHashWithGroupId] = []\n        if block.block_hash is not None:\n            block_hashes.append(block.block_hash)\n        block_hashes.extend(self.cached_block_hashes_by_block.pop(block.block_id, ()))\n', '        getattr(self, "arc3_lookahead", {}).pop(block.block_id, None)  # arcagi3 decode-ckpt\n        getattr(self, "arc3_decode_tails", set()).discard(block.block_id)\n        getattr(self, "arc3_evict_first", set()).discard(block.block_id)\n        getattr(self, "arc3_superseded", {}).pop(block.block_id, None)\n        block_hashes: list[BlockHashWithGroupId] = []\n        if block.block_hash is not None:\n            block_hashes.append(block.block_hash)\n        block_hashes.extend(self.cached_block_hashes_by_block.pop(block.block_id, ()))\n'), ('        self.cached_block_hashes_by_block.clear()\n', '        self.cached_block_hashes_by_block.clear()\n        getattr(self, "arc3_lookahead", {}).clear()  # arcagi3 decode-ckpt\n        getattr(self, "arc3_decode_tails", set()).clear()\n        getattr(self, "arc3_evict_first", set()).clear()\n        getattr(self, "arc3_superseded", {}).clear()\n'), ('            if block.ref_cnt == 0 and not block.is_null:\n                if block.block_hash is None or not self.enable_caching:\n', '            if block.ref_cnt == 0 and not block.is_null:\n                if (\n                    block.block_hash is None\n                    or not self.enable_caching\n                    # arcagi3 runtime_patches decode-ckpt: superseded states stay cached but are reused first\n                    or block.block_id in self.arc3_evict_first\n                ):\n')]}, {'file': 'vllm/v1/core/single_type_kv_cache_manager.py', 'edits': [('logger = init_logger(__name__)\n', 'logger = init_logger(__name__)\n\n# arcagi3 runtime_patches decode-ckpt: VLLM_ARC3_DECODE_CKPT = the prefix-match unit (e.g. 128; 0 = off). A finished\n# request\'s reply stays reachable from the prefix cache up to the last unit boundary its decode crossed: the GDN\n# RecoverSSM commit and the align postprocess write the states there into a per-request block (MambaManager), the\n# attention groups register their tail at the same boundary next to the prompt-tail entry (FullAttentionManager).\nimport os as _arc3_os\n\nARC3_DECODE_CKPT = int(_arc3_os.environ.get("VLLM_ARC3_DECODE_CKPT", "0") or 0)\n# release a running request\'s retained prompt-tail state once its decode checkpoint supersedes it (KV memory)\nARC3_DECODE_CKPT_RELEASE_TAIL = _arc3_os.environ.get("VLLM_ARC3_DECODE_CKPT_RELEASE_TAIL", "1") == "1"\n# superseded states (a released prompt tail, a decode-end tail the next turn copied) are evicted before other cached\n# blocks (the contexts of games between turns)\nARC3_DECODE_CKPT_EVICT_FIRST = _arc3_os.environ.get("VLLM_ARC3_DECODE_CKPT_EVICT_FIRST", "1") == "1"\n# a decode-end tail a next turn copied is superseded only once that turn holds a newer resume point (its prompt-tail\n# states past it, or its own decode-end tail); 0 = at the copy, which loses the game\'s only resume point when the new\n# message stays in the same prefix-match unit and the reply crosses no unit boundary\nARC3_DECODE_CKPT_SETTLE = _arc3_os.environ.get("VLLM_ARC3_DECODE_CKPT_SETTLE", "1") == "1"\n# tokens past the reply end the worker may still fold (drafts after the stop token, an in-flight step)\nARC3_DECODE_CKPT_MARGIN = int(_arc3_os.environ.get("VLLM_ARC3_DECODE_CKPT_MARGIN", "8") or 8)\nARC3_LOOKUP_REQUEST: list = [None]  # the request whose prefix-cache hit is being looked up (KVCacheManager)\n\n\ndef _arc3_lookahead_verified(\n    block_pool: BlockPool,\n    blocks: list[KVCacheBlock],\n    hit_length: int,\n    block_size: int,\n    max_length: int,\n    alignment_tokens: int,\n) -> bool:\n    """Whether an EAGLE/MTP hit may keep its last unit: it ends on a decode-end tail registered with the token that\n    followed it there, and the looked-up request has the same token at that position, so the draft KV of the last\n    hit position (computed from that token) is valid. Only within the coordinator\'s candidate length."""\n    request = ARC3_LOOKUP_REQUEST[0]\n    if request is None or hit_length + alignment_tokens > max_length:\n        return False\n    idx = (hit_length - 1) // block_size\n    if idx >= len(blocks):\n        return False\n    token = getattr(block_pool, "arc3_lookahead", {}).get(blocks[idx].block_id, {}).get(hit_length)\n    tokens = request.all_token_ids\n    return token is not None and hit_length < len(tokens) and tokens[hit_length] == token\n'), ('        self._pending_cow_copies.append((source_block, cow_block))\n        cow_block.ref_cnt += 1\n', '        self._pending_cow_copies.append((source_block, cow_block))\n        cow_block.ref_cnt += 1\n        # arcagi3 runtime_patches decode-ckpt: a decode-end tail (mamba state, attention tail) the next turn copies\n        # is superseded, and so are the prompt-tail states of the turn that left it. VLLM_ARC3_DECODE_CKPT_SETTLE=1:\n        # only once that turn holds a newer resume point (KVCacheManager._arc3_settle_consumed); until then it stays\n        # the game\'s resume point\n        if (\n            ARC3_DECODE_CKPT\n            and ARC3_DECODE_CKPT_EVICT_FIRST\n            and (\n                source_block.block_id in self.block_pool.arc3_decode_tails\n                or source_block.block_id in self.block_pool.arc3_lookahead\n            )\n        ):\n            pool = self.block_pool\n            if ARC3_DECODE_CKPT_SETTLE:\n                self.__dict__.setdefault("_arc3_consumed", {}).setdefault(request_id, []).append(\n                    (source_block, source_block.block_hash, source_block.block_hash_num_tokens)\n                )\n            else:  # superseded at the copy (freed to the front once it ran)\n                pool.arc3_evict_first.add(source_block.block_id)\n                for block, block_hash in pool.arc3_superseded.pop(source_block.block_id, ()):\n                    if block.is_null or block.block_hash != block_hash:\n                        continue  # evicted or reused meanwhile\n                    if block.ref_cnt == 0:\n                        pool.free_block_queue.remove(block)\n                        pool.free_block_queue.prepend_n([block])\n                    else:\n                        pool.arc3_evict_first.add(block.block_id)\n'), ('        # block.\n        if drop_eagle_block and hit_length > 0:\n            hit_length -= min(alignment_tokens, block_size)\n', '        # block.\n        if drop_eagle_block and hit_length > 0 and not (\n            # arcagi3 runtime_patches decode-ckpt: a verified decode-end tail keeps its last unit\n            ARC3_DECODE_CKPT\n            and _arc3_lookahead_verified(\n                block_pool,\n                computed_blocks[0],\n                hit_length,\n                block_size,\n                max_length,\n                alignment_tokens,\n            )\n        ):\n            hit_length -= min(alignment_tokens, block_size)\n'), ('    def get_num_common_prefix_blocks(self, running_request_id: str) -> int:\n        blocks = self.req_to_blocks[running_request_id]\n        num_common_blocks = 0\n', '    def arc3_register_decode_tail(self, request: Request, num_tokens: int, token: int) -> None:\n        """arcagi3 runtime_patches decode-ckpt: make the finished request\'s KV reachable up to ``num_tokens`` (a hash\n        boundary at or before its last computed position) next to its prompt-tail entry, and record the token that\n        followed it for the EAGLE/MTP hit check."""\n        if not self.kv_cache_spec.prefix_cacheable or isinstance(self, CircularBufferManager):\n            return\n        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id\n\n        hash_block_size = self.block_pool.hash_block_size\n        blocks = self.req_to_blocks.get(request.request_id) or []\n        if num_tokens % self.block_size:\n            idx = num_tokens // self.block_size\n            if idx >= len(blocks) or blocks[idx].is_null:\n                return\n            block = blocks[idx]\n            block_hash = request.block_hashes[num_tokens // hash_block_size - 1]\n            # an extra key: the block keeps its prompt-tail entry (cache_partial_block drops shorter ones)\n            self.block_pool._insert_block_hash(\n                make_block_hash_with_group_id(block_hash, self.kv_cache_group_id),\n                block,\n                num_tokens=num_tokens,\n            )\n        else:\n            idx = num_tokens // self.block_size - 1\n            if idx >= len(blocks) or blocks[idx].is_null or blocks[idx].block_hash is None:\n                return\n            block = blocks[idx]\n        self.block_pool.arc3_lookahead.setdefault(block.block_id, {})[num_tokens] = token\n\n    def get_num_common_prefix_blocks(self, running_request_id: str) -> int:\n        blocks = self.req_to_blocks[running_request_id]\n        num_common_blocks = 0\n'), ('            self._producer_partial_tail_reqs: dict[str, tuple[KVCacheBlock, int]] = {}\n', "            self._producer_partial_tail_reqs: dict[str, tuple[KVCacheBlock, int]] = {}\n            # arcagi3 runtime_patches decode-ckpt: per request one state block the GDN RecoverSSM commit writes\n            # at each prefix-match-unit boundary its decode crosses (registered when the request finishes), the\n            # block ids not yet sent to the worker, and the token count from which its decode fills the block\n            self._arc3_dcb: dict[str, KVCacheBlock] = {}\n            self._arc3_dcb_unsent: dict[str, int] = {}\n            self._arc3_dcb_start: dict[str, int] = {}\n            # the request's released prompt-tail blocks and their cache keys (demoted once its decode tail\n            # registers)\n            self._arc3_released: dict[str, list] = {}\n"), ('            num_evictable_computed_blocks = self._get_num_evictable_blocks(\n                new_computed_blocks\n            )\n            return num_new_blocks + num_evictable_computed_blocks\n', "            num_evictable_computed_blocks = self._get_num_evictable_blocks(\n                new_computed_blocks\n            )\n            # arcagi3 runtime_patches decode-ckpt: the request's decode-checkpoint block\n            num_dcb = int(\n                bool(ARC3_DECODE_CKPT)\n                and self.enable_caching\n                and request_id not in self._arc3_dcb\n            )\n            return num_new_blocks + num_evictable_computed_blocks + num_dcb\n"), ('            num_tokens = num_tokens_main_model\n            req_blocks: list[KVCacheBlock] = self.req_to_blocks[request_id]\n', '            num_tokens = num_tokens_main_model\n            req_blocks: list[KVCacheBlock] = self.req_to_blocks[request_id]\n            if ARC3_DECODE_CKPT and self.enable_caching and request_id not in self._arc3_dcb:\n                # arcagi3 runtime_patches decode-ckpt: counted by get_num_blocks_to_allocate; not in the block\n                # table (the worker gets it through SchedulerOutput.arc3_dcb_assign)\n                dcb = self.block_pool.get_new_blocks(1)[0]\n                self._arc3_dcb[request_id] = dcb\n                self._arc3_dcb_unsent[request_id] = dcb.block_id\n'), ('                block = self._release_state_block(request_id, last_state_block_idx)\n                if block is not None:\n                    self.block_pool.free_blocks([block])\n', "                block = self._release_state_block(request_id, last_state_block_idx)\n                if block is not None:\n                    self.block_pool.free_blocks([block])\n            # arcagi3 runtime_patches decode-ckpt (VLLM_ARC3_DECODE_CKPT_RELEASE_TAIL=1): once the decode crossed a\n            # unit boundary past its start, the decode checkpoint is the next turn's resume point; the prompt-tail\n            # state stays cached, but evictable\n            start = self._arc3_dcb_start.get(request_id)\n            if (\n                ARC3_DECODE_CKPT_RELEASE_TAIL\n                and start is not None\n                and processed_computed_tokens >= start + 2 * self.block_pool.hash_block_size\n            ):\n                released: list[KVCacheBlock] = []\n                tail = self._retained_tail_blocks.pop(request_id, None)\n                if tail is not None:\n                    released.append(tail)\n                retained_idx = self._retained_state_block_idx.pop(request_id, None)\n                if retained_idx is not None:\n                    blocks = self.req_to_blocks[request_id]\n                    released.append(blocks[retained_idx])\n                    blocks[retained_idx] = self._null_block\n                if released:\n                    # cached and evictable; the fallback resume point (linked to the decode tail when it registers)\n                    self._arc3_released.setdefault(request_id, []).extend(\n                        (block, block.block_hash) for block in released if block.block_hash is not None\n                    )\n                    self.block_pool.free_blocks(released)\n"), ('    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:\n        retained_tail = None\n        if self.mamba_cache_mode == "align":\n', '    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:\n        retained_tail = None\n        dcb = None\n        if self.mamba_cache_mode == "align":\n            # arcagi3 runtime_patches decode-ckpt\n            dcb = self._arc3_dcb.pop(request_id, None)\n            self._arc3_dcb_unsent.pop(request_id, None)\n            self._arc3_dcb_start.pop(request_id, None)\n            # prompt-tail states released but linked to no decode tail (none registered: preemption, abort, a\n            # length cap within the margin) are the request\'s resume point: back to the LRU tail\n            for block, block_hash in self._arc3_released.pop(request_id, ()):\n                if not block.is_null and block.block_hash == block_hash and block.ref_cnt == 0:\n                    self.block_pool.free_block_queue.remove(block)\n                    self.block_pool.free_block_queue.append(block)\n'), ('        blocks = super().pop_blocks_for_free(request_id)\n        if retained_tail is None:\n            return blocks\n        # Freed last, so the copy a follow-up request resumes at is evicted last.\n        return [retained_tail, *blocks]\n', '        blocks = super().pop_blocks_for_free(request_id)\n        if retained_tail is not None:\n            # Freed last, so the copy a follow-up request resumes at is evicted last.\n            blocks = [retained_tail, *blocks]\n        if dcb is not None:\n            blocks = [dcb, *blocks]  # arcagi3 decode-ckpt: the reply-end state, evicted last\n        return blocks\n'), ('\n\nclass CrossAttentionManager(SingleTypeKVCacheManager):\n', '\n    def arc3_register_decode_tail(self, request: Request, num_tokens: int, token: int) -> None:\n        """arcagi3 runtime_patches decode-ckpt: register the request\'s decode-checkpoint block (the states at\n        ``num_tokens``, written by the worker when its decode crossed that boundary) under the prefix hash."""\n        dcb = self._arc3_dcb.get(request.request_id) if self.mamba_cache_mode == "align" else None\n        if (\n            dcb is None\n            or request.request_id in self._arc3_dcb_unsent\n            or dcb.ref_cnt != 1\n            or dcb.block_hash is not None\n        ):\n            return\n        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id\n\n        block_hash = request.block_hashes[num_tokens // self.block_pool.hash_block_size - 1]\n        self.block_pool._insert_block_hash(\n            make_block_hash_with_group_id(block_hash, self.kv_cache_group_id),\n            dcb,\n            num_tokens=num_tokens,\n        )\n        self.block_pool.arc3_decode_tails.add(dcb.block_id)\n        self._arc3_link_fallback(request.request_id, dcb)\n\n    def _arc3_link_fallback(self, request_id: str, dcb: KVCacheBlock) -> None:\n        """arcagi3 runtime_patches decode-ckpt: the request\'s prompt-tail states stay where they are in the free\n        queue - the next turn\'s resume point if it does not match the reply (a re-rendering difference) - and are\n        linked to the decode-checkpoint block: demoted to the front once a next turn resumed from that block."""\n        linked = [(b, h) for b, h in self._arc3_released.pop(request_id, ()) if h is not None]\n        tail = self._retained_tail_blocks.get(request_id)\n        if tail is not None and tail.block_hash is not None:\n            linked.append((tail, tail.block_hash))\n        idx = self._retained_state_block_idx.get(request_id)\n        if idx is not None:\n            block = self.req_to_blocks[request_id][idx]\n            if not block.is_null and block.block_hash is not None:\n                linked.append((block, block.block_hash))\n        if linked:\n            self.block_pool.arc3_superseded[dcb.block_id] = linked\n\n\nclass CrossAttentionManager(SingleTypeKVCacheManager):\n')]}, {'file': 'vllm/v1/core/kv_cache_manager.py', 'edits': [('        max_cache_hit_length = request.num_tokens - 1\n        computed_blocks, num_new_computed_tokens, num_uncached = (\n            self.coordinator.find_longest_cache_hit(\n                request.block_hashes, max_cache_hit_length\n            )\n        )\n', '        max_cache_hit_length = request.num_tokens - 1\n        # arcagi3 runtime_patches decode-ckpt: the request, for the EAGLE/MTP check of decode-end tails\n        from vllm.v1.core import single_type_kv_cache_manager as _arc3_stkm\n\n        _arc3_stkm.ARC3_LOOKUP_REQUEST[0] = request\n        try:\n            computed_blocks, num_new_computed_tokens, num_uncached = (\n                self.coordinator.find_longest_cache_hit(\n                    request.block_hashes, max_cache_hit_length\n                )\n            )\n        finally:\n            _arc3_stkm.ARC3_LOOKUP_REQUEST[0] = None\n'), ('        new_blocks = self.coordinator.allocate_new_blocks(\n            request.request_id,\n            num_tokens_need_slot,\n            num_tokens_main_model,\n            num_encoder_tokens,\n        )\n', '        new_blocks = self.coordinator.allocate_new_blocks(\n            request.request_id,\n            num_tokens_need_slot,\n            num_tokens_main_model,\n            num_encoder_tokens,\n        )\n        # arcagi3 runtime_patches decode-ckpt: the decode fills a new decode-checkpoint block from here on\n        for _arc3_mgr in self.coordinator.single_type_managers:\n            if request.request_id in getattr(_arc3_mgr, "_arc3_dcb_unsent", ()):\n                _arc3_mgr._arc3_dcb_start.setdefault(\n                    request.request_id, request.num_tokens\n                )\n        # a decode-end tail this request copied is superseded once it holds newer prompt-tail states\n        self._arc3_settle_consumed(request, False, final=False)\n'), ('        self.coordinator.free(request.request_id)\n', '        self._arc3_register_decode_tail(request)  # arcagi3 decode-ckpt\n        self.coordinator.free(request.request_id)\n'), ('        return self.coordinator.pop_blocks_for_free(request.request_id)\n', '        self._arc3_register_decode_tail(request)  # arcagi3 decode-ckpt\n        return self.coordinator.pop_blocks_for_free(request.request_id)\n'), ('    def remove_skipped_blocks(\n        self,\n        request_id: str,\n        processed_computed_tokens: int,\n        num_prompt_tokens: int | None = None,\n    ) -> None:\n', '    def _arc3_register_decode_tail(self, request: Request) -> None:\n        """arcagi3 runtime_patches decode-ckpt: register the finished request\'s decode-end tail, then settle the\n        decode-end tails it copied at its start."""\n        registered = self._arc3_register_decode_tail_inner(request)\n        self._arc3_settle_consumed(request, registered)\n\n    def _arc3_register_decode_tail_inner(self, request: Request) -> bool:\n        """arcagi3 runtime_patches decode-ckpt: a request that finished normally (stop or length) leaves its reply\n        reachable from the prefix cache up to the last prefix-match-unit boundary its decode crossed: every attention\n        group registers its tail there, every mamba group its decode-checkpoint block (the GDN RecoverSSM commit and\n        the conv postprocess wrote the states at that boundary into it). The worker folds no token at or past a stop\n        token (the stop-aware commit), so a stopped reply\'s block holds that boundary; a length-capped one is skipped\n        when the worker may have folded tokens past the cap across the next boundary. Returns whether it registered."""\n        from vllm.v1.core import single_type_kv_cache_manager as _arc3_stkm\n\n        unit = _arc3_stkm.ARC3_DECODE_CKPT\n        if (\n            not unit\n            or not self.enable_caching\n            or request.status\n            not in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED)\n            or self.block_pool.hash_block_size != unit\n            or not getattr(self.coordinator, "enable_partial_hash_hits", False)\n        ):\n            return False\n        # the worker\'s stop-aware commit keeps 8 stop ids per slot (mamba_hybrid ARC3_STOP_IDS: eos_token_id, then\n        # stop_token_ids): with more, a stop on a later id is not clamped and the block may hold a later boundary\n        params = request.sampling_params\n        if params is not None and (params.eos_token_id is not None) + len(params.stop_token_ids or ()) > 8:\n            return False\n        mambas = [\n            m for m in self.coordinator.single_type_managers if hasattr(m, "_arc3_dcb")\n        ]\n        starts = {m._arc3_dcb_start.get(request.request_id) for m in mambas}\n        if len(starts) != 1 or None in starts:\n            return False\n        start = starts.pop()\n        # tokens whose KV and state the decode computed (the last one is never fed)\n        end = request.num_tokens - 1\n        boundary = end // unit * unit\n        capped = request.status == RequestStatus.FINISHED_LENGTH_CAPPED\n        if (\n            boundary <= start\n            or (capped and (end + _arc3_stkm.ARC3_DECODE_CKPT_MARGIN) // unit != end // unit)\n            or boundary // unit > len(request.block_hashes)\n        ):\n            return False\n        token = request.all_token_ids[boundary]\n        for manager in self.coordinator.single_type_managers:\n            register = getattr(manager, "arc3_register_decode_tail", None)\n            if register is not None and manager.enable_caching:\n                register(request, boundary, token)\n        return all(m._arc3_dcb.get(request.request_id) is not None\n                   and m._arc3_dcb[request.request_id].block_hash is not None for m in mambas)\n\n    def _arc3_settle_consumed(self, request: Request, registered: bool, final: bool = True) -> None:\n        """arcagi3 runtime_patches decode-ckpt (VLLM_ARC3_DECODE_CKPT_SETTLE=1): the decode-end tails (reply-end\n        states, attention tail) this request copied at its start are superseded once it holds a newer resume point:\n        prompt-tail states past them (checked every step: right after its prefill in the usual case), or its own\n        decode-end tail (at its finish). Then they and the prompt-tail states linked to them go to the front of the\n        free queue, still cached. Otherwise - at its finish, after a new message within the same prefix-match unit\n        and a reply that crossed no unit boundary - they are still the game\'s resume point: they move to the LRU tail\n        with the request\'s own blocks. (Demoting them at the copy cost such games their whole context: the next turn\n        found no state past an older block boundary.)"""\n        rid = request.request_id\n        consumed = [\n            (m, m.__dict__.get("_arc3_consumed", {}).get(rid) or ())\n            for m in self.coordinator.single_type_managers\n        ]\n        if not any(c for _, c in consumed):\n            return\n        superseded = registered\n        # the position the request resumed at: where its copied reply-end states were registered\n        resumed = max((pos for m, c in consumed if hasattr(m, "_arc3_dcb") for _, _, pos in c), default=None)\n        if not superseded and resumed is not None:\n            newest = []\n            for m in self.coordinator.single_type_managers:\n                if not hasattr(m, "_arc3_dcb"):\n                    continue\n                own = [b for b, h in m._arc3_released.get(rid, ()) if b.block_hash == h]\n                tail = m._retained_tail_blocks.get(rid)\n                if tail is not None:\n                    own.append(tail)\n                idx = m._retained_state_block_idx.get(rid)\n                if idx is not None:\n                    own.append(m.req_to_blocks[rid][idx])\n                newest.append(max((b.block_hash_num_tokens for b in own\n                                   if not b.is_null and b.block_hash is not None), default=0))\n            superseded = bool(newest) and min(newest) > resumed\n        if not superseded and not final:\n            return\n        for m in self.coordinator.single_type_managers:\n            m.__dict__.get("_arc3_consumed", {}).pop(rid, None)\n        pool = self.block_pool\n        queue = pool.free_block_queue\n        for _, blocks in consumed:\n            for block, block_hash, _ in blocks:\n                if block.is_null or block.block_hash != block_hash:\n                    continue  # evicted or reused meanwhile\n                if not superseded:\n                    if block.ref_cnt == 0:\n                        queue.remove(block)\n                        queue.append(block)\n                    continue\n                for b, h in [(block, block_hash), *pool.arc3_superseded.pop(block.block_id, ())]:\n                    # (a block another request holds is left to that request\'s free)\n                    if not b.is_null and b.block_hash == h and b.ref_cnt == 0:\n                        queue.remove(b)\n                        queue.prepend_n([b])\n\n    def arc3_take_dcb_assignments(self, scheduled=None, new_reqs=()) -> dict[str, dict[int, int]] | None:\n        """arcagi3 runtime_patches decode-ckpt: {request id: {kv cache group id: block id}} of the decode-checkpoint\n        blocks the worker does not have yet (SchedulerOutput.arc3_dcb_assign). Only for requests scheduled in this\n        step: the worker drops an assignment for a request without a slot (one parked for an async KV load), and a\n        block it never got must not be registered (arc3_register_decode_tail skips unsent ones). Again for a request\n        the worker (re-)adds in this step: adding resets the slot\'s entry."""\n        assign: dict[str, dict[int, int]] = {}\n        new_ids = {data.req_id for data in new_reqs or ()}\n        for manager in self.coordinator.single_type_managers:\n            unsent = getattr(manager, "_arc3_dcb_unsent", None)\n            if unsent is None:\n                continue\n            for request_id in new_ids:\n                dcb = manager._arc3_dcb.get(request_id)\n                if dcb is not None and dcb.block_hash is None:\n                    unsent[request_id] = dcb.block_id\n            for request_id in [r for r in unsent if scheduled is None or r in scheduled]:\n                assign.setdefault(request_id, {})[manager.kv_cache_group_id] = unsent.pop(request_id)\n        return assign or None\n\n    def remove_skipped_blocks(\n        self,\n        request_id: str,\n        processed_computed_tokens: int,\n        num_prompt_tokens: int | None = None,\n    ) -> None:\n')]}, {'file': 'vllm/v1/core/sched/output.py', 'edits': [('    # CoW copies to apply after zeroing new blocks and before forward.\n    kv_cache_block_copies: list[KVCacheBlockCopy] | None = None\n', '    # CoW copies to apply after zeroing new blocks and before forward.\n    kv_cache_block_copies: list[KVCacheBlockCopy] | None = None\n\n    # arcagi3 runtime_patches decode-ckpt: {request id: {kv cache group id: block id}} of new\n    # decode-checkpoint blocks\n    arc3_dcb_assign: dict[str, dict[int, int]] | None = None\n')]}, {'file': 'vllm/v1/core/sched/scheduler.py', 'edits': [('            kv_cache_block_copies=pending_kv_cache_block_copies,\n', '            kv_cache_block_copies=pending_kv_cache_block_copies,\n            arc3_dcb_assign=getattr(  # arcagi3 runtime_patches decode-ckpt\n                self.kv_cache_manager, "arc3_take_dcb_assignments", lambda *_: None\n            )(num_scheduled_tokens, new_reqs_data),\n')]}, {'file': 'vllm/v1/worker/gpu/model_runner.py', 'edits': [('        self.kv_caches = [\n            cache for cache in kv_caches_dict.values() if cache.device == self.device\n        ]\n', '        self.kv_caches = [\n            cache for cache in kv_caches_dict.values() if cache.device == self.device\n        ]\n        # arcagi3 runtime_patches decode-ckpt: the per-slot decode-checkpoint block table, rows to the layers\n        from vllm.model_executor.layers.mamba.ops import arc3_gdn_recoverssm as _arc3_gr\n\n        _arc3_gr.arc3_dcb_setup(\n            self.vllm_config,\n            self.kv_cache_config,\n            self.compilation_config.static_forward_context,\n            self.max_num_reqs,\n            self.device,\n        )\n'), ('        if scheduler_output.kv_cache_block_copies:\n            copy_kv_cache_blocks_inplace(\n                self.kv_caches,\n                self.kv_cache_config.num_blocks,\n                scheduler_output.kv_cache_block_copies,\n            )\n', '        if scheduler_output.kv_cache_block_copies:\n            copy_kv_cache_blocks_inplace(\n                self.kv_caches,\n                self.kv_cache_config.num_blocks,\n                scheduler_output.kv_cache_block_copies,\n            )\n\n        # arcagi3 runtime_patches decode-ckpt: this step\'s new decode-checkpoint blocks into the slot table\n        from vllm.model_executor.layers.mamba.ops import arc3_gdn_recoverssm as _arc3_gr\n\n        _arc3_gr.arc3_dcb_assign(\n            getattr(scheduler_output, "arc3_dcb_assign", None),\n            self.req_states.req_id_to_index,\n        )\n'), ('        self.model_state.postprocess_state(\n            idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu\n        )\n', "        # arcagi3 runtime_patches decode-ckpt: this step's sampled tokens, for the stop-aware commit\n        self.model_state._arc3_sampled_tokens = sampled_tokens\n        self.model_state.postprocess_state(\n            idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu\n        )\n")]}, {'file': 'vllm/v1/worker/gpu/model_states/mamba_hybrid.py', 'edits': [('        self.num_accepted_tokens_gpu = torch.ones(\n            self.max_num_reqs, dtype=torch.int32, device=self.device\n        )\n', '        self.num_accepted_tokens_gpu = torch.ones(\n            self.max_num_reqs, dtype=torch.int32, device=self.device\n        )\n        # arcagi3 runtime_patches decode-ckpt: per request slot the token ids that end its reply and whether it\n        # ended, for the stop-aware commit (the GDN state and the decode-checkpoint blocks stop at the stop token)\n        from vllm.model_executor.layers.mamba.ops import arc3_gdn_recoverssm as _arc3_gr\n\n        self._arc3_stop_ids = None\n        self._arc3_sampled_tokens = None\n        if _arc3_gr.ARC3_DCB_UNIT > 0:\n            self._arc3_stop_ids = torch.full(\n                (self.max_num_reqs, ARC3_STOP_IDS), -1, dtype=torch.int64, device=self.device\n            )\n            self._arc3_stopped = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=self.device)\n            self._arc3_eff = torch.zeros(3, self.max_num_reqs, dtype=torch.int32, device=self.device)\n'), ('        _arc3_gr.reset_gdn_defer_history(req_index)\n', "        _arc3_gr.reset_gdn_defer_history(req_index)\n        _arc3_gr.arc3_dcb_reset(req_index)  # arcagi3 decode-ckpt: no checkpoint block until one is assigned\n        if self._arc3_stop_ids is not None:\n            # arcagi3 runtime_patches decode-ckpt: the scheduler's stop rule (check_stop): eos_token_id (None\n            # with ignore_eos) and stop_token_ids\n            params = new_req_data.sampling_params\n            stop_ids = []\n            if params is not None:\n                if params.eos_token_id is not None:\n                    stop_ids.append(int(params.eos_token_id))\n                stop_ids.extend(int(t) for t in (params.stop_token_ids or ()))\n            row = torch.full((ARC3_STOP_IDS,), -1, dtype=torch.int64)\n            if stop_ids:\n                row[: min(len(stop_ids), ARC3_STOP_IDS)] = torch.tensor(stop_ids[:ARC3_STOP_IDS])\n            self._arc3_stop_ids[req_index].copy_(row)\n            self._arc3_stopped[req_index].zero_()\n"), ('        # Chunked prefill does not sample a token, so num_sampled can be 0.\n        # Mamba treats num_accepted_tokens=1 as the neutral non-spec value.\n        num_reqs = idx_mapping.shape[0]\n', "        # Chunked prefill does not sample a token, so num_sampled can be 0.\n        # Mamba treats num_accepted_tokens=1 as the neutral non-spec value.\n        num_reqs = idx_mapping.shape[0]\n        # arcagi3 runtime_patches decode-ckpt: the GDN commit and the decode-checkpoint copies fold no token at\n        # or past the request's stop token, nor in the in-flight step after it (the reply's last unit boundary\n        # state stays in the decode-checkpoint block); the other state updates keep num_sampled\n        arc3_sampled = num_sampled\n        arc3_eff = None\n        arc3_tokens = self._arc3_sampled_tokens\n        self._arc3_sampled_tokens = None\n        if (\n            arc3_tokens is not None\n            and self._arc3_stop_ids is not None\n            and num_reqs\n            and not isinstance(num_sampled, int)\n            and num_computed_tokens is not None\n        ):\n            arc3_eff = self._arc3_eff\n            _arc3_stop_clamp_kernel[(num_reqs,)](\n                idx_mapping,\n                num_sampled,\n                arc3_tokens,\n                arc3_tokens.stride(0),\n                arc3_tokens.shape[1],\n                self._arc3_stop_ids,\n                self._arc3_stopped,\n                num_computed_tokens,\n                arc3_eff[0],\n                arc3_eff[1],\n                arc3_eff[2],\n                MAXS=triton.next_power_of_2(max(arc3_tokens.shape[1], 2)),\n                NSTOP=ARC3_STOP_IDS,\n            )\n            arc3_sampled = arc3_eff[0, :num_reqs]\n"), ('        if self.recoverssm is not None:\n            self.recoverssm.commit_step(\n                num_sampled,\n', '        if self.recoverssm is not None:\n            self.recoverssm.commit_step(\n                arc3_sampled,  # arcagi3 decode-ckpt: stop-aware\n'), ('@triton.jit\ndef _scatter_num_accepted_kernel(\n', 'ARC3_STOP_IDS = 8  # arcagi3 runtime_patches decode-ckpt: stop token ids kept per request slot\n\n\n@triton.jit\ndef _arc3_stop_clamp_kernel(\n    idx_mapping_ptr,  # [num_reqs] batch_idx -> req_state_idx (-1 to skip)\n    num_sampled_ptr,  # [num_reqs]\n    sampled_ptr,  # [num_reqs, num_cols] this step\'s sampled tokens (accepted drafts, then the bonus)\n    sampled_stride,\n    num_cols,\n    stop_ids_ptr,  # [max_num_reqs, NSTOP] -1 padded\n    stopped_ptr,  # [max_num_reqs] the request\'s reply ended\n    num_computed_ptr,  # [max_num_reqs] post-step\n    eff_sampled_ptr,  # out [num_reqs]\n    eff_accepted_ptr,  # out [max_num_reqs]\n    eff_computed_ptr,  # out [max_num_reqs]\n    MAXS: tl.constexpr,\n    NSTOP: tl.constexpr,\n):\n    """arcagi3 runtime_patches decode-ckpt: the step inputs the GDN commit may fold - those before the first stop\n    token among the sampled ones (input i + 1 is sampled token i), none once the reply has ended (the in-flight step\n    after it) - and, for the decode-checkpoint conv copy, that count and the matching post-step position."""\n    row = tl.program_id(0)\n    n = tl.load(num_sampled_ptr + row)\n    req = tl.load(idx_mapping_ptr + row)\n    if req < 0:\n        tl.store(eff_sampled_ptr + row, n)\n        return\n    cols = tl.arange(0, MAXS)\n    toks = tl.load(\n        sampled_ptr + row * sampled_stride + cols, mask=(cols < n) & (cols < num_cols), other=-2\n    ).to(tl.int64)\n    ids = tl.load(stop_ids_ptr + req * NSTOP + tl.arange(0, NSTOP))\n    is_stop = tl.sum(((toks[:, None] == ids[None, :]) & (ids[None, :] >= 0)).to(tl.int32), axis=1) > 0\n    first = tl.min(tl.where(is_stop, cols, MAXS), axis=0)\n    stopped = tl.load(stopped_ptr + req)\n    n_eff = tl.where(stopped != 0, 0, tl.minimum(n, first + 1))\n    tl.store(eff_sampled_ptr + row, n_eff)\n    if (stopped == 0) & (first < MAXS):\n        tl.store(stopped_ptr + req, 1)\n    tl.store(eff_accepted_ptr + req, n_eff)\n    tl.store(eff_computed_ptr + req, tl.load(num_computed_ptr + req) - n + n_eff)\n\n\n@triton.jit\ndef _scatter_num_accepted_kernel(\n'), ('        # Align: save the running state to the block-aligned position when\n        # spec-decode acceptance leaves the sequence non-block-aligned (mirrors\n', "        # arcagi3 runtime_patches decode-ckpt: the conv windows at the prefix-match-unit boundary a\n        # decode step crossed, into the request's decode-checkpoint blocks (the GDN RecoverSSM commit\n        # stored the recurrent states); before the align postprocess resets num_accepted_tokens\n        if (\n            self._align_mode\n            and num_computed_tokens is not None\n            and self._mamba_ctx is not None\n        ):\n            self._mamba_ctx.arc3_run_dcb_conv_copy(\n                num_reqs,\n                self.num_accepted_tokens_gpu if arc3_eff is None else arc3_eff[1],\n                self._mamba_state_idx_gpu,\n                num_computed_tokens if arc3_eff is None else arc3_eff[2],\n                idx_mapping,\n            )\n\n        # Align: save the running state to the block-aligned position when\n        # spec-decode acceptance leaves the sequence non-block-aligned (mirrors\n")]}, {'file': 'vllm/v1/worker/mamba_utils.py', 'edits': [('@triton.jit\ndef batch_memcpy_kernel(src_ptrs, dst_ptrs, sizes, BLOCK_SIZE: tl.constexpr):\n', '@triton.jit(do_not_specialize=["num_reqs"])\ndef _arc3_dcb_conv_copy_kernel(\n    num_accepted_tokens_ptr,\n    mamba_state_idx_ptr,\n    new_num_computed_tokens_ptr,\n    idx_mapping_ptr,\n    dcb_ptr,\n    dcb_stride_group,\n    block_table_ptrs_ptr,\n    block_table_stride_req: tl.int64,\n    state_base_addrs_ptr,\n    state_block_strides_ptr,\n    state_elem_sizes_ptr,\n    state_inner_sizes_ptr,\n    state_conv_widths_ptr,\n    state_group_indices_ptr,\n    state_dim_row_count_ptr,\n    state_dim_row_stride_ptr,\n    num_reqs,\n    UNIT: tl.constexpr,\n    COPY_BLOCK_SIZE: tl.constexpr,\n    CONV_STATE_DIM_FIRST: tl.constexpr,\n):\n    """arcagi3 runtime_patches decode-ckpt: ``postprocess_mamba_fused_kernel``\'s conv-window copy with the\n    prefix-match unit as the block size and the request\'s decode-checkpoint block as the destination. Grid\n    (num_reqs, num_states); recurrent states are skipped (the GDN RecoverSSM commit stores them)."""\n    batch_idx = tl.program_id(0)\n    state_idx = tl.program_id(1)\n    if batch_idx >= num_reqs:\n        return\n    req_idx = tl.load(idx_mapping_ptr + batch_idx)\n    if req_idx < 0:\n        return\n    conv_width = tl.load(state_conv_widths_ptr + state_idx)\n    if conv_width <= 0:\n        return\n    group_idx = tl.load(state_group_indices_ptr + state_idx).to(tl.int64)\n    dest_block_id = tl.load(dcb_ptr + group_idx * dcb_stride_group + req_idx).to(tl.int64)\n    if dest_block_id <= 0:\n        return\n    num_accepted = tl.load(num_accepted_tokens_ptr + req_idx)\n    new_num_computed = tl.load(new_num_computed_tokens_ptr + req_idx)\n    num_tokens_running_state = new_num_computed - num_accepted + 1\n    boundary = (new_num_computed // UNIT) * UNIT\n    if boundary < num_tokens_running_state:\n        return\n    token_bias = boundary - num_tokens_running_state\n    src_col = tl.load(mamba_state_idx_ptr + req_idx)\n    group_base_addr = tl.load(block_table_ptrs_ptr + group_idx)\n    block_table_base = (\n        group_base_addr.to(tl.pointer_type(tl.int32))\n        + batch_idx * block_table_stride_req\n    )\n    src_col_ok = (src_col >= 0) & (src_col < block_table_stride_req)\n    src_block_id = tl.load(block_table_base + src_col, mask=src_col_ok, other=-1).to(\n        tl.int64\n    )\n    if src_block_id <= 0:\n        return\n    state_base_addr = tl.load(state_base_addrs_ptr + state_idx)\n    state_block_stride = tl.load(state_block_strides_ptr + state_idx)\n    state_elem_size = tl.load(state_elem_sizes_ptr + state_idx)\n    src_block_addr = state_base_addr + src_block_id * state_block_stride\n    dst_addr = state_base_addr + dest_block_id * state_block_stride\n    num_dst_tokens = conv_width - token_bias\n    if CONV_STATE_DIM_FIRST:\n        # DS layout: the window is the last axis of every dim row\n        dim_rows = tl.load(state_dim_row_count_ptr + state_idx)\n        row_stride = tl.load(state_dim_row_stride_ptr + state_idx)\n        offsets = tl.arange(0, COPY_BLOCK_SIZE)\n        for token_idx in range(0, num_dst_tokens):\n            for row_base in range(0, dim_rows, COPY_BLOCK_SIZE):\n                rows = row_base + offsets\n                mask = rows < dim_rows\n                src_byte_addr = (\n                    src_block_addr\n                    + rows * row_stride\n                    + (token_idx + token_bias) * state_elem_size\n                )\n                dst_byte_addr = (\n                    dst_addr + rows * row_stride + token_idx * state_elem_size\n                )\n                if state_elem_size == 2:\n                    data_u16 = tl.load(\n                        src_byte_addr.to(tl.pointer_type(tl.uint16)), mask=mask\n                    )\n                    tl.store(\n                        dst_byte_addr.to(tl.pointer_type(tl.uint16)), data_u16, mask=mask\n                    )\n                elif state_elem_size == 4:\n                    data_u32 = tl.load(\n                        src_byte_addr.to(tl.pointer_type(tl.uint32)), mask=mask\n                    )\n                    tl.store(\n                        dst_byte_addr.to(tl.pointer_type(tl.uint32)), data_u32, mask=mask\n                    )\n                else:\n                    for byte_idx in range(0, state_elem_size):\n                        data_u8 = tl.load(\n                            (src_byte_addr + byte_idx).to(tl.pointer_type(tl.uint8)),\n                            mask=mask,\n                        )\n                        tl.store(\n                            (dst_byte_addr + byte_idx).to(tl.pointer_type(tl.uint8)),\n                            data_u8,\n                            mask=mask,\n                        )\n        return\n    # SD layout: whole token rows (distinct blocks: one vectorized copy)\n    token_bytes = tl.load(state_inner_sizes_ptr + state_idx) * state_elem_size\n    _memcpy_u64_tiled(\n        src_block_addr + token_bias.to(tl.int64) * token_bytes,\n        dst_addr,\n        num_dst_tokens.to(tl.int64) * token_bytes,\n        batch_idx * 0,  # tile 0 (a tensor: the helper widens it)\n        COPY_BLOCK_SIZE=COPY_BLOCK_SIZE,\n        NUM_TILES=1,\n    )\n\n\n@triton.jit\ndef batch_memcpy_kernel(src_ptrs, dst_ptrs, sizes, BLOCK_SIZE: tl.constexpr):\n'), ('                TEMPORAL_SKIP\n                if self.recovered_temporal_states\n                else TEMPORAL_ACCEPTED_SLOT\n            ),\n        )\n\n\n@dataclasses.dataclass\nclass MambaBuffers:\n', '                TEMPORAL_SKIP\n                if self.recovered_temporal_states\n                else TEMPORAL_ACCEPTED_SLOT\n            ),\n        )\n\n    def arc3_run_dcb_conv_copy(\n        self,\n        num_reqs: int,\n        num_accepted_tokens_gpu: torch.Tensor,\n        state_idx_gpu: torch.Tensor,\n        new_num_computed_tokens_gpu: torch.Tensor,\n        idx_mapping: torch.Tensor,\n    ) -> None:\n        """arcagi3 runtime_patches decode-ckpt: copy the conv windows at the prefix-match-unit boundary each\n        request\'s accepted tokens crossed into its decode-checkpoint blocks (before the align postprocess resets\n        ``num_accepted_tokens_gpu``)."""\n        from vllm.model_executor.layers.mamba.ops import arc3_gdn_recoverssm as _arc3_gr\n\n        table, _, group_ids, _ = _arc3_gr.ARC3_DCB\n        if table is None or num_reqs == 0 or not self.is_initialized:\n            return\n        assert list(group_ids) == list(self.mamba_group_ids), (\n            "decode-ckpt table rows do not match the mamba groups"\n        )\n        _arc3_dcb_conv_copy_kernel[(num_reqs, self.num_states)](\n            num_accepted_tokens_gpu,\n            state_idx_gpu,\n            new_num_computed_tokens_gpu,\n            idx_mapping,\n            table,\n            table.stride(0),\n            self.block_table_ptrs,\n            self.block_table_stride_req,\n            self.state_base_addrs,\n            self.state_block_strides,\n            self.state_elem_sizes,\n            self.state_inner_sizes,\n            self.state_conv_widths,\n            self.state_group_indices,\n            self.state_dim_row_count,\n            self.state_dim_row_stride,\n            num_reqs,\n            UNIT=_arc3_gr.ARC3_DCB_UNIT,\n            COPY_BLOCK_SIZE=1024,\n            CONV_STATE_DIM_FIRST=is_conv_state_dim_first(),\n        )\n\n\n@dataclasses.dataclass\nclass MambaBuffers:\n')]}, {'file': 'vllm/model_executor/layers/mamba/ops/arc3_gdn_recoverssm.py', 'edits': [("ARC3_HIST_LENGTHS: list = []  # every layer's history lengths (reset when a request starts)\n", 'ARC3_HIST_LENGTHS: list = []  # every layer\'s history lengths (reset when a request starts)\n# arcagi3 runtime_patches decode-ckpt: VLLM_ARC3_DECODE_CKPT = the prefix-match unit (e.g. 128; 0 = off); the\n# decode-checkpoint block table [mamba groups, request slots] (GPU), its host copy, the mamba group ids of its\n# rows, whether the host copy changed\nARC3_DCB_UNIT = int(_arc3_os.environ.get("VLLM_ARC3_DECODE_CKPT", "0") or 0)\nARC3_DCB: list = [None, None, None, False]\n'), ('    defer: tuple | None = None  # arcagi3 gdn-deferred-commit: (histories, address tensors...)\n', "    defer: tuple | None = None  # arcagi3 gdn-deferred-commit: (histories, address tensors...)\n    arc3_dcb_row: Any = None  # arcagi3 decode-ckpt: [request slots] this group's decode-checkpoint blocks\n"), ('            defer=_arc3_defer_context(layers, device),\n        )\n', '            defer=_arc3_defer_context(layers, device),\n            arc3_dcb_row=_arc3_dcb_row(layers),\n        )\n'), ('    row_slot,\n    source_blocks,\n    query_start_loc,\n    num_sampled,\n    request_indices,\n    num_computed_tokens,\n    block_table,\n    stride_source_blocks,\n    stride_block_table_row,\n', '    row_slot,\n    source_blocks,\n    query_start_loc,\n    num_sampled,\n    request_indices,\n    num_computed_tokens,\n    block_table,\n    dcb_row,\n    stride_source_blocks,\n    stride_block_table_row,\n'), ('    ALIGN_MODE: tl.constexpr,\n):\n    """Flush the rows that cross a mamba block boundary', '    ALIGN_MODE: tl.constexpr,\n    UNIT: tl.constexpr = 0,\n):\n    """Flush the rows that cross a mamba block boundary'), ('    computed = tl.load(num_computed_tokens + batch_row).to(tl.int64)\n    boundary_col = computed // MAMBA_BLOCK_SIZE\n    boundary_len = ((boundary_col + 1) * MAMBA_BLOCK_SIZE - computed).to(tl.int32)\n    if (boundary_len > commit_len) | (boundary_col >= block_table_width):\n\n        return\n    target_block = tl.load(block_table + batch_row * stride_block_table_row + boundary_col).to(tl.int64)\n    slot = tl.load(row_slot + batch_row).to(tl.int64)\n', "    computed = tl.load(num_computed_tokens + batch_row).to(tl.int64)\n    boundary_col = computed // MAMBA_BLOCK_SIZE\n    boundary_len = ((boundary_col + 1) * MAMBA_BLOCK_SIZE - computed).to(tl.int32)\n    crosses_block = (boundary_len <= commit_len) & (boundary_col < block_table_width)\n    slot = tl.load(row_slot + batch_row).to(tl.int64)\n    # arcagi3 runtime_patches decode-ckpt: a row whose accepted tokens cross a prefix-match-unit boundary and that\n    # has a decode-checkpoint block flushes too, storing the state at that boundary there (a step's window is\n    # shorter than the unit: one boundary at most; a block boundary is a unit boundary)\n    dcb_block = tl.full([], -1, tl.int64)\n    unit_len = boundary_len\n    if UNIT > 0:\n        dcb_block = tl.load(dcb_row + slot).to(tl.int64)\n        unit_len = (((computed // UNIT) + 1) * UNIT - computed).to(tl.int32)\n    crosses_unit = (dcb_block > 0) & (unit_len <= commit_len)\n    if (crosses_block == 0) & (crosses_unit == 0):\n\n        return\n    target_block = tl.load(\n        block_table + batch_row * stride_block_table_row + boundary_col, mask=crosses_block, other=0\n    ).to(tl.int64)\n"), ('    checkpoint_at = base + boundary_len - 1\n    for j in range(0, base + commit_len):\n', '    checkpoint_at = base + boundary_len - 1\n    dcb_at = base + unit_len - 1  # arcagi3 decode-ckpt\n    p_dcb = state_pointer + tl.maximum(dcb_block, 0) * block_stride + head_offsets\n    for j in range(0, base + commit_len):\n'), ('        if j == checkpoint_at:\n            if (target_block > 0) & (target_block != source_block):\n                tl.store(p_target, b_h.to(p_target.dtype.element_ty), mask=mask_h)\n    tl.store(p_source, b_h.to(p_source.dtype.element_ty), mask=mask_h)\n', '        if j == checkpoint_at:\n            if (target_block > 0) & (target_block != source_block):\n                tl.store(p_target, b_h.to(p_target.dtype.element_ty), mask=mask_h)\n        if UNIT > 0:\n            if crosses_unit & (j == dcb_at):\n                tl.store(p_dcb, b_h.to(p_dcb.dtype.element_ty), mask=mask_h)\n    tl.store(p_source, b_h.to(p_source.dtype.element_ty), mask=mask_h)\n'), ('    row_slot,\n    source_blocks,\n    query_start_loc,\n    num_sampled,\n    request_indices,\n    num_computed_tokens,\n    block_table,\n    stride_source_blocks,\n    block_table_width,\n', '    row_slot,\n    source_blocks,\n    query_start_loc,\n    num_sampled,\n    request_indices,\n    num_computed_tokens,\n    block_table,\n    dcb_row,\n    stride_source_blocks,\n    block_table_width,\n'), ('    ALIGN_MODE: tl.constexpr,\n):\n    """After the flush kernel:', '    ALIGN_MODE: tl.constexpr,\n    UNIT: tl.constexpr = 0,\n):\n    """After the flush kernel:'), ('            if (boundary_len <= commit_len) & (boundary_col < block_table_width):\n                new_len = 0  # flushed by the commit kernel\n', '            if (boundary_len <= commit_len) & (boundary_col < block_table_width):\n                new_len = 0  # flushed by the commit kernel\n            if UNIT > 0:\n                # arcagi3 runtime_patches decode-ckpt: flushed at the prefix-match-unit boundary\n                dcb_block = tl.load(dcb_row + slot).to(tl.int64)\n                unit_len = (((computed // UNIT) + 1) * UNIT - computed).to(tl.int32)\n                if (dcb_block > 0) & (unit_len <= commit_len):\n                    new_len = 0\n'), ('    row_slot = ARC3_ROW_SLOT[0]\n    if block_table is not None:\n', "    row_slot = ARC3_ROW_SLOT[0]\n    # arcagi3 runtime_patches decode-ckpt: this group's decode-checkpoint blocks (align mode only)\n    dcb = context.arc3_dcb_row\n    unit = ARC3_DCB_UNIT if dcb is not None and block_table is not None else 0\n    if dcb is None:\n        dcb = row_slot  # not read (UNIT = 0)\n    if block_table is not None:\n"), ('            source_blocks, query_start_loc, num_sampled, request_indices, num_computed_tokens, block_table,\n            source_blocks.stride(0), block_table.stride(0), block_table.shape[1], num_rows,\n', '            source_blocks, query_start_loc, num_sampled, request_indices, num_computed_tokens, block_table, dcb,\n            source_blocks.stride(0), block_table.stride(0), block_table.shape[1], num_rows,\n'), ('            MAMBA_BLOCK_SIZE=mamba_block_size or 1, num_warps=COMMIT_NUM_WARPS, num_stages=2,\n', '            MAMBA_BLOCK_SIZE=mamba_block_size or 1, UNIT=unit, num_warps=COMMIT_NUM_WARPS, num_stages=2,\n'), ('        source_blocks, query_start_loc, num_sampled, request_indices, num_computed_tokens, block_table,\n        source_blocks.stride(0), 0 if block_table is None else block_table.shape[1], num_rows,\n', '        source_blocks, query_start_loc, num_sampled, request_indices, num_computed_tokens, block_table, dcb,\n        source_blocks.stride(0), 0 if block_table is None else block_table.shape[1], num_rows,\n'), ('        RECORD_ROWS=record_rows, MAMBA_BLOCK_SIZE=mamba_block_size or 1, num_warps=1,\n', '        RECORD_ROWS=record_rows, MAMBA_BLOCK_SIZE=mamba_block_size or 1, UNIT=unit, num_warps=1,\n'), ('\n\n__all__ = [\n', '\n\ndef _arc3_dcb_row(layers):\n    """arcagi3 runtime_patches decode-ckpt: the group\'s row of the decode-checkpoint table (None when off). The\n    scheduler registers these blocks as cached states, so a GDN group that could not write them must not run."""\n    if ARC3_DCB_UNIT <= 0:\n\n        return None\n    row = getattr(layers[0], "arc3_dcb_row", None)\n    if row is None or getattr(layers[0], "arc3_defer_hist", None) is None:\n        raise RuntimeError(\n            "VLLM_ARC3_DECODE_CKPT needs the deferred RecoverSSM commit (gdn-deferred-commit, VLLM_ARC3_GDN_DEFER) "\n            "and the decode-checkpoint table (arc3_dcb_setup)"\n        )\n\n    return row\n\n\ndef arc3_dcb_setup(vllm_config, kv_cache_config, forward_context, max_num_reqs, device) -> None:\n    """Allocate the per-slot decode-checkpoint table (a row per mamba group, -1 = no block) and give the layers of\n    each mamba group its row. Refuses configurations whose decode would not write the blocks."""\n    if ARC3_DCB_UNIT <= 0:\n\n        return\n    from vllm.config.vllm import is_arc3_gdn_recoverssm_enabled\n    from vllm.v1.worker.mamba_utils import get_mamba_group_ids, get_mamba_groups\n\n    if (\n        ARC3_DEFER_HIST <= 0\n        or vllm_config.num_speculative_tokens <= 0\n        or not is_arc3_gdn_recoverssm_enabled()\n    ):\n        raise RuntimeError(\n            "VLLM_ARC3_DECODE_CKPT needs MTP with GDN RecoverSSM and the deferred commit (VLLM_ARC3_GDN_DEFER)"\n        )\n    ARC3_DCB[:] = [None, None, None, False]\n    if vllm_config.cache_config.mamba_cache_mode != "align":\n\n        return\n    group_ids = get_mamba_group_ids(get_mamba_groups(kv_cache_config))\n    table = torch.full((len(group_ids), max_num_reqs), -1, dtype=torch.int32, device=device)\n    host = torch.full((len(group_ids), max_num_reqs), -1, dtype=torch.int32)\n    ARC3_DCB[:] = [table, host, list(group_ids), False]\n    for row, group_id in enumerate(group_ids):\n        for layer_name in kv_cache_config.kv_cache_groups[group_id].layer_names:\n            layer = forward_context.get(layer_name)\n            if layer is not None:\n                layer.arc3_dcb_row = table[row]\n\n\ndef arc3_dcb_reset(slot: int) -> None:\n    """A request (re)starts in ``slot``: no decode-checkpoint block until the scheduler assigns one."""\n    if ARC3_DCB[0] is not None:\n        ARC3_DCB[1][:, slot] = -1\n        ARC3_DCB[3] = True\n\n\ndef arc3_dcb_assign(assign, req_id_to_index) -> None:\n    """Enter this step\'s new decode-checkpoint blocks ({request id: {kv cache group id: block id}}) and copy the\n    table to the GPU if it changed (from a fresh pinned copy: an earlier copy may still be in flight)."""\n    table, host, group_ids, dirty = ARC3_DCB\n    if table is None:\n\n        return\n    for req_id, blocks in (assign or {}).items():\n        slot = req_id_to_index.get(req_id)\n        if slot is None:\n            continue\n        for row, group_id in enumerate(group_ids):\n            host[row, slot] = blocks.get(group_id, -1)\n        dirty = True\n    if dirty:\n        table.copy_(host.pin_memory(), non_blocking=True)\n        ARC3_DCB[3] = False\n\n\n__all__ = [\n')]}]},
    {'id': 'mrope-headroom', 'default': False, 'why': "vllm#59853's idea: MRotaryEmbedding's cos/sin cache covers 4 x max_position_embeddings positions (Qwen-VL video headroom): 256 MiB FP32 (+ its BF16 copy) for Flash-Next (262144 x 4 x rotary dim 64). Text-only serving never reaches past max_position_embeddings: factor VLLM_ARC3_MROPE_FACTOR (default 1). Outputs unchanged; the freed memory goes to the KV cache.", 'file': 'vllm/model_executor/layers/rotary_embedding/mrope.py', 'edits': [('        # In Qwen2.5-VL, the maximum index value is related to the duration of\n        # the input video. We enlarge max_position_embeddings to 4 times to get\n        # a larger the cos and sin cache.\n        self.cache_max_position_num = max_position_embeddings * 4\n', '        # In Qwen2.5-VL, the maximum index value is related to the duration of\n        # the input video. We enlarge max_position_embeddings to 4 times to get\n        # a larger the cos and sin cache.\n        # arcagi3 runtime_patches mrope-headroom: text-only serving never needs the video headroom\n        # (Flash-Next: 4 x 262144 positions x 64 = 256 MiB FP32); VLLM_ARC3_MROPE_FACTOR (default 1)\n        import os as _arc3_os\n\n        self.cache_max_position_num = max_position_embeddings * max(\n            1, int(_arc3_os.environ.get("VLLM_ARC3_MROPE_FACTOR", "1") or 1)\n        )\n')]},
    {'id': 'pr-62841', 'default': False, 'why': "vllm#62841 (merged 2026-10-23, after our e9757321 base): the Mamba partial-tail caching re-marked a block already keyed at that boundary as cached this step, deferring every sibling request that hits it - requests sharing a prompt boundary (the games' common system prompt at start) were admitted one per step. Converted from the PR diff (test excluded).", 'file': 'vllm/v1/core/single_type_kv_cache_manager.py', 'edits': [('        source_block = blocks[block_idx]\n        if source_block.is_null:\n            return None\n\n        partial_hash = self.block_pool.cache_partial_block(\n', '        source_block = blocks[block_idx]\n        if source_block.is_null:\n            return None\n        # Already keyed here by a hit or an earlier step; re-caching would\n        # mark it cached this step and defer every sibling that hits it.\n        if source_block.block_hash_num_tokens == num_tokens:\n            return None\n\n        partial_hash = self.block_pool.cache_partial_block(\n')]},
    {'id': 'pr-62596', 'default': False, 'why': "vllm#62596 (open, head 981f0026; fixes #61998): combined top-k/top-p Triton sampler kernel. The zeroth pass takes its Gaussian gather-pivot statistics from four 2048-wide segments at 0, V/4, V/2, 3V/4 instead of tile 0 (ids 0..8191, layout-biased), and when that gather still collects <= k logits the row re-gathers once at an order-statistic pivot (m-th largest of a 2048-lane strided whole-row sample, m = max(8, ceil(4kS/V))), or the row minimum for rows with <= 16384 finite logits, plus a gather-all-finite safety net, and runs the ternary search in that L2-resident buffer instead of up to 18 full-row DRAM sweeps (the top-p part then takes its buffer path, not another full-row re-gather). Converted hunk by hunk from the PR diff (test file excluded). Also carries vllm#61213's 3-line `num_finite_total <= k` short-circuit (on main, after our e9757321 base), which the PR's fallback relies on. Plus our fix (not in the PR): the fallback's search starts at the re-gather pivot, not the row minimum - the PR as is keeps up to ~1/3 of the vocabulary when the gathered buffer has < k logits above its minimum value (ties: uniform BF16 rows, a 1% plateau at the max). Synthetic, 88 x 248320, k 20 p .95: healthy batches 254 -> 248 us; a batch with one fallback row 1098 -> 294 us. But with lm-head-subset the quarter segments see [2048, 2048, 0, 3] finite logits, and on token-id-biased rows that sample fails where tile 0 does not (+43..90 us per batch): prefer pr-62596-fallback with lm-head-subset. fi071/port/topk_fix.", 'files': [{'file': 'vllm/v1/sample/ops/topk_topp_triton.py', 'edits': [('            if k < VOCAB_SIZE:\n                # Zeroth pass: Compute avg and std from a sample block\n                offs = tl.arange(0, BLOCK_SIZE)\n', '            if k < VOCAB_SIZE:\n                # arcagi3 runtime_patches pr-62596 (vllm#62596): zeroth-pass sample + fallback re-gather\n                # Zeroth pass: Gaussian quantile from four quarters of the\n                # row. Sampling tile 0 alone is layout-biased: real logits\n                # carry systematically higher values at low token ids, which\n                # inflates the mean/std estimate and sets the gather pivot\n                # too high (#61998). Four coalesced 2048-wide segments at\n                # 0, V/4, V/2 and 3V/4 keep the read coalesced while making\n                # the statistics representative of the whole row.\n                SUB_TILE: tl.constexpr = BLOCK_SIZE // 4\n                i_q = tl.arange(0, BLOCK_SIZE)\n                offs = (i_q // SUB_TILE) * (VOCAB_SIZE // 4) + i_q % SUB_TILE\n'), ('                num_min_larger = tl.zeros((), dtype=tl.uint32)\n                if num_outliers > k:\n                    max_range = max_logit\n                    min_range = outlier_pivot\n', '                num_min_larger = tl.zeros((), dtype=tl.uint32)\n                if num_finite_total <= k:\n                    # All finite logits survive top-k; skip the cutoff search.\n                    k_pivot = -float("inf")\n                elif num_outliers > k:\n                    max_range = max_logit\n                    min_range = outlier_pivot\n'), ('                else:\n                    # If top-k outlier gathering failed, search whole logit space\n                    max_range = max_logit\n                    min_range = min_logit\n                    found_pivot = 0\n', '                else:\n                    # The Gaussian gather under-covered k. Re-gather once at\n                    # a distribution-free pivot, then run the ternary search\n                    # entirely inside the re-gathered buffer (L2-resident,\n                    # replacing the up-to-18 full-vocab DRAM sweeps).\n                    #\n                    # Tier 2 (dense rows): order-statistic pivot (#61998).\n                    # Sample S lanes uniformly across the row and take the\n                    # m-th largest sampled value as the pivot. Unlike the\n                    # Gaussian quantile this makes no distribution\n                    # assumption, so it also covers the skewed rows that\n                    # broke the zeroth pass.\n                    # Tier 3 (sparse rows, e.g. grammar masks): the row\n                    # minimum as pivot, collecting every finite candidate.\n                    # The upstream num_finite_total <= k short-circuit\n                    # guarantees rows reaching here hold >= k finite logits,\n                    # so tier 3 always covers k.\n                    regather_pivot = min_logit\n                    if num_finite_total > 2 * BLOCK_SIZE:\n                        # Uniform whole-row sample: one lane every\n                        # NUM_TILES * SAMPLE_STRIDE vocab entries. This is\n                        # the "SAMPLE_STRIDE positions per tile, tiles\n                        # covering the whole row" lattice collapsed to a\n                        # single stride: lane i lands at i-th lattice point,\n                        # so the sample spreads uniformly over [0, V) with\n                        # no head bias. The last lanes may exceed\n                        # VOCAB_SIZE (~2% of S); they are masked out, which\n                        # only thins the sample and never biases it.\n                        SAMPLE_STRIDE: tl.constexpr = 4\n                        SAMPLE_LANES: tl.constexpr = BLOCK_SIZE // SAMPLE_STRIDE\n                        offs_s = tl.arange(0, SAMPLE_LANES) * (\n                            NUM_TILES * SAMPLE_STRIDE\n                        )\n                        mask_s = offs_s < VOCAB_SIZE\n                        logits_s = tl.load(\n                            LOGITS_ROW + offs_s, mask=mask_s, other=-float("inf")\n                        )\n                        num_finite_s = tl.sum((logits_s > -float("inf")) & mask_s)\n                        # Order-statistic target: each lane represents V/S\n                        # vocab entries, so the m-th largest sampled value\n                        # estimates the (m * V/S)-th largest of the row.\n                        # Targeting 4k entries (m = ceil(4kS/V)) keeps a 4x\n                        # margin over k so sampling noise cannot under-cover\n                        # (#61998 emulation: a 2x margin still fails 3.4% of\n                        # rows at k=64; 4x had zero failures for k=20..1000)\n                        # while the gathered set stays ~4k entries, so the\n                        # buffer search is still a single small tile.\n                        # The floor of 8 keeps the statistic robust at small\n                        # k (a 1-2 element sample order statistic is pure\n                        # noise); the caps at S and at the finite sample\n                        # count degenerate gracefully for huge k and for\n                        # mostly-masked rows.\n                        m_target = tl.cast(\n                            (4 * k * SAMPLE_LANES + VOCAB_SIZE - 1) // VOCAB_SIZE,\n                            tl.int32,\n                        )\n                        m_target = tl.maximum(m_target, 8)\n                        m_target = tl.minimum(m_target, tl.cast(SAMPLE_LANES, tl.int32))\n                        m_target = tl.minimum(m_target, tl.cast(num_finite_s, tl.int32))\n                        if num_finite_s > 0:\n                            # In-register binary search for the m-th largest\n                            # sample value: 12 halvings shrink the bracket to\n                            # ~range/4096; the residual only moves a few\n                            # boundary tokens in or out of the re-gather,\n                            # which the exact ternary search below absorbs.\n                            lo_s = tl.min(\n                                tl.where(\n                                    logits_s > -float("inf"), logits_s, float("inf")\n                                )\n                            )\n                            hi_s = tl.max(logits_s)\n                            for _ in tl.static_range(12):\n                                if hi_s - lo_s > 1e-3:\n                                    mid_s = (lo_s + hi_s) / 2.0\n                                    cnt_s = tl.sum((logits_s > mid_s).to(tl.int32))\n                                    if cnt_s >= m_target:\n                                        lo_s = mid_s\n                                    else:\n                                        hi_s = mid_s\n                            regather_pivot = lo_s\n                    num_outliers = tl.zeros((), dtype=tl.uint32)\n                    for i in range(0, NUM_TILES):\n                        offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n                        mask_n = offs_n < VOCAB_SIZE\n                        logits_blk = tl.load(\n                            LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")\n                        )\n                        fb_mask = (logits_blk > regather_pivot) & mask_n\n                        cumulative_pos = tl.cast(\n                            tl.cumsum(fb_mask) - 1 + num_outliers, tl.int32\n                        )\n                        num_outliers += tl.sum(fb_mask)\n                        write_pos = tl.where(fb_mask, cumulative_pos, -1)\n                        tl.store(BUFFER_ROW + write_pos, logits_blk, mask=fb_mask)\n                    # Safety net: the re-gather above is only statistically\n                    # guaranteed to cover k (an adversarial arrangement of\n                    # values against the sampling lattice can under-cover),\n                    # and the min_logit pivot uses strict `>`, so a row with\n                    # exactly k+1 finite logits and a unique minimum also\n                    # collects only k. In either case, re-gather every\n                    # finite logit: the upstream num_finite_total <= k\n                    # short-circuit guarantees that covers k, so the buffer\n                    # search below is always well-defined. This never fires\n                    # on any distribution measured; it bounds the worst case.\n                    if num_outliers <= k:\n                        regather_pivot = min_logit\n                        num_outliers = tl.zeros((), dtype=tl.uint32)\n                        for i in range(0, NUM_TILES):\n                            offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n                            mask_n = offs_n < VOCAB_SIZE\n                            logits_blk = tl.load(\n                                LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")\n                            )\n                            fb_mask = (logits_blk > -float("inf")) & mask_n\n                            cumulative_pos = tl.cast(\n                                tl.cumsum(fb_mask) - 1 + num_outliers, tl.int32\n                            )\n                            num_outliers += tl.sum(fb_mask)\n                            write_pos = tl.where(fb_mask, cumulative_pos, -1)\n                            tl.store(BUFFER_ROW + write_pos, logits_blk, mask=fb_mask)\n                    max_range = max_logit\n                    # arcagi3 fix (not in the PR): the buffer holds only\n                    # logits > regather_pivot, so keep the search above it\n                    # (as the gather path keeps it above outlier_pivot). From\n                    # min_logit, a pivot below regather_pivot can pass the\n                    # buffer-count test (ties at the buffer minimum) and the\n                    # full-row mask then keeps every logit above that pivot.\n                    min_range = regather_pivot\n                    search_range = tl.cast(num_outliers, tl.int32)\n                    search_iters = tl.cast(\n                        (num_outliers + BLOCK_SIZE_TRUNC - 1) // BLOCK_SIZE_TRUNC,\n                        tl.int32,\n                    )\n                    found_pivot = 0\n'), ('                        # Single fused pass over full vocab (same approach\n                        # as the buffer path above).\n                        for i in range(0, NUM_TILES):\n                            offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n                            mask_n = offs_n < VOCAB_SIZE\n                            logits_blk2 = tl.load(\n                                LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")\n                            )\n', '                        # Ternary search over the re-gathered buffer (L2).\n                        for i in range(0, search_iters):\n                            offs_n = i * BLOCK_SIZE_TRUNC + tl.arange(\n                                0, BLOCK_SIZE_TRUNC\n                            )\n                            mask_n_2 = offs_n < search_range\n                            logits_blk2 = tl.load(\n                                BUFFER_ROW + offs_n, mask=mask_n_2, other=-float("inf")\n                            )\n')]}]},
    {'id': 'pr-62596-fallback', 'default': False, 'why': "pr-62596 without the PR's quarter-sample zeroth pass: the stock tile-0 Gaussian gather, and only the PR's cheaper fallback when it collects <= k (re-gather once at an order-statistic / row-min pivot + safety net, ternary search in the L2 buffer; with our search-bracket fix and vllm#61213's short-circuit). Same edits as pr-62596 minus its first hunk (apply one of the two; both = pr-62596). Synthetic, 88 x 248320 with the lm-head-subset fill, k 20 p .95: healthy batches 250 -> 247 us (never slower than stock, the fallback frequency is stock's), a batch with one fallback row 1098 -> 293 us, all rows falling back 934-1359 -> 361 us. Masks: top-k identical to stock; top-p differs only on boundary ties (the kernel's tie handling, as stock). fi071/port/topk_fix.", 'files': [{'file': 'vllm/v1/sample/ops/topk_topp_triton.py', 'edits': [('                num_min_larger = tl.zeros((), dtype=tl.uint32)\n                if num_outliers > k:\n                    max_range = max_logit\n                    min_range = outlier_pivot\n', '                num_min_larger = tl.zeros((), dtype=tl.uint32)\n                if num_finite_total <= k:\n                    # All finite logits survive top-k; skip the cutoff search.\n                    k_pivot = -float("inf")\n                elif num_outliers > k:\n                    max_range = max_logit\n                    min_range = outlier_pivot\n'), ('                else:\n                    # If top-k outlier gathering failed, search whole logit space\n                    max_range = max_logit\n                    min_range = min_logit\n                    found_pivot = 0\n', '                else:\n                    # The Gaussian gather under-covered k. Re-gather once at\n                    # a distribution-free pivot, then run the ternary search\n                    # entirely inside the re-gathered buffer (L2-resident,\n                    # replacing the up-to-18 full-vocab DRAM sweeps).\n                    #\n                    # Tier 2 (dense rows): order-statistic pivot (#61998).\n                    # Sample S lanes uniformly across the row and take the\n                    # m-th largest sampled value as the pivot. Unlike the\n                    # Gaussian quantile this makes no distribution\n                    # assumption, so it also covers the skewed rows that\n                    # broke the zeroth pass.\n                    # Tier 3 (sparse rows, e.g. grammar masks): the row\n                    # minimum as pivot, collecting every finite candidate.\n                    # The upstream num_finite_total <= k short-circuit\n                    # guarantees rows reaching here hold >= k finite logits,\n                    # so tier 3 always covers k.\n                    regather_pivot = min_logit\n                    if num_finite_total > 2 * BLOCK_SIZE:\n                        # Uniform whole-row sample: one lane every\n                        # NUM_TILES * SAMPLE_STRIDE vocab entries. This is\n                        # the "SAMPLE_STRIDE positions per tile, tiles\n                        # covering the whole row" lattice collapsed to a\n                        # single stride: lane i lands at i-th lattice point,\n                        # so the sample spreads uniformly over [0, V) with\n                        # no head bias. The last lanes may exceed\n                        # VOCAB_SIZE (~2% of S); they are masked out, which\n                        # only thins the sample and never biases it.\n                        SAMPLE_STRIDE: tl.constexpr = 4\n                        SAMPLE_LANES: tl.constexpr = BLOCK_SIZE // SAMPLE_STRIDE\n                        offs_s = tl.arange(0, SAMPLE_LANES) * (\n                            NUM_TILES * SAMPLE_STRIDE\n                        )\n                        mask_s = offs_s < VOCAB_SIZE\n                        logits_s = tl.load(\n                            LOGITS_ROW + offs_s, mask=mask_s, other=-float("inf")\n                        )\n                        num_finite_s = tl.sum((logits_s > -float("inf")) & mask_s)\n                        # Order-statistic target: each lane represents V/S\n                        # vocab entries, so the m-th largest sampled value\n                        # estimates the (m * V/S)-th largest of the row.\n                        # Targeting 4k entries (m = ceil(4kS/V)) keeps a 4x\n                        # margin over k so sampling noise cannot under-cover\n                        # (#61998 emulation: a 2x margin still fails 3.4% of\n                        # rows at k=64; 4x had zero failures for k=20..1000)\n                        # while the gathered set stays ~4k entries, so the\n                        # buffer search is still a single small tile.\n                        # The floor of 8 keeps the statistic robust at small\n                        # k (a 1-2 element sample order statistic is pure\n                        # noise); the caps at S and at the finite sample\n                        # count degenerate gracefully for huge k and for\n                        # mostly-masked rows.\n                        m_target = tl.cast(\n                            (4 * k * SAMPLE_LANES + VOCAB_SIZE - 1) // VOCAB_SIZE,\n                            tl.int32,\n                        )\n                        m_target = tl.maximum(m_target, 8)\n                        m_target = tl.minimum(m_target, tl.cast(SAMPLE_LANES, tl.int32))\n                        m_target = tl.minimum(m_target, tl.cast(num_finite_s, tl.int32))\n                        if num_finite_s > 0:\n                            # In-register binary search for the m-th largest\n                            # sample value: 12 halvings shrink the bracket to\n                            # ~range/4096; the residual only moves a few\n                            # boundary tokens in or out of the re-gather,\n                            # which the exact ternary search below absorbs.\n                            lo_s = tl.min(\n                                tl.where(\n                                    logits_s > -float("inf"), logits_s, float("inf")\n                                )\n                            )\n                            hi_s = tl.max(logits_s)\n                            for _ in tl.static_range(12):\n                                if hi_s - lo_s > 1e-3:\n                                    mid_s = (lo_s + hi_s) / 2.0\n                                    cnt_s = tl.sum((logits_s > mid_s).to(tl.int32))\n                                    if cnt_s >= m_target:\n                                        lo_s = mid_s\n                                    else:\n                                        hi_s = mid_s\n                            regather_pivot = lo_s\n                    num_outliers = tl.zeros((), dtype=tl.uint32)\n                    for i in range(0, NUM_TILES):\n                        offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n                        mask_n = offs_n < VOCAB_SIZE\n                        logits_blk = tl.load(\n                            LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")\n                        )\n                        fb_mask = (logits_blk > regather_pivot) & mask_n\n                        cumulative_pos = tl.cast(\n                            tl.cumsum(fb_mask) - 1 + num_outliers, tl.int32\n                        )\n                        num_outliers += tl.sum(fb_mask)\n                        write_pos = tl.where(fb_mask, cumulative_pos, -1)\n                        tl.store(BUFFER_ROW + write_pos, logits_blk, mask=fb_mask)\n                    # Safety net: the re-gather above is only statistically\n                    # guaranteed to cover k (an adversarial arrangement of\n                    # values against the sampling lattice can under-cover),\n                    # and the min_logit pivot uses strict `>`, so a row with\n                    # exactly k+1 finite logits and a unique minimum also\n                    # collects only k. In either case, re-gather every\n                    # finite logit: the upstream num_finite_total <= k\n                    # short-circuit guarantees that covers k, so the buffer\n                    # search below is always well-defined. This never fires\n                    # on any distribution measured; it bounds the worst case.\n                    if num_outliers <= k:\n                        regather_pivot = min_logit\n                        num_outliers = tl.zeros((), dtype=tl.uint32)\n                        for i in range(0, NUM_TILES):\n                            offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n                            mask_n = offs_n < VOCAB_SIZE\n                            logits_blk = tl.load(\n                                LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")\n                            )\n                            fb_mask = (logits_blk > -float("inf")) & mask_n\n                            cumulative_pos = tl.cast(\n                                tl.cumsum(fb_mask) - 1 + num_outliers, tl.int32\n                            )\n                            num_outliers += tl.sum(fb_mask)\n                            write_pos = tl.where(fb_mask, cumulative_pos, -1)\n                            tl.store(BUFFER_ROW + write_pos, logits_blk, mask=fb_mask)\n                    max_range = max_logit\n                    # arcagi3 fix (not in the PR): the buffer holds only\n                    # logits > regather_pivot, so keep the search above it\n                    # (as the gather path keeps it above outlier_pivot). From\n                    # min_logit, a pivot below regather_pivot can pass the\n                    # buffer-count test (ties at the buffer minimum) and the\n                    # full-row mask then keeps every logit above that pivot.\n                    min_range = regather_pivot\n                    search_range = tl.cast(num_outliers, tl.int32)\n                    search_iters = tl.cast(\n                        (num_outliers + BLOCK_SIZE_TRUNC - 1) // BLOCK_SIZE_TRUNC,\n                        tl.int32,\n                    )\n                    found_pivot = 0\n'), ('                        # Single fused pass over full vocab (same approach\n                        # as the buffer path above).\n                        for i in range(0, NUM_TILES):\n                            offs_n = i * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n                            mask_n = offs_n < VOCAB_SIZE\n                            logits_blk2 = tl.load(\n                                LOGITS_ROW + offs_n, mask=mask_n, other=-float("inf")\n                            )\n', '                        # Ternary search over the re-gathered buffer (L2).\n                        for i in range(0, search_iters):\n                            offs_n = i * BLOCK_SIZE_TRUNC + tl.arange(\n                                0, BLOCK_SIZE_TRUNC\n                            )\n                            mask_n_2 = offs_n < search_range\n                            logits_blk2 = tl.load(\n                                BUFFER_ROW + offs_n, mask=mask_n_2, other=-float("inf")\n                            )\n')]}]},
    {'id': 'pr-59528', 'default': False, 'why': "vllm#59528 (merged 2026-10-08, after our e9757321 base): keep the Qwen4 QSA circular ring out of the null block. Block 0 is the shared null block; dummy / padding / graph-capture rows sit on it, and the ring slot mappings (torch circular_qsa_slot_mapping, Triton _build_qsa_metadata_kernel) kept block >= 0, so those rows wrote ring entries into block 0. Now > 0: their tokens map to PAD. Converted hunk by hunk (the PR's GLM-5.3 kpool-tail hunks in mla/indexer.py left out). Test: fi071/port/topk_fix/test_qsa_null_block.py.", 'files': [{'file': 'vllm/models/qwen4_exp/common/qsa_cache.py', 'edits': [('        physical_blocks = block_table[safe_requests, 0].long()\n        valid &= physical_blocks >= 0\n', '        physical_blocks = block_table[safe_requests, 0].long()\n        # Dummy and padding requests own no ring and sit on the null block,\n        # which must never be written.\n        valid &= physical_blocks > 0\n'), ('            other=-1,\n        )\n        valid &= physical_block >= 0\n        slot = physical_block * circular_buffer_size + (\n', '            other=-1,\n        )\n        # Dummy and padding requests own no ring and sit on the null block.\n        valid &= physical_block > 0\n        slot = physical_block * circular_buffer_size + (\n')]}]},
    {'id': 'gdn-verify-mma', 'default': False, 'requires': ['gdn-deferred-commit'], 'why': "The deferred-commit RecoverSSM verify as a CUDA kernel (VLLM_ARC3_GDN_VERIFY_MMA=1; port/gdn_mma/gdn_mma.cu embedded): TensorRT-LLM PR #20815's GDN verify adapted to our DEFER records (fp32 history of <= 8 entries, double-buffered keys, flush when length + window > 8, raw bf16 output, no gated norm). The state after history and window in closed form: one bf16 m16n8k16 MMA chain over the raw state for h0 . [k_t, q_t], fp32 history products, a 4x4 forward substitution per value row - no sequential per-token reductions. Microbenchmark (SM120, 22 rows, ~1/3 flushing): 48.5 -> 34.8 us per layer with cold L2 (at the DRAM floor), 40.4 -> 18.8 us warm. Not bit-exact vs the Triton verify (no intermediate bf16 rounding of the replayed state, other summation order): fp32-level vs fp64 (port/gdn_mma/test_gdn_mma.py). The op loads at model construction from $VLLM_ARC3_GDN_VERIFY_MMA_SO (prebuilt; no nvcc needed, e.g. Kaggle) or a JIT nvcc build cached by source hash; without either, or for shapes it does not cover, the Triton verify runs.", 'files': [{'file': 'vllm/model_executor/layers/mamba/ops/arc3_gdn_recoverssm.py', 'edits': [('__all__ = [\n', '# ---------------------------------------------------------------------------------------------------------------\n# arcagi3 runtime_patches gdn-verify-mma: the DEFER verify as a CUDA kernel (VLLM_ARC3_GDN_VERIFY_MMA=1)\n\nARC3_GDN_VERIFY_MMA = _arc3_os.environ.get("VLLM_ARC3_GDN_VERIFY_MMA", "0") == "1"\n_ARC3_MMA = [None]  # the loaded op; False when unavailable (the Triton verify runs)\n_ARC3_MMA_SOURCE = r\'\'\'// gdn_mma.cu: CUDA drop-in for the ARC3 GDN RecoverSSM DEFER verify (_gdn_recoverssm_verify_kernel with hist=).\n//\n// Adapted from TensorRT-LLM PR #20815 (gdnVerifyKernels.cu): one CTA per (batch row, value head), 4 warps, warp w\n// owns value rows [32 w, 32 w + 32). Instead of replaying the deferred history and the window token by token, the\n// state after history and window is written in closed form,\n//     h_n = e^{Dtot} h0 + sum_j e^{D_j} c_j k_j^T            (D_j = sum of the history log-decays after entry j)\n//     e^{G_t} h_n k_t, h^{(t)} q_t                             (G_t = window log-decay prefix)\n// so the state is touched once: h0 [V, K] (raw bf16) x [k_0..k_3, q_0..q_3] (raw bf16, normalized afterwards in\n// fp32) is one m16n8k16 BF16 MMA chain per 16 rows (exact products, fp32 accumulation). History products (fp32 keys\n// and corrections) run in fp32 on CUDA cores; the window corrections are a 4x4 forward substitution per value row.\n//\n// Same inputs, outputs, record layout and flush semantics as the Triton DEFER verify: records at w_off (0 on flush,\n// else the history length), this step\'s keys into the other key buffer on flush, the replayed state stored on flush.\n// Differences: no intermediate bf16 rounding of the replayed state (round flags are not read), and a different\n// summation order. Requires K = V = 128, history size <= 8, at most 4 tokens per row (MTP3 decode).\n#include <torch/library.h>\n#include <ATen/ATen.h>\n#include <c10/cuda/CUDAStream.h>\n#include <c10/cuda/CUDAException.h>\n#include <c10/cuda/CUDAGuard.h>\n#include <cuda_bf16.h>\n#include <cuda_runtime.h>\n\n#include <cstdint>\n\nnamespace gdnmma {\n\nconstexpr int kDim = 128;\nconstexpr int kMaxHist = 8;\nconstexpr int kMaxT = 4;\nconstexpr int kWarps = 4;\nconstexpr int kThreads = kWarps * 32;\nconstexpr unsigned kFull = 0xffffffffu;\nconstexpr int kKhStride = kDim + 4;  // padded fp32 rows: 8 rows of one column hit 8 different 16-byte bank groups\n\nstruct Params {\n    const void* A_log;\n    const void* dt_bias;\n    const void* a;\n    const void* b;\n    const uint16_t* q;\n    const uint16_t* k;\n    const uint16_t* v;\n    uint16_t* o;\n    uint16_t* state;\n    const int32_t* cu_seqlens;\n    const void* state_indices;\n    float* corr;  // [slots, HV, N, V]\n    float* key;   // [slots, 2, H, N, K]\n    float* gate;  // [slots, HV, N]\n    const int32_t* length;\n    const int32_t* parity;\n    const int32_t* row_slot;\n    const void* request_indices;\n    int64_t sq, sk, sv, sa, sb, so;  // token strides (elements)\n    int64_t state_block_stride;\n    int64_t sidx_stride;\n    float scale;\n    int H, HV, hist, record_rows;\n    int alog_bf16, dtb_bf16, ab_bf16, sidx_i64, ridx_mode;  // ridx_mode: 0 none, 1 int32, 2 int64\n};\n\n__device__ __forceinline__ float bf_lo(uint32_t x) { return __uint_as_float(x << 16); }\n__device__ __forceinline__ float bf_hi(uint32_t x) { return __uint_as_float(x & 0xffff0000u); }\n__device__ __forceinline__ float bf1(uint16_t x) { return __uint_as_float(static_cast<uint32_t>(x) << 16); }\n\n__device__ __forceinline__ uint16_t f2bf(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }\n\n__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {\n    uint32_t r;\n    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));\n    return r;\n}\n\n__device__ __forceinline__ uint32_t word(uint4 const& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }\n\n__device__ __forceinline__ uint4 ld16(const void* p) { return *static_cast<const uint4*>(p); }\n__device__ __forceinline__ void st16(void* p, uint4 v) { *static_cast<uint4*>(p) = v; }\n\n__device__ __forceinline__ float ld_scalar(const void* p, int64_t i, int is_bf16) {\n    return is_bf16 ? bf1(static_cast<const uint16_t*>(p)[i]) : static_cast<const float*>(p)[i];\n}\n\n__device__ __forceinline__ int64_t ld_index(const void* p, int64_t i, int is_i64) {\n    return is_i64 ? static_cast<const int64_t*>(p)[i] : static_cast<int64_t>(static_cast<const int32_t*>(p)[i]);\n}\n\n__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,\n                                         uint32_t b0, uint32_t b1) {\n    asm volatile(\n        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "\n        "{%0,%1,%2,%3};"\n        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])\n        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n\n__device__ __forceinline__ float sel4(int i, float a, float b, float c, float d) {\n    return i == 0 ? a : i == 1 ? b : i == 2 ? c : d;\n}\n\n// Lane layout (as TRT): lane = 4 r + q. Value rows of the lane: v(m, h) = 32 warp + 16 m + 8 h + r; the lane holds\n// columns [32 c + 8 q, 32 c + 8 q + 8) of them in chunk c. MMA B columns n = r: x_n = raw k of token n (n < 4) or raw\n// q of token n - 4 (n >= 4). C fragment: S[m][2 h + e] = h0[v(m, h)] . x_{2 q + e}.\n#ifndef GDN_MMA_MINB\n#define GDN_MMA_MINB 3\n#endif\n__global__ void __launch_bounds__(kThreads, GDN_MMA_MINB) verify_kernel(const Params p) {\n    __shared__ __align__(16) float sC[kMaxHist][kDim];       // history corrections of this value head\n    __shared__ __align__(16) float sKH[kMaxHist][kKhStride];  // history keys of the key head\n    __shared__ float sW[kMaxHist][8];                         // e^{G_t + D_j} inv_x (k_j . x_raw)\n    __shared__ float sFac[8];                                 // e^{G_t + Dtot} inv_x\n    __shared__ float sA[kMaxT][kMaxT];                        // e^{G_t - G_s} (k_s . k_t), s < t (normalized)\n    __shared__ float sQ[kMaxT][kMaxT];                        // e^{G_t - G_s} (k_s . q_t), s <= t (normalized, scaled)\n    __shared__ float sBeta[kMaxT];\n    __shared__ float sED[kMaxHist + 1];                       // e^{D_j}; [kMaxHist] = e^{Dtot}\n\n    const int HV = p.HV;\n    const int row = blockIdx.x / HV;\n    const int hv = blockIdx.x - row * HV;\n    const int group = HV / p.H;\n    const int hk = hv / group;\n    const int tid = threadIdx.x;\n    const int warp = tid >> 5;\n    const int lane = tid & 31;\n    const int r = lane >> 2;\n    const int q = lane & 3;\n    const int vb = warp * 32;\n    const int v_own = vb + 16 * (q >> 1) + 8 * (q & 1) + r;  // the value row this lane solves\n\n    // row metadata, all independent loads issued together\n    const int bos = p.cu_seqlens[row];\n    const int eos = p.cu_seqlens[row + 1];\n    const int64_t sidx = ld_index(p.state_indices, static_cast<int64_t>(row) * p.sidx_stride, p.sidx_i64);\n    const int64_t brow = p.ridx_mode ? ld_index(p.request_indices, row, p.ridx_mode == 2) : row;\n    int T = eos - bos;\n    if (T <= 0) return;\n    T = T < kMaxT ? T : kMaxT;  // the launcher only runs rows of at most kMaxT tokens (decode windows)\n    uint16_t* op = p.o + static_cast<int64_t>(bos) * p.so + hv * kDim + v_own;\n    if (sidx <= 0 || row >= p.record_rows) {\n        for (int t = 0; t < T; ++t) op[t * p.so] = 0;\n        return;\n    }\n\n    // ---- loads: the state first (depends on the state index only), then the window, then the history\n    uint16_t* sp = p.state + sidx * p.state_block_stride + static_cast<int64_t>(hv) * kDim * kDim;\n    uint4 Hs[2][2][4];\n#pragma unroll\n    for (int m = 0; m < 2; ++m)\n#pragma unroll\n        for (int h = 0; h < 2; ++h)\n#pragma unroll\n            for (int c = 0; c < 4; ++c) Hs[m][h][c] = ld16(sp + (vb + 16 * m + 8 * h + r) * kDim + 32 * c + 8 * q);\n\n    const int tok = r & 3;\n    const bool xok = tok < T;\n    const uint16_t* xp = (r < 4) ? p.k + static_cast<int64_t>(bos + tok) * p.sk + hk * kDim\n                                 : p.q + static_cast<int64_t>(bos + tok) * p.sq + hk * kDim;\n    uint4 XR[4];\n#pragma unroll\n    for (int c = 0; c < 4; ++c) XR[c] = xok ? ld16(xp + 32 * c + 8 * q) : make_uint4(0u, 0u, 0u, 0u);\n    float vv[kMaxT];\n#pragma unroll\n    for (int t = 0; t < kMaxT; ++t)\n        vv[t] = t < T ? bf1(p.v[static_cast<int64_t>(bos + t) * p.sv + hv * kDim + v_own]) : 0.f;\n    float ga = 0.f, gb = 0.f;\n    if (lane < T) {\n        ga = ld_scalar(p.a, static_cast<int64_t>(bos + lane) * p.sa + hv, p.ab_bf16);\n        gb = ld_scalar(p.b, static_cast<int64_t>(bos + lane) * p.sb + hv, p.ab_bf16);\n    }\n    const float A_log = ld_scalar(p.A_log, hv, p.alog_bf16);\n    const float dtb = ld_scalar(p.dt_bias, hv, p.dtb_bf16);\n\n    const int64_t slot = p.row_slot[brow];\n    const int N = p.hist;\n    const int n = min(max(p.length[slot], 0), N);  // (a corrupt length must not index past the smem history)\n    const bool flush = n + T > N;\n    const int w_off = flush ? 0 : n;\n    const int kbuf = p.parity[slot];\n    const int kwbuf = flush ? 1 - kbuf : kbuf;\n    const float* cbase = p.corr + ((slot * HV + hv) * N) * kDim;\n    const float* kbase = p.key + (((slot * 2 + kbuf) * p.H + hk) * N) * kDim;\n#pragma unroll\n    for (int it = 0; it < 2; ++it) {\n        const int i = tid + it * kThreads;  // float4 index over [8 rows][32 float4]\n        const int j = i >> 5;\n        const int c4 = i & 31;\n        if (j < n) {\n            const float4 cv = *reinterpret_cast<const float4*>(cbase + j * kDim + 4 * c4);\n            const float4 kv = *reinterpret_cast<const float4*>(kbase + j * kDim + 4 * c4);\n            *reinterpret_cast<float4*>(&sC[j][4 * c4]) = cv;\n            *reinterpret_cast<float4*>(&sKH[j][4 * c4]) = kv;\n        }\n    }\n    const float gh = lane < n ? p.gate[(slot * HV + hv) * N + lane] : 0.f;\n\n    // ---- gates (lane t < T), window prefix G_t (lanes 0..3), history suffix D_j (lanes 0..7); every warp\n    float gam = 0.f, beta = 0.f;\n    if (lane < T) {\n        const float x = ga + dtb;\n        const float spl = x <= 20.f ? log1pf(expf(x)) : x;\n        gam = -expf(A_log) * spl;\n        beta = 1.f / (1.f + expf(-gb));\n    }\n    float G = gam;\n#pragma unroll\n    for (int d = 1; d < 4; d <<= 1) {\n        const float o = __shfl_up_sync(kFull, G, d);\n        if (lane >= d) G += o;\n    }\n    float D = __shfl_down_sync(kFull, gh, 1);  // g_{j+1}\n    if (lane >= kMaxHist - 1) D = 0.f;\n#pragma unroll\n    for (int d = 1; d < kMaxHist; d <<= 1) {\n        const float o = __shfl_down_sync(kFull, D, d);\n        if (lane + d < kMaxHist) D += o;\n    }\n    const float Dtot = __shfl_sync(kFull, D, 0) + __shfl_sync(kFull, gh, 0);\n\n    // ---- norms of the raw window rows (fp32, exact squares of bf16)\n    float ss = 0.f;\n#pragma unroll\n    for (int c = 0; c < 4; ++c)\n#pragma unroll\n        for (int w = 0; w < 4; ++w) {\n            const uint32_t x = word(XR[c], w);\n            ss = fmaf(bf_lo(x), bf_lo(x), ss);\n            ss = fmaf(bf_hi(x), bf_hi(x), ss);\n        }\n    ss += __shfl_xor_sync(kFull, ss, 1);\n    ss += __shfl_xor_sync(kFull, ss, 2);\n    const float inv = (r < 4 ? 1.f : p.scale) / sqrtf(ss + 1e-6f);  // lane (r, q): 1/|k_r| or scale/|q_{r-4}|\n\n    // ---- state products h0 . x_n (raw), all warps. (GDN_MMA_CHAINS = 2: two MMA accumulation chains (k-steps e = 0 / 1)\n    // added in fp32; measured: no accuracy change vs fp64, so one chain.)\n#ifndef GDN_MMA_CHAINS\n#define GDN_MMA_CHAINS 1\n#endif\n    float S[2][4];\n#pragma unroll\n    for (int m = 0; m < 2; ++m) {\n        float S1[4] = {0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n        for (int i = 0; i < 4; ++i) S[m][i] = 0.f;\n#pragma unroll\n        for (int c = 0; c < 4; ++c)\n#pragma unroll\n            for (int e = 0; e < 2; ++e)\n                mma16816((GDN_MMA_CHAINS == 2 && e) ? S1 : S[m], word(Hs[m][0][c], 2 * e), word(Hs[m][1][c], 2 * e),\n                         word(Hs[m][0][c], 2 * e + 1), word(Hs[m][1][c], 2 * e + 1), word(XR[c], 2 * e),\n                         word(XR[c], 2 * e + 1));\n#pragma unroll\n        for (int i = 0; i < 4; ++i) S[m][i] += S1[i];\n    }\n\n    // ---- warp 0: window Gram (MMA on the raw rows), the CTA\'s scalar tables\n    if (warp == 0) {\n        float Gm[4] = {0.f, 0.f, 0.f, 0.f};  // lane (r, q): x_r . x_{2q}, x_r . x_{2q+1}\n#pragma unroll\n        for (int c = 0; c < 4; ++c)\n#pragma unroll\n            for (int e = 0; e < 2; ++e)\n                mma16816(Gm, word(XR[c], 2 * e), 0u, word(XR[c], 2 * e + 1), 0u, word(XR[c], 2 * e),\n                         word(XR[c], 2 * e + 1));\n        float g4[kMaxT];\n#pragma unroll\n        for (int t = 0; t < kMaxT; ++t) g4[t] = __shfl_sync(kFull, gam, t);\n        const float inv0 = __shfl_sync(kFull, inv, 4 * (2 * q));\n        const float inv1 = __shfl_sync(kFull, inv, 4 * (2 * q + 1));\n#pragma unroll\n        for (int e = 0; e < 2; ++e) {\n            const int nn = 2 * q + e;  // column (k_s for nn < 4)\n            if (nn < 4) {\n                const int s = nn;\n                const int t = r & 3;\n                float dg = 0.f;  // G_t - G_s as a direct sum (no cancellation)\n#pragma unroll\n                for (int i = 0; i < kMaxT; ++i)\n                    if (i > s && i <= t) dg += g4[i];\n                const float val = Gm[e] * inv * (e ? inv1 : inv0) * expf(dg);\n                if (r < 4) {\n                    if (s < t) sA[t][s] = val;\n                } else {\n                    if (s <= t) sQ[t][s] = val;\n                }\n            }\n        }\n        const float Gr = __shfl_sync(kFull, G, r & 3);\n        if (q == 0) sFac[r] = expf(Gr + Dtot) * inv;\n        if (lane < kMaxT) sBeta[lane] = beta;\n        if (lane < kMaxHist) sED[lane] = expf(D);\n        if (lane == kMaxHist) sED[kMaxHist] = expf(Dtot);\n    } else if (warp == 1 && (hv % group) == 0 && xok && r < 4) {\n        // key records (one value head per key head): normalized fp32 keys of this step into the write buffer\n        float* kp = p.key + ((((slot * 2 + kwbuf) * p.H + hk) * N) + w_off + r) * kDim;\n#pragma unroll\n        for (int c = 0; c < 4; ++c) {\n            const uint4 x = XR[c];\n            *reinterpret_cast<float4*>(kp + 32 * c + 8 * q) =\n                make_float4(bf_lo(x.x) * inv, bf_hi(x.x) * inv, bf_lo(x.y) * inv, bf_hi(x.y) * inv);\n            *reinterpret_cast<float4*>(kp + 32 * c + 8 * q + 4) =\n                make_float4(bf_lo(x.z) * inv, bf_hi(x.z) * inv, bf_lo(x.w) * inv, bf_hi(x.w) * inv);\n        }\n    }\n    __syncthreads();  // sC, sKH, tables; every warp has read the history gates and corrections\n    // gate records: this step\'s per-token log-decays (on flush over history entries read above)\n    if (warp == 0 && lane < T) p.gate[(slot * HV + hv) * N + w_off + lane] = gam;\n\n    // ---- history products: warp w takes history entries 2 w, 2 w + 1 (fp32 keys x raw window rows)\n    if (n > 0) {\n        const float Gr = __shfl_sync(kFull, G, r & 3);\n#pragma unroll\n        for (int jj = 0; jj < 2; ++jj) {\n            const int j = 2 * warp + jj;\n            const float Dj = __shfl_sync(kFull, D, j);\n            if (j < n) {\n                float acc0 = 0.f, acc1 = 0.f;\n#pragma unroll\n                for (int c = 0; c < 4; ++c) {\n                    const float4 k0 = *reinterpret_cast<const float4*>(&sKH[j][32 * c + 8 * q]);\n                    const float4 k1 = *reinterpret_cast<const float4*>(&sKH[j][32 * c + 8 * q + 4]);\n                    const uint4 x = XR[c];\n                    acc0 = fmaf(bf_lo(x.x), k0.x, acc0);\n                    acc1 = fmaf(bf_hi(x.x), k0.y, acc1);\n                    acc0 = fmaf(bf_lo(x.y), k0.z, acc0);\n                    acc1 = fmaf(bf_hi(x.y), k0.w, acc1);\n                    acc0 = fmaf(bf_lo(x.z), k1.x, acc0);\n                    acc1 = fmaf(bf_hi(x.z), k1.y, acc1);\n                    acc0 = fmaf(bf_lo(x.w), k1.z, acc0);\n                    acc1 = fmaf(bf_hi(x.w), k1.w, acc1);\n                }\n                float acc = acc0 + acc1;\n                acc += __shfl_xor_sync(kFull, acc, 1);\n                acc += __shfl_xor_sync(kFull, acc, 2);\n                if (q == 0) sW[j][r] = expf(Gr + Dj) * inv * acc;\n            }\n        }\n        __syncthreads();\n    }\n\n    // ---- per value row: gather the row\'s 8 state products (quad transpose), forward substitution, outputs\n    float got[4][2];\n#pragma unroll\n    for (int d = 0; d < 4; ++d) {\n        const int send = q ^ d;  // the row index (m, h) = (send >> 1, send & 1) lane q ^ d solves\n        const float s0 = sel4(send, S[0][0], S[0][2], S[1][0], S[1][2]);\n        const float s1 = sel4(send, S[0][1], S[0][3], S[1][1], S[1][3]);\n        got[d][0] = d ? __shfl_xor_sync(kFull, s0, d) : s0;\n        got[d][1] = d ? __shfl_xor_sync(kFull, s1, d) : s1;\n    }\n    float P[8];\n#pragma unroll\n    for (int x = 0; x < 8; ++x) {\n        const int d = (x >> 1) ^ q;  // columns 2 (q ^ d) + e came in step d\n        P[x] = sFac[x] * sel4(d, got[0][x & 1], got[1][x & 1], got[2][x & 1], got[3][x & 1]);\n    }\n    for (int j = 0; j < n; ++j) {\n        const float cj = sC[j][v_own];\n#pragma unroll\n        for (int x = 0; x < 8; ++x) P[x] = fmaf(cj, sW[j][x], P[x]);\n    }\n    float u[kMaxT];\n    float* cp = p.corr + ((slot * HV + hv) * N + w_off) * kDim + v_own;\n#pragma unroll\n    for (int t = 0; t < kMaxT; ++t) {\n        float acc = vv[t] - P[t];\n#pragma unroll\n        for (int s = 0; s < t; ++s) acc = fmaf(-sA[t][s], u[s], acc);\n        u[t] = sBeta[t < T ? t : 0] * acc;\n        if (t < T) {\n            float o = P[4 + t];\n#pragma unroll\n            for (int s = 0; s <= t; ++s) o = fmaf(sQ[t][s], u[s], o);\n            op[t * p.so] = f2bf(o);\n            cp[t * kDim] = u[t];\n        }\n    }\n\n    // ---- flush: store the replayed state h_n = e^{Dtot} h0 + sum_j e^{D_j} c_j k_j^T (bf16)\n    if (flush && n > 0) {\n        const float eD = sED[kMaxHist];\n        // e^{D_j} c_j[v] in place (each lane its own row, read by its quad below)\n        for (int j = 0; j < n; ++j) sC[j][v_own] *= sED[j];\n        __syncwarp();\n#pragma unroll\n        for (int c = 0; c < 4; ++c) {\n            float acc[4][8];\n#pragma unroll\n            for (int rho = 0; rho < 4; ++rho) {\n                const uint4 hw = Hs[rho >> 1][rho & 1][c];\n                acc[rho][0] = bf_lo(hw.x) * eD;\n                acc[rho][1] = bf_hi(hw.x) * eD;\n                acc[rho][2] = bf_lo(hw.y) * eD;\n                acc[rho][3] = bf_hi(hw.y) * eD;\n                acc[rho][4] = bf_lo(hw.z) * eD;\n                acc[rho][5] = bf_hi(hw.z) * eD;\n                acc[rho][6] = bf_lo(hw.w) * eD;\n                acc[rho][7] = bf_hi(hw.w) * eD;\n            }\n#pragma unroll\n            for (int j = 0; j < kMaxHist; ++j) {\n                if (j < n) {\n                    const float4 k0 = *reinterpret_cast<const float4*>(&sKH[j][32 * c + 8 * q]);\n                    const float4 k1 = *reinterpret_cast<const float4*>(&sKH[j][32 * c + 8 * q + 4]);\n#pragma unroll\n                    for (int rho = 0; rho < 4; ++rho) {\n                        const float cj = sC[j][vb + 16 * (rho >> 1) + 8 * (rho & 1) + r];\n                        acc[rho][0] = fmaf(cj, k0.x, acc[rho][0]);\n                        acc[rho][1] = fmaf(cj, k0.y, acc[rho][1]);\n                        acc[rho][2] = fmaf(cj, k0.z, acc[rho][2]);\n                        acc[rho][3] = fmaf(cj, k0.w, acc[rho][3]);\n                        acc[rho][4] = fmaf(cj, k1.x, acc[rho][4]);\n                        acc[rho][5] = fmaf(cj, k1.y, acc[rho][5]);\n                        acc[rho][6] = fmaf(cj, k1.z, acc[rho][6]);\n                        acc[rho][7] = fmaf(cj, k1.w, acc[rho][7]);\n                    }\n                }\n            }\n#pragma unroll\n            for (int rho = 0; rho < 4; ++rho) {\n                const int v = vb + 16 * (rho >> 1) + 8 * (rho & 1) + r;\n                st16(sp + v * kDim + 32 * c + 8 * q,\n                     make_uint4(pack_bf2(acc[rho][0], acc[rho][1]), pack_bf2(acc[rho][2], acc[rho][3]),\n                                pack_bf2(acc[rho][4], acc[rho][5]), pack_bf2(acc[rho][6], acc[rho][7])));\n            }\n        }\n    }\n}\n\nint dtype_flag_float(const at::Tensor& t, const char* name) {\n    if (t.scalar_type() == at::kBFloat16) return 1;\n    TORCH_CHECK(t.scalar_type() == at::kFloat, name, " must be float32 or bfloat16");\n    return 0;\n}\n\nint dtype_flag_index(const at::Tensor& t, const char* name) {\n    if (t.scalar_type() == at::kLong) return 1;\n    TORCH_CHECK(t.scalar_type() == at::kInt, name, " must be int32 or int64");\n    return 0;\n}\n\n// q, k [1, tokens, H, 128] bf16, v [1, tokens, HV, 128] bf16, o like v (token rows may be strided, heads\n// contiguous); a, b [tokens, HV]; state [blocks, HV, 128, 128] bf16; history tensors as GDNDeferHistory.\nvoid verify(const at::Tensor& A_log, const at::Tensor& a, const at::Tensor& b, const at::Tensor& dt_bias,\n            const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor o, at::Tensor state,\n            const at::Tensor& cu_seqlens, const at::Tensor& state_indices, at::Tensor correction, at::Tensor key,\n            at::Tensor gate, const at::Tensor& length, const at::Tensor& parity, const at::Tensor& row_slot,\n            const c10::optional<at::Tensor>& request_indices, double scale) {\n    const int64_t num_rows = state_indices.size(0);\n    if (num_rows == 0 || q.size(1) == 0) return;\n    const int H = static_cast<int>(q.size(2));\n    const int HV = static_cast<int>(v.size(2));\n    TORCH_CHECK(q.size(3) == kDim && v.size(3) == kDim, "gdn_mma: head dims must be 128");\n    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&\n                    v.scalar_type() == at::kBFloat16 && o.scalar_type() == at::kBFloat16 &&\n                    state.scalar_type() == at::kBFloat16,\n                "gdn_mma: q, k, v, o, state must be bfloat16");\n    TORCH_CHECK(q.stride(3) == 1 && q.stride(2) == kDim && k.stride(3) == 1 && k.stride(2) == kDim &&\n                    v.stride(3) == 1 && v.stride(2) == kDim && o.stride(3) == 1 && o.stride(2) == kDim,\n                "gdn_mma: heads must be contiguous");\n    TORCH_CHECK(q.stride(1) % 8 == 0 && k.stride(1) % 8 == 0, "gdn_mma: q/k token rows must be 16-byte aligned");\n    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&\n                    reinterpret_cast<uintptr_t>(k.data_ptr()) % 16 == 0 &&\n                    reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0,\n                "gdn_mma: q/k/state must be 16-byte aligned");\n    TORCH_CHECK(state.stride(3) == 1 && state.stride(2) == kDim && state.stride(1) == kDim * kDim &&\n                    state.stride(0) % 8 == 0,\n                "gdn_mma: state heads must be contiguous");\n    TORCH_CHECK(a.stride(1) == 1 && b.stride(1) == 1 && a.scalar_type() == b.scalar_type(),\n                "gdn_mma: a/b heads must be contiguous, same dtype");\n    TORCH_CHECK(correction.is_contiguous() && key.is_contiguous() && gate.is_contiguous() &&\n                    correction.scalar_type() == at::kFloat && key.scalar_type() == at::kFloat &&\n                    gate.scalar_type() == at::kFloat,\n                "gdn_mma: history records must be contiguous float32");\n    const int hist = static_cast<int>(correction.size(2));\n    TORCH_CHECK(hist >= 1 && hist <= kMaxHist, "gdn_mma: history size must be <= 8");\n    TORCH_CHECK(length.scalar_type() == at::kInt && parity.scalar_type() == at::kInt &&\n                    row_slot.scalar_type() == at::kInt && cu_seqlens.scalar_type() == at::kInt,\n                "gdn_mma: length/parity/row_slot/cu_seqlens must be int32");\n    TORCH_CHECK(HV % H == 0 && key.size(2) == H && correction.size(1) == HV, "gdn_mma: head counts");\n\n    Params p;\n    p.A_log = A_log.data_ptr();\n    p.dt_bias = dt_bias.data_ptr();\n    p.a = a.data_ptr();\n    p.b = b.data_ptr();\n    p.q = static_cast<const uint16_t*>(q.data_ptr());\n    p.k = static_cast<const uint16_t*>(k.data_ptr());\n    p.v = static_cast<const uint16_t*>(v.data_ptr());\n    p.o = static_cast<uint16_t*>(o.data_ptr());\n    p.state = static_cast<uint16_t*>(state.data_ptr());\n    p.cu_seqlens = cu_seqlens.data_ptr<int32_t>();\n    p.state_indices = state_indices.data_ptr();\n    p.corr = correction.data_ptr<float>();\n    p.key = key.data_ptr<float>();\n    p.gate = gate.data_ptr<float>();\n    p.length = length.data_ptr<int32_t>();\n    p.parity = parity.data_ptr<int32_t>();\n    p.row_slot = row_slot.data_ptr<int32_t>();\n    p.request_indices = request_indices.has_value() ? request_indices->data_ptr() : nullptr;\n    p.sq = q.stride(1);\n    p.sk = k.stride(1);\n    p.sv = v.stride(1);\n    p.sa = a.stride(0);\n    p.sb = b.stride(0);\n    p.so = o.stride(1);\n    p.state_block_stride = state.stride(0);\n    p.sidx_stride = state_indices.stride(0);\n    p.scale = static_cast<float>(scale);\n    p.H = H;\n    p.HV = HV;\n    p.hist = hist;\n    p.record_rows = static_cast<int>(correction.size(0));\n    p.alog_bf16 = dtype_flag_float(A_log, "A_log");\n    p.dtb_bf16 = dtype_flag_float(dt_bias, "dt_bias");\n    p.ab_bf16 = dtype_flag_float(a, "a");\n    p.sidx_i64 = dtype_flag_index(state_indices, "state_indices");\n    p.ridx_mode = request_indices.has_value() ? 1 + dtype_flag_index(*request_indices, "request_indices") : 0;\n\n    const c10::cuda::CUDAGuard guard(q.device());\n    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();\n    verify_kernel<<<static_cast<unsigned>(num_rows * HV), kThreads, 0, stream>>>(p);\n    C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n\n}  // namespace gdnmma\n\n// op namespace: torch.ops.arc3_gdn_mma (build variants for A/B tests pass -DGDN_MMA_NS=arc3_gdn_mma_<tag>)\n#ifndef GDN_MMA_NS\n#define GDN_MMA_NS arc3_gdn_mma\n#endif\n#define GDN_MMA_LIBRARY(ns, m) TORCH_LIBRARY(ns, m)\n#define GDN_MMA_LIBRARY_IMPL(ns, k, m) TORCH_LIBRARY_IMPL(ns, k, m)\n\nGDN_MMA_LIBRARY(GDN_MMA_NS, m) {\n    m.def(\n        "verify(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, Tensor q, Tensor k, Tensor v, Tensor(a!) o, "\n        "Tensor(b!) state, Tensor cu_seqlens, Tensor state_indices, Tensor(c!) correction, Tensor(d!) key, "\n        "Tensor(e!) gate, Tensor length, Tensor parity, Tensor row_slot, Tensor? request_indices, float scale) -> ()");\n}\n\nGDN_MMA_LIBRARY_IMPL(GDN_MMA_NS, CUDA, m) { m.impl("verify", &gdnmma::verify); }\n\'\'\'\n\n\ndef _arc3_mma_load():\n    """torch.ops.arc3_gdn_mma.verify: a prebuilt library ($VLLM_ARC3_GDN_VERIFY_MMA_SO, else arc3_gdn_mma.so next to\n    this module), else built from _ARC3_MMA_SOURCE with nvcc (torch.utils.cpp_extension, sm_XYa of this GPU), cached\n    by source hash under $VLLM_ARC3_GDN_VERIFY_MMA_BUILD or $XDG_CACHE_HOME/arc3_gdn_mma."""\n    import hashlib\n\n    try:\n        return torch.ops.arc3_gdn_mma.verify\n    except (AttributeError, RuntimeError):\n        pass\n    for so in (\n        _arc3_os.environ.get("VLLM_ARC3_GDN_VERIFY_MMA_SO", ""),\n        _arc3_os.path.join(_arc3_os.path.dirname(_arc3_os.path.abspath(__file__)), "arc3_gdn_mma.so"),\n    ):\n        if so and _arc3_os.path.exists(so):\n            torch.ops.load_library(so)\n\n            return torch.ops.arc3_gdn_mma.verify\n    from torch.utils.cpp_extension import load\n\n    digest = hashlib.sha256(_ARC3_MMA_SOURCE.encode()).hexdigest()[:16]\n    root = _arc3_os.environ.get("VLLM_ARC3_GDN_VERIFY_MMA_BUILD") or _arc3_os.path.join(\n        _arc3_os.environ.get("XDG_CACHE_HOME") or _arc3_os.path.expanduser("~/.cache"), "arc3_gdn_mma"\n    )\n    build = _arc3_os.path.join(root, digest)\n    _arc3_os.makedirs(build, exist_ok=True)\n    src = _arc3_os.path.join(build, "gdn_mma.cu")\n    if not _arc3_os.path.exists(src):\n        tmp = f"{src}.{_arc3_os.getpid()}.tmp"\n        with open(tmp, "w") as f:\n            f.write(_ARC3_MMA_SOURCE)\n        _arc3_os.replace(tmp, src)\n    # toolkits without a libcudart.so to link against (the pip CUDA runtime torch loads has only libcudart.so.13)\n    ldflags = []\n    cudart = _arc3_os.path.join(_arc3_os.path.dirname(torch.__file__), "..", "nvidia", "cu13", "lib", "libcudart.so.13")\n    if _arc3_os.path.exists(cudart):\n        stub = _arc3_os.path.join(build, "ldstub")\n        _arc3_os.makedirs(stub, exist_ok=True)\n        try:\n            _arc3_os.symlink(_arc3_os.path.realpath(cudart), _arc3_os.path.join(stub, "libcudart.so"))\n        except FileExistsError:\n            pass\n        ldflags = [f"-L{stub}"]\n    major, minor = torch.cuda.get_device_capability()\n    old = _arc3_os.environ.get("TORCH_CUDA_ARCH_LIST")\n    _arc3_os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}" + ("a" if major >= 9 else "")\n    try:\n        load(\n            name="arc3_gdn_mma", sources=[src], extra_cuda_cflags=["-O3"], extra_ldflags=ldflags,\n            build_directory=build, is_python_module=False,\n        )\n    finally:\n        if old is None:\n            _arc3_os.environ.pop("TORCH_CUDA_ARCH_LIST", None)\n        else:\n            _arc3_os.environ["TORCH_CUDA_ARCH_LIST"] = old\n\n    return torch.ops.arc3_gdn_mma.verify\n\n\ndef _arc3_mma_op():\n    """The CUDA verify op (loaded or built once), or None: then the Triton verify runs."""\n    if _ARC3_MMA[0] is None:\n        _ARC3_MMA[0] = False\n        try:\n            _ARC3_MMA[0] = _arc3_mma_load()\n        except Exception as error:  # noqa: BLE001 - a missing toolchain or library falls back to Triton\n            import logging\n\n            logging.getLogger(__name__).warning(\n                "gdn-verify-mma: CUDA verify unavailable, the Triton verify runs (%s)", error\n            )\n\n    return _ARC3_MMA[0] or None\n\n\ndef _arc3_mma_applies(\n    q, k, v, a, b, A_log, dt_bias, state, query_start_loc, state_indices, records, hist, output, request_indices\n) -> bool:\n    """Whether the CUDA verify covers this launch (else the Triton verify): bf16 q/k/v/state/output, head dims 128,\n    history <= 8, decode windows (<= 4 tokens), 16-byte aligned q/k token rows and state blocks."""\n    if not ARC3_GDN_VERIFY_MMA or hist.size > 8 or records.spec_query_len > 4:\n\n        return False\n    bf16, fp32, i32, i64 = torch.bfloat16, torch.float32, torch.int32, torch.int64\n    if any(t.dtype != bf16 for t in (q, k, v, state, output)) or q.shape[3] != 128 or v.shape[3] != 128:\n\n        return False\n    if q.stride(1) % 8 or k.stride(1) % 8 or state.stride(0) % 8:\n\n        return False\n    if q.data_ptr() % 16 or k.data_ptr() % 16 or state.data_ptr() % 16:\n\n        return False\n    if a.dtype != b.dtype or any(t.dtype not in (bf16, fp32) for t in (a, A_log, dt_bias)):\n\n        return False\n    if query_start_loc.dtype != i32 or state_indices.dtype not in (i32, i64):\n\n        return False\n    if request_indices is not None and request_indices.dtype not in (i32, i64):\n\n        return False\n\n    return _arc3_mma_op() is not None\n\n\n__all__ = [\n'), ('    a, b = _gate_rows(a), _gate_rows(b)\n    _gdn_recoverssm_verify_kernel[grid](\n', '    a, b = _gate_rows(a), _gate_rows(b)\n    if hist is not None and _arc3_mma_applies(\n        q, k, v, a, b, A_log, dt_bias, state, query_start_loc, state_indices, records, hist, output,\n        request_indices,\n    ):\n        # arcagi3 runtime_patches gdn-verify-mma: the CUDA DEFER verify (same outputs, records and flush)\n        _arc3_mma_op()(\n            A_log, a, b, dt_bias, q, k, v, output, state, query_start_loc, state_indices,\n            hist.correction, hist.key, hist.gate, hist.length, hist.parity, ARC3_ROW_SLOT[0], request_indices,\n            head_k_dim**-0.5 if scale is None else scale,\n        )\n        if out is not None and output is not out:\n            out.copy_(output)\n\n            return out\n\n        return output\n    _gdn_recoverssm_verify_kernel[grid](\n'), ('    ARC3_HIST_LENGTHS.append(history.length)\n', '    ARC3_HIST_LENGTHS.append(history.length)\n    if ARC3_GDN_VERIFY_MMA:  # arcagi3 runtime_patches gdn-verify-mma: load (or build) it at model construction\n        _arc3_mma_op()\n')]}]},
    {'id': 'block-verify', 'default': False, 'requires': ['mtp-prob-draft-vocab'], 'why': "Opt-in verification modes for probabilistic MTP drafting. VLLM_ARC3_BLOCK_VERIFY=1: block verification (Sun et al. 2024, arXiv 2403.10444, Alg. 2: w_i = min(w_{i-1} p/q, 1), h_i = S_i / (S_i + 1 - w_i) with S_i = sum max(w_i p_{i+1} - q_{i+1}, 0), h_G = w_G, tau = the last i with eta_i <= h_i, next token from max(w_tau p - q, 0)) via the MRV2 sampler's stock block kernels, made LOSSLESS: stock keys the acceptance uniform by row position and the draft noise by source position, and block verification reads both past the accepted block while the next step reuses those positions - toy chains: chi-square p ~ 0, TV 1-3% (fixed: uniforms keyed by (step start, row), draft noise by (source position, draft step)); the residual-mass kernel skips target-free vocab blocks (14.9 -> 9.1 us). Sampler GPU time at 22 x 4 rows, V 248320: 51.4 us token, 65.1 us block (stock block 70.2). Lossless, but the estimated gain at our acceptance is small (+0.1-0.4% tokens/step on synthetic p/q: most rejections are drafts outside the target's top-k/top-p, which no verifier can keep). VLLM_ARC3_RELAXED_ACCEPT=<thr>: token verification that also accepts a draft with target probability >= thr - LOSSY. The two are mutually exclusive (startup error). The env must be set at process start (gumbel.py reads it at import). Tests in fi071/port/blockver.", 'files': [{'file': 'vllm/v1/worker/gpu/spec_decode/rejection_sampler.py', 'edits': [('        elif rejection_sample_method == "block":\n            self.use_block_verification = True\n', '        elif rejection_sample_method == "block":\n            self.use_block_verification = True\n        # arcagi3 runtime_patches block-verify: VLLM_ARC3_BLOCK_VERIFY=1 = block verification (Sun et al.\n        # 2024) with per-step random keys (lossless); VLLM_ARC3_RELAXED_ACCEPT=<thr> = token verification\n        # that also accepts a draft the target gives probability >= thr (LOSSY). Mutually exclusive.\n        import os as _arc3_os\n\n        from vllm.logger import init_logger as _arc3_init_logger\n\n        _arc3_log = _arc3_init_logger(__name__)\n        _arc3_block = _arc3_os.environ.get("VLLM_ARC3_BLOCK_VERIFY", "0") == "1"\n        _arc3_thr = _arc3_os.environ.get("VLLM_ARC3_RELAXED_ACCEPT", "").strip()\n        if (_arc3_block or _arc3_thr) and self.synthetic_conditional_rates is not None:\n            raise ValueError(\n                "VLLM_ARC3_BLOCK_VERIFY / VLLM_ARC3_RELAXED_ACCEPT: not with synthetic acceptance rates"\n            )\n        if _arc3_block:\n            self.use_block_verification = True\n        elif self.use_block_verification:\n            _arc3_log.warning(\n                "rejection_sample_method=\'block\' without VLLM_ARC3_BLOCK_VERIFY=1: the drafts\' Gumbel "\n                "noise stays keyed by position only, so block verification is not lossless"\n            )\n        # block verification reads the uniforms of all rows: key them by (step, row)\n        self.arc3_step_keyed = self.use_block_verification\n        self.arc3_relaxed_thr: float | None = None\n        if _arc3_thr:\n            if self.use_block_verification:\n                raise ValueError(\n                    "VLLM_ARC3_RELAXED_ACCEPT and block verification are mutually exclusive"\n                )\n            self.arc3_relaxed_thr = float(_arc3_thr)\n            if not 0.0 < self.arc3_relaxed_thr <= 1.0:\n                raise ValueError(f"VLLM_ARC3_RELAXED_ACCEPT={_arc3_thr}: needs 0 < thr <= 1")\n            _arc3_log.warning(\n                "VLLM_ARC3_RELAXED_ACCEPT=%s: drafts with target probability >= %s are accepted "\n                "outright - LOSSY, the output no longer follows the target distribution",\n                _arc3_thr,\n                _arc3_thr,\n            )\n        if self.use_block_verification:\n            _arc3_log.info("arcagi3 block verification on (step-keyed uniforms)")\n'), ('            use_block_verification=self.use_block_verification,\n', '            use_block_verification=self.use_block_verification,\n            # arcagi3 runtime_patches block-verify\n            arc3_step_keyed=getattr(self, "arc3_step_keyed", False),\n            arc3_relaxed_thr=getattr(self, "arc3_relaxed_thr", None),\n')]}, {'file': 'vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py', 'edits': [('    block_idx = tl.program_id(1)\n    block_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n    mask = block_offsets < vocab_size\n    target_log_probs, draft_log_probs, _, _ = _compute_global_logprobs_and_logsumexp(\n        block_offsets,\n        mask,\n', '    block_idx = tl.program_id(1)\n    # arcagi3 runtime_patches block-verify: max(p_i * M_b - M_s, 0) is 0 wherever M_b is 0, so a vocabulary\n    # block the target left all -inf (top-k / top-p / the LM-head subset; its local max says so) adds\n    # nothing - skip its loads; elsewhere read the draft only where the target is finite\n    if (\n        tl.load(target_local_max_ptr + logit_idx * target_local_max_stride + block_idx)\n        == float("-inf")\n    ):\n        tl.store(\n            local_residual_mass_ptr + logit_idx * local_residual_mass_stride + block_idx,\n            0.0,\n        )\n        return\n    block_offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n    mask = block_offsets < vocab_size\n    mask = mask & (\n        tl.load(\n            target_logits_ptr + logit_idx * target_logits_stride + block_offsets,\n            mask=mask,\n            other=float("-inf"),\n        )\n        > float("-inf")\n    )\n    target_log_probs, draft_log_probs, _, _ = _compute_global_logprobs_and_logsumexp(\n        block_offsets,\n        mask,\n'), ('    SYNTHETIC_MODE: tl.constexpr,\n    USE_BLOCK_VERIFICATION: tl.constexpr,\n):\n', '    SYNTHETIC_MODE: tl.constexpr,\n    USE_BLOCK_VERIFICATION: tl.constexpr,\n    # arcagi3 runtime_patches block-verify\n    arc3_relaxed_log_thr=0.0,\n    arc3_key_stride=1,\n    ARC3_RELAXED: tl.constexpr = False,\n    ARC3_STEP_KEYED: tl.constexpr = False,\n):\n'), ('            pos = tl.load(pos_ptr + logit_idx)\n            u = tl_rand32(seed, pos, includes_zero=False)\n', "            pos = tl.load(pos_ptr + logit_idx)\n            if ARC3_STEP_KEYED:\n                # arcagi3 runtime_patches block-verify: block verification reads every row's uniform, also\n                # after the accepted block, and the next step's rows sit at those positions again: key it\n                # by (this step's first position, row) - a key no other step of the request uses\n                pos = tl.load(pos_ptr + start_idx) * arc3_key_stride + i\n            u = tl_rand32(seed, pos, includes_zero=False)\n"), ('                    accepted = target_logprob > tl.log(u) + draft_logprob\n', '                    accepted = target_logprob > tl.log(u) + draft_logprob\n                    if ARC3_RELAXED:\n                        # arcagi3 runtime_patches block-verify: relaxed acceptance (LOSSY) - also\n                        # accept a draft the processed target gives probability >= thr\n                        accepted |= target_logprob >= arc3_relaxed_log_thr\n'), ('    watermark_key: int | None = None,\n) -> tuple[torch.Tensor, torch.Tensor]:\n', '    watermark_key: int | None = None,\n    # arcagi3 runtime_patches block-verify: step-keyed uniforms (block) / relaxed threshold (token)\n    arc3_step_keyed: bool = False,\n    arc3_relaxed_thr: float | None = None,\n) -> tuple[torch.Tensor, torch.Tensor]:\n'), ('        USE_BLOCK_VERIFICATION=use_block_verification,\n        num_warps=1,\n    )\n', '        USE_BLOCK_VERIFICATION=use_block_verification,\n        num_warps=1,\n        # arcagi3 runtime_patches block-verify\n        arc3_relaxed_log_thr=(\n            __import__("math").log(arc3_relaxed_thr) if arc3_relaxed_thr is not None else 0.0\n        ),\n        arc3_key_stride=num_speculative_steps + 1,\n        ARC3_RELAXED=arc3_relaxed_thr is not None and not use_block_verification,\n        ARC3_STEP_KEYED=arc3_step_keyed and use_block_verification,\n    )\n')]}, {'file': 'vllm/v1/worker/gpu/sample/gumbel.py', 'edits': [('_DRAFT_NOISE_SALT = tl.constexpr(1 << 30)\n', '_DRAFT_NOISE_SALT = tl.constexpr(1 << 30)\n\n# arcagi3 runtime_patches block-verify: with VLLM_ARC3_BLOCK_VERIFY=1 a draft\'s noise is keyed by (source\n# position, draft step), not the source position alone - block verification\'s decision depends on every\n# draft of a step, also those after the accepted block, and the next step drafts those positions again\n# (position-only keys would reuse noise the last verification has looked at: not lossless). Positions\n# < 2**26 keep the keys apart. A global constexpr: part of Triton\'s cache key.\n_ARC3_DRAFT_STEP_KEY = tl.constexpr(\n    (1 << 26) if __import__("os").environ.get("VLLM_ARC3_BLOCK_VERIFY", "0") == "1" else 0\n)\n'), ('    seed = tl.load(seeds_ptr + req_state_idx, mask=is_valid_req, other=0)\n    pos = tl.load(pos_ptr + token_idx)\n    return gumbel_noised_argmax(\n', "    seed = tl.load(seeds_ptr + req_state_idx, mask=is_valid_req, other=0)\n    pos = tl.load(pos_ptr + token_idx)\n    if logits_cache_ptr is not None:\n        if IS_DRAFTING:\n            if _ARC3_DRAFT_STEP_KEY != 0:\n                # arcagi3 runtime_patches block-verify: col = this draft's step\n                pos = pos + col.to(tl.int64) * _ARC3_DRAFT_STEP_KEY\n    return gumbel_noised_argmax(\n")]}]},
    {'id': 'dev-kv-audit', 'default': False, 'why': "dev only: every VLLM_ARC3_KV_AUDIT seconds (30) log how the KV pool's blocks are assigned - per group the unique blocks running requests hold (attention vs ceil(tokens / block), states per request, decode-checkpoint and retained prompt-tail blocks, the ring), other requests' blocks, the free pool (cached / hashless / evict-first) and used blocks no request references.", 'file': 'vllm/v1/core/sched/scheduler.py', 'edits': [('        with record_function_or_nullcontext("schedule: update_after_schedule"):\n            self._update_after_schedule(scheduler_output)\n        return scheduler_output\n', '        with record_function_or_nullcontext("schedule: update_after_schedule"):\n            self._update_after_schedule(scheduler_output)\n        try:  # arcagi3 runtime_patches dev-kv-audit\n            self._arc3_kv_audit()\n        except Exception:\n            logger.exception("ARC3 kv audit failed")\n        return scheduler_output\n'), ('    def _build_kv_connector_meta(\n', '    def _arc3_kv_audit(self) -> None:\n        """arcagi3 runtime_patches dev-kv-audit: how the KV pool\'s blocks are assigned (see gen_kv_audit_patch.py)."""\n        import os as _os\n        import time as _time\n\n        from vllm.v1.core.kv_cache_utils import get_group_id\n\n        period = float(_os.environ.get("VLLM_ARC3_KV_AUDIT", "30") or 30)\n        now = _time.monotonic()\n        if now - getattr(self, "_arc3_audit_t", 0.0) < period:\n            return\n        self._arc3_audit_t = now\n        kvm = self.kv_cache_manager\n        pool = kvm.block_pool\n        state_gids = {\n            m.kv_cache_group_id\n            for m in kvm.coordinator.single_type_managers\n            if "Mamba" in type(m.kv_cache_spec).__name__\n        }\n        if not hasattr(pool, "_arc3_evicted"):\n            # count the cached blocks evicted for reuse: [attention, state, state marked evict-first]\n            pool._arc3_evicted = [0, 0, 0]\n            evict = pool._maybe_evict_cached_block\n\n            def counted(block, _evict=evict, _pool=pool):\n                if block.block_hash is not None:\n                    if get_group_id(block.block_hash) in state_gids:\n                        _pool._arc3_evicted[1] += 1\n                        _pool._arc3_evicted[2] += block.block_id in getattr(_pool, "arc3_evict_first", ())\n                    else:\n                        _pool._arc3_evicted[0] += 1\n                return _evict(block)\n\n            pool._maybe_evict_cached_block = counted\n        total = pool.num_gpu_blocks - 1\n        free = pool.get_num_free_blocks()\n        cached = hashless = first = 0\n        cached_by_group: dict[int, int] = {}\n        order: list[bool] = []  # cached free blocks from the queue head (evicted next): is it a state\n        evict_first = getattr(pool, "arc3_evict_first", set())\n        block = pool.free_block_queue.fake_free_list_head.next_free_block\n        while block is not None and block.block_id >= 0:\n            if block.block_hash is None:\n                hashless += 1\n            else:\n                cached += 1\n                first += block.block_id in evict_first\n                gid = get_group_id(block.block_hash)\n                cached_by_group[gid] = cached_by_group.get(gid, 0) + 1\n                order.append(gid in state_gids)\n            block = block.next_free_block\n        quarters = "/".join(\n            str(sum(order[i * len(order) // 4:(i + 1) * len(order) // 4])) for i in range(4)\n        )\n        running = {r.request_id: r for r in self.running}\n        held_running: set[int] = set()\n        held_other: set[int] = set()\n        parts = []\n        for gid, mgr in enumerate(kvm.coordinator.single_type_managers):\n            kind = type(mgr.kv_cache_spec).__name__.replace("Spec", "")\n            ids_run: set[int] = set()\n            per_req = []\n            ideal = 0\n            extra_dcb = extra_tail = 0\n            for rid, blocks in mgr.req_to_blocks.items():\n                own = {b.block_id for b in blocks if not b.is_null}\n                dcb = getattr(mgr, "_arc3_dcb", {}).get(rid)\n                tail = getattr(mgr, "_retained_tail_blocks", {}).get(rid)\n                if dcb is not None:\n                    own.add(dcb.block_id)\n                if tail is not None:\n                    own.add(tail.block_id)\n                if rid in running:\n                    ids_run |= own\n                    per_req.append(len(own))\n                    extra_dcb += dcb is not None\n                    extra_tail += tail is not None\n                    if "Attention" in kind:\n                        ideal += -(-running[rid].num_tokens // mgr.block_size)\n                else:\n                    held_other |= own\n            held_running |= ids_run\n            layers = len(kvm.kv_cache_config.kv_cache_groups[mgr.kv_cache_group_id].layer_names)\n            s = f"g{gid} {kind}x{layers} {len(ids_run)}"\n            if per_req:\n                s += f" ({sum(per_req) / len(per_req):.1f}/req max {max(per_req)})"\n            if ideal:\n                s += f" ideal {ideal}"\n            if extra_dcb or extra_tail:\n                s += f" dcb {extra_dcb} tail {extra_tail}"\n            s += f" cached-free {cached_by_group.get(mgr.kv_cache_group_id, 0)}"\n            parts.append(s)\n        held_other -= held_running\n        unaccounted = (total - free) - len(held_running) - len(held_other)\n        logger.info(\n            "ARC3 kv audit: total %d used %d free %d (cached %d hashless %d evict-first %d) | running %d (%d tokens), "\n            "other requests\' blocks %d | %s | unaccounted %d | cached states per queue quarter (head first) %s | "\n            "evicted so far: attention %d states %d (evict-first %d)",\n            total, total - free, free, cached, hashless, first, len(running),\n            sum(r.num_tokens for r in running.values()), len(held_other), " ; ".join(parts), unaccounted,\n            quarters, *pool._arc3_evicted,\n        )\n\n    def _build_kv_connector_meta(\n')]},
    {'id': 'dev-diverge-log', 'default': False, 'why': "dev only: when a next turn's prefix-cache hit ends before the previous reply's end, log where its tokens first differ from the finished request it continues (prompt / reply / nowhere = a missing checkpoint), that request's finish status and age, which resume points are cached, and the token ids around the split.", 'file': 'vllm/v1/core/sched/scheduler.py', 'edits': [('                        hit_diverged,\n                    ) = self._get_local_prefix_cache_hit(request)\n', '                        hit_diverged,\n                    ) = self._get_local_prefix_cache_hit(request)\n                    try:  # arcagi3 runtime_patches dev-diverge-log\n                        self._arc3_div_check(request, num_new_local_computed_tokens)\n                    except Exception:\n                        logger.exception("ARC3 diverge log failed")\n'), ('        assert request.is_finished()\n\n        if self.aux_output_connector is not None:\n', '        assert request.is_finished()\n        try:  # arcagi3 runtime_patches dev-diverge-log\n            self._arc3_div_record(request)\n        except Exception:\n            logger.exception("ARC3 diverge log failed")\n\n        if self.aux_output_connector is not None:\n'), ('    def _build_kv_connector_meta(\n', '    def _arc3_div_record(self, request: Request) -> None:\n        """arcagi3 runtime_patches dev-diverge-log: remember a finished request\'s tokens (see gen_diverge_log_patch.py)."""\n        import collections\n        import time as _time\n\n        import numpy as np\n\n        recent = getattr(self, "_arc3_recent", None)\n        if recent is None:\n            recent = self._arc3_recent = collections.deque(maxlen=64)\n        if request.num_tokens > 4096:\n            recent.append((\n                request.request_id, request.num_prompt_tokens, np.asarray(request.all_token_ids, dtype=np.int64),\n                request.status.name, _time.monotonic(),\n            ))\n\n    def _arc3_div_check(self, request: Request, hit: int) -> None:\n        """arcagi3 runtime_patches dev-diverge-log: log why a continuing request\'s hit ends before the previous reply\n        end (see gen_diverge_log_patch.py)."""\n        import time as _time\n\n        import numpy as np\n\n        done = getattr(self, "_arc3_div_done", None)\n        if done is None:\n            done = self._arc3_div_done = set()\n        recent = getattr(self, "_arc3_recent", None)\n        if not recent or request.request_id in done or request.num_prompt_tokens <= 4096:\n            return\n        done.add(request.request_id)\n        new = np.asarray(request.prompt_token_ids, dtype=np.int64)\n        best = None\n        for rid, plen, toks, status, t_end in recent:\n            n = min(len(toks), len(new))\n            neq = np.flatnonzero(toks[:n] != new[:n])\n            d = int(neq[0]) if len(neq) else n\n            if d > 4096 and (best is None or d > best[0]):\n                best = (d, rid, plen, toks, status, t_end)\n        if best is None:\n            return\n        d, rid, plen, toks, status, t_end = best\n        total = len(toks)\n        unit = self.kv_cache_manager.block_pool.hash_block_size\n        reply_end = (total - 1) // unit * unit\n        if hit >= reply_end:\n            return\n        kvm = self.kv_cache_manager\n        pool = kvm.block_pool\n\n        def cached(pos: int, kind: str):\n            """Cached now at token position pos (when the new request\'s tokens match the old ones there)."""\n            if pos <= 0 or d < pos or pos // unit > len(request.block_hashes):\n                return "-"\n            block_hash = request.block_hashes[pos // unit - 1]\n            for m in kvm.coordinator.single_type_managers:\n                name = type(m).__name__\n                if (kind == "state") == ("Mamba" in name) and "Circular" not in name:\n                    return int(pool.get_cached_block(block_hash, [m.kv_cache_group_id]) is not None)\n            return "-"\n\n        where = "prompt" if d < plen else "reply" if d < total else "none"\n        tail = plen // unit * unit\n        logger.info(\n            "ARC3DIV new %d hit %d | prev %s prompt %d reply %d %s, finished %.1f s ago | split at %d (%s, %+d from "\n            "the reply start) | reply end %d: states %s attention %s | prompt tail %d: states %s, -%d: states %s | "\n            "prev %s | new %s",\n            request.num_prompt_tokens, hit, rid[-12:], plen, total - plen, status, _time.monotonic() - t_end, d, where,\n            d - plen, reply_end, cached(reply_end, "state"), cached(reply_end, "attention"), tail,\n            cached(tail, "state"), unit, cached(tail - unit, "state"),\n            toks[max(d - 8, 0):d + 12].tolist(), new[max(d - 8, 0):d + 12].tolist(),\n        )\n\n    def _build_kv_connector_meta(\n')]},
    {'id': 'junction-pin', 'default': False, 'why': "arcagi's junction_pin_patch (ARC_JUNCTION_PIN=1): the GDN / PLE state and the attention KV at the shared system prompt's end, copied into held blocks and registered in the prefix cache, so first calls, far-back resumes and post-trim prompts resume there instead of 0 whatever was evicted; ours on top: the full attention blocks before it are held too (the hit's chain). ARC_JUNCTION_PIN_TASK=1: also per-task pins at the first user message's end.", 'files': [{'file': 'vllm/v1/core/kv_cache_manager.py', 'edits': [('import itertools\n', 'import itertools\nimport os as _arc_jos  # JUNCTION_PIN_PATCH\n'), ('\nclass KVCacheManager:\n', '\n_ARC_JPIN = _arc_jos.environ.get("ARC_JUNCTION_PIN", "0") == "1"  # JUNCTION_PIN_PATCH\n_ARC_JPIN_MAX = int(_arc_jos.environ.get("ARC_JUNCTION_PIN_MAX", "64"))\n_ARC_JPIN_IDLE_S = float(_arc_jos.environ.get("ARC_JUNCTION_PIN_IDLE_S", "1800"))\n_ARC_JPIN_RESERVE = int(_arc_jos.environ.get("ARC_JUNCTION_PIN_RESERVE", "64"))\n# ARC_JUNCTION_PIN_TASK=1: also a per-task pin at the task message\'s end (default off since 2026-10-28: each holds\n# 2 GDN/PLE + 2 attention blocks of the pool for up to IDLE_S after its task\'s last touch, for ~2k tokens per trim --\n# with the EAGLE drop off a post-trim prompt resumes at the task message\'s last full 2,304 block anyway)\n_ARC_JPIN_TASK = _arc_jos.environ.get("ARC_JUNCTION_PIN_TASK", "0") == "1"\n\n\nclass KVCacheManager:\n'), ('        self.coordinator.cache_blocks(request, num_tokens_to_cache)\n', '        self.coordinator.cache_blocks(request, num_tokens_to_cache)\n        if _ARC_JPIN:  # JUNCTION_PIN_PATCH\n            self._arc_junction_pins(request)\n'), ('    def new_step_starts(self) -> None:\n        """Notify the coordinator that a new step is starting."""\n        self.coordinator.new_step_starts()\n', '    def new_step_starts(self) -> None:\n        """Notify the coordinator that a new step is starting."""\n        self.coordinator.new_step_starts()\n        if _ARC_JPIN:  # JUNCTION_PIN_PATCH\n            self._arc_jpin_step()\n'), ('        if not self.coordinator.reset_prefix_cache():\n            return False\n', '        if _ARC_JPIN:  # JUNCTION_PIN_PATCH: pinned blocks are in use; a reset frees them first\n            self._arc_jpin_release_all()\n        if not self.coordinator.reset_prefix_cache():\n            return False\n'), ('    def take_kv_cache_block_copies(\n        self,\n', '    # ---- JUNCTION_PIN_PATCH (see junction_pin_patch.py) -----------------------------------------------------\n    def _arc_jpin_setup(self, vllm_config=None):\n        state = self.__dict__.get("_arc_jpin")\n        if state is not None or vllm_config is None:\n            return state\n        import json as _json\n        import os as _os\n\n        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager\n\n        managers = self.coordinator.single_type_managers\n        mamba = [m for m in managers if isinstance(m, MambaManager) and m.enable_caching\n                 and m.mamba_cache_mode == "align"]\n        attn = [m for m in managers if isinstance(m, FullAttentionManager) and m.enable_caching\n                and type(m).__name__ not in ("CircularBufferManager", "KpoolTailManager")]\n        im_end = None\n        try:\n            tok_dir = vllm_config.model_config.tokenizer\n            tok = _json.load(open(_os.path.join(tok_dir, "tokenizer.json")))\n            im_end = next((a["id"] for a in tok.get("added_tokens", []) if a.get("content") == "<|im_end|>"), None)\n        except Exception:  # noqa: BLE001\n            im_end = None\n        state = None\n        if mamba and attn and im_end is not None:\n            state = {"mamba": mamba, "attn": attn, "im_end": im_end, "pool": mamba[0].block_pool,\n                     "unit": mamba[0].block_pool.hash_block_size, "drop": any(m.drop_eagle_checkpoint_block for m in mamba)}\n            self._arc_pins, self._arc_pending, self._arc_step, self._arc_jpin_created = {}, [], 0, 0\n        self._arc_jpin = state\n        if state is None:\n            from vllm.logger import init_logger as _arc_init_logger\n\n            _arc_init_logger("vllm.arc_junction_pin").warning(\n                "ARC junction pins off: mamba %d, attention %d, im_end %s", len(mamba), len(attn), im_end)\n        return state\n\n    def _arc_junctions(self, request: Request) -> list:\n        """(P, A) per junction of this prompt (cached on the request)."""\n        out = request.__dict__.get("_arc_junctions")\n        if out is not None:\n            return out\n        state = self.__dict__.get("_arc_jpin")\n        out = []\n        ids = request.prompt_token_ids\n        if state is not None and ids is not None:\n            ids = ids if isinstance(ids, list) else list(ids)\n            unit, im_end = state["unit"], state["im_end"]\n            block_sizes = [m.block_size for m in state["mamba"] + state["attn"]]\n            junctions = []\n            try:\n                e1 = ids.index(im_end)\n                junctions.append(e1 + 5)                       # after \'<|im_end|>\\n<|im_start|>user\\n\'\n                if _ARC_JPIN_TASK:\n                    junctions.append(ids.index(im_end, e1 + 1) + 2)  # after the first user message\'s \'<|im_end|>\\n\'\n            except ValueError:\n                pass\n            if junctions:\n                for junction in junctions:\n                    if junction >= request.num_prompt_tokens:\n                        continue\n                    a = junction // unit * unit\n                    p = a - unit if state["drop"] else a\n                    if p <= 0 or any(p % bs == 0 or a % bs == 0 for bs in block_sizes):\n                        continue\n                    out.append((p, a))\n        request.__dict__["_arc_junctions"] = out\n        return out\n\n    def _arc_jpin_failed(self, where: str) -> None:\n        """An unexpected error in a pin hook: log it once and turn the pins off (never take the scheduler down)."""\n        global _ARC_JPIN\n        _ARC_JPIN = False\n        from vllm.logger import init_logger as _arc_init_logger\n\n        _arc_init_logger("vllm.arc_junction_pin").exception("ARC junction pins OFF after an error in %s", where)\n\n    def arc_junction_stop(self, request: Request, start: int, end: int, vllm_config=None) -> int:\n        """The scheduler\'s stop: a not-yet-pinned junction state position strictly inside [start, end), else 0."""\n        try:\n            return self._arc_junction_stop(request, start, end, vllm_config)\n        except Exception:  # noqa: BLE001\n            self._arc_jpin_failed("arc_junction_stop")\n            return 0\n\n    def _arc_junction_stop(self, request: Request, start: int, end: int, vllm_config=None) -> int:\n        if not _ARC_JPIN or self._arc_jpin_setup(vllm_config) is None:\n            return 0\n        unit = self._arc_jpin["unit"]\n        hashes = request.block_hashes\n        for p, _ in self._arc_junctions(request):\n            i = p // unit - 1\n            if start < p < end and i < len(hashes) and hashes[i] not in self._arc_pins:\n                return p\n        return 0\n\n    def _arc_junction_pins(self, request: Request) -> None:\n        try:\n            self._arc_junction_pins_impl(request)\n        except Exception:  # noqa: BLE001\n            self._arc_jpin_failed("_arc_junction_pins")\n\n    def _arc_junction_pins_impl(self, request: Request) -> None:\n        state = self.__dict__.get("_arc_jpin")\n        if state is None:\n            return\n        import time as _arc_time\n\n        pool, unit, now = state["pool"], state["unit"], _arc_time.monotonic()\n        hashes, computed, request_id = request.block_hashes, request.num_computed_tokens, request.request_id\n        for p, a in self._arc_junctions(request):\n            ip, ia = p // unit - 1, a // unit - 1\n            if ia >= len(hashes):\n                continue\n            pin = self._arc_pins.get(hashes[ip])\n            if pin is None:\n                if computed != p:\n                    continue  # (this request\'s chunk did not end at P)\n                sources = []\n                for m in state["mamba"]:\n                    blocks = m.req_to_blocks.get(request_id) or []\n                    idx = p // m.block_size\n                    if idx >= len(blocks) or blocks[idx].is_null:\n                        sources = None\n                        break\n                    sources.append((m, blocks[idx]))\n                if not sources or pool.get_num_free_blocks() < len(sources) + len(state["attn"]) + _ARC_JPIN_RESERVE:\n                    continue\n                if len(self._arc_pins) >= _ARC_JPIN_MAX:\n                    self._arc_jpin_release(min(self._arc_pins, key=lambda h: self._arc_pins[h]["last"]))\n                pin = {"p": p, "a": a, "hp": hashes[ip], "ha": hashes[ia], "blocks": [], "attn": False, "last": now}\n                for m, src in sources:\n                    self._arc_jpin_copy(pin, m, src, hashes[ip], p)\n                self._arc_pins[hashes[ip]] = pin\n                self._arc_jpin_created += 1\n                if self._arc_jpin_created in (1, 2, 10, 100, 1000):\n                    from vllm.logger import init_logger as _arc_init_logger\n\n                    _arc_init_logger("vllm.arc_junction_pin").info(\n                        "ARC junction pin %d: state at %d, attention at %d (%d pins held)",\n                        self._arc_jpin_created, p, a, len(self._arc_pins))\n            if not pin["attn"] and computed >= a and hashes[ia] == pin["ha"]:\n                sources = []\n                for m in state["attn"]:\n                    blocks = m.req_to_blocks.get(request_id) or []\n                    idx = a // m.block_size\n                    if idx >= len(blocks) or blocks[idx].is_null:\n                        sources = None\n                        break\n                    sources.append((m, blocks[idx]))\n                if sources and pool.get_num_free_blocks() >= len(sources) + _ARC_JPIN_RESERVE:\n                    for m, src in sources:\n                        self._arc_jpin_copy(pin, m, src, hashes[ia], a)\n                        # arcagi3 runtime_patches junction-pin: and the full blocks before A (the hit\'s chain)\n                        for full in (m.req_to_blocks.get(request_id) or [])[: a // m.block_size]:\n                            if not full.is_null and full.block_hash is not None:\n                                full.ref_cnt += 1\n                                pin["blocks"].append(full)\n                    pin["attn"] = True\n        for pin in self._arc_pins.values():  # (touch: this request carries the pin\'s prefix)\n            i = pin["p"] // unit - 1\n            if i < len(hashes) and hashes[i] == pin["hp"]:\n                pin["last"] = now\n\n    def _arc_jpin_copy(self, pin: dict, manager, source, block_hash, num_tokens: int) -> None:\n        """A held copy of `source` (queued KV-block copy), its prefix-cache entry registered next step."""\n        pool = self._arc_jpin["pool"]\n        copy = pool.get_new_blocks(1)[0]\n        copy.ref_cnt += 1    # the registry\'s own reference (the allocation\'s goes when the copy has run)\n        source.ref_cnt += 1  # (the copy\'s: released with it)\n        manager._pending_cow_copies.append((source, copy))\n        pin["blocks"].append(copy)\n        self._arc_pending.append((self._arc_step, copy, block_hash, manager.kv_cache_group_id, num_tokens))\n\n    def _arc_jpin_step(self) -> None:\n        try:\n            self._arc_jpin_step_impl()\n        except Exception:  # noqa: BLE001\n            self._arc_jpin_failed("_arc_jpin_step")\n\n    def _arc_jpin_step_impl(self) -> None:\n        state = self.__dict__.get("_arc_jpin")\n        if state is None:\n            return\n        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id\n\n        self._arc_step += 1\n        pool = state["pool"]\n        if self._arc_pending:\n            keep = []\n            for step, block, block_hash, group_id, num_tokens in self._arc_pending:\n                if step >= self._arc_step:\n                    keep.append((step, block, block_hash, group_id, num_tokens))\n                elif block.ref_cnt > 0 and not block.is_null:\n                    pool._insert_block_hash(make_block_hash_with_group_id(block_hash, group_id), block,\n                                            num_tokens=num_tokens)\n            self._arc_pending = keep\n        if self._arc_step % 256 == 0 and self._arc_pins:\n            import time as _arc_time\n\n            now = _arc_time.monotonic()\n            for h in [h for h, pin in self._arc_pins.items() if now - pin["last"] > _ARC_JPIN_IDLE_S]:\n                self._arc_jpin_release(h)\n\n    def _arc_jpin_release(self, block_hash) -> None:\n        pin = self._arc_pins.pop(block_hash, None)\n        if pin is None:\n            return\n        released = set(id(b) for b in pin["blocks"])\n        self._arc_pending = [e for e in self._arc_pending if id(e[1]) not in released]\n        self._arc_jpin["pool"].free_blocks(pin["blocks"])\n\n    def _arc_jpin_release_all(self) -> None:\n        if self.__dict__.get("_arc_jpin") is not None:\n            for h in list(self._arc_pins):\n                self._arc_jpin_release(h)\n\n    def take_kv_cache_block_copies(\n        self,\n')]}, {'file': 'vllm/v1/core/sched/scheduler.py', 'edits': [('            junction_stop if start < junction < end else 0,\n        )\n', '            junction_stop if start < junction < end else 0,\n            # JUNCTION_PIN_PATCH: the state where a later first call / post-trim prompt resumes\n            self.kv_cache_manager.arc_junction_stop(request, start, end, self.vllm_config)\n            if hasattr(self.kv_cache_manager, "arc_junction_stop")\n            else 0,\n        )\n')]}]},
    {'id': 'session-retention', 'default': False, 'requires': ['decode-ckpt'], 'why': "Session-aware prefix-cache eviction: requests tagged vllm_xargs arc_session (the harness with ARC_SESSION_XARGS=1) leave their cached resume context protected until the session's next turn finishes, it sends arc_release or VLLM_ARC3_SESSION_IDLE_S (300) pass; running requests' released prompt-tail states are protected too. Free blocks no session protects are evicted first (LRU), protected ones only when nothing else is free (ARC3SESS log: protected_evictions). Admission is unchanged.", 'files': [{'file': 'vllm/v1/core/block_pool.py', 'edits': [('        self.arc3_evict_first: set[int] = set()\n', '        self.arc3_evict_first: set[int] = set()\n        # arcagi3 runtime_patches session-retention: block id -> [hash, holders] of the cached blocks live\n        # sessions protect; session -> (time, [(block, hash)]); running request id -> [(block, hash)]\n        self.arc3_protected: dict[int, list] = {}\n        self.arc3_sessions: dict[str, tuple] = {}\n        self.arc3_running_protected: dict[str, list] = {}\n        self.arc3_protected_evictions = 0\n'), ('        ret: list[KVCacheBlock] = self.free_block_queue.popleft_n(num_blocks)\n', "        if self.arc3_protected:  # arcagi3 session-retention: live sessions' cached context goes last\n            ret: list[KVCacheBlock] = self._arc3_take_unprotected(num_blocks)\n        else:\n            ret = self.free_block_queue.popleft_n(num_blocks)\n"), ('    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:\n', '    def _arc3_take_unprotected(self, num_blocks: int) -> list[KVCacheBlock]:\n        """arcagi3 runtime_patches session-retention: the first num_blocks free blocks (LRU order) no live session\n        protects; protected ones, least recently used first, only when no other free block is left."""\n        queue = self.free_block_queue\n        protected = self.arc3_protected\n        take: list[KVCacheBlock] = []\n        kept: list[KVCacheBlock] = []\n        block = queue.fake_free_list_head.next_free_block\n        end = queue.fake_free_list_tail\n        while block is not end and len(take) < num_blocks:\n            entry = protected.get(block.block_id)\n            if entry is not None and block.block_hash is not None and entry[0] == block.block_hash:\n                kept.append(block)\n            else:\n                take.append(block)\n            block = block.next_free_block\n        if len(take) < num_blocks:\n            evicted = kept[: num_blocks - len(take)]\n            for b in evicted:\n                protected.pop(b.block_id, None)\n            self.arc3_protected_evictions += len(evicted)\n            take += evicted\n        for b in take:\n            queue.remove(b)\n        return take\n\n    def arc3_protect(self, pairs) -> None:\n        """arcagi3 runtime_patches session-retention: protect (block, hash) pairs (counted per holder)."""\n        for block, block_hash in pairs:\n            entry = self.arc3_protected.get(block.block_id)\n            if entry is not None and entry[0] == block_hash:\n                entry[1] += 1\n            else:\n                self.arc3_protected[block.block_id] = [block_hash, 1]\n\n    def arc3_unprotect(self, pairs, demote: bool = False) -> None:\n        """arcagi3 runtime_patches session-retention: drop one protection of each pair (a pair whose block was\n        evicted or re-cached meanwhile is skipped); demote: blocks left unprotected go to the front of the free\n        queue, still cached."""\n        front = []\n        for block, block_hash in pairs:\n            entry = self.arc3_protected.get(block.block_id)\n            if entry is None or entry[0] != block_hash:\n                continue\n            entry[1] -= 1\n            if entry[1] > 0:\n                continue\n            del self.arc3_protected[block.block_id]\n            if demote and not block.is_null and block.ref_cnt == 0 and block.block_hash == block_hash:\n                front.append(block)\n        for block in front:\n            self.free_block_queue.remove(block)\n        self.free_block_queue.prepend_n(front)\n\n    def arc3_session_record(self, session: str, pairs, now: float) -> None:\n        """arcagi3 runtime_patches session-retention: replace a session\'s protected set (pairs None: the session\n        ended, its blocks go to the front of the free queue)."""\n        old = self.arc3_sessions.pop(session, None)\n        if pairs is not None:\n            self.arc3_protect(pairs)\n            self.arc3_sessions[session] = (now, pairs)\n        if old is not None:\n            self.arc3_unprotect(old[1], demote=pairs is None)\n\n    def arc3_session_expire(self, now: float, idle_s: float) -> None:\n        for session, (t, pairs) in list(self.arc3_sessions.items()):\n            if now - t > idle_s:\n                del self.arc3_sessions[session]\n                self.arc3_unprotect(pairs)\n\n    def arc3_protect_running(self, request_id: str, pairs) -> None:\n        self.arc3_protect(pairs)\n        self.arc3_running_protected.setdefault(request_id, []).extend(pairs)\n\n    def arc3_unprotect_running(self, request_id: str) -> None:\n        self.arc3_unprotect(self.arc3_running_protected.pop(request_id, ()))\n\n    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:\n'), ('        getattr(self, "arc3_evict_first", set()).clear()\n', '        getattr(self, "arc3_evict_first", set()).clear()\n        for name in ("arc3_protected", "arc3_sessions", "arc3_running_protected"):  # session-retention\n            getattr(self, name, {}).clear()\n')]}, {'file': 'vllm/v1/core/single_type_kv_cache_manager.py', 'edits': [('                        (block, block.block_hash) for block in released if block.block_hash is not None\n                    )\n                    self.block_pool.free_blocks(released)\n', '                        (block, block.block_hash) for block in released if block.block_hash is not None\n                    )\n                    self.block_pool.free_blocks(released)\n                    # arcagi3 runtime_patches session-retention: protected while the request runs (the\n                    # resume point when the next turn re-tokenizes this reply)\n                    self.block_pool.arc3_protect_running(\n                        request_id, [(b, b.block_hash) for b in released if b.block_hash is not None]\n                    )\n')]}, {'file': 'vllm/v1/core/kv_cache_manager.py', 'edits': [('        self._arc3_register_decode_tail(request)  # arcagi3 decode-ckpt\n        self.coordinator.free(request.request_id)\n', '        self._arc3_register_decode_tail(request)  # arcagi3 decode-ckpt\n        self._arc3_session_retain(request)  # arcagi3 session-retention\n        self.coordinator.free(request.request_id)\n'), ('    def _arc3_register_decode_tail(self, request: Request) -> None:\n', '    def _arc3_session_retain(self, request: Request) -> None:\n        """arcagi3 runtime_patches session-retention: a request tagged vllm_xargs arc_session leaves the cached\n        blocks it holds (attention chain, decode checkpoint, prompt-tail states) protected as its session\'s resume\n        context until the session\'s next finish, arc_release or VLLM_ARC3_SESSION_IDLE_S without one; its running\n        protection (released prompt-tail states) ends."""\n        import os\n        import time\n\n        pool = self.block_pool\n        rid = request.request_id\n        params = request.sampling_params\n        xargs = (params.extra_args if params is not None else None) or {}\n        session = xargs.get("arc_session")\n        now = time.time()\n        if session is not None and self.enable_caching:\n            if xargs.get("arc_release"):\n                # (the harness releases a game when it ends or trims its context; a release that arrived before\n                # the session\'s newest turn finished is stale: it would drop the post-trim context)\n                record = pool.arc3_sessions.get(str(session))\n                if record is None or record[0] <= request.arrival_time:\n                    pool.arc3_session_record(str(session), None, now)\n            else:\n                seen: set[int] = set()\n                pairs = []\n                held = [b for b, h in pool.arc3_running_protected.get(rid, ()) if b.block_hash == h]\n                for m in self.coordinator.single_type_managers:\n                    held += m.req_to_blocks.get(rid) or ()\n                    held.append((getattr(m, "_arc3_dcb", None) or {}).get(rid))\n                    held.append((getattr(m, "_retained_tail_blocks", None) or {}).get(rid))\n                for block in held:\n                    if (block is not None and not block.is_null and block.block_hash is not None\n                            and block.block_id not in seen):\n                        seen.add(block.block_id)\n                        pairs.append((block, block.block_hash))\n                if pairs:  # (an abort before any allocation keeps the previous turn\'s set)\n                    pool.arc3_session_record(str(session), pairs, now)\n        pool.arc3_unprotect_running(rid)\n        if now - getattr(self, "_arc3_session_swept", 0.0) > 5.0:\n            pool.arc3_session_expire(now, float(os.environ.get("VLLM_ARC3_SESSION_IDLE_S", "300")))\n            if now - getattr(self, "_arc3_session_logged", 0.0) > 60.0:\n                from vllm.logger import init_logger\n\n                init_logger("vllm.arc3sess").info(\n                    "ARC3SESS sessions=%d protected=%d running=%d protected_evictions=%d free=%d",\n                    len(pool.arc3_sessions), len(pool.arc3_protected), len(pool.arc3_running_protected),\n                    pool.arc3_protected_evictions, pool.get_num_free_blocks(),\n                )\n                self._arc3_session_logged = now\n            self._arc3_session_swept = now\n\n    def _arc3_register_decode_tail(self, request: Request) -> None:\n')]}]},
    {'id': 'reply-token-pin', 'default': False, 'why': "arcagi's reply_token_pin_patch (ARC_REPLY_PIN=1, default 0): replies the tokenizer would split differently keep the model's generated ids, spliced back into later prompts' assistant spans after tokenization (same text), so a re-tokenized last reply still resumes at the reply end instead of the prompt-tail fallback. One API server process (the store is in its memory).", 'files': [{'file': 'vllm/renderers/base.py', 'edits': [('            prompt = params.apply_pre_tokenization(self.tokenizer, prompt)  # type: ignore[arg-type]\n            prompt = self._tokenize_prompt(prompt, params)\n', '            prompt = params.apply_pre_tokenization(self.tokenizer, prompt)  # type: ignore[arg-type]\n            prompt = self._tokenize_prompt(prompt, params)\n            from vllm.v1.engine.output_processor import _arc_reply_pins  # arcagi3 runtime_patches reply-token-pin\n            if _arc_reply_pins.ON and "prompt_token_ids" in prompt:\n                prompt["prompt_token_ids"] = _arc_reply_pins.splice(self.tokenizer, prompt["prompt_token_ids"])\n'), ('            prompt = params.apply_pre_tokenization(self.tokenizer, prompt)  # type: ignore[arg-type]\n            prompt = await self._tokenize_prompt_async(prompt, params)\n', '            prompt = params.apply_pre_tokenization(self.tokenizer, prompt)  # type: ignore[arg-type]\n            prompt = await self._tokenize_prompt_async(prompt, params)\n            from vllm.v1.engine.output_processor import _arc_reply_pins  # arcagi3 runtime_patches reply-token-pin\n            if _arc_reply_pins.ON and "prompt_token_ids" in prompt:\n                prompt["prompt_token_ids"] = _arc_reply_pins.splice(self.tokenizer, prompt["prompt_token_ids"])\n')]}, {'file': 'vllm/v1/engine/output_processor.py', 'edits': [('from vllm.v1.outputs import SamplingMaskLists\n', 'from vllm.v1.outputs import SamplingMaskLists\n\n# arcagi3 runtime_patches reply-token-pin: arcagi\'s vllm/_arc_reply_pins.py (the reply-token pin store), built\n# from its source here (the patches edit existing files only)\n_ARC_REPLY_PINS_SRC = \'"""Reply-token pins (reply_token_pin_patch.py): canonical -> generated token ids of replies whose text the tokenizer\\nsplits differently than the model did.  # REPLY_TOKEN_PIN_PATCH"""\\nimport collections\\nimport os\\nimport threading\\n\\nON = os.environ.get("ARC_REPLY_PIN", "0") == "1"\\nHEAD = 32                     # leading canonical tokens that key an entry\\nCAP_TOKENS = int(os.environ.get("ARC_REPLY_PIN_CAP_TOKENS", "20000000"))\\n_lock = threading.Lock()\\n_entries = collections.OrderedDict()   # id -> (canon, gen, canon_bounds, gen_index)\\n_by_head = {}                           # hash(tuple(canon[:HEAD])) -> [id, ...]\\n_tokens = 0\\n_next_id = 0\\n_ids = None                             # (assistant prefix ids, im_end id)\\n_stats = collections.Counter()\\n\\n\\ndef _setup(tokenizer):\\n    global _ids\\n    if _ids is None:\\n        prefix = list(tokenizer.encode("<|im_start|>assistant\\\\n<think>\\\\n", add_special_tokens=False))\\n        im_end = list(tokenizer.encode("<|im_end|>", add_special_tokens=False))\\n        _ids = (prefix, im_end[0] if len(im_end) == 1 else None)\\n    return _ids\\n\\n\\ndef _bounds(tokenizer, ids):\\n    """Cumulative byte offsets of the token boundaries (byte-level BPE: a token string\\\'s length is its byte count)."""\\n    out, b = [0], 0\\n    for t in tokenizer.convert_ids_to_tokens(list(ids)):\\n        b += len(t)\\n        out.append(b)\\n    return out\\n\\n\\ndef record(tokenizer, gen_ids):\\n    """A finished reply: keep its generated ids when encoding its text gives other ids."""\\n    global _tokens, _next_id\\n    try:\\n        _, im_end = _setup(tokenizer)\\n        ids = list(gen_ids)\\n        if ids and ids[-1] == im_end:\\n            ids = ids[:-1]\\n        if len(ids) < HEAD:\\n            return\\n        canon = list(tokenizer.encode(tokenizer.decode(ids, skip_special_tokens=False), add_special_tokens=False))\\n        if canon == ids:\\n            _stats["same"] += 1\\n            return\\n        cb, gb = _bounds(tokenizer, canon), _bounds(tokenizer, ids)\\n        if cb[-1] != gb[-1]:          # the text round trip changed bytes: nothing safe to pin\\n            _stats["bytes_differ"] += 1\\n            return\\n        gen_index = {off: i for i, off in enumerate(gb)}\\n        with _lock:\\n            eid = _next_id\\n            _next_id += 1\\n            _entries[eid] = (canon, ids, cb, gen_index)\\n            _by_head.setdefault(hash(tuple(canon[:HEAD])), []).append(eid)\\n            _tokens += len(canon) + len(ids)\\n            _stats["kept"] += 1\\n            while _tokens > CAP_TOKENS and _entries:\\n                old, (c, g, _, _) = _entries.popitem(last=False)\\n                _tokens -= len(c) + len(g)\\n                lst = _by_head.get(hash(tuple(c[:HEAD])))\\n                if lst and old in lst:\\n                    lst.remove(old)\\n    except Exception:  # noqa: BLE001 -- never break a request over a pin\\n        _stats["record_error"] += 1\\n\\n\\ndef _match(span):\\n    best = None\\n    for eid in _by_head.get(hash(tuple(span[:HEAD])), ()):\\n        entry = _entries.get(eid)\\n        if entry is None:\\n            continue\\n        canon, gen, cb, gen_index = entry\\n        n = min(len(span), len(canon))\\n        lcp = 0\\n        while lcp < n and span[lcp] == canon[lcp]:\\n            lcp += 1\\n        if lcp < HEAD:\\n            continue\\n        cut = lcp                   # the last shared boundary inside the common prefix\\n        while cut > 0 and cb[cut] not in gen_index:\\n            cut -= 1\\n        if cut and (best is None or cut > best[0]):\\n            best = (cut, gen[:gen_index[cb[cut]]])\\n    return best\\n\\n\\ndef splice(tokenizer, ids):\\n    """The prompt\\\'s assistant reply spans with their pinned generated ids (the same list when nothing is pinned)."""\\n    if not _entries:\\n        return ids\\n    try:\\n        prefix, im_end = _setup(tokenizer)\\n        if im_end is None or not prefix:\\n            return ids\\n        out, cursor, pos, n, first, k = [], 0, 0, len(ids), prefix[0], len(prefix)\\n        with _lock:\\n            while True:\\n                try:\\n                    s = ids.index(first, pos)\\n                except ValueError:\\n                    break\\n                if ids[s:s + k] != prefix:\\n                    pos = s + 1\\n                    continue\\n                a = s + k\\n                try:\\n                    e = ids.index(im_end, a)\\n                except ValueError:\\n                    break           # (the generation prompt: no reply yet)\\n                if e - a >= HEAD:\\n                    m = _match(ids[a:e])\\n                    if m is not None:\\n                        cut, gen = m\\n                        out.extend(ids[cursor:a])\\n                        out.extend(gen)\\n                        cursor = a + cut\\n                        _stats["spliced"] += 1\\n                pos = e + 1\\n        if not cursor:\\n            return ids\\n        out.extend(ids[cursor:])\\n        return out\\n    except Exception:  # noqa: BLE001\\n        _stats["splice_error"] += 1\\n        return ids\\n\'\n\n\ndef _arc_make_reply_pins():\n    import types\n\n    mod = types.ModuleType("vllm._arc_reply_pins")\n    exec(compile(_ARC_REPLY_PINS_SRC, "vllm/_arc_reply_pins.py", "exec"), mod.__dict__)\n    return mod\n\n\n_arc_reply_pins = _arc_make_reply_pins()\n'), ('                else:\n                    self._finish_request(req_state)\n                    if not engine_core_output.finished:\n', '                else:\n                    from vllm.v1.engine.output_processor import _arc_reply_pins  # arcagi3 runtime_patches reply-token-pin\n                    if _arc_reply_pins.ON and req_state.detokenizer is not None and self.tokenizer is not None:\n                        _arc_reply_pins.record(self.tokenizer, req_state.detokenizer.output_token_ids)\n                        _arc_reply_pins._arc3_n = getattr(_arc_reply_pins, "_arc3_n", 0) + 1\n                        if _arc_reply_pins._arc3_n % 100 == 0:\n                            from vllm.logger import init_logger\n\n                            init_logger("vllm.arc3pin").info("ARC3PIN %s", dict(_arc_reply_pins._stats))\n                    self._finish_request(req_state)\n                    if not engine_core_output.finished:\n')]}]},
    {'id': 'dev-ckpt-trace', 'default': False, 'requires': ['decode-ckpt'], 'why': "(dev) ARC3TRACE log lines: every finish's decode-checkpoint registration (or the failing condition) and prompt-tail fallback states; watched resume-point blocks evicted while cached or put at the free queue's front (with the call chain).", 'files': [{'file': 'vllm/v1/core/kv_cache_manager.py', 'edits': [('        registered = self._arc3_register_decode_tail_inner(request)\n        self._arc3_settle_consumed(request, registered)\n', '        registered = self._arc3_register_decode_tail_inner(request)\n        self._arc3_trace_finish(request, registered)  # arcagi3 dev-ckpt-trace\n        self._arc3_settle_consumed(request, registered)\n'), ('    def _arc3_register_decode_tail(self, request: Request) -> None:\n', '    def _arc3_trace_finish(self, request: Request, registered: bool) -> None:\n        """arcagi3 runtime_patches dev-ckpt-trace: log a finished request\'s resume points, watch their blocks."""\n        import time\n\n        from vllm.logger import init_logger\n        from vllm.v1.core import single_type_kv_cache_manager as _stkm\n\n        rid = request.request_id\n        pool = self.block_pool\n        watch = pool.free_block_queue.arc3_watch\n        now = time.time()\n        unit = _stkm.ARC3_DECODE_CKPT or 128\n        mambas = [m for m in self.coordinator.single_type_managers if hasattr(m, "_arc3_dcb")]\n        starts = {m._arc3_dcb_start.get(rid) for m in mambas}\n        start = next(iter(starts)) if len(starts) == 1 else None\n        boundary = (request.num_tokens - 1) // unit * unit\n        reason = "-"\n        if not registered:\n            params = request.sampling_params\n            if request.status not in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED):\n                reason = f"status {request.status.name}"\n            elif params is not None and (params.eos_token_id is not None) + len(params.stop_token_ids or ()) > 8:\n                reason = "stop ids"\n            elif start is None:\n                reason = f"starts {sorted(map(str, starts))}"\n            elif boundary <= start:\n                reason = f"boundary {boundary} <= start {start}"\n            elif boundary // unit > len(request.block_hashes):\n                reason = f"hashes {len(request.block_hashes)} < {boundary // unit}"\n            elif request.status == RequestStatus.FINISHED_LENGTH_CAPPED:\n                reason = "capped margin"\n            else:\n                reason = "dcb unhashed"\n        dcbs, fbs = [], []\n        for m in mambas:\n            dcb = m._arc3_dcb.get(rid)\n            linked = list(m._arc3_released.get(rid, ()))\n            if dcb is not None:\n                hashed = dcb.block_hash is not None\n                dcbs.append(f"{dcb.block_id}@{dcb.block_hash_num_tokens if hashed else \'-\'}")\n                if hashed:\n                    watch[dcb.block_id] = (rid, "dcb", dcb.block_hash_num_tokens, dcb.block_hash, now)\n                linked += list(pool.arc3_superseded.get(dcb.block_id, ()))\n            for b, h in linked:\n                live = not b.is_null and h is not None and b.block_hash == h\n                fbs.append(f"{b.block_id}@{b.block_hash_num_tokens if live else \'gone\'}")\n            held = []\n            tail = m._retained_tail_blocks.get(rid)\n            if tail is not None:\n                held.append(tail)\n            idx = m._retained_state_block_idx.get(rid)\n            if idx is not None:\n                held.append(m.req_to_blocks[rid][idx])\n            for b in held:\n                if not b.is_null and b.block_hash is not None:\n                    fbs.append(f"{b.block_id}@{b.block_hash_num_tokens}(held)")\n                    watch[b.block_id] = (rid, "tail", b.block_hash_num_tokens, b.block_hash, now)\n        init_logger("vllm.arc3trace").info(\n            "ARC3TRACE finish %s prompt %d tokens %d %s registered %s (%s) start %s boundary %d dcb %s fallback %s "\n            "free %d", rid, request.num_prompt_tokens, request.num_tokens, request.status.name, registered, reason,\n            start, boundary, ",".join(dcbs) or "-", ",".join(fbs) or "-", pool.get_num_free_blocks(),\n        )\n\n    def _arc3_register_decode_tail(self, request: Request) -> None:\n')]}, {'file': 'vllm/v1/core/single_type_kv_cache_manager.py', 'edits': [('                        (block, block.block_hash) for block in released if block.block_hash is not None\n                    )\n                    self.block_pool.free_blocks(released)\n', '                        (block, block.block_hash) for block in released if block.block_hash is not None\n                    )\n                    self.block_pool.free_blocks(released)\n                    _w = self.block_pool.free_block_queue.arc3_watch  # arcagi3 dev-ckpt-trace\n                    for _b in released:\n                        if _b.block_hash is not None:\n                            _w[_b.block_id] = (request_id, "fb", _b.block_hash_num_tokens, _b.block_hash,\n                                               __import__("time").time())\n')]}, {'file': 'vllm/v1/core/block_pool.py', 'edits': [('        # Clean up metrics tracking first to prevent leaks\n        if self.metrics_collector:\n            self.metrics_collector.on_block_evicted(block)\n', '        _w = self.free_block_queue.arc3_watch  # arcagi3 dev-ckpt-trace: a watched block evicted\n        if _w:\n            _e = _w.pop(block.block_id, None)\n            if _e is not None and block.block_hash is not None and block.block_hash == _e[3]:\n                import time\n\n                from vllm.logger import init_logger\n\n                init_logger("vllm.arc3trace").info(\n                    "ARC3TRACE evict %s %s at %d, %.1f s after %s, free %d", _e[0], _e[1], _e[2],\n                    time.time() - _e[4], "release" if _e[1] == "fb" else "finish",\n                    self.free_block_queue.num_free_blocks,\n                )\n        # Clean up metrics tracking first to prevent leaks\n        if self.metrics_collector:\n            self.metrics_collector.on_block_evicted(block)\n')]}, {'file': 'vllm/v1/core/kv_cache_utils.py', 'edits': [('    def prepend_n(self, blocks: list[KVCacheBlock]) -> None:\n        """Put a list of blocks at the front of the free list."""\n', '    # arcagi3 runtime_patches dev-ckpt-trace: block id -> (request id, kind, position, hash, time)\n    arc3_watch: dict = {}\n\n    def prepend_n(self, blocks: list[KVCacheBlock]) -> None:\n        """Put a list of blocks at the front of the free list."""\n        if FreeKVCacheBlockQueue.arc3_watch and blocks:  # dev-ckpt-trace: a watched block to the front\n            import time\n            import traceback\n\n            from vllm.logger import init_logger\n\n            for _b in blocks:\n                _e = FreeKVCacheBlockQueue.arc3_watch.get(_b.block_id)\n                if _e is not None and _b.block_hash is not None and _b.block_hash == _e[3]:\n                    _who = " < ".join(f.name for f in traceback.extract_stack(limit=6)[:-1][::-1])\n                    init_logger("vllm.arc3trace").info(\n                        "ARC3TRACE front %s %s at %d, %.1f s after %s, by %s", _e[0], _e[1], _e[2],\n                        time.time() - _e[4], "release" if _e[1] == "fb" else "finish", _who,\n                    )\n')]}]},
    {'id': 'tool-call-roundtrip', 'default': False, 'why': "A tool call renders in later prompts exactly as the model wrote it: the API server keeps each returned call's own body (by call id) and the chat template's tool-call branch prints it verbatim, instead of re-rendering the parser's typed, re-serialized arguments (['A','B'] -> ['A', 'B'], True -> true, a malformed call's lost text), which broke the prefix-cache match inside the reply. The client still gets typed arguments. Non-streaming responses; one API server process.", 'files': [{'file': 'vllm/entrypoints/chat_utils.py', 'edits': [('def load_chat_template(\n', '# arcagi3 runtime_patches tool-call-roundtrip: tool call id -> (name, arguments JSON returned to the client, the\n# model\'s own body of that call). The tool parser returns typed, re-serialized arguments (an array the model wrote\n# ["A","B"] comes back as ["A", "B"]; a malformed call loses the text it could not place); rendered from them, the next\n# prompt would differ from the generated tokens inside the reply and the prefix cache would stop there.\n_ARC3_RAW_TOOL_BODIES: dict[str, tuple[str, str, str]] = {}\n_ARC3_RAW_TOOL_CAP = 100_000\n_ARC3_TOOL_ARGS_OPEN = "{%- if tool_call.arguments is defined and tool_call.arguments != \'\' %}"\n\n\ndef arc3_record_raw_tool_call(call_id, name: str, arguments: str, raw_name: str, raw_body: str) -> None:\n    """Keep the model\'s body of a returned tool call. The template renders \'<function=\' + name + \'>\\\\n\' + body +\n    \'</function>\': kept only when the model\'s name text and the newline after it render the same."""\n    if not call_id or raw_name != name or not raw_body.startswith("\\n"):\n        return\n    _ARC3_RAW_TOOL_BODIES.pop(call_id, None)\n    _ARC3_RAW_TOOL_BODIES[call_id] = (name, arguments, raw_body[1:])\n    while len(_ARC3_RAW_TOOL_BODIES) > _ARC3_RAW_TOOL_CAP:\n        del _ARC3_RAW_TOOL_BODIES[next(iter(_ARC3_RAW_TOOL_BODIES))]\n\n\ndef _arc3_raw_tool_template(template: str | None) -> str | None:\n    """A Qwen3 chat template whose tool calls render the model\'s own body when the history message carries it."""\n    if template is None or template.count(_ARC3_TOOL_ARGS_OPEN) != 1:\n        return template\n    return template.replace(\n        _ARC3_TOOL_ARGS_OPEN,\n        "{%- if tool_call.arc3_raw_body is defined %}{{- tool_call.arc3_raw_body }}"\n        "{%- elif tool_call.arguments is defined and tool_call.arguments != \'\' %}",\n    )\n\n\ndef load_chat_template(\n'), ('    return _cached_load_chat_template(chat_template, is_literal=is_literal)\n', '    # (arcagi3 runtime_patches tool-call-roundtrip: the tool-call branch renders a kept body verbatim)\n    return _arc3_raw_tool_template(_cached_load_chat_template(chat_template, is_literal=is_literal))\n'), ('                # if arguments is None or empty string, set to {}\n', '                # arcagi3 runtime_patches tool-call-roundtrip: the model\'s own body of this call, when kept\n                raw = _ARC3_RAW_TOOL_BODIES.get(item.get("id") or "")\n                if (\n                    raw is not None\n                    and raw[0] == function.get("name")\n                    and raw[1] == function.get("arguments")\n                ):\n                    function["arc3_raw_body"] = raw[2]\n                # if arguments is None or empty string, set to {}\n')]}, {'file': 'vllm/parser/engine/parser_engine.py', 'edits': [('                self._ensure_tool_id(slot, name)\n                args_json = self._fix_arg_types(args_json, name)\n', "                self._ensure_tool_id(slot, name)\n                args_json = self._fix_arg_types(args_json, name)\n                # arcagi3 runtime_patches tool-call-roundtrip: keep the model's own body of this call\n                from vllm.entrypoints.chat_utils import arc3_record_raw_tool_call\n\n                arc3_record_raw_tool_call(slot.id, name, args_json, slot.name, raw_body)\n")]}]},
    {'id': 'swa-decode-tail', 'default': False, 'requires': ['decode-ckpt', 'swa-fine-hits'], 'why': "decode-ckpt's reply-end resume point for sliding-window groups (a DFlash drafter): decode-ckpt registered only the full-attention tails and the mamba decode-checkpoint blocks, and a hybrid hit is the minimum over the groups, so with DFlash every next turn fell back to the prompt tail and re-prefilled the reply. At the finish the sliding-window manager hashes its window blocks behind the reply-end boundary (the reachable-block mask hashed none of the decode's) and adds a partial entry on the tail, with the lookahead token (SETTLE / evict-first track the next turn's copy). With a window that is a multiple of the unit (DFlash2: 2048) the window is always still allocated at the finish; otherwise a freed window block skips the registration.", 'files': [{'file': 'vllm/v1/core/single_type_kv_cache_manager.py', 'edits': [('        self.extra_retained_tokens = kv_cache_spec.extra_retained_tokens\n\n    def cache_blocks(\n', '        self.extra_retained_tokens = kv_cache_spec.extra_retained_tokens\n\n    def arc3_register_decode_tail(self, request: Request, num_tokens: int, token: int) -> None:\n        """arcagi3 runtime_patches swa-decode-tail: decode-ckpt\'s reply-end entry for a sliding-window group. A\n        fine-grained hit at ``num_tokens`` (swa-fine-hits) reads the tail block there and the full blocks back to the\n        window start; the reachable-block mask hashed none of the decode\'s blocks, so they are hashed here while the\n        finished request still holds them. The tail gets a partial entry (an extra key: the block keeps any prompt-tail\n        entry) and the lookahead token, as full attention records it."""\n        if (\n            not self.kv_cache_spec.prefix_cacheable\n            or self.cache_hit_alignment_tokens >= self.block_size\n        ):\n            return\n        from vllm.v1.core.kv_cache_utils import (\n            BlockHashListWithBlockSize,\n            make_block_hash_with_group_id,\n        )\n\n        pool = self.block_pool\n        blocks = self.req_to_blocks.get(request.request_id) or []\n        tail_idx = (num_tokens - 1) // self.block_size\n        first_idx = max(0, num_tokens - self.sliding_window + 1) // self.block_size\n        if tail_idx >= len(blocks) or any(b.is_null for b in blocks[first_idx : tail_idx + 1]):\n            return  # part of the window is gone: the next turn resumes at the prompt tail\n        full_hashes = BlockHashListWithBlockSize(\n            request.block_hashes, pool.hash_block_size, self.block_size\n        )\n        partial = num_tokens % self.block_size != 0\n        for i in range(first_idx, tail_idx if partial else tail_idx + 1):\n            pool._insert_block_hash(\n                make_block_hash_with_group_id(full_hashes[i], self.kv_cache_group_id),\n                blocks[i],\n                num_tokens=(i + 1) * self.block_size,\n            )\n        tail = blocks[tail_idx]\n        if partial:\n            pool._insert_block_hash(\n                make_block_hash_with_group_id(\n                    request.block_hashes[num_tokens // pool.hash_block_size - 1],\n                    self.kv_cache_group_id,\n                ),\n                tail,\n                num_tokens=num_tokens,\n            )\n        pool.arc3_lookahead.setdefault(tail.block_id, {})[num_tokens] = token\n\n    def cache_blocks(\n')]}]},
    {'id': 'pr-60767', 'default': False, 'why': "vLLM #60767 (NaN from freed sliding-window blocks, upstream DFlash acceptance 29% -> 41%), ported: the worker's block-table rows keep the ids of sliding-window blocks the manager freed below the window, and an attention tile straddling the window start still loads them (masked, but 0 * NaN = NaN). When the forward-pass tables are gathered, a sliding-window group's entries wholly below num_computed - (sliding_window - 1 + extra_retained_tokens) now point at the request's first entry in reach (a live block with finite KV; upstream uses the null block, which here holds dummy-run Mamba state under kv-packed-state-groups). Counted in kernel blocks. Only sliding-window groups (the DFlash drafter) change.", 'files': [{'file': 'vllm/v1/worker/gpu/block_table.py', 'edits': [('        slot_mapping_enabled: list[bool] | None = None,\n    ):\n        self.block_sizes = block_sizes\n', '        slot_mapping_enabled: list[bool] | None = None,\n        sliding_window_reach: list[int] | None = None,\n    ):\n        self.block_sizes = block_sizes\n'), ('        self._slot_mapping_enabled = slot_mapping_enabled\n', "        self._slot_mapping_enabled = slot_mapping_enabled\n        # arcagi3 runtime_patches pr-60767 (vLLM #60767): per group, how many tokens below a\n        # request's first scheduled position attention can still read\n        # (sliding_window - 1 + extra_retained_tokens); 0 = not a sliding-window\n        # group. Under context parallelism a block-table column is not a\n        # contiguous token range: off.\n        if sliding_window_reach is None or cp_size > 1:\n            sliding_window_reach = [0] * self.num_kv_cache_groups\n        assert len(sliding_window_reach) == self.num_kv_cache_groups\n        self._sliding_window_reach = sliding_window_reach\n        self.has_sliding_window_groups = any(r > 0 for r in sliding_window_reach)\n"), ('        self.slot_mapping_enabled = torch.tensor(\n            self._slot_mapping_enabled, dtype=torch.bool, device=self.device\n        )\n', '        self.slot_mapping_enabled = torch.tensor(\n            self._slot_mapping_enabled, dtype=torch.bool, device=self.device\n        )\n        self.sliding_window_reach = torch.tensor(\n            self._sliding_window_reach, dtype=torch.int32, device=self.device\n        )\n'), ('        out: tuple[torch.Tensor, ...] | None = None,\n        out_ptrs: torch.Tensor | None = None,\n    ) -> tuple[torch.Tensor, ...]:\n        if self.num_kv_cache_groups == 0:\n            return ()\n', "        out: tuple[torch.Tensor, ...] | None = None,\n        out_ptrs: torch.Tensor | None = None,\n        num_computed_tokens: torch.Tensor | None = None,\n    ) -> tuple[torch.Tensor, ...]:\n        # arcagi3 runtime_patches pr-60767: with num_computed_tokens ([max_num_reqs], indexed like\n        # the block tables), a sliding-window group's entries wholly below the\n        # reach of the request's first scheduled token point at its first entry\n        # in reach. The manager may have freed those blocks and they may be\n        # reused, while a KV tile straddling the window start still loads them:\n        # masked-out NaN in it reaches the output.\n        if self.num_kv_cache_groups == 0:\n            return ()\n        mask_sliding_window = (\n            self.has_sliding_window_groups and num_computed_tokens is not None\n        )\n        if not mask_sliding_window:\n            num_computed_tokens = self.sliding_window_reach  # unused by the kernel\n"), ('            self.num_blocks.gpu.stride(0),\n            num_reqs,\n            BLOCK_SIZE=1024,  # type: ignore\n        )\n        return tuple(bt[:num_reqs_padded] for bt in out)\n', '            self.num_blocks.gpu.stride(0),\n            num_reqs,\n            num_computed_tokens,\n            self.sliding_window_reach,\n            self.kernel_block_sizes_tensor,\n            MASK_SLIDING_WINDOW=mask_sliding_window,\n            BLOCK_SIZE=1024,  # type: ignore\n        )\n        return tuple(bt[:num_reqs_padded] for bt in out)\n'), ('    num_reqs,  # actual number of requests (for padding)\n    BLOCK_SIZE: tl.constexpr,\n):\n    # kv cache group id\n', '    num_reqs,  # actual number of requests (for padding)\n    num_computed_tokens_ptr,  # [max_num_reqs]\n    sliding_window_reach_ptr,  # [num_kv_cache_groups]\n    kernel_block_sizes_ptr,  # [num_kv_cache_groups]\n    MASK_SLIDING_WINDOW: tl.constexpr,\n    BLOCK_SIZE: tl.constexpr,\n):\n    # kv cache group id\n'), ('    for i in tl.range(0, num_blocks, BLOCK_SIZE):\n        offset = i + tl.arange(0, BLOCK_SIZE)\n        block_ids = tl.load(src_row_ptr + offset, mask=offset < num_blocks)\n        tl.store(dst_row_ptr + offset, block_ids, mask=offset < num_blocks)\n', '    # arcagi3 runtime_patches pr-60767: leading entries no query of this step can attend point at\n    # the first entry in reach (see BlockTables.gather_block_tables)\n    num_out = 0\n    first_in_reach = 0\n    if MASK_SLIDING_WINDOW:\n        reach = tl.load(sliding_window_reach_ptr + group_id)\n        first_pos = tl.load(num_computed_tokens_ptr + req_idx)\n        kernel_block_size = tl.load(kernel_block_sizes_ptr + group_id)\n        num_out = tl.where(\n            reach > 0, tl.maximum(first_pos - reach, 0) // kernel_block_size, 0\n        )\n        num_out = tl.minimum(num_out, tl.maximum(num_blocks - 1, 0))\n        first_in_reach = tl.load(src_row_ptr + num_out, mask=num_out < num_blocks, other=0)\n\n    for i in tl.range(0, num_blocks, BLOCK_SIZE):\n        offset = i + tl.arange(0, BLOCK_SIZE)\n        block_ids = tl.load(src_row_ptr + offset, mask=offset < num_blocks)\n        if MASK_SLIDING_WINDOW:\n            block_ids = tl.where(offset < num_out, first_in_reach, block_ids)\n        tl.store(dst_row_ptr + offset, block_ids, mask=offset < num_blocks)\n')]}, {'file': 'vllm/v1/worker/gpu/model_runner.py', 'edits': [('from vllm.v1.kv_cache_interface import (\n    KVCacheConfig,\n    MambaSpec,\n    UniformTypeKVCacheSpecs,\n)\n', 'from vllm.v1.kv_cache_interface import (\n    KVCacheConfig,\n    MambaSpec,\n    SlidingWindowSpec,\n    UniformTypeKVCacheSpecs,\n)\n'), ('        slot_mapping_enabled = []\n        for kv_cache_group in kv_cache_config.kv_cache_groups:\n', '        slot_mapping_enabled = []\n        sliding_window_reach = []  # arcagi3 runtime_patches pr-60767\n        for kv_cache_group in kv_cache_config.kv_cache_groups:\n'), ('            slot_mapping_enabled.append(layer_spec.uses_slot_mapping)\n', '            slot_mapping_enabled.append(layer_spec.uses_slot_mapping)\n            sliding_window_reach.append(\n                layer_spec.sliding_window - 1 + layer_spec.extra_retained_tokens\n                if isinstance(layer_spec, SlidingWindowSpec)\n                else 0\n            )\n'), ('            slot_mapping_enabled=slot_mapping_enabled,\n            cp_size=self.dcp_size,\n', '            slot_mapping_enabled=slot_mapping_enabled,\n            sliding_window_reach=sliding_window_reach,\n            cp_size=self.dcp_size,\n'), ('        block_tables = self.block_tables.gather_block_tables(\n            input_batch.idx_mapping,\n            num_reqs_padded=input_batch.num_reqs_after_padding,\n        )\n', '        block_tables = self.block_tables.gather_block_tables(\n            input_batch.idx_mapping,\n            num_reqs_padded=input_batch.num_reqs_after_padding,\n            num_computed_tokens=self.req_states.num_computed_tokens.gpu,  # arcagi3 runtime_patches pr-60767\n        )\n')]}]},
    {'id': 'dev-expert-mask-live', 'default': False, 'requires': ['expert-mask'], 'why': "Dev only: VLLM_ARC3_EXPERT_MASK_LIVE=FILE - expert masking switched while the server runs: every MoE block's router gate gets a bias buffer that a thread rewrites in place (-3e4 on the experts FILE lists) whenever FILE ({layer: [ids]} JSON) changes, then writes FILE.applied. For KL sweeps over many pruning masks on one server (runtime_patches/dev/prune/tools/kl_sweep.py). Unpruned model only.", 'file': 'vllm/models/qwen4_exp/nvidia/model.py', 'edits': [('def _arc3_expert_mask(block, prefix: str) -> None:\n', 'def _arc3_expert_mask(block, prefix: str) -> None:\n    import os\n\n    if os.environ.get("VLLM_ARC3_EXPERT_MASK_LIVE"):  # arcagi3 runtime_patches dev-expert-mask-live\n        _arc3_expert_mask_live(block, prefix)\n    else:\n        _arc3_expert_mask_static(block, prefix)\n\n\n_ARC3_LIVE_BIAS: dict = {}\n\n\ndef _arc3_expert_mask_live(block, prefix: str) -> None:\n    """arcagi3 runtime_patches dev-expert-mask-live: VLLM_ARC3_EXPERT_MASK_LIVE=FILE - the block\'s router gate gets a bias\n    buffer (zeros), registered for the mask thread, which rewrites it in place whenever FILE changes."""\n    import os\n    import re\n\n    m = re.search(r"layers\\.(\\d+)\\.mlp$", prefix)\n    if m is None:\n        return\n    gate = block.gate\n    bias = torch.zeros(gate.weight.shape[0], dtype=gate.weight.dtype, device=gate.weight.device)\n    del gate._parameters["bias"]\n    gate.register_buffer("bias", bias, persistent=False)\n    _ARC3_LIVE_BIAS[int(m.group(1))] = bias\n    if len(_ARC3_LIVE_BIAS) == 1:\n        _arc3_mask_live_thread(os.environ["VLLM_ARC3_EXPERT_MASK_LIVE"])\n\n\ndef _arc3_mask_live_load(path: str) -> dict:\n    import json\n\n    try:\n        with open(path) as f:\n            return {int(k): [int(x) for x in v] for k, v in json.load(f).items()}\n    except FileNotFoundError:\n        return {}\n\n\ndef _arc3_mask_live_apply(masks: dict) -> int:\n    n = 0\n    for layer, bias in list(_ARC3_LIVE_BIAS.items()):\n        new = torch.zeros_like(bias)\n        ids = [e for e in masks.get(layer, ()) if 0 <= e < new.shape[0]]\n        if ids:\n            new[torch.tensor(ids, device=new.device)] = -3.0e4\n        bias.copy_(new)\n        n += len(ids)\n    return n\n\n\ndef _arc3_mask_live_thread(path: str) -> None:\n    import os\n    import threading\n    import time\n\n    def run():\n        dev = next(iter(_ARC3_LIVE_BIAS.values())).device\n        stream = None\n        if dev.type == "cuda":\n            torch.cuda.set_device(dev)\n            stream = torch.cuda.Stream(device=dev)\n        last = None\n        while True:\n            try:\n                mt = os.stat(path).st_mtime_ns if os.path.exists(path) else 0\n                key = (mt, len(_ARC3_LIVE_BIAS))  # (re-applied as layers register during the model build)\n                if key != last:\n                    masks = _arc3_mask_live_load(path) if mt else {}\n                    if stream is not None:\n                        with torch.cuda.stream(stream):\n                            n = _arc3_mask_live_apply(masks)\n                        stream.synchronize()\n                    else:\n                        n = _arc3_mask_live_apply(masks)\n                    last = key\n                    with open(path + ".applied", "w") as f:\n                        f.write(f"{mt} {n}\\n")\n            except Exception:  # noqa: BLE001 -- dev tooling never breaks serving\n                pass\n            time.sleep(0.5)\n\n    threading.Thread(target=run, daemon=True, name="arc3-mask-live").start()\n\n\ndef _arc3_expert_mask_static(block, prefix: str) -> None:\n')]},
    {'id': 'dev-router-stats', 'default': False, 'requires': ['router-topk-triton'], 'why': "Dev only: ARC3_ROUTER_STATS=FILE - per MoE layer and expert, the routings, the summed router weight, the top-1 picks and a pick-weight histogram (<= 0.1 / 0.25 / 0.4 / above) of every routed token (prefill and decode, CUDA-graph safe), written every ARC3_ROUTER_STATS_EVERY seconds, each dump also kept in FILE.snaps/: the data for expert-pruning masks from real (eval) traffic, specialists included. 'stats_decode' in the same file: the decode batches alone (FULL CUDA graphs = the generated tokens). ARC3_ROUTER_TOPK_DUMP=DIR (eager calls): every row's top-k per layer, flushed per request (token_classes.py).", 'file': 'vllm/model_executor/layers/fused_moe/router/fused_topk_router.py', 'edits': [('_ARC3_ROUTER_KERNEL = None\n', '_ARC3_ROUTER_KERNEL = None\n\n\n# arcagi3 runtime_patches dev-router-stats: ARC3_ROUTER_STATS=FILE (dev only) - per MoE layer and expert, the routings\n# and the summed router weight of every routed token (prefill and decode; CUDA-graph safe: index_add_ into buffers made\n# at the layer\'s first, eager call; padded rows carry id -1 and are skipped), written by a daemon thread every\n# ARC3_ROUTER_STATS_EVERY seconds (60) as {"t": time, "stats": {layer name: float64 [8, E] = routings, router weight,\n# [calls, routed rows, 0...], top-1 picks (the row\'s largest weight), picks by weight <= 0.1 / <= 0.25 / <= 0.4 / > 0.4}},\n# cumulative since startup (subtract a snapshot taken before the traffic starts); every dump is also kept, float32, in\n# FILE.snaps/<epoch seconds>.pt (per-minute deltas: which experts spike when). "stats_decode": the same counts for the\n# rows routed in FULL CUDA graphs only = the decode batches (the generated tokens: reasoning, tool calls, answers)\n_ARC3_RSTATS: dict = {}\n_ARC3_RSTATS_DEC: dict = {}\n\n\ndef _arc3_router_stats(topk_indices, topk_weights, num_experts):\n    import os\n    import sys\n\n    path = os.environ.get("ARC3_ROUTER_STATS")\n    dump = os.environ.get("ARC3_ROUTER_TOPK_DUMP")\n    if not (path or dump) or not topk_indices.is_cuda or topk_indices.dim() != 2:\n        return\n    fr, name = sys._getframe(1), None\n    for _ in range(40):\n        if fr is None:\n            break\n        s = fr.f_locals.get("self")\n        n = getattr(s, "layer_name", None) if s is not None else None\n        if isinstance(n, str) and "experts" in n:\n            name = n\n            break\n        fr = fr.f_back\n    name = name or f"unknown_{num_experts}"\n    if dump and not torch.cuda.is_current_stream_capturing():\n        _arc3_topk_dump(dump, name, topk_indices, topk_weights)\n    if not path:\n        return\n    buf = _ARC3_RSTATS.get(name)\n    if buf is None:\n        if torch.cuda.is_current_stream_capturing():\n            return  # (a layer first seen while capturing: not counted)\n        buf = _ARC3_RSTATS[name] = torch.zeros(8, num_experts, dtype=torch.float64, device=topk_indices.device)\n        _ARC3_RSTATS_DEC[name] = torch.zeros_like(buf)\n        if len(_ARC3_RSTATS) == 1:\n            _arc3_router_stats_thread(path, topk_indices.device)\n    bufs = (buf, _ARC3_RSTATS_DEC[name]) if _arc3_full_graph() else (buf,)\n    ids = topk_indices.reshape(-1).long()\n    w = topk_weights.reshape(-1).double()\n    valid = ((ids >= 0) & (ids < num_experts)).double()\n    ids = ids.clamp(0, num_experts - 1)\n    top = topk_weights.argmax(1, keepdim=True)\n    ids1 = topk_indices.gather(1, top).reshape(-1).long()\n    bins = (w > 0.1).long() + (w > 0.25).long() + (w > 0.4).long()\n    for b in bufs:\n        b[0].index_add_(0, ids, valid)\n        b[1].index_add_(0, ids, w * valid)\n        b[2, 0:1].add_(1.0)\n        b[2, 1:2].add_((topk_indices[:, 0] >= 0).sum().double())\n        b[3].index_add_(0, ids1.clamp(0, num_experts - 1), ((ids1 >= 0) & (ids1 < num_experts)).double())\n        b.view(-1).index_add_(0, (4 + bins) * num_experts + ids, valid)\n\n\ndef _arc3_full_graph():\n    """True while a FULL CUDA graph is captured: with FULL_AND_PIECEWISE those are the uniform decode batches - the\n    generated tokens (with their MTP draft rows). vLLM captures them by running the forward with mode NONE inside\n    torch.cuda.graph (v1/worker/gpu/cudagraph_utils.py); piecewise captures run with mode PIECEWISE, eager calls do not\n    capture. The buffer choice is baked into each graph at capture (a check of the mode alone found no decode rows)."""\n    try:\n        from vllm.config import CUDAGraphMode\n        from vllm.forward_context import get_forward_context, is_forward_context_available\n\n        if not torch.cuda.is_current_stream_capturing():\n            return False\n        return not (is_forward_context_available()\n                    and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE)\n    except Exception:  # noqa: BLE001 -- dev stats never break serving\n        return False\n\n\ndef _arc3_capture_guard():\n    """A condition counting the CUDA graph captures in progress (torch.cuda.CUDAGraph.capture_begin .. capture_end:\n    torch.cuda.graph() and vLLM\'s breakable graphs both go through them). The dump thread\'s CUDA calls (stream, pinned\n    copies, synchronize) during a global-mode capture in the main thread invalidate that capture (a server start failed\n    so, 10-30): the thread waits for no capture and holds the condition while it copies, so no capture starts mid-copy."""\n    import threading\n\n    G = torch.cuda.CUDAGraph\n    if getattr(G, "_arc3_capture_cv", None) is not None:\n        return G._arc3_capture_cv\n    cv = threading.Condition()\n    cv.n = 0\n    begin, end = G.capture_begin, G.capture_end\n\n    def capture_begin(self, *args, **kwargs):\n        with cv:\n            cv.n += 1\n        try:\n            return begin(self, *args, **kwargs)\n        except BaseException:\n            with cv:\n                cv.n -= 1\n                cv.notify_all()\n            raise\n\n    def capture_end(self):\n        try:\n            return end(self)\n        finally:\n            with cv:\n                cv.n = max(0, cv.n - 1)\n                cv.notify_all()\n\n    G.capture_begin, G.capture_end, G._arc3_capture_cv = capture_begin, capture_end, cv\n    return cv\n\n\n_ARC3_TOPK: dict = {}\n\n\ndef _arc3_topk_dump(d, name, ids, w):\n    """ARC3_ROUTER_TOPK_DUMP=DIR (dev, eager calls only - a prefill replay, prefix caching off): every routed row\'s\n    top-k ids (int16, the layer\'s own expert numbering) and weights (fp16), appended per layer in call order. A file\n    DIR/flush_TAG (the client, after a request) makes a thread write DIR/topk_TAG.pt = {layer name: (ids, weights)}\n    with the rows since the last flush, and clears them."""\n    import threading\n\n    st = _ARC3_TOPK.get("")\n    if st is None:\n        st = _ARC3_TOPK[""] = threading.Lock()\n        threading.Thread(target=_arc3_topk_flusher, args=(d,), daemon=True, name="arc3-topk-dump").start()\n    rows = (ids.to(torch.int16).cpu(), w.to(torch.float16).cpu())\n    with st:\n        _ARC3_TOPK.setdefault(name, []).append(rows)\n\n\ndef _arc3_topk_flusher(d):\n    import os\n    import time\n\n    os.makedirs(d, exist_ok=True)\n    lock = _ARC3_TOPK[""]\n    while True:\n        time.sleep(0.2)\n        try:\n            for f in sorted(os.listdir(d)):\n                if not f.startswith("flush_"):\n                    continue\n                tag = f[len("flush_"):]\n                with lock:\n                    data = {k: v for k, v in _ARC3_TOPK.items() if k}\n                    for k in data:\n                        _ARC3_TOPK[k] = []\n                out = {k: (torch.cat([a for a, _ in v]), torch.cat([b for _, b in v])) for k, v in data.items() if v}\n                torch.save(out, os.path.join(d, f"topk_{tag}.pt.tmp"))\n                os.replace(os.path.join(d, f"topk_{tag}.pt.tmp"), os.path.join(d, f"topk_{tag}.pt"))\n                os.remove(os.path.join(d, f))\n        except Exception:  # noqa: BLE001 -- dev dumps never break serving\n            pass\n\n\ndef _arc3_router_stats_thread(path, device):\n    import os\n    import threading\n    import time\n\n    cv = _arc3_capture_guard()  # (installed here, in the main thread, at an eager call: no capture in progress)\n\n    def run():\n        stream = None\n        every = float(os.environ.get("ARC3_ROUTER_STATS_EVERY", "60"))\n        while True:\n            time.sleep(every)\n            try:\n                with cv:\n                    if not cv.wait_for(lambda: cv.n == 0, timeout=every):\n                        continue  # (a capture that long: skip this dump)\n                    if stream is None:\n                        torch.cuda.set_device(device)\n                        stream = torch.cuda.Stream(device=device)\n                    with torch.cuda.stream(stream):\n                        snap = {k: v.to("cpu", non_blocking=True) for k, v in list(_ARC3_RSTATS.items())}\n                        dec = {k: v.to("cpu", non_blocking=True) for k, v in list(_ARC3_RSTATS_DEC.items())}\n                    stream.synchronize()\n                now = time.time()\n                torch.save({"t": now, "stats": snap, "stats_decode": dec}, path + ".tmp")\n                os.replace(path + ".tmp", path)\n                os.makedirs(path + ".snaps", exist_ok=True)\n                torch.save({"t": now, "stats": {k: v.float() for k, v in snap.items()},\n                            "stats_decode": {k: v.float() for k, v in dec.items()}},\n                           os.path.join(path + ".snaps", f"{int(now)}.pt"))\n            except Exception:  # noqa: BLE001 -- dev stats never break serving\n                pass\n\n    threading.Thread(target=run, daemon=True, name="arc3-router-stats").start()\n'), ('        return topk_weights, topk_indices\n    ops.topk_softmax(\n', '        _arc3_router_stats(topk_indices, topk_weights, gating_output.shape[1])  # arcagi3 runtime_patches dev-router-stats\n        return topk_weights, topk_indices\n    ops.topk_softmax(\n'), ('        is_padding=_get_padding_mask(topk_indices.shape[0]),\n    )\n\n    return topk_weights, topk_indices\n\n\ndef vllm_topk_sigmoid(', '        is_padding=_get_padding_mask(topk_indices.shape[0]),\n    )\n    _arc3_router_stats(topk_indices, topk_weights, gating_output.shape[1])  # arcagi3 runtime_patches dev-router-stats\n\n    return topk_weights, topk_indices\n\n\ndef vllm_topk_sigmoid(')]},
]


def patch_files(patch: dict) -> list[tuple[str, list]]:
    """[(file, edits)] of a patch: one "file" + "edits", or a "files" list of both."""
    if "files" in patch:
        return [(part["file"], part["edits"]) for part in patch["files"]]
    return [(patch["file"], patch["edits"])]


def apply_one(texts: dict, site: Path, patch: dict, revert: bool, check: bool) -> str:
    """Apply (or revert) one patch to the in-memory file texts; returns its state."""
    state = []
    for name, edits in patch_files(patch):
        path = site / name
        if path not in texts:
            texts[path] = path.read_text()
        text = texts[path]
        for old, new in edits:
            # (the new text may contain the old one: an edit that appends lines; a patch
            # built on another one may find neither text when that one is not applied)
            done = (new not in text) if revert else new in text
            src, dst = (new, old) if revert else (old, new)
            if done:
                state.append("done")
            elif text.count(src) == 1:
                state.append("todo")
                if not check:
                    text = text.replace(src, dst)
            else:
                sys.exit(f"{patch['id']}: {path} has neither the old nor the new text")
        texts[path] = text
    verb = "reverted" if revert else "applied"
    if "todo" not in state:
        return "already " + verb
    if "done" in state:
        verb = "partly " + verb + " before, now fully " + verb
    return ("would be " if check else "") + verb


def write_files(texts: dict) -> None:
    # new files renamed over the old ones: a runtime made with cp -al shares inodes with its
    # source, and writing in place would patch both
    for path, text in texts.items():
        if path.read_text() == text:
            continue
        tmp = path.with_name(path.name + ".arc3patch.tmp")
        tmp.write_text(text)
        tmp.chmod(path.stat().st_mode)
        os.replace(tmp, path)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    check, revert_all = "--check" in sys.argv, "--revert" in sys.argv
    only = None
    for i, a in enumerate(sys.argv):
        if a == "--only":
            only = [x for x in sys.argv[i + 1].split(",") if x] if i + 1 < len(sys.argv) else []
            args = [x for x in args if x != sys.argv[i + 1]]
    if len(args) != 1:
        sys.exit(__doc__)
    site = Path(args[0])
    known = {p["id"] for p in PATCHES}
    unknown = set(only or []) - known
    if unknown:
        sys.exit(f"unknown patch ids: {sorted(unknown)}")
    wanted = set() if revert_all else (set(only) if only is not None else {p["id"] for p in PATCHES if p.get("default")})
    for patch in PATCHES:
        missing = set(patch.get("requires", ())) - wanted
        if patch["id"] in wanted and missing:
            sys.exit(f"{patch['id']} requires {sorted(missing)}: add them to the set")
    # in memory: back to stock first - every patch reverted, the last one first (a later patch may
    # edit lines an earlier one wrote) - then the wanted ones applied in order
    texts: dict = {}
    was_applied = {}
    for patch in reversed(PATCHES):
        was_applied[patch["id"]] = apply_one(texts, site, patch, True, False) != "already reverted"
    for patch in PATCHES:
        if patch["id"] in wanted:
            apply_one(texts, site, patch, False, False)
    report = []
    for patch in PATCHES:
        on, before = patch["id"] in wanted, was_applied[patch["id"]]
        verb = "applied" if on else "reverted"
        state = f"already {verb}" if on == before else ("would be " if check else "") + verb
        report.append(f"{patch['id']}: {state}")
    if not check:
        write_files(texts)
    print("\n".join(report))


if __name__ == "__main__":
    main()
