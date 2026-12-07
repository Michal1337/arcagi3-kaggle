
# ---------------------------------------------------------------------------------------------------------------
# arcagi3 runtime_patches gdn-deferred-commit, WY variant (VLLM_ARC3_GDN_DEFER_WY=1): the verify never rebuilds the
# state. With the checkpoint h0 and n history entries (u_j, normalized k_j, gate g_j; G = cumulative gate):
#   h before window token t  = e^{G_t} h0 + sum_{j<t} e^{G_t - G_j} u_j k_j^T      (history j, then earlier window tokens)
#   u_t = beta_t (v_t - h~ k_t),  o_t = h_t q_t = e^{G_t} h0 q_t + sum_{j<=t} e^{G_t - G_j} u_j (k_j . q_t)
# so a window needs h0 k_t and h0 q_t (O(K V) once), O(n (K + V)) history terms and a 4 x 4 forward substitution, as
# TensorRT-LLM's GDN cached replay (tensorrt_llm/_torch/modules/fla/cached_replay.py, Apache-2.0). The state is no
# longer rounded to its dtype after every step (only at a flush): outputs differ from the per-step commit at the BF16
# state-rounding level (closer to an FP32 recurrence), not bit-exact.


@triton.jit(do_not_specialize=["num_rows"])
def _gdn_defer_wy_verify_kernel(
    A_log,
    a,
    b,
    dt_bias,
    q,
    k,
    v,
    o,
    state,
    cu_seqlens,
    state_indices,
    hist_u,
    hist_k,
    hist_g,
    hist_length,
    row_slot,
    request_indices,
    scale,
    softplus_beta,
    softplus_threshold,
    num_rows,
    stride_q_token,
    stride_k_token,
    stride_v_token,
    stride_a_token,
    stride_b_token,
    stride_o_token,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    W: tl.constexpr,
    BT: tl.constexpr,
    HIST: tl.constexpr,
    BH: tl.constexpr,
    RECORD_ROWS: tl.constexpr,
    stride_state_block: tl.constexpr,
    stride_state_indices: tl.constexpr,
    HAS_REQUEST_INDICES: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    T = (eos - bos).to(tl.int32)
    if T == 0:

        return
    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    o_t = tl.arange(0, BT)
    o_j = tl.arange(0, BH)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_t = o_t < T
    state_idx = tl.load(state_indices + i_n * stride_state_indices).to(tl.int64)
    if (state_idx <= 0) | (i_n >= RECORD_ROWS):
        zero = tl.zeros([BV], dtype=tl.float32).to(o.dtype.element_ty)
        for i_t in range(0, T):
            tl.store(o + (bos + i_t) * stride_o_token + i_hv * V + o_v, zero, mask=mask_v)

        return
    batch_row = i_n
    if HAS_REQUEST_INDICES:
        batch_row = tl.load(request_indices + i_n).to(tl.int64)
    slot = tl.load(row_slot + batch_row).to(tl.int64)
    n_hist = tl.load(hist_length + slot).to(tl.int32)
    flush = (n_hist + T) > HIST
    w_off = tl.where(flush, 0, n_hist)
    mask_j = o_j < n_hist

    # loads: checkpoint tile, history, window
    p_h0 = state + state_idx * stride_state_block + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    h_raw = tl.load(p_h0, mask=mask_v[:, None] & mask_k[None, :], other=0)
    hu_base = hist_u + ((slot * HV + i_hv) * HIST) * V
    hk_base = hist_k + ((slot * H + i_h) * HIST) * K
    hg_base = hist_g + (slot * HV + i_hv) * HIST
    U_h = tl.load(hu_base + o_j[:, None] * V + o_v[None, :], mask=mask_j[:, None] & mask_v[None, :], other=0.0)
    K_h = tl.load(hk_base + o_j[:, None] * K + o_k[None, :], mask=mask_j[:, None] & mask_k[None, :], other=0.0)
    g_h = tl.load(hg_base + o_j, mask=mask_j, other=0.0)
    rows_t = bos + o_t
    b_q = tl.load(q + rows_t[:, None] * stride_q_token + i_h * K + o_k[None, :], mask=mask_t[:, None] & mask_k[None, :], other=0).to(tl.float32)
    b_k = tl.load(k + rows_t[:, None] * stride_k_token + i_h * K + o_k[None, :], mask=mask_t[:, None] & mask_k[None, :], other=0).to(tl.float32)
    b_v = tl.load(v + rows_t[:, None] * stride_v_token + i_hv * V + o_v[None, :], mask=mask_t[:, None] & mask_v[None, :], other=0).to(tl.float32)
    b_a = tl.load(a + rows_t * stride_a_token + i_hv, mask=mask_t, other=0).to(tl.float32)
    b_b = tl.load(b + rows_t * stride_b_token + i_hv, mask=mask_t, other=0).to(tl.float32)

    # gates (the stock kernel's formulas) and L2-normalized q, k
    x = b_a + tl.load(dt_bias + i_hv).to(tl.float32)
    softplus_x = tl.where(
        softplus_beta * x <= softplus_threshold,
        (1 / softplus_beta) * tl.log(1 + tl.exp(softplus_beta * x)),
        x,
    )
    g_t = tl.where(mask_t, -tl.exp(tl.load(A_log + i_hv).to(tl.float32)) * softplus_x, 0.0)
    beta_t = tl.where(mask_t, tl.sigmoid(b_b), 0.0)
    b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q, 1) + 1e-6)[:, None] * scale
    b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k, 1) + 1e-6)[:, None]
    G_h = tl.cumsum(g_h, 0)
    G_start = tl.sum(tl.where(o_j == n_hist - 1, G_h, 0.0), 0)
    G_t = G_start + tl.cumsum(g_t, 0)

    # h0 k_t, h0 q_t on the tensor cores: the checkpoint is BF16 (exact as an operand); q, k as BF16 hi + lo halves
    # (~16-bit mantissas), FP32 accumulation
    h0t = tl.trans(h_raw)  # [BK, BV]
    k_hi = b_k.to(h_raw.dtype)
    k_lo = (b_k - k_hi.to(tl.float32)).to(h_raw.dtype)
    q_hi = b_q.to(h_raw.dtype)
    q_lo = (b_q - q_hi.to(tl.float32)).to(h_raw.dtype)
    kh0 = tl.dot(k_hi, h0t) + tl.dot(k_lo, h0t)  # [BT, BV]
    qh0 = tl.dot(q_hi, h0t) + tl.dot(q_lo, h0t)
    decay_th = tl.where(mask_t[:, None] & mask_j[None, :], tl.exp(G_t[:, None] - G_h[None, :]), 0.0)  # [BT, BH]
    kk_h = tl.dot(b_k, tl.trans(K_h), input_precision="ieee")  # [BT, BH]
    qk_h = tl.dot(b_q, tl.trans(K_h), input_precision="ieee")
    k_hist = tl.dot(kk_h * decay_th, U_h, input_precision="ieee")  # [BT, BV]
    q_hist = tl.dot(qk_h * decay_th, U_h, input_precision="ieee")
    e_G = tl.exp(G_t)
    rhs = beta_t[:, None] * (b_v - e_G[:, None] * kh0 - k_hist)
    kk_n = tl.dot(b_k, tl.trans(b_k), input_precision="ieee")  # [BT, BT]
    qk_n = tl.dot(b_q, tl.trans(b_k), input_precision="ieee")
    decay_tt = tl.exp(G_t[:, None] - G_t[None, :])
    A = tl.where(o_t[:, None] > o_t[None, :], beta_t[:, None] * kk_n * decay_tt, 0.0)
    U = tl.zeros([BT, BV], dtype=tl.float32)
    for row in tl.static_range(W):
        sel = o_t == row
        rhs_row = tl.sum(tl.where(sel[:, None], rhs, 0.0), 0)
        a_row = tl.sum(tl.where(sel[:, None], A, 0.0), 0)
        u_row = rhs_row - tl.sum(a_row[:, None] * U, 0)
        U += tl.where(sel[:, None], u_row[None, :], 0.0)
    C = tl.where((o_t[:, None] >= o_t[None, :]) & mask_t[:, None] & mask_t[None, :], qk_n * decay_tt, 0.0)
    out = e_G[:, None] * qh0 + q_hist + tl.dot(C, U, input_precision="ieee")
    tl.store(
        o + rows_t[:, None] * stride_o_token + i_hv * V + o_v[None, :],
        out.to(o.dtype.element_ty),
        mask=mask_t[:, None] & mask_v[None, :],
    )
    # records of the window (the post-sampling count keeps the accepted prefix)
    wp = w_off + o_t
    tl.store(hu_base + wp[:, None] * V + o_v[None, :], U, mask=mask_t[:, None] & mask_v[None, :])
    if i_v == 0:
        tl.store(hg_base + wp, g_t, mask=mask_t)
        if i_hv % (HV // H) == 0:
            tl.store(hk_base + wp[:, None] * K + o_k[None, :], b_k, mask=mask_t[:, None] & mask_k[None, :])
    if flush & (n_hist > 0):
        # h0 <- e^{G_start} h0 + sum_j e^{G_start - G_j} u_j k_j^T (history only; the window starts the new one)
        w_j = tl.where(mask_j, tl.exp(G_start - G_h), 0.0)
        h_new = h_raw.to(tl.float32) * tl.exp(G_start) + tl.dot(
            tl.trans(U_h * w_j[:, None]), K_h, input_precision="ieee"
        )
        tl.store(p_h0, h_new.to(h_raw.dtype), mask=mask_v[:, None] & mask_k[None, :])
