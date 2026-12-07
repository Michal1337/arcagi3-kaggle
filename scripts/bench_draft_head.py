"""MTP draft-vocabulary head in FP8: the 32k-row slice of the LM head (164 MB BF16, read 3x per
decode cycle by the draft steps at M = 14) stored E4M3 with a per-row scale, read by a W8A16 Triton
GEMM. Times today's F.linear + argmax against it (CUDA graph, weight copies rotated past L2) and
measures how often the draft token (the argmax) stays the same, on the real LM-head rows.
    GPU=0 ~/arc3/rt_env.sh python3.12 -s scripts/bench_draft_head.py [--rows 14]
"""

from __future__ import annotations

import argparse
import json
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open

MODEL = "/home/user/arc3/models/hf-mixed-mtp-nvfp4"
VOCAB = os.environ.get("DRAFT_VOCAB_JSON", "/home/user/arc3/lord_rt_dl/draft_vocab_32k.json")
FP8_MAX = 448.0


@triton.jit
def draft_head_fp8_kernel(
    x_ptr, w_ptr, scale_ptr, out_ptr, M, N, stride_xm, stride_om,
    K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rn = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = tl.arange(0, BLOCK_M)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :], mask=rm[:, None] < M, other=0.0)
        w = tl.load(w_ptr + rn[None, :] * K + rk[:, None], mask=rn[None, :] < N, other=0.0)
        acc = tl.dot(x, w.to(tl.bfloat16), acc)
    s = tl.load(scale_ptr + rn, mask=rn < N, other=0.0)
    tl.store(out_ptr + rm[:, None] * stride_om + rn[None, :], (acc * s[None, :]).to(tl.bfloat16),
             mask=(rm[:, None] < M) & (rn[None, :] < N))


def fp8_logits(x, w8, scale, cfg, out=None):
    m, k = x.shape
    n = w8.shape[0]
    bn, bk, warps, stages = cfg
    if out is None:
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    draft_head_fp8_kernel[(triton.cdiv(n, bn),)](
        x, w8, scale, out, m, n, x.stride(0), out.stride(0), K=k,
        BLOCK_M=max(16, triton.next_power_of_2(m)), BLOCK_N=bn, BLOCK_K=bk,
        num_warps=warps, num_stages=stages)
    return out


def quantize_rows(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = w.float().abs().amax(dim=1).clamp_min(1e-12)
    scale = amax / FP8_MAX
    w8 = (w.float() / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return w8.contiguous(), scale.contiguous()


def time_graph(fn, iters=50) -> float:
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(5):
        g.replay()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000 / iters


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=14)
    a = p.parse_args()
    torch.manual_seed(0)
    with safe_open(f"{MODEL}/carry-model-bf16-00012.safetensors", "pt", device="cuda") as f:
        lm_head = f.get_tensor("lm_head.weight")
    ranges = json.load(open(VOCAB))["token_ranges"]
    ids = torch.cat([torch.arange(s, e) for s, e in ranges]).unique()
    ids = torch.cat([ids, ids[-1:].expand(-ids.numel() % 64)]).cuda()
    w = lm_head.index_select(0, ids).contiguous()
    del lm_head
    w8, scale = quantize_rows(w)
    n, k = w.shape
    print(f"draft head {n} x {k}: bf16 {w.numel() * 2 / 1e6:.0f} MB, fp8 {w8.numel() / 1e6:.0f} MB")

    # agreement of the argmax: random hidden states, and "confident" ones (a row's direction + noise)
    m = a.rows
    agree, total, margin_flips = 0, 0, []
    for trial in range(200):
        if trial % 2:
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        else:
            tgt = torch.randint(0, n, (m,), device="cuda")
            x = (w[tgt].float() / w[tgt].float().norm(dim=1, keepdim=True) * 40
                 + torch.randn(m, k, device="cuda") * (0.5 + trial / 100)).to(torch.bfloat16)
        ref = F.linear(x, w)
        got = fp8_logits(x, w8, scale, (64, 128, 4, 4))
        a_ref, a_got = ref.argmax(-1), got.argmax(-1)
        agree += (a_ref == a_got).sum().item()
        total += m
        top2 = ref.float().topk(2, dim=-1).values
        for i in torch.nonzero(a_ref != a_got).flatten().tolist():
            margin_flips.append(round((top2[i, 0] - top2[i, 1]).item(), 4))
    print(f"argmax agreement {agree}/{total} = {agree / total:.4%}; top-2 margins of the flips: "
          f"{sorted(margin_flips)[:12]}")

    copies_bf = max(4, -(-600 // int(w.numel() * 2 / 1e6)))
    copies_8 = max(4, -(-600 // int(w8.numel() / 1e6)))
    ws = [w.clone() for _ in range(copies_bf)]
    w8s = [(w8.clone(), scale.clone()) for _ in range(copies_8)]
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)

    def bf16_path():
        for wc in ws:
            F.linear(x, wc).argmax(-1)

    t_bf = time_graph(bf16_path) / copies_bf
    print(f"bf16 F.linear + argmax: {t_bf:6.1f} us per call ({w.numel() * 2 / t_bf / 1e6:.2f} TB/s)")
    best = (1e9, None)
    for cfg in [(bn, bk, wp, st) for bn in (32, 64, 128) for bk in (128, 256) for wp in (4, 8) for st in (3, 4, 5)]:
        try:
            def fp8_path(cfg=cfg):
                for w8c, sc in w8s:
                    fp8_logits(x, w8c, sc, cfg, out).argmax(-1)
            t = time_graph(fp8_path) / copies_8
        except Exception as e:  # noqa: BLE001
            print(cfg, "failed", str(e)[:80])
            continue
        best = min(best, (t, cfg))
    t8, cfg = best
    print(f"fp8 W8A16 + argmax, best {cfg}: {t8:6.1f} us per call ({w8.numel() / t8 / 1e6:.2f} TB/s); "
          f"saving {t_bf - t8:.1f} us per call, {3 * (t_bf - t8):.0f} us per cycle (3 draft steps)")


if __name__ == "__main__":
    main()
