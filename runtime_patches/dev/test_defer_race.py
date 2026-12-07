"""test_defer_race.py: the gdn-deferred-commit verify's flush race. On a flush (history length + window > HIST) the
first value head of each key-head group writes this step's keys at offset 0 of the key history it shares with the
group's other value heads, which replay that history from the same rows. Launches every row flushing at once
(ROWS x 48 heads: more programs than are resident) and compares each row's outputs, flushed state and records
bitwise against one-row launches (48 programs, all resident). Real Flash-Next GDN shapes, synthetic data.
Run with the patched runtime and VLLM_ARC3_GDN_DEFER=8; argv: row counts (default 8 16 22 25 32)."""
import sys

import torch

import vllm.model_executor.layers.mamba.ops.arc3_gdn_recoverssm as gr

assert gr.ARC3_DEFER_HIST > 0, "set VLLM_ARC3_GDN_DEFER"
dev = "cuda"
H, HV, K, V, W = 16, 48, 128, 128, 4  # key heads, value heads, head dims, window (1 + 3 drafts)
HIST = gr.ARC3_DEFER_HIST
SLOTS, BLOCKS = 64, 80


def history(gen, n):
    """A history where every slot flushes in the next verify (length + W > HIST)."""
    hist = gr.allocate_gdn_defer_history(SLOTS, H, HV, K, V, HIST, dev)
    hist.correction.copy_(torch.randn(hist.correction.shape, generator=gen, device=dev) * 0.2)
    key = torch.randn(hist.key.shape, generator=gen, device=dev)
    hist.key.copy_(key / key.norm(dim=-1, keepdim=True))
    hist.gate.copy_(-torch.rand(hist.gate.shape, generator=gen, device=dev) * 0.3)
    hist.length.copy_(torch.randint(HIST - W + 1, HIST + 1, (SLOTS,), generator=gen, device=dev, dtype=torch.int32))
    hist.round.copy_(torch.randint(0, 2, hist.round.shape, generator=gen, device=dev, dtype=torch.uint8))
    return hist


def clone_hist(hist):
    out = gr.allocate_gdn_defer_history(SLOTS, H, HV, K, V, HIST, dev)
    for name in ("correction", "key", "gate", "length", "round", "parity"):
        if hasattr(hist, name):  # (parity: the double-buffered key history, 2026-10-28 fix)
            getattr(out, name).copy_(getattr(hist, name))
    return out


def trial(n: int, seed: int) -> int:
    gen = torch.Generator(device=dev).manual_seed(seed)
    gr.ARC3_ROW_SLOT[0] = None
    gr.ARC3_HIST_LENGTHS.clear()
    hist_all = history(gen, n)
    hist_one = clone_hist(hist_all)
    slots = torch.randperm(SLOTS, generator=gen, device=dev)[:n].to(torch.int32)
    gr.ARC3_ROW_SLOT[0][:n] = slots
    running = (torch.randperm(BLOCKS - 1, generator=gen, device=dev)[:n] + 1).to(torch.int32)
    state0 = (torch.randn(BLOCKS, HV, V, K, generator=gen, device=dev) * 0.05).to(torch.bfloat16)
    state_all, state_one = state0.clone(), state0.clone()
    rec = gr.allocate_gdn_recoverssm_records(SLOTS, H, HV, K, V, W, dev)
    A_log = torch.randn(HV, generator=gen, device=dev) * 0.5
    dt_bias = torch.randn(HV, generator=gen, device=dev) * 0.5
    T = n * W
    q = torch.randn(1, T, H, K, generator=gen, device=dev).to(torch.bfloat16)
    k = torch.randn(1, T, H, K, generator=gen, device=dev).to(torch.bfloat16)
    v = torch.randn(1, T, HV, V, generator=gen, device=dev).to(torch.bfloat16)
    a = torch.randn(T, HV, generator=gen, device=dev).to(torch.bfloat16)
    b = torch.randn(T, HV, generator=gen, device=dev).to(torch.bfloat16)
    qsl = torch.arange(0, (n + 1) * W, W, dtype=torch.int32, device=dev)

    out_all = gr.gdn_recoverssm_verify(q, k, v, a, b, A_log, dt_bias, state_all, qsl, running, rec, hist=hist_all)
    qsl1 = torch.tensor([0, W], dtype=torch.int32, device=dev)
    out_one = torch.empty_like(out_all)
    for r in range(n):
        tok = slice(r * W, (r + 1) * W)
        out_one[:, tok] = gr.gdn_recoverssm_verify(
            q[:, tok], k[:, tok], v[:, tok], a[tok], b[tok], A_log, dt_bias, state_one, qsl1, running[r : r + 1],
            rec, hist=hist_one, request_indices=torch.tensor([r], dtype=torch.int32, device=dev),
        )
    torch.cuda.synchronize()

    bad_heads = set()
    o_all = out_all.view(n, W, HV, V)
    o_one = out_one.view(n, W, HV, V)
    for r in range(n):
        for hv in torch.nonzero((o_all[r] != o_one[r]).flatten(1).transpose(0, 1).any(-1)).flatten().tolist():
            bad_heads.add((r, hv, "out"))
        blk = running[r].item()
        for hv in torch.nonzero((state_all[blk] != state_one[blk]).flatten(1).any(-1)).flatten().tolist():
            bad_heads.add((r, hv, "state"))
    same_records = all(
        torch.equal(getattr(hist_all, name), getattr(hist_one, name)) for name in ("correction", "key", "gate")
    )
    rows = sorted({r for r, _, _ in bad_heads})
    print(
        f"rows {n:3d} seed {seed}: {len(bad_heads):4d} mismatching (row, head, what) in rows {rows[:12]}"
        f"{'...' if len(rows) > 12 else ''}; records {'equal' if same_records else 'DIFFER'}"
    )
    if bad_heads:
        sample = sorted(bad_heads)[:8]
        print("   e.g.", sample, "- heads mod 3:", sorted({hv % 3 for _, hv, _ in bad_heads}))
    return len(bad_heads)


def main() -> None:
    counts = [int(x) for x in sys.argv[1:]] or [8, 16, 22, 25, 32]
    total = 0
    for n in counts:
        for seed in range(3):
            total += trial(n, seed)
    print("RACE REPRODUCED" if total else "no mismatch")


if __name__ == "__main__":
    main()
