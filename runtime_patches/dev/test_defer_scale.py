"""test_defer_scale.py: test_defer.py at 22-30 rows (more verify programs than are resident).  gdn-deferred-commit is bit-exact vs the per-step RecoverSSM commit. Runs the stock verify + commit and
the deferred verify + commit side by side for many random steps (random accepted counts, history flushes), comparing
every window output bitwise; in align mode (small mamba block) also every boundary checkpoint block. Run with the
patched runtime (RT=~/arc3/lord_runtime_gen) and VLLM_ARC3_GDN_DEFER=8."""
import os
import sys
from types import SimpleNamespace

import torch

import vllm.model_executor.layers.mamba.ops.arc3_gdn_recoverssm as gr

assert gr.ARC3_DEFER_HIST > 0, "set VLLM_ARC3_GDN_DEFER"
torch.manual_seed(0)
dev = "cuda"
H, HV, K, V, W = 16, 48, 128, 128, 4  # heads, window (1 + 3 drafts)
SLOTS, BLOCKS = 40, 64 + 30 * 40


def run(align: bool, steps: int, rows_slots, block_size: int = 6) -> int:
    n = len(rows_slots)
    gr.ARC3_ROW_SLOT[0] = None
    gr.ARC3_HIST_LENGTHS.clear()
    hist = gr.allocate_gdn_defer_history(SLOTS, H, HV, K, V, gr.ARC3_DEFER_HIST, dev)
    gr.ARC3_ROW_SLOT[0][:n] = torch.tensor(rows_slots, dtype=torch.int32, device=dev)
    rec_a = gr.allocate_gdn_recoverssm_records(SLOTS, H, HV, K, V, W, dev)
    rec_b = gr.allocate_gdn_recoverssm_records(SLOTS, H, HV, K, V, W, dev)
    state0 = (torch.randn(BLOCKS, HV, V, K, device=dev) * 0.05).to(torch.bfloat16)
    state_a, state_b = state0.clone(), state0.clone()
    running = torch.tensor([1 + i for i in range(n)], dtype=torch.int32, device=dev)
    layer_a = SimpleNamespace(kv_cache=(None, state_a), recoverssm_records=rec_a, arc3_defer_hist=None)
    layer_b = SimpleNamespace(kv_cache=(None, state_b), recoverssm_records=rec_b, arc3_defer_hist=hist)
    ctx_a = gr.GDNRecoverSSMCommitContext.create([layer_a])
    ctx_b = gr.GDNRecoverSSMCommitContext.create([layer_b])
    assert ctx_a.defer is None and ctx_b.defer is not None
    A_log = torch.randn(HV, device=dev) * 0.5
    dt_bias = torch.randn(HV, device=dev) * 0.5
    qsl = torch.arange(0, (n + 1) * W, W, dtype=torch.int32, device=dev)
    computed = torch.tensor([3 + 2 * i for i in range(n)], dtype=torch.int64, device=dev)
    width = 40
    block_table = (torch.arange(n * width, dtype=torch.int32, device=dev).view(n, width)  + 64)  # unique: rows crossing in one step never share a checkpoint block
    flushes = 0
    for step in range(steps):
        T = n * W
        q = torch.randn(1, T, H, K, device=dev).to(torch.bfloat16)
        k = torch.randn(1, T, H, K, device=dev).to(torch.bfloat16)
        v = torch.randn(1, T, HV, V, device=dev).to(torch.bfloat16)
        a = torch.randn(T, HV, device=dev).to(torch.bfloat16)
        b = torch.randn(T, HV, device=dev).to(torch.bfloat16)
        lens_before = hist.length.clone()
        out_a = gr.gdn_recoverssm_verify(q, k, v, a, b, A_log, dt_bias, state_a, qsl, running, rec_a)
        out_b = gr.gdn_recoverssm_verify(q, k, v, a, b, A_log, dt_bias, state_b, qsl, running, rec_b, hist=hist)
        if not torch.equal(out_a, out_b):
            d = (out_a.float() - out_b.float()).abs().max().item()
            print(f"  step {step}: OUTPUT MISMATCH max |diff| {d:.3e}")
            return 1
        ns = torch.randint(1, W + 1, (n,), dtype=torch.int32, device=dev)
        kw = {}
        if align:
            kw = dict(num_computed_tokens=computed, block_table=block_table, mamba_block_size=block_size)
        ctx_a.commit(ns, running, qsl, **kw)
        ctx_b.commit(ns, running, qsl, **kw)
        torch.cuda.synchronize()
        flushes += int(((lens_before[torch.tensor(rows_slots, device=dev)] + W) > hist.size).sum().item())
        if align:
            # every boundary checkpoint block both wrote must match
            cols = (computed // block_size)
            crossed = ((cols + 1) * block_size - computed) <= ns
            for r in range(n):
                if crossed[r]:
                    blk = int(block_table[r, cols[r]])
                    if not torch.equal(state_a[blk], state_b[blk]):
                        print(f"  step {step}: CHECKPOINT MISMATCH row {r} block {blk}")
                        return 1
            computed += ns.to(torch.int64)
    print(f"  {steps} steps, {n} rows, align={align}: outputs bit-identical; history flushes in verify: {flushes}; "
          f"final history lengths {hist.length[torch.tensor(rows_slots, device=dev)].tolist()}")
    return 0


fail = 0
fail |= run(False, 40, [(7 * i + 3) % SLOTS for i in range(24)])
fail |= run(True, 40, [(11 * i + 5) % SLOTS for i in range(30)], block_size=6)
fail |= run(True, 30, [(3 * i + 1) % SLOTS for i in range(22)], block_size=13)
print("PASS" if not fail else "FAIL")
sys.exit(fail)
