"""The routed-expert MoE of Qwen3.8-Flash-Next alone, as the server runs it: FlashInfer's CUTLASS
NVFP4 fused MoE (vLLM's FLASHINFER_CUTLASS backend) at the model's shapes - 512 experts, top-10,
hidden 2560, intermediate 640 - with random NVFP4 weights in the layout vLLM passes (swizzled block
scales, packed FP4 viewed as int64) and FP4-quantized input with swizzled scales.

    rt_env.sh python3.12 scripts/bench_moe_kernel.py [--tokens 56] [--hot 0] [--iters 200]

--tokens: rows per call (56 = a decode step, 14 sequences x (1 + MTP3)); --hot N routes every token
to N experts only (0 = uniform over all 512), to emulate concentrated routing. With the server's
autotuned tactics (--tactics 17,57, its pick for 56 tokens) --hot 190 matches a server decode step
(370 vs 372 us): the GEMMs then read the expert weights at ~1.42 TB/s, ~80% of the 1.79 TB/s peak
(2026-10-04). --sweep times every tactic (the tuned pair was the best). Prints the mean time
per call (CUDA graph replay, so no launch overhead), the experts it touched, their weight bytes and
the bandwidth that implies. Run under `ncu --kernel-name regex:GemmUniversal` for the counters.
"""

from __future__ import annotations

import argparse

import torch

E, K, N, TOPK = 512, 2560, 640, 10


def quantize(w: torch.Tensor):
    """BF16 [rows, cols] -> packed FP4 [rows, cols/2] uint8 + swizzled FP8 block scales."""
    from flashinfer import fp4_quantize

    gs = torch.tensor([448.0 * 6.0 / w.abs().max().float().item()], device=w.device)
    q, sf = fp4_quantize(w, gs, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=True)
    return q, sf


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=56)
    p.add_argument("--hot", type=int, default=0)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--sweep", action="store_true", help="time every gate_up / down tactic")
    p.add_argument("--tactics", default="17,57", help="gate_up,down tactic ids (the server's "
                   "autotuned pick for 56 tokens, 2026-10-04); \"\" = FlashInfer's untuned default")
    a = p.parse_args()
    from flashinfer.fused_moe import cutlass_fused_moe

    torch.manual_seed(0)
    dev = torch.device("cuda")
    # rows are multiples of 128 (2N = 1280, K = 2560): stacking experts keeps the swizzle tiles
    w1 = torch.randn(E * 2 * N, K, device=dev, dtype=torch.bfloat16) * 0.02
    w1q, w1sf = quantize(w1)
    del w1
    w2 = torch.randn(E * K, N, device=dev, dtype=torch.bfloat16) * 0.02
    w2q, w2sf = quantize(w2)
    del w2
    w1q, w2q = w1q.view(E, 2 * N, K // 2), w2q.view(E, K, N // 2)
    # swizzled block scales as vLLM holds them: [E, rows, cols / 16] FP8 (viewed as int32 below)
    w1sf, w2sf = w1sf.view(torch.uint8).view(E, 2 * N, K // 16), w2sf.view(torch.uint8).view(E, K, N // 16)

    M = a.tokens
    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    a1_gs = torch.tensor([448.0 * 6.0 / x.abs().max().float().item()], device=dev)
    xq, xsf = quantize(x)
    pool = torch.randperm(E, device=dev)[: a.hot] if a.hot else torch.arange(E, device=dev)
    ids = torch.stack([pool[torch.randperm(len(pool), device=dev)[:TOPK]] for _ in range(M)])
    ids = ids.to(torch.int32)
    weights = torch.softmax(torch.randn(M, TOPK, device=dev), dim=-1)
    out = torch.empty(M, K, device=dev, dtype=torch.bfloat16)
    # the activation global scales are scalars (0-dim), the weight alphas per expert
    scales = [
        a1_gs.reshape(()),
        w1sf.view(torch.int32),
        torch.ones(E, device=dev),
        torch.ones((), device=dev),
        w2sf.view(torch.int32),
        torch.ones(E, device=dev),
    ]

    def run(profile_ids=None) -> None:
        cutlass_fused_moe(
            profile_ids=profile_ids,
            input=xq,
            token_selected_experts=ids,
            token_final_scales=weights,
            fc1_expert_weights=w1q.view(torch.long),
            fc2_expert_weights=w2q.view(torch.long),
            output_dtype=torch.bfloat16,
            quant_scales=scales,
            input_sf=xsf,
            output=out,
        )

    def time_us(profile_ids=None) -> float:
        for _ in range(3):
            run(profile_ids)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(profile_ids)
        for _ in range(10):
            graph.replay()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        for _ in range(a.iters):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) * 1000 / a.iters

    if a.sweep:
        sweep(run, time_us, M)
        return
    tactics = [int(t) for t in a.tactics.split(",")] if a.tactics else None
    for _ in range(5):
        run(tactics)
    us = time_us(tactics)
    touched = int(ids.unique().numel())
    per_expert = (2 * N * K // 2 + 2 * N * K // 16) + (K * N // 2 + K * N // 16)  # fp4 + fp8 scales
    gbytes = touched * per_expert / 1e9
    print(
        f"tactics {a.tactics or 'default'}, tokens {M}, experts touched {touched}/{E}: {us:.1f} us per MoE call (both GEMMs + "
        f"routing), {gbytes * 1e3:.0f} MB of expert weights -> {gbytes / (us * 1e-6) / 1e3:.2f} TB/s"
    )


def sweep(run, time_us, m: int) -> None:
    """The autotuner's pick (tuned the way the server tunes at startup), then every gate_up tactic
    with down at the tuned one and every down tactic with gate_up at the tuned one."""
    from flashinfer.autotuner import AutoTuner, autotune
    from flashinfer.fused_moe.core import get_cutlass_fused_moe_module

    mod = get_cutlass_fused_moe_module("120")
    runners, chosen = [], []
    init = mod.MoERunner.__init__

    def capture(self, *args, **kwargs):
        init(self, *args, **kwargs)
        runners.append(self)

    mod.MoERunner.__init__ = capture
    tuner = AutoTuner.get()
    choose = tuner.choose_one

    def record(*args, **kwargs):
        out = choose(*args, **kwargs)
        chosen.append(out[1])
        return out

    tuner.choose_one = record
    print(f"default (untuned): {time_us():.1f} us")
    with autotune(True):
        run()
    chosen.clear()
    run()
    tuned = chosen[-2:]
    runner = runners[-1].fused_moe_runner
    n1, n2 = runner.get_gemm1_tactic_count(), runner.get_gemm2_tactic_count()
    base = time_us(tuned)
    print(f"tokens {m}: autotuned tactics {tuned} -> {base:.1f} us; {n1} gate_up and {n2} down tactics")
    for label, ids in (("gate_up", [[t, tuned[1]] for t in range(n1)]),
                       ("down", [[tuned[0], t] for t in range(n1, n1 + n2)])):
        res = []
        for pid in ids:
            try:
                res.append((time_us(pid), pid))
            except Exception as e:  # noqa: BLE001 - tactics a shape cannot run
                res.append((float("inf"), pid))
        res.sort()
        best = ", ".join(f"{p}: {u:.1f}" for u, p in res[:6] if u != float("inf"))
        print(f"  {label}: best {best} | failed {sum(u == float('inf') for u, _ in res)}")


if __name__ == "__main__":
    main()
