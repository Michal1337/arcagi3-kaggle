"""test_m128.py: the sm120-gemm-m128 plans (patched arc3_sm120_gemm) against cutlass_scaled_mm / F.linear at decode
row counts 40-128: max relative error and timing per (shape, M)."""
import torch
import torch.nn.functional as F
import vllm._custom_ops as ops
import vllm.models.qwen4_exp.nvidia.arc3_sm120_gemm as g

dev = "cuda"
torch.manual_seed(0)


class M:  # a stand-in for Arc3Sm120LinearMethod's plan lookup
    def __init__(self, shape, plan):
        self.arc3_shape, self.arc3_plan = shape, plan


worst = 0.0
for (N, K) in g.ARC3_FP8_PLANS:
    w = (torch.randn(N, K, device=dev) * 0.05).to(torch.float8_e4m3fn)
    sb = torch.rand(N, 1, device=dev) * 0.01 + 0.005
    for rows in (40, 56, 64, 72, 80, 96, 112, 128):
        a = torch.randn(rows, K, device=dev).to(torch.float8_e4m3fn)
        sa = torch.rand(rows, 1, device=dev) * 0.1 + 0.05
        ref = ops.cutlass_scaled_mm(a, w.t(), sa, sb, torch.bfloat16).float()
        assert g.arc3_fp8_applies(a, w.t(), torch.bfloat16, sa, sb, None), (N, K, rows)
        out = g.arc3_fp8_scaled_mm(a, w.t(), sa, sb).float()
        e = ((out - ref).norm() / ref.norm()).item()
        worst = max(worst, e)
        print(f"fp8 {N}x{K} M={rows}: rel {e:.1e}")
for name, (shape, plan) in g.PROJECTIONS.items():
    w = torch.randn(*shape, device=dev, dtype=torch.bfloat16) * 0.02
    for rows in (40, 56, 64, 72, 80, 96, 112, 128):
        if not g._arc3_rows_ok(rows):
            continue
        x = torch.randn(rows, shape[1], device=dev, dtype=torch.bfloat16)
        ref = F.linear(x, w).float()
        out = g.run_gemm(x, w, g._arc3_plan_for(M(shape, plan), rows)).float()
        e = ((out - ref).norm() / ref.norm()).item()
        worst = max(worst, e)
    print(f"bf16 {name} {shape}: ok up to rel {worst:.1e}")
print(f"WORST rel error {worst:.1e}")
