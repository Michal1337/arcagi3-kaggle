"""sm12x_direct.py: one real expert layer on the SM12x W4A4 MoE at decode token counts: the runner's
pack_inputs + forward (pads to the hybrid bucket: 56 -> 64, three cats, a fresh output) + copy into the
caller's output, vs calling the kernel directly at the exact count into the caller's output. CUDA graph timing."""
import torch
from safetensors import safe_open
from flashinfer.fused_moe import (BackendOptions, ExecutionConfig, ExpertConfig, MoEActivationPack, MoEConfig,
    MoEFinalizeConfig, MoELayer, MoEWeightPack, QuantConfig, QuantFormat, RoutingConfig, SM12xNvfp4Config, SwiGLU)
E, H, I, K = 512, 2560, 640, 10; dev = torch.device("cuda")
f = safe_open("/home/user/arc3/models/hf-mixed-mtp-nvfp4/ct-experts-layer00.safetensors", "pt", device="cpu")
pre = next(k for k in f.keys() if ".experts.0.gate_proj.weight_packed" in k).rsplit(".experts.", 1)[0]
st = lambda p, t: torch.stack([f.get_tensor(f"{pre}.experts.{e}.{p}.{t}") for e in range(E)]).to(dev)
view = SM12xNvfp4Config.prepare_weights(torch.cat((st("up_proj","weight_packed"), st("gate_proj","weight_packed")), 1),
    torch.cat((st("up_proj","weight_scale"), st("gate_proj","weight_scale")), 1), st("gate_proj","weight_global_scale").view(E),
    st("down_proj","weight_packed"), st("down_proj","weight_scale"), st("down_proj","weight_global_scale").view(E),
    num_local_experts=E, hidden_size=H, intermediate_size=I, activation=SwiGLU(), source_format="compressed_tensors", device=dev)
cfg = MoEConfig(routing=RoutingConfig(num_experts=E, top_k=K), quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
    experts=ExpertConfig(intermediate_size=I), activation=SwiGLU(), backend=BackendOptions((SM12xNvfp4Config(),)),
    finalize=MoEFinalizeConfig(do_finalize=True, use_fused_finalize=True), execution=ExecutionConfig(enable_pdl=False, tune_max_num_tokens=2048))
r = MoELayer(cfg, device=dev).runners[0]; wp = MoEWeightPack(); wp.prepare_for(r.backend_key, view)
v = r._weight_view(wp); W = (*r._canonical_weights(v, H), r._activation_global_scale(v, "w1_input_global_scale"), r._activation_global_scale(v, "w2_input_global_scale"))
def gt(fn, it=200):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10): fn()
    g.replay(); torch.cuda.synchronize(); a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record()
    for _ in range(it): g.replay()
    b.record(); torch.cuda.synchronize(); return a.elapsed_time(b) * 1000 / (it * 10)
# moe_floor.py: the SM12x W4A4 MoE (one real expert layer, direct exact-count call, as served) at decode token counts
# and distinct-expert counts, as effective weight-read bandwidth vs the card's achievable streaming read.
per_expert = sum(t.numel() * t.element_size() for t in (st("gate_proj", "weight_packed")[0], st("up_proj", "weight_packed")[0],
                 st("down_proj", "weight_packed")[0], st("gate_proj", "weight_scale")[0], st("up_proj", "weight_scale")[0],
                 st("down_proj", "weight_scale")[0]))
big = torch.empty(2 * 1024**3, dtype=torch.uint8, device=dev).random_()
acc = torch.empty((), dtype=torch.int64, device=dev)
t_read = gt(lambda: torch.sum(big.view(torch.int64), dim=0, out=acc), it=20)
bw = big.numel() / t_read / 1e6
print(f"per expert {per_expert / 1e6:.3f} MB; streaming read (torch.sum over 2 GiB) {bw:.0f} GB/s")
for M, pools in ((56, (150, 183, 220)), (100, (220, 260, 300)), (112, (240, 280, 320))):
    for P in pools:
        torch.manual_seed(0)
        x = torch.randn(M, H, device=dev, dtype=torch.bfloat16)
        pool = torch.randperm(E, device=dev)[:P]
        ids = torch.stack([pool[torch.randperm(P, device=dev)[:K]] for _ in range(M)]).to(torch.int32)
        used = int(torch.unique(ids).numel())
        w = torch.softmax(torch.randn(M, K, device=dev), -1)
        out = torch.empty(M, H, device=dev, dtype=torch.bfloat16)
        t = gt(lambda: r._run(x, ids, w, *W, out, r._workspace(M, H)))
        floor = used * per_expert / (bw * 1e3)
        print(f"M={M:3d} distinct experts {used:3d}: {t:6.1f} us/layer, {used * per_expert / t / 1e3:6.0f} GB/s effective, "
              f"read floor {floor:6.1f} us ({100 * floor / t:.0f}% of the time)")
