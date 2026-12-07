"""gen_moe_add_patch.py APPLY_PY: the moe-add-combine patch (TensorRT-LLM's hc_moe_finalize_combine_norm idea) - the
MoE runner hands the next HyperConnection combine-norm the (shared, routed) output pair instead of adding them in a
separate BF16 add kernel (2.7 us per MoE layer on the decode critical path); the combine-norm kernel adds them with
the same rounding (bf16(f32(shared) + f32(routed))), so the result is bit-identical. The unfused combine (PLE /
pipeline / deepstack boundaries) materializes the sum as before."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_gen/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
TAG = "arcagi3 runtime_patches moe-add-combine"

RUNNER = "vllm/model_executor/layers/fused_moe/runner/moe_runner.py"
runner_old = (
    "        if shared_output is not None:\n"
    "            result = shared_output + fused_output\n"
    "        else:\n"
    "            result = fused_output\n"
)
runner_new = (
    "        if shared_output is not None:\n"
    f"            # {TAG}: the (shared, routed) pair goes to the next HC combine-norm,\n"
    "            # which adds them with the same rounding\n"
    "            if (\n"
    "                getattr(self, \"_arc3_defer_add\", False)\n"
    "                and og_hidden_dim_post_xform is None\n"
    "                and not self.moe_config.is_sequence_parallel\n"
    "                and self.moe_config.tp_size == 1\n"
    "                and self.moe_config.ep_size == 1\n"
    "                and not isinstance(self.router, ZeroExpertRouter)\n"
    "                and shared_output.shape == fused_output.shape\n"
    "                and shared_output.dtype == fused_output.dtype\n"
    "            ):\n"
    "                return (shared_output, fused_output)\n"
    "            result = shared_output + fused_output\n"
    "        else:\n"
    "            result = fused_output\n"
)

MODEL = "vllm/models/qwen4_exp/nvidia/model.py"
model_old = "        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)\n"
model_new = model_old + (
    f"        # {TAG}: the runner returns the (shared, routed) pair, added by the next\n"
    "        # HyperConnection combine-norm\n"
    "        self.experts._arc3_defer_add = (\n"
    "            os.environ.get(\"VLLM_ARC3_MOE_ADD_COMBINE\", \"1\") == \"1\"\n"
    "            and not self.is_sequence_parallel\n"
    "            and not self.replicate_shared_expert\n"
    "        )\n"
    "\n"
    "    def forward(\n"
    "        self, hidden_states: torch.Tensor, already_sequence_parallel: bool = False\n"
    "    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:\n"
    "        if getattr(self.experts, \"_arc3_defer_add\", False):\n"
    "            if hidden_states.dim() == 2:\n"
    "                return self.experts(hidden_states=hidden_states, router_logits=hidden_states)\n"
    "            self.experts._arc3_defer_add = False\n"
    "            try:\n"
    "                return super().forward(hidden_states, already_sequence_parallel)\n"
    "            finally:\n"
    "                self.experts._arc3_defer_add = True\n"
    "        return super().forward(hidden_states, already_sequence_parallel)\n"
)
model_imp_old = "from collections.abc import Iterable\n"
model_imp_new = "import os  # " + TAG + "\n" + model_imp_old

HCMOD = "vllm/models/qwen4_exp/nvidia/hyperconnection.py"
hc_cm_old = (
    "        hidden_states, xn = hc_combine_norm(\n"
    "            hidden_states,\n"
    "            prev_block_output,\n"
    "            prev_injection,\n"
    "            self.hc_norm.weight,\n"
    "            self.config.rms_norm_eps,\n"
    "            self.hc_count,\n"
    "        )\n"
)
hc_cm_new = (
    f"        # {TAG}: a (shared, routed) MoE output pair is added in the kernel\n"
    "        prev_block_output2 = None\n"
    "        if isinstance(prev_block_output, tuple):\n"
    "            prev_block_output, prev_block_output2 = prev_block_output\n"
    "        hidden_states, xn = hc_combine_norm(\n"
    "            hidden_states,\n"
    "            prev_block_output,\n"
    "            prev_injection,\n"
    "            self.hc_norm.weight,\n"
    "            self.config.rms_norm_eps,\n"
    "            self.hc_count,\n"
    "            prev_block_output2,\n"
    "        )\n"
)
hc_c_old = "        return hc_combine(hidden_states, block_output, injection, self.hc_count)\n"
hc_c_new = (
    f"        if isinstance(block_output, tuple):  # {TAG}: (shared, routed)\n"
    "            block_output = block_output[0] + block_output[1]\n"
) + hc_c_old

OPS = "vllm/models/qwen4_exp/nvidia/ops/hc.py"
k_sig_old = (
    "def _hc_combine_norm_kernel(\n"
    "    block_ptr,\n"
    "    res_ptr,\n"
    "    inj_ptr,\n"
    "    w_ptr,\n"
    "    out_ptr,\n"
    "    y_ptr,\n"
    "    stride_block,\n"
    "    stride_res,\n"
    "    stride_inj,\n"
    "    stride_out,\n"
    "    stride_y,\n"
)
k_sig_new = (
    "def _hc_combine_norm_kernel(\n"
    "    block_ptr,\n"
    "    res_ptr,\n"
    "    inj_ptr,\n"
    "    w_ptr,\n"
    "    out_ptr,\n"
    "    y_ptr,\n"
    "    block2_ptr,\n"
    "    stride_block,\n"
    "    stride_res,\n"
    "    stride_inj,\n"
    "    stride_out,\n"
    "    stride_y,\n"
    "    stride_block2,\n"
)
k_body_old = (
    "    block = tl.load(\n"
    "        block_ptr + row * stride_block + offs_inner,\n"
    "        mask_inner,\n"
    "        other=0.0,\n"
    "    )\n"
    "    if inj_ptr is not None:\n"
    "        inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)\n"
)
k_body_new = (
    "    block = tl.load(\n"
    "        block_ptr + row * stride_block + offs_inner,\n"
    "        mask_inner,\n"
    "        other=0.0,\n"
    "    )\n"
    "    if block2_ptr is not None:\n"
    f"        # {TAG}: the block output is the sum of two (the MoE's shared and\n"
    "        # routed outputs), rounded as the unfused BF16 add\n"
    "        block2 = tl.load(\n"
    "            block2_ptr + row * stride_block2 + offs_inner, mask_inner, other=0.0\n"
    "        )\n"
    "        block = (block.to(tl.float32) + block2.to(tl.float32)).to(\n"
    "            block_ptr.dtype.element_ty\n"
    "        )\n"
    "    if inj_ptr is not None:\n"
    "        inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)\n"
)
w_sig_old = (
    "def _hc_combine_norm(\n"
    "    residual: torch.Tensor,\n"
    "    block_output: torch.Tensor,\n"
    "    injection_logits: torch.Tensor | None,\n"
    "    norm_weight: torch.Tensor,\n"
    "    eps: float,\n"
    "    hc_count: int,\n"
    ") -> tuple[torch.Tensor, torch.Tensor]:\n"
    "    N, DIM = residual.shape\n"
)
w_sig_new = (
    "def _hc_combine_norm(\n"
    "    residual: torch.Tensor,\n"
    "    block_output: torch.Tensor,\n"
    "    injection_logits: torch.Tensor | None,\n"
    "    norm_weight: torch.Tensor,\n"
    "    eps: float,\n"
    "    hc_count: int,\n"
    "    block_output2: torch.Tensor | None = None,\n"
    ") -> tuple[torch.Tensor, torch.Tensor]:\n"
    "    N, DIM = residual.shape\n"
    "    if block_output2 is not None:  # " + TAG + "\n"
    "        assert block_output2.shape == block_output.shape\n"
    "        assert block_output2.dtype == block_output.dtype\n"
    "        assert block_output2.stride(1) == 1\n"
)
w_launch_old = (
    "        out,\n"
    "        y,\n"
    "        block_output.stride(0),\n"
    "        residual.stride(0),\n"
    "        stride_injection,\n"
    "        out.stride(0),\n"
    "        y.stride(0),\n"
)
w_launch_new = (
    "        out,\n"
    "        y,\n"
    "        block_output2,\n"
    "        block_output.stride(0),\n"
    "        residual.stride(0),\n"
    "        stride_injection,\n"
    "        out.stride(0),\n"
    "        y.stride(0),\n"
    "        block_output2.stride(0) if block_output2 is not None else 0,\n"
)
fake_old = (
    "def _hc_combine_norm_fake(\n"
    "    residual: torch.Tensor,\n"
    "    block_output: torch.Tensor,\n"
    "    injection_logits: torch.Tensor | None,\n"
    "    norm_weight: torch.Tensor,\n"
    "    eps: float,\n"
    "    hc_count: int,\n"
    ") -> tuple[torch.Tensor, torch.Tensor]:\n"
    "    del block_output, injection_logits, norm_weight, eps, hc_count\n"
)
fake_new = (
    "def _hc_combine_norm_fake(\n"
    "    residual: torch.Tensor,\n"
    "    block_output: torch.Tensor,\n"
    "    injection_logits: torch.Tensor | None,\n"
    "    norm_weight: torch.Tensor,\n"
    "    eps: float,\n"
    "    hc_count: int,\n"
    "    block_output2: torch.Tensor | None = None,\n"
    ") -> tuple[torch.Tensor, torch.Tensor]:\n"
    "    del block_output, injection_logits, norm_weight, eps, hc_count, block_output2\n"
)
py_old = (
    "def hc_combine_norm(\n"
    "    residual: torch.Tensor,\n"
    "    block_output: torch.Tensor,\n"
    "    injection_logits: torch.Tensor | None,\n"
    "    norm_weight: torch.Tensor,\n"
    "    eps: float,\n"
    "    hc_count: int,\n"
    ") -> tuple[torch.Tensor, torch.Tensor]:\n"
    "    return torch.ops.vllm.qwen4_exp_hc_combine_norm(\n"
    "        residual,\n"
    "        block_output,\n"
    "        injection_logits,\n"
    "        norm_weight,\n"
    "        eps,\n"
    "        hc_count,\n"
    "    )\n"
)
py_new = (
    "def hc_combine_norm(\n"
    "    residual: torch.Tensor,\n"
    "    block_output: torch.Tensor,\n"
    "    injection_logits: torch.Tensor | None,\n"
    "    norm_weight: torch.Tensor,\n"
    "    eps: float,\n"
    "    hc_count: int,\n"
    "    block_output2: torch.Tensor | None = None,\n"
    ") -> tuple[torch.Tensor, torch.Tensor]:\n"
    "    return torch.ops.vllm.qwen4_exp_hc_combine_norm(\n"
    "        residual,\n"
    "        block_output,\n"
    "        injection_logits,\n"
    "        norm_weight,\n"
    "        eps,\n"
    "        hc_count,\n"
    "        block_output2,\n"
    "    )\n"
)

FILES = {
    RUNNER: [(runner_old, runner_new)],
    MODEL: [(model_imp_old, model_imp_new), (model_old, model_new)],
    HCMOD: [(hc_cm_old, hc_cm_new), (hc_c_old, hc_c_new)],
    OPS: [(k_sig_old, k_sig_new), (k_body_old, k_body_new), (w_sig_old, w_sig_new), (w_launch_old, w_launch_new),
          (fake_old, fake_new), (py_old, py_new)],
}
for f, edits in FILES.items():
    text = open(SITE + f).read()
    for i, (o, _) in enumerate(edits):
        assert text.count(o) == 1, f"{f} anchor {i} x{text.count(o)}"
    assert "ZeroExpertRouter" in text or f != RUNNER

WHY = (
    "TensorRT-LLM's hc_moe_finalize_combine_norm idea: the MoE runner returned shared + routed from a separate BF16 "
    "add kernel (2.7 us per MoE layer on the decode critical path, before the next HyperConnection combine-norm); "
    "with this patch it hands the (shared, routed) pair to the next combine-norm, whose kernel adds them with the "
    "same rounding (bf16(f32(shared) + f32(routed))): bit-identical. Only at TP = EP = 1 without sequence parallelism, "
    "zero experts or hidden-size padding; the unfused combine (PLE, pipeline, deepstack) materializes the sum as "
    "before. VLLM_ARC3_MOE_ADD_COMBINE=0 turns it off."
)
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'moe-add-combine'.*\},\n", "", s)
entry = {
    "id": "moe-add-combine",
    "default": False,
    "why": WHY,
    "files": [{"file": f, "edits": edits} for f, edits in FILES.items()],
}
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"moe-add-combine ({len(FILES)} files) written to {APPLY}")
