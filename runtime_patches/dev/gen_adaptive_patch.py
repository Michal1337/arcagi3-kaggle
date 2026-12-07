"""gen_adaptive_patch.py APPLY_PY: the adaptive-verify runtime patch (on mtp-prob-draft-vocab + router-topk-triton):
per-request verify length from the draft's confidence, lossless.

VLLM_ARC3_ADAPTIVE_VERIFY=tau (0 = off). Each draft step stores q(x) = the draft's probability of its sampled token.
After propose, a request verifies the longest prefix of its drafts whose predicted survival (cumulative product of
P(accept | position, q bin), fitted on 97k logged MTP4 verify cycles of replay traffic) stays >= tau; the drafts past it
are trimmed: (1) the target MoE routes their verify tokens to expert id -1 with weight 0 (as CUDA-graph padding rows:
no expert weights loaded - the MoE is bandwidth-bound, so fewer distinct experts = less time), and (2) the rejection
sampler sees their draft ids as -1 placeholders: verification stops there and the next token is sampled from the
target distribution itself (the kernel's placeholder rule) - exactly the output of verifying the shorter draft.
The batch shape stays fixed (CUDA graphs, GDN/QSA metadata unchanged); the trimmed tokens' KV / recurrent records are
never accepted, as any rejected draft's. VLLM_ARC3_ADAPTIVE_VERIFY_E: the target layers' routed expert count (masking
applies only there; default 480 = target_k32 pruning, the MTP layer keeps 512)."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_gen/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
SPEC = "vllm/v1/worker/gpu/spec_decode/speculator.py"
RUNNER = "vllm/v1/worker/gpu/model_runner.py"
RS = "vllm/v1/worker/gpu/spec_decode/rejection_sampler.py"
ROUTER = "vllm/model_executor/layers/fused_moe/router/fused_topk_router.py"

# P(accept | reached, q(x) bin), positions 1..3 (acc_sim.py on logs/acclog_mtp4.npy); bins on q(x)
EDGES = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
TABLE = [
    [0.261, 0.379, 0.441, 0.425, 0.477, 0.470, 0.510, 0.550, 0.564, 0.605, 0.667, 0.755, 0.952],
    [0.226, 0.364, 0.385, 0.412, 0.426, 0.455, 0.478, 0.500, 0.527, 0.556, 0.625, 0.702, 0.946],
    [0.225, 0.340, 0.382, 0.411, 0.428, 0.455, 0.457, 0.468, 0.497, 0.544, 0.603, 0.673, 0.930],
    [0.261, 0.267, 0.317, 0.398, 0.392, 0.391, 0.401, 0.493, 0.457, 0.543, 0.608, 0.652, 0.938],
]

spec_edits = [
    (
        "        self.draft_watermarker: DraftWatermarker | None = None\n",
        "        # arcagi3 runtime_patches adaptive-verify: per-request verify length from the draft confidence\n"
        "        import os as _arc3_os\n"
        "\n"
        "        self._arc3_tau = float(_arc3_os.environ.get(\"VLLM_ARC3_ADAPTIVE_VERIFY\", \"0\") or 0)\n"
        "        self._arc3_conf = None\n"
        "        if self._arc3_tau > 0 and self.num_speculative_steps > 0:\n"
        "            self._arc3_conf = torch.ones(\n"
        "                (self.max_num_reqs, self.num_speculative_steps), dtype=torch.float32, device=device\n"
        "            )\n"
        "            self._arc3_verify_len = torch.full(\n"
        "                (self.max_num_reqs,), self.num_speculative_steps, dtype=torch.int32, device=device\n"
        "            )\n"
        f"            self._arc3_edges = torch.tensor({EDGES!r}, dtype=torch.float32, device=device)\n"
        f"            self._arc3_table = torch.tensor({TABLE!r}, dtype=torch.float32, device=device)\n"
        "            # the router's token mask exists before the CUDA graphs are captured (the router decides at\n"
        "            # capture time whether its masking ops are in the graph)\n"
        "            from vllm.model_executor.layers.fused_moe.router import fused_topk_router as _arc3_rt\n"
        "\n"
        "            if _arc3_rt._ARC3_VERIFY_MASK is None:\n"
        "                _arc3_rt._ARC3_VERIFY_MASK = torch.zeros(\n"
        "                    vllm_config.scheduler_config.max_num_batched_tokens + 1024, dtype=torch.bool, device=device\n"
        "                )\n"
        "        self.draft_watermarker: DraftWatermarker | None = None\n",
    ),
    (
        "            if self.draft_watermarker is not None:\n"
        "                sampled = self.draft_watermarker.sample(\n",
        "            if self._arc3_conf is not None:  # arcagi3 runtime_patches adaptive-verify: q(x) of each draft\n"
        "                _t = temperature[idx_mapping].float().clamp_min(1e-5).unsqueeze(1)\n"
        "                _q = torch.softmax(logits.float() / _t, dim=-1).gather(1, sampled.view(-1, 1)).view(-1)\n"
        "                self._arc3_conf.index_put_(\n"
        "                    (idx_mapping, draft_step.view(1).expand(idx_mapping.shape[0])), _q\n"
        "                )\n"
        "            if self.draft_watermarker is not None:\n"
        "                sampled = self.draft_watermarker.sample(\n",
    ),
    (
        "    def sample_draft(\n",
        "    def _arc3_update_verify_len(self, idx_mapping: torch.Tensor) -> None:\n"
        "        \"\"\"arcagi3 runtime_patches adaptive-verify: the verify length of the requests just drafted.\"\"\"\n"
        "        conf = self._arc3_conf[idx_mapping]\n"
        "        k = conf.shape[1]\n"
        "        bins = torch.bucketize(conf, self._arc3_edges)\n"
        "        rows = torch.arange(k, device=conf.device).clamp_max(self._arc3_table.shape[0] - 1)\n"
        "        survival = torch.cumprod(self._arc3_table[rows.unsqueeze(0), bins], dim=1)\n"
        "        self._arc3_verify_len[idx_mapping] = (survival >= self._arc3_tau).sum(dim=1).to(torch.int32)\n"
        "\n"
        "    def sample_draft(\n",
    ),
]
runner_edits = [
    (
        "            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens\n",
        "            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens\n"
        "            if getattr(self.speculator, \"_arc3_conf\", None) is not None:  # arcagi3 adaptive-verify\n"
        "                self.speculator._arc3_update_verify_len(input_batch.idx_mapping)\n",
    ),
    (
        "        # Run model.\n",
        "        # arcagi3 runtime_patches adaptive-verify: mark the verify tokens past each request's verify length\n"
        "        # (read by the target MoE router and the rejection sampler)\n"
        "        if getattr(self.speculator, \"_arc3_conf\", None) is not None:\n"
        "            from vllm.model_executor.layers.fused_moe.router import fused_topk_router as _arc3_rt\n"
        "\n"
        "            if _arc3_rt._ARC3_VERIFY_MASK is None:\n"
        "                _arc3_rt._ARC3_VERIFY_MASK = torch.zeros(\n"
        "                    self.max_num_tokens + 1024, dtype=torch.bool, device=self.device\n"
        "                )\n"
        "            _arc3_mask = _arc3_rt._ARC3_VERIFY_MASK\n"
        "            _arc3_mask.zero_()\n"
        "            _arc3_n, _arc3_r = input_batch.num_tokens, input_batch.num_reqs\n"
        "            if _arc3_n > 0 and _arc3_r > 0:\n"
        "                _qsl = input_batch.query_start_loc[: _arc3_r + 1]\n"
        "                _tok = torch.arange(_arc3_n, device=_arc3_mask.device)\n"
        "                _req = torch.searchsorted(_qsl[1:], _tok, right=True).clamp_max(_arc3_r - 1)\n"
        "                _local = _tok - _qsl[_req]\n"
        "                _qlen = _qsl[_req + 1] - _qsl[_req]\n"
        "                _len = self.speculator._arc3_verify_len[input_batch.idx_mapping[:_arc3_r][_req]]\n"
        "                _arc3_mask[:_arc3_n] = (_qlen == self.num_speculative_steps + 1) & (_local > _len)\n"
        "\n"
        "        # Run model.\n",
    ),
]
rs_edits = [
    (
        "            self.sampler.req_states.prefill_len.gpu,\n"
        "        )\n"
        "\n"
        "        max_num_logprobs = self.sampler.sampling_states.max_num_logprobs(\n",
        "            self.sampler.req_states.prefill_len.gpu,\n"
        "        )\n"
        "        # arcagi3 runtime_patches adaptive-verify: trimmed drafts become -1 placeholders (verification stops;\n"
        "        # the next token is sampled from the target distribution)\n"
        "        from vllm.model_executor.layers.fused_moe.router import fused_topk_router as _arc3_rt\n"
        "\n"
        "        if _arc3_rt._ARC3_VERIFY_MASK is not None:\n"
        "            draft_sampled = draft_sampled.masked_fill(\n"
        "                _arc3_rt._ARC3_VERIFY_MASK[input_batch.logits_indices], -1\n"
        "            )\n"
        "\n"
        "        max_num_logprobs = self.sampler.sampling_states.max_num_logprobs(\n",
    ),
]
router_edits = [
    (
        "def _arc3_router_applies(",
        "# arcagi3 runtime_patches adaptive-verify: [tokens] bool, the verify tokens of trimmed drafts (model runner)\n"
        "_ARC3_VERIFY_MASK = None\n"
        "_ARC3_VERIFY_E = int(__import__(\"os\").environ.get(\"VLLM_ARC3_ADAPTIVE_VERIFY_E\", \"480\") or 480)\n"
        "\n"
        "\n"
        "def _arc3_router_applies(",
    ),
    (
        "            HAS_PAD=arc3_padding is not None, EP=1 << (gating_output.shape[1] - 1).bit_length(),\n"
        "            num_warps=4,\n"
        "        )\n"
        "        return topk_weights, topk_indices\n",
        "            HAS_PAD=arc3_padding is not None, EP=1 << (gating_output.shape[1] - 1).bit_length(),\n"
        "            num_warps=4,\n"
        "        )\n"
        "        if _ARC3_VERIFY_MASK is not None and gating_output.shape[1] == _ARC3_VERIFY_E:\n"
        "            # arcagi3 runtime_patches adaptive-verify: trimmed verify tokens load no experts\n"
        "            _m = _ARC3_VERIFY_MASK[:rows].unsqueeze(1)\n"
        "            topk_indices.masked_fill_(_m, -1)\n"
        "            topk_weights.masked_fill_(_m, 0.0)\n"
        "        return topk_weights, topk_indices\n",
    ),
]
for path, edits in ((SPEC, spec_edits), (RUNNER, runner_edits), (RS, rs_edits), (ROUTER, router_edits)):
    text = open(SITE + path).read()
    for old, new in edits:
        c = text.count(old)
        if c != 1:
            sys.exit(f"{path}: old text occurs {c} times: {old[:90]!r}")
print("all anchors unique in the patched runtime")
entry = {
    "id": "adaptive-verify",
    "default": False,
    "requires": ["mtp-prob-draft-vocab", "router-topk-triton"],
    "why": (
        "Lossless adaptive verify length (VLLM_ARC3_ADAPTIVE_VERIFY=tau): each request verifies the prefix of its MTP "
        "drafts whose predicted survival (cumulative P(accept | position, draft q(x)), fitted on 97k logged verify "
        "cycles: q >= 0.99 -> 95% accepted, q < 0.05 -> 26%) stays >= tau; the trimmed drafts' verify tokens load no "
        "MoE experts (router expert id -1, as CUDA-graph padding rows) and become -1 placeholders in the rejection "
        "sampler (stop; next token from the target distribution). Fixed batch shape. MEASURED A LOSS (replay25, "
        "2026-10-16): MTP3 tau 0.25 -2.7%, tau 0.35 -4.2%, MTP4 + trimming tau 0.25 -7.7% tok/s - the MoE time follows "
        "the distinct experts touched, and trimming a few scattered low-confidence tokens of ~100 hardly reduces them "
        "(masking a whole position of every request saves 1.6-2.5 ms, but that is MTP2 vs MTP3), while every trimmed "
        "draft loses its acceptance. Kept for reference; do not enable."
    ),
    "files": [
        {"file": SPEC, "edits": spec_edits},
        {"file": RUNNER, "edits": runner_edits},
        {"file": RS, "edits": rs_edits},
        {"file": ROUTER, "edits": router_edits},
    ],
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'adaptive-verify'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"adaptive-verify written to {APPLY}")
