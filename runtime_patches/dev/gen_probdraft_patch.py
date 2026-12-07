"""gen_probdraft_patch.py APPLY_PY: the mtp-prob-draft-vocab runtime patch (on top of draft-head-fp8): probabilistic MTP
drafting (speculative config draft_sample_method="probabilistic") over the 32k draft vocabulary instead of the full LM
head - the draft distribution q is the draft head's logits over its ids (-inf elsewhere), sampled with the request's
temperature / top-k / top-p; the rejection sampler's min(1, p / q) test keeps the target distribution exact."""
import os
import re
import sys

HOME = os.path.expanduser("~")
# anchors: a runtime with draft-head-fp8 applied (cp -al of lord_runtime_fi071 + apply.py --only draft-head-fp8)
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_gen/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
MTP = "vllm/models/qwen4_exp/nvidia/mtp.py"
PROP = "vllm/v1/spec_decode/llm_base_proposer.py"

mtp_edits = [
    (
        "            return self.token_ids[logits.argmax(dim=-1)]\n"
        "        logits = F.linear(hidden_states.to(self.weight.dtype), self.weight)\n"
        "        return self.token_ids[logits.argmax(dim=-1)]\n",
        "            return self.token_ids[logits.argmax(dim=-1)]\n"
        "        logits = F.linear(hidden_states.to(self.weight.dtype), self.weight)\n"
        "        return self.token_ids[logits.argmax(dim=-1)]\n"
        "\n"
        "    def full_vocab_logits(self, hidden_states: torch.Tensor, vocab_size: int) -> torch.Tensor:\n"
        "        # arcagi3 runtime_patches mtp-prob-draft-vocab: the draft head's logits scattered into a\n"
        "        # [rows, vocab] FP32 tensor, -inf outside the draft vocabulary; the alignment padding repeats\n"
        "        # the last id, so only its first copy is kept (no double-counted probability)\n"
        "        if self.arc3_fp8:\n"
        "            logits = arc3_draft_head_fp8_logits(\n"
        "                hidden_states.to(torch.bfloat16), self.weight_fp8, self.weight_scale\n"
        "            )\n"
        "        else:\n"
        "            logits = F.linear(hidden_states.to(self.weight.dtype), self.weight)\n"
        "        n = self._arc3_num_real\n"
        "        out = torch.full(\n"
        "            (logits.shape[0], vocab_size), float(\"-inf\"), dtype=torch.float32, device=logits.device\n"
        "        )\n"
        "        sub = logits[:, :n].float()\n"
        "        topk = getattr(self, \"_arc3_draft_topk\", None)\n"
        "        if topk is None:\n"
        "            import os\n"
        "\n"
        "            topk = self._arc3_draft_topk = int(os.environ.get(\"VLLM_ARC3_DRAFT_TOPK\", \"0\") or 0)\n"
        "            # (A/B) VLLM_ARC3_DRAFT_SCALE: q from the draft logits x scale (> 1 sharper, < 1 flatter); any q\n"
        "            # keeps the min(1, p / q) test exact, the scale only moves the acceptance\n"
        "            self._arc3_draft_scale = float(os.environ.get(\"VLLM_ARC3_DRAFT_SCALE\", \"1\") or 1)\n"
        "        if self._arc3_draft_scale != 1.0:\n"
        "            sub = sub * self._arc3_draft_scale\n"
        "        if topk > 0:\n"
        "            # q restricted to the draft's own top-k (the target samples from its top-k only, so draft\n"
        "            # mass outside it is always rejected); any q keeps the min(1, p / q) test exact\n"
        "            kth = sub.topk(topk, dim=-1).values[:, -1:]\n"
        "            sub = sub.masked_fill(sub < kth, float(\"-inf\"))\n"
        "        out.index_copy_(1, self.token_ids[:n], sub)\n"
        "        return out\n",
    ),
    (
        "    def get_top_tokens(\n"
        "        self, hidden_states: torch.Tensor, spec_step_idx: int = 0\n"
        "    ) -> torch.Tensor:\n",
        "    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:\n"
        "        \"\"\"arcagi3 runtime_patches mtp-prob-draft-vocab: probabilistic drafting's logits over the draft\n"
        "        vocabulary (None without one: the proposer then uses compute_logits).\"\"\"\n"
        "        if self.draft_vocab_head is None:\n"
        "            return None\n"
        "        return self.draft_vocab_head.full_vocab_logits(hidden_states, self.config.vocab_size)\n"
        "\n"
        "    def get_top_tokens(\n"
        "        self, hidden_states: torch.Tensor, spec_step_idx: int = 0\n"
        "    ) -> torch.Tensor:\n",
    ),
]
prop_edits = [
    (
        "        if not self._enable_probabilistic_draft_probs or sampling_metadata.all_greedy:\n"
        "            return self._greedy_sample(hidden_states), None\n"
        "        logits = self.model.compute_logits(hidden_states)\n",
        "        if not self._enable_probabilistic_draft_probs or sampling_metadata.all_greedy:\n"
        "            return self._greedy_sample(hidden_states), None\n"
        "        # arcagi3 runtime_patches mtp-prob-draft-vocab: a draft-vocabulary head samples over its ids\n"
        "        model = self.model.unwrap() if hasattr(self.model, \"unwrap\") else self.model\n"
        "        logits = None\n"
        "        if self.use_local_argmax_reduction and hasattr(model, \"compute_draft_logits\"):\n"
        "            logits = model.compute_draft_logits(hidden_states)\n"
        "        if logits is None:\n"
        "            logits = self.model.compute_logits(hidden_states)\n",
    )
]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "probdraft_extra.py")).read())
mtp_edits.insert(0, INIT_EDIT)
for path, edits in ((MTP, mtp_edits), (PROP, prop_edits), (SPEC, SPEC_EDITS)):
    text = open(SITE + path).read()
    for old, new in edits:
        c = text.count(old)
        if c != 1:
            sys.exit(f"{path}: old text occurs {c} times: {old[:80]!r}")
print("all anchors unique in the draft-head-fp8 runtime")
entry = {
    "id": "mtp-prob-draft-vocab",
    "default": False,
    "requires": ["draft-head-fp8"],
    "why": (
        "Probabilistic MTP drafting (serve with DRAFT_SAMPLE=probabilistic -> draft_sample_method) through the "
        "32k draft-vocabulary head instead of the full LM head: q = softmax of the draft head's logits over its ids "
        "(-inf elsewhere; the alignment padding's repeated ids masked), sampled with the request's temperature / "
        "top-k / top-p; the standard rejection sampler's min(1, p / q) keeps the target distribution exact. Greedy "
        "drafting (the default) is accepted with p(draft argmax), probabilistic with sum(min(p, q))."
    ),
    "files": [{"file": MTP, "edits": mtp_edits}, {"file": PROP, "edits": prop_edits}, {"file": SPEC, "edits": SPEC_EDITS}],
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'mtp-prob-draft-vocab'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"mtp-prob-draft-vocab written to {APPLY}")
