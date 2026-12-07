# extra edits for gen_probdraft_patch.py: the GPU-worker speculator path + an init-time real-id count (graph-safe)
INIT_EDIT = (
    "        padding = -token_ids.numel() % self.ROW_ALIGNMENT\n",
    "        padding = -token_ids.numel() % self.ROW_ALIGNMENT\n"
    "        # arcagi3 runtime_patches mtp-prob-draft-vocab: the real ids (before the alignment padding)\n"
    "        self._arc3_num_real = int(token_ids.numel())\n",
)
SPEC = "vllm/v1/worker/gpu/spec_decode/speculator.py"
SPEC_EDITS = [
    (
        "        if self.speculative_config.draft_sample_method == \"probabilistic\":\n"
        "            raise ValueError(\n"
        "                \"use_local_argmax_reduction is not compatible with \"\n",
        "        if self.speculative_config.draft_sample_method == \"probabilistic\" and not hasattr(\n"
        "            self.model, \"compute_draft_logits\"\n"
        "        ):  # arcagi3 runtime_patches mtp-prob-draft-vocab: a draft-vocab head samples over its ids\n"
        "            raise ValueError(\n"
        "                \"use_local_argmax_reduction is not compatible with \"\n",
    ),
    (
        "        if draft_logits is not None:\n"
        "            logits = self.model.compute_logits(hidden_states)\n",
        "        if draft_logits is not None:\n"
        "            # arcagi3 runtime_patches mtp-prob-draft-vocab: q over the draft vocabulary (-inf elsewhere)\n"
        "            logits = None\n"
        "            if self.use_local_argmax_reduction and hasattr(self.model, \"compute_draft_logits\"):\n"
        "                logits = self.model.compute_draft_logits(hidden_states)\n"
        "            if logits is None:\n"
        "                logits = self.model.compute_logits(hidden_states)\n",
    ),
]
