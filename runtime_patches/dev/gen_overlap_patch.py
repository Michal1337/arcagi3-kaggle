"""gen_overlap_patch.py APPLY_PY: the gdn-commit-overlap runtime patch - the RecoverSSM state commit (6 launches,
~1.8 ms per decode cycle at 21 contexts, a write-back of the accepted GDN states) ran on the main stream between the
target's sampling and the MTP draft, which never reads the target's GDN states. With VLLM_ARC3_GDN_COMMIT_OVERLAP=1 it
(and the align bookkeeping after it) runs on a side stream that first waits for the main stream, concurrently with the
draft; the main stream waits for it after the drafts are enqueued, before any GPU work of the next step. The commit's
metadata stays referenced until that wait is enqueued (no allocator reuse while the side stream reads it)."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_gen/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
MH = "vllm/v1/worker/gpu/model_states/mamba_hybrid.py"
MR = "vllm/v1/worker/gpu/model_runner.py"

body_old = (
    "        if self.recoverssm is not None:\n"
    "            self.recoverssm.commit_step(\n"
    "                num_sampled,\n"
    "                idx_mapping,\n"
    "                state_indices=(self._mamba_state_idx_gpu if self._align_mode else None),\n"
    "                num_accepted_tokens=self.num_accepted_tokens_gpu,\n"
    "            )\n"
    "\n"
    "        if not num_reqs:\n"
    "            return\n"
    "\n"
    "        # Align: save the running state to the block-aligned position when\n"
    "        # spec-decode acceptance leaves the sequence non-block-aligned (mirrors\n"
    "        # the V1 align postprocess). num_computed_tokens already holds the\n"
    "        # post-step advanced count.\n"
    "        if (\n"
    "            self._align_mode\n"
    "            and num_computed_tokens is not None\n"
    "            and self._mamba_ctx is not None\n"
    "        ):\n"
    "            self._mamba_ctx.run_fused_postprocess_align(\n"
    "                num_reqs,\n"
    "                self.num_accepted_tokens_gpu,\n"
    "                self._mamba_state_idx_gpu,\n"
    "                num_computed_tokens,\n"
    "                idx_mapping,\n"
    "            )\n"
)
body_new = (
    "        def _arc3_body() -> None:\n"
    "            if self.recoverssm is not None:\n"
    "                self.recoverssm.commit_step(\n"
    "                    num_sampled,\n"
    "                    idx_mapping,\n"
    "                    state_indices=(self._mamba_state_idx_gpu if self._align_mode else None),\n"
    "                    num_accepted_tokens=self.num_accepted_tokens_gpu,\n"
    "                )\n"
    "\n"
    "            if not num_reqs:\n"
    "                return\n"
    "\n"
    "            # Align: save the running state to the block-aligned position when\n"
    "            # spec-decode acceptance leaves the sequence non-block-aligned (mirrors\n"
    "            # the V1 align postprocess). num_computed_tokens already holds the\n"
    "            # post-step advanced count.\n"
    "            if (\n"
    "                self._align_mode\n"
    "                and num_computed_tokens is not None\n"
    "                and self._mamba_ctx is not None\n"
    "            ):\n"
    "                self._mamba_ctx.run_fused_postprocess_align(\n"
    "                    num_reqs,\n"
    "                    self.num_accepted_tokens_gpu,\n"
    "                    self._mamba_state_idx_gpu,\n"
    "                    num_computed_tokens,\n"
    "                    idx_mapping,\n"
    "                )\n"
    "\n"
    "        # arcagi3 runtime_patches gdn-commit-overlap: the commit + align on a side stream, concurrent with the\n"
    "        # MTP draft (it never reads the target's GDN states); the model runner makes the main stream wait\n"
    "        # for _arc3_commit_event after enqueuing the drafts\n"
    "        side = _arc3_commit_stream(self)\n"
    "        if side is None or isinstance(num_sampled, int) or not num_reqs or self.recoverssm is None:\n"
    "            _arc3_body()\n"
    "            return\n"
    "        held = (self.recoverssm._step, num_sampled, idx_mapping, num_computed_tokens)\n"
    "        side.wait_stream(torch.cuda.current_stream())\n"
    "        with torch.cuda.stream(side):\n"
    "            _arc3_body()\n"
    "        event = torch.cuda.Event()\n"
    "        event.record(side)\n"
    "        self._arc3_commit_event = event\n"
    "        self._arc3_commit_held = held\n"
)
helper_anchor = "@triton.jit\ndef _scatter_num_accepted_kernel("
helper_new = (
    "def _arc3_commit_stream(state):\n"
    "    \"\"\"arcagi3 runtime_patches gdn-commit-overlap: the side stream (VLLM_ARC3_GDN_COMMIT_OVERLAP=1), else None.\"\"\"\n"
    "    stream = getattr(state, \"_arc3_commit_stream_obj\", None)\n"
    "    if stream is None:\n"
    "        import os\n"
    "\n"
    "        stream = False\n"
    "        if os.environ.get(\"VLLM_ARC3_GDN_COMMIT_OVERLAP\", \"0\") == \"1\":\n"
    "            stream = torch.cuda.Stream()\n"
    "        state._arc3_commit_stream_obj = stream\n"
    "    return stream or None\n"
    "\n"
    "\n" + helper_anchor
)
mr_old = (
    "                self.pp_handler.broadcast_drafts(\n"
    "                    self.req_states.draft_tokens, input_batch\n"
    "                )\n"
    "\n"
    "        # Post-step KV connector related operations.\n"
)
mr_new = (
    "                self.pp_handler.broadcast_drafts(\n"
    "                    self.req_states.draft_tokens, input_batch\n"
    "                )\n"
    "\n"
    "        # arcagi3 runtime_patches gdn-commit-overlap: the next step's GPU work after the side-stream commit\n"
    "        _arc3_event = getattr(self.model_state, \"_arc3_commit_event\", None)\n"
    "        if _arc3_event is not None:\n"
    "            torch.cuda.current_stream().wait_event(_arc3_event)\n"
    "            self.model_state._arc3_commit_event = None\n"
    "            self.model_state._arc3_commit_held = None\n"
    "\n"
    "        # Post-step KV connector related operations.\n"
)
mh_edits = [(body_old, body_new), (helper_anchor, helper_new)]
mr_edits = [(mr_old, mr_new)]
for path, edits in ((MH, mh_edits), (MR, mr_edits)):
    text = open(SITE + path).read()
    for old, new in edits:
        c = text.count(old)
        if c != 1:
            sys.exit(f"{path}: old text occurs {c} times: {old[:90]!r}")
print("all anchors unique in the patched runtime")
entry = {
    "id": "gdn-commit-overlap",
    "default": False,
    "why": (
        "The RecoverSSM GDN state commit (~1.8 ms per decode cycle at 21 contexts: 6 launches writing back the accepted "
        "states) ran on the main stream between the target's sampling and the MTP draft, which never reads the "
        "target's GDN states. With VLLM_ARC3_GDN_COMMIT_OVERLAP=1 the commit and the align bookkeeping run on a side "
        "stream concurrent with the draft; the main stream waits for them after the drafts are enqueued. Same results."
    ),
    "files": [{"file": MH, "edits": mh_edits}, {"file": MR, "edits": mr_edits}],
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'gdn-commit-overlap'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"gdn-commit-overlap written to {APPLY}")
