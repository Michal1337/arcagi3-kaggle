"""gen_pr_60767_patch.py APPLY_PY: the pr-60767 patch - vLLM #60767 (NaN from freed sliding-window blocks), ported.

The sliding-window manager frees a running request's blocks below its window and replaces them with the null block,
but the worker's block-table row keeps the old ids. An attention tile that straddles the window start still loads
such a block (masked out, but 0 * NaN = NaN in P @ V); once it was reused (another request's KV, or with
kv-packed-state-groups a Mamba state slab read as FP8 KV) the DFlash drafter's output turns NaN (upstream:
acceptance 29% -> 41%). Upstream nulls, when the forward-pass tables are gathered, every entry of a sliding-window
group wholly below num_computed - (sliding_window - 1 + extra_retained_tokens). Ours differs in two ways:
- the entries are kernel blocks here (blocks_per_kv_block per manager block), so the count uses the kernel block size;
- the entries point at the request's first entry still in reach, not at the null block: dummy runs write Mamba state
  into block 0 (get_dummy_block_tables), and with kv-packed-state-groups that is the drafter's block 0 too, so it is
  not known to be finite. The first in-reach entry is a live block of the request (its manager block holds a token at
  or past the freeing point, so it was not freed) with finite KV.
No query of the step reads a substituted entry unmasked (all of them sit below the window of the first scheduled
position); DFlash's context-KV writes use positions >= that position. Disabled under context parallelism."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_swatest/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
BT = "vllm/v1/worker/gpu/block_table.py"
RUNNER = "vllm/v1/worker/gpu/model_runner.py"
TAG = "arcagi3 runtime_patches pr-60767"

bt_edits = [
    (
        "        slot_mapping_enabled: list[bool] | None = None,\n"
        "    ):\n"
        "        self.block_sizes = block_sizes\n",
        "        slot_mapping_enabled: list[bool] | None = None,\n"
        "        sliding_window_reach: list[int] | None = None,\n"
        "    ):\n"
        "        self.block_sizes = block_sizes\n",
    ),
    (
        "        self._slot_mapping_enabled = slot_mapping_enabled\n",
        "        self._slot_mapping_enabled = slot_mapping_enabled\n"
        f"        # {TAG} (vLLM #60767): per group, how many tokens below a\n"
        "        # request's first scheduled position attention can still read\n"
        "        # (sliding_window - 1 + extra_retained_tokens); 0 = not a sliding-window\n"
        "        # group. Under context parallelism a block-table column is not a\n"
        "        # contiguous token range: off.\n"
        "        if sliding_window_reach is None or cp_size > 1:\n"
        "            sliding_window_reach = [0] * self.num_kv_cache_groups\n"
        "        assert len(sliding_window_reach) == self.num_kv_cache_groups\n"
        "        self._sliding_window_reach = sliding_window_reach\n"
        "        self.has_sliding_window_groups = any(r > 0 for r in sliding_window_reach)\n",
    ),
    (
        "        self.slot_mapping_enabled = torch.tensor(\n"
        "            self._slot_mapping_enabled, dtype=torch.bool, device=self.device\n"
        "        )\n",
        "        self.slot_mapping_enabled = torch.tensor(\n"
        "            self._slot_mapping_enabled, dtype=torch.bool, device=self.device\n"
        "        )\n"
        "        self.sliding_window_reach = torch.tensor(\n"
        "            self._sliding_window_reach, dtype=torch.int32, device=self.device\n"
        "        )\n",
    ),
    (
        "        out: tuple[torch.Tensor, ...] | None = None,\n"
        "        out_ptrs: torch.Tensor | None = None,\n"
        "    ) -> tuple[torch.Tensor, ...]:\n"
        "        if self.num_kv_cache_groups == 0:\n"
        "            return ()\n",
        "        out: tuple[torch.Tensor, ...] | None = None,\n"
        "        out_ptrs: torch.Tensor | None = None,\n"
        "        num_computed_tokens: torch.Tensor | None = None,\n"
        "    ) -> tuple[torch.Tensor, ...]:\n"
        f"        # {TAG}: with num_computed_tokens ([max_num_reqs], indexed like\n"
        "        # the block tables), a sliding-window group's entries wholly below the\n"
        "        # reach of the request's first scheduled token point at its first entry\n"
        "        # in reach. The manager may have freed those blocks and they may be\n"
        "        # reused, while a KV tile straddling the window start still loads them:\n"
        "        # masked-out NaN in it reaches the output.\n"
        "        if self.num_kv_cache_groups == 0:\n"
        "            return ()\n"
        "        mask_sliding_window = (\n"
        "            self.has_sliding_window_groups and num_computed_tokens is not None\n"
        "        )\n"
        "        if not mask_sliding_window:\n"
        "            num_computed_tokens = self.sliding_window_reach  # unused by the kernel\n",
    ),
    (
        "            self.num_blocks.gpu.stride(0),\n"
        "            num_reqs,\n"
        "            BLOCK_SIZE=1024,  # type: ignore\n"
        "        )\n"
        "        return tuple(bt[:num_reqs_padded] for bt in out)\n",
        "            self.num_blocks.gpu.stride(0),\n"
        "            num_reqs,\n"
        "            num_computed_tokens,\n"
        "            self.sliding_window_reach,\n"
        "            self.kernel_block_sizes_tensor,\n"
        "            MASK_SLIDING_WINDOW=mask_sliding_window,\n"
        "            BLOCK_SIZE=1024,  # type: ignore\n"
        "        )\n"
        "        return tuple(bt[:num_reqs_padded] for bt in out)\n",
    ),
    (
        "    num_reqs,  # actual number of requests (for padding)\n"
        "    BLOCK_SIZE: tl.constexpr,\n"
        "):\n"
        "    # kv cache group id\n",
        "    num_reqs,  # actual number of requests (for padding)\n"
        "    num_computed_tokens_ptr,  # [max_num_reqs]\n"
        "    sliding_window_reach_ptr,  # [num_kv_cache_groups]\n"
        "    kernel_block_sizes_ptr,  # [num_kv_cache_groups]\n"
        "    MASK_SLIDING_WINDOW: tl.constexpr,\n"
        "    BLOCK_SIZE: tl.constexpr,\n"
        "):\n"
        "    # kv cache group id\n",
    ),
    (
        "    for i in tl.range(0, num_blocks, BLOCK_SIZE):\n"
        "        offset = i + tl.arange(0, BLOCK_SIZE)\n"
        "        block_ids = tl.load(src_row_ptr + offset, mask=offset < num_blocks)\n"
        "        tl.store(dst_row_ptr + offset, block_ids, mask=offset < num_blocks)\n",
        f"    # {TAG}: leading entries no query of this step can attend point at\n"
        "    # the first entry in reach (see BlockTables.gather_block_tables)\n"
        "    num_out = 0\n"
        "    first_in_reach = 0\n"
        "    if MASK_SLIDING_WINDOW:\n"
        "        reach = tl.load(sliding_window_reach_ptr + group_id)\n"
        "        first_pos = tl.load(num_computed_tokens_ptr + req_idx)\n"
        "        kernel_block_size = tl.load(kernel_block_sizes_ptr + group_id)\n"
        "        num_out = tl.where(\n"
        "            reach > 0, tl.maximum(first_pos - reach, 0) // kernel_block_size, 0\n"
        "        )\n"
        "        num_out = tl.minimum(num_out, tl.maximum(num_blocks - 1, 0))\n"
        "        first_in_reach = tl.load(src_row_ptr + num_out, mask=num_out < num_blocks, other=0)\n"
        "\n"
        "    for i in tl.range(0, num_blocks, BLOCK_SIZE):\n"
        "        offset = i + tl.arange(0, BLOCK_SIZE)\n"
        "        block_ids = tl.load(src_row_ptr + offset, mask=offset < num_blocks)\n"
        "        if MASK_SLIDING_WINDOW:\n"
        "            block_ids = tl.where(offset < num_out, first_in_reach, block_ids)\n"
        "        tl.store(dst_row_ptr + offset, block_ids, mask=offset < num_blocks)\n",
    ),
]

runner_edits = [
    (
        "from vllm.v1.kv_cache_interface import (\n"
        "    KVCacheConfig,\n"
        "    MambaSpec,\n"
        "    UniformTypeKVCacheSpecs,\n"
        ")\n",
        "from vllm.v1.kv_cache_interface import (\n"
        "    KVCacheConfig,\n"
        "    MambaSpec,\n"
        "    SlidingWindowSpec,\n"
        "    UniformTypeKVCacheSpecs,\n"
        ")\n",
    ),
    (
        "        slot_mapping_enabled = []\n"
        "        for kv_cache_group in kv_cache_config.kv_cache_groups:\n",
        "        slot_mapping_enabled = []\n"
        f"        sliding_window_reach = []  # {TAG}\n"
        "        for kv_cache_group in kv_cache_config.kv_cache_groups:\n",
    ),
    (
        "            slot_mapping_enabled.append(layer_spec.uses_slot_mapping)\n",
        "            slot_mapping_enabled.append(layer_spec.uses_slot_mapping)\n"
        "            sliding_window_reach.append(\n"
        "                layer_spec.sliding_window - 1 + layer_spec.extra_retained_tokens\n"
        "                if isinstance(layer_spec, SlidingWindowSpec)\n"
        "                else 0\n"
        "            )\n",
    ),
    (
        "            slot_mapping_enabled=slot_mapping_enabled,\n"
        "            cp_size=self.dcp_size,\n",
        "            slot_mapping_enabled=slot_mapping_enabled,\n"
        "            sliding_window_reach=sliding_window_reach,\n"
        "            cp_size=self.dcp_size,\n",
    ),
    (
        "        block_tables = self.block_tables.gather_block_tables(\n"
        "            input_batch.idx_mapping,\n"
        "            num_reqs_padded=input_batch.num_reqs_after_padding,\n"
        "        )\n",
        "        block_tables = self.block_tables.gather_block_tables(\n"
        "            input_batch.idx_mapping,\n"
        "            num_reqs_padded=input_batch.num_reqs_after_padding,\n"
        f"            num_computed_tokens=self.req_states.num_computed_tokens.gpu,  # {TAG}\n"
        "        )\n",
    ),
]

FILES = ((BT, bt_edits), (RUNNER, runner_edits))
for path, edits in FILES:
    text = open(SITE + path).read()
    for old, new in edits:
        c = text.count(old)
        if c != 1:
            sys.exit(f"{path}: old text occurs {c} times: {old[:90]!r}")
        text = text.replace(old, new)
        if text.count(new) != 1:
            sys.exit(f"{path}: new text not unique after the edit: {new[:90]!r}")
print("all anchors unique in the patched runtime")
entry = {
    "id": "pr-60767",
    "default": False,
    "why": (
        "vLLM #60767 (NaN from freed sliding-window blocks, upstream DFlash acceptance 29% -> 41%), ported: the "
        "worker's block-table rows keep the ids of sliding-window blocks the manager freed below the window, and an "
        "attention tile straddling the window start still loads them (masked, but 0 * NaN = NaN). When the "
        "forward-pass tables are gathered, a sliding-window group's entries wholly below num_computed - "
        "(sliding_window - 1 + extra_retained_tokens) now point at the request's first entry in reach (a live block "
        "with finite KV; upstream uses the null block, which here holds dummy-run Mamba state under "
        "kv-packed-state-groups). Counted in kernel blocks. Only sliding-window groups (the DFlash drafter) change."
    ),
    "files": [{"file": path, "edits": edits} for path, edits in FILES],
}
s = open(APPLY).read()
old_entry = re.compile(r"(?m)^    \{'id': 'pr-60767'.*\},\n")
if old_entry.search(s):
    s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
else:
    marker = "\n]\n\n\ndef patch_files("
    assert s.count(marker) == 1, "apply.py marker"
    s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"pr-60767 written to {APPLY}")
