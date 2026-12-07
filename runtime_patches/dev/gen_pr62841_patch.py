"""gen_pr62841_patch.py APPLY_PY: vllm#62841 (merged 2026-10-23, after our e9757321 base). The Mamba manager's
partial-tail caching re-marked a block that already holds the matching hash (from a hit or an earlier step) as cached
in this step, which defers every sibling request hitting it to the next step: requests sharing a prompt boundary (all
games' common system prompt at start-up) were admitted one per step. Converted from the PR diff (test excluded)."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_dbtest/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
F = "vllm/v1/core/single_type_kv_cache_manager.py"

old = (
    "        source_block = blocks[block_idx]\n"
    "        if source_block.is_null:\n"
    "            return None\n"
    "\n"
    "        partial_hash = self.block_pool.cache_partial_block(\n"
)
new = (
    "        source_block = blocks[block_idx]\n"
    "        if source_block.is_null:\n"
    "            return None\n"
    "        # Already keyed here by a hit or an earlier step; re-caching would\n"
    "        # mark it cached this step and defer every sibling that hits it.\n"
    "        if source_block.block_hash_num_tokens == num_tokens:\n"
    "            return None\n"
    "\n"
    "        partial_hash = self.block_pool.cache_partial_block(\n"
)
text = open(SITE + F).read()
assert text.count(old) == 1, f"anchor x{text.count(old)}"
entry = {
    "id": "pr-62841",
    "default": False,
    "why": (
        "vllm#62841 (merged 2026-10-23, after our e9757321 base): the Mamba partial-tail caching re-marked a block "
        "already keyed at that boundary as cached this step, deferring every sibling request that hits it - requests "
        "sharing a prompt boundary (the games' common system prompt at start) were admitted one per step. Converted "
        "from the PR diff (test excluded)."
    ),
    "file": F,
    "edits": [(old, new)],
}
s = open(APPLY).read()
old_entry = re.compile(r"(?m)^    \{'id': 'pr-62841'.*\},\n")
if old_entry.search(s):
    s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
else:
    marker = "\n]\n\n\ndef patch_files("
    assert s.count(marker) == 1, "apply.py marker"
    s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"pr-62841 written to {APPLY}")
