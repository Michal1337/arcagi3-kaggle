"""gen_swa_decode_tail_patch.py APPLY_PY: the swa-decode-tail patch - decode-ckpt's reply-end resume point for
sliding-window groups (the DFlash drafter's).

decode-ckpt registers a finished request's reply end (the last prefix-match-unit boundary its decode crossed) for the
full-attention groups (an extra key on the tail block) and the mamba groups (the decode-checkpoint state block). A
sliding-window group got nothing, and a hybrid hit is the minimum over the groups: with a DFlash drafter every next
turn fell back to the prompt tail and re-prefilled the reply (config C's +9-11% gone). With swa-fine-hits a
sliding-window hit at a unit boundary needs the tail block there (a partial entry, or a cached full block on a block
boundary) and the full blocks back to the window start cached; the reachable-block mask hashes only the windows of the
prompt-end boundaries, none of the decode's. Now, at the finish (decode-ckpt's KVCacheManager hook, which calls every
manager's arc3_register_decode_tail), the sliding-window manager hashes its window blocks behind the reply-end
boundary while the request still holds them and adds the partial entry on the tail, with the lookahead token as full
attention records it (so the next turn's copy of the tail is tracked by decode-ckpt's SETTLE / evict-first logic).
The window behind the boundary B is still allocated at the finish when the window is a multiple of the unit (DFlash2:
2048 = 16 x 128): the window blocks are freed on committed tokens c <= end - 1 <= B + 126, and the block holding
B - window + 1 goes only at c >= B + 127. Otherwise the registration is skipped (a null block in the window).
Requires decode-ckpt and swa-fine-hits; generate against a runtime with both applied."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = os.environ.get("ARC3_GEN_SITE", f"{HOME}/arc3/lord_runtime_dfltest/usr/local/lib/python3.12/dist-packages/")
APPLY = sys.argv[1]
STKM = "vllm/v1/core/single_type_kv_cache_manager.py"

METHOD = r'''
    def arc3_register_decode_tail(self, request: Request, num_tokens: int, token: int) -> None:
        """arcagi3 runtime_patches swa-decode-tail: decode-ckpt's reply-end entry for a sliding-window group. A
        fine-grained hit at ``num_tokens`` (swa-fine-hits) reads the tail block there and the full blocks back to the
        window start; the reachable-block mask hashed none of the decode's blocks, so they are hashed here while the
        finished request still holds them. The tail gets a partial entry (an extra key: the block keeps any prompt-tail
        entry) and the lookahead token, as full attention records it."""
        if (
            not self.kv_cache_spec.prefix_cacheable
            or self.cache_hit_alignment_tokens >= self.block_size
        ):
            return
        from vllm.v1.core.kv_cache_utils import (
            BlockHashListWithBlockSize,
            make_block_hash_with_group_id,
        )

        pool = self.block_pool
        blocks = self.req_to_blocks.get(request.request_id) or []
        tail_idx = (num_tokens - 1) // self.block_size
        first_idx = max(0, num_tokens - self.sliding_window + 1) // self.block_size
        if tail_idx >= len(blocks) or any(b.is_null for b in blocks[first_idx : tail_idx + 1]):
            return  # part of the window is gone: the next turn resumes at the prompt tail
        full_hashes = BlockHashListWithBlockSize(
            request.block_hashes, pool.hash_block_size, self.block_size
        )
        partial = num_tokens % self.block_size != 0
        for i in range(first_idx, tail_idx if partial else tail_idx + 1):
            pool._insert_block_hash(
                make_block_hash_with_group_id(full_hashes[i], self.kv_cache_group_id),
                blocks[i],
                num_tokens=(i + 1) * self.block_size,
            )
        tail = blocks[tail_idx]
        if partial:
            pool._insert_block_hash(
                make_block_hash_with_group_id(
                    request.block_hashes[num_tokens // pool.hash_block_size - 1],
                    self.kv_cache_group_id,
                ),
                tail,
                num_tokens=num_tokens,
            )
        pool.arc3_lookahead.setdefault(tail.block_id, {})[num_tokens] = token
'''

old_method = (
    "        self.extra_retained_tokens = kv_cache_spec.extra_retained_tokens\n"
    "\n"
    "    def cache_blocks(\n"
)
new_method = (
    "        self.extra_retained_tokens = kv_cache_spec.extra_retained_tokens\n"
    + METHOD
    + "\n"
    "    def cache_blocks(\n"
)

FILES = ((STKM, [(old_method, new_method)]),)
for path, edits in FILES:
    text = open(SITE + path).read()
    for old, new in edits:
        c = text.count(old)
        if c != 1:
            sys.exit(f"{path}: old text occurs {c} times: {old[:90]!r}")
        text = text.replace(old, new)
        if text.count(new) != 1:
            sys.exit(f"{path}: new text not unique after the edit: {new[:90]!r}")
stkm = open(SITE + STKM).read()
for sym in ("supports_fine_grained_hash_lookup: ClassVar[bool] = True", "self.block_pool.arc3_lookahead",
            "def _arc3_find_fine_grained_hit("):
    assert sym in stkm, f"needs decode-ckpt and swa-fine-hits applied: {sym}"
print("all anchors unique in the patched runtime")
entry = {
    "id": "swa-decode-tail",
    "default": False,
    "requires": ["decode-ckpt", "swa-fine-hits"],
    "why": (
        "decode-ckpt's reply-end resume point for sliding-window groups (a DFlash drafter): decode-ckpt registered "
        "only the full-attention tails and the mamba decode-checkpoint blocks, and a hybrid hit is the minimum over "
        "the groups, so with DFlash every next turn fell back to the prompt tail and re-prefilled the reply. At the "
        "finish the sliding-window manager hashes its window blocks behind the reply-end boundary (the reachable-block "
        "mask hashed none of the decode's) and adds a partial entry on the tail, with the lookahead token (SETTLE / "
        "evict-first track the next turn's copy). With a window that is a multiple of the unit (DFlash2: 2048) the "
        "window is always still allocated at the finish; otherwise a freed window block skips the registration."
    ),
    "files": [{"file": path, "edits": edits} for path, edits in FILES],
}
s = open(APPLY).read()
old_entry = re.compile(r"(?m)^    \{'id': 'swa-decode-tail'.*\},\n")
if old_entry.search(s):
    s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
else:
    marker = "\n]\n\n\ndef patch_files("
    assert s.count(marker) == 1, "apply.py marker"
    s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"swa-decode-tail written to {APPLY}")
