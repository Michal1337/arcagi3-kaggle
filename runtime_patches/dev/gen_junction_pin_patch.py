"""gen_junction_pin_patch.py APPLY_PY: the junction-pin runtime patch, from arcagi's kaggle/flashnext_patches/
junction_pin_patch.py (github Michal1337/arcagi2-kaggle, submission-v26 = vllm031; vendored unchanged next to this file as
arcagi_junction_pin_patch.py, the source of the edits).

A first call and a far-back resume (a whole-context re-prefill, a post-trim prompt) re-prefill the shared system
prompt too: the GDN / PLE state at its end exists only where a prefill chunk ended and is evictable like any cached
block (2026-10-29 e2e: several far-back resumes landed at 0). With ARC_JUNCTION_PIN=1 the scheduler ends a prefill
chunk at the system prompt's junction (after '<|im_end|>\\n<|im_start|>user\\n', its 128 boundary), the next allocation
copies each mamba group's state and each attention group's block there into held blocks, and their prefix-cache entries
are registered one step later: every request carrying that prefix resumes there, whatever was evicted. One pin per
distinct system prompt (2 x mamba groups + attention groups blocks each, released after ARC_JUNCTION_PIN_IDLE_S
untouched or beyond ARC_JUNCTION_PIN_MAX); ARC_JUNCTION_PIN_TASK=1 adds per-task pins at the first user message's end
(off: arcagi measured ~2k tokens per trim for 4 blocks per live task)."""
import importlib.util
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.environ.get(
    "ARC3_GEN_SITE",
    os.path.expanduser("~/arc3/lord_runtime_full/usr/local/lib/python3.12/dist-packages/"),
)  # its anchors are stock lines no earlier patch (decode-ckpt included) edits
APPLY = sys.argv[1]
spec = importlib.util.spec_from_file_location("arcagi_jpin", os.path.join(HERE, "arcagi_junction_pin_patch.py"))
jpin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jpin)

# Ours on top: the pin also holds the full attention blocks before A. A hit needs the whole attention chain from token
# 0; arcagi's pin copies only the block holding A, so with no session running (nothing referencing block 0) the
# chain could be evicted and the pin never hit. Full blocks are immutable: a reference, no copy (shared with every
# running session, so no extra memory in practice).
HOLD_OLD = (
    "                if sources and pool.get_num_free_blocks() >= len(sources) + _ARC_JPIN_RESERVE:\n"
    "                    for m, src in sources:\n"
    "                        self._arc_jpin_copy(pin, m, src, hashes[ia], a)\n"
    "                    pin[\"attn\"] = True\n"
)
HOLD_NEW = (
    "                if sources and pool.get_num_free_blocks() >= len(sources) + _ARC_JPIN_RESERVE:\n"
    "                    for m, src in sources:\n"
    "                        self._arc_jpin_copy(pin, m, src, hashes[ia], a)\n"
    "                        # arcagi3 runtime_patches junction-pin: and the full blocks before A (the hit's chain)\n"
    "                        for full in (m.req_to_blocks.get(request_id) or [])[: a // m.block_size]:\n"
    "                            if not full.is_null and full.block_hash is not None:\n"
    "                                full.ref_cnt += 1\n"
    "                                pin[\"blocks\"].append(full)\n"
    "                    pin[\"attn\"] = True\n"
)
FILES = {path: list(edits) for path, edits in jpin.FILES.items()}
KVM = "vllm/v1/core/kv_cache_manager.py"
FILES[KVM] = [(old, new.replace(HOLD_OLD, HOLD_NEW)) if HOLD_OLD in new else (old, new) for old, new in FILES[KVM]]
assert sum(HOLD_NEW in new for _, new in FILES[KVM]) == 1, "hold edit"

files = []
for path, edits in FILES.items():
    text = open(os.path.join(SITE, path)).read()
    for old, new in edits:
        if text.count(old) != 1:
            sys.exit(f"{path}: anchor x{text.count(old)}: {old[:90]!r}")
        text = text.replace(old, new)
        if text.count(new) != 1:
            sys.exit(f"{path}: new text not unique after the edit: {new[:90]!r}")
    files.append({"file": path, "edits": list(edits)})
print("all anchors unique in the patched runtime")
entry = {
    "id": "junction-pin",
    "default": False,
    "why": (
        "arcagi's junction_pin_patch (ARC_JUNCTION_PIN=1): the GDN / PLE state and the attention KV at the shared "
        "system prompt's end, copied into held blocks and registered in the prefix cache, so first calls, far-back "
        "resumes and post-trim prompts resume there instead of 0 whatever was evicted; ours on top: the full "
        "attention blocks before it are held too (the hit's chain). ARC_JUNCTION_PIN_TASK=1: also per-task pins at "
        "the first user message's end."
    ),
    "files": files,
}
s = open(APPLY).read()
old_entry = re.compile(r"(?m)^    \{'id': 'junction-pin'.*\},\n")
if old_entry.search(s):
    s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
else:
    marker = "\n]\n\n\ndef patch_files("
    assert s.count(marker) == 1, "apply.py marker"
    s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"junction-pin written to {APPLY}")
