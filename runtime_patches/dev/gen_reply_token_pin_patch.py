"""gen_reply_token_pin_patch.py APPLY_PY [SITE]: the reply-token-pin runtime patch, from arcagi's
kaggle/flashnext_patches/reply_token_pin_patch.py (github Michal1337/arcagi2-kaggle, submission-v26 = vllm031; vendored
unchanged next to this file as arcagi_reply_token_pin_patch.py, the source of the edits).

The chat API re-tokenizes the conversation from text every turn. Now and then the model writes a word with a split
the tokenizer would not choose (arcagi: 8 of 192 replies); the next prompt then differs from the cached ids inside the
last reply and the next turn resumes at the prompt-tail fallback (re-prefilling the reply). With ARC_REPLY_PIN=1
(default 0) the API server keeps the generated ids of such replies (record, at a request's finish) and puts them back
into later prompts' assistant spans (splice, right after tokenization): the prompt text is unchanged, only its split is
the model's own, so the next turn resumes at the reply end. One API server process (the store is in its memory).

Ours: their store module (vllm/_arc_reply_pins.py) is built from its source inside output_processor.py (apply.py
edits existing files only), and both sides import it from there."""
import importlib.util
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(
    "~/arc3/lord_runtime_full/usr/local/lib/python3.12/dist-packages/"
)  # its anchors are stock lines
APPLY = sys.argv[1]
spec = importlib.util.spec_from_file_location("arcagi_rtp", os.path.join(HERE, "arcagi_reply_token_pin_patch.py"))
rtp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rtp)

OUT = "vllm/v1/engine/output_processor.py"
THEIR_IMPORT = "from vllm import _arc_reply_pins  " + rtp.MARK
OUR_IMPORT = "from vllm.v1.engine.output_processor import _arc_reply_pins  # arcagi3 runtime_patches reply-token-pin"
STORE_OLD = "from vllm.v1.outputs import SamplingMaskLists\n"
STORE_NEW = (
    STORE_OLD
    + "\n# arcagi3 runtime_patches reply-token-pin: arcagi's vllm/_arc_reply_pins.py (the reply-token pin store), built\n"
    "# from its source here (the patches edit existing files only)\n"
    "_ARC_REPLY_PINS_SRC = " + repr(rtp.STORE) + "\n\n\n"
    "def _arc_make_reply_pins():\n"
    "    import types\n\n"
    "    mod = types.ModuleType(\"vllm._arc_reply_pins\")\n"
    "    exec(compile(_ARC_REPLY_PINS_SRC, \"vllm/_arc_reply_pins.py\", \"exec\"), mod.__dict__)\n"
    "    return mod\n\n\n"
    "_arc_reply_pins = _arc_make_reply_pins()\n"
)
FILES = {}
for path, edits in rtp.FILES.items():
    out = []
    for old, new in edits:
        assert new.count(THEIR_IMPORT) == 1, (path, "import")
        out.append((old, new.replace(THEIR_IMPORT, OUR_IMPORT)))
    FILES[path] = out
FILES[OUT] = [(STORE_OLD, STORE_NEW)] + FILES[OUT]
# ours: the store's counters in the log every 100 finished replies (ARC3PIN: same / kept / spliced / errors)
RECORD = "                        _arc_reply_pins.record(self.tokenizer, req_state.detokenizer.output_token_ids)\n"
LOG = RECORD + (
    "                        _arc_reply_pins._arc3_n = getattr(_arc_reply_pins, \"_arc3_n\", 0) + 1\n"
    "                        if _arc_reply_pins._arc3_n % 100 == 0:\n"
    "                            from vllm.logger import init_logger\n\n"
    "                            init_logger(\"vllm.arc3pin\").info(\"ARC3PIN %s\", dict(_arc_reply_pins._stats))\n"
)
assert sum(RECORD in new for _, new in FILES[OUT]) == 1, "record line"
FILES[OUT] = [(old, new.replace(RECORD, LOG)) for old, new in FILES[OUT]]

files = []
for path, edits in FILES.items():
    text = open(os.path.join(SITE, path)).read()
    for old, new in edits:
        if text.count(old) != 1:
            sys.exit(f"{path}: anchor x{text.count(old)}: {old[:90]!r}")
        text = text.replace(old, new)
        if text.count(new) != 1:
            sys.exit(f"{path}: new text not unique after the edit: {new[:90]!r}")
    compile(text, path, "exec")
    files.append({"file": path, "edits": list(edits)})
print("all anchors unique, patched files compile")
entry = {
    "id": "reply-token-pin",
    "default": False,
    "why": (
        "arcagi's reply_token_pin_patch (ARC_REPLY_PIN=1, default 0): replies the tokenizer would split differently "
        "keep the model's generated ids, spliced back into later prompts' assistant spans after tokenization (same "
        "text), so a re-tokenized last reply still resumes at the reply end instead of the prompt-tail fallback. "
        "One API server process (the store is in its memory)."
    ),
    "files": files,
}
s = open(APPLY).read()
old_entry = re.compile(r"(?m)^    \{'id': 'reply-token-pin'.*\},\n")
if old_entry.search(s):
    s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
else:
    marker = "\n]\n\n\ndef patch_files("
    assert s.count(marker) == 1, "apply.py marker"
    s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"reply-token-pin written to {APPLY}")
