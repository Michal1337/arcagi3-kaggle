"""gen_tool_roundtrip_patch.py APPLY_PY [SITE]: the tool-call-roundtrip runtime patch.

A tool call the model wrote does not come back the same in the next prompt:
- the Qwen3 tool parser converts each parameter to its schema type and re-serializes the arguments: an array the model
  wrote as ["ACTION1","ACTION1"] comes back as ["ACTION1", "ACTION1"], a boolean True as true;
- a malformed call loses text: '<function=write_file' without its '>' made the name 'write_file\\n<parameter=content'
  and dropped the code the model wrote as the content.
The client sends the parsed call back in its history and the chat template renders it from the parsed values, so the
prompt differs from the generated tokens inside the reply: the prefix cache stops there and, once the prompt-tail
fallback is evicted, the next turn re-prefills its whole context (2026-10-29: 5 of 259 re-tokenized replies in 11
server logs; the other 254 are the same text split differently, reply-token-pin's case).

With the patch the API server keeps the model's own body of each tool call it returned (the text between
'<function=NAME>\\n' and '</function>'), by the call's id, and a history message carrying that call (same id, name and
arguments) renders the body verbatim (the chat template's tool-call branch, rewritten at load). The client still gets
the typed arguments. Non-streaming responses (the harness's); one API server process (the store is in its memory)."""
import os
import re
import sys

SITE = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(
    "~/arc3/lord_runtime_full/usr/local/lib/python3.12/dist-packages/"
)  # its anchors are stock lines
APPLY = sys.argv[1]

CU = "vllm/entrypoints/chat_utils.py"
PE = "vllm/parser/engine/parser_engine.py"

STORE = '''# arcagi3 runtime_patches tool-call-roundtrip: tool call id -> (name, arguments JSON returned to the client, the
# model's own body of that call). The tool parser returns typed, re-serialized arguments (an array the model wrote
# ["A","B"] comes back as ["A", "B"]; a malformed call loses the text it could not place); rendered from them, the next
# prompt would differ from the generated tokens inside the reply and the prefix cache would stop there.
_ARC3_RAW_TOOL_BODIES: dict[str, tuple[str, str, str]] = {}
_ARC3_RAW_TOOL_CAP = 100_000
_ARC3_TOOL_ARGS_OPEN = "{%- if tool_call.arguments is defined and tool_call.arguments != '' %}"


def arc3_record_raw_tool_call(call_id, name: str, arguments: str, raw_name: str, raw_body: str) -> None:
    """Keep the model's body of a returned tool call. The template renders '<function=' + name + '>\\\\n' + body +
    '</function>': kept only when the model's name text and the newline after it render the same."""
    if not call_id or raw_name != name or not raw_body.startswith("\\n"):
        return
    _ARC3_RAW_TOOL_BODIES.pop(call_id, None)
    _ARC3_RAW_TOOL_BODIES[call_id] = (name, arguments, raw_body[1:])
    while len(_ARC3_RAW_TOOL_BODIES) > _ARC3_RAW_TOOL_CAP:
        del _ARC3_RAW_TOOL_BODIES[next(iter(_ARC3_RAW_TOOL_BODIES))]


def _arc3_raw_tool_template(template: str | None) -> str | None:
    """A Qwen3 chat template whose tool calls render the model's own body when the history message carries it."""
    if template is None or template.count(_ARC3_TOOL_ARGS_OPEN) != 1:
        return template
    return template.replace(
        _ARC3_TOOL_ARGS_OPEN,
        "{%- if tool_call.arc3_raw_body is defined %}{{- tool_call.arc3_raw_body }}"
        "{%- elif tool_call.arguments is defined and tool_call.arguments != '' %}",
    )


'''

FILES = {
    CU: [
        ("def load_chat_template(\n", STORE + "def load_chat_template(\n"),
        (
            "    return _cached_load_chat_template(chat_template, is_literal=is_literal)\n",
            "    # (arcagi3 runtime_patches tool-call-roundtrip: the tool-call branch renders a kept body verbatim)\n"
            "    return _arc3_raw_tool_template(_cached_load_chat_template(chat_template, is_literal=is_literal))\n",
        ),
        (
            "                # if arguments is None or empty string, set to {}\n",
            "                # arcagi3 runtime_patches tool-call-roundtrip: the model's own body of this call, when kept\n"
            "                raw = _ARC3_RAW_TOOL_BODIES.get(item.get(\"id\") or \"\")\n"
            "                if (\n"
            "                    raw is not None\n"
            "                    and raw[0] == function.get(\"name\")\n"
            "                    and raw[1] == function.get(\"arguments\")\n"
            "                ):\n"
            "                    function[\"arc3_raw_body\"] = raw[2]\n"
            "                # if arguments is None or empty string, set to {}\n",
        ),
    ],
    PE: [
        (
            "                self._ensure_tool_id(slot, name)\n"
            "                args_json = self._fix_arg_types(args_json, name)\n",
            "                self._ensure_tool_id(slot, name)\n"
            "                args_json = self._fix_arg_types(args_json, name)\n"
            "                # arcagi3 runtime_patches tool-call-roundtrip: keep the model's own body of this call\n"
            "                from vllm.entrypoints.chat_utils import arc3_record_raw_tool_call\n\n"
            "                arc3_record_raw_tool_call(slot.id, name, args_json, slot.name, raw_body)\n",
        ),
    ],
}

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
    "id": "tool-call-roundtrip",
    "default": False,
    "why": (
        "A tool call renders in later prompts exactly as the model wrote it: the API server keeps each returned "
        "call's own body (by call id) and the chat template's tool-call branch prints it verbatim, instead of "
        "re-rendering the parser's typed, re-serialized arguments (['A','B'] -> ['A', 'B'], True -> true, a "
        "malformed call's lost text), which broke the prefix-cache match inside the reply. The client still gets "
        "typed arguments. Non-streaming responses; one API server process."
    ),
    "files": files,
}
s = open(APPLY).read()
old_entry = re.compile(r"(?m)^    \{'id': 'tool-call-roundtrip'.*\},\n")
if old_entry.search(s):
    s = old_entry.sub(lambda _: "    " + repr(entry) + ",\n", s, count=1)
else:
    marker = "\n]\n\n\ndef patch_files("
    assert s.count(marker) == 1, "apply.py marker"
    s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"tool-call-roundtrip written to {APPLY}")
