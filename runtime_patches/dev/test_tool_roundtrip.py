"""test_tool_roundtrip.py: the tool-call-roundtrip patch with the served parser (qwen3_coder), chat template and
tokenizer (CPU). The model's tool calls go through the parser (the client gets typed arguments), come back in the
history and are rendered: the prompt must carry the model's own text of each call - an array written compactly, a
boolean True, a malformed call (no '>' after the function name) - while the client-facing arguments stay typed; an
unknown call id renders from its arguments as before; without the patch the same history shows the re-serialized
text (the control).
Run: RT=... GPU= rt_env_job.sh python3 test_tool_roundtrip.py"""
import copy
import json
import os
import sys

from transformers import AutoTokenizer

from vllm.entrypoints import chat_utils
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser

MODEL = os.path.expanduser("~/arc3/models/hf-mixed-mtp-nvfp4")
FAILS = []


def check(cond, what):
    print(("  ok   " if cond else "  FAIL ") + what)
    if not cond:
        FAILS.append(what)


def fn(name, props):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": props}}}


TOOLS = [
    fn("act", {"actions": {"type": "array", "items": {"type": "string"}}}),
    fn("notes", {"add": {"type": "string"}, "append": {"type": "boolean"}}),
    fn("write_file", {"file_path": {"type": "string"}, "content": {"type": "string"}}),
    fn("look", {"r0": {"type": "integer"}, "c0": {"type": "integer"}}),
]
CALLS = [
    '<tool_call>\n<function=act>\n<parameter=actions>\n["ACTION1","ACTION1","ACTION3"]\n</parameter>\n</function>\n'
    '</tool_call>',
    '<tool_call>\n<function=notes>\n<parameter=append>\nTrue\n</parameter>\n<parameter=add>\nL1: up moves 3\n'
    '</parameter>\n</function>\n</tool_call>',
    '<tool_call>\n<function=write_file\n<parameter=content>\nimport heapq\nL=[(17,23),(20,23)]\n</parameter>\n'
    '<parameter=file_path>\nsolver2.py\n</parameter>\n</function>\n</tool_call>',
    '<tool_call>\n<function=look>\n<parameter=r0>\n0\n</parameter>\n<parameter=c0>\n3\n</parameter>\n</function>\n'
    '</tool_call>',
]


def render(messages, template):
    tok = AutoTokenizer.from_pretrained(MODEL)
    msgs = copy.deepcopy(messages)
    chat_utils._postprocess_messages(msgs)
    return tok.apply_chat_template(msgs, chat_template=template, tools=TOOLS, tokenize=False,
                                   add_generation_prompt=True), msgs


def main() -> int:
    tok = AutoTokenizer.from_pretrained(MODEL)
    request = ChatCompletionRequest(model="qwen38", messages=[{"role": "user", "content": "hi"}], tools=TOOLS)
    template_path = os.path.join(MODEL, "chat_template.jinja")
    patched = chat_utils.load_chat_template(template_path)
    stock = open(template_path).read()
    check(patched != stock and "arc3_raw_body" in patched, "the loaded template has the raw-body branch")

    messages = [{"role": "system", "content": "You play a game."}, {"role": "user", "content": "Frame 1"}]
    returned = []
    for i, call in enumerate(CALLS):
        parser = Qwen3EngineToolParser(tok, request.tools)
        info = parser.extract_tool_calls("Next.\n\n" + call, request)
        check(info.tools_called and len(info.tool_calls) == 1, f"call {i}: parsed")
        tc = info.tool_calls[0]
        returned.append((tc.function.name, tc.function.arguments))
        messages.append({"role": "assistant", "content": info.content or "",
                         "tool_calls": [{"id": tc.id, "type": "function",
                                         "function": {"name": tc.function.name, "arguments": tc.function.arguments}}]})
        messages.append({"role": "tool", "tool_call_id": tc.id, "content": "ok"})
    print("  returned to the client:", returned)
    check(json.loads(returned[0][1]) == {"actions": ["ACTION1", "ACTION1", "ACTION3"]}, "act: typed list returned")
    check(json.loads(returned[1][1]).get("append") is True, "notes: typed boolean returned")
    check(json.loads(returned[3][1]) == {"r0": 0, "c0": 3}, "look: typed integers returned")

    text, msgs = render(messages, patched)
    for i, call in enumerate(CALLS):
        check(call in text, f"call {i}: the prompt carries the model's own text of the call")
    check(sum("arc3_raw_body" in tc["function"] for m in msgs for tc in m.get("tool_calls") or []) == len(CALLS),
          "every returned call found its kept body")

    # control: the stock template (no raw-body branch) re-renders the parsed values
    text_stock, _ = render(messages, stock)
    check('["ACTION1", "ACTION1", "ACTION3"]' in text_stock and CALLS[0] not in text_stock,
          "control: the stock template re-serializes the array")
    check(CALLS[2] not in text_stock, "control: the stock template loses the malformed call's content")

    # an unknown id (a client that rewrote the call): rendered from its arguments as before
    other = copy.deepcopy(messages)
    other[2]["tool_calls"][0]["id"] = "call_unknown"
    text_other, _ = render(other, patched)
    check('["ACTION1", "ACTION1", "ACTION3"]' in text_other, "unknown id: rendered from the arguments")
    # changed arguments under the same id: rendered from the arguments
    other = copy.deepcopy(messages)
    other[2]["tool_calls"][0]["function"]["arguments"] = json.dumps({"actions": ["ACTION2"]})
    text_other, _ = render(other, patched)
    check('["ACTION2"]' in text_other and CALLS[0] not in text_other, "changed arguments: rendered from them")
    print("ALL PASS" if not FAILS else f"FAILED {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
