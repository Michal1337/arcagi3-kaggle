"""harness_session_edit.py WT: with ARC_SESSION_XARGS=1, tag the arcagi3 harness's model calls with their game for the
server's session-aware KV retention (runtime patch session-retention): every call of a game sends vllm_xargs
{"arc_session": <game key>}, the first call after a context trim adds "arc_trim": 1, and a game that ends sends a
one-token release call ("arc_release": 1). Servers without the patch ignore vllm_xargs."""
import sys

wt = sys.argv[1]
llm = wt + "/src/arcagi3/agent/llm.py"
loop = wt + "/src/arcagi3/agent/loop.py"
edits = {
    llm: [
        ("        tool_choice: str = \"auto\",\n        max_tokens: int | None = None,\n    ) -> Reply:\n",
         "        tool_choice: str = \"auto\",\n        max_tokens: int | None = None,\n"
         "        xargs: dict | None = None,\n    ) -> Reply:\n"),
        ("        if tools:\n            body[\"tools\"] = tools\n            body[\"tool_choice\"] = tool_choice\n",
         "        if tools:\n            body[\"tools\"] = tools\n            body[\"tool_choice\"] = tool_choice\n"
         "        if xargs:  # (vllm_xargs: the server's session-aware KV retention, ignored elsewhere)\n"
         "            body[\"vllm_xargs\"] = xargs\n"),
        ("    def chat(\n",
         "    def release(self, session: str) -> None:\n"
         "        \"\"\"Tell the server a game is over: its cached context may go first (session-aware KV retention).\n"
         "        One token; failures are ignored.\"\"\"\n"
         "        try:\n"
         "            requests.post(\n"
         "                f\"{self.base_url}/v1/chat/completions\",\n"
         "                json={\"model\": self.model, \"messages\": [{\"role\": \"user\", \"content\": \".\"}],\n"
         "                      \"max_tokens\": 1, \"vllm_xargs\": {\"arc_session\": session, \"arc_release\": 1}},\n"
         "                headers={\"Authorization\": f\"Bearer {self.api_key}\"},\n"
         "                timeout=30,\n"
         "            )\n"
         "        except Exception:  # noqa: BLE001\n"
         "            pass\n\n"
         "    def chat(\n"),
    ],
    loop: [
        ("    just_trimmed = False  # no model turn since the last trim\n",
         "    just_trimmed = False  # no model turn since the last trim\n"
         "    # ARC_SESSION_XARGS=1: this game's key for the server's session-aware KV retention (vllm_xargs arc_session)\n"
         "    arc_session = (\n"
         "        f\"{session.game_id}-{uuid.uuid4().hex[:8]}\" if os.environ.get(\"ARC_SESSION_XARGS\") == \"1\" else None\n"
         "    )\n"),
        ("                reply = llm.chat(messages, session.tools, deadline=deadline())\n",
         "                reply = llm.chat(\n"
         "                    messages, session.tools, deadline=deadline(),\n"
         "                    xargs=arc_session and {\"arc_session\": arc_session, **({\"arc_trim\": 1} if just_trimmed else {})},\n"
         "                )\n"),
        ("    finally:\n        if gate:\n            gate.done(ticket)\n",
         "    finally:\n        if gate:\n            gate.done(ticket)\n"
         "        if arc_session:\n            llm.release(arc_session)\n"),
    ],
}
for path, pairs in edits.items():
    text = open(path).read()
    for old, new in pairs:
        assert text.count(old) == 1, (path, old[:70], text.count(old))
        text = text.replace(old, new)
    if path == loop:
        assert text.count("\nimport json\n") == 1, "json import"
        text = text.replace("\nimport json\n", "\nimport json\nimport os\nimport uuid\n", 1)
    open(path, "w").write(text)
print("harness tagged")
