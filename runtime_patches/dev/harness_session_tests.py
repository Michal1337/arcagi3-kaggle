"""harness_session_tests.py WT: ScriptedLLM takes the session tags (xargs) and records releases; tests of the tagging
(default on, ARC_SESSION_XARGS=0 off), the release at a trim and at the end."""
import sys

path = sys.argv[1] + "/tests/test_agent.py"
text = open(path).read()
edits = [
    (
        "        self.calls = []  # (messages, tools) as each call saw them\n\n"
        "    def chat(self, messages, tools, deadline=None, tool_choice=\"auto\", max_tokens=None):\n"
        "        self.transcript = messages\n"
        "        self.calls.append((list(messages), tools))\n",
        "        self.calls = []  # (messages, tools) as each call saw them\n"
        "        self.xargs = []  # each call's session tags (vllm_xargs)\n"
        "        self.released = []  # sessions released (a trim, the game's end)\n\n"
        "    def release(self, session):\n"
        "        self.released.append(session)\n\n"
        "    def chat(self, messages, tools, deadline=None, tool_choice=\"auto\", max_tokens=None, xargs=None):\n"
        "        self.transcript = messages\n"
        "        self.calls.append((list(messages), tools))\n"
        "        self.xargs.append(xargs)\n",
    ),
    (
        "@needs_data\ndef test_a_level_up_step_keeps_the_completed_levels_last_board():\n",
        "class SizedLLM(ScriptedLLM):\n"
        "    \"\"\"ScriptedLLM whose usage counts the prompt like the harness estimate (scale 1: trims happen).\"\"\"\n\n"
        "    def chat(self, messages, tools, **kw):\n"
        "        reply = super().chat(messages, tools, **kw)\n"
        "        reply.usage[\"prompt_tokens\"] = int(sum(est_tokens(m) for m in messages))\n"
        "        return reply\n\n\n"
        "def _wait_released(llm, n, timeout=5.0):\n"
        "    import time\n\n"
        "    end = time.time() + timeout\n"
        "    while len(llm.released) < n and time.time() < end:  # (a trim releases in the background)\n"
        "        time.sleep(0.01)\n\n\n"
        "def test_model_calls_carry_the_games_session_and_its_end_releases_it():\n"
        "    session = Session(make_arcade().make(\"ls20\"), \"ls20\")\n"
        "    llm = ScriptedLLM([(\"act\", {\"actions\": [\"ACTION1\"]})] * 3)\n"
        "    play(session, llm, Budget(max_llm_calls=3))\n"
        "    keys = {x[\"arc_session\"] for x in llm.xargs if x}\n"
        "    assert len(llm.xargs) == 3 and all(llm.xargs) and len(keys) == 1\n"
        "    key = keys.pop()\n"
        "    assert key.startswith(\"ls20-\") and not any(\"arc_trim\" in x for x in llm.xargs)\n"
        "    assert llm.released == [key]\n"
        "    other = ScriptedLLM([])\n"
        "    play(Session(make_arcade().make(\"ls20\"), \"ls20\"), other, Budget(max_llm_calls=1))\n"
        "    assert other.xargs[0][\"arc_session\"] != key  # one key per game played\n\n\n"
        "def test_session_tags_off(monkeypatch):\n"
        "    monkeypatch.setenv(\"ARC_SESSION_XARGS\", \"0\")\n"
        "    llm = ScriptedLLM([(\"act\", {\"actions\": [\"ACTION1\"]})] * 2)\n"
        "    play(Session(make_arcade().make(\"ls20\"), \"ls20\"), llm, Budget(max_llm_calls=2))\n"
        "    assert llm.xargs == [None, None] and llm.released == []\n\n\n"
        "def test_a_trim_releases_the_session_and_the_next_call_says_so():\n"
        "    probe = SizedLLM([(\"act\", {\"actions\": [\"ACTION1\"]})] * 6)\n"
        "    play(Session(make_arcade().make(\"ls20\"), \"ls20\"), probe, Budget(max_llm_calls=6))\n"
        "    sizes = [sum(est_tokens(m) for m in ms) for ms, _ in probe.calls]\n"
        "    assert sizes[4] > sizes[1]\n"
        "    llm = SizedLLM([(\"act\", {\"actions\": [\"ACTION1\"]})] * 6)\n"
        "    budget = Budget(max_llm_calls=6, context_tokens=int((sizes[1] + sizes[4]) / 2))\n"
        "    play(Session(make_arcade().make(\"ls20\"), \"ls20\"), llm, budget)\n"
        "    key = llm.xargs[0][\"arc_session\"]\n"
        "    trimmed = [i for i, x in enumerate(llm.xargs) if x.get(\"arc_trim\")]\n"
        "    assert trimmed and trimmed[0] >= 2, llm.xargs  # (the first calls fit)\n"
        "    assert all(x[\"arc_session\"] == key for x in llm.xargs)  # the same game after the trim\n"
        "    _wait_released(llm, len(trimmed) + 1)\n"
        "    assert llm.released == [key] * (len(trimmed) + 1)  # each trim, then the end\n\n\n"
        "@needs_data\ndef test_a_level_up_step_keeps_the_completed_levels_last_board():\n",
    ),
]
for old, new in edits:
    assert text.count(old) == 1, old[:80]
    text = text.replace(old, new)
open(path, "w").write(text)
print("tests added")
