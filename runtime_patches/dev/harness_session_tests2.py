"""harness_session_tests2.py WT: test_switches' stand-in LLMs take the session tags and releases."""
import sys

path = sys.argv[1] + "/tests/test_switches.py"
text = open(path).read()
edits = [
    (
        "    calls = 0\n\n"
        "    def chat(self, messages, tools, deadline=None, tool_choice=\"auto\", max_tokens=None):\n"
        "        self.calls += 1\n",
        "    calls = 0\n\n"
        "    def release(self, session):\n"
        "        pass\n\n"
        "    def chat(self, messages, tools, deadline=None, tool_choice=\"auto\", max_tokens=None, xargs=None):\n"
        "        self.calls += 1\n",
    ),
    (
        "        def chat(self, messages, tools, deadline=None, tool_choice=\"auto\", max_tokens=None):\n"
        "            if tool_choice == \"none\":\n",
        "        def chat(self, messages, tools, deadline=None, tool_choice=\"auto\", max_tokens=None, xargs=None):\n"
        "            if tool_choice == \"none\":\n",
    ),
]
for old, new in edits:
    assert text.count(old) == 1, old[:80]
    text = text.replace(old, new)
open(path, "w").write(text)
print("switch fakes updated")
