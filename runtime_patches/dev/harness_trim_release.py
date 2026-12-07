"""harness_trim_release.py WT: on top of harness_session_edit.py - a context trim releases the game's session at once
(in the background): the old context is dead (only the system prompt survives a trim, and the server's junction-pin
holds it), and the post-trim call may wait at the gate (a trim is where a game hands its slot over)."""
import sys

loop = sys.argv[1] + "/src/arcagi3/agent/loop.py"
text = open(loop).read()
old = (
    "        if out is not ms:\n"
    "            just_trimmed = True\n"
    "            log(type=\"trim\", messages_before=len(ms), messages_after=len(out))\n"
)
new = old + (
    "            if arc_session:  # the old context is dead (only the system prompt survives): release its KV now\n"
    "                threading.Thread(target=llm.release, args=(arc_session,), daemon=True).start()\n"
)
assert text.count(old) == 1 and text.count("\nimport time\n") == 1 and "arc_session = (" in text
text = text.replace(old, new).replace("\nimport time\n", "\nimport threading\nimport time\n", 1)
open(loop, "w").write(text)
print("trim release added")
