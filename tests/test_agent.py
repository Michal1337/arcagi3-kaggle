import json
import re
import shutil

import pytest

from arcagi3 import ENV_DIR, make_arcade
from arcagi3.agent import Budget, Reply, Session, parse_action, play
from arcagi3.agent.loop import OLD_NOTES_GONE, est_tokens, trim
from arcagi3.model import Action
from arcagi3.model.core import Event

needs_data = pytest.mark.skipif(not ENV_DIR.exists(), reason="competition data not downloaded")

# a shortest solution of ls20 level 1 (found once with a BFS over a hand-written model of the game)
LS20_LEVEL1 = ["ACTION1"] * 4 + ["ACTION3", "ACTION3", "ACTION2", "ACTION3", "ACTION1"]
LS20_LEVEL1 += ["ACTION4"] * 3 + ["ACTION1"] * 3


class ScriptedLLM:
    """Stands in for the model server: replays a fixed list of tool calls."""

    def __init__(self, script):
        self.script = list(script)
        self.transcript = []
        self.calls = []  # (messages, tools) as each call saw them
        self.xargs = []  # each call's session tags (vllm_xargs)
        self.released = []  # sessions released (a trim, the game's end)

    def release(self, session):
        self.released.append(session)

    def chat(self, messages, tools, deadline=None, tool_choice="auto", max_tokens=None, xargs=None):
        self.transcript = messages
        self.calls.append((list(messages), tools))
        self.xargs.append(xargs)
        if tool_choice == "none":  # a summary request (harness memory): plain text
            self.summaries = getattr(self, "summaries", 0) + 1
            text = f"SUMMARY {self.summaries}"
            return Reply(text, "", [], "stop", {"prompt_tokens": 10, "completion_tokens": 5})
        name, args = self.script.pop(0) if self.script else ("read_file", {"file_path": "notes.md"})
        call = {
            "id": f"c{len(self.script)}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        return Reply("", "", [call], "tool_calls", {"prompt_tokens": 10, "completion_tokens": 5})


def test_parse_action_variants():
    assert parse_action("ACTION3") == Action(3)
    assert parse_action("action6 12 30") == Action(6, 12, 30)
    assert parse_action("ACTION6@(5,7)") == Action(6, 5, 7)
    assert parse_action("CLICK 1, 2") == Action(6, 1, 2)
    assert parse_action("RESET").id == 0
    with pytest.raises(ValueError):
        parse_action("ACTION6")
    with pytest.raises(ValueError):
        parse_action("jump")


@needs_data
def test_objects_are_listed_by_name_and_their_moves_reported(tmp_path):
    on = Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path)
    intro = on.intro()
    assert "objects (name, top-left pixel (row,col), size in pixels): " in intro
    assert "blue/orange square G (45,34) 5x5" in intro  # (the player)
    out = on.call("act", {"actions": ["ACTION3", "ACTION3"]})
    assert "objects: blue/orange square G moved by (+0,-5) to (45,29)" in out
    assert "objects: blue/orange square G moved by (+0,-5) to (45,24)" in out
    out = on.call("act", {"actions": ["RESET", "ACTION3"]})  # (back to the level's start scene)
    assert "objects: blue/orange square G moved by (+0,-5) to (45,29)" in out, out
    assert "blue/orange square G (45,29) 5x5" in on.call("look", {})
    act = next(t for t in on.tools if t["function"]["name"] == "act")
    assert '"objects:" line' in act["function"]["description"]


@needs_data
def test_scripted_agent_completes_ls20_level_1():
    session = Session(make_arcade().make("ls20"), "ls20")
    llm = ScriptedLLM([("act", {"actions": LS20_LEVEL1})])
    result = play(session, llm, Budget(max_llm_calls=1))
    tool_results = [_text(m) for m in llm.transcript if m["role"] == "tool"]
    assert "LEVEL UP" in tool_results[0]
    assert result.levels == 1 and result.actions == 15
    assert result.llm_calls == 1


class SizedLLM(ScriptedLLM):
    """ScriptedLLM whose usage counts the prompt like the harness estimate (scale 1: trims happen)."""

    def chat(self, messages, tools, **kw):
        reply = super().chat(messages, tools, **kw)
        reply.usage["prompt_tokens"] = int(sum(est_tokens(m) for m in messages))
        return reply


def _wait_released(llm, n, timeout=5.0):
    import time

    end = time.time() + timeout
    while len(llm.released) < n and time.time() < end:  # (a trim releases in the background)
        time.sleep(0.01)


@needs_data
def test_model_calls_carry_the_games_session_and_its_end_releases_it():
    llm = ScriptedLLM([("act", {"actions": ["ACTION1"]})] * 3)
    play(Session(make_arcade().make("ls20"), "ls20"), llm, Budget(max_llm_calls=3))
    keys = {x["arc_session"] for x in llm.xargs if x}
    assert len(llm.xargs) >= 3 and all(llm.xargs) and len(keys) == 1
    key = keys.pop()
    assert key.startswith("ls20-") and not any("arc_trim" in x for x in llm.xargs)
    assert llm.released == [key]
    other = ScriptedLLM([])
    play(Session(make_arcade().make("ls20"), "ls20"), other, Budget(max_llm_calls=1))
    assert other.xargs[0]["arc_session"] != key  # one key per game played


@needs_data
def test_session_tags_off(monkeypatch):
    monkeypatch.setenv("ARC_SESSION_XARGS", "0")
    llm = ScriptedLLM([("act", {"actions": ["ACTION1"]})] * 2)
    play(Session(make_arcade().make("ls20"), "ls20"), llm, Budget(max_llm_calls=2))
    assert llm.xargs and not any(llm.xargs) and llm.released == []


@needs_data
def test_a_trim_releases_the_session_and_the_next_call_says_so():
    probe = SizedLLM([("act", {"actions": ["ACTION1"]})] * 6)
    play(Session(make_arcade().make("ls20"), "ls20"), probe, Budget(max_llm_calls=6))
    sizes = [sum(est_tokens(m) for m in ms) for ms, _ in probe.calls]
    assert sizes[4] > sizes[1]
    llm = SizedLLM([("act", {"actions": ["ACTION1"]})] * 6)
    budget = Budget(max_llm_calls=6, context_tokens=int((sizes[1] + sizes[4]) / 2))
    play(Session(make_arcade().make("ls20"), "ls20"), llm, budget)
    key = llm.xargs[0]["arc_session"]
    assert all(x["arc_session"] == key for x in llm.xargs)  # the same game after a trim
    # each trim: the calls up to the next model turn say so (a run of arc_trim calls)
    starts = [i for i, x in enumerate(llm.xargs) if x.get("arc_trim") and not llm.xargs[i - 1].get("arc_trim")]
    assert starts and starts[0] >= 2, llm.xargs  # (the first calls fit)
    _wait_released(llm, len(starts) + 1)
    assert llm.released.count(key) == len(llm.released) and len(llm.released) >= len(starts) + 1
    assert llm.released[-1] == key  # the game's end


@needs_data
def test_a_level_up_step_keeps_the_completed_levels_last_board():
    from arcagi3.model.history import Recorder

    rec = Recorder(make_arcade().make("ls20"))
    for a in LS20_LEVEL1:
        st = rec.step(parse_action(a))
    assert st.event == Event.LEVEL_UP and st.solved is not None
    assert (st.solved != st.grid).sum() > 500  # the old level's board, not the new level's
    assert (st.solved != rec.history.steps[-2].grid).sum() < 100  # = the last board + the move


@needs_data
def test_frame_images_come_in_the_tool_result(tmp_path):
    session = Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path)
    llm = ScriptedLLM([("act", {"actions": ["ACTION1"]}), ("look", {})])
    play(session, llm, Budget(max_llm_calls=2))
    ms = llm.calls[1][0]
    assert ms[-1]["role"] == "tool" and ms[-1]["tool_call_id"]
    assert ms[-1]["content"][0]["text"].startswith("Level 1 of 7")
    assert [p["type"] for p in ms[-1]["content"][1:]] == ["image_url"]
    assert not any("Frame image(s)" in str(m.get("content")) for m in ms)


@needs_data
def test_reset_of_an_untouched_level_is_not_played():
    # (offline the engine would restart the whole game: competition mode only resets the level)
    session = Session(make_arcade().make("ls20"), "ls20")
    out = session.call("act", {"actions": ["RESET"]})
    assert "RESET: the level is at its start already; not played" in out
    assert session.n_actions == 0
    out = session.call("act", {"actions": ["ACTION1", "RESET", "RESET", "ACTION1"]})
    assert out.count("not played") == 1  # the 2nd RESET only; the batch goes on
    assert session.n_actions == 3
    assert session.level == 0


@needs_data
@pytest.mark.slow
def test_python_and_look_see_only_the_current_level():
    session = Session(make_arcade().make("ls20"), "ls20")
    out = session.call("act", {"actions": ["ACTION1"]})
    assert out.startswith("Level 1 of 7:\n#1 ACTION1")  # the level on every act result
    assert (
        session.call("python", {"code": "print(len(frames), actions)"}).strip()
        == "2 ['START', 'ACTION1']"
    )
    out = session.call("act", {"actions": LS20_LEVEL1[1:]})
    assert "*** LEVEL UP *** Level 1 is complete. Note in one line what completed it" in out
    assert "Action numbers restart: this level's first frame (below) is python's frames[0]" in out
    assert "do not spend" not in out
    assert out.endswith("\nYour files:\n- notes.md") and "status" not in out
    level2_start = session.recorder.grid.copy()
    code = "print(len(frames), actions, bool((frames[0] == grid).all()))"
    assert session.call("python", {"code": code}).strip() == "1 ['START'] True"
    assert session.call("look", {"r0": 0, "c0": 0, "step": 0}).startswith("this level's first")
    assert session.call("look", {"step": 1}).startswith("error: step must be 0..0")
    out = session.call("act", {"actions": ["ACTION1"]})
    assert out.startswith("Level 2 of 7:\n#1")  # numbered per level again, as the level-up says
    # action #k <-> frames[k] on the new level too: frames[0] = the level's first frame (the frame
    # after the completing action), frames[1] = after its action #1
    code = "print(len(frames), actions, bool((frames[1] == grid).all()))"
    assert session.call("python", {"code": code}).strip() == "2 ['START', 'ACTION1'] True"
    import numpy as np

    np.save(session.workspace / "start.npy", level2_start)
    code = "print(bool((frames[0] == np.load('start.npy')).all()))"
    assert session.call("python", {"code": code}).strip() == "True"


@needs_data
def test_file_tools_work_in_the_workspace_only(tmp_path):
    session = Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path / "ws")
    assert session.notes_text.startswith("# Notes") and "## Goal" in session.notes_text
    code = "def solve(g):\n    return 1\n"
    out = session.call("write_file", {"file_path": "solver.py", "content": code})
    assert out == "wrote solver.py (2 lines)"
    out = session.call("read_file", {"file_path": "solver.py"})
    assert out.splitlines()[0] == "   1  def solve(g):"
    # a part of a file: offset / limit, or r0 / r1 as models also ask (strings as they send them)
    out = session.call("read_file", {"file_path": "solver.py", "offset": "2", "limit": "5"})
    assert out == "   2      return 1\n(lines 2-2 of 2)"
    out = session.call("read_file", {"file_path": "solver.py", "r0": 1, "r1": 1, "c0": 3})
    assert out.startswith("(ignored argument(s) 'c0')\n   1  def solve(g):\n(lines 1-1 of 2)")
    assert "no lines there" in session.call("read_file", {"file_path": "solver.py", "offset": 9})
    edit = {"file_path": "solver.py", "old_string": "return 1", "new_string": "return 2"}
    assert session.call("edit_file", edit) == "edited solver.py (2 lines)"
    edit = {"file_path": "solver.py", "old_string": "nope", "new_string": "x"}
    assert "occurs 0 times" in session.call("edit_file", edit)
    out = session.call(
        "write_file", {"file_path": "notes.md", "content": "- Goal: x", "append": True}
    )
    assert out.startswith("appended to notes.md") and session.notes_text.endswith(
        "## Log\n- Goal: x"
    )
    session.call("write_file", {"file_path": "twice.txt", "content": "a a"})
    edit = {"file_path": "twice.txt", "old_string": "a", "new_string": "b"}
    assert "occurs 2 times" in session.call("edit_file", edit)
    out = session.call("write_file", {"file_path": "bad.py", "content": "def f(:\n"})
    assert "SyntaxError in line 1" in out
    out = session.call("read_file", {"file_path": "/workspace/solver.py"})  # the usual name
    assert out.splitlines()[0] == "   1  def solve(g):"
    out = session.call("read_file", {"file_path": "../x.txt"})
    assert out.startswith("error: ../x.txt: only files in your workspace")
    out = session.call("read_file", {"file_path": "missing.md"})
    assert out.startswith("error: no file missing.md. Your files:")
    # a folder or a bad name is a tool error, not the end of the game (2026-10-31: write_file with
    # an empty path raised IsADirectoryError and ended sp80)
    (tmp_path / "ws" / "sub").mkdir()
    for path in ("", ".", "/workspace/", "sub"):
        out = session.call("write_file", {"file_path": path, "content": "x"})
        assert out.startswith("error: ") and "is a folder" in out
    edit = {"file_path": "sub", "old_string": "a", "new_string": "b"}
    assert session.call("edit_file", edit).startswith("error: no file sub.")
    out = session.call("write_file", {"file_path": "a" * 300 + ".py", "content": "x"})
    assert out.startswith("error: ")  # (the name is too long: an OSError)
    (tmp_path / "ws" / "sub").rmdir()
    assert session.files_text().splitlines() == [
        "Your files:",
        "- bad.py (syntax error)",
        "- notes.md",
        "- solver.py: def solve(g)",
        "- twice.txt",
    ]
    # functions with their arguments (long ones cut) and classes, as Python writes them
    code = "class Board:\n    pass\ndef bfs(start, goal, walls=None, *, maxd=20):\n    pass\n"
    code += "def long(a_first_argument, a_second_argument, a_third_argument):\n    pass\n"
    session.call("write_file", {"file_path": "lib.py", "content": code})
    assert "- lib.py: class Board, def bfs(start, goal, walls=None, *, maxd=20), def long(" in (
        session.files_text()
    )
    assert "def long(a_first_argument, a_second_argument, a_third_...)\n" in session.files_text()


@needs_data
@pytest.mark.slow
def test_python_imports_workspace_files_and_is_confined(tmp_path):
    session = Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path / "ws")

    def py(code):
        return session.call("python", {"code": code}).strip()

    session.call(
        "write_file", {"file_path": "solver.py", "content": "def solve():\n    return 1\n"}
    )
    assert py("from solver import solve; print(solve())") == "1"
    edit = {"file_path": "solver.py", "old_string": "return 1", "new_string": "return 22"}
    session.call("edit_file", edit)
    assert py("from solver import solve; print(solve())") == "22"  # no stale bytecode
    code = "import numpy as np, heapq, collections, itertools, json, math, re\n"
    code += "np.save('a.npy', grid)\nprint(np.load('a.npy').shape, __name__)"
    assert py(code) == "(64, 64) __main__"
    assert "ImportError" in py("import arcengine")
    assert "ImportError" in py("import arcagi3.model")
    # installed packages import (the venv is inside a directory named arcagi3: that refused them),
    # the game engine's files stay unreadable
    assert py("import scipy.ndimage as nd; print(nd.label(grid == grid[0, 0])[1] > 0)") == "True"
    import arcengine

    assert "PermissionError" in py(f"print(open({arcengine.__file__!r}).read()[:9])")
    outside = tmp_path / "secret.txt"
    outside.write_text("x")
    assert "PermissionError" in py(f"print(open({str(outside)!r}).read())")
    assert "PermissionError" in py("import os; print(os.listdir('..'))")
    assert "PermissionError" in py("import os; os.system('echo hi')")
    out = py("from parse import grid_cells")  # a file it never wrote: the error lists its files
    assert (
        "No module named 'parse'" in out
        and "Your files:\n- a.npy (4 KB)\n- notes.md\n- solver.py: def solve()" in out
    )
    out = py("print(frames[7])")  # e.g. a frame number from an earlier level
    assert "this level has frames[0..0]" in out and "earlier levels are not kept" in out
    assert "no animation frames for action #3" in py("print(anims[3])")
    out = session.call("python", {"code": "print(2)", "description": "a note"})
    assert out.strip().endswith("2") and "ignored argument(s) 'description'" in out
    session.call("write_file", {"file_path": "boom.py", "content": "def boom():\n    1 / 0\n"})
    out = py("from boom import boom\nboom()")
    assert "ZeroDivisionError" in out and "boom.py" in out and "1 / 0" in out
    # its files see the python tool's variables and helpers without importing them
    code = "def info():\n    return len(frames), grid.shape, len(objects(grid)) > 0, np.pi > 3\n"
    session.call("write_file", {"file_path": "val.py", "content": code})
    assert py("from val import info; print(info())") == "(1, (64, 64), True, True)"
    out = py("from solver import objects")
    assert "ImportError" in out and "objects is given by the python tool" in out
    # pre-imported like np: in a call and in the model's own files
    code = "print(Counter('aab')['a'], deque([1, 2]).pop(), defaultdict(int)[5], math.isqrt(9),"
    code += " heapq.nsmallest(1, [3, 1]), json.dumps([1]), re.sub('a', 'b', 'aa'),"
    code += " list(itertools.islice(itertools.count(), 2)), len(collections.OrderedDict()),"
    code += " scipy.ndimage.label(grid == grid[0, 0])[1] > 0)"
    assert py(code) == "2 2 0 3 [1] [1] bb [0, 1] 0 True"
    code = "def f():\n    return Counter('ab')['a'] + math.isqrt(4) + len(deque())\n"
    session.call("write_file", {"file_path": "mods.py", "content": code})
    assert py("from mods import f; print(f())") == "3"


@needs_data
@pytest.mark.slow
def test_sandbox_reports_errors_and_timeouts():
    session = Session(make_arcade().make("ls20"), "ls20", timeout=8)
    assert "SyntaxError" in session.call("python", {"code": "def f(:\n"})
    assert "timed out" in session.call("python", {"code": "while True:\n    pass\n"})
    # a timeout keeps what was printed and says where the code was (its call and its files)
    spin = "def spin():\n    n = 0\n    while True:\n        n += 1\n"
    session.call("write_file", {"file_path": "slow.py", "content": spin})
    out = session.call("python", {"code": "print('started')\nfrom slow import spin\nspin()"})
    assert out.startswith("error: timed out after 8s (infinite loop or too slow?); it was running:")
    assert '  File "analysis.py", line 3, in <module>\n    spin()\n  File "slow.py", line ' in out
    assert ", in spin\n" in out and out.endswith("printed before the error:\nstarted\n")
    # a name from the workspace's files used without an import says where it is
    out = session.call("python", {"code": "print(spin)"})
    assert (
        "NameError: name 'spin' is not defined (spin is defined in slow.py: from slow import spin)"
        in out
    )
    out = session.call("python", {"code": "slow.spin"})
    assert "(slow.py is in your workspace: import slow)" in out
    # a process that dies keeps what it printed too (v13: own searches killed, "exit code None")
    out = session.call("python", {"code": "import os\nprint('before', flush=True)\nos._exit(3)"})
    assert out.startswith("error: sandbox process died (exit code 3)")
    assert out.endswith("printed before the error:\nbefore\n")
    out = session.call("python", {"code": "print(len(frames), grid.shape)"})
    assert out.strip() == "1 (64, 64)"
    out = session.call("python", {"code": "print('seen')\nprint(1 / 0)"})
    assert out.startswith("error: ZeroDivisionError") and out.endswith("before the error:\nseen\n")
    code = "print(list(frames.keys()), [k for k, g in frames.items()], len(frames.values()))"
    assert session.call("python", {"code": code}).strip() == "[0] [0] 1"
    session.call("act", {"actions": ["ACTION1"]})
    out = session.call("python", {"code": "for k in sorted(frames):\n    print(k)"})
    assert "ValueError" in out and "frames is a list of grids" in out
    out = session.call("python", {"code": "print(changes(frames[0], frames[1]))"})
    assert out.startswith("52 cells changed in") and "(frame edge)" in out  # ls20: piece + counter
    # describe_change (a second diff helper until 2026-10) is changes(), and both work as models
    # used them: .text(), slicing, attributes; falsy when nothing changed
    code = "d = describe_change(frames[0], frames[1]); c = changes(frames[0], frames[1])\n"
    code += (
        "print(d == c, d.text() == c, d[:6], d.count, bool(changes(grid, grid)), 'objects:' in d)"
    )
    assert session.call("python", {"code": code}).strip() == "True True 52 cel 52 False True"
    out = session.call("python", {"code": "print({v for v in grid if v != 4})"})
    assert "ValueError" in out and "gives its rows, not cells" in out
    # objects() and components() results have the same fields
    code = "o = objects(grid)[0]; c = components(grid)[0]\n"
    code += "print(o.bbox == (o.row, o.col, o.row + o.height - 1, o.col + o.width - 1),"
    code += " c.center == (c.row + c.height // 2, c.col + c.width // 2), c.bbox[0] == c.row)"
    assert session.call("python", {"code": code}).strip() == "True True True"
    # the looking helpers print; the dropped ones are gone (crop_text -> show)
    H = " (each row: its number, then groups of 4 cells, each after its first column):"
    out = session.call(
        "python", {"code": "show(grid, 61, 12, 62, 15)\ntimeline(frames, 0, 61, 12, 62, 15)"}
    )
    assert out.splitlines()[:2] == ["rows 61-62, cols 12-15" + H, "61: @12 53bb"]
    assert out.splitlines()[-1] == "0->1: 2 cells changed (rows 61-62, cols 13-13): b->3 x2"
    # without a frame they use the current grid: show(), show(r0, c0, r1, c1), runs(), a row
    code = (
        "show(61, 12, 62, 15)\nruns(61, 12, 61, 15)\nruns(grid[61, 12:16])\ncolors(61, 12, 62, 15)"
    )
    out = session.call("python", {"code": code}).splitlines()
    assert out[:2] == ["rows 61-62, cols 12-15" + H, "61: @12 53bb"]
    assert out[3:5] == ["rows 61-61, cols 12-15: runs (columns colour)", "61: 12 5, 13 3, 14-15 b"]
    assert out[5] == "0 5, 1 3, 2-3 b" and out[6] == "rows 61-62, cols 12-15: 3 colour(s)"
    assert session.call("python", {"code": "show()"}).splitlines()[0] == "rows 0-63, cols 0-63" + H
    code = (
        "print([n in globals() for n in ('runs', 'colors', 'crop_text', 'crop', 'find_pattern')])"
    )
    assert session.call("python", {"code": code}).strip() == "[True, True, False, False, False]"
    assert "not available" in session.call("act", {"actions": ["ACTION5"]})  # ls20 has 1-4


@needs_data
def test_the_tools():
    session = Session(make_arcade().make("ls20"), "ls20")
    names = ["act", "look", "python", "read_file", "write_file", "edit_file", "notes"]
    assert [t["function"]["name"] for t in session.tools] == names
    assert "unknown tool" in session.call("write_model", {"code": "x"})
    assert "unknown tool" in session.call("plan", {})


@needs_data
def test_animation_frames_reach_python():
    # ls20 level 1 has 42 steps: leave the start, then walk sideways until the steps run out, a life
    # is lost and the level restarts with an animation (no restart message: the env gives no
    # signal and guessing one misled models)
    # (walking into the wall changes nothing on the board; two per call: the same no-op twice in
    # a row stops a longer batch)
    session = Session(make_arcade().make("ls20"), "ls20")
    batches = [["ACTION1"]] + [["ACTION4"] * 2] * 24
    out = "\n".join(session.call("act", {"actions": a}) for a in batches)
    assert "RESTART" not in out and session.n_actions == 49
    k = int(re.search(r"frames in python: anims\[(\d+)\]", out).group(1))
    code = f"print(len(anims[{k}]) > 1, bool((anims[{k}][-1] == frames[{k}]).all()))"
    assert session.call("python", {"code": code}).strip() == "True True"


@needs_data
def test_game_over_shows_the_restarted_frame_like_other_frames():
    from types import SimpleNamespace

    from arcengine import GameAction, GameState

    class Losing:  # every action loses the attempt; the harness's RESET restarts the level
        def __init__(self, env):
            self.env = env
            self.observation_space = env.observation_space

        def step(self, action, data=None):
            obs = self.env.step(action, data=data)
            if action == GameAction.RESET:
                return obs
            keys = ("frame", "available_actions", "levels_completed", "win_levels")
            return SimpleNamespace(**{k: getattr(obs, k) for k in keys}, state=GameState.GAME_OVER)

    session = Session(Losing(make_arcade().make("ls20")), "ls20")
    out = session.call("act", {"actions": ["ACTION1", "ACTION1"]})
    assert "GAME OVER" in out and session.n_actions == 2  # the action + the auto-RESET
    assert "attached as an image below" in out and len(out.splitlines()) < 10  # no grid
    assert len(session.pending_images) == 1  # not a second one for the end of the call


def test_recorder_keeps_only_recent_animations():
    from types import SimpleNamespace

    import numpy as np
    from arcengine import GameState

    from arcagi3.model.history import ANIM_KEEP, Recorder

    def obs():
        frames = [np.full((64, 64), i, np.int8) for i in range(3)]
        return SimpleNamespace(
            frame=frames, available_actions=[1], levels_completed=0, state=GameState.NOT_FINISHED
        )

    rec = Recorder(SimpleNamespace(observation_space=obs(), step=lambda a, data=None: obs()))
    for _ in range(ANIM_KEEP + 5):
        rec.step(Action(1))
    kept = [st for st in rec.history.steps if st.frames]
    assert len(kept) == ANIM_KEEP and kept[-1] is rec.history.steps[-1]
    assert len(kept[-1].frames) == 3
    up = obs()  # a level-up drops the earlier level's animations (python sees this level only)
    up.levels_completed = 1
    rec.env.step = lambda a, data=None: up
    rec.step(Action(1))
    assert not [st for st in rec.history.steps if st.frames]


@needs_data
def test_vision_attaches_the_frame_after_each_act_call():
    session = Session(make_arcade().make("ls20"), "ls20")
    assert "attached as an image below" in session.call("act", {"actions": ["ACTION1", "ACTION2"]})
    assert len(session.pending_images) == 1  # one per call, not per action
    session.pending_images.clear()
    session.call("act", {"actions": ["ACTION5"]})  # not available: nothing played, no image
    assert not session.pending_images


@needs_data
def test_clicks_outside_the_frame_are_not_sent():
    # the competition gateway answers HTTP 400 to them (offline play accepts them silently)
    session = Session(make_arcade().make("su15"), "su15")
    out = session.call("act", {"actions": ["ACTION6 164 108"]})
    assert "outside the frame" in out and "not image pixels" in out and session.n_actions == 0


@needs_data
def test_a_rejected_action_does_not_end_the_game():
    class Refusing:  # an online env whose server refuses every action: step() returns None
        def __init__(self, env):
            self.env = env
            self.observation_space = env.observation_space

        def step(self, *args, **kwargs):
            return None

    session = Session(Refusing(make_arcade().make("ls20")), "ls20")
    out = session.call("act", {"actions": ["ACTION1", "ACTION1"]})
    assert "rejected" in out and session.n_actions == 0
    assert "rejected" in session.call("act", {"actions": ["ACTION2"]})  # still answered, no crash


@needs_data
def test_a_batch_stops_at_an_illegal_action_not_at_one_that_changes_nothing():
    session = Session(make_arcade().make("ls20"), "ls20")
    out = session.call("act", {"actions": ["ACTION2", "ACTION1", "ACTION1"]})  # down is blocked
    # the step bar: a board change at its first sighting, a bar from its second (hud.BarTracker)
    lines = out.splitlines()
    assert (
        lines[1]
        == "#1 ACTION2: 2 cells changed (rows 61-62, cols 13-13): (61,13) b->3, (62,13) b->3"
    )
    assert lines[2].startswith("#2 ACTION1: ") and lines[4] == (  # (the bars: at the end, once)
        "HUD bar, rows 61-62 (both the same), cols 13-54 (42 cells each, left to right): "
        "3 x3, b x39; over the 3 actions of this call: b->3 x3 each (at #1, #2, #3)"
    )
    assert "stopped" not in out and session.n_actions == 3  # the rest was played
    # the same action changing nothing twice in a row stops it (a repeat ran into a limit)
    other = Session(make_arcade().make("ls20"), "ls20")
    out = other.call("act", {"actions": ["ACTION2", "ACTION2", "ACTION2", "ACTION1"]})
    # (the step bar alone: no change on the board)
    assert out.splitlines()[2] == "#2 ACTION2: no change on the board; only the HUD bar moved"
    assert out.splitlines()[-1] == "current frame: attached as an image below"
    assert out.splitlines()[-2] == (
        "HUD bar, rows 61-62 (both the same), cols 13-54 (42 cells each, left to right): "
        "3 x3, b x39; over the 3 actions of this call: b->3 x3 each (at #1, #2, #3)"
    )
    assert out.splitlines()[-3] == (
        "stopped: #3 ACTION2 changed nothing on the board twice in a row (only the HUD bar "
        "moved); the 1 action(s) after it not played"
    )
    assert other.n_actions == 3
    out = session.call("act", {"actions": ["ACTION1", "ACTION5", "ACTION1", "ACTION1"]})
    assert out.splitlines()[2] == (
        "#5 ACTION5: not available here (available: ACTION1, ACTION2, ACTION3, ACTION4); "
        "not played; the batch stopped: the 2 action(s) after it not played"
    )
    assert session.n_actions == 4
    out = session.call("act", {"actions": ["ACTION6 7 10"]})  # (ls20 has no clicks; the last one)
    assert out.endswith("ACTION4); not played") and session.n_actions == 4  # no "batch stopped"


@needs_data
def test_misnamed_tool_arguments_are_accepted():
    session = Session(make_arcade().make("ls20"), "ls20")
    assert session.call("python", {"command": "print(grid.shape)"}).strip() == "(64, 64)"
    assert session.call("python", {"script": "print(1)", "code": "print(2)"}).strip() == "2"
    session.call("write_file", {"path": "notes.md", "text": "door needs key"})
    assert session.notes_text == "door needs key"
    assert "bad arguments" in session.call("python", {"cmd": "print(1)"})


def test_a_step_bar_is_counted_and_every_other_edge_change_is_on_the_board():
    import numpy as np

    from arcagi3.agent.session import change_text
    from arcagi3.model.hud import Bar, BarTracker, find_bars

    frames = [np.zeros((64, 64), np.int16) for _ in range(3)]
    for k, f in enumerate(frames):  # a full bar along the bottom row loses 3 cells per action
        f[63] = 4
        f[63, : 3 * k] = 5
    assert change_text(frames[0], frames[0]) == "no change"
    hud = BarTracker()
    assert hud.update(frames[0], frames[1]) == []  # a candidate: board at its first sighting
    assert change_text(frames[0], frames[1]) == (
        "3 cells changed (rows 63-63, cols 0-2): (63,0) 4->5, (63,1) 4->5, (63,2) 4->5; "
        "new colour on the board: 5 ((63,0), (63,1), (63,2))"
    )
    bars = hud.update(frames[1], frames[2])  # the same span and change again: a bar
    assert bars == [Bar("row", 63, 0, 63)]
    assert change_text(frames[1], frames[2], bars=bars) == (
        "no change on the board\n    HUD bar, row 63, cols 0-63 (64 cells, left to right): "
        "5 x6, 4 x58; this action: 4->5 x3"
    )
    # a piece moving along an edge row is no bar (three segments): a change on the board
    before, after = frames[0].copy(), frames[0].copy()
    before[1, 10:12], after[1, 11:13] = 7, 7
    assert find_bars(before, after) == []
    assert (
        change_text(before, after)
        == "2 cells changed (rows 1-1, cols 10-12): (1,10) 7->0, (1,12) 0->7"
    )
    # with the board changing too; over 16 cells: the colour changes instead of the cells, in hex
    after = frames[2].copy()
    after[63, 6:9], after[10:14, 20:25], after[30, 30] = 5, 2, 9
    assert change_text(frames[2], after, bars=hud.update(frames[2], after)) == (
        "21 cells changed (rows 10-30, cols 20-30): 0->2 x20, 0->9 x1; new colour on the board: "
        "2 (rows 10-13, cols 20-24), 9 ((30,30))"
        "\n    HUD bar, row 63, cols 0-63 (64 cells, left to right): 5 x9, 4 x55; this action: 4->5 x3"
    )


def test_bars_two_cells_thick_or_beside_lives_and_bars_that_stop_being_bars():
    import numpy as np

    from arcagi3.model.hud import Bar, BarTracker, bar_lines, find_bars

    f0 = np.full((64, 64), 4, np.int16)
    f0[61:63, 13:55] = 11  # ls20: a bar 2 rows thick, then 3 lives of 2x2 after a gap
    f0[61:63, 56:58], f0[61:63, 59:61], f0[61:63, 62:64] = 8, 8, 8
    f1, f2 = f0.copy(), f0.copy()
    f1[61:63, 13], f2[61:63, 13:15] = 3, 3
    assert [b for b, _ in find_bars(f0, f1)] == [Bar("row", 61, 13, 54), Bar("row", 62, 13, 54)]
    hud = BarTracker()
    assert hud.update(f0, f1) == []
    bars = hud.update(f1, f2)
    assert bar_lines(bars, f1, f2, lambda c: f"{c:x}") == [
        (
            "HUD bar, rows 61-62 (both the same), cols 13-54 (42 cells each, left to right): "
            "3 x2, b x40; this action: b->3 x1 each"
        )
    ]
    # a life lost: no bar (the lives are a change on the board)
    lost = f2.copy()
    lost[61:63, 62:64] = 3
    assert hud.update(f2, lost) == []
    # a refill to full keeps the bar; a change that leaves three segments drops it
    assert len(hud.update(lost, f0)) == 2 and len(hud.bars) == 2
    odd = f0.copy()
    odd[61, 30] = 3
    assert hud.update(f0, odd) == [] and Bar("row", 61, 13, 54) not in hud.bars


def test_a_scroll_of_the_whole_view_is_reported_as_one():
    import numpy as np

    from arcagi3.agent.session import change_text
    from arcagi3.perception.diff import view_shift

    world = np.random.default_rng(0).integers(0, 4, (200, 64)).astype(np.int8)
    world = np.repeat(world, 2, axis=0)  # a textured map, taller than the screen
    before, after = world[100:164].copy(), world[106:170].copy()  # the camera moves 6 rows down
    after[30, 30] = 9  # and one cell really changes
    dy, dx, shifted = view_shift(before, after)
    assert (dy, dx) == (-6, 0)  # what was at (r, c) is now at (r - 6, c)
    text = change_text(before, after)
    assert "the whole view moved by (-6,+0) (scrolling" in text
    assert (
        "apart from that and the newly shown edge: 1 cells changed (rows 30-30, cols 30-30): "
        f"(30,30) {int(shifted[30, 30]):x}->9; new colour on the board: 9" in text
    )
    # bp35: a playfield of 34 of the 58 inner columns between fixed side panels, 36 rows at once
    tall = np.repeat(np.random.default_rng(1).integers(0, 4, (100, 34)).astype(np.int8), 2, axis=0)
    narrow_b, narrow_a = np.full((64, 64), 5, np.int8), np.full((64, 64), 5, np.int8)
    narrow_b[:, 15:49], narrow_a[:, 15:49] = tall[100:164], tall[64:128]
    assert view_shift(narrow_b, narrow_a)[:2] == (36, 0)
    narrow_a[:, 15:49] = tall[52:116]  # a jump of 48 rows: 10 of the 58 inner rows still shown
    assert view_shift(narrow_b, narrow_a)[:2] == (48, 0)
    # ls20: a lit patch in a dark surround shows another part of the map - the surround matches
    # itself far away, which is no scroll
    lit = np.random.default_rng(2).integers(0, 4, (64, 64)).astype(np.int8)
    dark_b, dark_a = np.full((64, 64), 5, np.int8), np.full((64, 64), 5, np.int8)
    dark_b[8:45, 20:61], dark_a[24:57, 20:61] = lit[8:45, 20:61], lit[0:33, 0:41]
    assert view_shift(dark_b, dark_a) is None
    # a big object moving over a plain background is not a scroll
    plain_a, plain_b = np.zeros((64, 64), np.int8), np.zeros((64, 64), np.int8)
    plain_a[10:40, 10:30], plain_b[10:40, 16:36] = 7, 7
    assert view_shift(plain_a, plain_b) is None and "scrolling" not in change_text(plain_a, plain_b)


@needs_data
def test_a_board_seen_before_on_this_level_is_named():
    session = Session(make_arcade().make("ls20"), "ls20")
    out = session.call("act", {"actions": ["ACTION1", "ACTION2", "ACTION1", "ACTION2"]})
    lines = [line for line in out.splitlines() if line.startswith("#")]
    assert "how it was before" not in lines[0]
    assert lines[1].endswith("; the board is back to how it was before #1")  # up, down
    assert lines[2].endswith("; the board is back to how it was before #2")
    out = session.call("act", {"actions": ["ACTION1", "ACTION1", "ACTION2", "ACTION2"]})
    lines = [line for line in out.splitlines() if line.startswith("#")]
    assert lines[2].endswith("the board is back to how it was before #6")  # #7 undid #6
    assert lines[3].endswith("; the board is back at this level's start")  # #8 = #0, not #6
    session.call("act", {"actions": ["RESET"]})  # (not said for a RESET)
    assert "how it was before" not in session.call("act", {"actions": ["RESET"]})


def test_a_colour_is_new_once_per_level():
    import numpy as np

    from arcagi3.agent.session import change_text

    a = np.zeros((64, 64), np.int8)
    b = a.copy()
    b[30, 30] = 5
    assert change_text(a, b).endswith("; new colour on the board: 5 ((30,30))")  # (where)
    assert "new colour" not in change_text(a, b, seen={0, 5})  # shown earlier on this level


@needs_data
def test_vision_attaches_frame_images():
    from arcagi3.agent.loop import user_message

    session = Session(make_arcade().make("ls20"), "ls20")
    assert "attached as an image" in session.intro() and len(session.intro_images()) == 1
    assert "attached as an image below" in session.call("look", {})
    assert session.pending_images and session.pending_images[0].startswith("data:image/png;base64,")
    msg = user_message("x", session.pending_images)
    assert msg["content"][1]["type"] == "image_url"

    report = session.call("act", {"actions": ["ACTION1"]})  # exact facts, the objects by name
    assert "cells changed" in report and "\n    objects: " in report
    assert not any(w in report for w in ("resized", "recolored"))  # (the old object layer)
    assert "Objects" not in session.intro() and not session.intro().startswith("Game")
    from arcagi3.agent.prompts import SYSTEM_PROMPT

    assert "complete as many levels" in SYSTEM_PROMPT and "few actions" not in SYSTEM_PROMPT
    assert "treat your notes as hypotheses" in SYSTEM_PROMPT and "verify them" not in SYSTEM_PROMPT
    assert "count as actions" not in SYSTEM_PROMPT and "one act call" not in SYSTEM_PROMPT
    # the trim summary says which frame it shows (models took it for the level's first frame)
    assert "The current frame (after action #1 of this level" in session.summary_intro()
    assert "class Model" not in SYSTEM_PROMPT

    small = Session(make_arcade().make("ls20"), "ls20", vision_scale=4)
    assert "4 px per cell" in small.intro() and "15 px per cell" in session.intro()
    assert len(small.intro_images()[0]) < len(session.intro_images()[0])


class ThinkingLLM(ScriptedLLM):
    """A scripted LLM whose replies carry reasoning."""

    def chat(self, messages, tools, deadline=None, **kw):
        self.transcript = [dict(m) for m in messages]
        reply = super().chat(messages, tools, deadline, **kw)
        reply.reasoning = "long analysis " * 50
        return reply


@needs_data
def test_past_reasoning_stays():
    session = Session(make_arcade().make("ls20"), "ls20")
    llm = ThinkingLLM([("read_file", {"file_path": "notes.md"})] * 2)
    play(session, llm, Budget(max_llm_calls=2))
    past = [m for m in llm.transcript if m["role"] == "assistant"]
    assert past and all(m.get("reasoning_content") and m.get("tool_calls") for m in past)


class S:  # the parts of Session that trim() reads
    notes_text = "## Goal\n- reach the door"

    def summary_intro(self):
        return "Level 2 of 7, 5 actions on this level so far."

    def files_text(self):
        return "Your files: notes.md"

    def intro_images(self):
        return []


def _text(m):
    content = m["content"]
    return content if isinstance(content, str) else content[0]["text"]


def test_trim_keeps_the_newest_messages_then_the_state():
    from arcagi3.agent.loop import STATE_NOTE, TRIM_KEEP, TRIM_NOTE

    def turn(k, size=300):
        call = {"id": str(k), "type": "function", "function": {"name": "act", "arguments": "{}"}}
        return [
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "r" * size,
                "tool_calls": [call],
            },
            {"role": "tool", "tool_call_id": str(k), "content": f"result {k}"},
            {"role": "user", "content": f"image {k}"},
        ]

    head = [{"role": "system", "content": "sys"}, {"role": "user", "content": "intro"}]
    messages = head + [m for k in range(20) for m in turn(k)]
    assert trim(messages, 10**6, S()) is messages  # under the budget: untouched
    out = trim(messages, 1000, S())
    assert out[:2] == [messages[0], {"role": "user", "content": TRIM_NOTE}]
    kept = out[2:-1]
    assert kept[0]["role"] == "assistant"  # from a model turn on
    assert 3 < len(kept) < len(messages) - 2 and kept == messages[-len(kept) :]
    assert sum(est_tokens(m) for m in kept) <= 1000 * TRIM_KEEP
    state = out[-1]["content"]  # at the end: where the game stands
    assert state.startswith(STATE_NOTE) and "5 actions on this level so far" in state
    assert "notes.md:\n## Goal\n- reach the door" in state and state.endswith("notes.md")
    assert trim(messages, 0, S())[2:-1] == messages[-3:]  # a hard cut: the last turn
    big = head + [m for k in range(3) for m in turn(k, size=6000)]  # a turn > the kept share
    assert trim(big, 1000, S())[2:-1] == big[-3:]
    # the next trim: the earlier state message is not kept, the new one is at the end
    again = trim(out + [m for k in range(20, 23) for m in turn(k, size=100)], 1000, S(), force=True)
    assert out[-2] in again  # (the kept share reaches back past it)
    assert [m for m in again if _text(m).startswith(STATE_NOTE)] == [again[-1]]
    assert sum(_text(m) == TRIM_NOTE for m in again) == 1


@needs_data
def test_the_notes_tool(tmp_path):
    session = Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path / "w")
    assert (
        session.call("notes", {"add": "L1: ACTION1 moves the block up"}) == "notes saved (8 lines)"
    )
    assert session.notes_text.endswith("## Plan\n## Log\n- L1: ACTION1 moves the block up")
    session.call("notes", {"text": "## Goal\n- door"})
    assert session.notes_text == "## Goal\n- door"
    session.call("notes", {"note": "L2: two doors"})  # (an alias of add, never a rewrite)
    assert session.notes_text == "## Goal\n- door\n## Log\n- L2: two doors"
    assert session.call("notes", {}).startswith("error: give add")


@needs_data
def test_no_objects_leaves_out_every_objects_line(tmp_path):
    from arcagi3.agent.session import OBJECTS_SENTENCE, TOOLS

    def play_some(objects):
        s = Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path / str(objects), objects=objects)
        texts = [s.intro(), s.call("act", {"actions": LS20_LEVEL1[:6]}), s.call("look", {})]
        return s, "\n".join([*texts, s.summary_intro()])

    on, text_on = play_some(True)
    off, text_off = play_some(False)
    assert on.tools is TOOLS and OBJECTS_SENTENCE in on.tools[0]["function"]["description"]
    assert "objects (name" in text_on and "\n    objects: " in text_on
    act = off.tools[0]["function"]["description"]
    assert act + OBJECTS_SENTENCE == TOOLS[0]["function"]["description"]
    assert "objects" not in text_off.replace("objects that", "")
    assert [t["function"]["name"] for t in off.tools] == [t["function"]["name"] for t in TOOLS]


def test_old_frame_images_are_dropped_below_the_server_limit():
    from arcagi3.agent.loop import MAX_IMAGES, _n_images, cap_images, user_message

    img = "data:image/png;base64,AAAA"
    head = [{"role": "system", "content": "sys"}, user_message("level start", [img])]
    frames = [user_message(f"frame {k}", [img]) for k in range(MAX_IMAGES + 10)]
    few = head + frames[: MAX_IMAGES - 1]
    assert cap_images(few) is few  # at the limit: untouched
    out = cap_images(head + frames)
    assert sum(_n_images(m) for m in out) <= MAX_IMAGES - 16
    assert _n_images(out[1]) == 1 and _n_images(out[-1]) == 1  # level start + newest kept
    assert out[2]["content"] == "frame 0 [older frame image dropped]"


def _trim_notes_game(tmp_path, notes_turn):
    """ls20 with a context that is full after a notes entry + 5 read_file turns; the
    7th call is the notes rewrite turn (notes_turn), the 8th the first after the trim."""
    from arcagi3.agent.loop import user_message
    from arcagi3.agent.prompts import SYSTEM_PROMPT

    class Uncalibrated(ScriptedLLM):  # no prompt token counts: the size estimate is used as is
        def chat(self, messages, tools, deadline=None, **kw):
            reply = super().chat(messages, tools, deadline, **kw)
            reply.usage = {"completion_tokens": 5}
            return reply

    session = Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path / "ws")
    start = [
        {"role": "system", "content": SYSTEM_PROMPT},
        user_message(session.intro(), session.intro_images()),
    ]
    session.call("write_file", {"path": "big.txt", "text": "a" * 3000})
    py = ("read_file", {"file_path": "big.txt"})
    turn = (len(json.dumps(py[1])) + 20) // 3 + 8 + 3001 // 3 + 8
    budget = sum(est_tokens(m) for m in start) + 5 * turn - 1
    llm = Uncalibrated([("notes", {"add": "remember X"})] + [py] * 5 + [notes_turn, py])
    trace = tmp_path / "t.jsonl"
    play(session, llm, Budget(max_llm_calls=8, context_tokens=budget), trace)
    return session, llm, trace.read_text()


@needs_data
def test_a_trim_is_preceded_by_a_notes_rewrite_that_stays(tmp_path):
    from arcagi3.agent.loop import NOTES_IN_TURN, STATE_NOTE, TRIM_NOTE

    clean = "## This level\n- big.txt holds the a's\n## Failed ideas\n- X (wrong)"
    session, llm, trace = _trim_notes_game(tmp_path, ("notes", {"text": clean}))
    request = llm.calls[6][0][-1]["content"]  # the 7th call: the full context + the request
    assert request.startswith("[Harness note, not from a user: your context is full.")
    assert "- remember X\n>>>" in request and 'notes(text="<the new notes>")' in request
    assert "your files stay.\n\nYour notes" in request and "token limit" not in request
    assert session.notes_text == clean
    after = llm.calls[7][0]  # after the trim: the kept turns, the rewrite, the state without notes
    assert after[1]["content"] == TRIM_NOTE
    assert after[2]["role"] == "assistant"  # (the newest game turns stay)
    assert [m["role"] for m in after[-4:-1]] == ["user", "assistant", "tool"]
    assert OLD_NOTES_GONE in after[-4]["content"] and "remember X" not in after[-4]["content"]
    assert json.loads(after[-3]["tool_calls"][0]["function"]["arguments"]) == {"text": clean}
    assert after[-2]["content"].startswith("notes saved")
    state = _text(after[-1])
    assert state.startswith(STATE_NOTE) and NOTES_IN_TURN in state
    assert "remember X" not in state and "big.txt holds" not in state
    assert sum("big.txt holds" in json.dumps(m) for m in after) == 1  # (the notes shown once)
    assert '"type": "trim_notes"' in trace and '"rewritten": true' in trace


@needs_data
def test_a_trim_notes_turn_without_a_rewrite_goes(tmp_path):
    from arcagi3.agent.loop import NOTES_IN_TURN, STATE_NOTE

    _session, llm, trace = _trim_notes_game(tmp_path, ("read_file", {"file_path": "big.txt"}))
    after = llm.calls[7][0]  # as without the turn: notes.md in the state message
    state = _text(after[-1])
    assert state.startswith(STATE_NOTE) and "- remember X" in state and NOTES_IN_TURN not in state
    assert all("your context is full" not in json.dumps(m) for m in after)
    assert '"rewritten": false' in trace


@needs_data
def test_a_trim_that_keeps_the_last_rewrite_turn_only_drops_older_messages(tmp_path):
    from arcagi3.agent.loop import NOTES_IN_TURN, STATE_NOTE, TRIM_NOTE, user_message
    from arcagi3.agent.prompts import SYSTEM_PROMPT

    py = ("read_file", {"file_path": "big.txt"})

    class Rewriter(ScriptedLLM):  # read_file turns; a notes request gets its rewrite (numbered)
        def chat(self, messages, tools, deadline=None, **kw):
            if "your context is full" in str(messages[-1]["content"]):
                self.rewrites = getattr(self, "rewrites", 0) + 1
                self.script.insert(0, ("notes", {"text": f"## This level\n- rewrite {self.rewrites}"}))
            reply = super().chat(messages, tools, deadline, **kw)
            reply.usage = {"completion_tokens": 5}  # (no prompt counts: the estimate as is)
            return reply

    session = Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path / "ws")
    start = [
        {"role": "system", "content": SYSTEM_PROMPT},
        user_message(session.intro(), session.intro_images()),
    ]
    session.call("write_file", {"path": "big.txt", "text": "a" * 3000})
    turn = (len(json.dumps(py[1])) + 20) // 3 + 8 + 3001 // 3 + 8
    llm = Rewriter([py] * 60)
    trace = tmp_path / "t.jsonl"
    budget = sum(est_tokens(m) for m in start) + 5 * turn - 1
    play(session, llm, Budget(max_llm_calls=40, context_tokens=budget), trace)

    recs = [json.loads(line) for line in trace.read_text().splitlines()]
    trims = [r["notes"] for r in recs if r["type"] == "trim"]
    # a rewrite, then plain trims while its turn stays, then the next rewrite: fewer requests than trims
    assert trims[0] == "rewritten" and "kept" in trims and trims.count("rewritten") >= 2
    assert set(trims) == {"rewritten", "kept"}
    requests = [ms for ms, _ in llm.calls if "your context is full" in str(ms[-1]["content"])]
    assert len(requests) == trims.count("rewritten") == llm.rewrites
    # every call after the first trim sees the latest rewrite turn and its state message right after
    # it; the state message is the context's end only right after a rewrite (a plain trim adds none)
    done = ends_in_state = 0  # rewrites made before the call
    for ms, _ in llm.calls:
        if _text(ms[1]) == TRIM_NOTE:
            states = [i for i, m in enumerate(ms) if m["role"] == "user" and _text(m).startswith(STATE_NOTE)]
            assert len(states) == 1
            i = states[0]
            assert ms[i - 1]["role"] == "tool" and ms[i - 1]["content"].startswith("notes saved")
            call = ms[i - 2]["tool_calls"][0]["function"]
            assert call["name"] == "notes"
            assert json.loads(call["arguments"])["text"] == f"## This level\n- rewrite {done}"
            assert NOTES_IN_TURN in _text(ms[i]) and "notes.md:\n" not in _text(ms[i])
            ends_in_state += i == len(ms) - 1
        done += "your context is full" in str(ms[-1]["content"])
    assert ends_in_state == trims.count("rewritten")


def _cut_reply_game(tmp_path, notes_turn):
    """As _trim_notes_game, but the reply that overfills the context (the 6th call) is
    cut off at the reply cap without a tool call; the 7th call is the notes rewrite turn
    (notes_turn), the 8th the first after the trim."""
    from arcagi3.agent.loop import user_message
    from arcagi3.agent.prompts import SYSTEM_PROMPT

    class Cut(ScriptedLLM):  # no prompt token counts; "cut": a long reply without a tool call
        def chat(self, messages, tools, deadline=None, **kw):
            if self.script and self.script[0] == "cut":
                self.script.pop(0)
                self.calls.append((list(messages), tools))
                return Reply("", "r" * 9000, [], "length", {"completion_tokens": 5})
            reply = super().chat(messages, tools, deadline, **kw)
            reply.usage = {"completion_tokens": 5}
            return reply

    session = Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path / "ws")
    start = [
        {"role": "system", "content": SYSTEM_PROMPT},
        user_message(session.intro(), session.intro_images()),
    ]
    session.call("write_file", {"path": "big.txt", "text": "a" * 3000})
    py = ("read_file", {"file_path": "big.txt"})
    turn = (len(json.dumps(py[1])) + 20) // 3 + 8 + 3001 // 3 + 8
    budget = sum(est_tokens(m) for m in start) + 5 * turn - 1
    llm = Cut([("notes", {"add": "remember X"})] + [py] * 4 + ["cut", notes_turn, py])
    play(session, llm, Budget(max_llm_calls=8, context_tokens=budget))
    return llm


@needs_data
def test_a_cut_reply_over_the_context_gets_the_notes_request_instead_of_the_nudge(tmp_path):
    from arcagi3.agent.loop import NUDGE, TRIM_NOTES_CUT

    llm = _cut_reply_game(tmp_path, ("notes", {"text": "## This level\n- big.txt"}))
    ms = llm.calls[6][0]  # the notes turn: right after the cut reply, no nudge between
    assert ms[-1]["content"].startswith(
        "Your previous reply reached the token limit and was cut off before any tool call.\n"
        "[Harness note, not from a user: your context is full."
    )
    assert ms[-2]["role"] == "assistant" and "tool_calls" not in ms[-2]
    after = llm.calls[7][0]  # after the trim: the cut reply, the kept rewrite turn, the state
    assert after[-5]["reasoning_content"] == "r" * 9000 and "tool_calls" not in after[-5]
    assert [m["role"] for m in after[-4:]] == ["user", "assistant", "tool", "user"]
    assert after[-4]["content"].startswith(TRIM_NOTES_CUT)  # (the kept request says it too)
    assert all(NUDGE not in str(m.get("content")) for m in ms + after)


@needs_data
def test_a_cut_reply_keeps_its_nudge_when_the_notes_are_not_rewritten(tmp_path):
    from arcagi3.agent.loop import NUDGE

    llm = _cut_reply_game(tmp_path, ("read_file", {"file_path": "big.txt"}))
    assert NUDGE not in str(llm.calls[6][0][-2].get("content"))  # (the request instead)
    after = llm.calls[7][0]  # a plain trim: the cut reply and its nudge, then the state
    assert after[-3]["reasoning_content"] == "r" * 9000
    assert after[-2]["role"] == "user" and after[-2]["content"].startswith(NUDGE)
    assert "cut off without a tool call" in after[-2]["content"]


@needs_data
def test_an_action_that_left_the_board_as_it_was_says_what_happened():
    from types import SimpleNamespace as Step

    import numpy as np

    from arcagi3.model.hud import Bar

    s = Session(make_arcade().make("ls20"), "ls20")
    f = np.zeros((64, 64), np.int16)
    once = Step(n_frames=1, frames=None)
    assert s._still(f, once, []) == ("no change (no animation)", "no change")  # (no bar known)
    g = f.copy()
    g[10:12, 10:12] = 5  # a block flashes during the animation and goes
    text, label = s._still(f, Step(n_frames=3, frames=[f, g, f]), [])
    assert text == (
        "no lasting change: during its 3-frame animation up to 4 cells changed (rows 10-11, "
        "cols 10-11), then the board was back as before"
    )
    assert label == "an animation that came back"
    assert (
        s._still(f, Step(n_frames=2, frames=[f, f]), [])[1] == "an animation that changed nothing"
    )
    bar = Bar("row", 63, 0, 63)
    s._hud.bars[bar] = (4, 5)  # the game has a step bar: facts only, no "took / ignored it"
    assert s._still(f, once, [bar]) == (
        "no change on the board; only the HUD bar moved",
        "only the HUD bar moved",
    )
    assert s._still(f, once, []) == (
        "nothing visible happened: no animation, the board and the HUD bar unchanged",
        "nothing visible happened",
    )


def test_a_report_lists_every_colour_change_and_a_long_batch_keeps_its_ends():
    import numpy as np

    from arcagi3.agent.session import ACT_MAX_OUT, _fit_reports, change_text

    before, after = np.zeros((64, 64), np.int16), np.zeros((64, 64), np.int16)
    for k in range(6):  # 6 kinds of change, 4 cells each: no "..." after the commonest 4
        after[10 + k, 10:14] = k + 1
    text = change_text(before, after)
    assert text.startswith("24 cells changed (rows 10-15, cols 10-13): ") and "..." not in text
    assert all(f"0->{k + 1} x4" in text for k in range(6))
    # a batch under the cap stays whole; over it, the middle reports go and the ends stay
    reports = [f"#{k} ACTION1: " + "x" * 290 for k in range(1, 61)]  # ~300 chars each
    assert _fit_reports(reports[:30], ACT_MAX_OUT) == reports[:30]
    out = _fit_reports(reports, ACT_MAX_OUT)
    assert out[:3] == reports[:3] and out[-3:] == reports[-3:]
    assert out[3] == (
        "#4-#57: 54 reports cut (a long result); in python, changes(frames[k - 1], frames[k]) "
        "gives action #k's"
    )


@needs_data
def test_an_unknown_tool_names_the_tools_and_edit_file_takes_content(tmp_path):
    session = Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path)
    out = session.call("write", {"file_path": "a.txt", "content": "abc"})
    assert out.startswith("error: unknown tool 'write' (the tools: act, look, python, read_file")
    session.call("write_file", {"file_path": "a.txt", "content": "abc"})
    session.call("edit_file", {"file_path": "a.txt", "old_string": "b", "content": "X"})
    assert (tmp_path / "a.txt").read_text() == "aXc"


@needs_data
def test_notes_arguments_sent_json_encoded_are_unwrapped(tmp_path):
    # (2026-11-02 runs: ~5% of notes calls; the "notes" key read as text made an entry to append a
    # rewrite of notes.md with the raw JSON)
    session = Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path)
    session.call("notes", {"text": "# Notes\nthe door is red"})
    session.call("notes", {"notes": json.dumps({"add": "the key opens the door", "text": ""})})
    notes = (tmp_path / "notes.md").read_text()
    assert "the door is red" in notes and notes.endswith("- the key opens the door\n") and "{" not in notes
    session.call("notes", json.dumps({"text": "# Notes\nall new"}))  # (the whole arguments a string)
    assert (tmp_path / "notes.md").read_text() == "# Notes\nall new\n"
    session.call("notes", {"add": "plain", "text": ""})  # (an empty text beside add rewrites nothing)
    assert (tmp_path / "notes.md").read_text().startswith("# Notes\nall new\n")
    # JSON as the real content stays as it is
    session.call("write_file", {"file_path": "a.json", "content": json.dumps({"text": "x"})})
    assert json.loads((tmp_path / "a.json").read_text()) == {"text": "x"}
    session.call("notes", {"add": '{"score": 3}'})
    assert (tmp_path / "notes.md").read_text().endswith('- {"score": 3}\n')


@needs_data
@pytest.mark.slow
def test_the_sandbox_takes_import_np_dev_null_and_names_the_workspace_modules(tmp_path):
    session = Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path)
    code = "import np\nimport os\nopen(os.devnull, 'w').write('x')\nprint(np.zeros(2).shape)"
    assert session.call("python", {"code": code}).strip() == "(2,)"
    session.call("write_file", {"file_path": "parse.py", "content": "X = 1\n"})
    out = session.call("python", {"code": "from solver import solve"})
    assert "No module named 'solver' (no solver.py in your workspace; its .py files: parse)" in out


@needs_data
def test_the_hud_bar_status_ends_an_act_call_and_counts_from_a_reset():
    session = Session(make_arcade().make("ls20"), "ls20")
    out = session.call("act", {"actions": ["ACTION1", "ACTION1", "ACTION1", "RESET", "ACTION1"]})
    assert out.splitlines()[-1] == "current frame: attached as an image below"
    assert out.splitlines()[-2] == (  # (the bar after the RESET, not a refill read as a change)
        "HUD bar, rows 61-62 (both the same), cols 13-54 (42 cells each, left to right): "
        "3 x1, b x41; since the RESET (1 action): b->3 x1 each (at #5)"
    )
    assert sum("HUD bar" in line for line in out.splitlines()) == 1  # (once per call)


def _restarts(trace):
    return [r for r in map(json.loads, trace.read_text().splitlines()) if r["type"] == "level_restart"]


def _context_due_at(script, k, tmp_path, ws=None):
    """A context budget that the conversation first exceeds before call k (0-based) of script: the
    prompt sizes of a probe game played without restarts (a restart waits for a trim)."""
    probe = SizedLLM(script)
    w = tmp_path / "probe"
    if ws:
        shutil.copytree(ws, w)
    play(Session(make_arcade().make("ls20"), "ls20", workspace=w), probe, Budget(max_llm_calls=len(script)))
    sizes = [sum(est_tokens(m) for m in ms) for ms, _ in probe.calls]
    assert sizes[k] > sizes[k - 1]
    return int((sizes[k - 1] + sizes[k]) / 2)


@needs_data
def test_a_level_restart_brings_the_levels_start_back(tmp_path):
    # (loop.py LEVEL RESTARTS) the conversation, every file and folder, the game, the action numbers
    ws, trace = tmp_path / "ws", tmp_path / "trace.jsonl"
    session = Session(make_arcade().make("ls20"), "ls20", workspace=ws)
    (ws / "kept.py").write_text("a = 1\n")
    start, notes = session.recorder.grid.copy(), (ws / "notes.md").read_text()
    script = [
        ("act", {"actions": ["ACTION1"]}),
        ("write_file", {"file_path": "sub/idea.py", "content": "x = 1"}),
        ("edit_file", {"file_path": "kept.py", "old_string": "a = 1", "new_string": "a = 2"}),
        ("notes", {"add": "the key opens the door"}),
        ("look", {}),
    ]
    # (5 generated tokens a call: 10 >= 6 after the 2nd, but the context is first due a trim before
    # the 5th - the restart waits for it and takes its place)
    budget = Budget(max_llm_calls=5, level_restart_tokens=6, level_restart_max=1)
    budget.context_tokens = _context_due_at(script, 4, tmp_path, ws)
    llm = SizedLLM(script)
    play(session, llm, budget, trace)
    # the attempt's last turn (a text reply, on its own conversation) says what did not work
    assert llm.summaries == 1 and "what did not work" in _text(llm.calls[4][0][-1])
    n = len(llm.calls[3][0])
    assert json.dumps(llm.calls[4][0][:n]) == json.dumps(llm.calls[3][0])  # (the attempt's conversation)
    assert not llm.xargs[4].get("arc_trim")  # (its prompt extends the cached one)
    first, after = llm.calls[0][0], llm.calls[5][0]
    assert json.dumps(after[:-1]) == json.dumps(first)  # the game's first call again + the answer
    assert _text(after[-1]).endswith("did not work:\n\nAttempt 1:\nSUMMARY 1]")
    assert "earlier sessions that are not part of this conversation" in _text(after[-1])
    assert llm.xargs[5].get("arc_trim") == 1  # (a new context for the server)
    recs = [json.loads(line) for line in trace.read_text().splitlines()]
    assert not {"trim", "trim_notes"} & {r["type"] for r in recs}  # (the restart was the trim)
    assert [r["text"] for r in recs if r["type"] == "restart_reflection"] == ["SUMMARY 1"]
    assert sorted(p.relative_to(ws).as_posix() for p in ws.rglob("*")) == ["kept.py", "notes.md"]
    assert (ws / "kept.py").read_text() == "a = 1\n" and (ws / "notes.md").read_text() == notes
    assert session.level == 0 and session.n_actions == 2  # ACTION1 + the RESET (spent stays spent)
    assert (session.recorder.grid == start).all()
    assert session.level_actions() == 0 and len(session.level_frames()) == 1
    assert session.level_data()["actions"] == ["START"]
    assert "blue/orange square G (45,34) 5x5" in session.call("look", {})  # (the scene's start)
    (rec,) = _restarts(trace)
    assert (rec["level"], rec["restart"], rec["generated"], rec["reset_played"]) == (0, 1, 20, True)
    _wait_released(llm, 2)
    assert len(llm.released) == 2  # (the restart and the game's end)


@needs_data
def test_a_level_restart_goes_back_to_where_its_level_began(tmp_path):
    ws, trace = tmp_path / "ws", tmp_path / "trace.jsonl"
    session = Session(make_arcade().make("ls20"), "ls20", workspace=ws)
    script = [
        ("act", {"actions": LS20_LEVEL1}),  # level 2 from here (its start: the 2nd call)
        ("act", {"actions": ["ACTION1"]}),
        ("write_file", {"file_path": "a.py", "content": "x = 1"}),
        ("look", {}),
    ]
    budget = Budget(max_llm_calls=4, level_restart_tokens=8, level_restart_max=1)
    budget.context_tokens = _context_due_at(script, 3, tmp_path)  # (a trim due before the 4th)
    llm = SizedLLM(script)
    play(session, llm, budget, trace)
    # (the 4th call: the attempt's answer) the level's start again, its LEVEL UP result, the answer
    assert json.dumps(llm.calls[4][0][:-1]) == json.dumps(llm.calls[1][0])
    assert "LEVEL UP" in _text(llm.calls[4][0][-2]) and "Attempt 1:\nSUMMARY 1" in _text(llm.calls[4][0][-1])
    assert session.level == 1 and session.n_actions == 15 + 1 + 1
    assert session.level_actions() == 0 and (session.recorder.grid == session.level_frames()[0]).all()
    assert not (ws / "a.py").exists() and len(session.completed_levels()) == 1
    assert [(r["level"], r["generated"]) for r in _restarts(trace)] == [(1, 10)]


@needs_data
def test_level_restarts_stop_at_the_max_and_an_untouched_level_plays_no_reset(tmp_path):
    ws, trace = tmp_path / "ws", tmp_path / "trace.jsonl"
    session = Session(make_arcade().make("ls20"), "ls20", workspace=ws)
    # (long turns: an attempt's answers fit in the context with its 2nd turn, not with its 3rd)
    script = [("write_file", {"file_path": "a.py", "content": "x = 1\n" * 300})] * 7
    budget = Budget(max_llm_calls=7, level_restart_tokens=8, level_restart_max=2)
    budget.context_tokens = _context_due_at(script, 2, tmp_path)  # (due before each attempt's 3rd)
    llm = SizedLLM(script)
    play(session, llm, budget, trace)
    assert [(r["generated"], r["reset_played"]) for r in _restarts(trace)] == [(10, False), (10, False)]
    # the 3rd attempt starts with both earlier attempts' answers (calls: 2 + answer, 2 + answer, 3rd)
    assert "Attempt 1:\nSUMMARY 1\n\nAttempt 2:\nSUMMARY 2]" in _text(llm.calls[6][0][-1])
    assert json.dumps(llm.calls[6][0][:-1]) == json.dumps(llm.calls[0][0])
    assert session.n_actions == 0  # (a RESET of an untouched level would restart the whole game)
    off = tmp_path / "off.jsonl"
    llm = ScriptedLLM([("act", {"actions": ["ACTION1"]})] * 6)
    play(Session(make_arcade().make("ls20"), "ls20", workspace=tmp_path / "w2"), llm, Budget(max_llm_calls=6), off)
    assert Budget().level_restart_tokens == 0 and not _restarts(off)  # (off by default)
