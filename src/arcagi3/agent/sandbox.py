"""Run LLM-written code (python tool calls) in a child process with a timeout.

Code with an infinite loop or a crash must not take the agent down, so every call runs in a fresh
process that is killed on timeout.
"""

from __future__ import annotations

import contextlib
import io
import linecache
import multiprocessing as mp
import os
import re
import sys
import tempfile
import time
import traceback


def _ctx():
    methods = mp.get_all_start_methods()
    if "forkserver" in methods:
        ctx = mp.get_context("forkserver")
        ctx.set_forkserver_preload(
            ["arcagi3.agent.sandbox", "arcagi3.model.helpers", "numpy", "scipy.ndimage"]
        )
        return ctx
    return mp.get_context("spawn")


def _register(filename: str, code: str) -> None:
    """Let tracebacks show the offending source line of LLM-written code."""
    linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)


HIDDEN = ("arcengine", "arc_agi", "arcagi3")  # the game engine, the game API, this harness
FS_WRITE = ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.truncate", "os.chmod")
FS_WRITE += ("os.utime", "os.link", "os.symlink", "shutil.rmtree", "shutil.move", "os.chdir")
NO_PROGRAMS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn")
NO_PROGRAMS += ("os.fork", "os.forkpty", "os.startfile", "ctypes.dlopen")


def _isolate(workspace: str) -> None:
    """Confine the model's code (in this child process) to its game's workspace: the working
    directory and the first import root; the game engine / API / harness cannot be imported; files
    outside the workspace cannot be read, written or listed (Python's own library stays readable,
    imports need it); no other programs. Models searched the filesystem and memory for the game's
    source and wrote helper files into a directory all games shared. This stops a curious model,
    not a hostile one (e.g. ctypes could get around it)."""
    import os
    import site
    import sys
    import sysconfig

    def norm(p) -> str:
        return os.path.normcase(os.path.realpath(os.fsdecode(p)))

    ws = norm(workspace)
    devnull = {norm(os.devnull), os.path.normcase("/dev/null")}  # (models silence output there)
    os.chdir(ws)
    sys.path.insert(0, ws)
    sys.dont_write_bytecode = True  # an edited module is always re-read, never a stale .pyc
    for name in list(sys.modules):
        if name.split(".")[0] in HIDDEN:
            del sys.modules[name]
    paths = sysconfig.get_paths()
    lib = {sys.prefix, sys.base_prefix, sys.exec_prefix, paths["stdlib"], paths["purelib"]}
    lib = {norm(p) for p in lib | {paths["platlib"], *site.getsitepackages()}}

    def within(p: str, root: str) -> bool:
        return p == root or p.startswith(root + os.sep)

    def hidden(p: str) -> bool:
        """The game data, or a game engine / API / harness package: the top-level name right below
        a library root (site-packages/arcengine/...). Not any part of the path: the cluster's venv
        is ~/src/arcagi3/.venv, and matching 'arcagi3' there refused every package that was not
        imported before this (scipy: 0 of 18 imports worked, 2026-10-02)."""
        if "environment_files" in p:
            return True
        for r in lib:
            if p != r and within(p, r):
                top = p[len(r) :].lstrip(os.sep).split(os.sep)[0]
                if top.split(".")[0] in HIDDEN:  # (a package directory or a module file)
                    return True
        return False

    def allowed(path, write: bool) -> bool:
        if isinstance(path, int) or path is None:  # a file descriptor / the working directory
            return True
        try:
            p = norm(path)
        except (TypeError, ValueError):
            return False
        if within(p, ws) or p in devnull:  # (/dev/null: 13 PermissionErrors in 150 games)
            return True
        # read-only: Python's library, minus the game engine / API / harness packages and game data
        return not write and not hidden(p) and any(within(p, r) for r in lib)

    def refuse(what) -> None:
        raise PermissionError(f"{what}: only your workspace is accessible here")

    def hook(event: str, args: tuple) -> None:
        if event == "import":
            if args[0].split(".")[0] in HIDDEN:
                raise ImportError(f"{args[0]} is not available here")
        elif event == "open":
            path, mode, flags = (*args, None, None)[:3]
            write = any(c in str(mode or "") for c in "wax+") or bool(
                (flags or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC)
            )
            if not allowed(path, write):
                refuse(path)
        elif event in ("os.listdir", "os.scandir"):
            if not allowed(args[0], write=False):
                refuse(args[0])
        elif event in FS_WRITE:
            for p in args[:2]:
                if isinstance(p, (str, bytes, os.PathLike)) and not allowed(p, write=True):
                    refuse(p)
        elif event.startswith(NO_PROGRAMS):
            raise PermissionError(f"{event}: running other programs is not available here")

    sys.addaudithook(hook)  # (cannot be removed again)


class Frames(list):
    """This level's frames; a wrong index says what exists (models reused frame numbers from
    earlier levels or from before a trim and got a bare 'list index out of range'). The dict
    methods too: models use frames like anims (frames.keys(), sorted(frames) - 20-40 errors per
    run)."""

    def __getitem__(self, k):
        try:
            return super().__getitem__(k)
        except IndexError:
            raise IndexError(
                f"frames[{k}]: this level has frames[0..{len(self) - 1}] (frames[k] = after "
                "action #k of this level; earlier levels are not kept)"
            ) from None

    def keys(self):
        return range(len(self))

    def items(self):
        return list(enumerate(self))

    def values(self):
        return list(self)


# (2026-10-02: show / runs / colors / timeline added; crop_text -> show; to_text, crop,
# find_pattern, blit, fill dropped - 0-30 uses in 12,384 calls)
HELPERS = ("show", "runs", "colors", "timeline", "objects", "components", "changes", "cells_of")
# describe_change was a second diff helper until 2026-10; now changes() covers both (not documented)
ALIASES = {"describe_change": "changes"}
# pre-imported like np (2026-10-02): models forgot imports they use often (Counter 7, collections
# 6, deque 2, json 1 NameErrors) and wanted scipy.ndimage; one rule for all of them
# (ndimage too: "scipy.ndimage loaded" read as ndimage given - 10 NameErrors in the v4 pair)
MODULES = ("np", "scipy", "ndimage", "math", "itertools", "heapq", "json", "re", "collections")
MODULES += ("Counter", "defaultdict", "deque")  # (named in prompts.PREIMPORTED)
GIVEN = (*MODULES, "grid", "frames", "actions", "anims", "completed", "completed_frames")
GIVEN += (*HELPERS, *ALIASES)


def _modules() -> dict:
    """The pre-imported modules (and collections' Counter / defaultdict / deque) by their names."""
    import collections
    import heapq
    import itertools
    import json
    import math

    import numpy as np

    mods = {"np": np, "math": math, "itertools": itertools, "heapq": heapq, "json": json, "re": re}
    mods["collections"] = collections
    mods |= {k: getattr(collections, k) for k in ("Counter", "defaultdict", "deque")}
    try:
        import scipy.ndimage

        mods["scipy"], mods["ndimage"] = scipy, scipy.ndimage
    except ImportError:  # (an environment without scipy: the rest still works)
        pass
    return mods


def _hint(e: BaseException, code: str) -> str:
    """A pointer for known mix-ups: sorted(frames) (as for the dict anims) compares the grids;
    looping over a 2-D array gives rows (the most common error: `for v in grid[9:53] if v != 4`);
    importing a helper from the model's own file (from solver import objects)."""
    if isinstance(e, ValueError) and "truth value" in str(e):
        if re.search(r"sorted\(\s*frames\b", code):
            return " (frames is a list of grids, frames[0..len(frames)-1]: sorted(frames) compares grids)"
        return " (e.g. looping over a 2-D array gives its rows, not cells: use grid.ravel() or grid[r, c])"
    m = re.match(r"cannot import name '(\w+)'", str(e)) if isinstance(e, ImportError) else None
    if m and m.group(1) in GIVEN:
        return f" ({m.group(1)} is given by the python tool: use it without importing it)"
    if isinstance(e, ModuleNotFoundError) and e.name and "." not in e.name:
        # (21 of 22 'No module named solver' in 150 games: a file never written - the tool's own
        # example "write solver.py first"; the list makes it one call to recover)
        try:
            mods = sorted(f[:-3] for f in os.listdir(".") if f.endswith(".py"))
        except OSError:
            return ""
        return (
            f" (no {e.name}.py in your workspace; its .py files: {', '.join(mods) or 'none yet'})"
        )
    if isinstance(e, MemoryError) and os.environ.get("ARC3_SANDBOX_MEM_GB"):
        return (
            f" (a python call may use {os.environ['ARC3_SANDBOX_MEM_GB']} GB: search fewer states "
            "or keep them smaller)"
        )
    if isinstance(e, NameError) and getattr(e, "name", None):
        # (v13: 16x "name 'parse' is not defined", 4x 'model' - model.py used without an import)
        return _defined_in(e.name)
    return ""


def _defined_in(name: str) -> str:
    """' (import model)' / ' (from model import parse)' when the workspace's .py files have it."""
    try:
        files = sorted(f for f in os.listdir(".") if f.endswith(".py"))
    except OSError:
        return ""
    if f"{name}.py" in files:
        return f" ({name}.py is in your workspace: import {name})"
    pat = re.compile(rf"^(?:def|class) {re.escape(name)}\b|^{re.escape(name)}\s*=", re.MULTILINE)
    for f in files:
        try:
            with open(f, encoding="utf-8", errors="replace") as fh:
                if pat.search(fh.read()):
                    return f" ({name} is defined in {f}: from {f[:-3]} import {name})"
        except OSError:
            continue
    return ""


class Anims(dict):
    """anims[k] exists only for actions that played an animation; a missing one says which do."""

    def __missing__(self, k):
        raise KeyError(
            f"anims[{k}]: no animation frames for action #{k} (actions with them: {sorted(self)};"
            " a level keeps its last 64)"
        )


def _run_python(code: str, level: dict, workspace: str, out: io.StringIO) -> None:
    """level: the current level only (Session.level_data) - frames[0] is its first frame, earlier
    levels are not passed (with them, models took frames[0] for this level's start).
    workspace: the game's directory, kept for the whole game - the model's only persistence.
    out: what the code prints (also what it printed before an error)."""
    import builtins

    from arcagi3 import perception
    from arcagi3.model import helpers

    given = {
        **_modules(),
        "grid": level["frames"][-1],
        "frames": Frames(level["frames"]),
        "actions": level["actions"],
        # action number on this level (as in frames / the change reports) -> its animation frames
        "anims": Anims(level["anims"]),
        # the completed levels' first and final boards (Session.completed_levels)
        "completed": [tuple(pair) for pair in level.get("completed") or ()],
        # (every frame of the completed level in its level-up step: the win may animate first)
        "completed_frames": [list(fs) for fs in level.get("completed_frames") or ()],
    }
    for k in HELPERS:
        given[k] = getattr(helpers, k, None) or getattr(perception, k)
    for k, v in ALIASES.items():
        given[k] = given[v]
    # `import np` / `import ndimage` work too: models took the given names for modules (7 errors in
    # 150 games, e.g. exec(open(f).read()) of a file with `import np`)
    for name in ("np", "ndimage"):
        if name in given:
            sys.modules.setdefault(name, given[name])
    ns = {"__name__": "__main__", **given}  # (models write `if __name__ == "__main__":`)
    # the model's own .py files see them too (as builtins; this process runs one call): its
    # solvers used objects / frames without defining them (NameError)
    for k, v in given.items():
        setattr(builtins, k, v)
    _register("analysis.py", code)
    _isolate(workspace)  # (after the helpers above are imported)
    with contextlib.redirect_stdout(out):
        exec(compile(code, "analysis.py", "exec"), ns)  # noqa: S102 - sandbox process


class _Tee(io.StringIO):
    """What the code prints, also written to a file as it goes: a timeout kills the process, and
    the parent then reads what was printed before (it was lost: models re-ran the code shorter)."""

    def __init__(self, spill):
        super().__init__()
        self.spill = spill

    def write(self, s):
        self.spill.write(s)
        self.spill.flush()
        return super().write(s)


def _limit_memory() -> None:
    """(Linux) the call's process may use at most ARC3_SANDBOX_MEM_GB GiB of data + private maps
    (RLIMIT_DATA): a runaway search gets a MemoryError instead of the machine's OOM killer, which
    on Kaggle would take the largest process, the model server (Eden v13-v16: the agents' own
    searches killed, 2 a run). Unset or 0: no limit."""
    gb = float(os.environ.get("ARC3_SANDBOX_MEM_GB") or 0)
    if gb <= 0:
        return
    try:
        import resource

        limit = int(gb * 2**30)
        resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    except (ImportError, ValueError, OSError):  # (Windows: no resource module)
        pass


def _worker(conn, payload):
    import faulthandler

    _limit_memory()
    out = io.StringIO()
    spill = payload.get("spill")
    if spill:  # (opened before the code is confined to its workspace)
        out = _Tee(open(spill, "w", encoding="utf-8", errors="replace"))  # noqa: SIM115
        # just before the timeout: where the code is (the parent kills the process then; the
        # deadline is the parent's clock - starting this process takes seconds without forkserver)
        tb_file = open(spill + ".tb", "w", encoding="utf-8")  # noqa: SIM115
        delay = max(0.2, payload["dump_at"] - time.time())
        faulthandler.dump_traceback_later(delay, file=tb_file)
    try:
        _run_python(payload["code"], payload["level"], payload["workspace"], out)
        res = {"output": out.getvalue()}
    except BaseException as e:  # noqa: BLE001 - report anything the code does wrong
        tb = traceback.format_exc().splitlines()
        # keep the frames of the model's code (+ the source line that follows each): analysis.py
        # (the python call) and its workspace files
        mine = ['file "analysis.py"']
        if payload.get("workspace"):
            mine.append(f'file "{os.path.realpath(payload["workspace"])}'.lower())
        user = [
            ln
            for k, ln in enumerate(tb)
            if any(m in ln.lower() for m in mine)
            or (k and any(m in tb[k - 1].lower() for m in mine))
        ]
        res = {
            "error": f"{type(e).__name__}: {e}{_hint(e, payload['code'])}",
            "where": user[-4:] if user else tb[-3:],
            "output": out.getvalue(),
        }
    if spill:
        faulthandler.cancel_dump_traceback_later()
    try:
        conn.send(res)
    except Exception as e:  # noqa: BLE001 - e.g. unpicklable result
        conn.send({"error": f"could not return result: {e}"})
    conn.close()


def _read_spill(path: str, n: int = 3000) -> str:
    """The head and tail of what a killed call printed (a loop can print megabytes)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read(n + 1)
            if len(text) <= n:
                return text
            f.seek(max(0, os.path.getsize(path) - 2 * n))
            return text[: n // 2] + "\n... [cut] ...\n" + f.read()[-n:]
    except OSError:
        return ""


def _stuck_where(tb_path: str, code: str, workspace: str | None) -> list[str]:
    """The model's frames (its python call, its workspace files) in the traceback faulthandler
    dumped just before the timeout, innermost last, as in a traceback, with their source lines."""
    try:
        with open(tb_path, encoding="utf-8", errors="replace") as f:
            dump = f.read()
    except OSError:
        return []
    ws = os.path.normcase(os.path.realpath(workspace)) if workspace else None
    # one block per thread; the one running the call has analysis.py in it
    block = next((b for b in dump.split("\n\n") if 'File "analysis.py"' in b), "")
    frames = []  # faulthandler: most recent call first, 'File "x", line 12 in name'
    for m in re.finditer(r'File "([^"]+)", line (\d+) in (\S+)', block):
        path, line, name = m.group(1), int(m.group(2)), m.group(3)
        if path == "analysis.py":
            src = code.splitlines()[line - 1] if 0 < line <= len(code.splitlines()) else ""
        elif ws and os.path.normcase(os.path.realpath(path)).startswith(ws + os.sep):
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    lines = f.read().splitlines()
                src = lines[line - 1] if 0 < line <= len(lines) else ""
            except OSError:
                src = ""
            path = os.path.relpath(path, workspace)
        else:
            continue
        frames.append([f'  File "{path}", line {line}, in {name}', f"    {src.strip()}"])
    return [ln for fr in reversed(frames[:4]) for ln in fr]


def run(payload: dict, timeout: float = 30.0) -> dict:
    """payload: code, level (Session.level_data), workspace. The result: output, or error + where
    (the model's frames of the traceback) + output (what it printed before)."""
    ctx = _ctx()
    fd, spill = tempfile.mkstemp(prefix="arc3_py_", suffix=".out")
    os.close(fd)
    deadline = time.time() + timeout
    payload = {**payload, "spill": spill, "dump_at": deadline - 1.5}
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_worker, args=(child, payload), daemon=True)
    proc.start()
    child.close()
    try:
        if parent.poll(max(0.0, deadline - time.time())):
            return parent.recv()
        where = _stuck_where(spill + ".tb", payload["code"], payload.get("workspace"))
        return {
            "error": f"timed out after {timeout:.0f}s (infinite loop or too slow?)"
            + ("; it was running:" if where else ""),
            "where": where,
            "output": _read_spill(spill),
        }
    except EOFError:  # (the process ended without a result - v13: own searches killed at ~29 s,
        # "exit code None" and nothing of what they printed)
        proc.join(2)
        killed = proc.exitcode is not None and proc.exitcode < 0
        where = _stuck_where(spill + ".tb", payload["code"], payload.get("workspace"))
        return {
            "error": f"sandbox process died (exit code {proc.exitcode})"
            + (" - killed, probably out of memory: keep searches small" if killed else "")
            + ("; it was running:" if where else ""),
            "where": where,
            "output": _read_spill(spill),
        }
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(5)
        for p in (spill, spill + ".tb"):
            with contextlib.suppress(OSError):
                os.remove(p)
