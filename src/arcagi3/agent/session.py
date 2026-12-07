"""One game being played: the real environment, the LLM's workspace (notes.md, its code) and the
tools."""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
import re
import shutil
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from arcengine import GameState

from arcagi3.agent import sandbox
from arcagi3.agent.prompts import PREIMPORTED, level_intro
from arcagi3.model.core import RESET, Action, Event, core_diff
from arcagi3.model.history import ActionRejected, Recorder
from arcagi3.model.hud import Bar, BarTracker, bar_lines, bar_mask, is_bar
from arcagi3.perception import crop_text
from arcagi3.perception.diff import hex_color, view_shift
from arcagi3.perception.image import FRAME_STYLE, frame_data_url
from arcagi3.perception.scene import Scene, Words

CHANGED_CELLS = 16  # a change report lists the exact cells up to this many


def _transitions(before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> str:
    """All colour changes of the masked cells, commonest first, e.g. "5->9 x24, 9->2 x24". (The
    top 4 and "..." hid changes in 40% of reports to save ~30 chars: random play in 25 games,
    1,366 actions over 16 cells: median 4 pairs, p99 20, max 24 = 223 chars; 16 colours bound
    it at 240 pairs.)"""
    pairs = Counter(zip(before[mask].tolist(), after[mask].tolist(), strict=True)).most_common()
    return ", ".join(f"{hex_color(p)}->{hex_color(q)} x{n}" for (p, q), n in pairs)


def _cells_text(mask: np.ndarray, before: np.ndarray, after: np.ndarray, listed: bool) -> str:
    """Count and box; listed: the cells with their colours (up to CHANGED_CELLS), else the colour
    changes - over 16 cells the report had no colours at all (81% of board changes; g50t's key
    evidence, 24 cells turning a new colour, was "48 cells changed"; 2026-10-02). Hex, as in look
    (the cells were decimal: 11->3 next to b elsewhere)."""
    rows, cols = np.nonzero(mask)
    text = f"{len(rows)} cells changed (rows {rows.min()}-{rows.max()}, cols {cols.min()}-{cols.max()})"
    if not listed:
        return text
    if len(rows) <= CHANGED_CELLS:
        return f"{text}: " + ", ".join(
            f"({r},{c}) {hex_color(int(before[r, c]))}->{hex_color(int(after[r, c]))}"
            for r, c in zip(rows.tolist(), cols.tolist(), strict=True)
        )
    return f"{text}: {_transitions(before, after, mask)}"


def change_parts(
    before: np.ndarray,
    after: np.ndarray,
    seen: set | None = None,
    bars: list[Bar] = (),
    known: list[Bar] | None = None,
) -> tuple[str, list[str]]:
    """What an action changed, as exact facts: (the board's changes, a line per HUD bar). The board:
    count, bounding box, the cells or their colour changes; a colour new on the board (seen: the
    colours this level's board showed so far - a colour that comes and goes is new once; frame to
    frame it was noted on 7-22% of actions; by default the before frame's); a shift of the whole
    view (scrolling). The HUD's bars (hud.py: the step budget along an edge) by their cell counts.
    Every other change is on the board, also at the frame's edge (the fixed 3-cell border band
    hid moves, lives and counters there). bars: the bars this action changed; known: all the
    game's bars (default: bars) - their colours are no new colour on the board, also on an action
    that did not move them (m0r0's bar moves every 2-3 actions)."""
    before, after = np.asarray(before), np.asarray(after)
    hud = bar_mask(bars, before.shape)
    hud_all = hud | bar_mask(list(known or ()), before.shape)
    lines = bar_lines(bars, before, after, hex_color)
    board = (before != after) & ~hud
    if not board.any():
        return ("no change on the board" if bars else "no change"), lines
    shift = view_shift(before, after)
    if shift is None:
        text = _cells_text(board, before, after, listed=True)
    else:
        dy, dx, shifted = shift
        rest = core_diff(shifted, after)[0] & ~hud  # (view_shift leaves the outer band as it was)
        text = (
            f"{int(board.sum())} cells changed: the whole view moved by ({dy:+d},{dx:+d}) (scrolling:"
            f" what was at (r, c) is now at (r{dy:+d}, c{dx:+d})); apart from that and the newly "
            "shown edge: "
            + (_cells_text(rest, shifted, after, listed=True) if rest.any() else "no change")
        )
    seen = set(np.unique(before[~hud_all]).tolist()) if seen is None else seen
    new = sorted(set(np.unique(after[~hud_all]).tolist()) - seen)
    if new:  # (where: a colour new only in a corner counter is then seen as such - ~16 answers
        # called the note noise once the edge counted as board; nothing is left out by position)
        where = []
        for c in new:
            rows, cols = np.nonzero((after == c) & ~hud_all)
            if len(rows) <= 4:  # (a few cells: where they are, not a box over the frame)
                box = ", ".join(
                    f"({r},{k})" for r, k in zip(rows.tolist(), cols.tolist(), strict=True)
                )
            else:
                box = f"rows {rows.min()}-{rows.max()}, cols {cols.min()}-{cols.max()}"
            where.append(f"{hex_color(c)} ({box})")
        text += f"; new colour on the board: {', '.join(where)}"
    return text, lines


def change_text(
    before: np.ndarray, after: np.ndarray, seen: set | None = None, bars: list[Bar] = ()
) -> str:
    """change_parts as the act report shows it: the board's changes, then each bar on its own line."""
    text, lines = change_parts(before, after, seen, bars)
    return text + "".join(f"\n    {line}" for line in lines)


def board_key(grid: np.ndarray, hud: np.ndarray | None = None) -> bytes:
    """The board without the HUD's bars (hud: their cells; the step bar changes on every action)."""
    board = np.array(grid, dtype=np.int16)
    if hud is not None:
        board[hud] = -1
    return hashlib.blake2b(board.tobytes(), digest_size=16).digest()


# what the board's objects did (perception/scene.py: each named by a letter for the level), at the
# end of the act tool's description; a level's intro and look list them (v43, 2026-10-22)
OBJECTS_SENTENCE = (
    ' Each action that changed the board also gets an "objects:" line: what the harness takes for '
    "the board's objects did, each by its name for the level - a letter that stays with it - and "
    'what it looks like now, at frame pixels: "green square A moved by (+0,-3) to (42,45)", '
    '"D, E changed (d->c x6 each)" (the colour changes of their cells), "new: red dot F at '
    '(10,12) 3x3", "blue bar C disappeared from (8,0)"; a level\'s intro and look list the '
    "objects with their places (top-left pixel, size). It groups cells by colour and connection - "
    "a rule of thumb that can be wrong (two touching objects as one, one object drawn in separate "
    "parts) - so trust the frame over it."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "act",
            "description": 'Play game actions, e.g. ["ACTION1", "ACTION6 12 30", "RESET"]. The result starts with the current level ("Level 2 of 7:"), then reports what changed after each action (#k = its number on this level, as in python\'s frames[k]): the changed cells and their colour changes (hex), a colour the board shows for the first time on this level, a shift of the whole view (scrolling), a board back to how it was before the previous action or at the start of the level; and at the end of the result, what the harness takes for HUD bars along an edge of the frame (often the action budget - some are progress or other gauges, and one may move only once in several actions), with their cells by colour in order and their change over the actions of this call, e.g. "HUD bar, row 63, cols 0-63 (64 cells, left to right): 5 x23, 4 x41; over the 5 actions of this call: 4->5 x3" - the harness finds bars by a rule of thumb that can be wrong (miss a bar, or take part of the board for one), so trust the frame over it. Every other change, also at the edge of the frame, is reported as a change on the board. An action that leaves the board as it was is reported as what happened, never why (the harness cannot know: a wall, an invalid target...): only the HUD bar moved, nothing visible happened (no animation, not even the HUD bar), or no lasting change (an animation changed the board, then it was back as before - e.g. a refused move; anims[k] has its frames). A batch stops early after a level-up, a game over, or an action that is not available (the actions after it are not played); or the same action changing nothing on the board twice in a row (a single action that changes nothing does not stop it).'
            + OBJECTS_SENTENCE,
            "parameters": {
                "type": "object",
                "properties": {
                    "actions": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["actions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "look",
            "description": "Exact colour values (hex digits) of a region - rows r0-r1, cols c0-c1, inclusive - of the current frame, or of the frame after action #step of this level, each row as its number, then groups of 4 cells, each after its first column, e.g. '44: @28 5553 @32 eeee'. No region = the whole frame.",
            "parameters": {
                "type": "object",
                "properties": {
                    "r0": {"type": "integer"},
                    "c0": {"type": "integer"},
                    "r1": {"type": "integer"},
                    "c1": {"type": "integer"},
                    "step": {
                        "type": "integer",
                        "description": "the frame after action #step of this level (0 = its first frame); default: the current frame",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Free analysis and search in code over this level's frames (earlier levels are not kept). Pre-imported (no import needed): "
            + PREIMPORTED
            + ". Variables: grid = the current frame, a 64x64 numpy int array of colours 0-15 (not RGB; grid[r, c]; iterating it gives rows); frames = a list: frames[k] = the frame after action #k (frames[0] = this level's first frame); actions[k] = action #k (actions[0] = 'START'); anims = a dict: anims[k] = all frames of action #k's animation (only actions that played one). completed = a list over the completed levels: completed[k] = (the first frame of level k+1, the board at the moment it was completed) and completed_frames[k] = every frame of the action that completed it (some games animate the win, so completed[k][1] can be the animation's end) - the only frames of earlier levels that are kept. Helpers that print (they return None): show(x, r0, c0, r1, c1) prints a region (inclusive), one hex digit per cell, each row as '44: @28 5553 @32 eeee @36 e555' (the row, then each group of 4 cells after its first column); runs(x, r0, c0, r1, c1, bg=None) prints each row's runs of one colour with exact columns, e.g. '11: 18-22 0, 23-27 b' (bg: a colour to leave out; x may be one row); colors(x, r0, c0, r1, c1) prints per colour: count, rows, cols, parts. In these x is a frame (default grid), a bool mask (# .), cells [(r, c)] or an object, and no region = all of it (an object: its bounding box). timeline(seq, start=0) prints what changed from frame to frame of a list of frames (anims[k], or frames[a:b] with start=a). Helpers that return a value: objects(grid, colors=None) -> [Obj(color, row, col, height, width, center, bbox=(r0, c0, r1, c1), cells)] (4-connected same-colour parts of up to 255 cells, bigger ones are background; colors: only these), components(grid) -> the same without the size limit, changes(before, after) -> what changed between two frames, as text (a str: print it; falsy if nothing changed): the changed cells in regions (bounding box, count, colour transitions) and what the objects did (moved / recolored / resized / appeared / disappeared); details: .count, .bbox, .regions (each .bbox, .count, .cells = [(r, c, before, after)]), .moved, .appeared, .disappeared; cells_of(grid, color) -> [(r, c)]. Print compact results. Each call runs in a new process: nothing from earlier calls exists (variables, functions, imports) - keep what you reuse in .py files and import it in each call that uses it (write solver.py first, then from solver import solve); files persist. Your .py files have the pre-imported modules, variables and helpers above too; functions from your other files must be imported there as well. Only your workspace is accessible (the game's code is not); 30 s limit.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file of your workspace, with line numbers (offset, limit: only "
            "limit lines from line offset).",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file in your workspace (append=true: add content at its end instead). The workspace is kept for the whole game, across levels.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "content": {"type": "string"},
                    "append": {"type": "boolean"},
                },
                "required": ["file_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace one exact snippet of a file in your workspace: old_string must occur exactly once (include enough surrounding text to make it unique).",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["file_path", "old_string", "new_string"],
            },
        },
    },
    # the 2nd harness's notes tool, backed by notes.md. Models append whole entries (a level's
    # findings, its solution; median 775 characters) and use the sections only when they rewrite
    # the notes: add goes to a Log at the end (it landed under Plan before)
    {
        "type": "function",
        "function": {
            "name": "notes",
            "description": "Your notes (notes.md): when the context fills up, your older messages and reasoning are dropped - your notes and files are kept, and the notes are shown to you again. add: append an entry to the Log as soon as you learn something (what an action does, a rule you confirmed, a failed idea, how you solved a level). text: rewrite all notes, consolidating the Log into the sections Actions / Objects & HUD / Goal (hypotheses, tested yes/no) / Failed ideas / Plan. It can go in the same turn as your other tool calls.",
            "parameters": {
                "type": "object",
                "properties": {
                    "add": {"type": "string", "description": "an entry to append to the Log"},
                    "text": {"type": "string", "description": "all notes, replacing them"},
                },
            },
        },
    },
]
# (Session objects False) the act tool without OBJECTS_SENTENCE
TOOLS_NO_OBJECTS = copy.deepcopy(TOOLS)
TOOLS_NO_OBJECTS[0]["function"]["description"] = TOOLS[0]["function"]["description"].removesuffix(
    OBJECTS_SENTENCE
)

NOTES_FILE = "notes.md"
LOG = "## Log"
NOTES_TEMPLATE = f"""\
# Notes (shown to you again whenever old messages are dropped)
## Actions
## Objects & HUD
## Goal (hypotheses, tested yes/no)
## Failed ideas
## Plan
{LOG}
"""
FILE_MAX = 200_000  # characters a file tool writes
FILES_SHOWN = 60  # files named in a file list

_PATH_ALIASES = {"path": "file_path", "filename": "file_path", "absolute_path": "file_path"}
ARG_ALIASES = {  # argument names models use by mistake -> the real one (else a wasted call)
    "python": {  # (content: 4 calls in v13)
        "command": "code",
        "script": "code",
        "source": "code",
        "program": "code",
        "content": "code",
    },
    "read_file": _PATH_ALIASES,
    "write_file": {**_PATH_ALIASES, "text": "content", "file_text": "content"},
    "edit_file": {  # (content: 6 of 480 edit_file calls in 150 games passed the new text so)
        **_PATH_ALIASES,
        "old_str": "old_string",
        "old_text": "old_string",
        "new_str": "new_string",
        "new_text": "new_string",
        "content": "new_string",
    },
    "notes": {
        "content": "text",
        "notes": "text",
        "note": "add",
        "entry": "add",
        "finding": "add",
        "append": "add",
    },
}
TOOL_PARAMS = {t["function"]["name"]: set(t["function"]["parameters"]["properties"]) for t in TOOLS}


def _unwrap(name: str, args):
    """Arguments a model sent JSON-encoded in a string - under one key, or as the whole arguments -
    as the object they encode, its empty values left out. ({"notes": "{\"add\": ...}"} in ~5% of
    notes calls, 2026-11-02 runs: through the notes -> text alias an entry to append rewrote all of
    notes.md with the raw JSON.)"""
    known = TOOL_PARAMS.get(name, set()) | set(ARG_ALIASES.get(name, {}))

    def encoded(v):
        if not isinstance(v, str) or not v.lstrip().startswith("{"):
            return None
        try:
            d = json.loads(v)
        except ValueError:
            return None
        return d if isinstance(d, dict) and d and d.keys() <= known else None

    d = encoded(args)
    if d is None and isinstance(args, dict) and len(args) == 1:
        d = encoded(next(iter(args.values())))
    if d is None:
        return args
    return {k: v for k, v in d.items() if v not in ("", None)}


ACTION_RE = re.compile(
    r"^\s*(RESET|ACTION([1-7])|CLICK)\b[\s,@(]*(-?\d+)?[\s,]*(-?\d+)?", re.IGNORECASE
)
MAX_OUT = 6000
# an act result: a batch over this loses its middle reports (_fit_reports). At 6,000 it cut 13 of
# 2,878 act calls (0.5%, 386 reports, batches of 35+ actions); a cap still bounds a 100-action
# batch (30-60k chars uncut)
ACT_MAX_OUT = 12_000


def parse_action(text: str) -> Action:
    m = ACTION_RE.match(str(text))
    if not m:
        raise ValueError(f"cannot parse action {text!r}; use e.g. ACTION1, ACTION6 12 30, RESET")
    name = m.group(1).upper()
    if name == "RESET":
        return RESET
    aid = 6 if name == "CLICK" else int(m.group(2))
    if aid == 6:
        if m.group(3) is None or m.group(4) is None:
            raise ValueError(f"{text!r}: a click needs a row and a column, e.g. ACTION6 12 30")
        return Action(6, int(m.group(3)), int(m.group(4)))
    return Action(aid)


def _signature(node: ast.AST, width: int = 48) -> str:
    """A function as name(args) for the file list, a class as its name: models called their own
    functions with wrong arguments (~40 TypeErrors / unpack errors) and the list named them only."""
    if isinstance(node, ast.ClassDef):
        return f"class {node.name}"
    args = ast.unparse(node.args)
    return f"def {node.name}({args if len(args) <= width else args[: width - 3] + '...'})"


def _fit_reports(lines: list[str], limit: int, keep: int = 3) -> list[str]:
    """A long batch: the middle actions' reports go, the first and last `keep` and whatever
    follows them stay (clip() cuts the middle of the text: in text-frame mode a level-up's line,
    before its long intro, went with it)."""
    if len("\n".join(lines)) <= limit:
        return lines
    idx = [i for i, line in enumerate(lines) if line.startswith("#")]
    if len(idx) <= 2 * keep:
        return lines
    first, last = idx[keep], idx[-keep - 1]
    a, b = lines[first].split(" ", 1)[0], lines[last].split(" ", 1)[0]
    cut = (
        f"{a}-{b}: {last - first + 1} reports cut (a long result); in python, "
        "changes(frames[k - 1], frames[k]) gives action #k's"
    )
    return lines[:first] + [cut] + lines[last + 1 :]


def clip(text: str, n: int = MAX_OUT) -> str:
    """Cut from the middle: the start (what happened first) and the end (level-ups) both
    matter."""
    if len(text) <= n:
        return text
    head, tail = n // 3, n - n // 3
    return text[:head] + f"\n... [{len(text) - n} chars cut] ...\n" + text[-tail:]


@dataclass
class Session:
    """The frames are images (the level's first frame and the frame after every act call; exact
    pixels stay text: look with a region, python), the board's objects are named (perception/
    scene.py: listed in a level's intro and look, what they did on an "objects:" line under each
    action), and the model keeps notes.md with the notes tool."""

    env: object
    game_id: str
    max_actions: int = 100_000  # (a safety net only)
    timeout: float = 30.0  # seconds per python call
    recorder: Recorder = field(init=False)
    tool_seconds: float = 0.0
    vision_scale: int = 15  # image pixels per grid cell (perception.image FRAME_STYLE)
    pending_images: list = field(default_factory=list)  # attached to the tool result
    # put before the next tool result's text (my_agent's keepalive: a RESET while the game waited)
    pending_note: str = ""
    # the game's files (notes.md, the model's code), kept for the whole game; None: a new temp dir
    workspace: Path | None = None
    # (cluster runs) once the game is over, the loop asks one more question: the model's view of
    # the harness (analysis/feedback.py)
    final_feedback: bool = False
    # the objects by name: listed in a level's intro, the state message and look, an "objects:" line
    # under each action, OBJECTS_SENTENCE in the act tool (False: none of it - run_agent --no-objects)
    objects: bool = True
    # (board_key, board colours) of this level's frames (frames[k] -> _boards[k]): _level_boards
    _boards: list = field(default_factory=list, init=False, repr=False)
    _boards_first: int = field(default=-1, init=False, repr=False)
    _boards_hud: tuple = field(default=(), init=False, repr=False)  # (the bars they leave out)
    # the HUD's bars (hud.py: the step budget along an edge), kept while they stay bars
    _hud: BarTracker = field(default_factory=BarTracker, init=False, repr=False)
    _scene: Scene | None = field(default=None, init=False, repr=False)
    _scene_start: Scene | None = field(
        default=None, init=False, repr=False
    )  # (a RESET: back to it)
    # (level restarts, loop.py) the history index of the current attempt's first action: the level's
    # action numbers and python's frames count from there
    _attempt_first: int = field(default=0, init=False, repr=False)

    def __post_init__(self):
        self.recorder = Recorder(self.env)
        if self.workspace is None:
            self.workspace = Path(tempfile.mkdtemp(prefix=f"arc3_{self.game_id}_"))
        self.workspace = Path(self.workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        notes = self.workspace / NOTES_FILE
        if not notes.exists():
            notes.write_text(NOTES_TEMPLATE, encoding="utf-8")

    @property
    def notes_text(self) -> str:
        """notes.md - the harness shows it again whenever old messages are dropped."""
        try:
            return (self.workspace / NOTES_FILE).read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def files_text(self) -> str:
        """The workspace, one file per line; a .py file with its classes and functions as Python
        writes them (class Board, def bfs(start, goal)) - the shape of pydoc, stubs and coding
        agents' repo maps."""
        out = []
        for p in sorted(self.workspace.rglob("*")):
            rel = p.relative_to(self.workspace).as_posix()
            if not p.is_file() or "__pycache__" in rel or rel.startswith("."):
                continue
            line = rel
            if p.suffix == ".py":
                try:
                    tree = ast.parse(p.read_text(encoding="utf-8"))
                    names = [
                        _signature(n)
                        for n in tree.body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    ]
                    if names:
                        line += f": {', '.join(names[:8])}{', ...' if len(names) > 8 else ''}"
                except (SyntaxError, ValueError, OSError):
                    line += " (syntax error)"
            elif p.suffix not in (".md", ".txt"):
                line += f" ({max(1, p.stat().st_size // 1024)} KB)"
            out.append(line)
        if not out:
            return "Your files: (none)"
        more = [f"- ... {len(out) - FILES_SHOWN} more"] if len(out) > FILES_SHOWN else []
        return "\n".join(["Your files:", *(f"- {x}" for x in out[:FILES_SHOWN]), *more])

    # ---- state --------------------------------------------------------------------------
    @property
    def obs(self):
        return self.recorder.obs

    @property
    def level(self) -> int:
        return self.obs.levels_completed

    @property
    def n_levels(self) -> int:
        return self.obs.win_levels

    @property
    def won(self) -> bool:
        return self.obs.state == GameState.WIN

    @property
    def n_actions(self) -> int:
        return len(self.recorder.history.steps)

    def level_first(self) -> int:
        """Index in the history of this level's first action (earlier ones are earlier levels) -
        after a level restart, of the restarted attempt's first action."""
        steps = self.recorder.history.steps
        first = next(
            (i + 1 for i in range(len(steps) - 1, -1, -1) if steps[i].event == Event.LEVEL_UP), 0
        )
        return max(first, self._attempt_first)

    def level_actions(self) -> int:
        return self.n_actions - self.level_first()

    def snapshot(self) -> dict:
        """What a level restart (loop.py LEVEL RESTARTS) brings back, taken at the level's start:
        every file and folder of the workspace (notes.md, the model's code and data) and the
        trackers of what the model is told (the HUD's bars, the scene's named objects). The game
        itself comes back by its RESET, python keeps nothing between calls, and what was spent
        (actions, tokens, time) stays spent."""
        paths = sorted(self.workspace.rglob("*"))
        return {
            "files": {self._rel(p): p.read_bytes() for p in paths if p.is_file()},
            "dirs": [self._rel(p) for p in paths if p.is_dir()],
            "hud": copy.deepcopy(self._hud),
            "scene_start": copy.deepcopy(self._scene_start),
        }

    def restart_level(self, snap: dict) -> bool | None:
        """Back to the start of the current level (loop.py LEVEL RESTARTS): the game's RESET - not on
        an untouched level, where the engine would restart the whole game - then the workspace and
        the trackers as in snap (snapshot), and the level's action numbers and python's frames counted
        from here. Whether a RESET was played; None: the RESET was refused and nothing changed."""
        played = False
        if not self._level_untouched():
            try:
                self.recorder.step(RESET)
            except ActionRejected:
                return None
            played = True
        files, dirs = snap["files"], set(snap["dirs"])
        for p in sorted(self.workspace.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            rel = self._rel(p)
            if p.is_symlink() or p.is_file():
                if rel not in files:
                    p.unlink()
            elif p.is_dir() and rel not in dirs:
                shutil.rmtree(p)
        for rel in snap["dirs"]:
            (self.workspace / rel).mkdir(parents=True, exist_ok=True)
        for rel, data in files.items():
            q = self.workspace / rel
            if not q.is_file() or q.read_bytes() != data:
                q.write_bytes(data)
        self._attempt_first = self.n_actions
        self._hud = copy.deepcopy(snap["hud"])
        self._scene_start = copy.deepcopy(snap["scene_start"])
        self._scene = copy.deepcopy(snap["scene_start"])
        self._boards, self._boards_first, self._boards_hud = [], -1, ()
        self.pending_images, self.pending_note = [], ""
        return played

    def _level_untouched(self) -> bool:
        """No action on this level since its start or its last RESET."""
        steps = self.recorder.history.steps[self.level_first() :]
        return not steps or steps[-1].action.id == 0

    def level_frames(self) -> list[np.ndarray]:
        """This level's frames: [0] = its first frame, [k] = after its action #k."""
        hist, first = self.recorder.history, self.level_first()
        start = hist.steps[first - 1].grid if first else hist.start_grid
        return [start] + [s.grid for s in hist.steps[first:]]

    def level_data(self) -> dict:
        """What the python tool sees: the current level only."""
        steps = self.recorder.history.steps[self.level_first() :]
        return {
            "level": self.level,
            "frames": self.level_frames(),
            # actions[k] = action #k, as frames[k] / anims[k] / the reports (0-based: off-by-one bugs)
            "actions": ["START"] + [str(s.action) for s in steps],
            "anims": {k: s.frames for k, s in enumerate(steps, 1) if s.frames},
            # the completed levels' first and final boards: the only frames of earlier levels kept
            "completed": self.completed_levels(),
            "completed_frames": self.completed_frames(),
        }

    def completed_levels(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """(first frame, the board at the moment it was completed) of each completed level -
        python's completed. The completed board is the level-up step's (Step.solved; a level-up
        without a frame of it is left out)."""
        hist = self.recorder.history
        out, first = [], hist.start_grid
        for st in hist.steps:
            if st.event == Event.LEVEL_UP:
                if st.solved is not None:
                    out.append((np.asarray(first), np.asarray(st.solved)))
                first = st.grid
        return out

    def completed_frames(self) -> list[list[np.ndarray]]:
        """For each entry of completed_levels(): every frame of the completed level in its level-up
        step (repeats dropped) - python's completed_frames. The board at the completion is among
        them when the game animates its win before the switch (tr87, r11l: completed[k][1] is the
        animation's end there)."""
        return [
            [np.asarray(f, dtype=np.int8) for f in (st.solved_frames or [st.solved])]
            for st in self.recorder.history.steps
            if st.event == Event.LEVEL_UP and st.solved is not None
        ]

    def intro(self) -> str:
        return self._level_intro(self.recorder.grid)

    def intro_images(self) -> list[str]:
        return [self._image(self.recorder.grid)]

    def summary_intro(self) -> str:
        """The level intro for the trim summary: the current frame and the level's action count."""
        return self._level_intro(self.recorder.grid, actions_so_far=self.level_actions())

    def _split(self, before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, list[Bar]]:
        """(the board's changed cells, the HUD bars that changed - hud.BarTracker)."""
        bars = self._hud.update(before, after, new=view_shift(before, after) is None)
        diff = np.asarray(before) != np.asarray(after)
        return diff & ~bar_mask(bars, diff.shape), bars

    def _still(self, before: np.ndarray, st, bars: list[Bar]) -> tuple[str, str]:
        """(the report, a short label) of an action that left the board as it was - what happened,
        never why (the game gives no reason or legality flag): an animation that changed the board
        and came back (a refused move, a flash), only the HUD bar moved, or nothing visible at all
        (said only when the game has a bar: without one, 'no change' is all it can say). Facts
        only - 'the game took / ignored it' was dropped: a bar can move every 2nd action, an action
        can change only hidden state (a hidden game need not draw its budget like the public ones). Random play, 1,956 such actions in 25 games: 862 only the bar, 553
        nothing, 377 came back, 164 an animation that changed nothing; in 8 games a no-op could be
        charged or not - the models' top complaint after the HUD (~110 of 150 answers)."""
        before = np.asarray(before)
        hud = bar_mask(list(self._hud.bars), before.shape)
        if st.n_frames > 1 and st.frames:
            moved, top = np.zeros(before.shape, bool), 0
            for f in st.frames[:-1]:
                d = (np.asarray(f) != before) & ~hud
                moved |= d
                top = max(top, int(d.sum()))
            if top:
                rows, cols = np.nonzero(moved)
                text = (
                    f"no lasting change: during its {st.n_frames}-frame animation up to {top} cells "
                    f"changed (rows {rows.min()}-{rows.max()}, cols {cols.min()}-{cols.max()}), then "
                    "the board was back as before"
                )
                return text, "an animation that came back"
            return (
                f"no change on the board (its {st.n_frames}-frame animation changed nothing on it)",
                "an animation that changed nothing",
            )
        if bars:
            return (
                "no change on the board; only the HUD bar moved",
                "only the HUD bar moved",
            )
        if self._hud.bars:
            text = "nothing visible happened: no animation, the board and the HUD bar unchanged"
            return text, "nothing visible happened"
        return "no change (no animation)", "no change"

    def _report(
        self, before: np.ndarray, after: np.ndarray, action: Action, board, bars, still=None
    ) -> str:
        """The change report after an action's number and name. board, bars: the action's changes
        on the board and its HUD bars (_split); still: _still's, when the board is as it was."""
        boards = self._level_boards()  # (key, colours) of frames[0..num]
        seen = set().union(*(c for _, c in boards[:-1]))
        text, _ = change_parts(before, after, seen, bars, list(self._hud.bars))
        if still is not None:
            text = still[0]
        n, cur = len(boards) - 1, boards[-1][0]  # n = this action's number
        if action.id != 0 and board.any() and n >= 2:
            # (only these two: "as after #j" for any earlier frame was on 13% of actions, 83% of
            # them back-and-forth moves and toggles - noise; 2026-10-02 v4 pair)
            if boards[n - 2][0] == cur:
                text += f"; the board is back to how it was before #{n - 1}"
            elif boards[0][0] == cur:
                text += "; the board is back at this level's start"
        return ": " + text  # (the HUD bars: once at the end of the act result, _bar_status)

    def _bar_status(self, base: np.ndarray, n: int, after: str | None) -> list[str]:
        """The known HUD bars at the end of an act call: their cells now, their
        change over the call's actions (since a RESET in it; after a game over: the restarted
        level) and which of them moved it, and its cells moved over the actions since the level
        (re)started - from the level's frames, counting only cells that went the bar's way (a
        refill is no cost). Once per call, not after each action: a bar moving every 2-4 actions
        left gaps that models read as free actions or a lost bar, and the per-action line repeated
        ~380x in one long ls20 batch (feedback round 2). The per-call total alone was read as
        "free" ("no change over 2 actions") and its cells as actions ("23 cells = 23 actions") -
        the actions that moved it and the level's rate say what an action costs (round 3,
        2026-10-05). None after a level-up: its intro follows."""
        if not self._hud.bars or after == "level up":
            return []
        now = np.asarray(self.recorder.grid)
        self._hud.check(now)  # (only bars still made of their two colours)
        bars = [b for b in self._hud.bars if is_bar(b, now, now)]
        frames = self.level_frames()  # [k] = after this level's action #k
        steps = self.recorder.history.steps[self.level_first() :]
        start = max((k for k, st in enumerate(steps, 1) if st.action.id == 0), default=0)
        last = len(frames) - 1

        def moved(b: Bar, k: int) -> int:  # cells action #k moved the bar's way
            f, t = self._hud.bars[b]
            prev, cur = b.cells(np.asarray(frames[k - 1])), b.cells(np.asarray(frames[k]))
            return int(((prev == f) & (cur == t)).sum())

        def extra(b: Bar) -> str:
            text = ""
            at = [k for k in range(max(start, last - n) + 1, last + 1) if moved(b, k)]
            if at and n:
                shown = ", ".join(f"#{k}" for k in at[:8]) + (", ..." if len(at) > 8 else "")
                text += f" (at {shown})"
            acts = last - start
            if acts and acts != n:  # (the call is the whole level so far: said already)
                cells = sum(moved(b, k) for k in range(start + 1, last + 1))
                since = "since the level restarted" if start else "on this level so far"
                text += (
                    f"; {since}: {cells} cell{'s' if cells != 1 else ''} over {acts} "
                    f"action{'s' if acts != 1 else ''}"
                )
            return text

        s = "s" if n != 1 else ""
        if after == "game over":
            label, note = None, "the level restarted after the game over"
        elif after == "reset":
            label = f"since the RESET ({n} action{s})" if n else None
            note = None if n else "just after the RESET"
        else:
            label, note = f"over the {n} action{s} of this call", None
        return bar_lines(bars, base, now, hex_color, label, note, extra) if bars else []

    def _level_boards(self) -> list[tuple[bytes, frozenset]]:
        """board_key and board colours of this level's frames, cached: an action that undid the
        previous one (lf52: a batch [up, down] moved a box up and back - read as a "nudge"), a board
        back at the level's start, colours the level's board has not shown before (2026-10-02)."""
        first = self.level_first()
        bars = tuple(self._hud.bars)
        if first != self._boards_first or bars != self._boards_hud:  # (a new bar: all again)
            self._boards, self._boards_first, self._boards_hud = [], first, bars
        frames = self.level_frames()
        hud = bar_mask(list(bars), np.asarray(frames[0]).shape)
        self._boards += [
            (board_key(f, hud), frozenset(np.unique(np.asarray(f)[~hud]).tolist()))
            for f in frames[len(self._boards) :]
        ]
        return self._boards

    def _level_intro(self, grid, actions_so_far: int | None = None) -> str:
        text = level_intro(
            self.level,
            self.n_levels,
            self.recorder.available,
            self.vision_scale,
            actions_so_far=actions_so_far,
        )
        if not self.objects:  # (no scene: no objects lines anywhere)
            return text
        if actions_so_far is None or self._scene is None:  # (a level's start: its scene)
            self._scene = Scene(np.asarray(grid), hud=self._hud_mask(grid))
            self._scene_start = copy.deepcopy(self._scene)
        return f"{text}\n{self._objects_list()}"

    def _hud_mask(self, grid) -> np.ndarray:
        return bar_mask(list(self._hud.bars), np.asarray(grid).shape)

    def _objects_list(self) -> str:
        return (
            "objects (name, top-left pixel (row,col), size in pixels): "
            f"{Words(self._scene).listing()}"
        )

    def _scene_line(self, after: np.ndarray, reset: bool = False) -> str:
        """'\\n    objects: green square A moved by (+0,-3) to (42,45); ...' - what the scene's
        objects did in this step ('' when nothing). reset: a RESET / restart - back to the level's
        start scene when the frame is its first one (names kept), else its changes."""
        if self._scene is None:
            return ""
        after = np.asarray(after)
        start = self._scene_start
        if reset and start is not None and np.array_equal(start.frame, after):
            self._scene = copy.deepcopy(start)
            return ""
        events = self._scene.update(after, hud=self._hud_mask(after))
        text = Words(self._scene).events_text(events)
        return f"\n    objects: {text}" if text else ""

    def _image(self, grid) -> str:
        return frame_data_url(grid, scale=self.vision_scale, **FRAME_STYLE)

    # ---- tools --------------------------------------------------------------------------
    @property
    def tools(self) -> list[dict]:
        return TOOLS if self.objects else TOOLS_NO_OBJECTS

    def call(self, name: str, args: dict) -> str:
        t0 = time.perf_counter()
        args = _unwrap(name, args)
        aliases = ARG_ALIASES.get(name, {})
        if isinstance(args, dict) and aliases.keys() & args.keys():
            args = dict(args)
            for alias, real in aliases.items():
                if alias in args:
                    args.setdefault(real, args.pop(alias))
        try:
            fn = {
                "act": self.act,
                "look": self.look,
                "python": self.python,
                "read_file": self.read_file,
                "write_file": self.write_file,
                "edit_file": self.edit_file,
                "notes": self.notes,
            }.get(name)
            if fn is None:  # (the tools by name: 'write', 'code' were called once each)
                names = ", ".join(t["function"]["name"] for t in self.tools)
                return f"error: unknown tool {name!r} (the tools: {names})"
            params = inspect.signature(fn).parameters
            extra = [k for k in args if k not in params] if isinstance(args, dict) else []
            note = ""
            if extra and len(extra) < len(args):  # the real arguments are there (models added
                args = {k: v for k, v in args.items() if k in params}  # e.g. "description")
                note = f"(ignored argument(s) {', '.join(repr(k[:30]) for k in extra)})\n"
            return clip(note + fn(**args), ACT_MAX_OUT if name == "act" else MAX_OUT)
        except TypeError as e:
            return f"error: bad arguments for {name}: {e}"
        except ValueError as e:
            return f"error: {e}"
        except OSError as e:  # (a file tool's filesystem error, e.g. a name too long: the model can fix it)
            if name not in ("read_file", "write_file", "edit_file", "notes"):
                raise
            return f"error: {e}"
        finally:
            self.tool_seconds += time.perf_counter() - t0

    def act(self, actions) -> str:
        """Play a batch. It stops at a level-up, a game over or an illegal action (not available,
        a click outside the frame, refused by the server) - not at one that changes nothing: that
        stop (until 2026-10-02) cut 9% of batches, and in 11% of those the model re-sent the
        dropped actions, which worked (e.g. a click on an already selected piece)."""
        if isinstance(actions, str):
            actions = [actions]
        parsed = [a if isinstance(a, Action) else parse_action(a) for a in actions]
        if self.won:
            return "the game is already won"
        budget = self.max_actions - self.n_actions
        if budget <= 0:
            return "action budget exhausted"
        parsed = parsed[:budget]
        n_before = self.n_actions
        # (the level on every act result: in bp35 models took a camera scroll or a game over for
        # a level-up - 20 wrong "now level N" claims in 5 games, 14 in bp35; 2026-10-02)
        level_line = f"Level {self.level + 1} of {self.n_levels}:"
        lines = []
        shown = False  # a level-up / game over showed the new frame already
        idle = None  # the previous action, if it changed nothing on the board
        # (the HUD bar status at the end) its frame to compare with, actions since, and why it moved
        bar_base, bar_n, bar_after = self.recorder.grid.copy(), 0, None
        for i, a in enumerate(parsed):
            num = self.level_actions() + 1  # its number on this level, as in python's frames[num]
            rest = len(parsed) - i - 1
            stopped = (
                f"; the batch stopped: the {rest} action(s) after it not played" if rest else ""
            )
            if a.id not in (0, *self.recorder.available):
                names = ", ".join(f"ACTION{x}" for x in self.recorder.available if x)
                lines.append(
                    f"#{num} {a}: not available here (available: {names}); not played{stopped}"
                )
                break
            if a.id == 0 and self._level_untouched():
                # the engine restarts the WHOLE game on a RESET while the level's action count is
                # 0 (at its start, right after a reset) unless ONLY_RESET_LEVELS; competition mode
                # resets only the level, which changes nothing here (h5pyact dc22 lost 4 solved
                # levels to two RESETs in a row on the cluster)
                lines.append("RESET: the level is at its start already; not played")
                continue
            h, w = self.recorder.grid.shape
            if a.id == 6 and not (0 <= a.row < h and 0 <= a.col < w):
                # the competition gateway refuses these (HTTP 400); seen as image pixels read off
                # the frame image, e.g. ACTION6 164 108
                lines.append(
                    f"#{num} {a}: outside the frame (row 0-{h - 1}, col 0-{w - 1} are "
                    f"grid cells, not image pixels); not played{stopped}"
                )
                break
            before = self.recorder.grid.copy()
            try:
                st = self.recorder.step(a)
            except ActionRejected as e:
                lines.append(f"#{num} {a}: {e}; not played - the rest of the batch neither")
                break
            bar_n += 1
            if st.event == Event.LEVEL_UP:  # the old-vs-new-level diff is noise; the intro follows
                bar_after = "level up"
                lines.append(f"#{num} {a}: completed the level")
                lines.append(self._on_level_up())
                self._hud.check(self.recorder.grid)  # (a bar the new level does not draw goes)
                shown = True
                break
            anim = (
                f"\n    [animation: {st.n_frames} frames; frames in python: anims[{num}]]"
                if st.n_frames > 1
                else ""
            )
            board, bars = self._split(before, st.grid)
            still = None if board.any() else self._still(before, st, bars)
            objs = self._scene_line(st.grid, reset=a.id == 0)
            lines.append(
                f"#{num} {a}{self._report(before, st.grid, a, board, bars, still)}{objs}{anim}"
            )
            if a.id == 0:  # (a RESET refills the bar: its status counts from here)
                bar_base, bar_n, bar_after = st.grid.copy(), 0, "reset"
            if st.event == Event.GAME_OVER:
                try:
                    reset = self.recorder.step(RESET)
                except ActionRejected as e:
                    lines.append(f"GAME OVER (lost this attempt). Auto-RESET failed: {e}")
                    break
                self.pending_images.append(self._image(reset.grid))
                lines.append(
                    f"GAME OVER (lost this attempt). Auto-RESET (#{num + 1}) - the level restarts; "
                    "its first frame is attached as an image below"
                )
                bar_base, bar_n, bar_after = reset.grid.copy(), 0, "game over"
                self._scene_line(reset.grid, reset=True)
                shown = True
                break
            # the same action changing nothing twice in a row: the rest of a repeat ran into a
            # limit (s5i5: a click x10 on a bar at its end, 6 wasted steps of a step budget - 93
            # actions in one v4 run); a single no-op (a probe, a click on a selected piece) plays on
            unchanged = a.id != 0 and not board.any()
            if unchanged and idle == a and rest:
                lines.append(
                    f"stopped: #{num} {a} changed nothing on the board twice in a row ({still[1]}); "
                    f"the {rest} action(s) after it not played"
                )
                break
            idle = a if unchanged else None
        if self.n_actions > n_before:
            lines += self._bar_status(bar_base, bar_n, bar_after)
        if self.n_actions > n_before and not self.won and not shown:
            self.pending_images.append(self._image(self.recorder.grid))
            lines.append("current frame: attached as an image below")
        if not lines:
            return "no actions given"
        return "\n".join([level_line, *_fit_reports(lines, ACT_MAX_OUT - len(level_line) - 1)])

    def _on_level_up(self) -> str:
        if self.won:
            return "*** GAME WON - all levels complete ***"
        grid = self.recorder.grid
        self.pending_images.append(self._image(grid))
        # (a debrief: wrong explanations of a win became the next levels' rules)
        done = (
            f"*** LEVEL UP *** Level {self.level} is complete. Note in one line what completed "
            f"it (which action, in which state), then focus on level {self.level + 1}."
        )
        # (stalled levels: models carried the earlier levels' rules over and never tried what was
        # new - sp80's L-piece in 4 of 4 runs, ls20's colour blob, m0r0's mirroring; 2026-10-02)
        new_mechanic = (
            "This level probably introduces a new mechanic that is critical to solving it: the "
            "mechanics of the earlier levels alone are likely not enough. Look for what is new "
            "and test it."
        )
        # (models kept the old numbering and asked python for frames[138] of the new level: 22 of
        # 46 frame-index errors came right after a level-up, 2026-10-02)
        numbering = (
            "Action numbers restart: this level's first frame (below) is python's frames[0], "
            "your next action is #1 and frames[k] is the frame after action #k."
        )
        return "\n".join(
            [done, new_mechanic, numbering, self._level_intro(grid), self.files_text()]
        )

    def look(self, r0=None, c0=None, r1=None, c1=None, step=None) -> str:
        if step is None:
            grid, label = self.recorder.grid, "current frame"
        else:
            step, frames = int(step), self.level_frames()
            if not 0 <= step < len(frames):
                return f"error: step must be 0..{len(frames) - 1} (actions on this level)"
            grid = frames[step]
            label = f"frame after action #{step}" if step else "this level's first frame"
        if r0 is None:
            objs = ""
            if step is None and self._scene is not None:
                objs = f"\n{self._objects_list()}"
            self.pending_images.append(self._image(grid))
            return f"{label}: attached as an image below (exact values: look with a region){objs}"
        return f"{label}, " + crop_text(
            grid,
            int(r0),
            int(c0 or 0),
            int(r1 if r1 is not None else r0),
            int(c1 if c1 is not None else c0 or 0),
        )

    def python(self, code: str) -> str:
        payload = {"code": code, "level": self.level_data(), "workspace": str(self.workspace)}
        res = sandbox.run(payload, self.timeout)
        if "error" in res:
            out = f"error: {res['error']}\n" + "\n".join(res.get("where", []))
            if res["error"].startswith("ModuleNotFoundError"):  # e.g. its own parse.py that is
                out += (
                    f"\n{self.files_text()}"  # not there (models imported files they never wrote)
                )
            if res.get("output"):  # (dropped before: models re-ran the code to see it)
                out += f"\nprinted before the error:\n{res['output']}"
            return out
        return res["output"] or "(no output)"

    # ---- workspace files ----------------------------------------------------------------
    def _file(self, file_path) -> Path:
        name = str(file_path)
        if name.startswith("/workspace/"):  # the usual name of an agent's workspace (models
            name = name.removeprefix("/workspace/")  # write "/workspace/solver.py")
        p = Path(name)
        p = (p if p.is_absolute() else self.workspace / p).resolve()
        if p != self.workspace and self.workspace not in p.parents:
            raise ValueError(f"{file_path}: only files in your workspace are accessible")
        return p

    def _rel(self, p: Path) -> str:
        return p.relative_to(self.workspace).as_posix()

    @staticmethod
    def _syntax_note(p: Path, text: str) -> str:
        if p.suffix != ".py":
            return ""
        try:
            compile(text, p.name, "exec")
        except SyntaxError as e:
            return f"\nwarning: SyntaxError in line {e.lineno}: {e.msg}"
        return ""

    def read_file(self, file_path: str, offset=None, limit=None, r0=None, r1=None) -> str:
        """offset / limit: limit lines from line offset; r0 / r1 (as models also ask): lines r0-r1
        (v13: 34 calls asked for a part of a 200-400 line model.py so and got all of it)."""
        p = self._file(file_path)
        if not p.is_file():
            return f"error: no file {file_path}. {self.files_text()}"
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        if not lines:
            return "(empty file)"
        try:
            first = max(1, int(offset if offset is not None else r0 if r0 is not None else 1))
            last = len(lines)
            if limit is not None:
                last = min(last, first + max(1, int(limit)) - 1)
            elif r1 is not None:
                last = min(last, int(r1))
        except (TypeError, ValueError):
            return "error: offset and limit are line numbers"
        if first > last:
            return f"(no lines there: {self._rel(p)} has {len(lines)} lines)"
        text = "\n".join(f"{i:4d}  {lines[i - 1]}" for i in range(first, last + 1))
        if (first, last) != (1, len(lines)):
            text += f"\n(lines {first}-{last} of {len(lines)})"
        return text

    def write_file(self, file_path: str, content: str, append: bool = False) -> str:
        p, content = self._file(file_path), str(content)
        if p.is_dir():  # (an empty path is the workspace itself: IsADirectoryError ended sp80, 2026-10-31)
            return f"error: {file_path!r} is a folder - give a file name, e.g. solver.py"
        if append and p.is_file():  # (v3 rewrote all of notes.md per finding: 14% of its tokens)
            old = p.read_text(encoding="utf-8")
            content = old + ("" if not old or old.endswith("\n") else "\n") + content
        if len(content) > FILE_MAX:
            return f"error: {len(content)} characters - at most {FILE_MAX}"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        did = "appended to" if append else "wrote"
        return f"{did} {self._rel(p)} ({len(content.splitlines())} lines)" + self._syntax_note(
            p, content
        )

    def notes(self, text: str | None = None, add: str | None = None) -> str:
        """The notes tool: append an entry to the Log / rewrite notes.md."""
        if text is None and not add:
            return "error: give add (an entry to append) or text (all notes, replacing them)"
        p = self.workspace / NOTES_FILE
        if text is not None and (str(text).strip() or not add):  # (an empty text beside add: no rewrite)
            p.write_text(str(text).strip() + "\n", encoding="utf-8")
        if add:
            old = p.read_text(encoding="utf-8").rstrip() if p.is_file() else ""
            if LOG not in old:  # (rewritten without it)
                old = f"{old}\n{LOG}" if old else LOG
            p.write_text(f"{old}\n- {str(add).strip()}\n", encoding="utf-8")
        return f"notes saved ({len(self.notes_text.splitlines())} lines)"

    def edit_file(self, file_path: str, old_string: str, new_string: str) -> str:
        p = self._file(file_path)
        if not p.is_file():
            return f"error: no file {file_path}. {self.files_text()}"
        text = p.read_text(encoding="utf-8")
        n = text.count(old_string) if old_string else 0
        if n != 1:
            what = "is empty" if not old_string else f"occurs {n} times"
            return f"error: old_string {what} in {self._rel(p)} - it must occur exactly once (not edited)"
        text = text.replace(old_string, str(new_string))
        if len(text) > FILE_MAX:
            return f"error: the file would have {len(text)} characters - at most {FILE_MAX}"
        p.write_text(text, encoding="utf-8")
        return f"edited {self._rel(p)} ({len(text.splitlines())} lines)" + self._syntax_note(
            p, text
        )
