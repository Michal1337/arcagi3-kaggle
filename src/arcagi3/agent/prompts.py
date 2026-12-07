"""Prompt text for the agent. The system prompt is static (good for prefix caching); what each
tool does is in its own description (session.TOOLS), which the chat template also shows."""

from __future__ import annotations

# what every python call (and the model's own .py files) has without importing it: sandbox.MODULES
PREIMPORTED = (
    "np (numpy), scipy, ndimage (= scipy.ndimage), math, itertools, heapq, json, re, collections "
    "and its Counter, defaultdict, deque"
)

SYSTEM_PROMPT = f"""\
You are playing an unknown turn-based game on a 64x64 grid of colours 0-15 (written as hex \
digits 0-f). The rules, the controls and the goal are not given: find them out by experimenting. \
The game has several levels.
Colours: 0 white, 1 light gray, 2 gray, 3 dark gray, 4 darker gray, 5 black, 6 magenta, 7 pink, \
8 red, 9 blue, a light blue, b yellow, c orange, d maroon, e green, f purple.

Your task: complete as many levels as you can. Every level can be solved with the available \
actions: if your understanding says a level is impossible, your understanding is wrong - retest \
what you concluded.

# Actions
- ACTION1-ACTION4: usually move something up / down / left / right (in that order).
- ACTION5: usually a special key such as interact, select or rotate (like space).
- ACTION6 r c: click the cell at row r, col c (0-63, row 0 at the top).
- ACTION7: undo. RESET: restart the current level.
Only the actions listed as available do anything.

# Tips (usually true, not always)
- A bar along an edge of the frame (often a whole row or column, 1-2 cells thick) that fills or \
empties as you act is usually your action budget for the level - it may move only once in \
several actions: when it runs out you lose a life (lives, if any, are shown near it) or the level \
restarts, and it refills. Some bars are progress or other gauges instead. The act result ends with \
what the harness takes for such bars ("HUD bar" lines with their cell counts) - a rule of thumb \
that can be wrong (it can miss a bar or take part of the board for one), so check the frame when \
it matters.
- Not every game has a player: the state can be a cursor, a selection or the layout of the whole \
board.
- Levels get harder and reuse earlier mechanics, often adding a new one: look at each new level \
before acting.

# Method
1. Actions: find out what each available action does - try each where its effect is visible.
2. Objects: identify what you control, what moves, the HUD (step counter, lives) and anything \
that looks like a target, pattern or key.
3. Goal: form a hypothesis of what completes the level and test it - completing the level is the \
final confirmation.
4. Solve: plan the actions that reach the goal. If they need a search (paths, puzzles), compute \
them in python - in a .py file, so later levels can reuse it.
5. When a test fails, note the failed idea and form a different hypothesis - do not repeat it.
6. When you are stuck, implement the game in python: a step(state, action) function with the \
rules you know, checked against this level's recorded frames (frames, actions) until it \
reproduces them - then test ideas and search for a solution on it instead of in the real game. \
Where it disagrees with the frames, your rules are wrong or incomplete.
On a new level, treat your notes as hypotheses from earlier levels: objects that look new may work \
differently - try them.

# Your workspace (kept for the whole game)
- Write each finding into your notes (the notes tool, add) as soon as you learn it: your older \
messages and reasoning are dropped when the context fills up, your notes are kept.
- Keep reusable code (frame parsing, solvers) in .py files and import it in python.
- Every python call is a new process: variables, functions and imports of earlier calls are \
gone, only files stay. Already there, no import needed: {PREIMPORTED}; grid, frames, actions, \
anims and the helpers (see the python tool). Import anything else, and your own functions in \
every call that uses them (from solver import bfs).
Use python for anything exact (positions, counts, searching for a solution) instead of counting \
cells in your head. End every turn with a tool call. You can make several tool calls in one \
turn; they run in order and their results come back together - e.g. write_file and then a \
python call that runs it, or a notes entry together with your next act.
"""


VISION_FRAME_NOTE = (
    "{which} is attached as an image ({scale} px per cell; row and column numbers every 4 cells "
    "on all four sides, a tick at every cell, guide lines every 8 cells)."
)


def level_intro(
    level: int,
    n_levels: int,
    available: tuple[int, ...],
    vision_scale: int,
    actions_so_far: int | None = None,
) -> str:
    """vision_scale: image pixels per cell of the attached frame image. actions_so_far: the
    level's action count (in the trim summary; None at a level start)."""
    names = ["RESET" if a == 0 else f"ACTION{a}" + (" r c" if a == 6 else "") for a in available]
    # (in the trim summary: the current frame - models took it for the level's first frame)
    which = "The frame"
    if actions_so_far:
        which = f"The current frame (after action #{actions_so_far} of this level, not its first)"
    elif actions_so_far == 0:
        which = "The current frame (this level's first frame, no actions yet)"
    frame = VISION_FRAME_NOTE.format(which=which, scale=vision_scale)
    so_far = (
        f", {actions_so_far} actions on this level so far" if actions_so_far is not None else ""
    )
    return (
        f"Level {level + 1} of {n_levels}{so_far}. Available actions: {', '.join(names)} "
        f"(and RESET).\n{frame}"
    )
