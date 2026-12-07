"""Recording of real interaction: every action with its resulting frame(s)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from arcengine import GameState

from arcagi3.model.core import Action, Event

# animated steps of the current level whose frames are kept (they go to every python call): the
# last ANIM_KEEP, at most ANIM_FRAMES frames in all (~4 KB each); a level-up drops the older ones.
# (16 in all levels were too few: models analysed earlier animations of a level)
ANIM_KEEP = 64
ANIM_FRAMES = 2000


class ActionRejected(Exception):
    """The environment returned no frame for an action (it was not played)."""


@dataclass
class Step:
    action: Action
    grid: np.ndarray  # final frame after the action
    n_frames: int
    levels_completed: int
    event: Event
    frames: list[np.ndarray] | None = None  # all frames of an animation (last = grid); recent only
    # (a level-up) the completed level's board at the moment it was completed: a level-up's step
    # returns that level's frames first and the new level's first frame last (every public game)
    solved: np.ndarray | None = None
    # (a level-up) every frame of the completed level in that step, repeats dropped: some games
    # animate the win before the switch (tr87 recolours the glyphs, r11l blinks a ring), so
    # `solved` can be a frame of that animation - the board at the completion is among these
    solved_frames: list[np.ndarray] | None = None


@dataclass
class History:
    start_grid: np.ndarray
    steps: list[Step] = field(default_factory=list)
    available: tuple[int, ...] = ()  # action ids the game accepts right now


class Recorder:
    """Wraps an environment wrapper (local or remote) and records every transition."""

    def __init__(self, env):
        self.env = env
        obs = env.observation_space
        self.obs = obs
        self.history = History(obs.frame[-1].copy(), available=tuple(obs.available_actions))
        self._animated: list[Step] = []

    @property
    def grid(self) -> np.ndarray:
        return self.obs.frame[-1]

    @property
    def available(self) -> tuple[int, ...]:
        return tuple(self.obs.available_actions)

    @property
    def done(self) -> bool:
        return self.obs.state == GameState.WIN

    def step(self, action: Action) -> Step:
        prev_levels = self.obs.levels_completed
        prev_grid = np.asarray(self.grid)
        game_action, data = action.to_env()
        obs = self.env.step(game_action, data=data)
        if obs is None:  # online (the competition gateway): the server refused it, e.g. HTTP 400
            raise ActionRejected(f"the game server rejected {action}")
        self.obs = obs
        if self.obs.levels_completed > prev_levels:
            event = Event.LEVEL_UP
        elif self.obs.state == GameState.GAME_OVER:
            event = Event.GAME_OVER
        else:
            event = Event.NONE
        n = len(self.obs.frame)
        st = Step(
            action,
            self.obs.frame[-1].copy(),
            n,
            self.obs.levels_completed,
            event,
            [f.copy() for f in self.obs.frame] if n > 1 else None,
        )
        self.history.steps.append(st)
        if event == Event.LEVEL_UP and n > 1:
            # the last frame still closer to the board before the action than to the new level (in
            # cd82 / g50t the first frames are the board before the action, then it animates)
            new = np.asarray(self.obs.frame[-1])
            still_old = [
                f for f in self.obs.frame[:-1] if (f != prev_grid).sum() <= (f != new).sum()
            ]
            st.solved = np.asarray(still_old[-1] if still_old else self.obs.frame[0]).copy()
            old = self.obs.frame if self.obs.state == GameState.WIN else self.obs.frame[:-1]
            kept: list[np.ndarray] = []
            for f in old:
                if not kept or not np.array_equal(kept[-1], f):
                    kept.append(np.asarray(f).copy())
            st.solved_frames = kept
        if event == Event.LEVEL_UP:  # the python tool sees the current level only
            for old in self._animated:
                old.frames = None
            self._animated = []
            st.frames = None
        if st.frames is not None:
            self._animated.append(st)
            while len(self._animated) > ANIM_KEEP or (
                len(self._animated) > 1 and sum(len(a.frames) for a in self._animated) > ANIM_FRAMES
            ):
                self._animated.pop(0).frames = None
        self.history.available = tuple(self.obs.available_actions)
        return st
