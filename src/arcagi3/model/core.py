"""Game actions and events, and the frame comparison the harness uses."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from arcengine import GameAction

# Outer band of the frame where games draw HUDs (step bars, lives): a change only there does not
# count as a change on the board.
BORDER = 3


def core_diff(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(changed cells inside the outer BORDER band, changed cells in it): the scroll detection's split; the HUD is hud.py's bars."""
    diff = before != after
    band = np.zeros(diff.shape, dtype=bool)
    band[:BORDER], band[-BORDER:], band[:, :BORDER], band[:, -BORDER:] = True, True, True, True
    return diff & ~band, diff & band


@dataclass(frozen=True)
class Action:
    """A game action; clicks carry pixel (row, col). RESET is id 0, ACTION7 (undo) id 7."""

    id: int
    row: int = -1
    col: int = -1

    @property
    def is_click(self) -> bool:
        return self.id == 6

    def to_env(self) -> tuple[GameAction, dict]:
        data = {"x": self.col, "y": self.row} if self.is_click else {}
        return GameAction.from_id(self.id), data

    def __str__(self) -> str:
        name = "RESET" if self.id == 0 else f"ACTION{self.id}"
        return f"{name}@({self.row},{self.col})" if self.is_click else name


RESET = Action(0)


def click(row: int, col: int) -> Action:
    return Action(6, row, col)


class Event(Enum):
    NONE = "none"
    LEVEL_UP = "level_up"  # includes winning the game on the last level
    GAME_OVER = "game_over"
