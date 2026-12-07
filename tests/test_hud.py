"""HUD bar detection on HUDs that no public game has (the hidden games need not draw their budget
like the public ones): it must miss them cleanly - their changes stay board changes - or find a
real bar, never call playfield a bar."""

from itertools import pairwise

import numpy as np

from arcagi3.model.hud import Bar, BarTracker


def blank() -> np.ndarray:
    return np.zeros((64, 64), np.int16)


def run(frames: list[np.ndarray]) -> tuple[BarTracker, list[list[Bar]]]:
    """The bars each action changed, over a sequence of frames."""
    hud = BarTracker()
    return hud, [hud.update(a, b) for a, b in pairwise(frames)]


def test_a_budget_of_separate_blocks_is_no_bar():
    frames = []
    for k in range(6):  # 16 blocks of 3 cells with 1-cell gaps on the bottom; one goes an action
        f = blank()
        for j in range(k, 16):
            f[63, 4 * j : 4 * j + 3] = 4
        frames.append(f)
    hud, bars = run(frames)
    assert bars == [[]] * 5 and not hud.bars


def test_a_bar_inside_the_board_or_shrinking_from_both_ends_is_no_bar():
    inside, both = [], []
    for k in range(6):
        f = blank()
        f[30, 10 : 50 - k] = 4  # a bar in the middle of the board
        inside.append(f)
        g = blank()
        g[0, k : 64 - k] = 4  # a bar along the top that shrinks from both ends
        both.append(g)
    assert run(inside)[1] == [[]] * 5
    assert run(both)[1] == [[]] * 5


def test_a_bar_that_changes_colour_is_found_again_after_the_change():
    def frame(n: int) -> np.ndarray:  # n cells full: colour 2 above half, 3 below; empty: 5
        f = blank()
        f[63] = 5
        f[63, :n] = 2 if n > 32 else 3
        return f

    _, bars = run([frame(n) for n in range(36, 28, -1)])  # 36 -> 29
    bar = Bar("row", 63, 0, 63)
    assert bars[:3] == [[], [bar], [bar]]  # 36->35 seen, 35->34 a bar, 34->33
    assert bars[3] == []  # 33->32: the whole bar turns 3 - not a bar's change: board changes
    assert bars[4:] == [[], [bar], [bar]]  # then seen again (3 -> 5) and a bar from 31->30


def test_a_region_growing_along_the_bottom_edge_is_no_bar():
    frames = []
    for k in range(6):  # a flood: rows 50-63 fill from the left, a column per action
        f = blank()
        f[50:64, : 10 + k] = 6
        frames.append(f)
    hud, bars = run(frames)
    assert bars == [[]] * 5 and not hud.bars


def test_a_piece_entering_an_edge_row_is_no_bar():
    frames = [blank() for _ in range(4)]
    for f in frames:
        f[63] = 1
    frames[1][63, 63] = 0  # a piece comes in at the end of the bottom row ...
    frames[2][63, 62] = 0  # ... and moves on along it
    frames[3][63, 61] = 0
    hud, bars = run(frames)
    assert bars == [[]] * 3 and not hud.bars


def test_a_bar_that_moves_every_second_action_stays_a_bar():
    frames, n = [], 64
    for k in range(8):
        f = blank()
        f[0] = 7
        f[0, :n] = 4
        frames.append(f)
        n -= k % 2  # the bar drains on every 2nd action only
    hud, bars = run(frames)
    bar = Bar("row", 0, 0, 63)
    assert [bool(b) for b in bars] == [False, False, False, True, False, True, False]
    assert list(hud.bars) == [bar]  # (kept through the actions that did not move it)


def test_a_block_three_lines_thick_is_no_bar():
    frames = []
    for k in range(4):  # rows 0-2 fill from the right together (s5i5's black top band)
        f = blank()
        f[0:3] = 5
        f[0:3, 64 - 3 * (k + 1) :] = 11
        frames.append(f)
    hud, bars = run(frames)
    assert bars == [[]] * 3 and not hud.bars


def test_a_new_bar_replaces_an_overlapping_one_and_a_level_without_it_drops_it():
    def frame(n: int, span: int) -> np.ndarray:
        f = blank()
        f[63, :span] = 4
        f[63, : 64 - n] = 4
        f[63, 64 - n : span] = 5
        return f

    hud, _ = run([frame(n, 64) for n in range(1, 4)])
    assert list(hud.bars) == [Bar("row", 63, 0, 63)]
    for a, b in pairwise([frame(n, 63) for n in range(4, 7)]):  # (g50t: cols 0-62 on a new level)
        hud.update(a, b)
    assert list(hud.bars) == [Bar("row", 63, 0, 62)]  # (one bar per stretch of a line)
    plain = blank()
    plain[63] = 1  # a level that draws a plain grey row there (sp80)
    hud.check(plain)
    assert not hud.bars
