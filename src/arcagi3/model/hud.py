"""Bars of the HUD. A step budget is drawn as a bar along an edge of the frame - in 22 of the 25
public games a whole edge row or column, or a part of one, 1-2 cells thick, whose fill moves by
1-3 cells per action and refills when it runs out (a life lost, the level restarted).
A candidate is found from an action's changes: a run of at least MIN_BAR cells along a line within
EDGE of the frame's edge, made only of the changed cell's two colours, in at most two solid
segments before and after the action (an object moving along a plain edge row makes three), all
its changed cells changing the same way and none of them next to other changes (a HUD is drawn
apart from the playfield). It is a bar from its second sighting with the same span
and the same change (BarTracker): playfield at the frame's edge made one-off candidates in random
play (a block entering the end of an edge row, the view's edge while scrolling). A bar stays one
while its changes keep that direction or refill it; the game keeps its bars across levels.
Everything else that changes - also at the frame's edge: the playfield, lives, other counters -
is a change on the board. (Until 2026-10-05 the whole outer 3-cell band counted as HUD: it hid
moves at the frame's edge, lives and counters as "not changes on the board" - the models' own
feedback, 150 games.)"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EDGE = 3  # a bar lies within this many rows / columns of the frame's edge
MIN_BAR = 8  # cells


@dataclass(frozen=True)
class Bar:
    axis: str  # "row": along row `line`; "col": along column `line`
    line: int
    lo: int  # its span along the line, inclusive
    hi: int

    def cells(self, grid: np.ndarray) -> np.ndarray:
        """The bar's cells of a frame (or of a mask), in order along the line."""
        if self.axis == "row":
            return grid[self.line, self.lo : self.hi + 1]
        return grid[self.lo : self.hi + 1, self.line]

    def overlaps(self, other: Bar) -> bool:
        return (self.axis, self.line) == (other.axis, other.line) and not (
            self.hi < other.lo or other.hi < self.lo
        )

    def mask(self, shape: tuple[int, int]) -> np.ndarray:
        m = np.zeros(shape, bool)
        if self.axis == "row":
            m[self.line, self.lo : self.hi + 1] = True
        else:
            m[self.lo : self.hi + 1, self.line] = True
        return m


def _segments(v: np.ndarray) -> int:
    return 1 + int((v[1:] != v[:-1]).sum()) if len(v) else 0


def is_bar(bar: Bar, before: np.ndarray, after: np.ndarray) -> bool:
    """Its span is still a bar: two colours at most, one or two solid segments in both frames."""
    b, a = bar.cells(before), bar.cells(after)
    colours = set(np.unique(b).tolist()) | set(np.unique(a).tolist())
    return len(colours) <= 2 and _segments(b) <= 2 and _segments(a) <= 2


def _edge_lines(shape: tuple[int, int]) -> list[tuple[str, int]]:
    h, w = shape
    rows = sorted({*range(min(EDGE, h)), *range(max(0, h - EDGE), h)})
    cols = sorted({*range(min(EDGE, w)), *range(max(0, w - EDGE), w)})
    return [("row", r) for r in rows] + [("col", c) for c in cols]


def _direction(bar: Bar, before: np.ndarray, after: np.ndarray) -> tuple[int, int] | None:
    """(from, to) when all of the bar's changed cells change the same way."""
    d = bar.cells(before) != bar.cells(after)
    pairs = set(zip(bar.cells(before)[d].tolist(), bar.cells(after)[d].tolist(), strict=True))
    return pairs.pop() if len(pairs) == 1 else None


def find_bars(
    before: np.ndarray, after: np.ndarray, taken: np.ndarray | None = None
) -> list[tuple[Bar, tuple[int, int]]]:
    """Candidate bars changed from before to after, with their (from, to) colours; cells in taken
    (known bars) are left out."""
    before, after = np.asarray(before), np.asarray(after)
    diff = before != after
    taken = np.zeros(diff.shape, bool) if taken is None else taken.copy()
    out = []
    for axis, line in _edge_lines(diff.shape):
        if axis == "row":
            lb, la, lt = before[line], after[line], taken[line]
        else:
            lb, la, lt = (
                before[:, line],
                after[:, line],
                taken[:, line],
            )  # (views: lt follows taken)
        for p in np.nonzero(lb != la)[0]:
            if lt[p]:
                continue
            pair = (lb[p], la[p])
            lo, hi = p, p
            while lo > 0 and lb[lo - 1] in pair and la[lo - 1] in pair:
                lo -= 1
            while hi < len(lb) - 1 and lb[hi + 1] in pair and la[hi + 1] in pair:
                hi += 1
            bar = Bar(axis, line, int(lo), int(hi))
            if hi - lo + 1 < MIN_BAR or not is_bar(bar, before, after):
                continue
            way = _direction(bar, before, after)
            if way is not None:
                out.append((bar, way))
                taken |= bar.mask(diff.shape)
    # a HUD bar is drawn apart from the playfield: a candidate whose changed cells touch other
    # changes (but another candidate's - ls20's bar is 2 rows) is playfield at the frame's edge
    # (bp35: a flood rising in column 0 with the board next to it). Repeated until none goes: a
    # region growing along the bottom edge makes a candidate of each of its rows there, and only
    # the topmost touches the rest of it
    while True:
        rest = diff & ~bar_mask([b for b, _ in out], diff.shape)
        near = _dilate(rest)
        keep = [(b, w) for b, w in out if not (b.cells(diff) & b.cells(near)).any()]
        if len(keep) == len(out):
            return _thin(keep)
        out = keep


def _thin(cands: list[tuple[Bar, tuple[int, int]]]) -> list[tuple[Bar, tuple[int, int]]]:
    """Without stacks of 3+ parallel candidates with one span and change: a block, not a bar (the
    public games' bars are 1-2 cells thick; s5i5's black top rows 0-2 and vc33's bottom-left corner
    were reported as bars, 2026-10-05)."""
    drop = set()
    for b, w in cands:
        stack = [
            c
            for c, v in cands
            if (c.axis, c.lo, c.hi) == (b.axis, b.lo, b.hi) and v == w and abs(c.line - b.line) <= 2
        ]
        lines = sorted(c.line for c in stack)
        if any(lines[i + 2] - lines[i] == 2 for i in range(len(lines) - 2)):
            drop.add(b)
    return [(b, w) for b, w in cands if b not in drop]


def _dilate(m: np.ndarray) -> np.ndarray:
    """m grown by one cell in the 8 directions."""
    out = m.copy()
    h, w = m.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out[max(0, dy) : h + min(0, dy), max(0, dx) : w + min(0, dx)] |= m[
                max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)
            ]
    return out


class BarTracker:
    """A game's bars: a candidate is a bar from its second sighting with the same span and change;
    a bar stays one while its changes go its way or refill it (one segment after), else it is
    dropped (a partial refill: back at its next change, the candidate was seen)."""

    def __init__(self) -> None:
        self.bars: dict[Bar, tuple[int, int]] = {}  # a bar -> its (from, to)
        self.seen: dict[Bar, tuple[int, int]] = {}  # candidates seen once

    def update(self, before: np.ndarray, after: np.ndarray, new: bool = True) -> list[Bar]:
        """The bars that changed from before to after. new=False: no new ones (the view scrolled -
        bp35's view edge filled like a bar on 22 of 145 random actions)."""
        before, after = np.asarray(before), np.asarray(after)
        diff = before != after
        out = []
        for bar, way in list(self.bars.items()):
            if not bar.cells(diff).any():
                continue
            refill = _segments(bar.cells(after)) == 1
            if is_bar(bar, before, after) and (_direction(bar, before, after) == way or refill):
                out.append(bar)
            else:
                del self.bars[bar]
        for bar, way in find_bars(before, after, bar_mask(out, diff.shape)) if new else []:
            if self.seen.get(bar) == way:
                for old in [b for b in self.bars if b.overlaps(bar)]:  # (g50t: cols 0-63 and 0-62)
                    del self.bars[old]
                self.bars[bar] = way
                out.append(bar)
            else:
                self.seen[bar] = way
        return out

    def check(self, frame: np.ndarray) -> None:
        """Drop the bars whose cells in frame are not just their two colours (a new level that draws
        no bar there: sp80's row-0 bar was reported as a grey row for 40 calls - a level-up is no
        update, so nothing dropped it)."""
        frame = np.asarray(frame)
        for bar, way in list(self.bars.items()):
            if not set(np.unique(bar.cells(frame)).tolist()) <= set(way):
                del self.bars[bar]


def bar_mask(bars: list[Bar], shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, bool)
    for b in bars:
        m |= b.mask(shape)
    return m


def bar_lines(
    bars: list[Bar],
    before: np.ndarray,
    after: np.ndarray,
    hexc,
    label: str | None = "this action",
    note: str | None = None,
    extra=None,
) -> list[str]:
    """A line per bar: where it is, its length and reading direction, its cells by colour in that
    order, what changed from before to after under `label` (or `note` instead), e.g. "HUD bar, row
    63, cols 0-63 (64 cells, left to right): 5 x23, 4 x41; this action: 4->5 x1". Parallel
    neighbours with the same span, fill and change (a bar 2 cells thick) are one line: "HUD bar,
    rows 61-62 (both the same), ... each". extra(bar) -> more text for its line (or "")."""
    parts = []
    for b in sorted(bars, key=lambda b: (b.axis, b.lo, b.hi, b.line)):
        cur, prev = b.cells(after), b.cells(before)
        segs, start = [], 0
        for i in range(1, len(cur) + 1):
            if i == len(cur) or cur[i] != cur[start]:
                segs.append(f"{hexc(int(cur[start]))} x{i - start}")
                start = i
        pairs: dict[tuple[int, int], int] = {}
        for p, q in zip(prev.tolist(), cur.tolist(), strict=True):
            if p != q:
                pairs[(p, q)] = pairs.get((p, q), 0) + 1
        change = ", ".join(f"{hexc(p)}->{hexc(q)} x{n}" for (p, q), n in pairs.items())
        key = (b.axis, b.lo, b.hi, tuple(segs), change)
        if parts and parts[-1][0] == key and parts[-1][2] == b.line - 1:
            parts[-1][2] = b.line
            continue
        parts.append([key, b.line, b.line, b])
    out = []
    for (axis, lo, hi, segs, change), l0, l1, first in parts:
        where = f"{axis} {l0}" if l0 == l1 else f"{axis}s {l0}-{l1} (both the same)"
        if l1 - l0 > 1:
            where = f"{axis}s {l0}-{l1} (all the same)"
        along, order = ("cols", "left to right") if axis == "row" else ("rows", "top to bottom")
        each = " each" if l0 != l1 else ""
        if note or label is None:
            tail = f"; {note}" if note else ""
        else:
            tail = f"; {label}: {change}{each}" if change else f"; {label}: no change"
        out.append(
            f"HUD bar, {where}, {along} {lo}-{hi} ({hi - lo + 1} cells{each}, {order}): "
            f"{', '.join(segs)}{tail}{extra(first) if extra else ''}"
        )
    return out
