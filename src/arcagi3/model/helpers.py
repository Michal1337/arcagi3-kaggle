"""Grid helpers of the python tool (given to the model's code without imports).

Coordinates are (row, col) cells, 0-63; colours are ints 0-15, shown as hex digits. The looking
helpers (show, runs, colors, track) print; the others return values. crop / find_pattern / blit /
fill were dropped on 2026-10-02 (0-30 uses in 12,384 calls).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from arcagi3.perception.components import Cells, components, short_repr
from arcagi3.perception.diff import describe_change, hex_color
from arcagi3.perception.frame import cell_char, crop_text


@dataclass(frozen=True)
class Obj:
    color: int
    row: int  # bbox top-left
    col: int
    height: int
    width: int
    cells: Cells  # (row, col); indexes in reading order too

    def __repr__(self) -> str:
        return short_repr(
            "Obj", self.color, self.height, self.width, self.row, self.col, len(self.cells)
        )

    @property
    def center(self) -> tuple[int, int]:
        return self.row + self.height // 2, self.col + self.width // 2

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """(row0, col0, row1, col1), inclusive - as Component.bbox (models mixed the two up)."""
        return self.row, self.col, self.row + self.height - 1, self.col + self.width - 1

    @property
    def h(self) -> int:
        return self.height

    @property
    def w(self) -> int:
        return self.width


def objects(grid: np.ndarray, colors=None, *, max_cells: int = 255) -> list[Obj]:
    """Connected same-colour components up to max_cells (bigger ones are backgrounds); colors:
    only these colours (an int or a list)."""
    if isinstance(colors, int):
        colors = [colors]
    out = []
    for c in components(np.asarray(grid)):
        if c.n > max_cells or (colors is not None and c.color not in colors):
            continue
        (r0, c0, r1, c1) = c.bbox
        out.append(Obj(c.color, r0, c0, r1 - r0 + 1, c1 - c0 + 1, Cells(c.cells)))
    return out


def cells_of(grid: np.ndarray, color: int) -> list[tuple[int, int]]:
    rows, cols = np.nonzero(np.asarray(grid) == color)
    return list(zip(rows.tolist(), cols.tolist()))


BORDER = 3  # a region all within this many cells of the frame's edge is marked (frame edge)


@dataclass
class Region:
    """8-connected changed cells: (r, c, before, after) each; the box as row, col, height, width
    and as bbox = (row0, col0, row1, col1) inclusive (as Obj.bbox)."""

    row: int
    col: int
    height: int
    width: int
    cells: list[tuple[int, int, int, int]]
    border: bool  # all of it within BORDER cells of the frame's edge

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.row, self.col, self.row + self.height - 1, self.col + self.width - 1

    @property
    def count(self) -> int:
        return len(self.cells)

    @property
    def transitions(self) -> dict[tuple[int, int], int]:
        """(colour before, colour after) -> cells, most first."""
        n: dict[tuple[int, int], int] = {}
        for _, _, p, q in self.cells:
            n[p, q] = n.get((p, q), 0) + 1
        return dict(sorted(n.items(), key=lambda kv: -kv[1]))

    def __getitem__(self, key):
        """r["bbox"] = r.bbox, r[0] = r.row (the fields in order): models wrote both."""
        if isinstance(key, str):
            try:
                return getattr(self, key)
            except AttributeError:
                raise KeyError(
                    f"{key!r}: a Region has row, col, height, width, cells, border, bbox, count, "
                    "transitions"
                ) from None
        return (self.row, self.col, self.height, self.width, self.cells, self.border)[key]


class Changes(str):
    """changes(): the text (a str: print it, slice it), falsy when nothing changed; the details as
    attributes. Cell level (exact): count, bbox, regions, cells. Object level (perception's
    describe_change, a heuristic): moved, recolored, resized, appeared, disappeared, unexplained.
    Models called .text(), .n_changed, .bbox and sliced it - all of that works."""

    regions: list[Region]
    count: int
    bbox: tuple[int, int, int, int] | None
    moved: list
    recolored: list
    resized: list
    appeared: list
    disappeared: list
    unexplained: frozenset[tuple[int, int]]

    def __bool__(self) -> bool:
        return self.count > 0

    def text(self) -> str:
        return str(self)

    @property
    def n_changed(self) -> int:
        return self.count

    @property
    def cells(self) -> list[tuple[int, int, int, int]]:
        """All changed cells: (r, c, before, after), in reading order."""
        return sorted(c for g in self.regions for c in g.cells)


def changes(
    before: np.ndarray, after: np.ndarray, shown: int = 12, shown_objects: int = 8
) -> Changes:
    """What changed between two frames, in one text: the changed cells grouped into 8-connected
    regions (biggest first), each with its bounding box, size and colour transitions (hex, as in
    look); then what the objects did (moved / recolored / resized / appeared / disappeared, from
    perception.describe_change). Models wrote the cell diff themselves in 16% of their python
    calls; describe_change was a second helper until 2026-10 (it returned an object that needed
    .text() where this returned a str: 130 errors) - the python tool's describe_change is this."""
    a, b = np.asarray(before), np.asarray(after)
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError(
            f"changes() compares two frames (2-D grids of the same size), got shapes {a.shape} and "
            f"{b.shape} (anims[k] is a list of frames: e.g. changes(anims[k][0], anims[k][-1]))"
        )
    mask = a != b
    h, w = mask.shape
    seen = np.zeros_like(mask)
    regions = []
    for r0, c0 in zip(*np.nonzero(mask), strict=True):
        if seen[r0, c0]:
            continue
        seen[r0, c0] = True
        stack, cells = [(int(r0), int(c0))], []
        while stack:
            y, x = stack.pop()
            cells.append((y, x, int(a[y, x]), int(b[y, x])))
            for ny in (y - 1, y, y + 1):
                for nx in (x - 1, x, x + 1):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        rows, cols = [c[0] for c in cells], [c[1] for c in cells]
        band = all(
            y < BORDER or y >= h - BORDER or x < BORDER or x >= w - BORDER for y, x, _, _ in cells
        )
        regions.append(
            Region(
                min(rows),
                min(cols),
                max(rows) - min(rows) + 1,
                max(cols) - min(cols) + 1,
                sorted(cells),
                band,
            )
        )
    regions.sort(key=lambda g: (-len(g.cells), g.row, g.col))
    report = describe_change(a, b)
    if not regions:
        out = Changes("no change")
    else:
        n = sum(len(g.cells) for g in regions)
        lines = [f"{n} cells changed in {len(regions)} region(s):"]
        for g in regions[:shown]:
            trans = ", ".join(
                f"{hex_color(p)}->{hex_color(q)} x{k}"
                for (p, q), k in list(g.transitions.items())[:4]
            ) + (", ..." if len(g.transitions) > 4 else "")
            r0, c0, r1, c1 = g.bbox
            cells = ""
            if len(g.cells) <= 4:
                cells = ": " + ", ".join(
                    f"({y},{x}) {hex_color(p)}->{hex_color(q)}" for y, x, p, q in g.cells
                )
            lines.append(
                f"  rows {r0}-{r1}, cols {c0}-{c1}{' (frame edge)' if g.border else ''}: "
                f"{len(g.cells)} cells, {trans}{cells}"
            )
        if len(regions) > shown:
            lines.append(f"  ... {len(regions) - shown} more region(s) (.regions has all)")
        objs = report.object_lines()
        if objs:
            lines.append("objects:")
            lines += [f"  {x}" for x in objs[:shown_objects]]
            if len(objs) > shown_objects:
                lines.append(f"  ... {len(objs) - shown_objects} more (.moved, .appeared, ...)")
        out = Changes("\n".join(lines))
    out.regions = regions
    out.count = sum(len(g.cells) for g in regions)
    out.bbox = report.bbox
    out.moved, out.recolored, out.resized = report.moved, report.recolored, report.resized
    out.appeared, out.disappeared = report.appeared, report.disappeared
    out.unexplained = report.unexplained
    return out


# --- looking helpers (they print). Models wrote their own grid printers in 2,927 python calls
# (and miscounted columns in them), colour tables by hand in ~3,600 and frame-by-frame loops over
# anims / frames in ~1,700 (2026-10-02).


def _grid_and_box(x, r0, c0, r1, c1):
    """x as a 2-D array + the region to show (inclusive): a frame or a mask as it is; an object
    (Obj / Component) or cells [(r, c)] as a # mask, by default over their bounding box. No x, or
    a row number first (show(r0, c0, r1, c1)): the current grid - models' own show() took it
    implicitly in 71 of 411 definitions, and they called it after it was gone (NameError)."""
    if x is None or (isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))):
        import builtins

        grid = getattr(builtins, "grid", None)  # (the python tool's current frame)
        if grid is None:
            raise ValueError("no current grid here: pass a frame first, e.g. show(frames[3], ...)")
        if x is not None:
            x, r0, c0, r1, c1 = grid, x, r0, c0, r1
        else:
            x = grid
    box = None
    if hasattr(x, "cells") and hasattr(x, "bbox") and not isinstance(x, np.ndarray):
        x, box = list(x.cells), x.bbox
    if isinstance(x, (set, frozenset)) or (
        isinstance(x, (list, tuple)) and x and all(isinstance(p, tuple) and len(p) == 2 for p in x)
    ):
        cells = [(int(r), int(c)) for r, c in x]
        a = np.zeros(
            (max(64, max(r for r, _ in cells) + 1), max(64, max(c for _, c in cells) + 1)), bool
        )
        for r, c in cells:
            a[r, c] = True
        if box is None:
            rows, cols = [r for r, _ in cells], [c for _, c in cells]
            box = min(rows), min(cols), max(rows), max(cols)
    else:
        a = np.asarray(x)
        if a.ndim == 1:  # a row: one line
            a = a[None, :]
        if a.ndim != 2:
            raise ValueError(
                f"expected a frame (2-D), a mask, cells [(r, c)] or an object, got shape {a.shape}"
                " (anims[k] is a list of frames: e.g. anims[k][-1])"
            )
    h, w = a.shape
    d0, e0, d1, e1 = box if box is not None else (0, 0, h - 1, w - 1)
    r0, c0 = d0 if r0 is None else r0, e0 if c0 is None else c0
    r1, c1 = d1 if r1 is None else r1, e1 if c1 is None else c1
    r0, c0, r1, c1 = max(0, int(r0)), max(0, int(c0)), min(h - 1, int(r1)), min(w - 1, int(c1))
    return a, r0, c0, r1, c1


def show(x=None, r0=None, c0=None, r1=None, c1=None) -> None:
    """Print a region (inclusive): one character per cell (hex colour, # / . for a mask), each row
    as its number, then the cells in groups of 4, each after its first column ('44: @28 5553 @32
    eeee'). x: a frame, a mask, cells [(r, c)] or an object (by default its bounding box); none =
    the current grid."""
    a, r0, c0, r1, c1 = _grid_and_box(x, r0, c0, r1, c1)
    print(crop_text(a, r0, c0, r1, c1))


def _runs_of(row, c0: int, bg) -> list[str]:
    parts, s = [], 0
    for i in range(1, len(row) + 1):
        if i == len(row) or row[i] != row[s]:
            if bg is None or row[s] != bg:
                v = cell_char(row[s])
                parts.append(f"{c0 + s}-{c0 + i - 1} {v}" if i - 1 > s else f"{c0 + s} {v}")
            s = i
    return parts


def runs(x=None, r0=None, c0=None, r1=None, c1=None, bg=None) -> None:
    """Print each row's runs of one colour with their exact columns ("11: 18-22 0, 23-27 b"):
    positions without counting. bg: a colour to leave out (a mask leaves out its False cells).
    x: as in show; a single row (1-D) prints one line (its own indices: models' own runs() took
    a row)."""
    if isinstance(x, np.ndarray) and x.ndim == 1:
        parts = _runs_of(x, 0, False if x.dtype == bool and bg is None else bg)
        print(", ".join(parts) if parts else "nothing")
        return
    a, r0, c0, r1, c1 = _grid_and_box(x, r0, c0, r1, c1)
    if a.dtype == bool and bg is None:
        bg = False
    lines, empty = [], 0
    for r in range(r0, r1 + 1):
        parts = _runs_of(a[r, c0 : c1 + 1], c0, bg)
        if parts:
            lines.append(f"{r}: " + ", ".join(parts))
        else:
            empty += 1
    left_out = "" if bg is None else f", {cell_char(bg)} left out"
    skipped = f" ({empty} rows with nothing else not shown)" if empty and bg is not None else ""
    print(f"rows {r0}-{r1}, cols {c0}-{c1}: runs (columns colour){left_out}{skipped}")
    print("\n".join(lines) if lines else "nothing")


def colors(x=None, r0=None, c0=None, r1=None, c1=None) -> None:
    """Print one line per colour in a region, most cells first: count, rows, cols and parts
    (4-connected), and the cells when there are at most 6. x: as in show."""
    a, r0, c0, r1, c1 = _grid_and_box(x, r0, c0, r1, c1)
    sub = a[r0 : r1 + 1, c0 : c1 + 1].astype(int)
    parts = Counter(c.color for c in components(sub))
    values, counts = np.unique(sub, return_counts=True)
    print(f"rows {r0}-{r1}, cols {c0}-{c1}: {len(values)} colour(s)")
    for v, n in sorted(zip(values.tolist(), counts.tolist(), strict=True), key=lambda vn: -vn[1]):
        rows, cols = np.nonzero(sub == v)
        rows, cols = rows + r0, cols + c0
        line = (
            f"{cell_char(v) if a.dtype != bool else '.#'[v]}: {n} cells, rows {rows.min()}-"
            f"{rows.max()}, cols {cols.min()}-{cols.max()}, {parts[v]} part(s)"
        )
        if n <= 6:
            line += ": " + " ".join(
                f"({r},{c})" for r, c in zip(rows.tolist(), cols.tolist(), strict=True)
            )
        print(line)


def timeline(seq, start=0, r0=None, c0=None, r1=None, c1=None) -> None:
    """Print what changed from each frame of a list of frames to the next (anims[k], or
    frames[a:b] with start=a so the numbers are action numbers): count, rows, cols and the colour
    changes; runs of unchanged frames in one line. A region (r0, c0, r1, c1) limits it."""
    if isinstance(seq, dict):
        raise TypeError("timeline takes a list of frames: anims[k] (one action's), or frames[a:b]")
    fs = [np.asarray(f) for f in seq]
    if not fs:
        print("no frames")
        return
    _, r0, c0, r1, c1 = _grid_and_box(fs[0], r0, c0, r1, c1)
    region = (
        ""
        if (r0, c0, r1 + 1, c1 + 1) == (0, 0, *fs[0].shape)
        else f", rows {r0}-{r1}, cols {c0}-{c1}"
    )
    print(f"{len(fs)} frames, {start}-{start + len(fs) - 1}{region}:")
    same = None  # the first of a run of unchanged steps
    for i in range(1, len(fs) + 1):
        if i < len(fs):
            a = fs[i - 1][r0 : r1 + 1, c0 : c1 + 1]
            b = fs[i][r0 : r1 + 1, c0 : c1 + 1]
            mask = a != b
            if not mask.any():
                same = i if same is None else same
                continue
        if same is not None:
            print(f"{start + same - 1}->{start + i - 1}: no change")
            same = None
        if i == len(fs):
            break
        rows, cols = np.nonzero(mask)
        trans = Counter(zip(a[mask].tolist(), b[mask].tolist(), strict=True)).most_common()
        text = ", ".join(f"{hex_color(p)}->{hex_color(q)} x{n}" for (p, q), n in trans[:4])
        print(
            f"{start + i - 1}->{start + i}: {len(rows)} cells changed (rows {rows.min() + r0}-"
            f"{rows.max() + r0}, cols {cols.min() + c0}-{cols.max() + c0}): {text}"
            + (", ..." if len(trans) > 4 else "")
        )
