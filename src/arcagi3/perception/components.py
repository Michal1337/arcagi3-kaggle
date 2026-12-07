"""Connected components of a frame: 4-connected, same colour. No game knowledge."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

# Components larger than this are treated as regions (backgrounds, floors, panels),
# not as objects: things move over them, they rarely move themselves.
REGION_MIN_CELLS = 256


class Cells(frozenset):
    """(row, col) cells: a frozenset that also indexes and slices in reading order (models wrote
    obj.cells[0] and obj.cells[:3])."""

    def __getitem__(self, k):
        return sorted(self)[k]


def short_repr(kind: str, color: int, height: int, width: int, row: int, col: int, n: int) -> str:
    """Obj / Component as one short line: models printed their fields by hand in 967 of 1,335
    calls (the dataclass repr listed every cell)."""
    c = "0123456789abcdef"[color] if 0 <= color < 16 else str(color)
    return f"{kind}(colour {c}, {height}x{width} at ({row},{col}), {n} cells)"


@dataclass(frozen=True, eq=False)
class Component:
    color: int
    cells: frozenset[tuple[int, int]]  # (row, col); Cells from components()

    def __repr__(self) -> str:
        return short_repr("Component", self.color, self.height, self.width, *self.origin, self.n)

    @cached_property
    def n(self) -> int:
        return len(self.cells)

    @cached_property
    def bbox(self) -> tuple[int, int, int, int]:
        """(row0, col0, row1, col1), inclusive."""
        rows = [r for r, _ in self.cells]
        cols = [c for _, c in self.cells]
        return min(rows), min(cols), max(rows), max(cols)

    @property
    def origin(self) -> tuple[int, int]:
        return self.bbox[0], self.bbox[1]

    @property
    def size(self) -> tuple[int, int]:
        r0, c0, r1, c1 = self.bbox
        return r1 - r0 + 1, c1 - c0 + 1

    # the fields of helpers.Obj too (models used them on components() results)
    @property
    def row(self) -> int:
        return self.bbox[0]

    @property
    def col(self) -> int:
        return self.bbox[1]

    @property
    def height(self) -> int:
        return self.size[0]

    @property
    def width(self) -> int:
        return self.size[1]

    h = height
    w = width

    @property
    def center(self) -> tuple[int, int]:
        return self.row + self.height // 2, self.col + self.width // 2

    @cached_property
    def shape(self) -> frozenset[tuple[int, int]]:
        """Cells relative to the bbox origin: equal shapes = same object up to translation."""
        r0, c0 = self.origin
        return frozenset((r - r0, c - c0) for r, c in self.cells)

    @property
    def is_region(self) -> bool:
        return self.n >= REGION_MIN_CELLS

    @property
    def is_line(self) -> bool:
        h, w = self.size
        return self.n == h * w and (h <= 2 < w or w <= 2 < h)

    def edge(self, dim: int = 64) -> str | None:
        """Which frame edge a line-like component lies along, if any."""
        r0, c0, r1, c1 = self.bbox
        h, w = self.size
        if h <= w:  # horizontal: only top/bottom make sense
            return "top" if r0 == 0 else "bottom" if r1 == dim - 1 else None
        return "left" if c0 == 0 else "right" if c1 == dim - 1 else None


def components(frame: np.ndarray) -> list[Component]:
    """All 4-connected same-colour components, in reading order of their first cell."""
    h, w = frame.shape
    seen = np.zeros((h, w), dtype=bool)
    grid = frame.tolist()
    out: list[Component] = []
    for r in range(h):
        for c in range(w):
            if seen[r, c]:
                continue
            color = grid[r][c]
            seen[r, c] = True
            stack = [(r, c)]
            cells = []
            while stack:
                y, x = stack.pop()
                cells.append((y, x))
                for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                    if 0 <= ny < h and 0 <= nx < w and not seen[ny, nx] and grid[ny][nx] == color:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            out.append(Component(int(color), Cells(cells)))
    return out


def object_type(comp: Component) -> tuple[int, frozenset[tuple[int, int]]]:
    """Position-free identity of a component: colour + shape."""
    return comp.color, comp.shape
