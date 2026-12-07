"""Frame-level helpers: native cell scale, text rendering, crops."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HEX = "0123456789abcdef"


@dataclass(frozen=True)
class Scale:
    """The game draws in s x s pixel cells; the cell grid starts at pixel (row0, col0)."""

    s: int = 1
    row0: int = 0
    col0: int = 0


def detect_scale(frame: np.ndarray, min_uniform: float = 0.97) -> Scale:
    """Largest block size s such that (almost) every aligned s x s block is one colour.

    HUD overlays drawn at single-pixel resolution break a few blocks, hence the tolerance.
    """
    h, w = frame.shape
    for s in (8, 4, 2):
        for r0 in range(s):
            for c0 in range(s):
                rows, cols = (h - r0) // s, (w - c0) // s
                if rows < 2 or cols < 2:
                    continue
                blocks = frame[r0 : r0 + rows * s, c0 : c0 + cols * s].reshape(rows, s, cols, s)
                uniform = (blocks == blocks[:, :1, :, :1]).all(axis=(1, 3))
                if uniform.mean() >= min_uniform:
                    return Scale(s, r0, c0)
    return Scale()


def to_text(frame: np.ndarray, scale: Scale | None = None) -> str:
    """Hex map, one char per cell (per pixel when scale is 1), with a row/col ruler in pixels."""
    sc = scale or Scale()
    rows = range(sc.row0, frame.shape[0] - sc.s + 1, sc.s)
    cols = list(range(sc.col0, frame.shape[1] - sc.s + 1, sc.s))
    ruler = "     " + "".join(str(c // 10 % 10) if i % 4 == 0 else " " for i, c in enumerate(cols))
    lines = [ruler]
    for r in rows:
        lines.append(f"{r:>3}  " + "".join(HEX[frame[r, c]] for c in cols))
    head = f"frame 64x64, one char = {sc.s}x{sc.s} pixels (row/col labels are pixel coords)"
    return head + "\n" + "\n".join(lines)


GROUP = 4  # columns per group in crop_text


def cell_char(v) -> str:
    """One cell as one character: a colour as its hex digit, a mask value as # / ., else ?."""
    if isinstance(v, (bool, np.bool_)):
        return "#" if v else "."
    v = int(v)
    return HEX[v] if 0 <= v < 16 else "?"


def crop_text(frame, r0: int = 0, c0: int = 0, r1: int | None = None, c1: int | None = None) -> str:
    """Exact cells of an inclusive region: one character per cell (hex colour; # / . for a bool
    mask), each row as its number, then the cells in groups of 4, each after its first column
    ("44: @28 5553 @32 eeee"). Models misread positions in long runs of digits and in the old two-line tens/units ruler
    (67 complaints, 6.4% of calls recounting; 2026-10-02): within a group they count to 3."""
    a = np.asarray(frame)
    if a.ndim != 2:
        raise ValueError(f"crop_text / show take a 2-D grid, got shape {a.shape}")
    h, w = a.shape
    r1 = h - 1 if r1 is None else r1
    c1 = w - 1 if c1 is None else c1
    r0, c0, r1, c1 = max(0, int(r0)), max(0, int(c0)), min(h - 1, int(r1)), min(w - 1, int(c1))
    if r1 < r0 or c1 < c0:
        return f"rows {r0}-{r1}, cols {c0}-{c1}: empty region (r0 <= r1 and c0 <= c1, inclusive)"
    # groups of 4, each after its first column: a position is that column + the index (0-3).
    # (2026-10-02: with the first columns in a header line above the groups, models misread which
    # group a label belonged to; with only the row's first column they counted groups - "I mis-read
    # one row", ft09 lost ~17 actions; 2026-10-05 feedback. +~1.5% context: show() rows were 8.7%
    # of tool results, look 0.2%)
    groups = [(s, min(c1, s + GROUP - 1)) for s in range(c0, c1 + 1, GROUP)]
    width = len(f"{r1}")
    lines = [
        f"rows {r0}-{r1}, cols {c0}-{c1} (each row: its number, then groups of 4 cells, each after its first column):"
    ]
    has_q = False
    for r in range(r0, r1 + 1):
        row = " ".join(f"@{s} " + "".join(cell_char(v) for v in a[r, s : e + 1]) for s, e in groups)
        has_q |= "?" in row
        lines.append(f"{r:>{width}}: {row}")
    if has_q:
        lines.append("(? = a value outside 0-15)")
    return "\n".join(lines)
