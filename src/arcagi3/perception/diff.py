"""What changed between two frames, described without any game knowledge.

Raw facts (changed cells) are always exact. Everything else is a heuristic grouping of
same-colour components, matched across the two frames:
  moved      - same colour and shape at another position (co-moving adjacent parts merged)
  recolored  - same cells, different colour
  resized    - same colour, overlapping, different cells (bars growing/shrinking, etc.)
  appeared / disappeared
Changed cells not covered by any of these are reported as unexplained.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from arcagi3.perception.components import Component, components

MAX_LINES = 12
# changed parts (components before + after) beyond which they are not grouped into objects: noise-like
# frames (thousands of 1-cell parts) took 1-2 s per diff, games' frames < 0.1 s (2026-10-02)
MAX_PARTS = 400


def hex_color(c: int) -> str:
    """A colour as the hex digit used everywhere else (look, change reports); other values as-is."""
    return "0123456789abcdef"[c] if 0 <= c < 16 else str(c)


@dataclass
class Moved:
    parts: list[tuple[Component, Component]]  # (before, after) per colour part
    dr: int
    dc: int
    ambiguous: bool = False  # several identical objects: the pairing is a guess

    @property
    def colors(self) -> list[int]:
        return sorted({b.color for b, _ in self.parts})

    @property
    def cells_before(self) -> frozenset[tuple[int, int]]:
        return frozenset().union(*(b.cells for b, _ in self.parts))

    @property
    def cells_after(self) -> frozenset[tuple[int, int]]:
        return frozenset().union(*(a.cells for _, a in self.parts))

    @property
    def bbox_before(self) -> tuple[int, int, int, int]:
        return _bbox(self.cells_before)


@dataclass
class Resized:
    before: Component
    after: Component


@dataclass
class Recolored:
    before: Component
    after: Component


@dataclass
class ChangeReport:
    n_changed: int = 0
    bbox: tuple[int, int, int, int] | None = None
    moved: list[Moved] = field(default_factory=list)
    resized: list[Resized] = field(default_factory=list)
    recolored: list[Recolored] = field(default_factory=list)
    appeared: list[Component] = field(default_factory=list)
    disappeared: list[Component] = field(default_factory=list)
    regions: list[Resized] = field(default_factory=list)  # big background regions that changed
    unexplained: frozenset[tuple[int, int]] = frozenset()
    ungrouped: int = 0  # changed parts when there were too many to group (MAX_PARTS)

    def text(self) -> str:
        if not self.n_changed:
            return "no change"
        lines = [f"{self.n_changed} cells changed ({_fmt_box(self.bbox)})", *self.object_lines()]
        if len(lines) > MAX_LINES:
            lines = lines[:MAX_LINES] + [f"... {len(lines) - MAX_LINES} more lines"]
        return "\n".join(lines)

    def object_lines(self) -> list[str]:
        """What the objects did, one line each (no header, all of them)."""
        if self.ungrouped:
            return [f"not grouped into objects: {self.ungrouped} parts changed (too many)"]
        lines = []
        for m in sorted(self.moved, key=lambda m: -len(m.cells_before)):
            (r0, c0, r1, c1) = m.bbox_before
            cols = "+".join(map(hex_color, m.colors))
            parts = f", {len(m.parts)} parts moving together" if len(m.parts) > 1 else ""
            verb = "moved?" if m.ambiguous else "moved"
            guess = " [guess: several identical objects]" if m.ambiguous else ""
            lines.append(
                f"{verb}: colour {cols} object ({len(m.cells_before)} cells, {r1 - r0 + 1}x{c1 - c0 + 1}"
                f"{parts}) at ({r0},{c0}) by ({m.dr:+d},{m.dc:+d}){guess}"
            )
        for x in self.recolored:
            lines.append(
                f"recolored: {x.before.n}-cell object at {x.before.origin} colour "
                f"{hex_color(x.before.color)} -> {hex_color(x.after.color)}"
            )
        for x in self.resized:
            b, a = x.before, x.after
            kind = "line" if b.is_line or a.is_line else "object"
            edge = b.edge() or a.edge()
            where = f" along {edge} edge" if kind == "line" and edge else ""
            lines.append(
                f"resized: colour {hex_color(b.color)} {kind}{where} {b.n} -> {a.n} cells "
                f"({_fmt_box(b.bbox)} -> {_fmt_box(a.bbox)})"
            )
        lines += _grouped("appeared", self.appeared)
        lines += _grouped("disappeared", self.disappeared)
        for x in self.regions:
            b, a = x.before, x.after
            delta = b.cells ^ a.cells
            verb = "grew" if a.n > b.n else "shrank" if a.n < b.n else "reshaped"
            lines.append(
                f"background region colour {hex_color(b.color)} {verb} {b.n} -> {a.n} cells "
                f"(changed part: {_fmt_box(_bbox(delta))})"
            )
        if self.unexplained:
            lines.append(
                f"unexplained: {len(self.unexplained)} cells ({_fmt_box(_bbox(self.unexplained))})"
            )
        return lines


@lru_cache(maxsize=16)
def _components_cached(data: bytes, shape: tuple[int, ...], dtype: str) -> list[Component]:
    return components(np.frombuffer(data, dtype=dtype).reshape(shape))


def _components(frame: np.ndarray) -> list[Component]:
    """components() of a frame, cached by content: a loop over a level's frames diffs each frame
    twice (as `after`, then as `before`). Callers must not change the returned list."""
    a = np.ascontiguousarray(frame)
    return _components_cached(a.tobytes(), a.shape, a.dtype.str)


def describe_change(before: np.ndarray, after: np.ndarray) -> ChangeReport:
    before, after = np.asarray(before), np.asarray(after)
    changed = before != after
    if not changed.any():
        return ChangeReport()
    rows, cols = np.nonzero(changed)
    report = ChangeReport(
        n_changed=int(changed.sum()),
        bbox=(int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max())),
    )

    near = changed.copy()  # changed cells + their 4-neighbours
    near[1:] |= changed[:-1]
    near[:-1] |= changed[1:]
    near[:, 1:] |= changed[:, :-1]
    near[:, :-1] |= changed[:, 1:]

    def touching(comps: list[Component]) -> list[Component]:
        return [c for c in comps if any(near[r, k] for r, k in c.cells)]

    cand_b, cand_a = touching(_components(before)), touching(_components(after))
    # components present identically in both frames only touch the change; they did not change
    same = {(c.color, c.cells) for c in cand_b} & {(c.color, c.cells) for c in cand_a}
    cand_b = [c for c in cand_b if (c.color, c.cells) not in same]
    cand_a = [c for c in cand_a if (c.color, c.cells) not in same]
    if len(cand_b) + len(cand_a) > MAX_PARTS:
        report.ungrouped = len(cand_b) + len(cand_a)
        return report

    pairs, ambiguous = _match_moves(cand_b, cand_a)
    moved_b = {id(b) for b, _ in pairs}
    moved_a = {id(a) for _, a in pairs}
    rest_b = [b for b in cand_b if id(b) not in moved_b]
    free_a = [a for a in cand_a if id(a) not in moved_a]
    report.moved = _group_moves(pairs, ambiguous)

    # same cells, other colour
    by_cells = {a.cells: a for a in free_a}
    for b in list(rest_b):
        a = by_cells.get(b.cells)
        if a is not None:
            report.recolored.append(Recolored(b, a))
            rest_b.remove(b)
            free_a.remove(a)

    # same colour, overlapping: grew / shrank / reshaped. Background regions change whenever
    # something moves over them; they are kept aside and reported only if they explain
    # changes nothing else does.
    region_pairs = []
    for b in list(rest_b):
        a = next((a for a in free_a if a.color == b.color and a.cells & b.cells), None)
        if a is not None:
            if b.is_region and a.is_region:
                region_pairs.append(Resized(b, a))
            else:
                report.resized.append(Resized(b, a))
            rest_b.remove(b)
            free_a.remove(a)

    report.disappeared = [b for b in rest_b if not b.is_region]
    report.appeared = [a for a in free_a if not a.is_region]

    explained: set[tuple[int, int]] = set()
    for m in report.moved:
        explained |= m.cells_before | m.cells_after
    for x in report.recolored:
        explained |= x.before.cells
    for x in report.resized:
        explained |= x.before.cells ^ x.after.cells
    for c in report.appeared + report.disappeared:
        explained |= c.cells
    for x in region_pairs:
        delta = x.before.cells ^ x.after.cells
        if delta - explained:
            report.regions.append(x)
            explained |= delta
    report.unexplained = frozenset(
        (int(r), int(c)) for r, c in zip(rows, cols) if (r, c) not in explained
    )
    return report


def _delta(b: Component, a: Component) -> tuple[int, int]:
    return a.bbox[0] - b.bbox[0], a.bbox[1] - b.bbox[1]


def _match_moves(cand_b: list[Component], cand_a: list[Component]):
    """Pair before/after components with the same colour and shape.

    Unique types pair directly; their displacements then vote for how to pair types with
    several identical copies (e.g. a row of dots all shifting together). Pairs from such
    types are marked ambiguous: one copy vanishing and another appearing looks the same.
    """

    def key(c: Component):
        return c.color, c.n, c.shape

    groups_a: dict[tuple, list[Component]] = defaultdict(list)
    for a in cand_a:
        groups_a[key(a)].append(a)
    groups_b: dict[tuple, list[Component]] = defaultdict(list)
    for b in cand_b:
        groups_b[key(b)].append(b)

    pairs: list[tuple[Component, Component]] = []
    votes: dict[tuple[int, int], int] = defaultdict(int)
    ambiguous: set[int] = set()
    for k, bs in groups_b.items():
        as_ = groups_a.get(k, [])
        if len(bs) == 1 and len(as_) == 1:
            pairs.append((bs[0], as_[0]))
            votes[_delta(bs[0], as_[0])] += bs[0].n
    for k, bs in groups_b.items():
        free = list(groups_a.get(k, []))
        if len(bs) == 1 and len(free) == 1 or not free:
            continue
        for b in sorted(bs, key=lambda c: (c.bbox[0], c.bbox[1])):
            if not free:
                break
            a = max(free, key=lambda a: (votes.get(_delta(b, a), 0), -sum(map(abs, _delta(b, a)))))
            free.remove(a)
            pairs.append((b, a))
            ambiguous.add(id(b))
    return pairs, ambiguous


def _group_moves(pairs: list[tuple[Component, Component]], ambiguous: set[int]) -> list[Moved]:
    """Merge moved parts with the same displacement that touch each other (8-neighbourhood)."""
    by_delta: dict[tuple[int, int], list[tuple[Component, Component]]] = defaultdict(list)
    for b, a in pairs:
        by_delta[_delta(b, a)].append((b, a))
    out = []
    for (dr, dc), items in by_delta.items():
        groups: list[list[tuple[Component, Component]]] = []
        for item in items:
            halo = {
                (r + i, c + j) for r, c in item[0].cells for i in (-1, 0, 1) for j in (-1, 0, 1)
            }
            touching = [g for g in groups if any(halo & p[0].cells for p in g)]
            merged = [item] + [p for g in touching for p in g]
            groups = [g for g in groups if g not in touching] + [merged]
        out += [Moved(g, dr, dc, all(id(b) in ambiguous for b, _ in g)) for g in groups]
    return out


def _grouped(verb: str, comps: list[Component]) -> list[str]:
    """One line per object type; repeated small things collapse into a count."""
    by_type: dict[tuple, list[Component]] = defaultdict(list)
    for c in comps:
        by_type[(c.color, c.size)].append(c)
    lines = []
    for (color, (h, w)), cs in sorted(by_type.items(), key=lambda kv: -sum(c.n for c in kv[1])):
        if len(cs) == 1:
            lines.append(
                f"{verb}: colour {hex_color(color)} object ({cs[0].n} cells, {h}x{w}) at {cs[0].origin}"
            )
        else:
            box = _bbox(frozenset().union(*(c.cells for c in cs)))
            lines.append(
                f"{verb}: {len(cs)} x colour {hex_color(color)} {h}x{w} objects ({_fmt_box(box)})"
            )
    return lines


def _bbox(cells) -> tuple[int, int, int, int]:
    rows = [r for r, _ in cells]
    cols = [c for _, c in cells]
    return min(rows), min(cols), max(rows), max(cols)


def _fmt_box(box) -> str:
    r0, c0, r1, c1 = box
    return f"rows {r0}-{r1}, cols {c0}-{c1}"


BAND = 3  # the frame's outer band where HUDs are drawn (as model.core.BORDER)


def view_shift(
    before: np.ndarray,
    after: np.ndarray,
    max_shift: int = 52,
    max_diagonal: int = 8,
    min_changed: int = 200,
) -> tuple[int, int, np.ndarray] | None:
    """(dy, dx, shifted) when most of a board change is the whole view moving (scrolling): what was
    at (r, c) is now at (r + dy, c + dx). shifted = before moved by it, with the newly shown edge
    taken from after and the border band from before, to diff against after. bp35's camera scroll
    was reported as "1286 cells changed" and 5 of 7 runs took it for moving enemies (2026-10-02).
    Only for changes spanning 60% of the board along the shift and half of it across: a big object
    moving over a plain background matches a shift too, but changes only a part of the board. A shift
    past 32 cells leaves a thin overlap: its changed cells must match there (90%), and so must 50
    cells of more than the background (ls20's dark surround matched itself 45-50 cells away). (Until
    2026-10-20 75% both ways and shifts up to 32: replayed v41 runs found 1 of bp35's 105 camera
    moves - its playfield is 41 of the 58 inner columns, uniform stretches leave a scroll's change
    ~60% of the rows, scrolls go up to 52 rows; now 104 right and 1 off by its 6-row tiling, 4 more
    pans in lf52. 7 Eden runs: bp35 366 of 370; random play on every level of the 25 games: no
    detection but bp35's, 43 of 43.)"""
    before, after = np.asarray(before), np.asarray(after)
    b0, b1 = before[BAND:-BAND, BAND:-BAND], after[BAND:-BAND, BAND:-BAND]
    changed = b0 != b1
    n = int(changed.sum())
    if n < min_changed:
        return None
    h, w = b0.shape
    rows, cols = np.nonzero(changed)
    rspan, cspan = rows.max() - rows.min() + 1, cols.max() - cols.min() + 1
    if max(rspan / h, cspan / w) < 0.6 or min(rspan / h, cspan / w) < 0.5:
        return None
    # scrolls go along one axis (bp35: 6-52 rows at once); diagonal ones are tried up to 8 cells
    shifts = [(d, 0) for d in range(-max_shift, max_shift + 1) if d and abs(d) < h - 4]
    shifts += [(0, d) for d in range(-max_shift, max_shift + 1) if d and abs(d) < w - 4]
    m8 = range(-max_diagonal, max_diagonal + 1)
    shifts += [(dy, dx) for dy in m8 for dx in m8 if dy and dx]
    bg = np.bincount(b1.ravel().astype(np.int64)).argmax()  # (after's most common colour)
    best = None
    for dy, dx in shifts:
        a = b1[max(0, dy) : h + min(0, dy), max(0, dx) : w + min(0, dx)]
        o = b0[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)]
        n_in = int(changed[max(0, dy) : h + min(0, dy), max(0, dx) : w + min(0, dx)].sum())
        if n_in < 100:
            continue
        m = int((a != o).sum())
        if max(abs(dy), abs(dx)) > 32 and (
            m > 0.1 * n_in or int(((a == o) & (a != bg)).sum()) < 50
        ):
            continue
        if best is None or m < best[0]:
            best = (m, dy, dx)
    if best is None:
        return None
    m, dy, dx = best
    if m > 0.2 * n:
        return None
    if (rspan < 0.6 * h if dy else cspan < 0.6 * w) or (
        dy and dx and min(rspan / h, cspan / w) < 0.6
    ):
        return None  # (along the shift: 60% of the board)
    shifted = after.copy()
    inner = shifted[BAND:-BAND, BAND:-BAND]  # (a view)
    inner[max(0, dy) : h + min(0, dy), max(0, dx) : w + min(0, dx)] = b0[
        max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)
    ]
    band = np.ones(before.shape, bool)
    band[BAND:-BAND, BAND:-BAND] = False
    shifted[band] = before[band]
    return dy, dx, shifted
