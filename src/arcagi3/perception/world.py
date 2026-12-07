"""The board at its true resolution, as objects: world(board) and world_changes(before, after).

ARC-AGI-3 games place multi-colour sprites on a small grid and scale it up to 64x64. world() undoes
that from the screen alone (the ideas of Shehab Anwer's "lexicon view", Kaggle 2026-10-06; our own
numpy code):
1. native grid: the block size k the screen was scaled by (the largest k that divides most colour
   runs away from the screen's edges and leaves most k x k blocks one colour) and the world read
   back at that resolution (e.g. 11 x 11 cells instead of 64 x 64 pixels);
2. objects: 8-connected pieces of non-background cells, several colours allowed (the games'
   sprites usually are); a large multi-colour piece is a floor - its most common colour becomes one
   object, what sits on it is cut again (3 levels at most);
3. symbols: every distinct picture gets a name from its dominant colour and a hash of its pixels,
   the same in every process ("blue-a3f"); rotated or mirrored copies of one shape share a family
   (the name of its canonical orientation) and say their pose ("= blue-12c rot90");
4. world_changes: two boards compared by symbol - moved (in cells), became, appeared, disappeared.

For model.py (the world model): init() reads the layout with world(board) once, step() edits the
native cells and paints them back with World.paint() - an 11 x 11 world instead of 64 x 64 pixels
(the agents' parsers were most of the world model's cost in hx_wm4 / hx_wm5: lp85 rewrote its block
parser for every layout, r11l built a line drawer, ka59 repainted floors; the frontier models of
the schema-harness traces read tu93 as "content rendered 3x: 11x11 logical grid" first).
Its limits (the lexicon's measurements): ~23% of objects touch a same-colour neighbour (one piece),
and games drawn mostly by interface code (bp35, lf52, m0r0) have no clean grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

COLOR_NAMES = (
    "white", "offwhite", "lightgray", "gray", "darkgray", "black", "magenta", "pink",
    "red", "blue", "lightblue", "yellow", "orange", "maroon", "green", "purple",
)  # fmt: skip
HEX = "0123456789abcdef"
_EIGHT = np.ones((3, 3), dtype=bool)
# a multi-colour piece of at least MIN_FLOOR cells is cut into a floor (its commonest colour) and
# what sits on it. (2026-10-08, scene_bench dev games: a floor only from 5% of the board's cells
# took split sprites 21% -> 9% but merged ones 24% -> 47%; a floor only when it is thick, 1-cell
# frames kept whole, 22% -> 10% split but 25% -> 51% merged - many floors are lines)
MIN_FLOOR = 24
FRAMED_FILL = 0.9  # a piece filling this share of its bounding box with one inner part is a sprite


def is_floor(cells: np.ndarray, pts: np.ndarray, min_floor: int = MIN_FLOOR) -> bool:
    """A multi-colour connected piece (native cells pts) is a floor with things on it - to cut into
    its commonest colour and the rest - unless it is small (< min_floor cells) or a framed sprite:
    a near-solid rectangle (FRAMED_FILL of its box) whose other colours are one connected part (a
    border round a picture: cd82's boxes, g50t's player). A panel with several things on it is
    still a floor. (2026-10-22, the multi-colour pieces of random play, engine sprites as truth,
    one sprite or several right: dev games 69% -> 83%, held-out games 81% -> 81%.)"""
    vals = cells[pts[:, 0], pts[:, 1]]
    colours, counts = np.unique(vals, return_counts=True)
    if len(pts) < min_floor or len(colours) < 2:
        return False
    r0, c0 = pts.min(axis=0)
    r1, c1 = pts.max(axis=0)
    if len(pts) < FRAMED_FILL * (r1 - r0 + 1) * (c1 - c0 + 1):
        return True
    rest = np.zeros((r1 - r0 + 1, c1 - c0 + 1), dtype=bool)
    other = vals != colours[np.argmax(counts)]
    rest[pts[other, 0] - r0, pts[other, 1] - c0] = True
    return ndimage.label(rest, structure=_EIGHT)[1] > 1


def _interior_runs(g: np.ndarray) -> np.ndarray:
    """Lengths of one-colour runs along rows and columns that touch neither screen edge."""
    out = []
    for m in (g, g.T):
        for line in m:
            cuts = np.flatnonzero(line[1:] != line[:-1]) + 1
            if len(cuts) >= 2:
                out.append(np.diff(cuts))
    return np.concatenate(out) if out else np.zeros(0, dtype=int)


def _offset(bounds: np.ndarray, k: int) -> int:
    if not len(bounds):
        return 0
    votes = np.bincount(bounds % k, minlength=k)
    return int(np.argmax(votes))  # (ties: the smallest)


_FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
MIN_EDGES = 0.8  # share of the colour edges a cell size must put on its cells' borders
MAX_OFF = 0.125  # share of the non-background pixels (markers aside) off their cell's colour
RATIO = 0.85  # of a divisor's edge share a cell size must keep
TINY = 3  # pixels: a smaller one-colour blob is a marker drawn in screen pixels (ignored)


def _tiny(g: np.ndarray, size: int = TINY) -> np.ndarray:
    """Pixels of one-colour 4-connected blobs of at most size pixels: markers a game draws over
    its board in screen pixels (ar25's dots on a 3-px grid), not the board's cells."""
    out = np.zeros(g.shape, dtype=bool)
    for col in np.unique(g):
        lab, n = ndimage.label(g == col, structure=_FOUR)
        if n:
            sizes = np.bincount(lab.ravel())
            small = sizes <= size
            small[0] = False
            out |= small[lab]
    return out


def _edges_on_grid(g: np.ndarray, k: int, ignore: np.ndarray) -> tuple[float, tuple[int, int]]:
    """(share, offset): the most colour edges (between pixels no marker touches) that k-cells
    at one offset put on their borders, and that offset."""
    v = (g[:, 1:] != g[:, :-1]) & ~ignore[:, 1:] & ~ignore[:, :-1]  # (an edge before col c + 1)
    hz = (g[1:] != g[:-1]) & ~ignore[1:] & ~ignore[:-1]
    vc, hr = v.sum(axis=0), hz.sum(axis=1)
    total = vc.sum() + hr.sum()
    if total < 16:
        return 0.0, (0, 0)
    cols, rows = np.arange(1, g.shape[1]), np.arange(1, g.shape[0])
    return max(
        ((vc[(cols - ox) % k == 0].sum() + hr[(rows - oy) % k == 0].sum()) / total, (oy, ox))
        for oy in range(k)
        for ox in range(k)
    )


def _off_cells(g: np.ndarray, k: int, offset, ignore: np.ndarray) -> float:
    """The share of the non-background pixels (markers aside) that differ from their k-cell's
    commonest colour - not of all pixels: on a board of a few small sprites a wrong size leaves
    nearly all pixels right (the background), synthetic 1-px boards read as 2-4 px (2026-10-08)."""
    oy, ox = offset
    h, w = (g.shape[0] - oy) // k, (g.shape[1] - ox) // k
    region = g[oy : oy + h * k, ox : ox + w * k]
    up = np.repeat(np.repeat(cells_at(g, k, offset)[:h, :w], k, axis=0), k, axis=1)
    keep = ~ignore[oy : oy + h * k, ox : ox + w * k]
    vals, counts = np.unique(g, return_counts=True)
    fg = keep & (region != vals[np.argmax(counts)])
    return float(((region != up) & keep).sum() / max(1, fg.sum()))


def native_grid(board, scales=(8, 7, 6, 5, 4, 3, 2)):
    """(k, (row0, col0), native cells, edge share): the cell size the screen was drawn in, the
    first cell's pixel, the world at that resolution (each cell's most common colour, the lowest
    on ties) and the share of colour edges on the cells' borders. The largest k that puts
    MIN_EDGES of the edges on its borders with at most MAX_OFF of the pixels off their cells'
    colour; markers drawn in screen pixels (blobs of <= TINY pixels) are left out of both. k = 1
    when none fits. (2026-10-08, level starts: tuned on the dev games 79/83 right, held-out
    games 67/75, synthetic boards 297/300; the run-length rule before it 66/83, 64/75, ~99% -
    it fell to 1 on ar25's dots, sp80's and vc33's 4-px boards.)"""
    g = np.asarray(board, dtype=np.int16)
    h, w = g.shape
    ignore = _tiny(g)
    fits = {s: _edges_on_grid(g, s, ignore) for s in scales if 2 * s <= min(h, w)}
    for s in sorted(fits, reverse=True):
        share, off = fits[s]
        # (a multiple of the true size puts a fraction of its divisor's edges on its borders:
        # 6 on a 3-px board half of them - it must keep RATIO of every divisor's share)
        divisors = [fits[j][0] for j in fits if j < s and s % j == 0]
        if share < MIN_EDGES or any(share < RATIO * d for d in divisors):
            continue
        if _off_cells(g, s, off, ignore) <= MAX_OFF:
            return s, off, cells_at(g, s, off), share
    return 1, (0, 0), g.copy(), 1.0


def cells_at(board, k: int, offset: tuple[int, int]) -> np.ndarray:
    """The board read in k x k cells from pixel offset: each block's most common colour (the
    lowest on ties)."""
    g = np.asarray(board, dtype=np.int16)
    h, w = g.shape
    oy, ox = offset
    nh, nw = (h - oy) // k, (w - ox) // k
    vals = g[oy : oy + nh * k, ox : ox + nw * k].reshape(nh, k, nw, k).transpose(0, 2, 1, 3)
    vals = vals.reshape(nh, nw, k * k)
    counts = (vals[..., None] == np.arange(16)).sum(axis=2)
    return counts.argmax(axis=2).astype(np.int16)


def _variants(p: tuple) -> list[tuple[str, tuple]]:
    """The 8 rotations / mirrors of a picture, each with its name."""
    a = np.array(p)
    out = []
    for r in range(4):
        rot = np.rot90(a, -r)  # (clockwise)
        out.append((f"rot{90 * r}", tuple(map(tuple, rot.tolist()))))
        out.append((f"mirror+rot{90 * r}", tuple(map(tuple, rot[:, ::-1].tolist()))))
    return out


def _name(p: tuple) -> str:
    """'blue-a3f': the dominant colour and 3 hex digits of the picture's hash (tuples of ints hash
    the same in every process - only str / bytes hashing is randomised)."""
    vals = [v for row in p for v in row if v >= 0]
    dom = max(sorted(set(vals)), key=vals.count) if vals else 0
    return f"{COLOR_NAMES[dom]}-{hash(p) & 0xFFF:03x}"


@dataclass
class Obj:
    """An object of world(board): its cells in native coordinates."""

    symbol: str  # 'blue-a3f': the same picture has the same symbol in every frame
    cells: tuple[tuple[int, int], ...]  # (row, col) native cells, sorted
    colours: tuple[int, ...]
    depth: int = 0  # 0 = on the background, 1 = on a floor, ...
    floor: bool = False  # a large piece's most common colour: other objects sit on it
    parent: int | None = None  # the index of the floor it sits on
    # the shape's name in its canonical orientation, the same for all its rotated / mirrored copies
    # (None when this picture is that orientation), and how this picture is it: 'rot90', ...
    family: str | None = None
    pose: str | None = None
    picture: tuple = field(default=(), repr=False)  # rows of colours, -1 outside the object

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        rs = [r for r, _ in self.cells]
        cs = [c for _, c in self.cells]
        return min(rs), min(cs), max(rs), max(cs)

    @property
    def at(self) -> tuple[int, int]:
        """(row, col) of the top-left of its bounding box."""
        r0, c0, _, _ = self.bbox
        return r0, c0

    @property
    def size(self) -> int:
        return len(self.cells)


def make_obj(
    cells: np.ndarray, pts, level: int = 0, parent: int | None = None, floor: bool = False
) -> Obj:
    """The object of native cells pts (an (n, 2) array or (row, col) pairs) of a cell grid: its
    picture, symbol, family / pose and colours."""
    pts = np.asarray(sorted(set(map(tuple, np.asarray(pts).tolist()))), dtype=int).reshape(-1, 2)
    r0, c0 = pts.min(axis=0)
    r1, c1 = pts.max(axis=0)
    pic = np.full((r1 - r0 + 1, c1 - c0 + 1), -1, dtype=np.int16)
    pic[pts[:, 0] - r0, pts[:, 1] - c0] = cells[pts[:, 0], pts[:, 1]]
    picture = tuple(map(tuple, pic.tolist()))
    variants = _variants(picture)
    _, canon = min(variants, key=lambda v: v[1])
    sym = _name(picture)
    family = pose = None
    if canon != picture:  # (a rotated / mirrored copy of the canonical picture)
        family = _name(canon)
        pose = next(n for n, v in _variants(canon) if v == picture)
    cell_t = tuple((int(r), int(c)) for r, c in pts)
    colours = tuple(sorted({int(cells[r, c]) for r, c in cell_t}))
    return Obj(sym, cell_t, colours, level, floor, parent, family, pose, picture)


class World:
    """world(board): the board at its true resolution, as objects.

    scale, offset: each native cell is scale x scale pixels; cell (0, 0) starts at pixel offset
    cells: the native grid (rows x cols of colours); background: its most common colour
    residue: pixels the upscaled native grid does not reproduce (HUD drawn over it, margins)
    objects: list of Obj; find(symbol), at_cell(r, c); to_screen(r, c) -> the pixel (row, col)
    at a cell's centre (for ACTION6); to_native(row, col) -> the cell of a pixel;
    paint(board, cells) -> board with native cells (not -1) drawn back at their pixels;
    move(obj, dr, dc, cells=None) -> native cells with obj moved by (dr, dc) cells."""

    def __init__(self, board, grid: tuple | None = None, background: int | None = None):
        """grid: (k, (row0, col0)) to read the board with (a Scene reads a level's frames with
        the grid of its first one); background: its colour (default: the commonest cell)."""
        self.board = np.asarray(board, dtype=np.int16)
        if grid is None:
            self.scale, self.offset, self.cells, self.uniform = native_grid(self.board)
        else:
            self.scale, self.offset = grid[0], tuple(grid[1])
            self.cells = cells_at(self.board, self.scale, self.offset)
            self.uniform = 1.0
        vals, counts = np.unique(self.cells, return_counts=True)
        self.background = int(vals[np.argmax(counts)]) if background is None else background
        self.residue = int(
            (self.paint(np.full_like(self.board, -1), self.cells) != self.board).sum()
        )
        self.objects = self._objects()

    @property
    def shape(self) -> tuple[int, int]:
        return self.cells.shape

    def _objects(self, min_floor: int = MIN_FLOOR, depth: int = 3) -> list[Obj]:
        cells = self.cells
        out: list[Obj] = []

        def cut(mask: np.ndarray, level: int, parent: int | None) -> None:
            labels, n = ndimage.label(mask, structure=_EIGHT)
            for i in range(1, n + 1):
                pts = np.argwhere(labels == i)
                if level < depth and is_floor(cells, pts, min_floor):
                    vals = cells[pts[:, 0], pts[:, 1]]
                    floor = int(np.bincount(vals).argmax())
                    on_floor = vals == floor
                    if not on_floor.all():
                        me = len(out)
                        out.append(self._obj(pts[on_floor], level, parent, floor=True))
                        rest = np.zeros_like(mask)
                        rest[pts[~on_floor, 0], pts[~on_floor, 1]] = True
                        cut(rest, level + 1, me)
                        continue
                out.append(self._obj(pts, level, parent))

        cut(cells != self.background, 0, None)
        return out

    def _obj(self, pts: np.ndarray, level: int, parent: int | None, floor: bool = False) -> Obj:
        return make_obj(self.cells, pts, level, parent, floor)

    def find(self, symbol: str) -> list[Obj]:
        return [o for o in self.objects if o.symbol == symbol or o.family == symbol]

    def at_cell(self, r: int, c: int) -> list[Obj]:
        """The objects covering a native cell, the topmost (deepest) first."""
        hit = [o for o in self.objects if (r, c) in set(o.cells)]
        return sorted(hit, key=lambda o: -o.depth)

    def to_screen(self, r: int, c: int) -> tuple[int, int]:
        """The pixel (row, col) at the centre of native cell (r, c) - where ACTION6 clicks it."""
        k, (oy, ox) = self.scale, self.offset
        return oy + r * k + k // 2, ox + c * k + k // 2

    def to_native(self, row: int, col: int) -> tuple[int, int]:
        k, (oy, ox) = self.scale, self.offset
        return (row - oy) // k, (col - ox) // k

    def paint(self, board, cells) -> np.ndarray:
        """A copy of board with the native cells drawn at their pixels (cells of -1 left as they
        are) - step() edits world(board).cells and returns paint(board, cells)."""
        out = np.array(board, dtype=np.int16, copy=True)
        cells = np.asarray(cells)
        k, (oy, ox) = self.scale, self.offset
        up = np.repeat(np.repeat(cells, k, axis=0), k, axis=1)
        region = out[oy : oy + up.shape[0], ox : ox + up.shape[1]]
        up = up[: region.shape[0], : region.shape[1]]
        mask = up != -1
        region[mask] = up[mask]
        return out

    def move(self, obj: Obj, dr: int, dc: int, cells=None, under: int | None = None) -> np.ndarray:
        """Native cells with obj moved by (dr, dc) cells: its old cells get `under` (default: the
        colour of the floor it sits on, else the background), its picture is drawn at the new place
        (cells off the grid are dropped)."""
        out = np.array(self.cells if cells is None else cells, copy=True)
        if under is None:
            parent = self.objects[obj.parent] if obj.parent is not None else None
            under = parent.colours[0] if parent is not None else self.background
        for r, c in obj.cells:
            out[r, c] = under
        h, w = out.shape
        for r, c in obj.cells:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w:
                out[nr, nc] = self.cells[r, c]
        return out

    def text(self, max_kinds: int = 24, max_list: int = 8) -> str:
        """The board as a legend of symbols and their placements."""
        k, (oy, ox) = self.scale, self.offset
        h, w = self.shape
        bg = self.background
        groups: dict[str, list[Obj]] = {}
        for o in self.objects:
            groups.setdefault(o.symbol, []).append(o)
        order = sorted(groups, key=lambda s: min(o.at for o in groups[s]))
        head = (
            f"world {h}x{w} cells of {k}x{k} px, cell (0,0) at pixel (row {oy}, col {ox}); "
            f"background {HEX[bg]} ({COLOR_NAMES[bg]}); {self.residue} px off the grid (HUD)"
        )
        kinds = (
            f"{len(self.objects)} objects of {len(groups)} kinds (symbol xcount @ (row, col) of the "
            "top-left cell):"
        )
        lines = [head, kinds]
        for sym in order[:max_kinds]:
            objs = sorted(groups[sym], key=lambda o: o.at)
            ats = " ".join(f"({r},{c})" for r, c in (o.at for o in objs[:max_list]))
            more = f" ... +{len(objs) - max_list}" if len(objs) > max_list else ""
            tag = " (floor)" if objs[0].floor else ""
            lines.append(f"  {sym} x{len(objs)} @ {ats}{more}{tag}")
        lines.append("legend (. = not part of the object):")
        for sym in order[:max_kinds]:
            o = groups[sym][0]
            pic = ["".join("." if v < 0 else HEX[v] for v in row) for row in o.picture]
            rel = f" = {o.family} {o.pose}" if o.family else ""
            cols = ",".join(HEX[v] for v in o.colours)
            body = "/".join(pic) if len(pic) <= 6 and len(pic[0]) <= 12 else "(large)"
            lines.append(f"  {sym} {len(pic)}x{len(pic[0])} [{cols}]{rel}: {body}")
        if len(order) > max_kinds:
            lines.append(f"... {len(order) - max_kinds} more kinds")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.text()


def world(board) -> World:
    """The board at its true resolution, as objects (see World)."""
    return World(board)


@dataclass
class WorldMove:
    symbol: str
    before: tuple[int, int]  # (row, col) native top-left
    after: tuple[int, int]
    cells_before: frozenset  # native cells
    scale: int

    @property
    def dr(self) -> int:
        return self.after[0] - self.before[0]

    @property
    def dc(self) -> int:
        return self.after[1] - self.before[1]


def world_moves(before, after) -> dict:
    """Object-level change between two boards: {'moved': [WorldMove], 'became': [(sym0, sym1, at)],
    'appeared': [(sym, at)], 'disappeared': [(sym, at)], 'view': None or why the grids differ,
    'worlds': (World(before), World(after))}. Instances of one symbol are paired greedily by
    distance (floors left out)."""
    wa, wb = World(before), World(after)
    view = None
    if (wa.scale, wa.offset, wa.shape) != (wb.scale, wb.offset, wb.shape):
        view = (
            f"the view changed: cells of {wa.scale}x{wa.scale} px at {wa.offset} -> "
            f"{wb.scale}x{wb.scale} px at {wb.offset}"
        )

    def by_sym(wd: World) -> dict[str, list[Obj]]:
        d: dict[str, list[Obj]] = {}
        for o in wd.objects:
            if not o.floor:
                d.setdefault(o.symbol, []).append(o)
        return d

    a, b = by_sym(wa), by_sym(wb)
    moved, appeared, disappeared = [], [], []
    for sym in sorted(set(a) | set(b)):
        left, right = list(a.get(sym, [])), list(b.get(sym, []))
        same = [o for o in left if any(o.at == p.at for p in right)]
        left = [o for o in left if o not in same]
        right = [p for p in right if not any(p.at == o.at for o in same)]
        pairs = sorted(
            (abs(o.at[0] - p.at[0]) + abs(o.at[1] - p.at[1]), i, j)
            for i, o in enumerate(left)
            for j, p in enumerate(right)
        )
        used_l, used_r = set(), set()
        for _, i, j in pairs:
            if i in used_l or j in used_r:
                continue
            used_l.add(i)
            used_r.add(j)
            moved.append(
                WorldMove(sym, left[i].at, right[j].at, frozenset(left[i].cells), wa.scale)
            )
        disappeared += [(sym, o.at) for i, o in enumerate(left) if i not in used_l]
        appeared += [(sym, p.at) for j, p in enumerate(right) if j not in used_r]
    became = []
    for s0, at in list(disappeared):  # (one symbol replaced by another in place: a state change)
        for s1, at1 in appeared:
            if at1 == at:
                became.append((s0, s1, at))
                disappeared.remove((s0, at))
                appeared.remove((s1, at1))
                break
    return {
        "moved": moved,
        "became": became,
        "appeared": appeared,
        "disappeared": disappeared,
        "view": view,
        "worlds": (wa, wb),
    }


def world_changes(before, after, max_lines: int = 12) -> str:
    """What changed between two boards, by object and in native cells - e.g. 'blue-a3f moved
    (4,2)->(4,3) (+0 rows, +1 cols)'; 'no object changed' when none did."""
    ch = world_moves(before, after)
    lines = [ch["view"]] if ch["view"] else []
    lines += [
        f"{m.symbol} moved {m.before}->{m.after} ({m.dr:+d} rows, {m.dc:+d} cols)"
        for m in ch["moved"]
    ]
    lines += [f"{s0} became {s1} @ {at}" for s0, s1, at in ch["became"]]
    lines += [f"{s} appeared @ {at}" for s, at in ch["appeared"]]
    lines += [f"{s} disappeared from {at}" for s, at in ch["disappeared"]]
    if not lines:
        return "no object changed"
    if len(lines) > max_lines:
        lines = [*lines[:max_lines], f"... +{len(lines) - max_lines} more"]
    return "\n".join(lines)
