"""A level's objects with stable names, frame to frame: Scene(first_frame).update(frame) -> events.

world(board) reads one frame (perception/world.py: the true cell size, the background, objects
by picture). A Scene keeps that view over a level and gives every object a name that stays with
it - a letter: "A" moved, turned or changed its picture and is still "A"; an object that appears
gets a new letter, never one used before on the level (describe() says what it looks like now:
"green square A"). Only the engine's ways of drawing are
assumed (sprites of fixed pictures on a grid of cells, drawn over each other), not any game's:
- the cell grid (size, offset) and the background colour are read once, from the level's first
  frame (a later frame can be ambiguous: a board half covered, an animation);
- an object none of whose cells changed is the same object, where it was;
- an object the change touched is looked for by its picture in the new frame: where it was;
  else the nearest place it fits exactly (moved); else the nearest place a rotation or mirror
  image of it fits (turned) - not over cells other objects hold;
- an object partly covered by one that moved over it is still there (hidden in part);
- what is left of the change is cut into pieces: a piece where a lost object was is that object
  with another picture (changed); floor a moved object uncovered joins its floor; the rest
  appeared (new names); objects not found disappeared;
- pieces cut from one connected group (a line with dots on it, a floor and what it carries)
  that move together are one object from then on; pieces once seen apart stay apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from arcagi3.perception.world import (
    COLOR_NAMES,
    HEX,
    MIN_FLOOR,
    Obj,
    World,
    _variants,
    is_floor,
    make_obj,
)

SEARCH = float(
    __import__("os").environ.get("ARC3_SEARCH", "1.0")
)  # the farthest an object is looked for after an action, as a share of the grid's size
# (lp85's tiles jump 21 of 32 cells; undo returns things anywhere - nearest first anyway)
BIG = 256  # cells: a bigger object (a floor, walls) is only looked for nearby
NEAR = 4  # cells: how near
NEAR_CHANGE = 3  # cells: how far an object can move while it changes its picture and keep its name
_EIGHT = np.ones((3, 3), dtype=bool)


@dataclass
class Thing:
    """An object of the scene: its name for the level and its current picture."""

    name: str
    obj: Obj  # cells (native), colours, picture, symbol, family / pose
    origin: int | None = None  # the connected group it was cut from (None: seen apart from it)

    @property
    def cells(self) -> frozenset:
        return frozenset(self.obj.cells)

    @property
    def symbol(self) -> str:
        return self.obj.symbol


@dataclass
class Event:
    kind: str  # moved / turned / changed / appeared / disappeared
    name: str
    before: Obj | None
    after: Obj | None
    dr: int = 0  # cells
    dc: int = 0


def _template(picture: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rows, cols, colours) of a picture's cells, relative to its top-left."""
    pic = np.asarray(picture)
    r, c = np.nonzero(pic >= 0)
    return r, c, pic[r, c]


def _colours(o: Obj) -> dict:
    """An object's cells and their colours."""
    r0, c0 = o.at
    return {(r, c): o.picture[r - r0][c - c0] for r, c in o.cells}


@dataclass
class Scene:
    """Scene(frame): the level's objects; update(frame) -> the events of the change to it."""

    frame: np.ndarray
    hud: np.ndarray | None = None  # pixels that are no board (HUD bars), left out
    things: list[Thing] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._used: set[str] = set()
        self._groups = 0
        self._gone: dict[tuple, str] = {}  # (picture, place) -> the name of one that went
        self.frame = self._masked(np.asarray(self.frame, dtype=np.int16), self.frame)
        w = World(self.frame)
        self.grid = (w.scale, w.offset)
        self.background = w.background
        self.cells = w.cells
        self.world = w
        groups = self._components(w.cells != w.background)
        self.things = [
            Thing(self._new_name(o), o, self._origin(groups, o)) for o in self._order(w.objects)
        ]

    # ---- naming -----------------------------------------------------------------------------
    def _new_name(self, o: Obj) -> str:
        """The next letter - A, B, ... Z, AA, AB ... - never reused on the level (the colour and
        shape are describe()'s: they can change, the letter stays with the object)."""
        n = len(self._used)
        name = ""
        while True:
            n, r = divmod(n, 26)
            name = chr(65 + r) + name
            if not n:
                break
            n -= 1
        self._used.add(name)
        return name

    @staticmethod
    def _order(objs):
        return sorted(objs, key=lambda o: (o.at, -len(o.cells)))

    def _components(self, mask: np.ndarray) -> np.ndarray:
        labels, _ = ndimage.label(mask, structure=_EIGHT)
        base = self._groups
        self._groups += int(labels.max()) + 1
        return np.where(labels > 0, labels + base, 0)

    @staticmethod
    def _origin(groups: np.ndarray, o: Obj) -> int | None:
        r, c = o.cells[0]
        g = int(groups[r, c])
        return g or None

    # ---- frames -----------------------------------------------------------------------------
    def _masked(self, frame: np.ndarray, ref) -> np.ndarray:
        """frame with the HUD's pixels as in ref (no object changes there)."""
        if self.hud is None:
            return frame
        out = np.array(frame, copy=True)
        out[self.hud] = np.asarray(ref)[self.hud]
        return out

    def _changed(self, before: np.ndarray, after: np.ndarray) -> set:
        k, (oy, ox) = self.grid
        h, w = self.cells.shape
        rows, cols = np.nonzero(before != after)
        out = set()
        for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
            rr, cc = (r - oy) // k, (c - ox) // k
            if 0 <= rr < h and 0 <= cc < w:
                out.add((rr, cc))
        return out

    # ---- finding an object in the new frame --------------------------------------------------
    def _places(self, t: Thing, pic, new, blocked, changed, limit: int = 1):
        """Up to limit nearest places (distance, dr, dc, cells) where the picture pic, drawn at
        t's top-left shifted by (dr, dc), fits the new cells exactly - not over blocked cells,
        and touching a changed cell unless it is where t was. (All shifts at once: candidates
        are where its rarest colour is now.)"""
        h, w = new.shape
        r0, c0 = t.obj.at
        reach = SEARCH * max(h, w) if len(t.obj.cells) <= BIG else NEAR
        rr, cc, vv = _template(pic)
        counts = np.bincount(new.ravel(), minlength=16)
        a = int(np.argmin(counts[vv]))  # (the template cell whose colour is rarest on the board)
        pr, pc = np.nonzero(new == vv[a])
        dr, dc = pr - (r0 + rr[a]), pc - (c0 + cc[a])
        dist = np.abs(dr) + np.abs(dc)
        keep = dist <= reach
        dr, dc, dist = dr[keep], dc[keep], dist[keep]
        if not len(dr):
            return []
        R = rr[:, None] + r0 + dr[None, :]  # (template cells x shifts)
        C = cc[:, None] + c0 + dc[None, :]
        inside = ((R >= 0) & (R < h) & (C >= 0) & (C < w)).all(axis=0)
        R, C = np.clip(R, 0, h - 1), np.clip(C, 0, w - 1)
        fits = inside & (new[R, C] == vv[:, None]).all(axis=0) & ~blocked[R, C].any(axis=0)
        here = (dr == 0) & (dc == 0)
        fits &= here | changed[R, C].any(axis=0)  # (a copy that did not change: not where it went)
        out = []
        for i in np.nonzero(fits)[0][np.argsort(dist[fits], kind="stable")][:limit]:
            cells = frozenset(zip(R[:, i].tolist(), C[:, i].tolist(), strict=True))
            out.append((int(dist[i]), int(dr[i]), int(dc[i]), cells))
        return out

    def _fit(self, t: Thing, new: np.ndarray, blocked: np.ndarray, changed: np.ndarray):
        """(cost, kind, cells, dr, dc) of the best place t's picture (or a turned one) fits in the
        new cells, or None (turning costs half a cell more than the same shift)."""
        best = None
        poses = [("same", t.obj.picture)]
        poses += [
            ("turned", p) for n, p in _variants(t.obj.picture) if n != "rot0" and p != t.obj.picture
        ]
        for kind, pic in poses:
            extra = 0.5 if kind == "turned" else 0.0
            for dist, d_r, d_c, cells in self._places(t, pic, new, blocked, changed):
                if best is None or dist + extra < best[0]:
                    best = (dist + extra, kind, cells, d_r, d_c)
        return best

    def _assign(self, ts: list[Thing], new, blocked, changed):
        """Objects of one picture matched to its places together, least total distance first
        (lp85's tiles of a colour all moved one slot round a ring: nearest-first sent one of
        them two slots and left another in place). [(thing, (dist, dr, dc, cells))]"""
        from scipy.optimize import linear_sum_assignment

        cand = [self._places(t, t.obj.picture, new, blocked, changed, limit=8) for t in ts]
        spots = sorted({c[3] for cs in cand for c in cs}, key=lambda x: min(x))
        if not spots:
            return []
        index = {sp: j for j, sp in enumerate(spots)}
        cost = np.full((len(ts), len(spots)), 1e6)
        for i, cs in enumerate(cand):
            for c in cs:
                cost[i, index[c[3]]] = c[0]
        rows, cols = linear_sum_assignment(cost)
        out = []
        for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
            if cost[i, j] < 1e6:
                c = next(c for c in cand[i] if c[3] == spots[j])
                out.append((ts[i], c))
        return out

    # ---- update -----------------------------------------------------------------------------
    def update(self, frame, hud: np.ndarray | None = None) -> list[Event]:
        if hud is not None:
            self.hud = hud
        frame = self._masked(np.asarray(frame, dtype=np.int16), self.frame)
        changed_set = self._changed(self.frame, frame)
        if not changed_set:
            self.frame = frame
            return []
        nw = World(frame, grid=self.grid, background=self.background)
        new = nw.cells
        h, w = new.shape
        changed = np.zeros((h, w), bool)
        for r, c in changed_set:
            changed[r, c] = True
        kept = [t for t in self.things if not (t.cells & changed_set)]
        touched = sorted(
            (t for t in self.things if t.cells & changed_set), key=lambda t: -len(t.obj.cells)
        )
        blocked = np.zeros((h, w), bool)  # cells objects hold now
        for t in kept:
            for r, c in t.obj.cells:
                blocked[r, c] = True
        result = list(kept)
        events: list[Event] = []
        moved: list[tuple[Thing, int, int]] = []
        # 1. its outline still there with other colours: changed in place (a tile that toggled
        #    is no move of its look-alike to it - ft09: recolours read as moves, 2026-10-07)
        #    - unless its old picture is elsewhere in the change (lp85's tiles moved one slot
        #    round a ring: each slot shows another tile; the pictures are matched below)
        outline = {frozenset(o.cells): o for o in nw.objects}
        moving = set()  # (its old picture is somewhere else the change touched: it may have moved)
        for t in touched:
            o = outline.get(t.cells)
            if o is None or o.symbol == t.symbol:
                continue
            places = self._places(t, t.obj.picture, new, blocked, changed, limit=2)
            if any((dr, dc) != (0, 0) for _, dr, dc, _ in places):
                moving.add(t.name)
        pending, inplace = [], []
        for t in touched:
            o = outline.get(t.cells)
            if o is None or t.name in moving:
                pending.append(t)
            else:
                inplace.append(t)  # (settled after the moves: one can have moved onto it)

        # 2. touched objects found by their pictures: several of one picture together (least
        #    total distance), then each alone (cheapest fit first; a fit a better one took the
        #    cells of is looked for again)
        mover_cells: set = set()

        def claim(t, kind, cells, dr, dc):
            for r, c in cells:
                blocked[r, c] = True
            if (kind, dr, dc) != ("same", 0, 0):
                mover_cells.update(cells)
            o = make_obj(new, list(cells))
            nt = Thing(t.name, o, t.origin)
            result.append(nt)
            pending.remove(t)
            if (kind, dr, dc) != ("same", 0, 0):
                ev = Event("moved" if kind == "same" else "turned", t.name, t.obj, o, dr, dc)
                events.append(ev)
                moved.append((nt, dr, dc))

        by_picture: dict[str, list[Thing]] = {}
        for t in pending:
            by_picture.setdefault(t.symbol, []).append(t)
        for ts in by_picture.values():
            if len(ts) < 2:
                continue
            for t, (_, dr, dc, cells) in sorted(
                self._assign(ts, new, blocked, changed), key=lambda x: x[1][0]
            ):
                if not blocked[tuple(np.array(sorted(cells)).T)].any():
                    claim(t, "same", cells, dr, dc)
        for _ in range(3):
            fits = [(self._fit(t, new, blocked, changed), t) for t in pending]
            fits = sorted(((f, t) for f, t in fits if f), key=lambda x: x[0][0])
            if not fits:
                break
            taken = set()
            for (_, kind, cells, dr, dc), t in fits:
                if cells & taken:
                    continue
                taken |= cells
                claim(t, kind, cells, dr, dc)
        # 2b. the same outline, settled now: cells an object that moved now covers are hidden,
        #     not its new colours - dc22's player stepped into a piece: the piece read as
        #     "changed: now [9999/9999/99ee/99ee]" and the player "disappeared" (2026-10-08);
        #     what still differs is a change of its own
        for t in inplace:
            old = _colours(t.obj)
            cover = t.cells & mover_cells
            if len(cover) > 0.7 * len(t.cells):  # (all but hidden: settled by the steps below)
                pending.append(t)
                continue
            diff = {rc for rc in t.cells - cover if new[rc] != old[rc]}
            for r, c in t.cells:
                blocked[r, c] = True
            if not diff:
                result.append(Thing(t.name, t.obj, t.origin))  # (the same, hidden in part)
                continue
            grid = np.array(new, copy=True)
            for rc in cover:
                grid[rc] = old[rc]
            o = make_obj(grid, list(t.cells))
            result.append(Thing(t.name, o, t.origin))
            events.append(Event("changed", t.name, t.obj, o))
        # 3. partly covered by another object: still there, hidden in part - its other cells
        #    show something that is no background and reaches beyond it (an object over it, not
        #    a change of its own picture)
        shown = new != self.background
        over, _ = ndimage.label(shown & ~blocked, structure=_EIGHT)
        for t in list(pending):
            rr, cc, vv = _template(t.obj.picture)
            R, C = rr + t.obj.at[0], cc + t.obj.at[1]
            show = new[R, C] == vv
            if show.all() or show.mean() < 0.3:
                continue
            mine = set(zip(R.tolist(), C.tolist(), strict=True))
            covered = blocked[R, C] & ~show
            for i in np.nonzero(~show & ~covered & shown[R, C])[0]:
                lab = over[R[i], C[i]]
                if lab and any(tuple(q) not in mine for q in np.argwhere(over == lab)[:400]):
                    covered[i] = True
            if (show | covered).all():
                result.append(Thing(t.name, t.obj, t.origin))
                pending.remove(t)
        # 4. what is left of the change: pieces - an object's new picture, uncovered floor, new
        held = blocked.copy()
        for t in result:
            for r, c in t.obj.cells:
                held[r, c] = True
        left = (new != self.background) & ~held
        pieces = self._pieces(new, left)
        lost = list(pending)
        pairs = sorted(
            (
                (-len(t.cells & frozenset(map(tuple, p.tolist()))), i, j)
                for i, t in enumerate(lost)
                for j, p in enumerate(pieces)
                if t.cells & frozenset(map(tuple, p.tolist()))
            ),
        )

        # (then a lost object and a piece near it that shares a colour and is about its size: it
        # moved and changed at once - a box grabbed and recoloured, an animated fill; they got
        # new names: "green1 -> green17 whenever its pixels changed", 2026-10-08 feedback)
        def near(t: Thing, p: np.ndarray) -> float | None:
            (r0, c0), (pr, pc) = t.obj.at, p.min(axis=0)
            d = abs(int(pr) - r0) + abs(int(pc) - c0)
            size = len(p) / max(1, len(t.obj.cells))
            shared = set(t.obj.colours) & set(new[p[:, 0], p[:, 1]].tolist())
            if d <= NEAR_CHANGE and shared and 0.5 <= size <= 2.0:
                return 1000 + d
            return None

        pairs += sorted(
            (c, i, j)
            for i, t in enumerate(lost)
            for j, p in enumerate(pieces)
            if (c := near(t, p)) is not None
        )
        used_t, used_p = set(), set()
        for _, i, j in pairs:
            if i in used_t or j in used_p:
                continue
            used_t.add(i)
            used_p.add(j)
            t = lost[i]
            o = make_obj(new, pieces[j])
            result.append(Thing(t.name, o, t.origin))
            dr, dc = o.at[0] - t.obj.at[0], o.at[1] - t.obj.at[1]
            if t.cells & frozenset(o.cells):
                dr = dc = 0  # (where it was: changed in place)
            events.append(Event("changed", t.name, t.obj, o, dr, dc))

        # (then farther: a lost object and a piece of its size sharing a colour, each the other's
        # only such match - it jumped and changed at once: ka59's player 6 rows up as its look
        # flipped, its charge piece 15 columns away as it filled; they read as one gone and one
        # new, 2026-10-22)
        def same_size(t: Thing, p: np.ndarray) -> bool:
            r0, c0, r1, c1 = t.obj.bbox
            h, w = int(p[:, 0].max() - p[:, 0].min()), int(p[:, 1].max() - p[:, 1].min())
            shared = set(t.obj.colours) & set(new[p[:, 0], p[:, 1]].tolist())
            return (h, w) == (r1 - r0, c1 - c0) and bool(shared)

        free_t = [i for i in range(len(lost)) if i not in used_t]
        free_p = [j for j in range(len(pieces)) if j not in used_p]
        match = {i: [j for j in free_p if same_size(lost[i], pieces[j])] for i in free_t}
        for i, js in match.items():
            if len(js) == 1 and sum(js[0] in m for m in match.values()) == 1:
                j = js[0]
                used_t.add(i)
                used_p.add(j)
                t = lost[i]
                o = make_obj(new, pieces[j])
                result.append(Thing(t.name, o, t.origin))
                dr, dc = o.at[0] - t.obj.at[0], o.at[1] - t.obj.at[1]
                events.append(Event("changed", t.name, t.obj, o, dr, dc))
        groups = self._components(left)
        for j, p in enumerate(pieces):
            if j in used_p:
                continue
            if self._absorb(result, new, p):
                continue
            o = make_obj(new, p)
            back = self._gone.pop((o.symbol, o.at), None)  # (the same picture where one went)
            name = back if back and not any(t.name == back for t in result) else self._new_name(o)
            result.append(Thing(name, o, self._origin(groups, o)))
            events.append(Event("appeared", name, None, o))
        for i, t in enumerate(lost):
            if i not in used_t:
                self._gone[(t.obj.symbol, t.obj.at)] = t.name
                events.append(Event("disappeared", t.name, t.obj, None))
        result, events = self._merge(result, events, moved, new)
        events = self._quiet(events)
        self.things = sorted(result, key=lambda t: (t.obj.at, -len(t.obj.cells)))
        self.frame = frame
        self.cells = new
        self.world = nw
        return events

    @staticmethod
    def _quiet(events: list[Event]) -> list[Event]:
        """Without the changes of large objects (a floor, walls) that are only where moved, turned,
        appearing or disappearing objects were or are - one walked over it (ls20's floor, g50t's
        maze "changed" on every step)."""
        busy: set = set()
        for e in events:
            if e.kind != "changed":
                for o in (e.before, e.after):
                    if o is not None:
                        busy |= set(o.cells)
        out = []
        for e in events:
            if e.kind == "changed" and len(e.before.cells) > BIG // 4:
                diff = set(e.before.cells) ^ set(e.after.cells)
                old, new = _colours(e.before), _colours(e.after)
                diff |= {rc for rc in old.keys() & new.keys() if old[rc] != new[rc]}
                if diff <= busy:
                    continue
            out.append(e)
        return out

    def _pieces(self, new: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
        """The leftover cells cut as world() cuts a board: connected parts, a large multi-colour
        part into its floor and what is on it."""
        min_floor = MIN_FLOOR
        out = []

        def cut(m: np.ndarray, depth: int) -> None:
            labels, n = ndimage.label(m, structure=_EIGHT)
            for i in range(1, n + 1):
                pts = np.argwhere(labels == i)
                vals = new[pts[:, 0], pts[:, 1]]
                if depth < 3 and is_floor(new, pts, min_floor):
                    floor = int(np.bincount(vals).argmax())
                    on = vals == floor
                    out.append(pts[on])
                    rest = np.zeros_like(m)
                    rest[pts[~on, 0], pts[~on, 1]] = True
                    cut(rest, depth + 1)
                else:
                    out.append(pts)

        cut(mask, 0)
        return out

    def _absorb(self, things: list[Thing], new: np.ndarray, p: np.ndarray) -> bool:
        """A one-colour piece touching an object of only that colour (a floor uncovered by an
        object that moved off it) becomes part of that object."""
        vals = set(new[p[:, 0], p[:, 1]].tolist())
        if len(vals) != 1:
            return False
        colour = vals.pop()
        cells = set(map(tuple, p.tolist()))
        ring = {(r + i, c + j) for r, c in cells for i in (-1, 0, 1) for j in (-1, 0, 1)} - cells
        for k, t in enumerate(things):
            if t.obj.colours == (colour,) and ring & t.cells:
                # (its own cells keep their colours: some can be under another object now - read
                # from the frame, dc22's floor took the player's colour where it stood, no longer
                # matched itself and split under new names, 2026-10-08)
                grid = np.array(new, copy=True)
                for (r, c), v in _colours(t.obj).items():
                    grid[r, c] = v
                things[k] = Thing(t.name, make_obj(grid, list(t.cells | cells)), t.origin)
                return True
        return False

    def _merge(self, things, events, moved, new):
        """Pieces of one connected group that moved the same way are one object (the largest
        piece's name; the others' names go); pieces of the group that did something else are
        no part of it any more."""
        shift = {nt.name: (dr, dc) for nt, dr, dc in moved}
        by_group: dict[int, list[Thing]] = {}
        for t in things:
            if t.origin is not None:
                by_group.setdefault(t.origin, []).append(t)
        drop: set[str] = set()
        for members in by_group.values():
            movers = [m for m in members if m.name in shift]
            if not movers:
                continue
            ways: dict[tuple, list[Thing]] = {}
            for m in movers:
                ways.setdefault(shift[m.name], []).append(m)
            for m in members:
                if m.name not in shift:
                    m.origin = None  # (stayed while its group moved: apart from now on)
            for way, ms in ways.items():
                if len(ms) < 2:
                    ms[0].origin = None if len(ways) > 1 else ms[0].origin
                    continue
                keep = max(ms, key=lambda m: len(m.obj.cells))
                cells = frozenset().union(*(m.cells for m in ms))
                o = make_obj(new, list(cells))
                olds = [e.before for e in events if e.name in {m.name for m in ms} and e.before]
                before = make_obj(self.cells, [rc for b in olds for rc in b.cells])
                names = {m.name for m in ms}
                drop |= names - {keep.name}
                keep.obj = o
                events = [e for e in events if e.name not in names]
                events.append(Event("moved", keep.name, before, o, *way))
        things = [t for t in things if t.name not in drop]
        return things, events

    # ---- views ------------------------------------------------------------------------------
    def find(self, name: str) -> Thing | None:
        return next((t for t in self.things if t.name == name), None)

    @staticmethod
    def picture(o: Obj) -> str:
        pic = ["".join("." if v < 0 else HEX[v] for v in row) for row in o.picture]
        if len(pic) <= 6 and len(pic[0]) <= 12:
            return "/".join(pic)
        return f"{len(pic)}x{len(pic[0])}, colours {','.join(HEX[v] for v in o.colours)}"


# ---- words: what an object looks like, a list of the board's objects, what they did ---------------
AREA = 0.15  # an object holding this share of the board's cells (or BIG cells) is an "area"
GROUP_SAME = 3  # this many objects of one look and size are listed as one entry
MAX_LISTED = 40  # entries of an object list


def shape_word(picture: tuple) -> str:
    """dot / bar / square / rectangle / box (a border round another picture) / frame (a hollow
    border) / cross / diagonal / shape - from the picture's cells (-1: not the object's)."""
    a = np.asarray(picture)
    m = a >= 0
    h, w = a.shape
    n = int(m.sum())
    if n == 1:
        return "dot"
    if m.all():
        border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
        inner = a[1:-1, 1:-1]
        if h >= 3 and w >= 3 and len(set(border.tolist())) == 1 and not (inner == border[0]).all():
            return "box"
        if min(h, w) == 1:
            return "bar"
        return "square" if h == w else "rectangle"
    ring = m[0].all() and m[-1].all() and m[:, 0].all() and m[:, -1].all()
    if h >= 3 and w >= 3 and ring and not m[1:-1, 1:-1].any():
        return "frame"
    main = all(m[i, i] for i in range(h)) if h == w else False
    anti = all(m[i, h - 1 - i] for i in range(h)) if h == w else False
    if h == w >= 3 and n == h and (main or anti):
        return "diagonal"
    if h >= 3 and w >= 3 and h % 2 and w % 2:
        plus = np.zeros_like(m)
        plus[h // 2, :] = True
        plus[:, w // 2] = True
        if (m == plus).all():
            return "cross"
    return "shape"


def colour_word(picture: tuple) -> str:
    """The commonest colour's name; with a second colour of a quarter of the cells or more, both:
    'blue/black'."""
    vals = [v for row in picture for v in row if v >= 0]
    counts = sorted(((vals.count(v), -v) for v in set(vals)), reverse=True)
    first = COLOR_NAMES[-counts[0][1]]
    if len(counts) > 1 and counts[1][0] >= 0.25 * len(vals):
        return f"{first}/{COLOR_NAMES[-counts[1][1]]}"
    return first


def _names(es: list[Event]) -> str:
    names = [e.name for e in es]
    more = f" and {len(names) - 8} more" if len(names) > 8 else ""
    return ", ".join(names[:8]) + more


def _pose(before: Obj, after: Obj) -> str:
    """How after's picture is before's turned: rot90 / mirror / mirror rot90 ..."""
    for name, pic in _variants(before.picture):
        if pic == after.picture:
            return name.replace("mirror+rot0", "mirror").replace("+", " ")
    return "turned"


def _recolour(before: Obj, after: Obj) -> str:
    """The colour changes of the cells an object kept, commonest first ('d->c x6'), and how many
    cells it gained or lost ('+3 cells'); '' if none. (One that moved: its pictures compared
    from their top-left cells.)"""
    old, new = _colours(before), _colours(after)
    if before.at != after.at:
        (r0, c0), (r1, c1) = before.at, after.at
        new = {(r - r1 + r0, c - c1 + c0): v for (r, c), v in new.items()}
    pairs: dict = {}
    for rc in old.keys() & new.keys():
        if old[rc] != new[rc]:
            pairs[(old[rc], new[rc])] = pairs.get((old[rc], new[rc]), 0) + 1
    parts = [f"{HEX[a]}->{HEX[b]} x{n}" for (a, b), n in sorted(pairs.items(), key=lambda x: -x[1])]
    grown = len(new) - len(old)
    if grown:
        parts.append(f"{grown:+d} cells")
    return ", ".join(parts[:4])


class Words:
    """A scene's objects in words, at frame pixels: describe(), label(), listing(), events_text()."""

    def __init__(self, scene: Scene) -> None:
        self.scene = scene

    def box(self, cells) -> tuple[int, int, int, int]:
        """(row, col, height, width) in frame pixels of native cells."""
        k, (oy, ox) = self.scene.grid
        rs = [r for r, _ in cells]
        cs = [c for _, c in cells]
        h, w = (max(rs) - min(rs) + 1) * k, (max(cs) - min(cs) + 1) * k
        return oy + min(rs) * k, ox + min(cs) * k, h, w

    def describe(self, o: Obj) -> str:
        """'green square', 'blue/black box', 'black area' - its look now."""
        h, w = self.scene.cells.shape
        if len(o.cells) >= min(BIG, AREA * h * w):
            return f"{colour_word(o.picture)} area"
        return f"{colour_word(o.picture)} {shape_word(o.picture)}"

    def label(self, name: str, o: Obj) -> str:
        return f"{self.describe(o)} {name}"

    def listing(self, max_entries: int = MAX_LISTED) -> str:
        """'green square A (42,48) 3x3; yellow squares D, E, F (9,0) (9,3) (9,6) 3x3 each; ...' -
        each object's top-left pixel (row, col) and size in pixels, by place."""
        things = sorted(self.scene.things, key=lambda t: (t.obj.at, -len(t.obj.cells)))
        groups: dict = {}
        for t in things:
            r, c, hh, ww = self.box(t.obj.cells)
            groups.setdefault((self.describe(t.obj), hh, ww), []).append((t.name, r, c))
        entries = []
        for (desc, hh, ww), members in groups.items():
            if len(members) >= GROUP_SAME:
                names = ", ".join(n for n, _, _ in members)
                places = " ".join(f"({r},{c})" for _, r, c in members)
                plural = desc + ("es" if desc.endswith(("x", "s")) else "s")
                entries.append((members[0][1:], f"{plural} {names} {places} {hh}x{ww} each"))
            else:
                entries += [((r, c), f"{desc} {n} ({r},{c}) {hh}x{ww}") for n, r, c in members]
        entries.sort()
        text = "; ".join(e for _, e in entries[:max_entries])
        if len(entries) > max_entries:
            text += f"; ... {len(entries) - max_entries} more"
        return text

    def _one(self, e: Event, o: Obj) -> str:
        return self.label(e.name, o)

    def events_text(self, events: list[Event]) -> str:
        """What the objects did, one clause each, objects that did the same together: moves and
        turns, then appearances and disappearances, then changes (with their cells' colour
        changes, e.g. 'd->c x6')."""
        k = self.scene.grid[0]
        groups: dict = {}
        order = {"moved": 0, "turned": 0, "appeared": 1, "disappeared": 1, "changed": 2}
        for e in events:
            if e.kind == "moved":
                key = ("moved", e.dr, e.dc)
            elif e.kind == "turned":
                key = ("turned", _pose(e.before, e.after), e.dr, e.dc)
            elif e.kind == "changed":
                old, new = self.describe(e.before), self.describe(e.after)
                # (a new look only when its shape or its set of colours changed - not when a
                # filling bar tips which colour is commonest: ka59 "maroon/orange" each action)
                same = shape_word(e.before.picture) == shape_word(e.after.picture) and set(
                    e.before.colours
                ) == set(e.after.colours)
                look = None if same or old == new else new
                key = ("changed", look, _recolour(e.before, e.after), e.dr, e.dc)
            else:
                key = (e.kind, self.describe(e.after or e.before))
            groups.setdefault(key, []).append(e)
        out = []
        for key, es in sorted(groups.items(), key=lambda kv: (order[kv[0][0]], -len(kv[1]))):
            kind, e = key[0], es[0]
            if kind == "moved":
                by = f"({key[1] * k:+d},{key[2] * k:+d})"
                if len(es) == 1:
                    r, c, _, _ = self.box(e.after.cells)
                    out.append(f"{self._one(e, e.after)} moved by {by} to ({r},{c})")
                else:
                    out.append(f"{_names(es)} moved by {by}")
            elif kind == "turned":
                who = _names(es) if len(es) > 1 else self._one(e, e.after)
                r, c, _, _ = self.box(e.after.cells)
                where = f" to ({r},{c})" if (key[2], key[3]) != (0, 0) else ""
                out.append(f"{who} turned ({key[1]}){where}")
            elif kind == "appeared":
                for x in es[:6]:
                    r, c, hh, ww = self.box(x.after.cells)
                    out.append(f"new: {self._one(x, x.after)} at ({r},{c}) {hh}x{ww}")
                if len(es) > 6:
                    out.append(f"and {len(es) - 6} more new ({key[1]})")
            elif kind == "disappeared":
                if len(es) == 1:
                    r, c, _, _ = self.box(e.before.cells)
                    out.append(f"{self._one(e, e.before)} disappeared from ({r},{c})")
                else:
                    out.append(f"{_names(es)} ({key[1]}) disappeared")
            else:
                _, look, cells, dr, dc = key
                looks = f": now {look}" if look else ""
                who = _names(es) if len(es) > 1 else self._one(e, e.before)
                each = " each" if len(es) > 1 else ""
                what = f"changed{looks} ({cells}{each})" if cells else f"changed{looks}"
                if (dr, dc) != (0, 0):  # (it moved and changed at once)
                    r, c, _, _ = self.box(e.after.cells)
                    what = f"moved by ({dr * k:+d},{dc * k:+d}) to ({r},{c}) and {what}"
                out.append(f"{who} {what}")
        return "; ".join(out)
