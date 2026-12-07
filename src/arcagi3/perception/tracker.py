"""Objects and what they did, read from frames the way ARCEngine draws them.

Every public game is an ARCEngine game: the frame is a set of sprites - rigid pixel patterns,
each with a position, a rotation (90 degree steps), mirroring, an integer scale, a layer - drawn
by a camera that scales a W x H world up by an integer factor k and centres it (letterbox), with
HUD overlays drawn on top in screen pixels. So an object can move, rotate, flip, appear,
disappear, change its pixels or be hidden by another; and the world is a grid of k x k cells.
This inverts that: the camera's cell size and offset (detect_camera), the objects of a frame
(multi-colour connected parts on the background), and per action which object did what
(track_change), matching whole objects under the eight rotations / mirrorings - colour by colour
matching took a turning two-colour player for two parts moving apart (scripts/object_bench.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

MAX_OBJECT = 1024  # pixels: a bigger connected part is layout (floor, walls), not an object
SEARCH = 24  # pixels: the farthest an object is looked for after an action (beyond: appeared)


@dataclass(frozen=True)
class Camera:
    """The world is drawn in k x k pixel cells starting at pixel (row0, col0)."""

    k: int = 1
    row0: int = 0
    col0: int = 0


def detect_camera(frame: np.ndarray, min_share: float = 0.85) -> Camera:
    """The largest cell size k (8..2) with an offset at which most colour edges of the frame lie
    on the k-grid. An edge is weighted by the pixels it spans (a wall 40 pixels long outweighs
    a HUD digit), and HUD overlays - drawn in screen pixels, off the grid - get the slack. A
    divisor of the true size fits as well, so the largest size that fits wins; a frame with too
    few edges to tell is k = 1."""
    f = np.asarray(frame)
    vert = (f[:, 1:] != f[:, :-1]).sum(axis=0)  # edge pixels before column c + 1
    horiz = (f[1:] != f[:-1]).sum(axis=1)
    total = vert.sum() + horiz.sum()
    if total < 16:
        return Camera()
    cols = np.arange(1, f.shape[1])
    rows = np.arange(1, f.shape[0])
    for k in range(8, 1, -1):
        best = max(
            (
                (vert[(cols - c0) % k == 0].sum() + horiz[(rows - r0) % k == 0].sum()) / total,
                r0,
                c0,
            )
            for r0 in range(k)
            for c0 in range(k)
        )
        if best[0] >= min_share:
            return Camera(k, best[1], best[2])
    return Camera()


def background(frame: np.ndarray) -> set[int]:
    """Layout colours: those with a connected part bigger than an object can be."""
    out = set()
    for c in np.unique(frame):
        lab, n = ndimage.label(frame == c)
        if n and np.bincount(lab.ravel())[1:].max() > MAX_OBJECT:
            out.add(int(c))
    return out or {int(np.bincount(frame.ravel()).argmax())}


@dataclass
class Obj:
    """A connected part of non-layout pixels: cells (r, c) -> colour."""

    pixels: dict[tuple[int, int], int]
    oid: int = -1

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        rs = [r for r, _ in self.pixels]
        cs = [c for _, c in self.pixels]
        return min(rs), min(cs), max(rs), max(cs)

    @property
    def cells(self) -> frozenset[tuple[int, int]]:
        return frozenset(self.pixels)

    def pattern(self) -> np.ndarray:
        """The object in its bounding box, -1 outside it."""
        r0, c0, r1, c1 = self.bbox
        p = np.full((r1 - r0 + 1, c1 - c0 + 1), -1, dtype=np.int16)
        for (r, c), v in self.pixels.items():
            p[r - r0, c - c0] = v
        return p

    def colours(self) -> tuple[tuple[int, int], ...]:
        cnt: dict[int, int] = {}
        for v in self.pixels.values():
            cnt[v] = cnt.get(v, 0) + 1
        return tuple(sorted(cnt.items()))


def objects(frame: np.ndarray, layout: set[int] | None = None, big: bool = False) -> list[Obj]:
    """The frame's objects: 8-connected parts of non-layout pixels (any colours), up to
    MAX_OBJECT pixels (big: the bigger parts too - an object merged with a wall it touches)."""
    f = np.asarray(frame)
    layout = background(f) if layout is None else layout
    mask = ~np.isin(f, list(layout))
    lab, _ = ndimage.label(mask, structure=np.ones((3, 3), bool))
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        rr, cc = np.nonzero(lab[sl] == i)
        if len(rr) > MAX_OBJECT and not big:
            continue
        rr, cc = rr + sl[0].start, cc + sl[1].start
        out.append(Obj({(int(r), int(c)): int(f[r, c]) for r, c in zip(rr, cc)}))
    return out


# the eight rotations / mirrorings of a pattern, as (name, function)
TRANSFORMS = [
    ("", lambda p: p),
    ("rotated 90", lambda p: np.rot90(p, -1)),
    ("rotated 180", lambda p: np.rot90(p, 2)),
    ("rotated 270", lambda p: np.rot90(p, 1)),
    ("mirrored left-right", lambda p: np.fliplr(p)),
    ("mirrored up-down", lambda p: np.flipud(p)),
    ("mirrored on the diagonal", lambda p: p.T),
    ("mirrored on the anti-diagonal", lambda p: np.rot90(p, 2).T),
]


@dataclass
class Event:
    kind: str  # moved | turned | appeared | disappeared | changed
    before: Obj | None
    after: Obj | None
    dr: int = 0
    dc: int = 0
    transform: str = ""
    ambiguous: bool = False  # several identical objects: the pairing is a guess

    @property
    def cells_before(self) -> frozenset[tuple[int, int]]:
        return self.before.cells if self.before else frozenset()


@dataclass
class Change:
    events: list[Event] = field(default_factory=list)

    @property
    def moved(self) -> list[Event]:
        return [e for e in self.events if e.kind == "moved"]


def _same_shape(pb: np.ndarray, pa: np.ndarray) -> str | None:
    """The transform that turns pattern pb into pa, or None."""
    for name, t in TRANSFORMS:
        q = t(pb)
        if q.shape == pa.shape and np.array_equal(q, pa):
            return name
    return None


PEEL_ROUNDS = 3  # floors under objects taken out, one dominant colour a round


def track_change(before: np.ndarray, after: np.ndarray) -> Change:
    """What the objects touching the changed pixels did: moved (by a shift, possibly turned),
    turned in place, changed (same place, other pixels), appeared or disappeared.
    A sprite stands on other sprites (a floor, a corridor): its pixels then connect with theirs
    into one part that only "changed". Such a part's dominant colour is taken for layout and the
    frame matched again (PEEL_ROUNDS); the round that explains the most changed pixels is kept."""
    b, a = np.asarray(before), np.asarray(after)
    diff = b != a
    if not diff.any():
        return Change()
    change = _add_part_moves(_whole_objects(b, a, diff), b, a, diff)
    return _drop_floor_moves(change, b)


def _drop_floor_moves(change: Change, b: np.ndarray) -> Change:
    """An object moving by d over a patterned floor makes the floor's pattern look as if it
    moved by -d where the object was. Of two moves with opposite shifts on each other's cells,
    the one whose main colour is more frequent in the frame is the floor's."""
    count = np.bincount(b.ravel().astype(np.int64), minlength=16)

    def main(o: Obj) -> int:
        return max(o.colours(), key=lambda x: x[1])[0]

    moves = [e for e in change.events if e.kind == "moved"]
    drop = set()
    for i, m in enumerate(moves):
        for o in moves:
            if o is m or (o.dr, o.dc) != (-m.dr, -m.dc):
                continue
            overlap = m.before.cells & o.after.cells or m.after.cells & o.before.cells
            if overlap and count[main(m.before)] > count[main(o.before)]:
                drop.add(i)
    if drop:
        dropped = {id(moves[i]) for i in drop}
        change.events = [e for e in change.events if id(e) not in dropped]
    return change


def _add_part_moves(change: Change, b: np.ndarray, a: np.ndarray, diff: np.ndarray) -> Change:
    """Stage 2: changed pixels the whole objects left unexplained (a thing inside a composite
    tile, an object that changed its pixels while moving) - colour parts that kept their shape
    and moved, from describe_change, the unambiguous ones only. A part moving by d over a floor
    makes the floor look as if it moved by -d where the part was: of two such parts with opposite
    shifts on each other's cells, the colour more frequent in the frame is the floor."""
    from arcagi3.perception.diff import describe_change  # (the colour-part matcher)

    explained = set()
    for e in change.events:
        if e.kind in ("moved", "turned"):
            explained |= e.before.cells | e.after.cells
    parts = [m for m in describe_change(b, a).moved if not m.ambiguous]
    parts = [m for m in parts if not (m.cells_before & explained)]
    count = np.bincount(b.ravel().astype(np.int64), minlength=16)
    keep = []
    for m in parts:
        floor = False
        for o in parts:
            if o is m or (o.dr, o.dc) != (-m.dr, -m.dc):
                continue
            if m.cells_before & o.cells_after or m.cells_after & o.cells_before:
                floor |= count[m.colors[0]] > count[o.colors[0]]
        if not floor:
            keep.append(m)
    for m in keep:
        before = Obj({p: int(b[p]) for p in m.cells_before})
        after = Obj({p: int(a[p]) for p in m.cells_after})
        change.events.append(Event("moved", before, after, m.dr, m.dc, "", False))
    return change


def _whole_objects(b: np.ndarray, a: np.ndarray, diff: np.ndarray) -> Change:
    """Stage 1: whole objects matched under the eight rotations / mirrorings (PEEL_ROUNDS)."""
    layout = background(b) | background(a)
    best, best_score = Change(), -1
    for _ in range(PEEL_ROUNDS):
        change, unexplained = _match(b, a, diff, layout)
        score = sum(
            len(e.before.pixels) + len(e.after.pixels)
            for e in change.events
            if e.kind in ("moved", "turned")
        )
        if score > best_score:
            best, best_score = change, score
        peel = set()
        small = [o for o in unexplained if len(o.pixels) <= MAX_OBJECT]
        object_colours = {c for o in small for c, _ in o.colours()}
        for o in unexplained:
            cols = o.colours()
            if len(o.pixels) > MAX_OBJECT:  # a wall an object touches: the wall's colours
                peel |= {c for c, n in cols if n >= 0.1 * len(o.pixels)} - object_colours
                continue
            top, n = max(cols, key=lambda x: x[1])
            if len(cols) > 1 and n > len(o.pixels) / 2:
                peel.add(top)
        if not peel - layout:
            break
        layout = layout | peel
    return best


def _match(b: np.ndarray, a: np.ndarray, diff: np.ndarray, layout: set[int]):
    """One matching round: the change, and the objects it left unexplained (with the parts too
    big to be an object, so that their dominant colour can be peeled)."""
    all_b = [o for o in objects(b, layout, big=True) if any(diff[p] for p in o.pixels)]
    all_a = [o for o in objects(a, layout, big=True) if any(diff[p] for p in o.pixels)]
    ob = [o for o in all_b if len(o.pixels) <= MAX_OBJECT]
    oa = [o for o in all_a if len(o.pixels) <= MAX_OBJECT]
    too_big = [o for o in all_b + all_a if len(o.pixels) > MAX_OBJECT]
    pats_b = [o.pattern() for o in ob]
    pats_a = [o.pattern() for o in oa]
    cand = []  # (distance, i, j, transform)
    for i, o in enumerate(ob):
        cb = o.colours()
        r0, c0 = o.bbox[:2]
        for j, p in enumerate(oa):
            if p.colours() != cb:
                continue
            t = _same_shape(pats_b[i], pats_a[j])
            if t is None:
                continue
            ar0, ac0 = p.bbox[:2]
            d = abs(ar0 - r0) + abs(ac0 - c0)
            if d <= 2 * SEARCH:
                cand.append((d, i, j, t))
    cand.sort(key=lambda x: (x[0], x[3] != ""))
    used_b, used_a, events = set(), set(), []
    for d, i, j, t in cand:
        if i in used_b or j in used_a:
            continue
        rivals = [x for x in cand if x[1] == i and x[2] not in used_a and x[2] != j]
        ambiguous = any(x[0] == d for x in rivals)
        used_b.add(i)
        used_a.add(j)
        (r0, c0), (ar0, ac0) = ob[i].bbox[:2], oa[j].bbox[:2]
        kind = "moved" if (ar0, ac0) != (r0, c0) else ("turned" if t else "changed")
        events.append(Event(kind, ob[i], oa[j], ar0 - r0, ac0 - c0, t, ambiguous))
    # same place, other pixels: changed (a recolour, a counter, a bar)
    for i, o in enumerate(ob):
        if i in used_b:
            continue
        j = next(
            (j for j, p in enumerate(oa) if j not in used_a and p.bbox == o.bbox),
            None,
        )
        if j is not None:
            used_b.add(i)
            used_a.add(j)
            events.append(Event("changed", o, oa[j]))
    events += [Event("disappeared", o, None) for i, o in enumerate(ob) if i not in used_b]
    events += [Event("appeared", None, p) for j, p in enumerate(oa) if j not in used_a]
    unexplained = [
        e.before or e.after for e in events if e.kind in ("changed", "appeared", "disappeared")
    ]
    return Change(events), unexplained + too_big


def _hex(c: int) -> str:
    return "0123456789abcdef"[c] if 0 <= c < 16 else str(c)


def describe(o: Obj) -> str:
    """'4x4 colours 9+a' - the size of the object's box and its colours."""
    r0, c0, r1, c1 = o.bbox
    cols = "+".join(_hex(c) for c, _ in sorted(o.colours(), key=lambda x: -x[1]))
    word = "colour" if "+" not in cols else "colours"
    return f"{r1 - r0 + 1}x{c1 - c0 + 1} {word} {cols}"


def where(o: Obj) -> str:
    r0, c0, r1, c1 = o.bbox
    rows = f"row {r0}" if r0 == r1 else f"rows {r0}-{r1}"
    cols = f"col {c0}" if c0 == c1 else f"cols {c0}-{c1}"
    return f"{rows}, {cols}"


class ObjectIds:
    """Ids for the objects of a level, kept while an object moves or turns: #n names the same
    thing in every report of the level (two identical objects are told apart by their path)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._ids: dict[frozenset, int] = {}
        self._objs: dict[int, Obj] = {}  # id -> the object as last seen
        self._next = 1
        self.moves: dict[int, int] = {}  # id -> direction-key actions that moved it
        self.dirs: dict[int, dict[int, set]] = {}  # id -> key -> the directions it moved in
        self.direction_actions = 0

    def _new(self) -> int:
        n, self._next = self._next, self._next + 1
        return n

    def label(self, change: Change, key: int | None = None) -> list[tuple[Event, int]]:
        """Each moved / turned / appeared / disappeared event with its object's id. key: the
        direction key (1-4) of the action, if it was one."""
        out = []
        moved = {}
        for e in change.events:
            if e.kind in ("moved", "turned", "changed"):
                oid = self._ids.pop(e.before.cells, None) or self._new()
                self._ids[e.after.cells] = oid
                self._objs[oid] = e.after
                if e.kind == "moved":
                    moved[oid] = ((e.dr > 0) - (e.dr < 0), (e.dc > 0) - (e.dc < 0))
            elif e.kind == "appeared":
                oid = self._new()
                self._ids[e.after.cells] = oid
                self._objs[oid] = e.after
            else:  # disappeared
                oid = self._ids.pop(e.before.cells, None) or self._new()
                self._objs.pop(oid, None)
            if e.kind != "changed":
                out.append((e, oid))
        if key is not None:
            self.direction_actions += 1
            for oid, way in moved.items():
                self.moves[oid] = self.moves.get(oid, 0) + 1
                self.dirs.setdefault(oid, {}).setdefault(key, set()).add(way)
        return out

    def controlled(self) -> list[int]:
        """The objects the direction keys move: moved on at least 3 and 60% of the level's
        direction-key actions, each key always the same way and not all keys alike (a chaser that
        follows the player moves on every key too, but its way depends on where the player is) -
        two when the keys move twins (mirrored: still one way per key)."""
        if self.direction_actions < 3:
            return []
        need = max(3, 0.6 * self.direction_actions)
        out = []
        for oid, n in self.moves.items():
            ways = self.dirs.get(oid, {})
            consistent = all(len(w) == 1 for w in ways.values())
            distinct = len({next(iter(w)) for w in ways.values()}) >= 2
            if n >= need and consistent and distinct:
                out.append(oid)
        return sorted(out)

    def last_seen(self, oid: int) -> Obj | None:
        """The object as last seen (its pixels then): a report checks it against the frame."""
        return self._objs.get(oid)


def object_lines(labelled: list[tuple[Event, int]], limit: int = 4) -> str:
    """'#3 4x4 colour a moved by (-4,+0) to rows 6-9, cols 22-25; #5 ... turned (rotated 90)'."""
    parts = []
    for e, oid in sorted(labelled, key=lambda x: -len((x[0].after or x[0].before).pixels)):
        if e.kind == "moved":
            turn = f", {e.transform}" if e.transform else ""
            guess = " (a guess: identical objects)" if e.ambiguous else ""
            parts.append(
                f"#{oid} {describe(e.before)} moved by ({e.dr:+d},{e.dc:+d}){turn} to "
                f"{where(e.after)}{guess}"
            )
        elif e.kind == "turned":
            parts.append(f"#{oid} {describe(e.before)} {e.transform} in place at {where(e.after)}")
        elif e.kind == "appeared":
            parts.append(f"#{oid} {describe(e.after)} appeared at {where(e.after)}")
        else:
            parts.append(f"#{oid} {describe(e.before)} disappeared from {where(e.before)}")
    more = f"; {len(parts) - limit} more" if len(parts) > limit else ""
    return "; ".join(parts[:limit]) + more
