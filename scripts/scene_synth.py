"""perception/scene.py on synthetic boards that look like no public game (an over-fitting check).

A board: a background colour, sprites of random pictures (1-3 colours, 1-6 cells a side, some
with holes), drawn in layer order at a cell size k (1-4) and offset, sometimes screen-pixel
markers over it. Each step one to three sprites move (by 1-4 cells or jump), turn, recolour,
appear or disappear. Ground truth: every sprite's visible pixels and its id. Scores as in
scripts/scene_bench.py: grid (cell size and offset), exact (a sprite is one object, IoU >= 0.9),
stable (a sprite keeps its name), new (a new sprite gets a new name), move recall / precision,
phantom (events of objects whose sprite did not change).

    uv run python scripts/scene_synth.py [--boards 200] [--steps 12] [--seed 0]
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from arcagi3.perception.scene import Scene


@dataclass
class Sprite:
    sid: int
    pic: np.ndarray  # cells: colour, -1 = transparent
    r: int
    c: int
    layer: int


@dataclass
class Board:
    rng: random.Random
    k: int
    off: tuple[int, int]
    bg: int
    size: tuple[int, int]  # cells
    sprites: list[Sprite] = field(default_factory=list)
    next_id: int = 0
    markers: bool = False

    def new_pic(self) -> np.ndarray:
        rng = self.rng
        h, w = rng.randint(1, 6), rng.randint(1, 6)
        colours = rng.sample([c for c in range(16) if c != self.bg], rng.randint(1, 3))
        pic = np.array([[rng.choice(colours) for _ in range(w)] for _ in range(h)], dtype=np.int16)
        if h * w > 4 and rng.random() < 0.3:  # (a hole or a gap: a ring, an L)
            pic[rng.randrange(h), rng.randrange(w)] = -1
        if (pic >= 0).sum() == 0:
            pic[0, 0] = colours[0]
        return pic

    def add(self) -> Sprite:
        pic = self.new_pic()
        h, w = pic.shape
        s = Sprite(
            self.next_id,
            pic,
            self.rng.randint(0, self.size[0] - h),
            self.rng.randint(0, self.size[1] - w),
            self.rng.randint(0, 3),
        )
        self.next_id += 1
        self.sprites.append(s)
        return s

    def render(self) -> tuple[np.ndarray, dict[int, frozenset]]:
        """(the 64 x 64 frame, sprite id -> its visible screen pixels)."""
        cells = np.full(self.size, self.bg, dtype=np.int16)
        owner = np.full(self.size, -1)
        for s in sorted(self.sprites, key=lambda s: (s.layer, s.sid)):
            h, w = s.pic.shape
            for i in range(h):
                for j in range(w):
                    r, c = s.r + i, s.c + j
                    if s.pic[i, j] >= 0 and 0 <= r < self.size[0] and 0 <= c < self.size[1]:
                        cells[r, c] = s.pic[i, j]
                        owner[r, c] = s.sid
        k, (oy, ox) = self.k, self.off
        frame = np.full((64, 64), self.bg, dtype=np.int16)
        up = np.repeat(np.repeat(cells, k, axis=0), k, axis=1)
        frame[oy : oy + up.shape[0], ox : ox + up.shape[1]] = up[: 64 - oy, : 64 - ox]
        own = np.repeat(np.repeat(owner, k, axis=0), k, axis=1)
        full = np.full((64, 64), -1)
        full[oy : oy + own.shape[0], ox : ox + own.shape[1]] = own[: 64 - oy, : 64 - ox]
        if self.markers:  # (screen-pixel dots a game draws over its board)
            mr = random.Random(self.next_id * 7 + len(self.sprites))
            for _ in range(mr.randint(2, 8)):
                frame[mr.randrange(64), mr.randrange(64)] = mr.randrange(16)
        vis = {}
        for s in self.sprites:
            px = frozenset(zip(*np.nonzero(full == s.sid), strict=True))
            px = frozenset((int(r), int(c)) for r, c in px if frame[r, c] != self.bg)
            if px:
                vis[s.sid] = px
        return frame, vis

    def step(self) -> dict:
        """One action: 1-3 random changes; returns {sid: (dr, dc) cells} of the moves."""
        rng = self.rng
        moves = {}
        for _ in range(rng.randint(1, 3)):
            kind = rng.choices(
                ["move", "jump", "turn", "recolour", "appear", "disappear"], [6, 1, 1, 1, 1, 1]
            )[0]
            if kind == "appear" or not self.sprites:
                self.add()
                continue
            s = rng.choice(self.sprites)
            h, w = s.pic.shape
            if kind == "move":
                dr, dc = rng.choice([(0, 1), (0, -1), (1, 0), (-1, 0)])
                n = rng.randint(1, 4)
                nr = min(max(0, s.r + dr * n), self.size[0] - h)
                nc = min(max(0, s.c + dc * n), self.size[1] - w)
                if (nr, nc) != (s.r, s.c):
                    moves[s.sid] = (nr - s.r, nc - s.c)
                s.r, s.c = nr, nc
            elif kind == "jump":
                nr, nc = rng.randint(0, self.size[0] - h), rng.randint(0, self.size[1] - w)
                if (nr, nc) != (s.r, s.c):
                    moves[s.sid] = (nr - s.r, nc - s.c)
                s.r, s.c = nr, nc
            elif kind == "turn":
                s.pic = np.rot90(s.pic, -1).copy()
                h, w = s.pic.shape
                s.r = min(s.r, self.size[0] - h)
                s.c = min(s.c, self.size[1] - w)
            elif kind == "recolour":
                cols = [c for c in range(16) if c != self.bg]
                a, b = rng.choice(sorted(set(s.pic[s.pic >= 0].tolist()))), rng.choice(cols)
                s.pic = np.where(s.pic == a, b, s.pic)
            elif kind == "disappear":
                self.sprites.remove(s)
        return moves


def best(px, objs):
    top, iou = None, 0.0
    for name, opx in objs.items():
        inter = len(px & opx)
        if inter:
            v = inter / len(px | opx)
            if v > iou:
                top, iou = name, v
    return top, iou


def pixels(scene: Scene) -> dict:
    k, (oy, ox) = scene.grid
    return {
        t.name: frozenset(
            (oy + r * k + i, ox + c * k + j) for r, c in t.cells for i in range(k) for j in range(k)
        )
        for t in scene.things
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--boards", type=int, default=200)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = random.Random(args.seed)
    st = Counter()
    for _ in range(args.boards):
        k = rng.choice([1, 1, 2, 3, 4])
        n = 64 // k
        size = (rng.randint(n // 2, n), rng.randint(n // 2, n))
        off = (rng.randrange(k), rng.randrange(k)) if k > 1 else (0, 0)
        size = (min(size[0], (64 - off[0]) // k), min(size[1], (64 - off[1]) // k))
        b = Board(rng, k, off, rng.randrange(16), size, markers=rng.random() < 0.25)
        for _ in range(rng.randint(3, 12)):
            b.add()
        frame, vis = b.render()
        sc = Scene(frame)
        st["boards"] += 1
        st["grid_ok"] += sc.grid[0] == k and (k == 1 or tuple(sc.grid[1]) == off)
        for _ in range(args.steps):
            before_vis = vis
            names_before = pixels(sc)
            used = set(sc._used)
            moves = b.step()
            frame, vis = b.render()
            events = sc.update(frame)
            names_after = pixels(sc)
            for sid, px in vis.items():
                st["sprites"] += 1
                st["exact"] += best(px, names_after)[1] >= 0.9
            for sid in before_vis.keys() & vis.keys():
                nb, ib = best(before_vis[sid], names_before)
                na, ia = best(vis[sid], names_after)
                if ib >= 0.9 and ia >= 0.9:
                    st["persist"] += 1
                    st["stable"] += nb == na
            for sid in vis.keys() - before_vis.keys():
                na, ia = best(vis[sid], names_after)
                if ia >= 0.9:
                    st["appeared"] += 1
                    st["new_ok"] += na not in used
            kk = sc.grid[0]
            for sid, (dr, dc) in moves.items():
                if sid in before_vis and sid in vis:
                    st["gt_moves"] += 1
                    nb, _ = best(before_vis[sid], names_before)
                    st["move_hit"] += any(
                        e.kind in ("moved", "turned")
                        and e.name == nb
                        and (e.dr * kk, e.dc * kk) == (dr * k, dc * k)
                        for e in events
                    )
            for e in events:
                if e.kind != "moved":
                    continue
                st["move_rep"] += 1
                st["move_good"] += any(
                    best(before_vis[sid], names_before)[0] == e.name
                    and (e.dr * kk, e.dc * kk) == (dr * k, dc * k)
                    for sid, (dr, dc) in moves.items()
                    if sid in before_vis
                )
            still = {
                sid for sid in before_vis.keys() & vis.keys()
                if before_vis[sid] == vis[sid] and sid not in moves
            }  # fmt: skip
            for e in events:
                st["events"] += 1
                px = names_before.get(e.name) or names_after.get(e.name)
                if px:
                    for sid in still:
                        if len(vis[sid] & px) >= 0.9 * len(px):
                            st["phantom"] += 1
                            break

    def pct(a, b):
        return f"{100 * st[a] / st[b]:4.0f}%" if st[b] else "  -"

    print(
        f"{st['boards']} boards: grid {pct('grid_ok', 'boards')}  exact {pct('exact', 'sprites')}  "
        f"stable {pct('stable', 'persist')}  new {pct('new_ok', 'appeared')}  move recall "
        f"{pct('move_hit', 'gt_moves')} precision {pct('move_good', 'move_rep')}  phantom "
        f"{pct('phantom', 'events')}"
    )


if __name__ == "__main__":
    main()
