"""Score perception/scene.py (objects with stable names over a level) against the engine's ground
truth on the public games (dev only: the engine's sprites are read from the local game object).

Same transitions as scripts/object_bench.py (every level from its start, random legal actions,
clicks aimed at a sprite half of the time); a Scene per unbroken run of a level's frames.
Ground truth per frame, where the camera draws the board (a board drawn by interface code -
bp35, lf52, m0r0 - has no sprites to score):
  objects    - the visible sprites smaller than a quarter of the board, minus their pixels in the
               background colour (a sprite's background-coloured pixels look like background) and
               minus terrain: a sprite of a name the level shows 10+ times (ls20's 106 wall tiles)
  background - the commonest colour of the board's pixels that no object or terrain covers (what
               the camera shows where nothing is drawn, or a backdrop sprite)
Scores:
  bg       - the scene's background colour is the true one (per frame)
  exact    - a sprite is one object (IoU >= 0.9); split: its pixels are spread over 2+ objects
             (none with IoU >= 0.9); merged: one object holds >= 90% of it and more besides
  stable   - a sprite seen exactly before and after an action has the same name after
  new      - a sprite that appeared got a name the level had not used
  moves    - sprites whose position changed (and whose pixels did): recall = a moved/turned
             event of its object with the same shift; precision = moved events that are one
  phantom  - events of objects whose sprite did not change at all (same place, same look)
Games are split into a development set and a held-out set (fixed); tune on dev only.

    uv run python scripts/scene_bench.py                  # all games, 40 actions a level
    uv run python scripts/scene_bench.py --games tu93 --actions 20 -v
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from object_bench import transitions

from arcagi3 import list_games, make_arcade
from arcagi3.groundtruth import position_moves
from arcagi3.perception.scene import Scene

HOLDOUT_SEED = 2026
N_HOLDOUT = 10


def split(games: list[str]) -> tuple[list[str], list[str]]:
    held = set(random.Random(HOLDOUT_SEED).sample(sorted(games), N_HOLDOUT))
    return [g for g in games if g not in held], [g for g in games if g in held]


def pixels(scene: Scene, cells) -> frozenset:
    k, (oy, ox) = scene.grid
    return frozenset(
        (oy + r * k + i, ox + c * k + j) for r, c in cells for i in range(k) for j in range(k)
    )


def truth(frame: np.ndarray, views: dict, hud: np.ndarray):
    """(the objects {key: pixels}, the background colour, the board mask) of a frame."""
    board = ~hud
    n = int(board.sum())
    names = Counter(v.name for v in views.values())
    big = {k for k, v in views.items() if len(v.footprint) >= 0.25 * n}
    tiles = {k for k, v in views.items() if names[v.name] >= 10}
    covered = np.zeros(frame.shape, bool)
    for k, v in views.items():
        if k not in big:
            for r, c in v.footprint:
                covered[r, c] = True
    free = frame[board & ~covered]
    vals, cnt = np.unique(free if free.size else frame[board], return_counts=True)
    bg = int(vals[np.argmax(cnt)])
    objs = {}
    for k, v in views.items():
        if k in big or k in tiles:
            continue
        px = frozenset(p for p in v.footprint if board[p] and frame[p] != bg)
        if px:
            objs[k] = px
    return objs, bg, board


def best(px: frozenset, things: dict) -> tuple[str | None, float, frozenset]:
    """The scene object (name) with the highest IoU with the pixels px."""
    top, iou, tpx = None, 0.0, frozenset()
    for name, opx in things.items():
        inter = len(px & opx)
        if inter:
            v = inter / len(px | opx)
            if v > iou:
                top, iou, tpx = name, v, opx
    return top, iou, tpx


def bench_game(arc, game_id, per_level, rng, verbose):
    env = arc.make(game_id)
    game = env._game
    st = Counter()
    scene = None
    secs = 0.0
    for before, after, vb, va, cam, aname, hud_share in transitions(
        env, game, len(game._levels), per_level, rng
    ):
        if hud_share >= 0.2:  # (a board drawn by interface code: no sprites to score)
            scene = None
            continue
        st["trans"] += 1
        t0 = time.perf_counter()
        if scene is None or not np.array_equal(scene.frame, before):
            scene = Scene(before)
            st["scenes"] += 1
        names_before = {t.name: pixels(scene, t.cells) for t in scene.things}
        used_before = set(scene._used)
        events = scene.update(after)
        secs += time.perf_counter() - t0
        names_after = {t.name: pixels(scene, t.cells) for t in scene.things}
        hud = np.zeros(before.shape, bool)
        ob, _, _ = truth(before, vb, hud)
        oa, bg_a, _ = truth(after, va, hud)
        st["bg_frames"] += 1
        st["bg_ok"] += scene.background == bg_a
        # objects (after)
        for key, px in oa.items():
            st["sprites"] += 1
            _, iou, opx = best(px, names_after)
            hits = [n for n, o in names_after.items() if o & px]
            if iou >= 0.9:
                st["exact"] += 1
            elif len(px & opx) >= 0.9 * len(px):
                st["merged"] += 1
            elif len(hits) >= 2:
                st["split"] += 1
            else:
                st["missed"] += 1
        # stable names
        for key in ob.keys() & oa.keys():
            nb, ib, _ = best(ob[key], names_before)
            na, ia, _ = best(oa[key], names_after)
            if ib >= 0.9 and ia >= 0.9:
                st["persist"] += 1
                st["stable"] += nb == na
                if verbose and nb != na:
                    print(f"  {game_id} {aname}: {vb[key].name} was {nb}, now {na}")
        gone_keys = vb.keys() - va.keys()
        gone = frozenset().union(*(vb[k].footprint for k in gone_keys))
        gone_looks = {vb[k].look for k in gone_keys}
        for key in oa.keys() - ob.keys():
            # (a sprite replaced by a new one where it was, or re-made elsewhere with the same look
            # - an undo: the same object to the eye; the engine's own ids are no guide there)
            if va[key].footprint & gone or va[key].look in gone_looks:
                continue
            na, ia, _ = best(oa[key], names_after)
            if ia >= 0.9:
                st["appeared"] += 1
                st["new_ok"] += na not in used_before
                if verbose and na in used_before:
                    ev = next((e.kind for e in events if e.name == na), "no event")
                    print(f"  {game_id} {aname}: new sprite {va[key].name} named {na} ({ev})")
        # moves
        changed = before != after
        gt = [
            m
            for m in position_moves(vb, va, cam.scale)
            if m.key in ob and any(changed[p] for p in m.footprint_before | va[m.key].footprint)
        ]
        k = scene.grid[0]
        st["gt_moves"] += len(gt)
        ev_moves = [e for e in events if e.kind in ("moved", "turned")]
        for g in gt:
            nb, ib, _ = best(ob[g.key], names_before)
            hit = any(e.name == nb and (e.dr * k, e.dc * k) == (g.dr, g.dc) for e in ev_moves)
            st["move_hit"] += hit
            if verbose and not hit:
                mine = [f"{e.kind} ({e.dr * k:+d},{e.dc * k:+d})" for e in events if e.name == nb]
                print(
                    f"  {game_id} {aname}: missed {vb[g.key].name} ({g.dr:+d},{g.dc:+d}) - its "
                    f"object {nb} (IoU {ib:.2f}): {mine or 'no event'}"
                )
        for e in [e for e in events if e.kind == "moved"]:
            st["move_rep"] += 1
            good = any(
                best(ob[g.key], names_before)[0] == e.name and (e.dr * k, e.dc * k) == (g.dr, g.dc)
                for g in gt
            )
            st["move_good"] += good
            if verbose and not good:
                print(
                    f"  {game_id} {aname}: false move {e.name} {len(e.before.cells)} cells by "
                    f"({e.dr * k:+d},{e.dc * k:+d}) px; truth: "
                    + ", ".join(f"{vb[g.key].name}({g.dr:+d},{g.dc:+d})" for g in gt)
                )
        # phantom events: on an object whose sprite did not change at all
        still = {
            key
            for key in vb.keys() & va.keys()
            if vb[key].footprint == va[key].footprint and vb[key].look == va[key].look
        }
        for e in events:
            st["events"] += 1
            px = names_before.get(e.name) or names_after.get(e.name)
            if not px:
                continue
            top = None
            for key, spx in (ob if e.name in names_before else oa).items():
                if len(spx & px) >= 0.9 * len(px):
                    top = key
                    break
            if top is not None and top in still:
                st["phantom"] += 1
                if verbose:
                    print(f"  {game_id} {aname}: phantom {e.kind} {e.name} ({vb[top].name})")
    st["ms"] = 1000 * secs / max(1, st["trans"])
    return st


def pct(a, b):
    return f"{100 * a / b:4.0f}%" if b else "    -"


COLS = (
    ("bg", "bg_ok", "bg_frames"),
    ("exact", "exact", "sprites"),
    ("split", "split", "sprites"),
    ("merge", "merged", "sprites"),
    ("stable", "stable", "persist"),
    ("new", "new_ok", "appeared"),
    ("m.rec", "move_hit", "gt_moves"),
    ("m.prec", "move_good", "move_rep"),
    ("phant", "phantom", "events"),
)


def line(label: str, st: Counter) -> str:
    cells = " ".join(f"{pct(st[a], st[b]):>6}" for _, a, b in COLS)
    return f"{label:8} {st['trans']:>5} {cells} {st['ms'] / max(1, st.get('games', 1)):6.1f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--games", default=None)
    p.add_argument("--actions", type=int, default=40, help="random actions per level")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.disable(logging.CRITICAL)
    arc = make_arcade()
    rng = random.Random(args.seed)
    every = list_games()
    games = args.games.split(",") if args.games else every
    _, held = split(every)
    print(f"{'game':8} {'trans':>5} " + " ".join(f"{c:>6}" for c, _, _ in COLS) + "     ms")
    tot = {"dev": Counter(), "held-out": Counter()}
    for g in games:
        st = bench_game(arc, g, args.actions, rng, args.verbose)
        st["games"] = 1
        tag = "held-out" if g in held else "dev"
        print(line(g + ("*" if tag == "held-out" else ""), st))
        tot[tag].update(st)
    for tag, st in tot.items():
        if st["trans"]:
            print(line(tag.upper(), st))
    print("(* = held-out game)")


if __name__ == "__main__":
    main()
