"""Score perception/world.py (world(board), world_moves) against the engine's ground truth on the
public games (dev only: the engine's sprites are read from the local game object).

Same transitions as scripts/object_bench.py (every level from its start, random legal actions,
clicks aimed at a sprite half of the time). Per frame, where the camera draws the board (HUD < 20%):
  grid    - world's cell size and offset vs the camera's scale and letterbox (offset mod scale)
  sprites - each visible sprite's native cells vs world's objects: exact (one object, the same
            cells), split (two or more objects), merged (one object with more cells), missed
Per transition: moves - sprites whose position changed (and whose pixels did): recall = reported
with the same shift (in pixels) and overlapping cells; precision = reported moves that are one.

    uv run python scripts/world_bench.py                 # all games, 60 actions a level
    uv run python scripts/world_bench.py --games tu93,lp85 --actions 30
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcagi3.perception.tracker import track_change
from object_bench import transitions

from arcagi3 import list_games, make_arcade
from arcagi3.groundtruth import position_moves
from arcagi3.perception.world import World, world_moves


def native_cells(footprint, k: int, oy: int, ox: int) -> frozenset:
    return frozenset(((r - oy) // k, (c - ox) // k) for r, c in footprint if r >= oy and c >= ox)


def sprite_stats(wd: World, views, st: Counter) -> None:
    k, (oy, ox) = wd.scale, wd.offset
    objs = [frozenset(o.cells) for o in wd.objects]
    for v in views.values():
        cells = native_cells(v.footprint, k, oy, ox)
        h, w = wd.shape
        cells = frozenset((r, c) for r, c in cells if r < h and c < w)
        if not cells or all(wd.cells[r, c] == wd.background for r, c in cells):
            continue  # (a sprite in the background colour - floor tiles - is no object)
        st["sprites"] += 1
        hit = [o for o in objs if o & cells]
        if any(o == cells for o in hit):
            st["exact"] += 1
        elif len(hit) >= 2:
            st["split"] += 1
        elif len(hit) == 1:
            st["merged"] += 1
        else:
            st["missed"] += 1


def bench_game(arc, game_id, per_level, rng):
    env = arc.make(game_id)
    game = env._game
    n_levels = len(game._levels)
    st = Counter()
    seen_frames = set()
    for before, after, vb, va, cam, _aname, hud in transitions(env, game, n_levels, per_level, rng):
        st["trans"] += 1
        t0 = time.perf_counter()
        wd = World(before)
        st["ms"] += 1000 * (time.perf_counter() - t0)
        if hud < 0.2:
            key = before.tobytes()
            st["grid_frames"] += 1
            ok = wd.scale == cam.scale and (
                cam.scale == 1
                or (wd.offset[0] % cam.scale, wd.offset[1] % cam.scale)
                == (cam.row_off % cam.scale, cam.col_off % cam.scale)
            )
            st["grid_ok"] += ok
            if ok and key not in seen_frames:
                seen_frames.add(key)
                sprite_stats(wd, vb, st)
        changed = before != after
        gt = [
            m
            for m in position_moves(vb, va, cam.scale)
            if any(changed[p] for p in m.footprint_before | va[m.key].footprint)
        ]
        st["gt_moves"] += len(gt)
        ch = world_moves(before, after)
        k, (oy, ox) = wd.scale, wd.offset
        moves = []
        for m in ch["moved"]:
            px = frozenset(
                (oy + r * k + i, ox + c * k + j)
                for r, c in m.cells_before
                for i in range(k)
                for j in range(k)
            )
            moves.append((m.dr * k, m.dc * k, px))
        old = [(m.dr, m.dc, m.cells_before) for m in track_change(before, after).moved]
        for tag, ms in (("world", moves), ("tracker", old)):
            for g in gt:
                st[f"{tag}_hit"] += any(
                    (dr, dc) == (g.dr, g.dc) and px & g.footprint_before for dr, dc, px in ms
                )
            for dr, dc, px in ms:
                st[f"{tag}_rep"] += 1
                st[f"{tag}_good"] += any(
                    (dr, dc) == (g.dr, g.dc) and px & g.footprint_before for g in gt
                )
    st["levels"] = n_levels
    return st


def pct(a, b):
    return f"{100 * a / b:4.0f}%" if b else "    -"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--games", default=None)
    p.add_argument("--actions", type=int, default=60, help="random actions per level")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    logging.disable(logging.CRITICAL)
    arc = make_arcade()
    rng = random.Random(args.seed)
    games = args.games.split(",") if args.games else list_games()
    print(
        f"{'game':5} {'lv':>2} {'trans':>5} {'grid':>5} | {'sprit':>5} {'exact':>5} {'split':>5} "
        f"{'merge':>5} | {'GTmov':>5} world {'rec':>5} {'prec':>5} | tracker {'rec':>5} {'prec':>5} "
        f"{'ms':>5}"
    )
    tot = Counter()
    for g in games:
        st = bench_game(arc, g, args.actions, rng)
        tot.update({k: v for k, v in st.items() if k != "levels"})
        print(
            f"{g:5} {st['levels']:>2} {st['trans']:>5} {pct(st['grid_ok'], st['grid_frames']):>5} | "
            f"{st['sprites']:>5} {pct(st['exact'], st['sprites']):>5} {pct(st['split'], st['sprites']):>5} "
            f"{pct(st['merged'], st['sprites']):>5} | {st['gt_moves']:>5}       "
            f"{pct(st['world_hit'], st['gt_moves']):>5} {pct(st['world_good'], st['world_rep']):>5} |         "
            f"{pct(st['tracker_hit'], st['gt_moves']):>5} {pct(st['tracker_good'], st['tracker_rep']):>5} "
            f"{st['ms'] / max(1, st['trans']):5.1f}"
        )
    print(
        f"TOTAL {tot['trans']} transitions: grid exact {pct(tot['grid_ok'], tot['grid_frames'])}; "
        f"sprites {tot['sprites']}: exact {pct(tot['exact'], tot['sprites'])}, split "
        f"{pct(tot['split'], tot['sprites'])}, merged {pct(tot['merged'], tot['sprites'])}, missed "
        f"{pct(tot['missed'], tot['sprites'])}\n"
        f"  moves: world recall {pct(tot['world_hit'], tot['gt_moves'])} precision "
        f"{pct(tot['world_good'], tot['world_rep'])}; tracker recall "
        f"{pct(tot['tracker_hit'], tot['gt_moves'])} precision "
        f"{pct(tot['tracker_good'], tot['tracker_rep'])}; world() {tot['ms'] / max(1, tot['trans']):.1f} ms"
    )


if __name__ == "__main__":
    main()
