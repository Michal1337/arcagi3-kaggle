"""Score object perception against the engine's ground truth on the public games (dev only: the
engine's sprites are read from the local game object, never by the agent).

Every level of every game: the level from its start, then random legal actions (clicks aim at a
sprite half of the time, so click games do something). Per transition (same level, same camera)
the engine says which sprites moved (same look, footprint shifted), appeared, disappeared or
changed their look (rotation, recolour, pixels); perception is scored against that:
  camera  - the detected cell scale and offset vs the camera's scale and letterbox
  moves   - sprites whose position changed (whatever their look did) and whose pixels changed;
            recall: those reported with the same shift and overlapping cells; precision: reported
            moves that are one of them (the "?" ones - several identical objects - apart)

    uv run python scripts/object_bench.py                       # all games, 60 actions a level
    uv run python scripts/object_bench.py --games ls20,r11l --actions 100 -v
"""

from __future__ import annotations

import argparse
import logging
import random
import time
from collections import Counter

import numpy as np
from arcengine import GameAction, GameState

from arcagi3 import list_games, make_arcade
from arcagi3.groundtruth import camera_view, position_moves, sprite_views
from arcagi3.perception import describe_change, detect_scale
from arcagi3.perception.tracker import detect_camera, track_change


def pick_action(available, views, rng):
    a = GameAction.from_id(rng.choice([i for i in available if i]))
    if not a.is_complex():
        return a, {}
    if views and rng.random() < 0.5:
        r, c = rng.choice(sorted(rng.choice(list(views.values())).footprint))
    else:
        r, c = rng.randint(0, 63), rng.randint(0, 63)
    return a, {"x": c, "y": r}


def transitions(env, game, n_levels, per_level, rng):
    """(before, after, views before, views after, camera, action) of same-level transitions."""
    available = env.observation_space.available_actions
    for level in range(n_levels):
        game.set_level(level)
        game.level_reset()
        frame = game.camera.render(game.current_level.get_sprites()).astype(np.int16)
        for _ in range(per_level):
            views_b, hud_b = sprite_views(game)
            cam_b = camera_view(game)
            action, data = pick_action(available, views_b, rng)
            obs = env.step(action, data=data)
            if obs is None:
                break
            after = np.asarray(obs.frame[-1], dtype=np.int16)
            same = obs.state == GameState.NOT_FINISHED and game.level_index == level
            if same and camera_view(game) == cam_b:
                views_a, _ = sprite_views(game)
                yield frame, after, views_b, views_a, cam_b, action.name, hud_b.mean()
            if not same:  # (a level-up, a game over or a win: back to this level's start)
                if obs.state in (GameState.GAME_OVER, GameState.WIN):
                    env.step(GameAction.RESET)
                game.set_level(level)
                game.level_reset()
                after = game.camera.render(game.current_level.get_sprites()).astype(np.int16)
            frame = after


def bench_game(arc, game_id, per_level, rng, verbose):
    env = arc.make(game_id)
    game = env._game
    n_levels = len(game._levels)
    st = Counter()
    secs = 0.0
    for before, after, vb, va, cam, aname, hud in transitions(env, game, n_levels, per_level, rng):
        st["trans"] += 1
        if hud < 0.2:  # (a board drawn by an interface in screen pixels: the camera is a dummy)
            st["cam_frames"] += 1
            sc = detect_scale(before)
            st["cam_scale_ok"] += sc.s == cam.scale or (cam.scale > 8 and sc.s == 8)
            dc_ = detect_camera(before)
            exact = dc_.k == cam.scale and (
                cam.scale == 1
                or (dc_.row0 % cam.scale, dc_.col0 % cam.scale)
                == (cam.row_off % cam.scale, cam.col_off % cam.scale)
            )
            st["cam_new_ok"] += exact
            st["cam_new_coarser"] += not exact and dc_.k > cam.scale and dc_.k % cam.scale == 0
        changed = before != after
        gt = [
            m
            for m in position_moves(vb, va, cam.scale)
            if any(changed[p] for p in m.footprint_before | va[m.key].footprint)
        ]
        st["gt_moves"] += len(gt)
        st["gt_appear"] += len(va.keys() - vb.keys())
        st["gt_disappear"] += len(vb.keys() - va.keys())
        st["gt_look"] += sum(vb[k].look != va[k].look for k in vb.keys() & va.keys())
        t0 = time.perf_counter()
        old = describe_change(before, after).moved
        t1 = time.perf_counter()
        new = track_change(before, after).moved
        secs += time.perf_counter() - t1
        st["old_secs"] += t1 - t0
        for tag, moves in (("old", old), ("new", new)):
            for g in gt:
                st[tag + "_hit"] += any(
                    (m.dr, m.dc) == (g.dr, g.dc) and m.cells_before & g.footprint_before
                    for m in moves
                )
            for m in moves:
                ok = any(
                    (m.dr, m.dc) == (g.dr, g.dc) and m.cells_before & g.footprint_before for g in gt
                )
                st[tag + ("_amb" if m.ambiguous else "_rep")] += 1
                st[tag + ("_good_amb" if m.ambiguous else "_good")] += ok
                if verbose and not ok and not m.ambiguous and tag == "new":
                    print(
                        f"  {game_id} {aname}: false move {sorted(set(m.before.pixels.values()))}"
                        f" {len(m.cells_before)}px by ({m.dr:+d},{m.dc:+d})"
                        f" GT {[(g.name, g.dr, g.dc) for g in gt]}"
                    )
            if verbose and tag == "new":
                for g in gt:
                    if not any(
                        (m.dr, m.dc) == (g.dr, g.dc) and m.cells_before & g.footprint_before
                        for m in moves
                    ):
                        print(
                            f"  {game_id} {aname}: missed {g.name} ({g.dr:+d},{g.dc:+d}) {len(g.footprint_before)}px"
                        )
    st["ms"] = 1000 * secs / max(1, st["trans"])
    st["levels"] = n_levels
    return st


def pct(a, b):
    return f"{100 * a / b:4.0f}%" if b else "    -"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--games", default=None)
    p.add_argument("--actions", type=int, default=60, help="random actions per level")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.disable(logging.CRITICAL)
    arc = make_arcade()
    rng = random.Random(args.seed)
    games = args.games.split(",") if args.games else list_games()
    print(
        f"{'game':5} {'lv':>2} {'trans':>5} {'scale':>5} {'cam':>5} {'GTmov':>5} | old {'rec':>5} {'prec':>5} "
        f"{'amb':>4} | new {'rec':>5} {'prec':>5} {'amb':>4} {'ms':>5}"
    )
    tot = Counter()
    for g in games:
        st = bench_game(arc, g, args.actions, rng, args.verbose)
        tot.update({k: v for k, v in st.items() if k not in ("ms", "levels")})
        print(
            f"{g:5} {st['levels']:>2} {st['trans']:>5} {pct(st['cam_scale_ok'], st['cam_frames']):>5} "
            f"{pct(st['cam_new_ok'], st['cam_frames']):>5} {st['gt_moves']:>5} | "
            f"    {pct(st['old_hit'], st['gt_moves']):>5} {pct(st['old_good'], st['old_rep']):>5} {st['old_amb']:>4} | "
            f"    {pct(st['new_hit'], st['gt_moves']):>5} {pct(st['new_good'], st['new_rep']):>5} {st['new_amb']:>4} "
            f"{st['ms']:5.1f}"
        )
    print(
        f"TOTAL {tot['trans']} transitions: camera old {pct(tot['cam_scale_ok'], tot['cam_frames'])}, new "
        f"{pct(tot['cam_new_ok'], tot['cam_frames'])} exact "
        f"(+{pct(tot['cam_new_coarser'], tot['cam_frames'])} coarser cells, a multiple)\n"
        f"  old: moves recall {pct(tot['old_hit'], tot['gt_moves'])} "
        f"precision {pct(tot['old_good'], tot['old_rep'])} "
        f"(+{tot['old_amb']} ambiguous, {pct(tot['old_good_amb'], tot['old_amb'])} right)\n"
        f"  new: moves recall {pct(tot['new_hit'], tot['gt_moves'])} "
        f"precision {pct(tot['new_good'], tot['new_rep'])} "
        f"(+{tot['new_amb']} ambiguous, {pct(tot['new_good_amb'], tot['new_amb'])} right)\n"
        f"  true appear {tot['gt_appear']}, disappear {tot['gt_disappear']}, look changes {tot['gt_look']}"
    )


if __name__ == "__main__":
    main()
