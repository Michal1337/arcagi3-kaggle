"""Engine ground truth for the public games (dev/eval only: reads the local game object).

Maps every visible sprite to the screen pixels it owns (layer occlusion + camera scale and
letterbox), so perception can be scored against what really happened.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpriteView:
    key: int  # id() of the sprite object: stable within a level
    name: str
    x: int
    y: int
    look: str  # hash of the sprite's rendered pixels (rotation/recolour changes it)
    footprint: frozenset[tuple[int, int]]  # visible screen pixels (row, col)


@dataclass(frozen=True)
class CameraView:
    x: int
    y: int
    width: int
    height: int
    scale: int
    row_off: int
    col_off: int


def camera_view(game) -> CameraView:
    cam = game.camera
    scale, x_off, y_off = cam._calculate_scale_and_offset()
    return CameraView(cam.x, cam.y, cam.width, cam.height, scale, y_off, x_off)


def sprite_views(game) -> tuple[dict[int, SpriteView], np.ndarray]:
    """Visible sprites with their screen footprints, and a mask of HUD-overlay pixels."""
    cam = game.camera
    cv = camera_view(game)
    sprites = sorted(
        (s for s in game.current_level.get_sprites() if s.is_visible), key=lambda s: s.layer
    )
    owner = np.full((cv.height, cv.width), -1, dtype=np.int32)
    looks = []
    for i, s in enumerate(sprites):
        px = s.render()
        looks.append(hashlib.md5(px.tobytes() + str(px.shape).encode()).hexdigest()[:12])
        h, w = px.shape
        rx, ry = s.x - cv.x, s.y - cv.y
        x0, x1, y0, y1 = max(0, rx), min(cv.width, rx + w), max(0, ry), min(cv.height, ry + h)
        if x1 <= x0 or y1 <= y0:
            continue
        region = px[y0 - ry : y1 - ry, x0 - rx : x1 - rx]
        owner[y0:y1, x0:x1][region >= 0] = i
    if cv.scale > 1:
        owner = np.repeat(np.repeat(owner, cv.scale, axis=0), cv.scale, axis=1)
    screen = np.full((64, 64), -1, dtype=np.int32)
    screen[cv.row_off : cv.row_off + owner.shape[0], cv.col_off : cv.col_off + owner.shape[1]] = (
        owner
    )

    raw = np.full((64, 64), cam.letter_box, dtype=np.int8)
    view = cam._raw_render(game.current_level.get_sprites())
    if cv.scale > 1:
        view = np.repeat(np.repeat(view, cv.scale, axis=0), cv.scale, axis=1)
    raw[cv.row_off : cv.row_off + view.shape[0], cv.col_off : cv.col_off + view.shape[1]] = view
    hud = cam.render(game.current_level.get_sprites()) != raw

    views = {}
    for i, s in enumerate(sprites):
        rows, cols = np.nonzero(screen == i)
        if len(rows):
            fp = frozenset(zip(rows.tolist(), cols.tolist()))
            views[id(s)] = SpriteView(id(s), s.name, s.x, s.y, looks[i], fp)
    return views, hud


@dataclass(frozen=True)
class GTMove:
    key: int
    name: str
    dr: int  # screen pixels
    dc: int
    footprint_before: frozenset[tuple[int, int]]


def true_moves(
    before: dict[int, SpriteView], after: dict[int, SpriteView], scale: int
) -> list[GTMove]:
    """Sprites that visibly translated: same appearance, and the visible footprint after is
    the footprint before shifted (a sprite sliding under a mask or off-screen *looks* like
    it shrinks, not moves). Same camera assumed."""
    out = []
    for key in before.keys() & after.keys():
        b, a = before[key], after[key]
        if (b.x, b.y) == (a.x, a.y) or b.look != a.look:
            continue
        dr, dc = (a.y - b.y) * scale, (a.x - b.x) * scale
        if frozenset((r + dr, c + dc) for r, c in b.footprint) == a.footprint:
            out.append(GTMove(key, b.name, dr, dc, b.footprint))
    return out


def position_moves(
    before: dict[int, SpriteView], after: dict[int, SpriteView], scale: int
) -> list[GTMove]:
    """Sprites whose position changed, whatever their look did (a player that turns while it
    moves, one partly hidden after the move): the engine's own notion of a move."""
    out = []
    for key in before.keys() & after.keys():
        b, a = before[key], after[key]
        if (b.x, b.y) != (a.x, a.y):
            out.append(GTMove(key, b.name, (a.y - b.y) * scale, (a.x - b.x) * scale, b.footprint))
    return out
