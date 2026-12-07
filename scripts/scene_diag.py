"""Show where perception/scene.py and the engine disagree on one game's level start (dev tool):
each sprite (name, layer, pixels) and the scene objects over it - exact, split (with the parts) or
merged (with what else the object holds); and the scene's background vs the board's.

    uv run python scripts/scene_diag.py cd82 [level]
"""

from __future__ import annotations

import logging
import sys
from collections import Counter

import numpy as np

from arcagi3 import make_arcade
from arcagi3.groundtruth import sprite_views
from arcagi3.perception.scene import Scene

sys.stdout.reconfigure(encoding="utf-8")
H = "0123456789abcdef"


def crop(frame, px) -> str:
    rows = [r for r, _ in px]
    cols = [c for _, c in px]
    r0, r1, c0, c1 = min(rows), max(rows), min(cols), max(cols)
    if (r1 - r0) > 14 or (c1 - c0) > 30:
        return f"(box rows {r0}-{r1}, cols {c0}-{c1})"
    out = []
    for r in range(r0, r1 + 1):
        out.append("".join(H[int(frame[r, c])] if (r, c) in px else "." for c in range(c0, c1 + 1)))
    return "/".join(out)


def main() -> None:
    logging.disable(logging.CRITICAL)
    game_id = sys.argv[1]
    level = int(sys.argv[2]) - 1 if len(sys.argv) > 2 else 0
    env = make_arcade().make(game_id)
    game = env._game
    game.set_level(level)
    game.level_reset()
    frame = game.camera.render(game.current_level.get_sprites()).astype(np.int16)
    views, _hud = sprite_views(game)
    sprites = {id(s): s for s in game.current_level.get_sprites()}
    sc = Scene(frame)
    k, (oy, ox) = sc.grid
    objs = {
        t.name: frozenset(
            (oy + r * k + i, ox + c * k + j) for r, c in t.cells for i in range(k) for j in range(k)
        )
        for t in sc.things
    }
    names = Counter(v.name for v in views.values())
    print(
        f"{game_id} L{level + 1}: grid k={k} off={sc.grid[1]}, scene bg {H[sc.background]}, camera bg "
        f"{H[game.camera._background]}; {len(sc.things)} objects, {len(views)} sprites"
    )
    for key, v in sorted(views.items(), key=lambda kv: (sprites[kv[0]].layer, kv[1].name)):
        if names[v.name] >= 10:
            continue
        px = frozenset(p for p in v.footprint if frame[p] != sc.background)
        if not px or len(v.footprint) >= 0.25 * 4096:
            continue
        hits = {n: o for n, o in objs.items() if o & px}
        exact = [n for n, o in hits.items() if len(o & px) / len(o | px) >= 0.9]
        if exact:
            verdict = f"= {exact[0]}"
        elif len(hits) == 1:
            n, o = next(iter(hits.items()))
            verdict = f"MERGED in {n} (+{len(o - px)} px of: " + ", ".join(
                f"{vv.name}" for kk, vv in views.items() if kk != key and vv.footprint & o
            )[:80] + ")"
        else:
            verdict = f"SPLIT in {len(hits)}: " + ", ".join(
                f"{n}[{len(o & px)}px]" for n, o in hits.items()
            )
        print(f"  {v.name[:20]:20s} L{sprites[key].layer:>3} {len(px):4d}px {crop(frame, px)[:70]:70s} {verdict}")


if __name__ == "__main__":
    main()
