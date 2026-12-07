"""Coordinate reading from frame images: which rendering lets the model read positions best.

Questions come from frames of the public games (each level start and after random actions): a
colour that forms exactly one object on the frame -> "its first and last row and column?". Every
variant gets the same questions (paired); the model as in the games (thinking, T 0.6). Run against
a server whose max_pixels allows the largest variant (1344 x 1344 = 1,806,336 for s20):

    uv run python scripts/image_bench.py --llm-url http://127.0.0.1:8000 --name img1
    (Helios: SCRIPT=scripts/image_bench.py SCRIPT_ARGS="--name img1" MAX_PIXELS=495616 \
     sbatch cluster/helios_agent.sbatch)

Writes runs/image_bench_<name>/results.json and prints accuracy per variant.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
import re
import statistics as st
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# (Helios: matplotlib for the mpl variants lives in $A/pydeps-mpl, next to the checkout; appended,
# so the job's own numpy / pillow come first)
if (ROOT.parent / "pydeps-mpl").is_dir():
    sys.path.append(str(ROOT.parent / "pydeps-mpl"))

from arcagi3 import make_arcade
from arcagi3.agent.llm import LLM
from arcagi3.agent.loop import user_message
from arcagi3.env import list_games
from arcagi3.model.core import RESET, Action, Event, click
from arcagi3.model.history import Recorder
from arcagi3.perception.image import frame_image, frame_image_mpl

_RULER = {
    "scale": 10,
    "margin": 32,
    "fit": True,
    "sides": 4,
    "font_size": 13,
    "every": 4,
    "ticks": True,
}
# the image variants (board 64 x 10 px); v0 = the image before 2026-10-05 as the server saw it
VARIANTS = {
    "v0": {"scale": 10},  # 662 x 662, resized by the server to 640 x 640 (done here)
    "v1": {"scale": 10, "fit": True},  # 672 x 672: the same overlay, no resize
    "v2": {**_RULER, "guide_every": 8},  # 704 x 704: rulers on 4 sides, solid guides every 8
    "v3": {**_RULER, "guide_every": 4, "guide": "dotted"},  # dotted guides every 4
    "v4": {**_RULER, "guide_every": 0},  # no guides on the board
    # larger cells, the v2 overlay (832 / 1024 / 1344 px; 676 / 1,024 / 1,764 image tokens)
    "s12": {**_RULER, "scale": 12, "guide_every": 8},
    "s15": {**_RULER, "scale": 15, "guide_every": 8},
    "s20": {**_RULER, "scale": 20, "guide_every": 8},
    "s15ng": {**_RULER, "scale": 15, "guide_every": 0},  # the default since 2026-10-05
    # matplotlib's imshow look (frame_image_mpl, 1024 x 1024 like s15): ticks every 4 on all four
    # sides / left and bottom only, a minor tick per cell, guides every 8 on the cell borders
    "mpl15": {"mpl": True, "scale": 15, "sides": 4},
    "mpl15lb": {"mpl": True, "scale": 15, "sides": 2},
}
NAMES = {
    6: "magenta",
    7: "pink",
    8: "red",
    9: "blue",
    10: "light blue",
    11: "yellow",
    12: "orange",
    13: "maroon",
    14: "green",
    15: "purple",
}
SYSTEM = (
    "The image shows a 64x64 grid of coloured cells (row 0 at the top, column 0 at the left), "
    "with row and column numbers in its margins."
)
ANSWER = re.compile(
    r"rows?\s*(\d+)\s*[-–]\s*(\d+)\s*,?\s*col(?:umn)?s?\s*(\d+)\s*[-–]\s*(\d+)", re.IGNORECASE
)


def questions(n_max: int, seed: int = 0) -> list[dict]:
    """(game, frame, colour, bbox) for objects that are the only ones of their colour."""
    rng = random.Random(seed)
    arcade, out = make_arcade(), []
    for g in list_games():
        rec = Recorder(arcade.make(g))
        frames = [np.asarray(rec.grid).copy()]
        for i in range(60):
            avail = [a for a in rec.available if a not in (0, 7)]
            a = rng.choice(avail)
            act = click(rng.randrange(64), rng.randrange(64)) if a == 6 else Action(a)
            st_ = rec.step(act)
            if st_.event == Event.GAME_OVER:
                rec.step(RESET)
            if i % 6 == 5:  # (a snapshot every 6 actions)
                frames.append(np.asarray(rec.grid).copy())
        seen = set()
        for k, f in enumerate(frames):
            found = []
            for c, name in NAMES.items():
                lab, n = ndimage.label(f == c)
                if n != 1:
                    continue
                rows, cols = np.nonzero(lab)
                if not 1 <= len(rows) <= 120:
                    continue
                box = (int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max()))
                if (c, box) not in seen:
                    seen.add((c, box))
                    found.append({"game": g, "frame": k, "colour": c, "name": name, "box": box})
            rng.shuffle(found)
            out += [dict(q, grid=f.tolist()) for q in found[:3]]
    rng.shuffle(out)
    return out[:n_max]


def data_url(grid: np.ndarray, variant: str) -> str:
    kw = VARIANTS[variant]
    if kw.get("mpl"):
        img = frame_image_mpl(grid, **{k: v for k, v in kw.items() if k != "mpl"})
    else:
        img = frame_image(grid, **kw)
    if variant == "v0":  # (the server's processor: 662 -> 640, bicubic)
        img = img.resize((640, 640), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def ask(llm: LLM, q: dict, variant: str) -> dict:
    text = (
        f"There is exactly one {q['name']} object in this image (one connected group of "
        f"{q['name']} cells). What are its first and last row and its first and last column? "
        "Answer in exactly this form: rows R0-R1, cols C0-C1"
    )
    msgs = [
        {"role": "system", "content": SYSTEM},
        user_message(text, [data_url(np.array(q["grid"]), variant)]),
    ]
    t0 = time.time()
    try:
        r = llm.chat(msgs, None)
        content, reasoning, usage = r.content, r.reasoning, r.usage
    except Exception as e:  # noqa: BLE001 - one failed request is a missing answer
        content, reasoning, usage = "", f"error: {e}", {}
    m = ANSWER.findall(content) or ANSWER.findall(reasoning[-400:])
    got = tuple(int(x) for x in m[-1]) if m else None
    return {
        "variant": variant,
        "q": q["id"],
        "got": got,
        "want": q["box"],
        "usage": usage,
        "seconds": round(time.time() - t0, 1),
        "content": content[-300:],
    }


def summary(results: list[dict], ref: str = "v0") -> None:
    """Accuracy per variant; paired against ref (a variant of the run: v0 when it ran)."""
    by = {}
    for r in results:
        by.setdefault(r["variant"], []).append(r)
    base = {r["q"]: r for r in by.get(ref, [])}
    print(
        f"{'variant':8} {'n':>4} {'box':>6} {'coord':>6} {'+-1':>6} {'MAE':>5} {'parsed':>7} "
        f"{'prompt':>7} {'gen':>6}  vs {ref} (box right only here / only in {ref})"
    )
    for v in VARIANTS:
        rs = by.get(v, [])
        if not rs:
            continue
        ok = [r for r in rs if r["got"]]
        exact = [r["got"] == tuple(r["want"]) for r in rs]
        coord = [g == w for r in ok for g, w in zip(r["got"], r["want"], strict=True)]
        near = [all(abs(g - w) <= 1 for g, w in zip(r["got"], r["want"], strict=True)) for r in ok]
        mae = [abs(g - w) for r in ok for g, w in zip(r["got"], r["want"], strict=True)]
        pt = [r["usage"].get("prompt_tokens", 0) for r in rs if r["usage"]]
        ct = [r["usage"].get("completion_tokens", 0) for r in rs if r["usage"]]
        a = b = 0
        for r in rs:
            o = base.get(r["q"])
            if o is not None and v != ref:
                a += r["got"] == tuple(r["want"]) and o["got"] != tuple(o["want"])
                b += o["got"] == tuple(o["want"]) and r["got"] != tuple(r["want"])
        print(
            f"{v:8} {len(rs):4} {sum(exact) / len(rs):6.1%} {st.mean(coord) if coord else 0:6.1%} "
            f"{sum(near) / len(rs):6.1%} {st.mean(mae) if mae else 0:5.2f} {len(ok) / len(rs):7.0%} "
            f"{st.mean(pt) if pt else 0:7.0f} {st.mean(ct) if ct else 0:6.0f}  "
            + (f"{a} / {b}" if v != ref else "")
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--llm-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="qwen38")
    p.add_argument("--name", default="img")
    p.add_argument("--questions", type=int, default=240)
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--concurrency", type=int, default=24)
    p.add_argument("--max-tokens", type=int, default=4000)
    args = p.parse_args()
    out = ROOT / "runs" / f"image_bench_{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    qs = questions(args.questions)
    for i, q in enumerate(qs):
        q["id"] = i
    print(f"{len(qs)} questions from {len({q['game'] for q in qs})} games", flush=True)
    llm = LLM(args.llm_url, args.model, temperature=0.6, max_tokens=args.max_tokens)
    jobs = [(q, v) for v in args.variants.split(",") for q in qs]
    with ThreadPoolExecutor(args.concurrency) as ex:
        results = list(ex.map(lambda j: ask(llm, *j), jobs))
    meta = [{k: v for k, v in q.items() if k != "grid"} for q in qs]
    (out / "results.json").write_text(json.dumps({"questions": meta, "results": results}))
    names = args.variants.split(",")
    summary(results, "v0" if "v0" in names else names[0])


if __name__ == "__main__":
    main()
