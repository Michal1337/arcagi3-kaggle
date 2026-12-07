"""Frames as images for the model's vision encoder (whole-frame views; exact pixels stay text).

Nearest-neighbour upscaling keeps cells crisp; a margin carries row/col labels and guide lines
help locate objects, so coordinates can be read off and then checked with exact text crops.

The encoder (Qwen3-VL: 16 px patches merged 2 x 2) takes images in 32 px units up to the server's
max_pixels: any other size is resampled. The old 662 x 662 image (64 x 10 px + a 22 px margin)
was shrunk to 640 x 640 - cells 9.7 px, lines and labels blurred (2026-10-05). `fit` pads each
margin so the whole image is a multiple of 32 (image_size() is what max_pixels must allow).
"""

from __future__ import annotations

import base64
import io

import numpy as np
from arc_agi.rendering import COLOR_MAP, hex_to_rgb
from PIL import Image, ImageDraw, ImageFont

PALETTE = np.array([hex_to_rgb(COLOR_MAP[i]) for i in range(16)], dtype=np.uint8)
UNIT = 32  # the encoder's image unit (patch 16 x merge 2)
# the harness's frame image (with scale = px per cell): rulers on all four sides - numbers every
# 4 cells, a tick at every cell (longer every 4) - solid guides every 8, a multiple of 32 in size
# (704 x 704 at 10 px). Coordinate reading, 150 bounding-box questions from the public games
# (scripts/image_bench.py, 2026-10-05): exact box 25% vs 9% for the old image (labels every 8 on
# two sides, resized 662 -> 640), answered within the reply budget 72% vs 43%, 27% fewer thinking
# tokens; dotted guides every 4 / no guides were within noise of it. +16% image tokens (625 vs 541)
# (No guides + "the image is for orientation" in the frame note, e3b10f6 2026-10-05: coordinate
# reading the same (image_bench at 15 px, 38.0% vs 32.7% exact), but the agent scored 51.2 / 51.8
# on Helios vs 59.3 / 54.0 for the same code with guides - reverted 2026-10-06)
FRAME_STYLE = {"margin": 32, "fit": True, "sides": 4, "font_size": 13, "every": 4, "ticks": True}
FRAME_STYLE["guide_every"] = 8


def _font(size: int | None):
    if size is None:
        return None  # (PIL's small bitmap font, as before)
    try:
        return ImageFont.load_default(size=size)
    except (TypeError, OSError):  # (an old Pillow without FreeType)
        return None


def _margins(h: int, w: int, scale: int, margin: int, sides: int, fit: bool) -> tuple[int, int]:
    """(top/left margin, bottom/right margin) in pixels."""
    near, far = margin, margin if sides == 4 else 0
    if fit:  # pad so that each side of the image is a multiple of UNIT
        for _ in range(UNIT):
            if (h * scale + near + far) % UNIT == 0 and (w * scale + near + far) % UNIT == 0:
                break
            if sides == 4 and far < near:
                far += 1
            else:
                near += 1
    return near, far


def image_size(h: int = 64, w: int = 64, **kw) -> tuple[int, int]:
    """(width, height) of frame_image for an h x w frame with these settings."""
    scale, margin = kw.get("scale", 8), kw.get("margin", 22)
    near, far = _margins(h, w, scale, margin, kw.get("sides", 2), kw.get("fit", False))
    return w * scale + near + far, h * scale + near + far


def frame_image(
    frame: np.ndarray,
    scale: int = 8,
    every: int = 8,
    margin: int = 22,
    *,
    fit: bool = False,
    sides: int = 2,
    font_size: int | None = None,
    ticks: bool = False,
    guide_every: int | None = None,
    guide: str = "solid",
) -> Image.Image:
    """every: a label every this many cells; guide_every: a guide line across the board every this
    many cells (default: every; 0 = none), guide "solid" or "dotted" (1 px on, 2 off - not to be
    taken for a line of the game); ticks: a tick in the margin at every cell, longer every 4;
    sides: labels and ticks on the top and left (2) or on all four sides (4)."""
    h, w = frame.shape
    near, far = _margins(h, w, scale, margin, sides, fit)
    rgb = PALETTE[np.clip(frame, 0, 15)]
    rgb = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
    img = Image.new("RGB", (w * scale + near + far, h * scale + near + far), (255, 255, 255))
    img.paste(Image.fromarray(rgb), (near, near))
    draw = ImageDraw.Draw(img)
    font = _font(font_size)
    x1, y1 = near + w * scale, near + h * scale  # (the board's far edges)
    gstep = every if guide_every is None else guide_every
    grey = (128, 128, 128)
    if gstep:
        for k in range(0, max(h, w) + 1, gstep):
            p = near + k * scale
            if guide == "dotted":
                if k <= w:
                    for y in range(near, y1, 3):
                        draw.point((p, y), fill=grey)
                if k <= h:
                    for x in range(near, x1, 3):
                        draw.point((x, p), fill=grey)
            else:
                if k <= w:
                    draw.line([(p, near), (p, y1)], fill=grey, width=1)
                if k <= h:
                    draw.line([(near, p), (x1, p)], fill=grey, width=1)
    if ticks:  # a ruler in the margins: a tick per cell, longer every 4 (at the cell's middle)
        for k in range(max(h, w)):
            n = 8 if k % 4 == 0 else 3
            c = near + k * scale + scale // 2
            if k < w:
                draw.line([(c, near - n), (c, near - 1)], fill=(0, 0, 0))
                if far:
                    draw.line([(c, y1), (c, y1 + n - 1)], fill=(0, 0, 0))
            if k < h:
                draw.line([(near - n, c), (near - 1, c)], fill=(0, 0, 0))
                if far:
                    draw.line([(x1, c), (x1 + n - 1, c)], fill=(0, 0, 0))
    for k in range(0, max(h, w), every):  # labels: at the first cell of each group
        p = near + k * scale
        if k < w:
            draw.text((p + 1, 1), str(k), fill=(0, 0, 0), font=font)
            if far:
                draw.text((p + 1, y1 + far // 2), str(k), fill=(0, 0, 0), font=font)
        if k < h:
            draw.text((1, p + 1), str(k), fill=(0, 0, 0), font=font)
            if far:
                draw.text((x1 + far // 3, p + 1), str(k), fill=(0, 0, 0), font=font)
    return img


def frame_data_url(frame: np.ndarray, **kw) -> str:
    buf = io.BytesIO()
    frame_image(frame, **kw).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def frame_image_mpl(
    frame: np.ndarray,
    scale: int = 15,
    margin: int = 32,
    sides: int = 4,
    every: int = 4,
    guide_every: int = 8,
    font_size: float = 9,
) -> Image.Image:
    """(image_bench A/B, 2026-10-11) The frame as matplotlib's imshow draws it - the look of plots
    the model has seen a lot of: DejaVu Sans tick labels every `every` cells (on all four sides, or
    left and bottom with sides=2), a minor tick at every cell, grey guide lines on the cell borders
    every `guide_every` cells, the axes frame. The axes are placed to the pixel, so every cell is
    exactly scale x scale px and the image is the size of frame_image's with fit=True."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure

    h, w = frame.shape
    near, far = _margins(h, w, scale, margin, 4, True)
    width, height = w * scale + near + far, h * scale + near + far
    dpi = 100
    fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    FigureCanvasAgg(fig)
    # (left, bottom, width, height) in figure fractions; bottom counts from the image's bottom
    ax = fig.add_axes((near / width, far / height, w * scale / width, h * scale / height))
    ax.imshow(
        np.asarray(frame),
        cmap=ListedColormap(PALETTE / 255.0),
        vmin=-0.5,
        vmax=15.5,
        interpolation="nearest",
        aspect="auto",
    )
    ax.set_xticks(range(0, w, every))
    ax.set_yticks(range(0, h, every))
    ax.set_xticks(range(w), minor=True)
    ax.set_yticks(range(h), minor=True)
    both = sides == 4
    ax.tick_params(labelsize=font_size, top=both, right=both, labeltop=both, labelright=both)
    ax.tick_params(which="minor", length=2, top=both, right=both)
    for k in range(guide_every, max(h, w), guide_every or max(h, w)):  # (the frame is the border)
        if k < h:
            ax.axhline(k - 0.5, color="0.5", lw=0.6)
        if k < w:
            ax.axvline(k - 0.5, color="0.5", lw=0.6)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
