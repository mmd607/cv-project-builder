"""Draw the labels on a few random images, to see with your own eyes that they match."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .config import run_dir
from .data import load_image, load_mask, read_dataset
from .tasks.common import COLORS


def draw_labels(cfg: dict, s, side: int = 320) -> Image.Image:
    im = load_image(s.path)
    classes = cfg["data"]["classes"]
    if s.mask_path is not None or s.polygons:
        m = load_mask(s, im.size, 1 if cfg["task"] == "anomaly" else len(classes))
        a = np.array(im, np.float32)
        for v in range(1, int(m.max()) + 1):
            a[m == v] = 0.5 * a[m == v] + 0.5 * np.array(COLORS[(v - 1) % len(COLORS)])
        im = Image.fromarray(a.astype(np.uint8))
    scale = side / max(im.size)
    im = im.resize([max(1, round(v * scale)) for v in im.size])
    d = ImageDraw.Draw(im)
    for b, c in zip(s.boxes * scale, s.box_labels):
        d.rectangle(b.tolist(), outline=COLORS[c % len(COLORS)], width=2)
    tile = Image.new("RGB", (side + 6, side + 36), (30, 30, 30))
    tile.paste(im, (3, 33))
    text = s.kind or ", ".join(sorted({classes[c] for c in s.box_labels})) or ("mask" if s.mask_path else "no object")
    t = ImageDraw.Draw(tile)
    t.text((4, 2), text[:45], fill=(255, 220, 80), font_size=13)
    t.text((4, 17), s.id[-45:], fill=(200, 200, 200), font_size=11)
    return tile


def write_preview(cfg: dict, n: int = 12) -> Path:
    samples = read_dataset(cfg)
    rng = np.random.default_rng(cfg["seed"])
    # half with objects or defects when there are any, so that rare labels are not missed
    marked = [i for i, s in enumerate(samples) if len(s.boxes) or s.polygons or s.label]
    pick = list(rng.permutation(marked)[:max(n // 2, 1)])
    rest = [i for i in rng.permutation(len(samples)) if i not in set(pick)]
    tiles = [draw_labels(cfg, samples[i]) for i in (pick + rest)[:n]]
    w, h = tiles[0].size
    cols = min(4, len(tiles))
    sheet = Image.new("RGB", (cols * w, -(-len(tiles) // cols) * h))
    for k, t in enumerate(tiles):
        sheet.paste(t, (k % cols * w, k // cols * h))
    out = run_dir(cfg) / "labels_preview.png"
    sheet.save(out)
    return out
