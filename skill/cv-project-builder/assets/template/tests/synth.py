"""Tiny generated datasets, so the tests need no download."""
import json

import numpy as np
from PIL import Image, ImageDraw


def background(rng, size=(96, 80)):
    base = rng.integers(60, 120)
    a = np.clip(base + rng.normal(0, 12, (size[1], size[0], 3)), 0, 255)
    return Image.fromarray(a.astype(np.uint8))


def shape(im, rng, kind):
    """Draw a bright square or a dark-blue disc; returns its box."""
    r = int(rng.integers(9, 15))
    x, y = int(rng.integers(r, im.width - r)), int(rng.integers(r, im.height - r))
    box = (x - r, y - r, x + r, y + r)
    d = ImageDraw.Draw(im)
    d.rectangle(box, fill=(240, 230, 60)) if kind == "square" else d.ellipse(box, fill=(20, 40, 230))
    return box


def folder(root, n=20, seed=0):
    rng = np.random.default_rng(seed)
    for kind in ("disc", "square"):
        (root / kind).mkdir(parents=True)
        for i in range(n):
            im = background(rng)
            shape(im, rng, kind)
            im.save(root / kind / f"p{i // 2:02d}_{i}.png")


def coco(root, n=30, seed=0):
    rng = np.random.default_rng(seed)
    (root / "images").mkdir(parents=True)
    images, anns = [], []
    for i in range(n):
        im = background(rng)
        name = f"{i:03d}.png"
        images.append({"id": i, "file_name": name, "width": im.width, "height": im.height})
        if i % 5:
            k = i % 2
            x1, y1, x2, y2 = shape(im, rng, ("disc", "square")[k])
            anns.append({"id": len(anns), "image_id": i, "category_id": k + 1, "bbox": [x1, y1, x2 - x1, y2 - y1],
                         "segmentation": [[x1, y1, x2, y1, x2, y2, x1, y2]]})
        im.save(root / "images" / name)
    cats = [{"id": 1, "name": "disc"}, {"id": 2, "name": "square"}]
    (root / "ann.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))


def masks(root, n=24, seed=0):
    rng = np.random.default_rng(seed)
    (root / "images").mkdir(parents=True), (root / "masks").mkdir()
    for i in range(n):
        im, m = background(rng), Image.new("L", (96, 80), 0)
        if i % 4:
            ImageDraw.Draw(m).rectangle(shape(im, rng, "square"), fill=255)
        im.save(root / "images" / f"{i}.png"), m.save(root / "masks" / f"{i}.png")


def anomaly(root, n=24, seed=0):
    rng = np.random.default_rng(seed)
    for kind, count in (("good", n), ("blob", 6)):
        (root / "images" / kind).mkdir(parents=True), (root / "masks" / kind).mkdir(parents=True)
        for i in range(count):
            im, m = background(rng), Image.new("L", (96, 80), 0)
            if kind == "blob":
                ImageDraw.Draw(m).rectangle(shape(im, rng, "square"), fill=255)
                m.save(root / "masks" / kind / f"{i}.png")
            im.save(root / "images" / kind / f"{i}.png")
