"""Generate a synthetic conveyor belt: labelled training frames from 24 clips, and one long unseen test video
with exact tracks. Two part types (washer, bolt), overlaps, a post that hides parts, noise and motion blur.

    python make_belt_data.py <project>/data
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

W, H, SPEED = 640, 360, 5.0
CLASSES = ["washer", "bolt"]


def draw(img, kind, x, y, angle, tone):
    c = (int(tone), int(tone * 0.97), int(tone * 0.9))
    if kind == 0:
        cv2.circle(img, (round(x), round(y)), 20, c, 11, cv2.LINE_AA)
        return 26, 26
    d = np.array([np.cos(angle), np.sin(angle)])
    a, b = np.array([x, y]) - 26 * d, np.array([x, y]) + 26 * d
    cv2.line(img, tuple(a.round().astype(int)), tuple(b.round().astype(int)), c, 11, cv2.LINE_AA)
    n = np.array([-d[1], d[0]])
    cv2.line(img, tuple((b - 13 * n).round().astype(int)), tuple((b + 13 * n).round().astype(int)), c, 13, cv2.LINE_AA)
    return None


def clip(rng, n_frames, gap, wanted=lambda t: True):
    """Yield (t, frame, [(id, class, x1, y1, x2, y2)]) for wanted frames. Boxes are measured from drawn pixels."""
    light, belt = rng.uniform(0.75, 1.2), rng.uniform(45, 80)
    texture = cv2.GaussianBlur(rng.normal(0, 14, (H, W * 2)).astype(np.float32), (0, 0), 1.6)
    parts, next_id, spawn, speed = [], 1, 0.0, SPEED * rng.uniform(0.8, 1.25)
    for t in range(n_frames):
        if t >= spawn:
            parts.append(dict(id=next_id, k=int(rng.random() < 0.5), x=-30.0, y=rng.uniform(50, H - 50),
                              a=rng.uniform(0, np.pi * 2), tone=rng.uniform(130, 220), v=rng.uniform(0.97, 1.03)))
            next_id, spawn = next_id + 1, t + rng.uniform(*gap)
        for p in parts:
            p["x"] += speed * p["v"]
        parts = [p for p in parts if p["x"] < W + 40]
        if not wanted(t):
            continue
        shift = int(t * speed) % W
        gray = belt + texture[:, W - shift:2 * W - shift]
        img = np.repeat(np.clip(gray, 0, 255)[..., None], 3, 2).astype(np.uint8)
        truth = []
        for p in parts:
            layer = np.zeros((H, W, 3), np.uint8)
            draw(layer, p["k"], p["x"], p["y"], p["a"], 255)
            ys, xs = np.nonzero(layer[..., 0] > 100)
            draw(img, p["k"], p["x"], p["y"], p["a"], p["tone"])
            if len(xs) > 250:
                truth.append((p["id"], p["k"], int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
        cv2.rectangle(img, (420, 0), (434, H), (30, 60, 90), -1)          # post in front of the belt
        img = cv2.blur(img, (5, 1))
        img = np.clip(img * light + rng.normal(0, 7, img.shape), 0, 255).astype(np.uint8)
        yield t, img, truth


def main(out: Path):
    (out / "frames").mkdir(parents=True, exist_ok=False)
    images, anns = [], []
    for c in range(24):
        rng = np.random.default_rng(100 + c)
        for t, img, truth in clip(rng, 200, (12, 40), lambda t: t >= 40 and t % 16 == 0):
            name = f"clip{c:02d}_{t:03d}.jpg"
            cv2.imwrite(str(out / "frames" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            images.append({"id": len(images), "file_name": name, "width": W, "height": H})
            for _, k, x1, y1, x2, y2 in truth:
                anns.append({"id": len(anns), "image_id": images[-1]["id"], "category_id": k + 1,
                             "bbox": [x1, y1, x2 - x1, y2 - y1]})
    cats = [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)]
    (out / "annotations.json").write_text(json.dumps({"images": images, "annotations": anns, "categories": cats}))
    w = cv2.VideoWriter(str(out / "belt_test.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
    rows = []
    for t, img, truth in clip(np.random.default_rng(9), 1500, (10, 34)):
        w.write(img)
        rows += [[t + 1, i, x1, y1, x2 - x1, y2 - y1, CLASSES[k]] for i, k, x1, y1, x2, y2 in truth]
    w.release()
    with open(out / "belt_test_tracks.csv", "w", newline="") as f:
        csv.writer(f).writerows([["frame", "id", "x", "y", "w", "h", "class"], *rows])
    print(f"{len(images)} frames, {len(anns)} boxes; test video: 1500 frames, {len({r[1] for r in rows})} parts")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
