"""Synthetic ball bearings seen by a fixed camera, as an anomaly dataset with masks.

Good parts vary in ball position, placement (+-3 px), brightness and noise. Defects: scratch, rust, dent, missing_ball,
debris.     python make_bearing_data.py <project>/data
"""
import sys
from pathlib import Path

import cv2
import numpy as np

S, BALLS = 256, 9


def bearing(rng, missing=None):
    c, img = np.array([S / 2, S / 2]) + rng.uniform(-3, 3, 2), np.full((S, S), 48, np.float32)
    p = tuple(c.round().astype(int))
    for r, tone in ((112, 175), (92, 135), (84, 70), (52, 140), (44, 180), (28, 48)):
        cv2.circle(img, p, r, tone, -1, cv2.LINE_AA)
    a0, holes = rng.uniform(0, 2 * np.pi), []
    for k in range(BALLS):
        a = a0 + 2 * np.pi * k / BALLS
        q = tuple((c + 68 * np.array([np.cos(a), np.sin(a)])).round().astype(int))
        holes.append(q)
        if k != missing:
            cv2.circle(img, q, 14, 200, -1, cv2.LINE_AA)
            cv2.circle(img, (q[0] - 4, q[1] - 4), 4, 245, -1, cv2.LINE_AA)
    return img, c, holes


def on_ring(rng, c):
    a, r = rng.uniform(0, 2 * np.pi), rng.choice([102, 48]) + rng.uniform(-4, 4)
    return c + r * np.array([np.cos(a), np.sin(a)])


def make(rng, kind):
    missing = int(rng.integers(BALLS)) if kind == "missing_ball" else None
    img, c, holes = bearing(rng, missing)
    mask = np.zeros((S, S), np.uint8)
    q = on_ring(rng, c)
    if kind == "missing_ball":
        cv2.circle(mask, holes[missing], 14, 255, -1)
    elif kind == "scratch":
        a, n = rng.uniform(0, np.pi), rng.uniform(12, 25)
        d = n * np.array([np.cos(a), np.sin(a)])
        ends = [tuple((q + s * d).round().astype(int)) for s in (-1, 1)]
        cv2.line(mask, *ends, 255, 2)
        img[mask > 0] += rng.choice([-1, 1]) * rng.uniform(35, 60)
    elif kind in ("rust", "dent"):
        axes = tuple(int(v) for v in (rng.integers(9, 18, 2) if kind == "rust" else rng.integers(4, 7, 2)))
        cv2.ellipse(mask, tuple(q.round().astype(int)), axes, rng.uniform(0, 180), 0, 360, 255, -1)
        soft = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 3 if kind == "rust" else 1)
        img -= soft * rng.uniform(35, 60)
    elif kind == "debris":
        for _ in range(rng.integers(5, 10)):
            cv2.circle(mask, tuple((q + rng.normal(0, 7, 2)).round().astype(int)), int(rng.integers(1, 3)), 255, -1)
        img[mask > 0] = rng.uniform(210, 250)
    img = cv2.GaussianBlur(img, (0, 0), 0.8) * rng.uniform(0.9, 1.1) + rng.normal(0, 4, (S, S))
    return np.clip(img, 0, 255).astype(np.uint8), mask


def main(out: Path):
    rng = np.random.default_rng(0)
    for kind, n in (("good", 1000), ("scratch", 60), ("rust", 60), ("dent", 60), ("missing_ball", 60), ("debris", 60)):
        (out / "images" / kind).mkdir(parents=True)
        if kind != "good":
            (out / "masks" / kind).mkdir(parents=True)
        for i in range(n):
            img, mask = make(rng, kind)
            cv2.imwrite(str(out / "images" / kind / f"{i:04d}.png"), img)
            if kind != "good":
                cv2.imwrite(str(out / "masks" / kind / f"{i:04d}.png"), mask)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
