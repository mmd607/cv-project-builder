"""Look for the data problems that quietly ruin a vision project."""
from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .config import run_dir
from .data import load_image, load_mask, read_dataset
from .split import duplicate_distance, find_duplicates

MIN_PER_CLASS = {"classification": 100, "detection": 100, "segmentation": 50, "tracking": 100}


def check_dataset(cfg: dict) -> dict:
    samples = read_dataset(cfg)
    classes = cfg["data"]["classes"]
    errors, warnings = [], []

    def inspect(s):
        problems = []
        try:
            size = load_image(s.path).size
        except Exception as e:                       # any decoder failure means the file is unusable
            return None, [("corrupt", s.id, f"{type(e).__name__}: {e}")]
        if s.size and tuple(s.size) != size:
            problems.append(("size_mismatch", s.id, f"annotation says {tuple(s.size)}, image is {size}"))
        for b in s.boxes:
            if b[2] - b[0] < 1 or b[3] - b[1] < 1:
                problems.append(("degenerate_box", s.id, str(b.tolist())))
            elif b[0] < -2 or b[1] < -2 or b[2] > size[0] + 2 or b[3] > size[1] + 2:
                problems.append(("box_outside_image", s.id, f"{b.tolist()} in {size}"))
        fg = None
        if cfg["task"] == "segmentation" or s.mask_path:
            try:
                fg = float((load_mask(s, size, 1 if cfg["task"] == "anomaly" else len(classes)) > 0).mean())
            except Exception as e:
                problems.append(("bad_mask", s.id, str(e)))
        return (size, fg), problems

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(inspect, samples))
    for _, problems in results:
        for kind, sid, text in problems:
            errors.append({"kind": kind, "image": sid, "detail": text})
    good = [s for s, (r, _) in zip(samples, results) if r is not None]
    sizes = [r[0] for r, _ in results if r is not None]

    dist = duplicate_distance(cfg, good)
    pairs = find_duplicates(cfg, good, dist)
    conflicts = [(good[i].id, good[j].id) for i, j, _ in pairs
                 if good[i].label is not None and good[i].label != good[j].label]
    kind = f"near-duplicate (distance <= {dist})" if dist else "identical-file"
    if pairs:
        warnings.append(f"{len(pairs)} {kind} pairs; they stay in one split")
    if conflicts:
        warnings.append(f"{len(conflicts)} duplicate pairs have different labels, e.g. {conflicts[0]}")

    if cfg["task"] in ("classification", "anomaly"):
        counts = Counter(s.kind for s in good)
    elif cfg["data"]["format"] == "masks":
        counts = Counter({"images with foreground": sum(bool(r and r[1]) for r, _ in results)})
    else:
        counts = Counter(classes[c] for s in good for c in s.box_labels)
        for c in classes:
            counts.setdefault(c, 0)
    empty = sum(not len(s.boxes) for s in good) if cfg["data"]["format"] in ("coco", "yolo", "voc") else None
    need = MIN_PER_CLASS.get(cfg["task"])
    if need:
        for name, n in counts.items():
            if n < need:
                warnings.append(f"class '{name}' has only {n} examples; below about {need}, expect noisy results")
    if counts and min(counts.values()) and max(counts.values()) / min(counts.values()) > 5 \
            and cfg["task"] == "classification":
        warnings.append("classes are imbalanced by more than 5x; accuracy alone will be misleading")
    if not any(s.group for s in samples):
        warnings.append("no patient/video/part id was given; images of the same subject may leak across splits")

    side = np.array(sizes) if sizes else np.zeros((1, 2))
    report = {
        "images": len(samples), "usable_images": len(good), "classes": list(classes),
        "counts": dict(counts), "images_without_objects": empty,
        "width": [int(side[:, 0].min()), int(np.median(side[:, 0])), int(side[:, 0].max())],
        "height": [int(side[:, 1].min()), int(np.median(side[:, 1])), int(side[:, 1].max())],
        "near_duplicate_pairs": len(pairs), "label_conflicts": conflicts[:20],
        "errors": errors, "warnings": warnings,
    }
    (run_dir(cfg) / "check.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def format_report(r: dict) -> str:
    lines = [f"{r['usable_images']}/{r['images']} images usable, classes {r['classes']}",
             f"counts: {r['counts']}", f"width min/median/max {r['width']}, height {r['height']}"]
    if r["images_without_objects"] is not None:
        lines.append(f"images without any object: {r['images_without_objects']}")
    for kind, n in Counter(e["kind"] for e in r["errors"]).items():
        first = next(e for e in r["errors"] if e["kind"] == kind)
        lines.append(f"ERROR {kind}: {n}, e.g. {first['image']}: {first['detail']}")
    lines += [f"warning: {w}" for w in r["warnings"]]
    return "\n".join(lines)
