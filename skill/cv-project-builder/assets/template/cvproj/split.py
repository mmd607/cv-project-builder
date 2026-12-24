"""Group-aware, stratified train/val/test split that also keeps near-duplicate images together."""
from __future__ import annotations

import csv
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .config import run_dir
from .data import DataError, Sample, load_image

SPLITS = ("train", "val", "test")


def dhash(image: Image.Image, side: int = 16) -> np.ndarray:
    """Difference hash, side*side bits. Survives resizing, recompression and brightness changes."""
    a = np.asarray(image.convert("L").resize((side + 1, side), Image.Resampling.BOX), np.int16)
    return np.packbits(a[:, 1:] > a[:, :-1])


def hash_images(cfg: dict, samples: list[Sample]) -> np.ndarray:
    """Hash every image; results are cached in runs/hashes.npz and reused while files are unchanged."""
    cache_file = run_dir(cfg) / "hashes.npz"
    stamps = {s.id: f"{s.id}|{s.path.stat().st_size}|{s.path.stat().st_mtime_ns}" for s in samples}
    cache = {}
    if cache_file.is_file():
        with np.load(cache_file) as z:
            cache = dict(zip(z["keys"].tolist(), z["hashes"]))

    def one(s):
        hit = cache.get(stamps[s.id])
        if hit is not None:
            return hit
        try:
            return dhash(load_image(s.path))
        except OSError as e:
            raise DataError(f"cannot read {s.id} ({e}); run `check` and add damaged files to data.exclude") from e

    with ThreadPoolExecutor(8) as pool:
        hashes = np.stack(list(pool.map(one, samples)))
    np.savez(cache_file, keys=np.array([stamps[s.id] for s in samples]), hashes=hashes)
    return hashes


def near_duplicates(hashes: np.ndarray, distance: int) -> list[tuple[int, int, int]]:
    """All pairs (i, j, hamming distance) with i < j and distance <= `distance`."""
    pairs = []
    for i in range(len(hashes) - 1):
        d = np.bitwise_count(hashes[i + 1:] ^ hashes[i]).sum(1) if hasattr(np, "bitwise_count") \
            else np.unpackbits(hashes[i + 1:] ^ hashes[i], axis=1).sum(1)
        pairs += [(i, i + 1 + int(j), int(d[j])) for j in np.flatnonzero(d <= distance)]
    return pairs


def find_duplicates(cfg: dict, samples: list[Sample], distance: int) -> list[tuple[int, int, int]]:
    """Pairs to keep in one split. Distance 0 means byte-identical files; above that, similar hashes."""
    if distance > 0:
        return near_duplicates(hash_images(cfg, samples), distance) if samples else []
    first, pairs = {}, []
    for i, s in enumerate(samples):
        k = hashlib.sha1(s.path.read_bytes()).digest()
        if first.setdefault(k, i) != i:
            pairs.append((first[k], i, 0))
    return pairs


def duplicate_distance(cfg: dict, samples: list[Sample]) -> int:
    """Fixed-camera data looks alike everywhere, so only exact copies are merged when groups are known."""
    d = cfg["split"]["near_duplicate_distance"]
    if d is not None:
        return int(d)
    return 0 if cfg["task"] == "anomaly" or any(s.group for s in samples) else 10


def merge_groups(samples: list[Sample], pairs) -> list[int]:
    """Union-find over declared groups and duplicate pairs. Returns one integer group per sample."""
    parent = list(range(len(samples)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, s in enumerate(samples):
        if s.group is not None:
            parent[find(i)] = find(first.setdefault(s.group, i))
    for i, j, *_ in pairs:
        parent[find(i)] = find(j)
    names = {}
    return [names.setdefault(find(i), len(names)) for i in range(len(samples))]


def _strata(cfg, s: Sample) -> list[str]:
    if cfg["task"] in ("classification", "anomaly"):
        return [str(s.label)]
    if cfg["data"]["format"] == "masks":
        return ["image"]
    present = sorted(set(s.box_labels.tolist()) | {c for c, _ in s.polygons})
    return [str(c) for c in present] or ["empty"]


def make_split(cfg: dict, samples: list[Sample], groups: list[int]) -> list[str]:
    rng = np.random.default_rng(cfg["seed"])
    n_val, n_test = cfg["split"]["val"], cfg["split"]["test"]
    if cfg["task"] == "anomaly":          # train on good images only; every defect goes to test
        out = ["test"] * len(samples)
        good_groups = [g for g in dict.fromkeys(groups)
                       if all(s.label == 0 for s, h in zip(samples, groups) if h == g)]
        rng.shuffle(good_groups)
        n = len(good_groups)
        a, b = max(1, round(n * n_test)), max(1, round(n * n_val))
        where = {g: "test" if k < a else "val" if k < a + b else "train" for k, g in enumerate(good_groups)}
        for i, g in enumerate(groups):
            out[i] = where.get(g, "test")
        _check(cfg, samples, out)
        return out

    names = sorted({k for s in samples for k in _strata(cfg, s)})
    n_groups = max(groups) + 1
    counts = np.zeros((n_groups, len(names) + 1))
    for s, g in zip(samples, groups):
        counts[g, -1] += 1
        for k in _strata(cfg, s):
            counts[g, names.index(k)] += 1
    total = counts.sum(0)
    if counts[:, -1].max() > 0.6 * len(samples) and n_groups > 1 or n_groups < 3:
        raise DataError(
            f"the data has {n_groups} independent group(s) and the largest holds {int(counts[:, -1].max())} of "
            f"{len(samples)} images, so it cannot be split without leakage. Add images from other patients, "
            "videos or parts, set data.group_regex, or lower split.near_duplicate_distance if the images "
            "only look alike because the camera is fixed.")
    share = np.array([1 - n_val - n_test, n_val, n_test])
    target = share[:, None] * total
    have = np.zeros_like(target)
    order = rng.permutation(n_groups)
    order = order[np.argsort(-counts[order, -1], kind="stable")]
    assigned = np.zeros(n_groups, int)
    for g in order:                        # put each group where it leaves the smallest relative error
        cost = [(((have + (np.arange(3) == k)[:, None] * counts[g] - target) ** 2)
                 / (np.maximum(target, 1e-9) * 1.0)).sum() for k in range(3)]
        assigned[g] = int(np.argmin(cost))
        have[assigned[g]] += counts[g]
    out = [SPLITS[assigned[g]] for g in groups]
    _check(cfg, samples, out)
    return out


def _check(cfg, samples, split):
    c = Counter(split)
    empty = [k for k in SPLITS if not c[k]]
    if empty:
        raise DataError(f"split {empty} is empty; the dataset has too few independent images ({len(samples)})")
    if cfg["task"] == "classification":
        for i, name in enumerate(cfg["data"]["classes"]):
            for k in SPLITS:
                if not any(s.label == i and p == k for s, p in zip(samples, split)):
                    raise DataError(f"class '{name}' has no image in the {k} split; collect more of it")
    if cfg["task"] in ("detection", "tracking"):
        for i, name in enumerate(cfg["data"]["classes"]):
            for k in ("train", "test"):
                if not any(i in s.box_labels and p == k for s, p in zip(samples, split)):
                    raise DataError(f"class '{name}' has no box in the {k} split; collect more of it")


def splits_file(cfg: dict) -> Path:
    return Path(cfg["_dir"]) / "splits.csv"


def write_splits(cfg, samples, split, groups):
    with open(splits_file(cfg), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "split", "group"])
        w.writerows((s.id, k, g) for s, k, g in zip(samples, split, groups))


def read_splits(cfg: dict, samples: list[Sample]) -> dict[str, list[Sample]]:
    """Samples per split, with Sample.group set to the merged group. Verifies that no group leaks."""
    f = splits_file(cfg)
    if not f.is_file():
        raise DataError("splits.csv not found; run `python -m cvproj split` first")
    with open(f, newline="", encoding="utf-8") as h:
        table = {r["image"]: r for r in csv.DictReader(h)}
    if set(table) != {s.id for s in samples}:
        raise DataError("splits.csv does not match the dataset any more; run `split` again and retrain")
    out, seen = {k: [] for k in SPLITS}, {}
    for s in samples:
        r = table[s.id]
        s.group = r["group"]
        if seen.setdefault(s.group, r["split"]) != r["split"]:
            raise DataError(f"group {s.group} is in both {seen[s.group]} and {r['split']}: leakage")
        out[r["split"]].append(s)
    return out
