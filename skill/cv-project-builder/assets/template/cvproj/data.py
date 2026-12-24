"""Read every supported dataset layout into one list of Sample objects."""
from __future__ import annotations

import csv
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .config import data_path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class DataError(ValueError):
    pass


@dataclass
class Sample:
    id: str                       # path relative to the image folder, with forward slashes
    path: Path
    label: int | None = None      # classification; anomaly uses 0 = good, 1 = defect
    kind: str = ""                # class name (or defect type)
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))  # x1 y1 x2 y2
    box_labels: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))    # 0-based class
    polygons: list = field(default_factory=list)   # (class, [x, y, x, y, ...])
    mask_path: Path | None = None
    size: tuple | None = None     # (width, height) stated by the annotation file
    group: str | None = None


def load_image(path: str | Path) -> Image.Image:
    """RGB image with EXIF rotation applied. 16-bit images are stretched to 8 bits, not clipped."""
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    if im.mode.startswith("I") or im.mode == "F":
        a = np.asarray(im, dtype=np.float32)
        lo, hi = np.percentile(a, [0.5, 99.5])
        a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255
        im = Image.fromarray(a.astype(np.uint8))
    return im.convert("RGB")


def image_size(path: str | Path) -> tuple[int, int]:
    """(width, height) after EXIF rotation, from the header only, so it also works for damaged files."""
    with Image.open(path) as im:
        w, h = im.size
        return (h, w) if im.getexif().get(0x0112, 1) in (5, 6, 7, 8) else (w, h)


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise DataError(f"image folder not found: {folder}")
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS)


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _class_index(classes: list[str], name: str, where: str) -> int:
    if name not in classes:
        raise DataError(f"class '{name}' in {where} is not in data.classes {classes}")
    return classes.index(name)


def _read_folder(cfg):
    root = data_path(cfg, "images")
    if not root.is_dir():
        raise DataError(f"image folder not found: {root}")
    dirs = sorted(d.name for d in root.iterdir() if d.is_dir())
    classes = cfg["data"]["classes"] or dirs
    cfg["data"]["classes"] = classes
    missing = [c for c in classes if c not in dirs]
    if missing:
        raise DataError(f"no folder for classes {missing} in {root}; found {dirs}")
    return [Sample(_rel(p, root), p, label=i, kind=c)
            for i, c in enumerate(classes) for p in list_images(root / c)]


def _read_csv(cfg):
    root, table = data_path(cfg, "images"), data_path(cfg, "annotations")
    with open(table, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"image", "label"} <= set(rows[0]):
        raise DataError(f"{table} needs a header with columns image,label (optional: group)")
    classes = cfg["data"]["classes"] or sorted({r["label"] for r in rows})
    cfg["data"]["classes"] = classes
    return [Sample(r["image"].replace("\\", "/"), root / r["image"],
                   label=_class_index(classes, r["label"], str(table)), kind=r["label"],
                   group=r.get("group") or None) for r in rows]


def _read_coco(cfg):
    root, table = data_path(cfg, "images"), data_path(cfg, "annotations")
    d = json.loads(Path(table).read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in d["categories"]}
    used = {a["category_id"] for a in d["annotations"]}
    classes = cfg["data"]["classes"] or [names[i] for i in sorted(used)]
    cfg["data"]["classes"] = classes
    by_name = {}
    for p in list_images(root):
        by_name.setdefault(p.name, []).append(p)
    samples, broken = {}, []
    for im in d["images"]:
        name = im["file_name"].replace("\\", "/")
        path = root / name
        if not path.is_file():            # exports often drop or change the sub-folder
            hits = by_name.get(Path(name).name, [])
            if len(hits) != 1:
                broken.append(name)
                continue
            path = hits[0]
        samples[im["id"]] = Sample(_rel(path, root), path, size=(im["width"], im["height"]))
    if broken:
        raise DataError(f"{len(broken)} images in {table} are missing or ambiguous, e.g. {broken[:3]}")
    boxes = {i: [] for i in samples}
    for a in d["annotations"]:
        if a["image_id"] not in samples:
            raise DataError(f"annotation {a.get('id')} refers to unknown image {a['image_id']}")
        c = _class_index(classes, names[a["category_id"]], str(table))
        x, y, w, h = a["bbox"]
        boxes[a["image_id"]].append((x, y, x + w, y + h, c))
        seg = a.get("segmentation")
        if isinstance(seg, dict):
            if cfg["task"] == "segmentation":
                raise DataError("COCO RLE masks are not supported; export polygons or mask images")
        elif seg:
            samples[a["image_id"]].polygons += [(c, p) for p in seg if len(p) >= 6]
    for i, b in boxes.items():
        _set_boxes(samples[i], b)
    return list(samples.values())


def _set_boxes(sample: Sample, rows: list) -> None:
    a = np.asarray(rows, np.float32).reshape(-1, 5)
    sample.boxes, sample.box_labels = a[:, :4], a[:, 4].astype(np.int64)


def _read_yolo(cfg):
    root, labels = data_path(cfg, "images"), data_path(cfg, "annotations")
    classes = cfg["data"]["classes"]
    if not classes:
        raise DataError("YOLO labels store class numbers only, so data.classes is required")
    out, found = [], 0
    for p in list_images(root):
        rel = p.relative_to(root)
        txt = labels / rel.with_suffix(".txt")
        if not txt.is_file():
            txt = labels / (p.stem + ".txt")
        s = Sample(rel.as_posix(), p)
        rows = []
        if txt.is_file():
            found += 1
            w, h = image_size(p)
            for n, line in enumerate(txt.read_text().split("\n"), 1):
                v = line.split()
                if not v:
                    continue
                if len(v) != 5:
                    raise DataError(f"{txt}:{n} has {len(v)} values; expected 5 (class cx cy w h)")
                c, (cx, cy, bw, bh) = int(float(v[0])), map(float, v[1:])
                if not 0 <= c < len(classes):
                    raise DataError(f"{txt}:{n} uses class {c}, but there are {len(classes)} classes")
                rows.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h, c))
        _set_boxes(s, rows)
        out.append(s)
    if out and not found:
        raise DataError(f"no label file matches any image; looked in {labels}")
    return out


def _read_voc(cfg):
    root, labels = data_path(cfg, "images"), data_path(cfg, "annotations")
    by_stem = {p.stem: p for p in list_images(root)}
    parsed = []
    for x in sorted(labels.rglob("*.xml")):
        r = ET.parse(x).getroot()
        if x.stem not in by_stem:
            raise DataError(f"{x.name} has no image with the same name in {root}")
        objs = [(o.findtext("name"), [float(o.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")])
                for o in r.iter("object")]
        size = (int(r.findtext("size/width", "0")), int(r.findtext("size/height", "0")))
        parsed.append((by_stem[x.stem], objs, size if all(size) else None))
    if not parsed:
        raise DataError(f"no .xml files in {labels}")
    classes = cfg["data"]["classes"] or sorted({n for _, o, _ in parsed for n, _ in o})
    cfg["data"]["classes"] = classes
    out = []
    for p, objs, size in parsed:
        s = Sample(_rel(p, root), p, size=size)
        _set_boxes(s, [(*b, _class_index(classes, n, p.name)) for n, b in objs])
        out.append(s)
    return out


def _read_masks(cfg):
    root, masks = data_path(cfg, "images"), data_path(cfg, "annotations")
    if not cfg["data"]["classes"]:
        raise DataError("data.classes must name the foreground classes (mask value 1, 2, ...)")
    by_stem = {p.relative_to(masks).with_suffix("").as_posix(): p for p in list_images(masks)}
    out, missing = [], []
    for p in list_images(root):
        key = p.relative_to(root).with_suffix("").as_posix()
        if key not in by_stem:
            missing.append(key)
            continue
        out.append(Sample(_rel(p, root), p, mask_path=by_stem[key]))
    if missing:
        raise DataError(f"{len(missing)} images have no mask, e.g. {missing[:3]}. "
                        "Save an all-zero mask for images without any object.")
    return out


def _read_anomaly(cfg):
    """root/good/* and root/<defect type>/*; optional masks at <annotations>/<defect type>/<stem>.png"""
    root = data_path(cfg, "images")
    if not (root / "good").is_dir():
        raise DataError(f"anomaly data needs a 'good' folder inside {root}")
    mask_root = data_path(cfg, "annotations") if cfg["data"]["annotations"] else None
    kinds = ["good"] + sorted(d.name for d in root.iterdir() if d.is_dir() and d.name != "good"
                              and d.resolve() != (mask_root.resolve() if mask_root else None))
    out = []
    for k in kinds:
        for p in list_images(root / k):
            m = mask_root / k / (p.stem + ".png") if mask_root else None
            out.append(Sample(_rel(p, root), p, label=int(k != "good"), kind=k,
                              mask_path=m if m and m.is_file() else None))
    cfg["data"]["classes"] = ["good", "defect"]
    return out


READERS = {"folder": _read_folder, "csv": _read_csv, "coco": _read_coco, "yolo": _read_yolo,
           "voc": _read_voc, "masks": _read_masks, "anomaly": _read_anomaly}


def read_dataset(cfg: dict) -> list[Sample]:
    samples = READERS[cfg["data"]["format"]](cfg)
    skip = set(cfg["data"]["exclude"])
    unknown = skip - {s.id for s in samples}
    if unknown:
        raise DataError(f"data.exclude lists images that do not exist: {sorted(unknown)[:3]}")
    samples = [s for s in samples if s.id not in skip]
    if not samples:
        raise DataError("no images found; check data.root, data.images and the file extensions")
    ids = [s.id for s in samples]
    if len(set(ids)) != len(ids):
        raise DataError("the same image is listed more than once in the annotations")
    _assign_groups(cfg, samples)
    return samples


def _assign_groups(cfg, samples):
    if cfg["data"]["group_csv"]:
        with open(data_path(cfg, "group_csv"), newline="", encoding="utf-8-sig") as f:
            table = {r["image"].replace("\\", "/"): r["group"] for r in csv.DictReader(f)}
        for s in samples:
            if s.id not in table:
                raise DataError(f"{s.id} is missing from data.group_csv")
            s.group = table[s.id]
    elif cfg["data"]["group_regex"]:
        rx = re.compile(cfg["data"]["group_regex"])
        for s in samples:
            m = rx.search(s.id)
            if not m:
                raise DataError(f"data.group_regex does not match '{s.id}'")
            s.group = m.group(1)


def load_mask(sample: Sample, size: tuple[int, int], n_classes: int) -> np.ndarray:
    """uint8 class map: 0 background, 1..n foreground. `size` is (width, height) of the image."""
    if sample.mask_path is not None:
        m = np.asarray(Image.open(sample.mask_path))
        if m.ndim == 3:
            m = m[..., 0]
        if (m.shape[1], m.shape[0]) != tuple(size):
            raise DataError(f"mask of {sample.id} is {m.shape[1]}x{m.shape[0]}, image is {size[0]}x{size[1]}")
        if n_classes == 1:
            return (m > 0).astype(np.uint8)
        if m.max() > n_classes:
            raise DataError(f"mask of {sample.id} has value {m.max()}, but there are {n_classes} classes")
        return m.astype(np.uint8)
    im = Image.new("L", size, 0)
    draw = ImageDraw.Draw(im)
    for c, poly in sample.polygons:
        draw.polygon([tuple(p) for p in np.asarray(poly, float).reshape(-1, 2)], fill=c + 1)
    return np.asarray(im)
