"""RESULTS.md: only numbers that were measured, plus the caveats that follow from the data."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from .config import run_dir
from .split import splits_file


def _load(cfg, name):
    f = run_dir(cfg) / name
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def _rows(d: dict, prefix="") -> list[tuple[str, str]]:
    out = []
    for k, v in d.items():
        name = f"{prefix}{k.replace('_', ' ')}"
        if isinstance(v, dict):
            out += _rows(v, name + ": ")
        elif isinstance(v, float):
            out.append((name, f"{v:.3f}"))
        elif isinstance(v, list) and v and all(isinstance(x, float) for x in v):
            out.append((name, " to ".join(f"{x:.3f}" for x in v)))
        else:
            out.append((name, "not measured" if v is None else str(v)))
    return out


def caveats(cfg, check, train, metrics) -> list[str]:
    out = []
    if cfg["medical"]:
        out.append("**Not for diagnosis.** This is a learning project. It has not been clinically validated.")
    if cfg["data"]["format"] and not (cfg["data"]["group_regex"] or cfg["data"]["group_csv"]):
        out.append("No patient, video or part id was available. Near-duplicate images were kept together, but "
                   "images of the same subject may still be in both training and test data, which inflates results.")
    if not cfg["model"]["pretrained"]:
        out.append("The model did not start from pretrained weights.")
    m = metrics.get("detection") or metrics
    if m.get("test_images") and m["test_images"] < 100:
        out.append(f"The test set has only {m['test_images']} images, so the intervals are wide.")
    if train and train.get("trained") is False:
        out.append("The detector is a pretrained COCO model that was not trained or measured on this footage.")
    note = (metrics.get("tracking") or {}).get("note")
    if note:
        out.append(note[0].upper() + note[1:] + ".")
    if check and check.get("label_conflicts"):
        out.append(f"{len(check['label_conflicts'])} or more near-duplicate image pairs carry different labels.")
    out.append("Results hold for data like the test set. A different camera, site or population needs a new test.")
    return out


def write_report(cfg) -> Path:
    metrics = _load(cfg, "metrics.json")
    if metrics is None:
        raise FileNotFoundError("runs/metrics.json not found; run `python -m cvproj evaluate` first")
    check, train = _load(cfg, "check.json"), _load(cfg, "train.json")
    lines = [f"# Results: {cfg['project']}", "", "Written by `python -m cvproj report` from the files in `runs/`.", ""]
    if splits_file(cfg).is_file():
        with open(splits_file(cfg), newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        images, groups = Counter(r["split"] for r in rows), {(r["split"], r["group"]) for r in rows}
        lines += ["## Data", "", "| Split | Images | Independent groups |", "|---|---|---|"]
        lines += [f"| {k} | {images[k]} | {sum(s == k for s, _ in groups)} |" for k in ("train", "val", "test")] + [""]
    if train and "best_epoch" in train:
        lines += ["## Training", "", f"Best epoch {train['best_epoch']} of {len(train['history'])}, chosen by "
                  f"{train['selected_by']} ({train['best_val_score']:.3f}). {train['parameters'] / 1e6:.1f} M parameters, "
                  f"{train['seconds'] / 60:.1f} min on {train['device']}.", ""]
    lines += ["## Test set", "", "| Measure | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in _rows(metrics)] + ["", "## Read this before using the model", ""]
    lines += [f"- {c}" for c in caveats(cfg, check, train, metrics)] + [""]
    out = Path(cfg["_dir"]) / "RESULTS.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
