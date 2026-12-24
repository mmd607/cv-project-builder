"""Load config.yaml. Unknown keys are errors, so a typo cannot be silently ignored."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

TASKS = ("classification", "detection", "segmentation", "anomaly", "tracking")

DEFAULTS = {
    "project": "my-project",
    "task": None,
    "seed": 0,
    "medical": False,
    "data": {
        "format": None,          # folder | csv | coco | yolo | voc | masks | anomaly
        "root": "data",
        "images": None,          # image folder, relative to root
        "annotations": None,     # json / csv / label folder / mask folder, relative to root
        "classes": [],           # foreground classes, in label order
        "group_regex": None,     # first capture group of the image path is the patient / video / part id
        "group_csv": None,       # csv with columns image,group
        "exclude": [],           # image ids to leave out (e.g. corrupt files listed by `check`)
    },
    "split": {"val": 0.15, "test": 0.15, "near_duplicate_distance": None},
    "model": {"name": None, "pretrained": True, "allow_download": False, "image_size": None,
              "coco_classes": []},
    "train": {"epochs": 20, "batch_size": 16, "lr": 3e-4, "weight_decay": 1e-4, "patience": 6,
              "workers": 0, "amp": True, "balance": True, "hflip": True, "vflip": False,
              "color_jitter": 0.2, "max_steps_per_epoch": None},
    "eval": {"positive_class": None, "threshold_rule": "f1", "threshold_target": None,  # a rate between 0 and 1
             "score_threshold": None, "bootstrap": 1000},
    "track": {"high": 0.5, "low": 0.1, "iou": 0.2, "max_age": 30, "min_hits": 3, "min_box_area": 0,
              "lines": [], "ground_truth": None, "video": None},
}

FORMATS = {
    "classification": ("folder", "csv"),
    "detection": ("coco", "yolo", "voc"),
    "tracking": ("coco", "yolo", "voc", None),
    "segmentation": ("masks", "coco"),
    "anomaly": ("anomaly",),
}


class ConfigError(ValueError):
    pass


def _merge(base: dict, new: dict, where: str = "") -> dict:
    for key, value in (new or {}).items():
        if key not in base:
            raise ConfigError(f"unknown config key '{where}{key}'; allowed: {', '.join(sorted(base))}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ConfigError(f"'{where}{key}' must be a mapping")
            _merge(base[key], value, f"{where}{key}.")
        else:
            base[key] = value
    return base


def validate(cfg: dict) -> dict:
    if cfg["task"] not in TASKS:
        raise ConfigError(f"task must be one of {TASKS}, got {cfg['task']!r}")
    if cfg["data"]["format"] not in FORMATS[cfg["task"]]:
        raise ConfigError(f"task '{cfg['task']}' needs data.format in {FORMATS[cfg['task']]}, "
                          f"got {cfg['data']['format']!r}")
    s = cfg["split"]
    if not (0 < s["val"] < 1 and 0 < s["test"] < 1 and s["val"] + s["test"] < 0.9):
        raise ConfigError("split.val and split.test must be > 0 and leave at least 10% for training")
    if cfg["eval"]["threshold_rule"] not in ("f1", "max_fpr", "min_recall"):
        raise ConfigError("eval.threshold_rule must be f1, max_fpr or min_recall")
    if cfg["eval"]["threshold_rule"] != "f1" and cfg["eval"]["threshold_target"] is None:
        raise ConfigError("eval.threshold_target is required for max_fpr and min_recall")
    if cfg["task"] == "tracking" and cfg["data"]["format"] is None and not cfg["model"]["coco_classes"]:
        raise ConfigError("tracking needs either labelled frames (data.format) or model.coco_classes")
    if len(set(cfg["data"]["classes"])) != len(cfg["data"]["classes"]):
        raise ConfigError("data.classes contains duplicates")
    return cfg


def make_config(overrides: dict, base_dir: str | Path = ".") -> dict:
    cfg = validate(_merge(copy.deepcopy(DEFAULTS), overrides))
    cfg["_dir"] = str(Path(base_dir).resolve())
    return cfg


def load_config(path: str | Path) -> dict:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return make_config(raw, path.parent)


def resolve(cfg: dict, value: str | Path) -> Path:
    """Paths in the config are relative to the folder that holds config.yaml."""
    p = Path(value)
    return p if p.is_absolute() else Path(cfg["_dir"]) / p


def data_path(cfg: dict, key: str) -> Path:
    root = resolve(cfg, cfg["data"]["root"])
    value = cfg["data"][key]
    return root if value is None else root / value


def run_dir(cfg: dict) -> Path:
    d = resolve(cfg, "runs")
    d.mkdir(parents=True, exist_ok=True)
    return d
