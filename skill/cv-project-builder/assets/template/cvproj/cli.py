"""python -m cvproj <command> [--config config.yaml]"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

from .config import ConfigError, load_config, resolve, run_dir
from .data import DataError, load_image, list_images, read_dataset


def task_module(task: str):
    return importlib.import_module(f".tasks.{'detection' if task == 'tracking' else task}", __package__)


def _splits(cfg):
    from .split import read_splits
    return read_splits(cfg, read_dataset(cfg))


def _no_training_data(cfg):
    return cfg["task"] == "tracking" and cfg["data"]["format"] is None


def cmd_check(cfg, args):
    if _no_training_data(cfg):
        print("tracking with COCO classes has no training data to check")
        return 0
    from .check import check_dataset, format_report
    r = check_dataset(cfg)
    print(format_report(r))
    corrupt = sorted({e["image"] for e in r["errors"]})
    if corrupt:
        print(f"\n{len(corrupt)} images have errors. Fix them, or leave them out in config.yaml:")
        print(yaml.safe_dump({"data": {"exclude": corrupt}}, allow_unicode=True, sort_keys=False))
    return 1 if corrupt else 0


def cmd_preview(cfg, args):
    if _no_training_data(cfg):
        print("no labelled data to show")
        return 0
    from .preview import write_preview
    print(write_preview(cfg))
    return 0


def cmd_split(cfg, args):
    if _no_training_data(cfg):
        print("nothing to split")
        return 0
    from . import split as S
    if S.splits_file(cfg).is_file() and not args.force:
        print("splits.csv exists; use --force to replace it (then retrain, or old results are invalid)")
        return 1
    samples = read_dataset(cfg)
    d = S.duplicate_distance(cfg, samples)
    groups = S.merge_groups(samples, S.find_duplicates(cfg, samples, d))
    split = S.make_split(cfg, samples, groups)
    S.write_splits(cfg, samples, split, groups)
    print(f"{len(samples)} images in {max(groups) + 1} independent groups; largest group "
          f"{max(Counter(groups).values())}; near-duplicate distance {d}")
    for k in S.SPLITS:
        c = Counter()
        for s, w in zip(samples, split):
            if w == k:
                c["images"] += 1
                c.update([s.kind] if s.kind else [cfg["data"]["classes"][b] for b in s.box_labels])
        print(f"  {k}: {dict(c)}")
    return 0


def cmd_train(cfg, args):
    from .tasks.common import write_json
    info = task_module(cfg["task"]).train(cfg, None if _no_training_data(cfg) else _splits(cfg))
    write_json(cfg, "train.json", info)
    print(json.dumps({k: v for k, v in info.items() if k != "history"}, indent=2))
    return 0


def cmd_evaluate(cfg, args):
    from .tasks.common import write_json
    out = {} if _no_training_data(cfg) else task_module(cfg["task"]).evaluate(cfg, _splits(cfg))
    if cfg["task"] == "tracking":
        from .video import evaluate_video
        out = {"detection": out or None, "tracking": evaluate_video(cfg)}
    write_json(cfg, "metrics.json", out)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def cmd_predict(cfg, args):
    from .tasks.common import checkpoint_path
    src = Path(args.input)
    files = [src] if src.is_file() else list_images(src)
    if not files:
        raise DataError(f"no images in {src}")
    out = Path(args.output) if args.output else run_dir(cfg) / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    p = task_module(cfg["task"]).Predictor(checkpoint_path(cfg))
    results = {}
    for f in files:
        im = load_image(f)
        r = p.predict(im)
        name = f.name if src.is_file() else f.relative_to(src).as_posix()
        p.draw(im, r).save(out / (name.replace("/", "_") + ".png"))
        results[name] = {k: v for k, v in r.items() if k not in ("mask", "map")}
        if "mask" in r:
            from PIL import Image
            Image.fromarray(r["mask"]).save(out / (name.replace("/", "_") + ".mask.png"))
    (out / "predictions.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(files)} images -> {out}")
    if len(files) <= 5:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


def cmd_track(cfg, args):
    from .video import track_video
    src = Path(args.input) if args.input else resolve(cfg, cfg["track"]["video"] or "")
    out = Path(args.output) if args.output else run_dir(cfg) / "tracking"
    print(json.dumps(track_video(cfg, src, out, not args.no_video, args.max_frames), indent=2, ensure_ascii=False))
    return 0


def cmd_report(cfg, args):
    from .report import write_report
    print(write_report(cfg))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cvproj", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    for name, text in [("check", "find problems in the dataset"), ("preview", "draw the labels on 12 images"),
                       ("split", "write splits.csv without leakage"),
                       ("train", "train and keep the best checkpoint"), ("evaluate", "measure on the test split"),
                       ("predict", "run on an image or a folder"), ("track", "run on a video"),
                       ("report", "write RESULTS.md from the measured numbers")]:
        p = sub.add_parser(name, help=text)
        p.add_argument("--config", default="config.yaml")
        if name == "split":
            p.add_argument("--force", action="store_true")
        if name == "predict":
            p.add_argument("input")
        if name == "track":
            p.add_argument("input", nargs="?")
            p.add_argument("--no-video", action="store_true")
            p.add_argument("--max-frames", type=int)
        if name in ("predict", "track"):
            p.add_argument("--output")
    args = ap.parse_args(argv)
    try:
        return globals()[f"cmd_{args.command}"](load_config(args.config), args)
    except (ConfigError, DataError, OSError, RuntimeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
