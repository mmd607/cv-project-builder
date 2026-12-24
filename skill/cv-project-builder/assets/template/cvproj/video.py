"""Run detector + tracker over a video: tracks.csv, line counts, annotated video, optional scoring."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms

from .config import resolve, run_dir
from .data import DataError
from .metrics import tracking_metrics
from .tasks.common import COLORS, checkpoint_path
from .tasks.detection import Predictor
from .track import LineCounter, Tracker


def frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise DataError(f"cannot open video {path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()


def video_info(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise DataError(f"cannot open video {path}")
    out = {"fps": cap.get(cv2.CAP_PROP_FPS) or 25.0, "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
           "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    return out


def one_box_per_object(boxes, scores, labels, iou=0.7):
    """The detector suppresses overlaps per class; an object seen as both car and truck must count once."""
    if not len(boxes):
        return boxes, scores, labels
    k = nms(torch.as_tensor(boxes, dtype=torch.float32), torch.as_tensor(scores, dtype=torch.float32), iou).numpy()
    return boxes[k], scores[k], labels[k]


def make_counters(cfg) -> list[LineCounter]:
    out = []
    for line in cfg["track"]["lines"]:
        a = np.asarray(line, float)
        if a.shape != (2, 2) or np.allclose(a[0], a[1]):
            raise DataError(f"each entry of track.lines must be [[x1, y1], [x2, y2]] in pixels, got {line}")
        out.append(LineCounter(a[0], a[1]))
    return out


def track_video(cfg: dict, video: Path, out_dir: Path, write_video=True, max_frames=None, detect=None) -> dict:
    """`detect(frame_bgr) -> (boxes, scores, labels)` can be injected for testing."""
    classes = cfg["model"]["coco_classes"] or cfg["data"]["classes"]
    if detect is None:
        pred = Predictor(checkpoint_path(cfg))
        classes = pred.classes
        detect = lambda f: pred.raw(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    info, tracker, counters = video_info(video), Tracker(**cfg["track"]), make_counters(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    if write_video:
        writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), info["fps"],
                                 (info["width"], info["height"]))
        if not writer.isOpened():
            raise RuntimeError(f"cannot write a video in {out_dir}")
    rows, n, busy, seen = [], 0, 0.0, {}
    for n, frame in enumerate(frames(video), 1):
        start = time.perf_counter()
        tracks = tracker.update(*one_box_per_object(*detect(frame)))
        for c in counters:
            c.update(tracks)
        busy += time.perf_counter() - start
        for tid, b, s, k in tracks:
            seen[tid] = k
            rows.append([n, tid, *np.round([b[0], b[1], b[2] - b[0], b[3] - b[1]], 2), round(float(s), 4), classes[k]])
        if writer:
            _draw(frame, tracks, counters, classes)
            writer.write(frame)
        if max_frames and n >= max_frames:
            break
    if writer:
        writer.release()
    if n == 0:
        raise DataError(f"{video} has no readable frames")
    with open(out_dir / "tracks.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["frame", "id", "x", "y", "w", "h", "score", "class"], *rows])
    summary = {"video": Path(video).name, "frames": n, "tracks": len(seen),
               "tracks_per_class": {c: sum(v == i for v in seen.values()) for i, c in enumerate(classes)},
               "lines": [c.as_dict(classes) for c in counters], "frames_per_second": round(n / busy, 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _draw(frame, tracks, counters, classes):
    for c in counters:
        a, b = (tuple(int(v) for v in p) for p in (c.a, c.b))
        cv2.line(frame, a, b, (0, 0, 255), 2)
        cv2.putText(frame, f"{c.forward} / {c.backward}", (a[0] + 5, max(20, a[1] - 8)), 0, 0.8, (0, 0, 255), 2)
    for tid, box, _, k in tracks:
        x1, y1, x2, y2 = (int(v) for v in box)
        color = COLORS[k % len(COLORS)][::-1]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{tid} {classes[k]}", (x1, max(12, y1 - 5)), 0, 0.5, color, 2)


def read_tracks(path: Path, classes=None) -> dict:
    """frame -> (ids, boxes, labels) from a csv with columns frame,id,x,y,w,h (class is optional)."""
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            x, y, w, h = (float(r[k]) for k in "xywh")
            ids, boxes, labels = out.setdefault(int(r["frame"]), ([], [], []))
            ids.append(int(r["id"])), boxes.append([x, y, x + w, y + h])
            labels.append(classes.index(r["class"]) if classes and r.get("class") else 0)
    return out


def score_tracks(cfg: dict, truth_csv: Path, tracks_csv: Path, classes: list[str]) -> dict:
    truth, pred = read_tracks(truth_csv, classes), read_tracks(tracks_csv, classes)
    out = tracking_metrics({f: v[:2] for f, v in truth.items()}, {f: v[:2] for f, v in pred.items()})
    counts = []
    for data in (truth, pred):
        cs = make_counters(cfg)
        for f in sorted(data):
            for c in cs:
                c.update([(i, b, 1.0, k) for i, b, k in zip(*data[f])])
        counts.append([c.as_dict(classes) for c in cs])
    out["true_line_counts"], out["predicted_line_counts"] = counts
    return out


def evaluate_video(cfg: dict) -> dict:
    t = cfg["track"]
    if not (t["video"] and t["ground_truth"]):
        return {"note": "no track.video with track.ground_truth, so tracking quality was not measured"}
    out_dir = run_dir(cfg) / "video_test"
    summary = track_video(cfg, resolve(cfg, t["video"]), out_dir)
    classes = Predictor(checkpoint_path(cfg)).classes
    return {**score_tracks(cfg, resolve(cfg, t["ground_truth"]), out_dir / "tracks.csv", classes),
            "frames": summary["frames"], "frames_per_second": summary["frames_per_second"]}
