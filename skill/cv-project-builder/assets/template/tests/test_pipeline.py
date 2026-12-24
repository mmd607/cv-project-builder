"""Each task from raw files to a report, without pretrained weights. Tasks not in this project are skipped."""
import importlib.util
import json

import pytest
import synth
import torch
import yaml

from cvproj.cli import main

COMMON = {"model": {"pretrained": False}}
CASES = {
    "classification": (synth.folder, {"data": {"format": "folder"}, "model": {"image_size": 64},
                                      "train": {"epochs": 6, "batch_size": 8, "lr": 2e-3}, "eval": {"positive_class": "square"}},
                       "auroc", 0.8),
    "detection": (synth.coco, {"data": {"format": "coco", "images": "images", "annotations": "ann.json"},
                               "model": {"image_size": 96}, "train": {"epochs": 1, "batch_size": 2, "max_steps_per_epoch": 3}},
                  "ap50", 0.0),
    "segmentation": (synth.masks, {"data": {"format": "masks", "images": "images", "annotations": "masks", "classes": ["square"]},
                                   "model": {"image_size": 96}, "train": {"epochs": 2, "batch_size": 4, "lr": 2e-3}},
                     "mean_dice", 0.0),
    "anomaly": (synth.anomaly, {"data": {"format": "anomaly", "images": "images", "annotations": "masks"},
                                "model": {"image_size": 96}, "eval": {"threshold_rule": "max_fpr", "threshold_target": 0.05}},
                "image_auroc", 0.8),
}


@pytest.mark.parametrize("task", CASES)
def test_from_files_to_report(task, tmp_path, capsys):
    if importlib.util.find_spec(f"cvproj.tasks.{task}") is None:
        pytest.skip(f"{task} is not part of this project")
    make, over, key, floor = CASES[task]
    make(tmp_path / "data")
    cfg = {"task": task, "project": "t", **over, "model": {**COMMON["model"], **over["model"]}}
    f = tmp_path / "config.yaml"
    f.write_text(yaml.safe_dump(cfg))
    for command in ("check", "preview", "split", "train", "evaluate", "report"):
        assert main([command, "--config", str(f)]) == 0, capsys.readouterr()
    assert (tmp_path / "runs/labels_preview.png").is_file()
    m = json.loads((tmp_path / "runs/metrics.json").read_text())
    assert m[key] >= floor and m["test_images"] > 0
    assert "pretrained" in (tmp_path / "RESULTS.md").read_text()
    image = next(p for p in (tmp_path / "data").rglob("*.png") if "mask" not in str(p))
    assert main(["predict", str(image), "--config", str(f)]) == 0
    assert (tmp_path / "runs/predictions/predictions.json").is_file()
    assert main(["split", "--config", str(f)]) == 1            # refuses to overwrite silently


def test_missing_weights_stop_with_instructions(tmp_path, monkeypatch, capsys):
    if importlib.util.find_spec("cvproj.tasks.classification") is None:
        pytest.skip("classification is not part of this project")
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path / "empty"))
    synth.folder(tmp_path / "data")
    f = tmp_path / "config.yaml"
    f.write_text(yaml.safe_dump({"task": "classification", "data": {"format": "folder"}}))
    assert main(["split", "--config", str(f)]) == 0
    assert main(["train", "--config", str(f)]) == 2
    err = capsys.readouterr().err
    assert "resnet18-f37072fd.pth" in err and "allow_download" in err
