import csv

import numpy as np
import pytest
import synth
from PIL import Image

from cvproj import metrics as M
from cvproj.check import check_dataset
from cvproj.config import ConfigError, make_config
from cvproj.data import DataError, load_image, read_dataset
from cvproj.split import dhash, make_split, merge_groups, near_duplicates, read_splits, write_splits


def cfg_for(tmp, **data):
    task = data.pop("task", "classification")
    return make_config({"task": task, "data": {"root": str(tmp), **data}}, tmp)


def test_unknown_key_is_rejected():
    with pytest.raises(ConfigError, match="train.epoch'"):
        make_config({"task": "classification", "data": {"format": "folder"}, "train": {"epoch": 3}})


def test_format_must_fit_task():
    with pytest.raises(ConfigError, match="needs data.format"):
        make_config({"task": "detection", "data": {"format": "folder"}})


def test_16_bit_image_is_stretched_not_clipped(tmp_path):
    a = np.linspace(0, 60000, 64 * 64).reshape(64, 64).astype(np.uint16)
    Image.fromarray(a).save(tmp_path / "x.png")
    b = np.asarray(load_image(tmp_path / "x.png"))
    assert b[0, 0, 0] == 0 and b[-1, -1, 0] == 255 and 110 < b[32, 0, 0] < 145


def test_exif_rotation_and_non_ascii_path(tmp_path):
    im = Image.new("RGB", (40, 20))
    ex = im.getexif()
    ex[0x0112] = 6
    f = tmp_path / "عکس ۱.jpg"
    im.save(f, exif=ex)
    assert load_image(f).size == (20, 40)


def test_yolo_boxes_become_pixels(tmp_path):
    (tmp_path / "images").mkdir(), (tmp_path / "labels").mkdir()
    Image.new("RGB", (200, 100)).save(tmp_path / "images/a.png")
    (tmp_path / "labels/a.txt").write_text("1 0.5 0.5 0.2 0.4\n")
    c = cfg_for(tmp_path, task="detection", format="yolo", images="images", annotations="labels", classes=["a", "b"])
    s = read_dataset(c)[0]
    assert np.allclose(s.boxes, [[80, 30, 120, 70]]) and s.box_labels.tolist() == [1]
    (tmp_path / "labels/a.txt").write_text("2 0.5 0.5 0.2 0.4\n")
    with pytest.raises(DataError, match="class 2"):
        read_dataset(c)


def test_voc_reader(tmp_path):
    (tmp_path / "images").mkdir(), (tmp_path / "xml").mkdir()
    Image.new("RGB", (50, 40)).save(tmp_path / "images/a.png")
    (tmp_path / "xml/a.xml").write_text(
        "<annotation><size><width>50</width><height>40</height></size><object><name>bolt</name><bndbox>"
        "<xmin>1</xmin><ymin>2</ymin><xmax>30</xmax><ymax>20</ymax></bndbox></object></annotation>")
    c = cfg_for(tmp_path, task="detection", format="voc", images="images", annotations="xml")
    s = read_dataset(c)[0]
    assert c["data"]["classes"] == ["bolt"] and s.boxes.tolist() == [[1, 2, 30, 20]]


def test_check_reports_corrupt_and_bad_boxes(tmp_path):
    synth.coco(tmp_path, 8)
    (tmp_path / "images/000.png").write_bytes(b"not an image")
    text = (tmp_path / "ann.json").read_text().replace('"width": 96', '"width": 99', 2)
    (tmp_path / "ann.json").write_text(text)
    r = check_dataset(cfg_for(tmp_path, task="detection", format="coco", images="images", annotations="ann.json"))
    assert {e["kind"] for e in r["errors"]} == {"corrupt", "size_mismatch"}
    assert r["usable_images"] == 7


def test_exclude_removes_and_rejects_unknown(tmp_path):
    synth.folder(tmp_path, 4)
    c = cfg_for(tmp_path, format="folder", exclude=["disc/p00_0.png"])
    assert len(read_dataset(c)) == 7
    c["data"]["exclude"] = ["nope.png"]
    with pytest.raises(DataError, match="do not exist"):
        read_dataset(c)


def test_group_regex_keeps_patients_together(tmp_path):
    synth.folder(tmp_path, 40)
    c = cfg_for(tmp_path, format="folder", group_regex=r"(p\d+)_")
    s = read_dataset(c)
    groups = merge_groups(s, [])
    split = make_split(c, s, groups)
    where = {}
    for a, k in zip(s, split):
        assert where.setdefault(a.group, k) == k
    assert 0.55 < split.count("train") / len(s) < 0.85
    write_splits(c, s, split, groups)
    assert sum(len(v) for v in read_splits(c, s).values()) == len(s)


def test_edited_splits_file_with_leakage_is_refused(tmp_path):
    synth.folder(tmp_path, 20)
    c = cfg_for(tmp_path, format="folder")
    s = read_dataset(c)
    write_splits(c, s, ["train", "test"] * 20, [i // 2 for i in range(40)])
    with pytest.raises(DataError, match="leakage"):
        read_splits(c, s)


def test_single_group_cannot_be_split(tmp_path):
    synth.folder(tmp_path, 10)
    c = cfg_for(tmp_path, format="folder")
    s = read_dataset(c)
    with pytest.raises(DataError, match="without leakage"):
        make_split(c, s, [0] * len(s))


def test_near_duplicates_survive_recompression(tmp_path):
    rng = np.random.default_rng(0)
    big = [Image.fromarray(rng.integers(0, 255, (12, 16, 3), np.uint8)).resize((320, 240), Image.Resampling.BICUBIC)
           for _ in range(6)]
    big[0].resize((200, 150)).save(tmp_path / "copy.jpg", quality=60)
    h = np.stack([dhash(i) for i in big + [load_image(tmp_path / "copy.jpg")]])
    assert [(i, j) for i, j, _ in near_duplicates(h, 10)] == [(0, 6)]


def test_average_precision_by_hand():
    gt = [np.array([[0, 0, 10, 10], [20, 20, 30, 30]])]
    pred = [(np.array([[0, 0, 10, 10], [50, 50, 60, 60], [20, 20, 30, 30]]), np.array([0.9, 0.8, 0.7]))]
    # recall 0.5 at precision 1, then recall 1.0 at precision 2/3: 51 points at 1, 50 points at 2/3
    assert M.average_precision(pred, gt, 0.5) == pytest.approx((51 + 50 * 2 / 3) / 101)


def test_second_box_on_same_object_is_a_false_positive():
    b = np.array([[0, 0, 10, 10], [0, 0, 10, 10]])
    assert M.match_image(b, np.array([0.5, 0.9]), b[:1], 0.5).tolist() == [False, True]


def test_threshold_rules():
    y, s = np.array([0, 0, 0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.8, 0.7, 0.9])
    assert M.choose_threshold(y, s) == 0.7
    assert M.choose_threshold(y, s, "max_fpr", 0.0) == 0.9
    assert M.choose_threshold(y, s, "min_recall", 1.0) == 0.7


def test_dice_from_confusion():
    c = M.confusion_pixels(np.array([1, 1, 0, 0]), np.array([1, 0, 0, 0]), 2)
    dice, iou = M.dice_iou(c)
    assert dice[1] == pytest.approx(2 / 3) and iou[1] == pytest.approx(0.5)


def test_bootstrap_interval_contains_mean():
    v = np.random.default_rng(0).normal(5, 1, 200)
    lo, hi = M.group_bootstrap(lambda i: v[i].mean(), np.arange(200) // 2, 300)
    assert lo < v.mean() < hi and hi - lo < 0.5


def test_truncated_image_is_reported_not_a_crash(tmp_path, capsys):
    from cvproj.cli import main
    (tmp_path / "images").mkdir(), (tmp_path / "labels").mkdir()
    rng = np.random.default_rng(0)
    for i in range(6):
        Image.fromarray(rng.integers(0, 255, (60, 80, 3), np.uint8)).save(tmp_path / f"images/{i}.jpg")
        (tmp_path / f"labels/{i}.txt").write_text("0 0.5 0.5 0.2 0.4\n")
    f = tmp_path / "images/3.jpg"
    f.write_bytes(f.read_bytes()[:-400])
    c = tmp_path / "config.yaml"
    c.write_text("task: detection\ndata: {format: yolo, root: ., images: images, annotations: labels, classes: [a]}\n")
    assert main(["check", "--config", str(c)]) == 1
    assert "3.jpg" in capsys.readouterr().out
    assert main(["split", "--config", str(c)]) == 2
    assert "3.jpg" in capsys.readouterr().err


def test_distance_zero_means_identical_files_not_identical_hashes(tmp_path):
    from cvproj.split import find_duplicates
    root = tmp_path / "a"
    root.mkdir()
    ramp = np.tile(np.arange(0, 160, 2, np.uint8), (60, 1))
    marked = ramp.copy()
    marked[30, 40] += 1                                   # different image, same difference hash
    for name, a in (("1", ramp), ("2", marked), ("3", ramp)):
        Image.fromarray(a).save(root / f"{name}.png")
    c = cfg_for(tmp_path, format="folder")
    s = read_dataset(c)
    assert [(s[i].id, s[j].id) for i, j, _ in find_duplicates(c, s, 0)] == [("a/1.png", "a/3.png")]
    assert len(find_duplicates(c, s, 5)) == 3


def test_prediction_takes_the_next_object_when_its_best_match_is_used():
    gt = np.array([[0, 0, 10, 10], [2, 0, 12, 10]])
    pred = np.array([[0, 0, 10, 10], [0.5, 0, 10.5, 10]])       # both overlap the first object most
    assert M.match_image(pred, np.array([0.9, 0.8]), gt, 0.5).tolist() == [True, True]


def test_yolo_boxes_use_the_rotated_size(tmp_path):
    (tmp_path / "images").mkdir(), (tmp_path / "labels").mkdir()
    im = Image.new("RGB", (200, 100))
    ex = im.getexif()
    ex[0x0112] = 6
    im.save(tmp_path / "images/a.jpg", exif=ex)
    (tmp_path / "labels/a.txt").write_text("0 0.5 0.5 1 1\n")
    c = cfg_for(tmp_path, task="detection", format="yolo", images="images", annotations="labels", classes=["a"])
    assert read_dataset(c)[0].boxes.tolist() == [[0, 0, 100, 200]]


def test_preview_draws_the_box_where_the_object_is(tmp_path):
    from cvproj.preview import draw_labels
    synth.coco(tmp_path, 4)
    c = cfg_for(tmp_path, task="detection", format="coco", images="images", annotations="ann.json")
    s = next(s for s in read_dataset(c) if len(s.boxes))
    s.polygons = []
    tile = np.asarray(draw_labels(c, s, side=96))
    x1, y1 = s.boxes[0, :2].round().astype(int)
    color = tuple(int(v) for v in tile[33 + y1, 3 + x1])
    from cvproj.tasks.common import COLORS
    assert color == COLORS[s.box_labels[0]]
