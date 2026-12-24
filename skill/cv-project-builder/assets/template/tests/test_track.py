import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from cvproj.config import make_config
from cvproj.metrics import tracking_metrics
from cvproj.track import LineCounter, Tracker
from cvproj.video import one_box_per_object, score_tracks, track_video


def box(x, y, r=10):
    return [x - r, y - r, x + r, y + r]


def run(tracker, frames):
    return [tracker.update([b for b, *_ in f], [s for _, s, *_ in f], [0] * len(f)) for f in frames]


def test_id_survives_a_short_occlusion():
    frames = [[(box(20 + 4 * t, 50), 0.9)] if not 10 <= t < 18 else [] for t in range(40)]
    assert {i for o in run(Tracker(), frames) for i, *_ in o} == {1}


def test_crossing_objects_keep_their_ids():
    frames = [[(box(20 + 5 * t, 40 + t), 0.9), (box(220 - 5 * t, 80 - t), 0.9)] for t in range(40)]
    out = run(Tracker(), frames)
    x = {i: b[0] for i, b, *_ in out[3]}
    y = {i: b[0] for i, b, *_ in out[-1]}
    left = min(x, key=x.get)
    assert len(x) == 2 and y[left] == max(y.values())


def test_one_frame_noise_gets_no_track():
    assert not any(run(Tracker(), [[], [(box(50, 50), 0.9)], [], []]))


def test_weak_detection_continues_but_never_starts_a_track():
    assert not any(run(Tracker(), [[(box(50, 50), 0.3)]] * 10))
    out = run(Tracker(), [[(box(50 + t, 50), 0.9 if t < 5 else 0.3)] for t in range(12)])
    assert len(out[-1]) == 1


def test_line_counter_ignores_jitter_and_counts_direction():
    c = LineCounter((50, 0), (50, 100))
    for x in (40, 47, 52, 49, 53, 47, 60, 70):
        c.update([(1, box(x, 50), 0.9, 0)])
    c.update([(2, box(80, 50), 0.9, 0)]), c.update([(2, box(20, 50), 0.9, 0)])
    assert c.forward + c.backward <= 3 and {c.forward, c.backward} >= {1}
    d = LineCounter((50, 0), (50, 100))
    for x in (40, 60):
        d.update([(1, box(x, 150), 0.9, 0)])       # passes beyond the end of the segment
    assert d.forward + d.backward == 0


def test_metrics_of_perfect_and_swapped_tracks():
    b = np.array([box(20, 20), box(80, 80)])
    truth = {t: ([1, 2], b) for t in range(10)}
    assert tracking_metrics(truth, truth)["mota"] == 1 and tracking_metrics(truth, truth)["idf1"] == 1
    swapped = {t: ([1, 2] if t < 5 else [2, 1], b) for t in range(10)}
    m = tracking_metrics(truth, swapped)
    assert m["id_switches"] == 2 and m["mota"] == pytest.approx(0.9) and m["idf1"] == pytest.approx(0.5)


def test_same_object_with_two_classes_is_one():
    b, s, c = one_box_per_object(np.array([box(50, 50), box(51, 50)]), np.array([0.6, 0.8]), np.array([0, 1]))
    assert len(b) == 1 and c[0] == 1


def test_video_pipeline_counts_and_scores(tmp_path):
    video = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 20, (160, 96))
    rows = ["frame,id,x,y,w,h,class"]
    for t in range(40):
        f = np.zeros((96, 160, 3), np.uint8)
        x = 10 + 3 * t
        cv2.rectangle(f, (x, 40), (x + 20, 60), (255, 255, 255), -1)
        rows.append(f"{t + 1},7,{x},40,20,20,part")
        w.write(f)
    w.release()
    (tmp_path / "gt.csv").write_text("\n".join(rows))
    cfg = make_config({"task": "tracking", "data": {"format": "coco", "classes": ["part"]},
                       "track": {"lines": [[[80, 0], [80, 96]]]}}, tmp_path)

    def detect(frame):
        ys, xs = np.nonzero(frame[..., 0] > 128)
        return np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], float), np.array([0.9]), np.array([0])

    out = track_video(cfg, video, tmp_path / "out", detect=detect)
    assert out["frames"] == 40 and out["tracks"] == 1
    m = score_tracks(cfg, tmp_path / "gt.csv", tmp_path / "out/tracks.csv", ["part"])
    assert m["true_line_counts"] == m["predicted_line_counts"] and m["mota"] > 0.9
    assert sum(m["true_line_counts"][0][k] for k in ("forward", "backward")) == 1
    assert (tmp_path / "out/annotated.mp4").stat().st_size > 1000
