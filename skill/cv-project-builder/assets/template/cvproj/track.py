"""Multi-object tracker: constant-velocity Kalman filter and two-stage matching (the ByteTrack idea)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .metrics import iou_matrix


class _Track:
    """State: centre x, centre y, width, height and their velocities. Noise scales with object size."""

    def __init__(self, box, score, label, tid):
        self.id, self.score, self.label = tid, score, label
        self.x = np.r_[_to_cwh(box), np.zeros(4)]
        s = self._scale()
        self.P = np.diag(np.r_[(0.1 * s) ** 2, (0.25 * s) ** 2])
        self.hits, self.age, self.votes = 1, 0, {label: score}

    def _scale(self):
        w, h = max(self.x[2], 1.0), max(self.x[3], 1.0)
        return np.array([w, h, w, h])

    def predict(self):
        F = np.eye(8)
        F[:4, 4:] = np.eye(4)
        s = self._scale()
        self.x = F @ self.x
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)
        self.P = F @ self.P @ F.T + np.diag(np.r_[(0.03 * s) ** 2, (0.015 * s) ** 2])
        self.age += 1

    def update(self, box, score, label):
        R = np.diag((0.05 * self._scale()) ** 2)
        K = self.P[:, :4] @ np.linalg.inv(self.P[:4, :4] + R)
        self.x = self.x + K @ (_to_cwh(box) - self.x[:4])
        self.P = self.P - K @ self.P[:4]
        self.hits, self.age, self.score = self.hits + 1, 0, score
        self.votes[label] = self.votes.get(label, 0) + score
        self.label = max(self.votes, key=self.votes.get)       # class by vote, so it does not flicker

    @property
    def box(self):
        cx, cy, w, h = self.x[:4]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def _to_cwh(b):
    b = np.asarray(b, float)
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]])


class Tracker:
    def __init__(self, high=0.5, low=0.1, iou=0.2, max_age=30, min_hits=3, min_box_area=0, **_):
        self.high, self.low, self.iou = high, low, iou
        self.max_age, self.min_hits, self.min_box_area = max_age, min_hits, min_box_area
        self.tracks: list[_Track] = []
        self.next_id = 1

    def _match(self, tracks, boxes, thr):
        if not tracks or not len(boxes):
            return [], list(range(len(tracks))), list(range(len(boxes)))
        iou = iou_matrix([t.box for t in tracks], boxes)
        pairs = [(a, b) for a, b in zip(*linear_sum_assignment(np.where(iou >= thr, -iou, 1e6))) if iou[a, b] >= thr]
        ma, mb = {a for a, _ in pairs}, {b for _, b in pairs}
        return pairs, [a for a in range(len(tracks)) if a not in ma], [b for b in range(len(boxes)) if b not in mb]

    def update(self, boxes, scores, labels) -> list[tuple]:
        """Feed the detections of one frame; returns (id, box, score, label) of confirmed, visible tracks."""
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        scores, labels = np.asarray(scores, float), np.asarray(labels, int)
        keep = (boxes[:, 2:] - boxes[:, :2]).prod(1) >= self.min_box_area
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        for t in self.tracks:
            t.predict()
        hi, lo = np.flatnonzero(scores >= self.high), np.flatnonzero((scores >= self.low) & (scores < self.high))
        pairs, rest, new = self._match(self.tracks, boxes[hi], self.iou)
        for a, b in pairs:
            self.tracks[a].update(boxes[hi[b]], scores[hi[b]], int(labels[hi[b]]))
        # Weak detections may only continue a track seen in the last frame; they never start one.
        recent = [self.tracks[a] for a in rest if self.tracks[a].age == 1]
        pairs, _, _ = self._match(recent, boxes[lo], max(self.iou, 0.4))
        for a, b in pairs:
            recent[a].update(boxes[lo[b]], scores[lo[b]], int(labels[lo[b]]))
        for b in new:
            self.tracks.append(_Track(boxes[hi[b]], scores[hi[b]], int(labels[hi[b]]), None))
        # An unconfirmed track that misses a frame is noise; a confirmed one may be hidden for max_age frames.
        self.tracks = [t for t in self.tracks if t.age <= (self.max_age if t.hits >= self.min_hits else 0)]
        out = []
        for t in self.tracks:
            if t.age == 0 and t.hits >= self.min_hits:
                if t.id is None:
                    t.id, self.next_id = self.next_id, self.next_id + 1
                out.append((t.id, t.box, t.score, t.label))
        return out


class LineCounter:
    """Counts each track at most once per direction when its centre crosses the segment a-b."""

    def __init__(self, a, b, margin: float = 2.0):
        self.a, self.b, self.margin = np.asarray(a, float), np.asarray(b, float), margin
        self.side, self.done = {}, set()
        self.forward = self.backward = 0
        self.by_class: dict[int, int] = {}

    def update(self, tracks) -> None:
        d = self.b - self.a
        length = np.linalg.norm(d)
        for tid, box, _, label in tracks:
            p = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]) - self.a
            dist = (d[0] * p[1] - d[1] * p[0]) / length
            if abs(dist) < self.margin or not 0 <= p @ d / length ** 2 <= 1:
                continue                              # too close to call, or beyond the ends of the line
            side = 1 if dist > 0 else -1
            old = self.side.get(tid)
            self.side[tid] = side
            if old is not None and old != side and (tid, side) not in self.done:
                self.done.add((tid, side))
                if side > 0:
                    self.forward += 1
                else:
                    self.backward += 1
                self.by_class[label] = self.by_class.get(label, 0) + 1

    def as_dict(self, classes):
        return {"forward": self.forward, "backward": self.backward,
                "by_class": {classes[c]: n for c, n in self.by_class.items()}}
