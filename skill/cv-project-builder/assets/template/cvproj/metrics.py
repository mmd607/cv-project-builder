"""Metrics written out so they can be read and tested; no pycocotools or motmetrics needed."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: np.clip(x[:, 2:] - x[:, :2], 0, None).prod(1)
    union = area(a)[:, None] + area(b)[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def match_image(pred_boxes, pred_scores, gt_boxes, iou_thr: float) -> np.ndarray:
    """Greedy COCO-style matching in score order. Returns True for each prediction that is correct."""
    hit = np.zeros(len(pred_boxes), bool)
    if not len(pred_boxes) or not len(gt_boxes):
        return hit
    iou = iou_matrix(pred_boxes, gt_boxes)
    free = np.ones(len(gt_boxes), bool)
    for i in np.argsort(-np.asarray(pred_scores), kind="stable"):
        j = int(np.argmax(np.where(free, iou[i], -1)))
        if free[j] and iou[i, j] >= iou_thr:
            hit[i], free[j] = True, False
    return hit


def average_precision(preds: list, gts: list, iou_thr: float) -> float:
    """COCO 101-point AP of one class. preds: per image (boxes, scores); gts: per image boxes."""
    n_gt = sum(len(g) for g in gts)
    if n_gt == 0:
        return float("nan")
    scores = np.concatenate([np.asarray(s, float) for _, s in preds]) if preds else np.zeros(0)
    hits = np.concatenate([match_image(b, s, g, iou_thr) for (b, s), g in zip(preds, gts)]) if preds else scores
    if not len(scores):
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(hits[order])
    recall = tp / n_gt
    precision = tp / np.arange(1, len(tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx]))


def detection_counts(preds, gts, score_thr: float, iou_thr: float = 0.5) -> dict:
    """Precision/recall over all classes at one score threshold.
    preds: per image (boxes, scores, labels); gts: per image (boxes, labels)."""
    tp = fp = fn = false_images = empty_images = 0
    for (b, s, c), (gb, gc) in zip(preds, gts):
        keep = s >= score_thr
        b, s, c = b[keep], s[keep], c[keep]
        t = sum(int(match_image(b[c == k], s[c == k], gb[gc == k], iou_thr).sum()) for k in np.unique(c))
        tp, fp, fn = tp + t, fp + len(b) - t, fn + len(gb) - t
        if not len(gb):
            empty_images += 1
            false_images += bool(len(b))
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-12),
            "false_alarm_rate_on_empty_images": false_images / empty_images if empty_images else None}


def choose_threshold(y: np.ndarray, score: np.ndarray, rule: str = "f1", target: float | None = None) -> float:
    """Threshold for `score >= t`, chosen on validation data only."""
    y, score = np.asarray(y).astype(bool), np.asarray(score, float)
    cand = np.unique(score)
    if rule == "max_fpr":
        ok = [t for t in cand if np.mean(score[~y] >= t) <= target]
        return float(min(ok)) if ok else float(np.nextafter(cand[-1], np.inf))
    if rule == "min_recall":
        ok = [t for t in cand if np.mean(score[y] >= t) >= target]
        return float(max(ok))
    f1 = [2 * np.sum(y & (score >= t)) / max(np.sum(y) + np.sum(score >= t), 1) for t in cand]
    return float(cand[int(np.argmax(f1))])


def group_bootstrap(fn, groups, n: int = 1000, seed: int = 0) -> list | None:
    """95% interval of fn(indices), resampling whole groups because images of one group are not independent."""
    groups = np.asarray(groups)
    names = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in names}
    rng, values = np.random.default_rng(seed), []
    for _ in range(n):
        idx = np.concatenate([index[g] for g in rng.choice(names, len(names))])
        try:
            v = fn(idx)
        except ValueError:            # e.g. AUROC of a resample that has a single class
            continue
        if np.isfinite(v):
            values.append(v)
    return [float(q) for q in np.percentile(values, [2.5, 97.5])] if len(values) > n // 2 else None


def confusion_pixels(pred: np.ndarray, true: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(true.ravel().astype(int) * n + pred.ravel().astype(int), minlength=n * n).reshape(n, n)


def dice_iou(conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tp = np.diag(conf).astype(float)
    t, p = conf.sum(1), conf.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 2 * tp / (t + p), tp / (t + p - tp)


def tracking_metrics(truth: dict, pred: dict, iou_thr: float = 0.5) -> dict:
    """MOTA and IDF1. truth/pred: frame -> (ids, boxes)."""
    fp = fn = switches = n_gt = n_pred = 0
    last, overlap, t_ids, p_ids = {}, {}, set(), set()
    for f in sorted(set(truth) | set(pred)):
        ti, tb = truth.get(f, ([], np.zeros((0, 4))))
        pi, pb = pred.get(f, ([], np.zeros((0, 4))))
        ti, pi = list(ti), list(pi)
        n_gt, n_pred = n_gt + len(ti), n_pred + len(pi)
        t_ids.update(ti), p_ids.update(pi)
        iou = iou_matrix(tb, pb)
        for a, b in zip(*np.nonzero(iou >= iou_thr)):
            overlap[(ti[a], pi[b])] = overlap.get((ti[a], pi[b]), 0) + 1
        pairs, used_t, used_p = [], set(), set()
        for a, t in enumerate(ti):                 # keep last frame's match while it is still valid
            if last.get(t) in pi:
                b = pi.index(last[t])
                if iou[a, b] >= iou_thr and b not in used_p:
                    pairs.append((a, b)), used_t.add(a), used_p.add(b)
        ra = [a for a in range(len(ti)) if a not in used_t]
        rb = [b for b in range(len(pi)) if b not in used_p]
        if ra and rb:
            sub = iou[np.ix_(ra, rb)]
            for x, y in zip(*linear_sum_assignment(np.where(sub >= iou_thr, -sub, 1e6))):
                if sub[x, y] >= iou_thr:
                    pairs.append((ra[x], rb[y]))
        for a, b in pairs:
            if ti[a] in last and last[ti[a]] != pi[b]:
                switches += 1
            last[ti[a]] = pi[b]
        fn, fp = fn + len(ti) - len(pairs), fp + len(pi) - len(pairs)
    t_list, p_list = sorted(t_ids), sorted(p_ids)
    m = np.zeros((len(t_list), len(p_list)))
    for (t, p), c in overlap.items():
        m[t_list.index(t), p_list.index(p)] = c
    idtp = m[linear_sum_assignment(-m)].sum() if m.size else 0
    return {"mota": 1 - (fp + fn + switches) / max(n_gt, 1), "idf1": 2 * idtp / max(n_gt + n_pred, 1),
            "id_switches": switches, "false_positives": fp, "misses": fn,
            "true_objects": len(t_list), "predicted_tracks": len(p_list)}
