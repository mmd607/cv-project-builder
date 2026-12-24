"""Object detection with Faster R-CNN (MobileNetV3-FPN by default, ResNet50-FPN v2 for more accuracy)."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from torchvision.models import detection as D
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from ..data import load_image
from ..metrics import average_precision, detection_counts, group_bootstrap
from . import common as C

MODELS = {
    "fasterrcnn_mobilenet": (D.fasterrcnn_mobilenet_v3_large_fpn, D.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT),
    "fasterrcnn_resnet50": (D.fasterrcnn_resnet50_fpn_v2, D.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT),
}
DEFAULT_MODEL, DEFAULT_SIZE = "fasterrcnn_mobilenet", 640


def build(name, n_classes, size, pretrained, allow_download=False, keep_head=False):
    """`n_classes` counts foreground classes. keep_head=True keeps the 91-output COCO head."""
    if name not in MODELS:
        raise ValueError(f"unknown detection model '{name}'; use one of {sorted(MODELS)}")
    fn, weights = MODELS[name]
    kw = dict(min_size=size, max_size=size)      # images arrive with their longest side == size
    if pretrained:
        m = fn(weights=C.check_weights(weights, allow_download), trainable_backbone_layers=6
               if "mobilenet" in name else 5, **kw)
    else:
        m = fn(weights=None, weights_backbone=None, num_classes=91, **kw)
    if not keep_head:
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, n_classes + 1)
    return m


def load_state(model, state):
    """Pretrained models use frozen batch-norm, which has no step counter; everything else must match."""
    missing, extra = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if not k.endswith("num_batches_tracked")] + list(extra)
    if bad:
        raise RuntimeError(f"checkpoint does not fit the model: {bad[:5]}")


class _Boxes(Dataset):
    def __init__(self, cfg, samples, size):
        self.cfg, self.samples, self.size = cfg, samples, size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s, t = self.samples[i], self.cfg["train"]
        im, scale = C.cached_image(self.cfg, s, self.size)
        x, b = C.to_tensor(im), torch.from_numpy(s.boxes * scale).float().reshape(-1, 4).clone()
        h, w = x.shape[1:]
        if t["hflip"] and torch.rand(()) < 0.5:
            x, b = x.flip(2), torch.stack([w - b[:, 2], b[:, 1], w - b[:, 0], b[:, 3]], 1)
        if t["vflip"] and torch.rand(()) < 0.5:
            x, b = x.flip(1), torch.stack([b[:, 0], h - b[:, 3], b[:, 2], h - b[:, 1]], 1)
        b[:, 0::2], b[:, 1::2] = b[:, 0::2].clamp(0, w), b[:, 1::2].clamp(0, h)
        ok = ((b[:, 2:] - b[:, :2]) > 1).all(1)
        return C.jitter(x, t["color_jitter"]), {"boxes": b[ok], "labels": torch.from_numpy(s.box_labels)[ok] + 1}


def _collate(batch):
    return list(zip(*batch))


def _mean_ap(preds, gts, n_classes, thresholds) -> np.ndarray:
    """AP array of shape (classes, thresholds); NaN where a class has no ground truth."""
    return np.array([[average_precision([(b[c == k], s[c == k]) for b, s, c in preds],
                                        [gb[gc == k] for gb, gc in gts], t) for t in thresholds]
                     for k in range(n_classes)])


def _truth(samples):
    return [(s.boxes, s.box_labels) for s in samples]


def train(cfg, splits) -> dict:
    C.seed_everything(cfg["seed"])
    dev, t, m = C.device(), cfg["train"], cfg["model"]
    name, size, path = m["name"] or DEFAULT_MODEL, m["image_size"] or DEFAULT_SIZE, C.checkpoint_path(cfg)
    if m["coco_classes"] and not splits:         # tracking everyday objects needs no training
        names = MODELS[name][1].meta["categories"]
        unknown = [c for c in m["coco_classes"] if c not in names]
        if unknown:
            raise ValueError(f"not COCO classes: {unknown}; choose from {[n for n in names if n != 'N/A'][1:]}")
        model = build(name, 0, size, True, m["allow_download"], keep_head=True)
        C.save_checkpoint(path, model.state_dict(), task="detection", model=name, image_size=size,
                          classes=m["coco_classes"], label_ids=[names.index(c) for c in m["coco_classes"]],
                          threshold=cfg["eval"]["score_threshold"] or 0.5)
        return {"trained": False, "note": "COCO weights used as they are; no training was done"}
    classes = cfg["data"]["classes"]
    model = build(name, len(classes), size, m["pretrained"], m["allow_download"]).to(dev)
    loader = DataLoader(_Boxes(cfg, splits["train"], size), t["batch_size"], shuffle=True, collate_fn=_collate,
                        num_workers=t["workers"], persistent_workers=t["workers"] > 0,
                        drop_last=len(splits["train"]) > t["batch_size"])

    def loss(batch):
        x, y = batch
        return sum(model([i.to(dev) for i in x], [{k: v.to(dev) for k, v in a.items()} for a in y]).values())

    def val_predictions():
        out = []
        for s in splits["val"]:
            im, scale = C.cached_image(cfg, s, size)
            r = model([C.to_tensor(im).to(dev)])[0]
            out.append((r["boxes"].cpu().numpy() / scale, r["scores"].cpu().numpy(), r["labels"].cpu().numpy() - 1))
        return out

    def save():
        C.save_checkpoint(path, model.state_dict(), task="detection", model=name, image_size=size, classes=classes,
                          label_ids=list(range(1, len(classes) + 1)), threshold=0.5)

    def validate():
        ap = _mean_ap(val_predictions(), _truth(splits["val"]), len(classes), [0.5])
        return 0.0 if np.isnan(ap).all() else np.nanmean(ap)

    info = C.fit(cfg, model, loader, loss, validate, save)
    load_state(model, C.load_checkpoint(path)[0])
    model.eval()
    thr = cfg["eval"]["score_threshold"]
    if thr is None:
        with torch.inference_mode():
            preds = val_predictions()
        grid = np.arange(0.05, 0.96, 0.05)
        thr = float(grid[np.argmax([detection_counts(preds, _truth(splits["val"]), g)["f1"] for g in grid])])
    C.update_meta(path, threshold=thr)
    info["selected_by"] = "validation AP50"
    return info


class Predictor:
    def __init__(self, checkpoint):
        state, self.meta = C.load_checkpoint(checkpoint)
        self.dev, self.classes = C.device(), self.meta["classes"]
        n_out = state["roi_heads.box_predictor.cls_score.weight"].shape[0]
        self.model = build(self.meta["model"], n_out - 1, self.meta["image_size"], False)
        load_state(self.model, state)
        self.model.to(self.dev).eval()

    @torch.inference_mode()
    def raw(self, image: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """All boxes above 0.05 in original pixels: (boxes, scores, class indices)."""
        im, scale = C.shrink(image, self.meta["image_size"])
        with torch.autocast(self.dev.type, dtype=torch.float16, enabled=self.dev.type == "cuda"):
            r = self.model([C.to_tensor(im).to(self.dev)])[0]
        ids = r["labels"].cpu().numpy()
        keep = np.isin(ids, self.meta["label_ids"])
        labels = np.array([self.meta["label_ids"].index(i) for i in ids[keep]], int)
        return r["boxes"].float().cpu().numpy()[keep] / scale, r["scores"].float().cpu().numpy()[keep], labels

    def predict(self, image) -> dict:
        b, s, c = self.raw(image)
        k = s >= self.meta["threshold"]
        return {"objects": [{"label": self.classes[j], "score": float(v), "box": [round(float(q), 1) for q in x]}
                            for x, v, j in zip(b[k], s[k], c[k])]}

    def draw(self, image, result):
        im = image.copy()
        d, width = ImageDraw.Draw(im), max(2, max(im.size) // 300)
        for o in result["objects"]:
            color = C.COLORS[self.classes.index(o["label"]) % len(C.COLORS)]
            d.rectangle(o["box"], outline=color, width=width)
            d.text((o["box"][0], max(0, o["box"][1] - 8 * width)), f"{o['label']} {o['score']:.2f}", fill=color,
                   font_size=7 * width, stroke_width=1, stroke_fill=(0, 0, 0))
        return im


def evaluate(cfg, splits) -> dict:
    pred, test, classes = Predictor(C.checkpoint_path(cfg)), splits["test"], cfg["data"]["classes"]
    preds, gts = [pred.raw(load_image(s.path)) for s in test], _truth(test)
    grid = np.arange(0.5, 0.96, 0.05)
    ap, groups = _mean_ap(preds, gts, len(classes), grid), [s.group for s in test]
    ci = group_bootstrap(lambda i: np.nanmean(_mean_ap([preds[j] for j in i], [gts[j] for j in i], len(classes), [0.5])),
                         groups, min(200, cfg["eval"]["bootstrap"]), cfg["seed"])
    thr = pred.meta["threshold"]
    return {"test_images": len(test), "test_groups": len(set(groups)), "test_boxes": int(sum(len(b) for b, _ in gts)),
            "ap50": float(np.nanmean(ap[:, 0])), "ap50_ci95": ci, "ap50_95": float(np.nanmean(ap)),
            "ap50_per_class": {c: float(v) for c, v in zip(classes, ap[:, 0])},
            "score_threshold": thr, "at_threshold_iou50": detection_counts(preds, gts, thr)}
