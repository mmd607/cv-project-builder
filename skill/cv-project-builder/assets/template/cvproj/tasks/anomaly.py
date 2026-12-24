"""Defect detection from good images only: distance to a memory of ResNet18 patch features (as in PatchCore)."""
from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch import nn
from torchvision import models

from ..config import run_dir
from ..data import load_image, load_mask
from ..metrics import group_bootstrap
from . import common as C

DEFAULT_SIZE, BANK, NEIGHBOURS = 256, 20000, 3


class _Features(nn.Module):
    """Concatenated layer2 and layer3 activations, averaged over 3x3 patches, on the layer2 grid."""

    def __init__(self, pretrained, allow_download=False):
        super().__init__()
        w = C.check_weights(models.ResNet18_Weights.DEFAULT, allow_download) if pretrained else None
        r = models.resnet18(weights=w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)
        self.layer2, self.layer3 = r.layer2, r.layer3

    def forward(self, x):
        a = self.layer2(self.stem(x))
        b = self.layer3(a)
        pool = lambda t: nn.functional.avg_pool2d(t, 3, 1, 1, count_include_pad=False)
        b = nn.functional.interpolate(pool(b), a.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([pool(a), b], 1)                     # N x 384 x H x W


class Predictor:
    def __init__(self, checkpoint=None, state=None, meta=None):
        if checkpoint is not None:
            state, meta = C.load_checkpoint(checkpoint)
        self.meta, self.dev = meta, C.device()
        self.net = _Features(False).to(self.dev).eval()
        self.net.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("net.")})
        self.bank = state["bank"].to(self.dev)

    @torch.inference_mode()
    def map(self, image) -> np.ndarray:
        """Anomaly map in the original image size (float; larger = less like the good images)."""
        side = self.meta["image_size"]
        im, _ = C.shrink(image, side)
        x, (ox, oy) = C.letterbox(im, side)
        f = self.net(C.normalize(C.to_tensor(x))[None].to(self.dev))[0]
        h, w = f.shape[1:]
        d = torch.cdist(f.flatten(1).T, self.bank).topk(NEIGHBOURS, largest=False).values.mean(1).view(1, 1, h, w)
        d = nn.functional.interpolate(d, (side, side), mode="bilinear", align_corners=False)
        d = d[..., oy:oy + im.height, ox:ox + im.width]
        return nn.functional.interpolate(d, (image.height, image.width), mode="bilinear",
                                         align_corners=False)[0, 0].cpu().numpy()

    def predict(self, image) -> dict:
        m = self.map(image)
        s = float(m.max())
        return {"label": "defect" if s > self.meta["threshold"] else "good", "score": s,
                "threshold": self.meta["threshold"], "map": m}

    def draw(self, image, result):
        t = self.meta["threshold"]
        heat = np.clip((result["map"] - 0.6 * t) / (0.8 * t), 0, 1)[..., None]
        a = np.asarray(image, np.float32) * (1 - 0.6 * heat) + np.array([255, 40, 0]) * 0.6 * heat
        return Image.fromarray(a.astype(np.uint8))


def train(cfg, splits) -> dict:
    """No gradient steps: collect patch features of the good images, then set the threshold on held-out ones."""
    C.seed_everything(cfg["seed"])
    rule, target = cfg["eval"]["threshold_rule"], cfg["eval"]["threshold_target"]
    if rule != "max_fpr":
        raise ValueError("anomaly needs eval.threshold_rule: max_fpr and a threshold_target such as 0.02, "
                         "because no defect is available when the threshold is set")
    size = cfg["model"]["image_size"] or DEFAULT_SIZE
    net = _Features(cfg["model"]["pretrained"], cfg["model"]["allow_download"]).to(C.device()).eval()
    per_image, feats = max(1, 4 * BANK // len(splits["train"])), []
    with torch.inference_mode():
        for s in splits["train"]:
            x = C.letterbox(C.cached_image(cfg, s, size)[0], size)[0]
            f = net(C.normalize(C.to_tensor(x))[None].to(C.device()))[0].flatten(1).T.cpu()
            feats.append(f[torch.randperm(len(f))[:per_image]])
    bank = torch.cat(feats)
    bank = bank[torch.randperm(len(bank))[:BANK]]
    state = {f"net.{k}": v for k, v in net.state_dict().items()} | {"bank": bank}
    meta = dict(task="anomaly", model="resnet18-patches", image_size=size, classes=["good", "defect"], threshold=0.0)
    p = Predictor(state=state, meta=meta)
    scores = np.array([p.map(load_image(s.path)).max() for s in splits["val"]])
    meta["threshold"] = float(np.quantile(scores, 1 - target, method="higher"))
    C.save_checkpoint(C.checkpoint_path(cfg), state, **meta)
    return {"trained": True, "memory_patches": len(bank), "good_training_images": len(splits["train"]),
            "threshold": meta["threshold"], "threshold_from_good_images": len(scores),
            "pretrained_features": cfg["model"]["pretrained"]}


def evaluate(cfg, splits) -> dict:
    pred, test = Predictor(C.checkpoint_path(cfg)), splits["test"]
    thr, scores, pix_s, pix_y, by_kind = pred.meta["threshold"], [], [], [], defaultdict(list)
    rng = np.random.default_rng(cfg["seed"])
    for s in test:
        im = load_image(s.path)
        m = pred.map(im)
        scores.append(float(m.max()))
        by_kind[s.kind].append(scores[-1] > thr)
        if s.mask_path or s.label == 0:                      # a random sample of pixels keeps memory small
            y = load_mask(s, im.size, 1) if s.mask_path else np.zeros(m.shape, np.uint8)
            k = rng.integers(0, m.size, min(m.size, 20000))
            pix_s.append(m.ravel()[k]), pix_y.append(y.ravel()[k])
    y, sc, groups = np.array([s.label for s in test]), np.array(scores), [s.group for s in test]
    with open(run_dir(cfg) / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["image", "type", "score", "flagged"],
                                 *([s.id, s.kind, round(v, 5), int(v > thr)] for s, v in zip(test, scores))])
    out = {"test_images": len(test), "test_good": int((y == 0).sum()), "test_defects": int(y.sum()),
           "threshold": thr, "target_false_alarm_rate": cfg["eval"]["threshold_target"],
           "false_alarm_rate": float(np.mean(by_kind["good"])),
           "recall_per_defect_type": {k: float(np.mean(v)) for k, v in by_kind.items() if k != "good"}}
    if y.any():
        out["image_auroc"] = float(roc_auc_score(y, sc))
        out["image_auroc_ci95"] = group_bootstrap(
            lambda i: roc_auc_score(y[i], sc[i]) if len(set(y[i])) == 2 else np.nan, groups, cfg["eval"]["bootstrap"], cfg["seed"])
        out["recall"] = float((sc[y == 1] > thr).mean())
        if any(p.any() for p in pix_y):
            out["pixel_auroc"] = float(roc_auc_score(np.concatenate(pix_y), np.concatenate(pix_s)))
    return out
