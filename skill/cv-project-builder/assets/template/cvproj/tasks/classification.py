"""Image classification with a fine-tuned ResNet18 or MobileNetV3."""
from __future__ import annotations

import csv
import math

import numpy as np
import torch
from PIL import ImageDraw
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from ..config import run_dir
from ..metrics import choose_threshold, group_bootstrap
from . import common as C

DEFAULT_MODEL, DEFAULT_SIZE = "resnet18", 224


def build(name: str, n_classes: int, pretrained: bool, allow_download: bool = False) -> nn.Module:
    if name == "resnet18":
        w = C.check_weights(models.ResNet18_Weights.DEFAULT, allow_download) if pretrained else None
        m = models.resnet18(weights=w)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    elif name == "mobilenet_v3_small":
        w = C.check_weights(models.MobileNet_V3_Small_Weights.DEFAULT, allow_download) if pretrained else None
        m = models.mobilenet_v3_small(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    else:
        raise ValueError(f"unknown classification model '{name}'; use resnet18 or mobilenet_v3_small")
    return m


class _Images(Dataset):
    def __init__(self, cfg, samples, size, augment):
        self.cfg, self.samples, self.size, self.augment = cfg, samples, size, augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s, t = self.samples[i], self.cfg["train"]
        x = C.to_tensor(C.letterbox(C.cached_image(self.cfg, s, self.size)[0], self.size)[0])
        if self.augment:
            if t["hflip"] and torch.rand(()) < 0.5:
                x = x.flip(2)
            if t["vflip"] and torch.rand(()) < 0.5:
                x = x.flip(1)
            x = C.jitter(_affine(x), t["color_jitter"])
        return C.normalize(x), s.label


def _affine(x, degrees=10.0, scale=0.1, shift=0.05):
    r = 2 * torch.rand(4) - 1
    a, k = math.radians(degrees) * r[0].item(), 1 + scale * r[1].item()
    th = torch.tensor([[math.cos(a) / k, -math.sin(a) / k, shift * r[2].item() * 2],
                       [math.sin(a) / k, math.cos(a) / k, shift * r[3].item() * 2]])
    grid = nn.functional.affine_grid(th[None], (1, *x.shape), align_corners=False)
    return nn.functional.grid_sample(x[None], grid, align_corners=False)[0]


def _probabilities(model, loader, dev) -> np.ndarray:
    return torch.cat([model(x.to(dev)).float().softmax(1).cpu() for x, _ in loader]).numpy()


def _positive(cfg) -> int | None:
    classes = cfg["data"]["classes"]
    if len(classes) != 2:
        return None
    name = cfg["eval"]["positive_class"]
    if name is not None and name not in classes:
        raise ValueError(f"eval.positive_class '{name}' is not one of {classes}")
    return classes.index(name) if name is not None else 1


def train(cfg, splits) -> dict:
    C.seed_everything(cfg["seed"])
    dev, classes, t = C.device(), cfg["data"]["classes"], cfg["train"]
    name, size = cfg["model"]["name"] or DEFAULT_MODEL, cfg["model"]["image_size"] or DEFAULT_SIZE
    model = build(name, len(classes), cfg["model"]["pretrained"], cfg["model"]["allow_download"]).to(dev)
    y = np.array([s.label for s in splits["train"]])
    counts = np.bincount(y, minlength=len(classes))
    w = len(y) / (len(classes) * counts) if t["balance"] else np.ones(len(classes))
    criterion = nn.CrossEntropyLoss(torch.tensor(w, dtype=torch.float32, device=dev), label_smoothing=0.05)
    keep = dict(num_workers=t["workers"], persistent_workers=t["workers"] > 0)
    loader = DataLoader(_Images(cfg, splits["train"], size, True), t["batch_size"], shuffle=True,
                        drop_last=len(y) > t["batch_size"], **keep)
    val = DataLoader(_Images(cfg, splits["val"], size, False), t["batch_size"], **keep)
    yv, pos, path = np.array([s.label for s in splits["val"]]), _positive(cfg), C.checkpoint_path(cfg)

    def validate():
        p = _probabilities(model, val, dev)
        if pos is not None:
            return roc_auc_score(yv == pos, p[:, pos])
        return f1_score(yv, p.argmax(1), average="macro")

    def save():
        C.save_checkpoint(path, model.state_dict(), task="classification", model=name, image_size=size,
                          classes=classes, positive=pos, threshold=None)

    info = C.fit(cfg, model, loader, lambda b: criterion(model(b[0].to(dev)), b[1].to(dev)), validate, save)
    if pos is not None:
        model.load_state_dict(C.load_checkpoint(path)[0])
        model.eval()
        with torch.inference_mode():
            p = _probabilities(model, val, dev)[:, pos]
        rule = cfg["eval"]
        C.update_meta(path, threshold=choose_threshold(yv == pos, p, rule["threshold_rule"], rule["threshold_target"]))
    info["selected_by"] = "validation AUROC" if pos is not None else "validation macro F1"
    return info


class Predictor:
    def __init__(self, checkpoint):
        state, self.meta = C.load_checkpoint(checkpoint)
        self.dev, self.classes = C.device(), self.meta["classes"]
        self.model = build(self.meta["model"], len(self.classes), False).to(self.dev).eval()
        self.model.load_state_dict(state)

    @torch.inference_mode()
    def probabilities(self, image) -> np.ndarray:
        side = self.meta["image_size"]
        x = C.normalize(C.to_tensor(C.letterbox(C.shrink(image, side)[0], side)[0]))
        return self.model(x[None].to(self.dev)).float().softmax(1)[0].cpu().numpy()

    def decide(self, p: np.ndarray) -> int:
        pos, thr = self.meta["positive"], self.meta["threshold"]
        if pos is None or thr is None:
            return int(p.argmax())
        return pos if p[pos] >= thr else 1 - pos

    def predict(self, image) -> dict:
        p = self.probabilities(image)
        k = self.decide(p)
        return {"label": self.classes[k], "score": float(p[k]),
                "scores": {c: float(v) for c, v in zip(self.classes, p)}}

    def draw(self, image, result):
        im = image.copy()
        size = max(14, im.width // 30)
        ImageDraw.Draw(im).text((size // 2, size // 2), f"{result['label']} {result['score']:.2f}",
                                fill=(255, 200, 0), font_size=size, stroke_width=2, stroke_fill=(0, 0, 0))
        return im


def evaluate(cfg, splits) -> dict:
    from ..data import load_image
    pred, test, classes = Predictor(C.checkpoint_path(cfg)), splits["test"], cfg["data"]["classes"]
    p = np.stack([pred.probabilities(load_image(s.path)) for s in test])
    y, yhat = np.array([s.label for s in test]), np.array([pred.decide(v) for v in p])
    groups, n = [s.group for s in test], cfg["eval"]["bootstrap"]
    majority = np.bincount([s.label for s in splits["train"]]).argmax()
    out = {"test_images": len(test), "test_groups": len(set(groups)), "accuracy": float((y == yhat).mean()),
           "balanced_accuracy": float(balanced_accuracy_score(y, yhat)),
           "macro_f1": float(f1_score(y, yhat, average="macro")),
           "always_predict_majority_accuracy": float((y == majority).mean()),
           "confusion_matrix": confusion_matrix(y, yhat, labels=range(len(classes))).tolist(),
           "confusion_matrix_axes": "rows = true class, columns = predicted, order = " + ", ".join(classes)}
    out["accuracy_ci95"] = group_bootstrap(lambda i: (y[i] == yhat[i]).mean(), groups, n, cfg["seed"])
    pos = pred.meta["positive"]
    if pos is not None:
        t, s = y == pos, p[:, pos]
        out.update(positive_class=classes[pos], threshold=pred.meta["threshold"], auroc=float(roc_auc_score(t, s)),
                   average_precision=float(average_precision_score(t, s)),
                   recall=float((yhat[t] == pos).mean()), specificity=float((yhat[~t] != pos).mean()),
                   precision=float(t[yhat == pos].mean()) if (yhat == pos).any() else None)
        out["auroc_ci95"] = group_bootstrap(
            lambda i: roc_auc_score(t[i], s[i]) if len(set(t[i])) == 2 else np.nan, groups, n, cfg["seed"])
        out["recall_ci95"] = group_bootstrap(
            lambda i: (yhat[i][t[i]] == pos).mean() if t[i].any() else np.nan, groups, n, cfg["seed"])
    with open(run_dir(cfg) / "test_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "group", "true", "predicted", *classes])
        w.writerows([s.id, s.group, classes[a], classes[b], *np.round(q, 5)] for s, a, b, q in zip(test, y, yhat, p))
    return out
