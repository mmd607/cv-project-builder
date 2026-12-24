"""Semantic segmentation with a fine-tuned LR-ASPP MobileNetV3."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import segmentation as S

from ..data import load_image, load_mask
from ..metrics import confusion_pixels, dice_iou, group_bootstrap
from . import common as C

DEFAULT_MODEL, DEFAULT_SIZE = "lraspp_mobilenet", 384


def build(n_out, pretrained, allow_download=False):
    if pretrained:
        m = S.lraspp_mobilenet_v3_large(weights=C.check_weights(S.LRASPP_MobileNet_V3_Large_Weights.DEFAULT, allow_download))
    else:
        m = S.lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=21)
    m.classifier.low_classifier = nn.Conv2d(m.classifier.low_classifier.in_channels, n_out, 1)
    m.classifier.high_classifier = nn.Conv2d(m.classifier.high_classifier.in_channels, n_out, 1)
    return m


class _Masks(Dataset):
    def __init__(self, cfg, samples, size, augment):
        self.cfg, self.samples, self.size, self.augment = cfg, samples, size, augment
        self.masks = {}

    def __len__(self):
        return len(self.samples)

    def _mask(self, i, im):
        if i not in self.masks:
            s = self.samples[i]
            m = Image.fromarray(load_mask(s, load_image(s.path).size, len(self.cfg["data"]["classes"])))
            self.masks[i] = C.letterbox(m.resize(im.size, Image.Resampling.NEAREST), self.size)[0]
        return self.masks[i]

    def __getitem__(self, i):
        t = self.cfg["train"]
        im, _ = C.cached_image(self.cfg, self.samples[i], self.size)
        y = torch.from_numpy(np.array(self._mask(i, im), np.int64))
        x = C.to_tensor(C.letterbox(im, self.size)[0])
        if self.augment:
            for on, dim in ((t["hflip"], -1), (t["vflip"], -2)):
                if on and torch.rand(()) < 0.5:
                    x, y = x.flip(dim), y.flip(dim)
            x = C.jitter(x, t["color_jitter"])
        return C.normalize(x), y


def seg_loss(logits, y, weight):
    """Weighted cross-entropy plus soft Dice over the foreground classes, pooled over the batch."""
    logits = logits.float()
    p = logits.softmax(1)[:, 1:]
    t = nn.functional.one_hot(y, logits.shape[1]).permute(0, 3, 1, 2)[:, 1:].float()
    dice = (2 * (p * t).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + 1)
    return nn.functional.cross_entropy(logits, y, weight) + (1 - dice).mean()


def train(cfg, splits) -> dict:
    C.seed_everything(cfg["seed"])
    dev, t, classes = C.device(), cfg["train"], cfg["data"]["classes"]
    if (cfg["model"]["name"] or DEFAULT_MODEL) != DEFAULT_MODEL:
        raise ValueError(f"segmentation supports model.name {DEFAULT_MODEL}")
    n, size, path = len(classes) + 1, cfg["model"]["image_size"] or DEFAULT_SIZE, C.checkpoint_path(cfg)
    model = build(n, cfg["model"]["pretrained"], cfg["model"]["allow_download"]).to(dev)
    # A single leftover image would break batch-norm in the global pooling branch, hence drop_last.
    loader = DataLoader(_Masks(cfg, splits["train"], size, True), t["batch_size"], shuffle=True,
                        drop_last=len(splits["train"]) > t["batch_size"], num_workers=t["workers"],
                        persistent_workers=t["workers"] > 0)
    val = DataLoader(_Masks(cfg, splits["val"], size, False), t["batch_size"])
    w = torch.full((n,), 3.0 if t["balance"] else 1.0, device=dev)
    w[0] = 1.0

    def validate():
        conf = np.zeros((n, n), np.int64)
        for x, y in val:
            conf += confusion_pixels(model(x.to(dev))["out"].argmax(1).cpu().numpy(), y.numpy(), n)
        return np.nan_to_num(dice_iou(conf)[0][1:]).mean()

    def save():
        C.save_checkpoint(path, model.state_dict(), task="segmentation", model=DEFAULT_MODEL, image_size=size,
                          classes=classes)

    info = C.fit(cfg, model, loader, lambda b: seg_loss(model(b[0].to(dev))["out"], b[1].to(dev), w), validate, save)
    info["selected_by"] = "validation foreground Dice"
    return info


class Predictor:
    def __init__(self, checkpoint):
        state, self.meta = C.load_checkpoint(checkpoint)
        self.dev, self.classes = C.device(), self.meta["classes"]
        self.model = build(len(self.classes) + 1, False).to(self.dev).eval()
        self.model.load_state_dict(state)

    @torch.inference_mode()
    def mask(self, image) -> np.ndarray:
        """Class map in the original image size."""
        side = self.meta["image_size"]
        im, _ = C.shrink(image, side)
        x, (ox, oy) = C.letterbox(im, side)
        logits = self.model(C.normalize(C.to_tensor(x))[None].to(self.dev))["out"].float()
        logits = logits[..., oy:oy + im.height, ox:ox + im.width]
        up = nn.functional.interpolate(logits, (image.height, image.width), mode="bilinear", align_corners=False)
        return up.argmax(1)[0].byte().cpu().numpy()

    def predict(self, image) -> dict:
        m = self.mask(image)
        return {"mask": m, "area_fraction": {c: float((m == i + 1).mean()) for i, c in enumerate(self.classes)}}

    def draw(self, image, result):
        a = np.array(image, np.float32)
        for i in range(len(self.classes)):
            k = result["mask"] == i + 1
            a[k] = 0.5 * a[k] + 0.5 * np.array(C.COLORS[i % len(C.COLORS)])
        return Image.fromarray(a.astype(np.uint8))


def evaluate(cfg, splits) -> dict:
    pred, test, classes = Predictor(C.checkpoint_path(cfg)), splits["test"], cfg["data"]["classes"]
    n, confs = len(classes) + 1, []
    for s in test:
        im = load_image(s.path)
        confs.append(confusion_pixels(pred.mask(im), load_mask(s, im.size, len(classes)), n))
    confs, groups = np.stack(confs), [s.group for s in test]
    dice, iou = dice_iou(confs.sum(0))
    has = confs[:, 1:].sum((1, 2)) > 0
    found = confs[:, 1:, 1:].sum((1, 2)) > 0
    per_image = [np.nanmean(dice_iou(c)[0][1:]) for c in confs[has]]
    return {"test_images": len(test), "test_groups": len(set(groups)),
            "dice_per_class": {c: float(v) for c, v in zip(classes, dice[1:])},
            "iou_per_class": {c: float(v) for c, v in zip(classes, iou[1:])},
            "mean_dice": float(np.nanmean(dice[1:])),
            "mean_dice_ci95": group_bootstrap(lambda i: np.nanmean(dice_iou(confs[i].sum(0))[0][1:]), groups,
                                              cfg["eval"]["bootstrap"], cfg["seed"]),
            "median_dice_of_images_with_foreground": float(np.median(per_image)) if per_image else None,
            "images_with_foreground": int(has.sum()), "of_those_touched_by_prediction": int((has & found).sum()),
            "empty_images_with_false_foreground": int((~has & (confs[:, 0, 1:].sum(1) > 0)).sum()),
            "empty_images": int((~has).sum())}
