"""Everything the task modules share: device, weights, image cache, training loop, checkpoints."""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..config import run_dir
from ..data import Sample, load_image

COLORS = [(255, 170, 0), (0, 190, 255), (120, 230, 90), (255, 90, 120), (190, 130, 255), (255, 240, 90)]
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class WeightsNotAllowed(RuntimeError):
    pass


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def check_weights(weights, allow_download: bool):
    """Return `weights` if the file is already cached or a download was approved; otherwise explain."""
    file = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[-1]
    if not file.is_file() and not allow_download:
        raise WeightsNotAllowed(
            f"Pretrained weights are not on this machine.\n  file:   {file.name}\n  source: {weights.url}\n"
            f"  size:   {weights.meta['_file_size']:.0f} MB\nAsk the user, then set model.allow_download: true, "
            "or set model.pretrained: false to train from scratch (much weaker on small datasets).")
    return weights


def cached_image(cfg: dict, s: Sample, longest: int) -> tuple[Image.Image, float]:
    """Image scaled so its longest side is `longest`, and the scale. Scaled copies live in runs/cache."""
    st = s.path.stat()
    key = hashlib.sha1(f"{s.path}|{st.st_size}|{st.st_mtime_ns}|{longest}".encode()).hexdigest()
    folder = run_dir(cfg) / "cache"
    folder.mkdir(exist_ok=True)
    file = folder / f"{key}.png"
    if file.is_file():
        im = Image.open(file)
        return im.convert("RGB"), float(im.info["scale"])
    im, scale = shrink(load_image(s.path), longest)
    from PIL.PngImagePlugin import PngInfo
    info = PngInfo()
    info.add_text("scale", repr(scale))
    tmp = file.with_suffix(f".{random.getrandbits(32)}.tmp")
    im.save(tmp, format="PNG", compress_level=1, pnginfo=info)
    tmp.replace(file)
    return im, scale


def shrink(im: Image.Image, longest: int) -> tuple[Image.Image, float]:
    scale = longest / max(im.size)
    size = [max(1, round(v * scale)) for v in im.size]
    return im.resize(size, Image.Resampling.BILINEAR if scale > 1 else Image.Resampling.LANCZOS), scale


def letterbox(im: Image.Image, side: int, fill: int = 0) -> tuple[Image.Image, tuple[int, int]]:
    """Paste an image whose longest side is `side` into the centre of a square. Returns it and the offset."""
    out = Image.new(im.mode, (side, side), fill if im.mode != "RGB" else (fill,) * 3)
    off = ((side - im.width) // 2, (side - im.height) // 2)
    out.paste(im, off)
    return out, off


def to_tensor(im: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.array(im, np.uint8)).permute(2, 0, 1).float() / 255


def normalize(x: torch.Tensor) -> torch.Tensor:
    m = torch.tensor(IMAGENET_MEAN, device=x.device).view(-1, 1, 1)
    s = torch.tensor(IMAGENET_STD, device=x.device).view(-1, 1, 1)
    return (x - m) / s


def jitter(x: torch.Tensor, strength: float) -> torch.Tensor:
    """Random brightness and contrast."""
    if strength <= 0:
        return x
    b, c = 1 + strength * (2 * torch.rand(2) - 1)
    return ((x - x.mean()) * c + x.mean() * b).clamp(0, 1)


def fit(cfg, model, loader, loss_fn, validate, save, log=print) -> dict:
    """AdamW, one-cycle schedule, mixed precision, early stopping on `validate()` (higher is better)."""
    t, dev = cfg["train"], next(model.parameters()).device
    steps = min(len(loader), t["max_steps_per_epoch"] or len(loader))
    if steps == 0:
        raise ValueError("no training batches; lower train.batch_size")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
    total = max(steps * t["epochs"], 2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t["lr"], total_steps=total + 1, pct_start=0.15)
    amp = bool(t["amp"]) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, best_epoch, history, start = -float("inf"), -1, [], time.time()
    for epoch in range(t["epochs"]):
        model.train()
        losses, skipped = [], 0
        for step, batch in enumerate(loader):
            if step >= steps:
                break
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                loss = loss_fn(batch)
            if not torch.isfinite(loss):
                skipped += 1
                if skipped > 0.2 * steps + 1:
                    raise RuntimeError("the loss is not finite; lower train.lr or set train.amp: false")
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        model.eval()
        with torch.inference_mode():
            score = float(validate())
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_score": score})
        log(f"epoch {epoch + 1}/{t['epochs']}  loss {np.mean(losses):.4f}  val {score:.4f}  "
            f"{time.time() - start:.0f}s", flush=True)
        if score > best:
            best, best_epoch = score, epoch
            save()
        elif epoch - best_epoch >= t["patience"]:
            log(f"no improvement for {t['patience']} epochs, stopping", flush=True)
            break
    if best_epoch < 0:
        raise RuntimeError("validation never produced a valid score")
    return {"best_val_score": best, "best_epoch": best_epoch + 1, "history": history,
            "seconds": round(time.time() - start, 1), "device": str(dev),
            "parameters": sum(p.numel() for p in model.parameters())}


def checkpoint_path(cfg) -> Path:
    return run_dir(cfg) / "best.pt"


def save_checkpoint(path: Path, state: dict, **meta) -> None:
    state = {k: v.detach().cpu().clone() for k, v in state.items()}
    torch.save({"state": state, "meta": json.dumps(meta)}, path)


def load_checkpoint(path: str | Path) -> tuple[dict, dict]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} not found; run `python -m cvproj train` first")
    d = torch.load(path, map_location="cpu", weights_only=True)
    return d["state"], json.loads(d["meta"])


def update_meta(path: Path, **changes) -> None:
    state, meta = load_checkpoint(path)
    meta.update(changes)
    torch.save({"state": state, "meta": json.dumps(meta)}, path)


def write_json(cfg, name: str, value: dict) -> None:
    (run_dir(cfg) / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
