"""Whole-image segmentation networks on the same split, scored by the same code.

U-Net (ResNet-34) and SegFormer-B0 look at the whole radiograph and give one
mask, with no detection step. They use our letterboxing, our augmentation and
our test images, so `compare` and `summary` read them like any other model.
The image is called tumour when its largest mask probability passes 0.5, and a
mask smaller than `min_area` pixels is dropped; `min_area` is chosen on the
validation images, as our model's confidence is.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import engine, metrics
from .config import Config
from .data import Radiographs, load_split

MODELS = {
    "unet_resnet34": ("Unet", {"encoder_name": "resnet34"}),
    "segformer_b0": ("Segformer", {"encoder_name": "mit_b0"}),
}
MIN_AREAS = (0, 50, 100, 200, 400, 800)
MEAN, STD = 0.45, 0.225  # grey radiograph, repeated over three channels


def build(name: str):
    """The network, with ImageNet encoder weights when they can be fetched."""
    import segmentation_models_pytorch as smp

    architecture, kwargs = MODELS[name]
    weights = None if os.environ.get("KOKORANTUMI_NO_PRETRAINED") else "imagenet"
    try:
        model = getattr(smp, architecture)(
            encoder_weights=weights, in_channels=3, classes=1, **kwargs
        )
    except (OSError, RuntimeError, ValueError) as error:  # offline: say so
        print(
            f"WARNING: no pretrained weights for {name} ({error}); training from scratch"
        )
        weights = None
        model = getattr(smp, architecture)(
            encoder_weights=None, in_channels=3, classes=1, **kwargs
        )
    return model, weights or "none"


def _forward(model, images):
    return model((images - MEAN) / STD)[:, 0]


def _loss(logits, masks):
    masks = masks[:, 0]
    bce = F.binary_cross_entropy_with_logits(logits, masks)
    probability = logits.sigmoid()
    inter = (probability * masks).sum((1, 2))
    dice = 1 - (2 * inter + 1) / (probability.sum((1, 2)) + masks.sum((1, 2)) + 1)
    return bce + dice.mean()


@torch.no_grad()
def predict_rows(model, records, cfg: Config, device: str, min_area: int, hd95=False):
    """One row per image: our row format, plus the raw maximum probability."""
    model.eval()
    rows = []
    for batch in engine.loader(Radiographs(records, cfg, None), cfg):
        probabilities = _forward(model, batch["image"].to(device)).sigmoid().cpu()
        for i, probability in enumerate(probabilities):
            predicted = (probability > 0.5).numpy()
            if predicted.sum() < min_area:
                predicted = np.zeros_like(predicted)
            truth = batch["mask"][i, 0].numpy()
            rows.append(
                {
                    "name": batch["name"][i],
                    "has_tumour": bool(len(batch["boxes"][i])),
                    "probability": float(probability.max()),
                    **metrics.overlap(predicted, truth),
                    "hd95": metrics.hd95(predicted, truth) if hd95 else float("nan"),
                }
            )
    return rows


def train(data_dir: Path, out_dir: Path, fold: int, cfg: Config, args) -> Path:
    name = args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = out_dir / "best.pt", out_dir / "last.pt"
    device = args.device
    engine.seed_everything(cfg.seed + fold)
    model, weights = build(name)
    model = model.to(device)
    epochs = args.semantic_epochs
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs)
    split = load_split(data_dir, fold, cfg)
    train_loader = engine.loader(
        Radiographs(split["train"], cfg, None, train=True), cfg, shuffle=True
    )
    scaler = torch.amp.GradScaler(enabled=device.startswith("cuda"))
    start, best = 0, -1.0
    if last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        scheduler.load_state_dict(saved["scheduler"])
        start, best = saved["epoch"] + 1, saved["best"]
    for epoch in range(start, epochs):
        model.train()
        began, total = time.time(), 0.0
        for batch in train_loader:
            images, masks = batch["image"].to(device), batch["mask"].to(device)
            with torch.autocast(
                device_type=device.split(":")[0], enabled=device.startswith("cuda")
            ):
                loss = _loss(_forward(model, images).float(), masks)
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            total += float(loss.detach())
        scheduler.step()
        rows = predict_rows(model, split["val"], cfg, device, min_area=50)
        score = engine.mask_score(rows)
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "epoch": epoch}, best_path)
        torch.save(
            {
                "model": model.state_dict(),
                "optimiser": optimiser.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "best": best,
            },
            last_path,
        )
        print(
            json.dumps(
                {
                    "model": name,
                    "epoch": epoch,
                    "loss": round(total / len(train_loader), 4),
                    "val_score": round(score, 4),
                    "seconds": round(time.time() - began),
                }
            ),
            flush=True,
        )
    (out_dir / "weights.txt").write_text(weights)
    return best_path


def score(data_dir: Path, out_dir: Path, fold: int, cfg: Config, args) -> dict:
    """Pick `min_area` on the validation images, then test once."""
    device = args.device
    model, weights = build(args.variant)
    model.load_state_dict(
        torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)["model"]
    )
    model = model.to(device).eval()
    split = load_split(data_dir, fold, cfg)
    table = {
        area: engine.mask_score(predict_rows(model, split["val"], cfg, device, area))
        for area in MIN_AREAS
    }
    chosen = max(table, key=lambda a: (table[a], -a))  # ties: the smaller area
    rows = predict_rows(model, split["test"], cfg, device, chosen, hd95=True)
    parameters = sum(p.numel() for p in model.parameters())
    settings = {
        "min_area": chosen,
        "validation_score_by_min_area": {str(k): v for k, v in table.items()},
        "parameters": parameters,
        "encoder_weights": (out_dir / "weights.txt").read_text()
        if (out_dir / "weights.txt").exists()
        else weights,
    }
    (out_dir / "filter.json").write_text("null")
    (out_dir / "predictions.json").write_text(json.dumps(rows))
    (out_dir / "settings.json").write_text(json.dumps(settings, indent=2))
    result = {"top1": metrics.summarise(rows), "settings": settings}
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    return result
