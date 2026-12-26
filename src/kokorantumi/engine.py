"""Losses, training (detector warm-up, then joint), and scoring."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import ops
from ultralytics.utils.loss import v8DetectionLoss

from . import metrics, osgdf
from .config import Config
from .data import Radiographs, collate, load_example, load_split
from .ema import WeightAverage
from .model import MASK_SIZE, Kokorantumi, expand_boxes


def dice_loss(
    logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Soft Dice loss for binary segmentation.

    logits: (B, 1, H, W) raw scores. target: (B, 1, H, W) or (B, H, W) in {0,1}.
    """
    if target.dim() == 3:
        target = target.unsqueeze(1)
    probs = torch.sigmoid(logits)
    dims = (2, 3)
    inter = (probs * target).sum(dims)
    union = probs.sum(dims) + target.sum(dims)
    dice = (2 * inter + eps) / (union + eps)
    return 1 - dice.mean()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def teacher_boxes(truth, found, cfg: Config):
    """For each true box use the detector's box if it overlaps (IoU >= 0.5),
    half the time; otherwise a jittered copy of the true box. So the decoder
    always has a region to learn from, even before the detector works."""
    chosen = []
    predicted = found[0]
    for box in truth:
        use_truth = random.random() < cfg.gt_box_prob
        if not use_truth and len(predicted):
            ious = ops.box_iou(box[None], predicted)[0]
            if ious.max() >= 0.5:
                chosen.append(predicted[ious.argmax()])
                continue
        size = box[2:] - box[:2]
        centre = (box[:2] + box[2:]) / 2
        centre = centre + size * (torch.rand(2, device=box.device) * 0.2 - 0.1)
        half = size * (0.9 + 0.4 * random.random()) / 2
        chosen.append(torch.cat([centre - half, centre + half]))
    return torch.stack(chosen).clamp(0, cfg.image_size)


class Losses:
    def __init__(self, model: Kokorantumi):
        model.detector.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        self.detection = v8DetectionLoss(model.detector)

    def __call__(self, model, batch, device, joint: bool):
        cfg = model.cfg
        images = batch["image"].to(device)
        boxes = [b.to(device) for b in batch["boxes"]]
        features, raw, logits = model.encode(images)

        counts = [len(b) for b in boxes]
        index = torch.cat(
            [torch.full((n,), i, device=device) for i, n in enumerate(counts)]
        )
        every = torch.cat(boxes)
        xywh = torch.cat(
            [(every[:, :2] + every[:, 2:]) / 2, every[:, 2:] - every[:, :2]], 1
        )
        detection = self.detection(
            raw,
            {
                "batch_idx": index,
                "cls": torch.zeros(len(every), 1, device=device),
                "bboxes": xywh / cfg.image_size,
            },
        )[0].sum() / len(images)
        label = torch.tensor([float(n > 0) for n in counts], device=device)
        classification = F.binary_cross_entropy_with_logits(logits, label)
        total = detection + cfg.cls_weight * classification

        # Mask loss on tumour images only, one ROI per lesion.
        segmentation = images.new_zeros(())
        if joint and len(every):
            found = model.detections(raw, cfg.conf, 20)
            rois = torch.cat(
                [teacher_boxes(b, found[i], cfg) for i, b in enumerate(boxes) if len(b)]
            )
            predicted = model.decoder(features, rois, index)
            predicted = F.interpolate(
                predicted.float(), size=MASK_SIZE, mode="bilinear", align_corners=False
            )
            regions = expand_boxes(rois, cfg.tumour_scale, cfg.image_size)
            truth = ops.roi_align(
                batch["mask"].to(device),
                torch.cat([index[:, None].float(), regions], dim=1),
                MASK_SIZE,
                1.0,
                aligned=True,
            )
            truth = (truth > 0.5).float()
            segmentation = F.binary_cross_entropy_with_logits(predicted, truth)
            segmentation = segmentation + dice_loss(predicted, truth)
            total = total + cfg.mask_weight * segmentation
        parts = {
            "detection": float(detection.detach()),
            "classification": float(classification.detach()),
            "segmentation": float(segmentation.detach()),
        }
        return total, parts


class Diverged(SystemExit):
    """Training produced a non-finite loss."""


def optimiser_for(model, cfg: Config, epochs: int, steps: int):
    decay, plain = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim > 1 else plain).append(parameter)
    optimiser = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": plain, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
    )
    total, warmup = max(1, epochs * steps), cfg.warmup_epochs * steps

    def shape(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return optimiser, torch.optim.lr_scheduler.LambdaLR(optimiser, shape)


def loader(dataset, cfg: Config, shuffle=False):
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.workers,
        collate_fn=collate,
    )


def calibrate_filter(records, cfg: Config, sample: int = 40):
    """Choose the filter on training images of this fold only."""
    if not cfg.use_osgdf:
        return None
    step = max(1, len(records) // sample)
    images = [load_example(r, cfg.image_size)[0] for r in records[::step][:sample]]
    return osgdf.calibrate(images, seed=cfg.seed, mode=cfg.sg_mode)


@torch.no_grad()
def evaluate(model, records, cfg, sg, device, oracle=False, with_hd95=True):
    """One row per image plus box detections."""
    model.eval()
    rows, detection_images = [], []
    for batch in loader(Radiographs(records, cfg, sg), cfg):
        images = batch["image"].to(device)
        oracle_boxes = batch["boxes"] if oracle else None
        results = model.predict(images, oracle_boxes)
        for i, result in enumerate(results):
            truth = batch["mask"][i, 0].numpy()
            predicted = (result["mask"] > 0.5).cpu().numpy()
            boxes = batch["boxes"][i].numpy()
            row = {
                "name": batch["name"][i],
                "has_tumour": bool(len(boxes)),
                "probability": result["probability"],
                **metrics.overlap(predicted, truth),
                "hd95": metrics.hd95(predicted, truth) if with_hd95 else float("nan"),
            }
            rows.append(row)
            detection_images.append(
                {
                    "boxes": result["boxes"].cpu().numpy(),
                    "scores": result["scores"].cpu().numpy(),
                    "truth": boxes,
                }
            )
    return rows, detection_images


def report(rows, detection_images) -> dict:
    result = metrics.summarise(rows)
    result["map50"] = metrics.average_precision(detection_images, 0.5)
    result["map50_95"] = float(
        np.mean(
            [
                metrics.average_precision(detection_images, t)
                for t in np.arange(0.5, 0.96, 0.05)
            ]
        )
    )
    return result


def save_state(path: Path, **state) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)  # a killed session never leaves half a file


def train_fold(
    data_dir: Path,
    out_dir: Path,
    fold: int,
    cfg: Config,
    device: str,
    resume: bool = True,
) -> dict:
    """Detector warm-up, then joint training. best.pt holds the weights of the
    best validation epoch. Rerun after a session ends to continue. The test
    images are never read here."""
    seed_everything(cfg.seed + fold)
    out_dir.mkdir(parents=True, exist_ok=True)
    split = load_split(data_dir, fold, cfg)
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    state = None
    if resume and last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        changed = {
            k
            for k, v in cfg.to_dict().items()
            if state["config"].get(k, getattr(Config(), k)) != v
            and k not in ("workers", "pretrained")
        }
        if changed:
            raise SystemExit(f"{last_path} used different settings: {sorted(changed)}")
    sg = state["sg"] if state else calibrate_filter(split["train"], cfg)
    (out_dir / "filter.json").write_text(json.dumps(sg, indent=2))

    model = Kokorantumi(cfg).to(device)
    losses = Losses(model)
    train_loader = loader(Radiographs(split["train"], cfg, sg, train=True), cfg, True)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if state:
        model.load_state_dict(state["model"])

    best = state["best"] if state else -1.0
    best_raw = state.get("best_raw", -1.0) if state else -1.0  # used with cfg.ema only
    stages = (("detector", cfg.det_epochs), ("joint", cfg.epochs))
    for number, (stage, epochs) in enumerate(stages):
        if state and number < state["stage"]:
            continue
        optimiser, schedule = optimiser_for(model, cfg, epochs, len(train_loader))
        start, averaged = 0, None
        if state and number == state["stage"]:
            start = state["epoch"] + 1
            averaged = state.get("average")
            optimiser.load_state_dict(state["optimiser"])
            schedule.load_state_dict(state["schedule"])
            scaler.load_state_dict(state["scaler"])
        average = None
        if stage == "joint" and cfg.ema:
            average = WeightAverage(model, cfg.ema, averaged)
        for epoch in range(start, epochs):
            model.train()
            began, sums = time.time(), {}
            for batch in train_loader:
                optimiser.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=use_amp):
                    total, parts = losses(model, batch, device, stage == "joint")
                if not torch.isfinite(total):
                    raise Diverged(f"loss became {float(total)} at {stage} {epoch}")
                scaler.scale(total).backward()
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                scaler.step(optimiser)
                scaler.update()
                schedule.step()
                if average:
                    average.update(model)
                for key, value in parts.items():
                    sums[key] = sums.get(key, 0.0) + value / len(train_loader)
            line = {
                "stage": stage,
                "epoch": epoch,
                **sums,
                "seconds": round(time.time() - began, 1),
            }
            if stage == "joint":
                rows, _ = evaluate(
                    model, split["val"], cfg, sg, device, with_hd95=False
                )
                line["val_dice"] = metrics.summarise(rows)["dice_per_image"]
                judged = model
                if average:
                    # Validating both also keeps the random sequence of the
                    # reported runs, so do not drop the first evaluation.
                    # best_raw.pt is what training without averaging would give;
                    # best.pt holds the averaged weights
                    line["val_dice_raw"] = line["val_dice"]
                    if line["val_dice_raw"] > best_raw:
                        best_raw = line["val_dice_raw"]
                        save_state(
                            out_dir / "best_raw.pt",
                            model=model.state_dict(),
                            sg=sg,
                            config=cfg.to_dict(),
                        )
                    judged = average.model
                    rows, _ = evaluate(
                        judged, split["val"], cfg, sg, device, with_hd95=False
                    )
                    line["val_dice"] = metrics.summarise(rows)["dice_per_image"]
                if line["val_dice"] > best:
                    best = line["val_dice"]
                    save_state(
                        best_path,
                        model=judged.state_dict(),
                        sg=sg,
                        config=cfg.to_dict(),
                    )
            print(json.dumps(line), flush=True)
            with (out_dir / "log.jsonl").open("a") as handle:
                handle.write(json.dumps(line) + "\n")
            save_state(
                last_path,
                model=model.state_dict(),
                sg=sg,
                config=cfg.to_dict(),
                stage=number,
                epoch=epoch,
                best=best,
                best_raw=best_raw,
                average=average.state() if average else None,
                optimiser=optimiser.state_dict(),
                schedule=schedule.state_dict(),
                scaler=scaler.state_dict(),
            )
        state = None

    return {"fold": fold, "val_dice": best}
