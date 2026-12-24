"""Losses, training (detector warm-up, then joint), and evaluation."""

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

from utils.losses import dice_loss

from . import metrics, osgdf
from .config import Config
from .data import Radiographs, collate, load_example, load_split
from .ema import WeightAverage
from .model import MASK_SIZE, Kokorantumi, expand_boxes
from .oversample import repeat_small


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
    test: bool = True,
) -> dict:
    """Detector warm-up, joint training, then test with the best-validation
    weights. Rerun the same command after a session ends to continue."""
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
    shown = repeat_small(split["train"], cfg.small_repeat)
    train_loader = loader(Radiographs(shown, cfg, sg, train=True), cfg, True)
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
        train_loader.dataset.mosaic = cfg.mosaic_prob if stage == "detector" else 0.0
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

    result = {"fold": fold, "val_dice": best}
    if test:
        result.update(test_fold(data_dir, out_dir, fold, device))
    return result


def test_fold(
    data_dir: Path,
    out_dir: Path,
    fold: int,
    device: str,
    overrides: dict | None = None,
    tag: str = "",
    part: str = "test",
) -> dict:
    """Evaluate best.pt on the test fold (or `part="val"`, to decide things
    without touching the test images), with detector boxes and with true
    boxes (the difference is the detector's share of the error).

    `overrides` changes inference settings only (e.g. conf); `tag` keeps the
    new files beside the originals."""
    state = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg = Config.from_dict({**state["config"], **(overrides or {}), "pretrained": ""})
    model = Kokorantumi(cfg).to(device)
    model.load_state_dict(state["model"])
    records = load_split(data_dir, fold, cfg)[part]
    rows, detections = evaluate(model, records, cfg, state["sg"], device)
    oracle_rows, _ = evaluate(model, records, cfg, state["sg"], device, oracle=True)
    result = {
        "test": report(rows, detections),
        "part": part,
        "test_with_true_boxes": metrics.summarise(oracle_rows),
    }
    result["settings"] = overrides or {}
    (out_dir / f"predictions{tag}.json").write_text(json.dumps(rows))
    (out_dir / f"predictions_true_boxes{tag}.json").write_text(json.dumps(oracle_rows))
    (out_dir / f"metrics{tag}.json").write_text(json.dumps(result, indent=2))
    return result


CONF_GRID = (0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5)


def mask_score(rows) -> float:
    """Dice on tumour images; a normal image scores 1 if left empty, else 0.
    Lowering the detector's confidence only helps if it does not draw masks
    on healthy bone, so both kinds of image count."""
    total = sum(
        r["dice"] if r["has_tumour"] else float(r["predicted_pixels"] == 0)
        for r in rows
    )
    return total / len(rows)


GATE_GRID = (0.0, 0.3, 0.5, 0.7, 0.8, 0.9)


def gated_score(rows, gate: float) -> float:
    """mask_score if every image below `gate` had its mask removed: a tumour
    image then scores 0, a normal image 1. Needs no new inference."""
    total = 0.0
    for r in rows:
        if r["probability"] < gate:
            total += 0.0 if r["has_tumour"] else 1.0
        else:
            total += r["dice"] if r["has_tumour"] else float(r["predicted_pixels"] == 0)
    return total / len(rows)


def choose_conf(
    data_dir: Path,
    out_dir: Path,
    fold: int,
    device: str,
    grid=CONF_GRID,
    gates=GATE_GRID,
    settings: dict | None = None,
    tag: str = "_tuned",
) -> dict:
    """Pick the detection confidence and the mask gate (no mask below this
    tumour probability) on the validation fold, then test once."""
    state = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    base = Config.from_dict({**state["config"], **(settings or {}), "pretrained": ""})
    model = Kokorantumi(base).to(device)
    model.load_state_dict(state["model"])
    records = load_split(data_dir, fold, base)["val"]
    table, best, best_score = {}, (grid[0], gates[0]), -1.0
    for conf in grid:
        cfg = Config.from_dict({**base.to_dict(), "conf": conf, "mask_gate": 0.0})
        model.cfg = cfg
        rows, _ = evaluate(model, records, cfg, state["sg"], device, with_hd95=False)
        summary = metrics.summarise(rows)
        by_gate = {str(g): gated_score(rows, g) for g in gates}
        table[str(conf)] = {
            "score": by_gate[str(gates[0])],
            "dice_on_tumours": summary["dice_per_image"],
            "false_mask_rate": summary["false_mask_rate"],
            "score_by_gate": by_gate,
        }
        for gate in gates:  # strict ">" keeps the lower gate on a tie
            if by_gate[str(gate)] > best_score:
                best, best_score = (conf, gate), by_gate[str(gate)]
    chosen = {"conf": float(best[0]), "mask_gate": float(best[1])}
    (out_dir / f"conf_sweep{tag}.json").write_text(
        json.dumps({"validation": table, "chosen": chosen}, indent=2)
    )
    result = test_fold(
        data_dir, out_dir, fold, device, {**(settings or {}), **chosen}, tag=tag
    )
    return {"validation": table, "chosen": chosen, **result}


def pooled(out_dir: Path, folds: int) -> dict:
    """Out-of-fold predictions of all finished folds, plus mean and spread."""
    rows, per_fold = [], []
    for fold in range(folds):
        path = out_dir / f"fold_{fold}" / "predictions.json"
        if path.exists():
            rows += json.loads(path.read_text())
            metric_file = path.with_name("metrics.json")
            per_fold.append(json.loads(metric_file.read_text())["test"])
    if not rows:
        raise SystemExit(f"no finished folds under {out_dir}")
    summary = {"folds_done": len(per_fold), "pooled": metrics.summarise(rows)}
    for key in ("accuracy", "dice_per_image", "jaccard_per_image", "f1", "map50"):
        values = [m[key] for m in per_fold]
        summary[key] = {"mean": float(np.mean(values)), "sd": float(np.std(values))}
    return summary


def operating_points(rows, recalls=(0.8, 0.85, 0.9)) -> dict:
    """Read off the tumour-probability curve: for each recall target, the
    highest cut-off that still finds that share of tumours, and the share of
    normal images left clean there. Read from test images, so descriptive only."""
    positives = sorted(
        (r["probability"] for r in rows if r["has_tumour"]), reverse=True
    )
    negatives = [r["probability"] for r in rows if not r["has_tumour"]]
    points = {}
    for target in recalls:
        if not positives or not negatives:
            break
        cut = positives[int(np.ceil(target * len(positives))) - 1]
        points[str(target)] = {
            "cutoff": float(cut),
            "recall": sum(p >= cut for p in positives) / len(positives),
            "specificity": sum(p < cut for p in negatives) / len(negatives),
        }
    return points


SUMMARY_KEYS = ("recall", "specificity", "accuracy", "auc", "dice_per_image")


def summary(out_dir: Path, variant: str, folds, tag: str = "") -> dict:
    """Per-fold table, mean and spread across folds, and the pooled result of
    every finished fold of one variant."""
    per_fold, pooled_rows = {}, []
    for fold in range(folds) if isinstance(folds, int) else folds:
        path = out_dir / variant / f"fold_{fold}" / f"predictions{tag}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text())
        pooled_rows += rows
        found = metrics.summarise(rows)
        per_fold[str(fold)] = {
            **{k: found[k] for k in (*SUMMARY_KEYS, "false_mask_rate")},
            "tumour_images": sum(r["has_tumour"] for r in rows),
            "normal_images": sum(not r["has_tumour"] for r in rows),
        }
    if not per_fold:
        raise SystemExit(f"no finished folds for {variant}{tag} under {out_dir}")
    spread = {
        key: {
            "mean": float(np.mean([f[key] for f in per_fold.values()])),
            "sd": float(np.std([f[key] for f in per_fold.values()])),
        }
        for key in (*SUMMARY_KEYS, "false_mask_rate")
    }
    pooled_all = metrics.summarise(pooled_rows)
    return {
        "variant": variant + tag,
        "folds_done": sorted(int(k) for k in per_fold),
        "per_fold": per_fold,
        "mean_over_folds": spread,
        "pooled": {
            k: pooled_all[k] for k in (*SUMMARY_KEYS, "false_mask_rate", "dice_ci95")
        },
        "operating_points": operating_points(pooled_rows),
    }


def leaderboard(out_dir: Path, models: list[str], folds, base: str = "full") -> dict:
    """One line per model on the same test images: Dice and the detection
    measures, with the paired Dice difference from `base` and its interval."""
    table = []
    for name in models:
        entry = summary(out_dir, name, folds)
        row = {
            "model": name,
            **{k: entry["pooled"][k] for k in (*SUMMARY_KEYS, "false_mask_rate")},
            "dice_ci95": entry["pooled"]["dice_ci95"],
        }
        if name != base:
            paired = compare(out_dir, name, folds, base=base)
            row[f"dice_minus_{base}"] = paired["dice_difference"]["mean"]
            row["difference_ci95"] = paired["dice_difference"]["ci95"]
        table.append(row)
    return {"base": base, "models": table}


def compare_tags(
    out_dir: Path, variant: str, fold: int, tag: str, base_tag: str = ""
) -> dict:
    """Same trained model tested two ways (e.g. with and without flip TTA),
    on the same images: paired Dice difference over the tumour images."""
    folder = out_dir / variant / f"fold_{fold}"
    rows = {
        t: json.loads((folder / f"predictions{t}.json").read_text())
        for t in (base_tag, tag)
    }
    first, second = rows[base_tag], rows[tag]
    if [r["name"] for r in first] != [r["name"] for r in second]:
        raise SystemExit("the two tests used different images")
    difference = [
        b["dice"] - a["dice"] for a, b in zip(first, second) if a["has_tumour"]
    ]
    keys = ("dice_per_image", "recall", "specificity", "auc", "false_mask_rate")
    summary = {t: metrics.summarise(rows[t]) for t in rows}
    result = {
        "metrics": {
            key: {base_tag or "plain": summary[base_tag][key], tag: summary[tag][key]}
            for key in keys
        },
        "dice_difference": {
            "meaning": f"{tag} minus {base_tag or 'plain'}, same tumour images",
            "mean": float(np.mean(difference)),
            "ci95": metrics.bootstrap(difference, np.mean),
        },
    }
    (folder / f"compare{tag}.json").write_text(json.dumps(result, indent=2))
    return result


def compare(
    out_dir: Path, variant: str, folds, base: str = "full", tag: str = ""
) -> dict:
    """`variant` against `base` on the test images of every fold both finished."""
    done = [
        fold
        for fold in (range(folds) if isinstance(folds, int) else folds)
        if all(
            (out_dir / name / f"fold_{fold}" / f"predictions{tag}.json").exists()
            for name in (base, variant)
        )
    ]
    if not done:
        raise SystemExit(f"no fold finished by both {base} and {variant}")
    rows, filters = {}, {}
    for name in (base, variant):
        folders = [out_dir / name / f"fold_{fold}" for fold in done]
        rows[name] = [
            row
            for folder in folders
            for row in json.loads((folder / f"predictions{tag}.json").read_text())
        ]
        filters[name] = [
            json.loads((folder / "filter.json").read_text()) for folder in folders
        ]
    first, second = rows[base], rows[variant]
    if [r["has_tumour"] for r in first] != [r["has_tumour"] for r in second]:
        raise SystemExit("the two runs were tested on different images")
    difference = [
        b["dice"] - a["dice"] for a, b in zip(first, second) if a["has_tumour"]
    ]
    summary = {name: metrics.summarise(rows[name]) for name in (base, variant)}
    keys = ("dice_per_image", "jaccard_per_image", "dice_pooled", "accuracy", "auc")
    return {
        "folds": done,
        "metrics": {
            key: {base: summary[base][key], variant: summary[variant][key]}
            for key in keys
        },
        "dice_difference": {
            "meaning": f"{variant} minus {base}, same tumour images",
            "mean": float(np.mean(difference)),
            "ci95": metrics.bootstrap(difference, np.mean),
        },
        "filters": filters,
    }
