"""One check per gap in the paper."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from . import fheo, metrics, osgdf
from .config import Config
from .data import load_example, load_split
from .model import Kokorantumi

TARGET_PARAMS, TARGET_GFLOPS = 12.3e6, 18.6e9


def budget(cfg: Config, device: str = "cpu") -> dict:
    """Gap 4: count parameters and FLOPs of the model that will be trained."""
    model = Kokorantumi(Config.from_dict({**cfg.to_dict(), "pretrained": ""}))
    model = model.to(device).eval()
    table = {
        name: sum(p.numel() for p in module.parameters())
        for name, module in (
            ("detector", model.detector),
            ("decoder", model.decoder),
            ("classifier", model.classifier),
        )
    }
    total = sum(table.values())
    image = torch.zeros(1, 3, cfg.image_size, cfg.image_size, device=device)
    with torch.no_grad():
        with FlopCounterMode(display=False) as counter:
            features = model.encode(image)[0]
        encoder = counter.get_total_flops()
        roi = torch.tensor([[100.0, 100.0, 300.0, 300.0]], device=device)
        with FlopCounterMode(display=False) as counter:
            model.decoder(features, roi, torch.zeros(1, device=device))
        decoder = counter.get_total_flops()
    return {
        "parameters": table,
        "total_parameters": total,
        "parameter_error_percent": round(100 * (total / TARGET_PARAMS - 1), 2),
        "gflops_detector": round(encoder / 1e9, 2),
        "gflops_per_roi": round(decoder / 1e9, 2),
        "gflops_one_roi": round((encoder + decoder) / 1e9, 2),
        "gflops_error_percent": round(
            100 * ((encoder + decoder) / TARGET_GFLOPS - 1), 2
        ),
    }


def paper_numbers() -> dict:
    """Gap 6: recompute the paper's headline numbers from its own matrix."""
    return {
        "tumour_positive": metrics.confusion_metrics(381, 416, 5, 7),
        "normal_positive": metrics.confusion_metrics(416, 381, 7, 5),
        "paper": {"precision": 0.9832, "recall": 0.9883, "specificity": 0.9821},
        "jaccard_implied_by_dice_0.97": round(0.97 / (2 - 0.97), 4),
    }


def fheo_against_random(seeds: int = 10) -> dict:
    """Gap 5: at equal evaluations, does FHEO beat random search on a known
    function? This checks the optimiser, not its value for this network."""
    target = np.array([0.7, 0.2, 0.4, 0.9])
    ours, random = [], []
    for seed in range(seeds):
        calls = 0

        def fitness(x):
            nonlocal calls
            calls += 1
            return -float(((x - target) ** 2).sum())

        ours.append(fheo.optimise(fitness, 4, 10, 20, seed)[1])
        rng = np.random.default_rng(seed)
        random.append(max(fitness(rng.random(4)) for _ in range(calls // 2)))
    return {"fheo_mean": float(np.mean(ours)), "random_mean": float(np.mean(random))}


def filter_table(data_dir: Path, cfg: Config, fold: int = 0, sample: int = 40) -> dict:
    """Gap 5: swarm result against every point of the grid, training images only."""
    records = load_split(data_dir, fold, cfg)["train"]
    step = max(1, len(records) // sample)
    images = [load_example(r, cfg.image_size)[0] for r in records[::step][:sample]]
    table = {
        f"window{w}_order{p}": osgdf.score(images, w, p, cfg.sg_mode)
        for w in osgdf.WINDOWS
        for p in osgdf.ORDERS
    }
    return {
        "grid_db_and_edges": table,
        "chosen": osgdf.calibrate(images, mode=cfg.sg_mode),
    }


def source_confound(data_dir: Path, cfg: Config, epochs: int = 300) -> dict:
    """Gap 1: can tumour vs normal be told from the image frame alone?

    Logistic regression on intensity histograms of a thin border, where there
    is no anatomy to learn. Balanced accuracy well above 0.5 means the two
    classes differ in how they were acquired or cropped.
    """
    records = json.loads((data_dir / "manifest.json").read_text())
    features, labels, folds = [], [], []
    for record in records:
        gray = cv2.imread(record["image_path"], cv2.IMREAD_GRAYSCALE)
        gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
        border = np.concatenate(
            [
                gray[:12].ravel(),
                gray[-12:].ravel(),
                gray[12:-12, :12].ravel(),
                gray[12:-12, -12:].ravel(),
            ]
        )
        histogram = np.histogram(border, bins=16, range=(0, 256))[0] / border.size
        features.append(histogram)
        labels.append(record["has_tumour"])
        folds.append(record["fold"])
    x, y, folds = np.array(features), np.array(labels, float), np.array(folds)
    x = np.c_[(x - x.mean(0)) / (x.std(0) + 1e-9), np.ones(len(x))]
    scores = []
    for fold in range(cfg.n_folds):
        train, test = folds != fold, folds == fold
        positive = y[train].mean()
        balance = np.where(y[train] == 1, 0.5 / positive, 0.5 / (1 - positive))
        weights = np.zeros(x.shape[1])
        for _ in range(epochs):
            p = 1 / (1 + np.exp(-x[train] @ weights))
            weights -= 0.5 * x[train].T @ (balance * (p - y[train])) / train.sum()
        called = x[test] @ weights > 0
        truth = y[test] == 1
        scores.append((called[truth].mean() + (~called[~truth]).mean()) / 2)
    centres: dict[str, dict] = {}
    for record in records:
        entry = centres.setdefault(record["center"], {"tumour": 0, "normal": 0})
        entry["tumour" if record["has_tumour"] else "normal"] += 1
    return {
        "border_only_balanced_accuracy": float(np.mean(scores)),
        "images_per_centre": centres,
    }


def _polygon_share(label_file: Path) -> float:
    """Share of the image covered by the (largest) tumour outline."""
    best = 0.0
    for line in label_file.read_text().splitlines():
        values = [float(v) for v in line.split()[1:]]
        points = np.array(values).reshape(-1, 2)
        if len(points) >= 3:
            x, y = points[:, 0], points[:, 1]
            area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
            best = max(best, float(area))
    return best


def where_it_fails(data_dir: Path, run_dir: Path, fold: int, tag: str = "") -> dict:
    """Misses and Dice by tumour size and by hospital, on the test images."""
    rows = json.loads((run_dir / f"predictions{tag}.json").read_text())
    oracle_path = run_dir / f"predictions_true_boxes{tag}.json"
    oracle = (
        {r["name"]: r["dice"] for r in json.loads(oracle_path.read_text())}
        if oracle_path.exists()
        else {}
    )
    manifest = {
        Path(r["image_path"]).name: r
        for r in json.loads((data_dir / "manifest.json").read_text())
    }
    for row in rows:
        record = manifest[row["name"]]
        row["centre"] = record["center"] or "unknown"
        row["share"] = (
            _polygon_share(Path(record["label_path"])) if row["has_tumour"] else 0.0
        )

    def summary(group):
        extra = (
            {"dice_with_true_boxes": float(np.mean([oracle[r["name"]] for r in group]))}
            if oracle and all(r["has_tumour"] for r in group)
            else {}
        )
        return {
            **extra,
            "images": len(group),
            "found_by_classifier": float(
                np.mean([r["probability"] >= 0.5 for r in group])
            ),
            "got_a_mask": float(np.mean([r["predicted_pixels"] > 0 for r in group])),
            "dice": float(np.mean([r["dice"] for r in group])),
        }

    tumours = sorted((r for r in rows if r["has_tumour"]), key=lambda r: r["share"])
    thirds = np.array_split(np.arange(len(tumours)), 3)
    result = {"tumour_size": {}, "centre": {}, "normal_images_by_centre": {}}
    for name, index in zip(("smallest third", "middle third", "largest third"), thirds):
        group = [tumours[i] for i in index]
        if not group:  # too few tumour images to split into thirds
            continue
        result["tumour_size"][name] = {
            **summary(group),
            "share_of_image": [group[0]["share"], group[-1]["share"]],
        }
    for centre in sorted({r["centre"] for r in tumours}):
        group = [r for r in tumours if r["centre"] == centre]
        result["centre"][centre] = summary(group)
    for centre in sorted({r["centre"] for r in rows if not r["has_tumour"]}):
        group = [r for r in rows if not r["has_tumour"] and r["centre"] == centre]
        result["normal_images_by_centre"][centre] = {
            "images": len(group),
            "called_tumour": float(np.mean([r["probability"] >= 0.5 for r in group])),
        }
    return result


JITTER_LEVELS = (0.0, 0.1, 0.2, 0.3)
PAD_LEVELS = (1.0, 1.15, 1.3)


def _jitter(boxes: torch.Tensor, level: float, rng: np.random.Generator):
    """Shift each box by up to `level` of its size and rescale it by about as much."""
    if not len(boxes) or level == 0:
        return boxes
    w = (boxes[:, 2] - boxes[:, 0]).clamp(min=1)
    h = (boxes[:, 3] - boxes[:, 1]).clamp(min=1)
    noise = torch.tensor(rng.normal(0, level, (len(boxes), 4)), dtype=boxes.dtype)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2 + noise[:, 0] * w
    cy = (boxes[:, 1] + boxes[:, 3]) / 2 + noise[:, 1] * h
    nw, nh = w * (1 + noise[:, 2]).clamp(0.5, 2), h * (1 + noise[:, 3]).clamp(0.5, 2)
    return torch.stack([cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2], 1)


def _pad(boxes: torch.Tensor, scale: float):
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    w, h = (boxes[:, 2] - boxes[:, 0]) * scale, (boxes[:, 3] - boxes[:, 1]) * scale
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


@torch.no_grad()
def box_quality(data_dir: Path, out_dir: Path, fold: int, device: str) -> dict:
    """Why do found tumours get a poor mask? Uses the validation images only.

    For each tumour image: how well the detector's region matches the true
    tumour, the Dice that region gives, and the Dice the same decoder gives
    from true boxes. Also how fast Dice falls when true boxes are jittered, and
    whether padding the detector's region helps."""
    from torchvision import ops

    from .data import Radiographs
    from .engine import loader

    state = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg = Config.from_dict({**state["config"], "pretrained": ""})
    model = Kokorantumi(cfg).to(device).eval()
    model.load_state_dict(state["model"])
    records = load_split(data_dir, fold, cfg)["val"]
    rng = np.random.default_rng(0)
    rows = []
    jitter = {str(level): [] for level in JITTER_LEVELS}
    padded = {str(scale): [] for scale in PAD_LEVELS}

    def dice(result, truth):
        return metrics.overlap((result["mask"] > 0.5).cpu().numpy(), truth)["dice"]

    for batch in loader(Radiographs(records, cfg, state["sg"]), cfg):
        images = batch["image"].to(device)
        results = model.predict(images)
        oracle = model.predict(images, batch["boxes"])
        for i, result in enumerate(results):
            truth_boxes = batch["boxes"][i]
            if not len(truth_boxes):
                continue
            truth = batch["mask"][i, 0].numpy()
            confident = result["boxes"][result["scores"] >= cfg.conf][: cfg.max_rois]
            best = (
                float(ops.box_iou(confident.cpu(), truth_boxes).max())
                if len(confident)
                else None
            )
            rows.append(
                {
                    "iou": best,
                    "dice": dice(result, truth),
                    "dice_true_boxes": dice(oracle[i], truth),
                }
            )
            for level in JITTER_LEVELS:
                jittered = [_jitter(truth_boxes, level, rng).to(device)] + [
                    torch.zeros(0, 4, device=device)
                ] * (len(images) - 1)
                single = model.predict(images[i : i + 1], [jittered[0]])
                jitter[str(level)].append(dice(single[0], truth))
            for scale in PAD_LEVELS:
                roi = _pad(confident, scale) if len(confident) else confident
                single = model.predict(images[i : i + 1], [roi.to(device)])
                padded[str(scale)].append(dice(single[0], truth))

    def bucket(low, high):
        chosen = [r for r in rows if r["iou"] is not None and low <= r["iou"] < high]
        return {
            "images": len(chosen),
            "share": len(chosen) / len(rows),
            "dice": float(np.mean([r["dice"] for r in chosen])) if chosen else None,
            "dice_true_boxes": float(np.mean([r["dice_true_boxes"] for r in chosen]))
            if chosen
            else None,
        }

    no_box = [r for r in rows if r["iou"] is None]
    return {
        "part": "val",
        "tumour_images": len(rows),
        "no_box_found": {
            "images": len(no_box),
            "share": len(no_box) / len(rows),
            "dice_true_boxes": float(np.mean([r["dice_true_boxes"] for r in no_box]))
            if no_box
            else None,
        },
        "box_overlap_with_truth": {
            "under_0.1 (wrong place)": bucket(0, 0.1),
            "0.1_to_0.5": bucket(0.1, 0.5),
            "0.5_to_0.7": bucket(0.5, 0.7),
            "0.7_or_more": bucket(0.7, 1.01),
        },
        "dice_by_box_jitter": {k: float(np.mean(v)) for k, v in jitter.items()},
        "dice_by_box_padding": {k: float(np.mean(v)) for k, v in padded.items()},
    }
