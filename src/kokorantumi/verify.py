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
