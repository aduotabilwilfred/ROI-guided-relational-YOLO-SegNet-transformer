"""Run a model over a set of X-rays and score every image."""

from __future__ import annotations

import numpy as np
import torch

from ..data.dataset import Radiographs, loader
from . import metrics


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
