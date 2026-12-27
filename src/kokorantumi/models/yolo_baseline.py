"""Plain YOLOv8s-seg on the same split, scored by the same code.

Gives the reference for "does our model beat the off-the-shelf one?". The
labels, split, test images and metrics are ours; the model and its augmentation
(mosaic, colour, flip) are Ultralytics' defaults.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from ..config import Config
from ..data.dataset import load_example, load_split, targets
from ..data.labels import Letterbox
from ..evaluation import metrics


def build_dataset(data_dir: Path, fold: int, cfg: Config, folder: Path) -> Path:
    """Links this fold's images and labels in the layout Ultralytics expects."""
    split = load_split(data_dir, fold, cfg)
    for role, records in split.items():
        for kind in ("images", "labels"):
            (folder / kind / role).mkdir(parents=True, exist_ok=True)
        for record in records:
            image, label = Path(record["image_path"]), Path(record["label_path"])
            for source, kind in ((image, "images"), (label, "labels")):
                link = folder / kind / role / source.name
                if not link.exists():
                    os.symlink(source, link)
    description = {
        "path": str(folder.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "tumour"},
    }
    (folder / "dataset.yaml").write_text(yaml.safe_dump(description))
    return folder / "dataset.yaml"


def train(
    data_dir: Path,
    out_dir: Path,
    fold: int,
    cfg: Config,
    device: str,
    weights: str,
    epochs: int,
) -> Path:
    from ultralytics import YOLO

    description = build_dataset(data_dir, fold, cfg, out_dir / "dataset")
    last = out_dir / "train" / "weights" / "last.pt"
    best = out_dir / "train" / "weights" / "best.pt"
    if last.exists():
        finished = torch.load(last, map_location="cpu", weights_only=False)["epoch"]
        if finished == -1:  # Ultralytics marks a completed run this way
            return best
        YOLO(str(last)).train(resume=True)
        return best
    YOLO(weights).train(
        data=str(description),
        epochs=epochs,
        imgsz=cfg.image_size,
        batch=cfg.batch_size,
        workers=cfg.workers,
        seed=cfg.seed + fold,
        device=0 if device.startswith("cuda") else "cpu",
        project=str(out_dir.resolve()),
        name="train",
        exist_ok=True,
        plots=False,
    )
    return best


def _mask(polygons, size: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    for points in polygons:
        cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 1)
    return mask


def predictions(
    data_dir: Path, out_dir: Path, fold: int, cfg: Config, device: str, part: str
):
    """For every image: its record, the true mask and boxes, and YOLO's boxes,
    scores and outlines, best first, on our canvas."""
    from ultralytics import YOLO

    model = YOLO(str(out_dir / "train" / "weights" / "best.pt"))
    size = cfg.image_size
    for record in load_split(data_dir, fold, cfg)[part]:
        _, truth_polygons = load_example(record, size)
        truth, boxes = targets(truth_polygons, size)
        height, width = cv2.imread(record["image_path"], 0).shape
        letterbox = Letterbox.build(height, width, size)
        result = model.predict(
            record["image_path"],
            imgsz=size,
            conf=0.001,
            iou=cfg.nms_iou,
            device=0 if device.startswith("cuda") else "cpu",
            verbose=False,
        )[0]
        scores = result.boxes.conf.cpu().numpy() if len(result.boxes) else np.zeros(0)
        order = np.argsort(-scores)
        polygons = result.masks.xyn if result.masks is not None else []
        shapes = [np.array(letterbox.apply_points(polygons[k].tolist())) for k in order]
        corners = (
            np.array(
                [
                    letterbox.apply_points(b.reshape(2, 2).tolist())
                    for b in (result.boxes.xyxyn.cpu().numpy()[order])
                ]
            ).reshape(-1, 4)
            if len(order)
            else np.zeros((0, 4))
        )
        yield record, truth, boxes, corners, scores[order], shapes


def rows_at(
    data_dir: Path,
    out_dir: Path,
    fold: int,
    cfg: Config,
    device: str,
    part: str,
    grid,
) -> tuple[dict, list]:
    """One pass over the images, then {confidence: rows} for every confidence
    in `grid`, keeping the best `max_rois` boxes like our model. Also the
    detections, which do not depend on the confidence."""
    by_conf = {conf: [] for conf in grid}
    detections = []
    for record, truth, boxes, corners, scores, shapes in predictions(
        data_dir, out_dir, fold, cfg, device, part
    ):
        detections.append({"boxes": corners, "scores": scores, "truth": boxes})
        for conf, rows in by_conf.items():
            keep = [k for k, s in enumerate(scores) if s >= conf]
            keep = keep[: cfg.max_rois]
            predicted = _mask(
                [shapes[k] for k in keep if len(shapes[k]) > 2], cfg.image_size
            )
            rows.append(
                {
                    "name": Path(record["image_path"]).name,
                    "has_tumour": bool(len(boxes)),
                    "probability": float(scores.max()) if len(scores) else 0.0,
                    **metrics.overlap(predicted, truth),
                    "hd95": metrics.hd95(predicted, truth),
                }
            )
    return by_conf, detections
