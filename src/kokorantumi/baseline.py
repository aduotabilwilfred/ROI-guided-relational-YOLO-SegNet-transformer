"""Plain YOLOv8s-seg on the same folds, scored by the same code.

Gives the reference for "does our model beat the off-the-shelf one?". The
labels, split, test images and metrics are ours; the model and its augmentation
(mosaic, colour, flip) are Ultralytics' defaults.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from . import engine, metrics
from .config import Config
from .data import Letterbox, load_example, load_split, targets

NAME = "yolov8s_seg"
YOLO_WEIGHTS = {"yolov8s_seg": "yolov8s-seg.pt", "yolo11s_seg": "yolo11s-seg.pt"}


def folder_name(imgsz: int = 0, variant: str = NAME) -> str:
    """The default size keeps the plain name; others say their size."""
    return f"{variant}_{imgsz}" if imgsz else variant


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
    data_dir: Path, out_dir: Path, fold: int, cfg: Config, args, variant: str = NAME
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
    start = next(w for name, w in YOLO_WEIGHTS.items() if variant.startswith(name))
    YOLO(start).train(
        data=str(description),
        epochs=args.baseline_epochs,
        imgsz=args.imgsz or cfg.image_size,
        batch=cfg.batch_size,
        workers=cfg.workers,
        seed=cfg.seed + fold,
        device=0 if args.device.startswith("cuda") else "cpu",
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


def rows_at(
    data_dir: Path, out_dir: Path, fold: int, cfg: Config, args, part: str, grid
) -> tuple[dict, list]:
    """One pass over the images, then rows for every confidence in `grid`:
    {(conf, tag): rows}, tag "" for the top-1 box like ours, "_all" for every
    confident box. Also the detections, which do not depend on the confidence."""
    from ultralytics import YOLO

    model = YOLO(str(out_dir / "train" / "weights" / "best.pt"))
    size = cfg.image_size
    variants = {(conf, tag): [] for conf in grid for tag in ("", "_all")}
    detections = []
    for record in load_split(data_dir, fold, cfg)[part]:
        _, truth_polygons = load_example(record, size)
        truth, boxes = targets(truth_polygons, size)
        height, width = cv2.imread(record["image_path"], 0).shape
        letterbox = Letterbox.build(height, width, size)
        result = model.predict(
            record["image_path"],
            imgsz=args.imgsz or size,
            conf=0.001,
            iou=cfg.nms_iou,
            device=0 if args.device.startswith("cuda") else "cpu",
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
        detections.append({"boxes": corners, "scores": scores[order], "truth": boxes})
        for (conf, tag), rows in variants.items():
            keep = [k for k, s in enumerate(scores[order]) if s >= conf]
            if not tag:
                keep = keep[: cfg.max_rois]
            predicted = _mask([shapes[k] for k in keep if len(shapes[k]) > 2], size)
            rows.append(
                {
                    "name": Path(record["image_path"]).name,
                    "has_tumour": bool(len(boxes)),
                    "probability": float(scores.max()) if len(scores) else 0.0,
                    **metrics.overlap(predicted, truth),
                    "hd95": metrics.hd95(predicted, truth),
                }
            )
    return variants, detections


def score(data_dir: Path, out_dir: Path, fold: int, cfg: Config, args) -> dict:
    """Test the best weights; write rows in the format `compare` reads."""
    variants, detections = rows_at(
        data_dir, out_dir, fold, cfg, args, "test", (cfg.conf,)
    )
    (out_dir / "filter.json").write_text("null")
    result = {}
    for (_, tag), rows in variants.items():
        (out_dir / f"predictions{tag}.json").write_text(json.dumps(rows))
        result[tag or "top1"] = engine.report(rows, detections)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    return result
