"""BTXRD (Kaggle raw layout: images/, Annotations/, dataset.csv) to folds.

Masks are filled from the traced polygons; rectangles in the annotations are
ignored. Each polygon is one lesion and gives one box. BTXRD has no patient ID,
so near-identical images (perceptual hash) are kept in the same fold.
"""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from data.make_folds import assign_folds, assign_holdout, cv_roles, fold_summary
from data.osgdf_preprocessing import apply_sg_filter
from data.prepare_btxrd import convert, print_report
from data.prepare_dataset import Letterbox, parse_label_file

from .config import Config

HASH_DISTANCE = 6


def perceptual_hash(path: Path) -> np.ndarray:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit(f"cannot read {path}")
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(small.astype(np.float32))[:8, :8].flatten()
    return low > np.median(low[1:])


def cluster_near_duplicates(hashes: np.ndarray, distance: int) -> list[int]:
    """Union-find over images whose hashes differ in at most `distance` bits."""
    parent = list(range(len(hashes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(hashes) - 1):
        close = np.flatnonzero((hashes[i + 1 :] != hashes[i]).sum(axis=1) <= distance)
        for j in close + i + 1:
            parent[find(int(j))] = find(i)
    return [find(i) for i in range(len(hashes))]


def check_tumour_flags(raw_dir: Path, labels: Path) -> None:
    """Stop if dataset.csv says tumour but no polygon was found."""
    with (raw_dir / "dataset.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    missing = []
    for row in rows:
        label = labels / f"{Path(row['image_id']).stem}.txt"
        if row.get("tumor") == "1" and label.exists() and not label.read_text().strip():
            missing.append(row["image_id"])
    if missing:
        raise SystemExit(
            f"{len(missing)} images are flagged as tumour but have no polygon, "
            f"e.g. {missing[:5]}. Fix or remove them before training."
        )


HOLDOUT = 5  # "fold" number of the one-off 70/15/15 split, after folds 0-4


def prepare(raw_dir: Path, out_dir: Path, cfg: Config, overlays: int = 24) -> None:
    converted = out_dir / "yolo"
    if converted.exists():
        shutil.rmtree(converted)
    print_report(convert(raw_dir, converted, "train"))
    images_dir, labels_dir = converted / "train/images", converted / "train/labels"
    check_tumour_flags(raw_dir, labels_dir)

    paths = sorted(p for p in images_dir.iterdir() if p.is_file())
    hashes = np.stack([perceptual_hash(p) for p in paths])
    clusters = cluster_near_duplicates(hashes, HASH_DISTANCE)
    largest = max(Counter(clusters).values())
    if largest > 0.05 * len(paths):
        raise SystemExit(
            f"one near-duplicate cluster holds {largest} images; lower HASH_DISTANCE"
        )

    with (converted / "metadata.csv").open(newline="") as handle:
        centre = {r["image_id"]: r["center"] for r in csv.DictReader(handle)}
    records = [
        {
            "image_path": str(p.resolve()),
            "label_path": str((labels_dir / f"{p.stem}.txt").resolve()),
            "source_id": str(cluster),
            "has_tumour": bool((labels_dir / f"{p.stem}.txt").read_text().strip()),
            "center": centre.get(p.name, ""),
        }
        for p, cluster in zip(paths, clusters)
    ]
    assign_folds(records, cfg.n_folds, cfg.seed)
    assign_holdout(records, cfg.seed + 1000)  # separate draw: folds stay as they were
    (out_dir / "manifest.json").write_text(json.dumps(records))
    summary = {
        "folds": fold_summary(records, cfg.n_folds),
        "holdout": {
            part: {
                "images": sum(r["holdout"] == part for r in records),
                "tumour": sum(
                    r["holdout"] == part and r["has_tumour"] for r in records
                ),
            }
            for part in ("train", "val", "test")
        },
        "clusters": len(set(clusters)),
        "largest_cluster": largest,
    }
    (out_dir / "folds.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    write_overlays(records, out_dir / "overlays", cfg, overlays)


def load_split(out_dir: Path, fold: int, cfg: Config) -> dict[str, list[dict]]:
    records = json.loads((out_dir / "manifest.json").read_text())
    split = {"train": [], "val": [], "test": []}
    if fold == HOLDOUT:
        for record in records:
            split[record["holdout"]].append(record)
        return split
    roles = cv_roles(fold, cfg.n_folds)
    for record in records:
        split[roles[record["fold"]]].append(record)
    return split


def load_example(record: dict, size: int):
    """Letterboxed grayscale in [0, 1] and one polygon (pixels) per lesion."""
    gray = cv2.imread(record["image_path"], cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit(f"cannot read {record['image_path']}")
    height, width = gray.shape
    box = Letterbox.build(height, width, size)
    parsed = parse_label_file(Path(record["label_path"]), height, width)
    if not parsed.ok:
        raise SystemExit(f"{record['label_path']}: {parsed.errors}")
    polygons = [np.array(box.apply_points(a.points)) for a in parsed.annotations]
    return box.apply_image(gray).astype(np.float32) / 255.0, polygons


def augment(image, polygons, rng):
    """Rotation, zoom, flip (image and polygons together) and contrast."""
    size = image.shape[0]
    matrix = cv2.getRotationMatrix2D(
        (size / 2, size / 2), rng.uniform(-15, 15), rng.uniform(0.9, 1.1)
    )
    image = cv2.warpAffine(image, matrix, (size, size))
    polygons = [p @ matrix[:, :2].T + matrix[:, 2] for p in polygons]
    if rng.random() < 0.5:
        image = image[:, ::-1]
        polygons = [np.c_[size - p[:, 0], p[:, 1]] for p in polygons]
    mean = image.mean()
    image = np.clip((image - mean) * rng.uniform(0.8, 1.2) + mean, 0, 1)
    return image.astype(np.float32), polygons


def mosaic(parts, rng, min_visible: float = 0.4):
    """Four images on one canvas, then a random crop resized back to full size.

    A tumour is kept only if at least `min_visible` of its box survives the
    crop; the crop is never smaller than one original image, so no tumour is
    shrunk below half its size."""
    size = parts[0][0].shape[0]
    canvas = np.zeros((2 * size, 2 * size), dtype=np.float32)
    polygons = []
    for k, (image, shapes) in enumerate(parts):
        dx, dy = (k % 2) * size, (k // 2) * size
        canvas[dy : dy + size, dx : dx + size] = image
        polygons += [p + (dx, dy) for p in shapes]
    side = int(rng.uniform(size, 2 * size))
    x0, y0 = (int(rng.integers(0, 2 * size - side + 1)) for _ in range(2))
    scale = size / side
    crop = cv2.resize(
        canvas[y0 : y0 + side, x0 : x0 + side],
        (size, size),
        interpolation=cv2.INTER_AREA,
    )
    kept = []
    for points in polygons:
        moved = (points - (x0, y0)) * scale
        full = np.ptp(moved, axis=0).prod()
        clipped = np.clip(moved, 0, size)
        if full > 0 and np.ptp(clipped, axis=0).prod() / full >= min_visible:
            kept.append(clipped)
    return crop, kept


def targets(polygons, size: int):
    mask = np.zeros((size, size), dtype=np.uint8)
    boxes = []
    for points in polygons:
        cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 1)
        x1, y1 = np.clip(points.min(axis=0), 0, size)
        x2, y2 = np.clip(points.max(axis=0), 0, size)
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            boxes.append((x1, y1, x2, y2))
    return mask, np.array(boxes, dtype=np.float32).reshape(-1, 4)


class Radiographs(Dataset):
    def __init__(self, records, cfg: Config, sg: dict | None, train: bool = False):
        self.records, self.cfg, self.sg, self.train = records, cfg, sg, train
        self.mosaic = 0.0  # set by the training loop for the detector stage

    def __len__(self):
        return len(self.records)

    def _load(self, record):
        image, polygons = load_example(record, self.cfg.image_size)
        if self.sg is not None:
            image = apply_sg_filter(
                image, self.sg["window"], self.sg["order"], self.sg["mode"]
            )
            image = image.astype(np.float32)
        return image, polygons

    def __getitem__(self, index):
        record = self.records[index]
        image, polygons = self._load(record)
        if self.train:
            rng = np.random.default_rng(int(torch.randint(2**31, (1,))))
            if rng.random() < self.mosaic:
                others = rng.integers(0, len(self.records), 3)
                parts = [(image, polygons)] + [
                    self._load(self.records[i]) for i in others
                ]
                order = rng.permutation(4)
                image, polygons = mosaic([parts[i] for i in order], rng)
            image, polygons = augment(image, polygons, rng)
        mask, boxes = targets(polygons, self.cfg.image_size)
        return {
            "image": torch.from_numpy(np.repeat(image[None], 3, axis=0).copy()),
            "mask": torch.from_numpy(mask[None]).float(),
            "boxes": torch.from_numpy(boxes),
            "name": Path(record["image_path"]).name,
        }


def collate(batch):
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
        "boxes": [b["boxes"] for b in batch],
        "name": [b["name"] for b in batch],
    }


def write_overlays(records, out_dir: Path, cfg: Config, count: int) -> None:
    """Draw mask outlines and boxes so the labels can be checked by eye."""
    out_dir.mkdir(parents=True, exist_ok=True)
    positive = [r for r in records if r["has_tumour"]]
    step = max(1, len(positive) // max(1, count))
    for record in positive[::step][:count]:
        image, polygons = load_example(record, cfg.image_size)
        mask, boxes = targets(polygons, cfg.image_size)
        canvas = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        edges, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, edges, -1, (0, 0, 255), 2)
        for x1, y1, x2, y2 in boxes.astype(int).tolist():
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 1)
        cv2.imwrite(str(out_dir / f"{Path(record['image_path']).stem}.png"), canvas)
