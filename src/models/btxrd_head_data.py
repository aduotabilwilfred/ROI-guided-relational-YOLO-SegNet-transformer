"""Strict, uncached materialized polygon masks and streaming segmentation metrics."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def polygon_mask(path: Path, size: int = 512) -> np.ndarray:
    """Union genuine polygon vertices; missing labels are errors, never background."""
    mask = np.zeros((size, size), np.uint8)
    for line in path.read_text(encoding='utf-8').splitlines():
        parts = line.split()
        if not parts:
            continue
        points = np.asarray([float(v) for v in parts[1:]], dtype=np.float64)
        if parts[0] != '0' or points.size < 6 or points.size % 2 or not np.isfinite(points).all():
            raise ValueError(f'Invalid tumour polygon: {path}')
        points = points.reshape(-1, 2)
        if np.any((points < 0) | (points > 1)):
            raise ValueError(f'Out-of-frame polygon: {path}')
        # Same convention for all head and native-YOLO union-mask metrics.
        cv2.fillPoly(mask, [(points * size).astype(np.int32)], 1)
    return mask


def rgb_tensor(bgr: np.ndarray) -> torch.Tensor:
    """One FP32 allocation; same RGB/255 tensor Ultralytics builds from PNGs."""
    rgb = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)
    rgb /= np.float32(255)
    return torch.from_numpy(rgb)


class PolygonDataset(Dataset):
    def __init__(self, fold: Path, role: str, stems: list[str] | None = None, size=512):
        if role not in {'train', 'val'}:
            raise ValueError('This preparation workflow never loads test data')
        self.folder, self.size, self.role = fold / role, size, role
        available = {p.stem: p for p in (self.folder / 'images').glob('*.png')}
        names = sorted(available) if stems is None else stems
        if len(names) != len(set(names)) or any(n not in available for n in names):
            raise ValueError('Duplicate/unknown subset identifiers')
        self.paths = [available[n] for n in names]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.shape != (self.size, self.size, 3):
            raise ValueError(f'Expected already-letterboxed {self.size}px image: {path}')
        target = polygon_mask(self.folder / 'labels' / (path.stem + '.txt'), self.size)
        return dict(image=rgb_tensor(image), mask=torch.from_numpy(target.copy()).unsqueeze(0).float(), stem=path.stem)


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else None


class SegmentationMetrics:
    """Integer streaming statistics; no tensors/arrays retained between samples.

    Empty/empty per-image Dice and IoU are UNDEFINED (None), not 1. Positive
    means ground truth has at least one pixel. Primary selection is positive
    mean per-image Dice; pooled overlaps and background FP are also explicit.
    """
    def __init__(self):
        self.groups = {name: dict(images=0, tp=0, fp=0, fn=0, tn=0,
            dice_sum=0., iou_sum=0., defined_images=0, empty_pairs=0,
            predicted_nonempty_images=0, gt_pixels=0, predicted_pixels=0)
            for name in ('all', 'positive', 'background')}

    def update(self, predicted: torch.Tensor, target: torch.Tensor):
        if predicted.shape != target.shape or predicted.ndim != 4 or predicted.shape[1] != 1:
            raise ValueError('Expected equal BCHW binary masks with one channel')
        if not torch.isfinite(target).all() or not torch.all((target == 0) | (target == 1)):
            raise ValueError('Ground truth must be finite and binary')
        if not torch.all((predicted == 0) | (predicted == 1)):
            raise ValueError('Threshold predictions before metric calculation')
        for pred, gt in zip(predicted.bool(), target.bool()):
            tp = int((pred & gt).sum().item())
            fp = int((pred & ~gt).sum().item())
            fn = int((~pred & gt).sum().item())
            tn = pred.numel() - tp - fp - fn
            dice, iou = safe_ratio(2 * tp, 2 * tp + fp + fn), safe_ratio(tp, tp + fp + fn)
            for name in ('all', 'positive' if tp + fn else 'background'):
                g = self.groups[name]
                g['images'] += 1
                for key, value in (('tp', tp), ('fp', fp), ('fn', fn), ('tn', tn)):
                    g[key] += value
                g['predicted_nonempty_images'] += int(tp + fp > 0)
                g['gt_pixels'] += tp + fn
                g['predicted_pixels'] += tp + fp
                if dice is None:
                    g['empty_pairs'] += 1
                else:
                    g['defined_images'] += 1
                    g['dice_sum'] += dice
                    g['iou_sum'] += iou

    def compute(self):
        result = {}
        for name, g in self.groups.items():
            tp, fp, fn, tn = (g[k] for k in ('tp', 'fp', 'fn', 'tn'))
            result[name] = dict(g, pooled_dice=safe_ratio(2*tp, 2*tp+fp+fn),
                pooled_iou=safe_ratio(tp, tp+fp+fn), precision=safe_ratio(tp, tp+fp),
                recall=safe_ratio(tp, tp+fn), f1=safe_ratio(2*tp, 2*tp+fp+fn),
                mean_dice=safe_ratio(g['dice_sum'], g['defined_images']),
                mean_iou=safe_ratio(g['iou_sum'], g['defined_images']),
                predicted_nonempty_rate=safe_ratio(g['predicted_nonempty_images'], g['images']),
                pixel_false_positive_rate=safe_ratio(fp, fp+tn))
        return result


def selection_score(metrics):
    score = metrics['positive']['mean_dice']
    if score is None or metrics['positive']['images'] == 0:
        raise ValueError('Validation selection requires tumour-positive images')
    return float(score)
