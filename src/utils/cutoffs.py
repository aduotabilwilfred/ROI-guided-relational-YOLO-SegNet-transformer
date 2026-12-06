"""
Decision cut-offs for the head's probability maps, tuned on validation.

A cut-off is (threshold, min_area): pixels with probability > threshold
form the mask, then connected components (8-connected) smaller than
min_area pixels are removed. The default (0.5, 0) is the plain 0.5
threshold. The paper does not specify any post-processing; this is
standard tuning of the decision rule on the validation split only.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_CUTOFF = (0.5, 0)
THRESHOLDS = tuple(round(t, 2) for t in np.arange(0.30, 0.901, 0.05))
MIN_AREAS = (0, 20, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000)


def _components(binary: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Areas and ground-truth overlaps of the foreground components."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), connectivity=8
    )
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.int64)
    overlap = np.bincount(labels[gt], minlength=n)[1:].astype(np.int64)
    return areas, overlap


def apply_cutoff(prob: np.ndarray, threshold: float, min_area: int) -> np.ndarray:
    """Binary mask from a (H, W) probability map under one cut-off."""
    binary = prob > threshold
    if min_area <= 0 or not binary.any():
        return binary
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), connectivity=8
    )
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[labels]


@dataclass
class CutoffGrid:
    """
    Pooled Dice of every (threshold, min_area) pair, accumulated batch by
    batch so no probability maps need to be kept.
    """

    thresholds: tuple = THRESHOLDS
    min_areas: tuple = MIN_AREAS

    def __post_init__(self):
        shape = (len(self.thresholds), len(self.min_areas))
        self.inter = np.zeros(shape, np.int64)
        self.pred = np.zeros(shape, np.int64)
        self.gt = 0
        self.images = 0

    def add(self, probs: np.ndarray, gts: np.ndarray) -> None:
        """probs: (B, H, W) float probabilities; gts: (B, H, W) bool masks."""
        for prob, gt in zip(probs, gts):
            self.gt += int(gt.sum())
            self.images += 1
            for ti, t in enumerate(self.thresholds):
                areas, overlap = _components(prob > t, gt)
                for ai, a in enumerate(self.min_areas):
                    keep = areas >= a
                    self.pred[ti, ai] += int(areas[keep].sum())
                    self.inter[ti, ai] += int(overlap[keep].sum())

    def dice(self) -> np.ndarray:
        denom = self.pred + self.gt
        return np.where(denom > 0, 2.0 * self.inter / np.maximum(denom, 1), 0.0)

    def best(self) -> dict:
        """
        The pair with the highest pooled Dice. Ties go to the smaller
        min_area, then to the threshold closest to 0.5 (the least change
        from the default rule).
        """
        d = self.dice()
        order = sorted(
            (
                (-d[ti, ai], a, abs(t - 0.5), ti, ai)
                for ti, t in enumerate(self.thresholds)
                for ai, a in enumerate(self.min_areas)
            )
        )
        _, _, _, ti, ai = order[0]
        di = self.thresholds.index(DEFAULT_CUTOFF[0])
        da = self.min_areas.index(DEFAULT_CUTOFF[1])
        return {
            "threshold": float(self.thresholds[ti]),
            "min_area": int(self.min_areas[ai]),
            "val_dice_tuned": float(d[ti, ai]),
            "val_dice_default": float(d[di, da]),
            "val_images": self.images,
        }
