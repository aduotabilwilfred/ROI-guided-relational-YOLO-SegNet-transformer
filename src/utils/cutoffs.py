"""
Decision cut-offs for the head's probability maps, tuned on validation.

A cut-off is (threshold, min_area, gate_conf): pixels with probability >
threshold form the mask, connected components (8-connected) smaller than
min_area pixels are removed, and, with gate_conf > 0, only components that
touch a detector box of confidence >= gate_conf are kept (a local gate: the
box scaled by GATE_DILATION about its centre, like the head's context ring).
The gate lets the detector decide where a tumour is present and the head
draw its outline. The default (0.5, 0, 0) is the plain 0.5 threshold. The
paper does not specify any post-processing; this is tuning of the decision
rule on the validation split only.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_CUTOFF = (0.5, 0, 0.0)
THRESHOLDS = tuple(round(t, 2) for t in np.arange(0.30, 0.901, 0.05))
MIN_AREAS = (0, 20, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000)
# Local-gate confidences; 0 = no gate. The detector is run down to the
# lowest non-zero one when the gate is tuned or applied.
GATE_CONFS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
GATE_MIN_CONF = min(c for c in GATE_CONFS if c > 0)
GATE_DILATION = 1.5


def _box_region(box, size: int) -> np.ndarray:
    """Bool (size, size) region of one normalised xyxy box scaled by GATE_DILATION."""
    x0, y0, x1, y1 = (float(v) for v in box)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = (x1 - x0) / 2 * GATE_DILATION, (y1 - y0) / 2 * GATE_DILATION
    c0, c1 = int(max(cx - hw, 0) * size), int(np.ceil(min(cx + hw, 1) * size))
    r0, r1 = int(max(cy - hh, 0) * size), int(np.ceil(min(cy + hh, 1) * size))
    m = np.zeros((size, size), bool)
    m[r0:r1, c0:c1] = True
    return m


def _component_gate_scores(labels: np.ndarray, k: int, boxes, scores) -> np.ndarray:
    """Per component (1..k-1): highest confidence of a box region touching it, else 0."""
    best = np.zeros(k - 1)
    if boxes is None:
        return best
    for box, s in zip(boxes, scores):
        touched = np.unique(labels[_box_region(box, labels.shape[0])])
        touched = touched[touched > 0] - 1
        best[touched] = np.maximum(best[touched], float(s))
    return best


def apply_cutoff(
    prob: np.ndarray,
    threshold: float,
    min_area: int,
    gate_conf: float = 0.0,
    boxes=None,
    scores=None,
) -> np.ndarray:
    """
    Binary mask from a (H, W) probability map under one cut-off.

    boxes/scores: the image's detector boxes (normalised xyxy) and
    confidences, needed when gate_conf > 0.
    """
    binary = prob > threshold
    if (min_area <= 0 and gate_conf <= 0) or not binary.any():
        return binary
    k, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), connectivity=8
    )
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    if gate_conf > 0:
        keep[1:] &= _component_gate_scores(labels, k, boxes, scores) >= gate_conf
    keep[0] = False
    return keep[labels]


@dataclass
class CutoffGrid:
    """
    Pooled Dice of every (gate_conf, threshold, min_area) cut-off,
    accumulated batch by batch so no probability maps need to be kept.
    """

    thresholds: tuple = THRESHOLDS
    min_areas: tuple = MIN_AREAS
    gate_confs: tuple = GATE_CONFS

    def __post_init__(self):
        shape = (len(self.gate_confs), len(self.thresholds), len(self.min_areas))
        self.inter = np.zeros(shape, np.int64)
        self.pred = np.zeros(shape, np.int64)
        self.gt = 0
        self.images = 0

    def add(self, probs: np.ndarray, gts: np.ndarray, boxes=None, scores=None) -> None:
        """
        probs: (B, H, W) float probabilities; gts: (B, H, W) bool masks;
        boxes/scores: per image detector boxes (normalised xyxy) and
        confidences, run down to GATE_MIN_CONF. Without them only the
        ungated cut-offs (gate_conf 0) score anything.
        """
        confs = np.array(self.gate_confs)[:, None]
        areas_grid = np.array(self.min_areas)[:, None]
        for i, (prob, gt) in enumerate(zip(probs, gts)):
            self.gt += int(gt.sum())
            self.images += 1
            b = None if boxes is None else boxes[i]
            s = None if scores is None else scores[i]
            for ti, t in enumerate(self.thresholds):
                k, labels, stats, _ = cv2.connectedComponentsWithStats(
                    (prob > t).astype(np.uint8), connectivity=8
                )
                if k <= 1:
                    continue
                areas = stats[1:, cv2.CC_STAT_AREA].astype(np.int64)
                overlap = np.bincount(labels[gt], minlength=k)[1:].astype(np.int64)
                gate = _component_gate_scores(labels, k, b, s)
                ok = (gate[None, :] >= confs) | (confs == 0)  # (C, comps)
                keep = ok[:, None, :] & (areas[None, :] >= areas_grid)[None]  # (C, A, comps)
                self.pred[:, ti, :] += (keep * areas).sum(-1)
                self.inter[:, ti, :] += (keep * overlap).sum(-1)

    def dice(self) -> np.ndarray:
        denom = self.pred + self.gt
        return np.where(denom > 0, 2.0 * self.inter / np.maximum(denom, 1), 0.0)

    def best(self) -> dict:
        """
        The cut-off with the highest pooled Dice. Ties go to the smaller
        min_area, then the threshold closest to 0.5, then the lower gate
        confidence (the least change from the default rule).
        """
        d = self.dice()
        order = sorted(
            (
                (-d[ci, ti, ai], a, abs(t - 0.5), c, ci, ti, ai)
                for ci, c in enumerate(self.gate_confs)
                for ti, t in enumerate(self.thresholds)
                for ai, a in enumerate(self.min_areas)
            )
        )
        *_, ci, ti, ai = order[0]
        dc = self.gate_confs.index(DEFAULT_CUTOFF[2])
        di = self.thresholds.index(DEFAULT_CUTOFF[0])
        da = self.min_areas.index(DEFAULT_CUTOFF[1])
        ungated = d[self.gate_confs.index(0.0)]
        ui, ua = np.unravel_index(np.argmax(ungated), ungated.shape)
        return {
            "threshold": float(self.thresholds[ti]),
            "min_area": int(self.min_areas[ai]),
            "gate_conf": float(self.gate_confs[ci]),
            "val_dice_tuned": float(d[ci, ti, ai]),
            "val_dice_default": float(d[dc, di, da]),
            "val_dice_best_ungated": float(ungated[ui, ua]),
            "val_images": self.images,
        }
