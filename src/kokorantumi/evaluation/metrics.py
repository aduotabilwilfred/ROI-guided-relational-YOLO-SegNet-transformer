"""Metrics with tumour as the positive class, computed in one place."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def ratio(a, b):
    return float(a / b) if b else 0.0


def confusion_metrics(tp: int, tn: int, fp: int, fn: int) -> dict:
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": ratio(tp + tn, tp + tn + fp + fn),
        "precision": precision,
        "recall": recall,
        "specificity": ratio(tn, tn + fp),
        "f1": ratio(2 * precision * recall, precision + recall),  # Eq. 30, fixed
    }


def auc(labels, scores) -> float:
    """Area under the ROC curve from average ranks (ties count half)."""
    labels, scores = np.asarray(labels, bool), np.asarray(scores, float)
    positives, negatives = labels.sum(), (~labels).sum()
    if not positives or not negatives:
        return float("nan")
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return float(
        (ranks[labels].sum() - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


def overlap(predicted: np.ndarray, truth: np.ndarray) -> dict:
    predicted, truth = predicted.astype(bool), truth.astype(bool)
    inter = int((predicted & truth).sum())
    total = int(predicted.sum() + truth.sum())
    union = total - inter
    dice = ratio(2 * inter, total) if total else 1.0
    jaccard = ratio(inter, union) if union else 1.0
    assert jaccard <= dice + 1e-12  # impossible otherwise (the paper reports it)
    return {
        "inter": inter,
        "total": total,
        "dice": dice,
        "jaccard": jaccard,
        "predicted_pixels": int(predicted.sum()),
    }


def hd95(predicted: np.ndarray, truth: np.ndarray) -> float:
    """95th percentile symmetric boundary distance in pixels; nan if either is empty."""
    predicted, truth = predicted.astype(bool), truth.astype(bool)
    if not predicted.any() or not truth.any():
        return float("nan")
    a = predicted & ~ndimage.binary_erosion(predicted)
    b = truth & ~ndimage.binary_erosion(truth)
    to_b = ndimage.distance_transform_edt(~b)[a]
    to_a = ndimage.distance_transform_edt(~a)[b]
    return float(np.percentile(np.concatenate([to_b, to_a]), 95))


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(high - low, 0, None).prod(axis=2)
    areas = (a[:, 2:] - a[:, :2]).prod(1)[:, None] + (b[:, 2:] - b[:, :2]).prod(1)[None]
    return inter / np.clip(areas - inter, 1e-9, None)


def average_precision(images: list[dict], threshold: float) -> float:
    """Single-class box AP (all-point interpolation)."""
    total = sum(len(i["truth"]) for i in images)
    scored = []
    for image in images:
        taken = np.zeros(len(image["truth"]), bool)
        for k in np.argsort(-image["scores"]):
            hit = False
            if len(taken):
                ious = box_iou(image["boxes"][k : k + 1], image["truth"])[0]
                ious[taken] = -1
                best = int(ious.argmax())
                if ious[best] >= threshold:
                    taken[best] = hit = True
            scored.append((image["scores"][k], hit))
    if not total or not scored:
        return 0.0
    hits = np.array([h for _, h in sorted(scored, key=lambda s: -s[0])])
    recall = np.cumsum(hits) / total
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))


def bootstrap(values, statistic, rounds: int = 1000, seed: int = 0):
    """95% interval of statistic(values) under resampling of images."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    samples = [
        statistic(values[rng.integers(0, len(values), len(values))])
        for _ in range(rounds)
    ]
    return [float(np.nanpercentile(samples, q)) for q in (2.5, 97.5)]


def summarise(rows: list[dict]) -> dict:
    """rows: one dict per image, as written by predict.evaluate."""
    truth = np.array([r["has_tumour"] for r in rows], bool)
    called = np.array([r["probability"] >= 0.5 for r in rows], bool)
    result = confusion_metrics(
        int((truth & called).sum()),
        int((~truth & ~called).sum()),
        int((~truth & called).sum()),
        int((truth & ~called).sum()),
    )
    result["auc"] = auc(truth, [r["probability"] for r in rows])
    result["accuracy_ci95"] = bootstrap(truth == called, np.mean)
    positives = [r for r in rows if r["has_tumour"]]
    negatives = [r for r in rows if not r["has_tumour"]]
    dice = [r["dice"] for r in positives]
    distances = [r["hd95"] for r in positives if r["hd95"] == r["hd95"]]
    result.update(
        {
            "dice_per_image": float(np.mean(dice)) if dice else 0.0,
            "dice_ci95": bootstrap(dice, np.mean) if dice else None,
            "jaccard_per_image": (
                float(np.mean([r["jaccard"] for r in positives])) if positives else 0.0
            ),
            "dice_pooled": ratio(
                2 * sum(r["inter"] for r in rows), sum(r["total"] for r in rows)
            ),
            "false_mask_rate": ratio(
                sum(r["predicted_pixels"] > 0 for r in negatives), len(negatives)
            ),
            "hd95": float(np.mean(distances)) if distances else None,
            "hd95_images": len(distances),
        }
    )
    return result
