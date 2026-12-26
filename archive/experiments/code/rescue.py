"""Rescue tumour images the detector leaves without a box.

On the validation images about a fifth of tumours get no box above the
confidence cut-off and so score Dice 0. The detector still ranks candidate
boxes below the cut-off. The rule tested here: when the image classifier says
"tumour" but no box clears the cut-off, use the best weaker box(es) instead of
drawing nothing. It adds no parameters and needs no retraining.

Everything is decided on the validation images; the test images are scored
once, and only if the pre-set rule below adopts the change."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torchvision import ops

from . import metrics
from .config import Config
from .data import Radiographs, load_split
from .engine import evaluate, loader, mask_score, test_fold
from .model import Kokorantumi

PROB_GRID = (0.3, 0.5, 0.7, 0.9)
MIN_GRID = (0.001, 0.01, 0.05, 0.1)
K_GRID = (1, 2)
FALSE_MASK_RISE = 0.02  # pre-set: false masks on normal images may rise by at most this
IOU_BUCKETS = ((0.5, 1.01), (0.3, 0.5), (0.1, 0.3), (0.0, 0.1))


def _load(out_dir: Path, device: str, settings: dict | None = None):
    state = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg = Config.from_dict({**state["config"], **(settings or {}), "pretrained": ""})
    model = Kokorantumi(cfg).to(device).eval()
    model.load_state_dict(state["model"])
    return model, cfg, state["sg"]


def _buckets(values: list[float]) -> dict:
    return {
        f"iou_{low:.1f}_to_{min(high, 1.0):.1f}": sum(low <= v < high for v in values)
        for low, high in IOU_BUCKETS
    }


def _quantiles(values: list[float]) -> list[float] | None:
    return [float(q) for q in np.percentile(values, (10, 50, 90))] if values else None


def diagnose(data_dir: Path, out_dir: Path, fold: int, device: str) -> dict:
    """Validation images only. For tumour images with no box above the
    cut-off: is there a weaker box that overlaps the tumour, how high does the
    classifier rate the image, and what Dice would the best-scoring weak box
    give? For normal images: how often would the same rule draw a mask?"""
    model, cfg, sg = _load(out_dir, device)
    records = load_split(data_dir, fold, cfg)["val"]
    tumours = 0
    top_iou, best_iou, probability, top_score, dice_top = [], [], [], [], []
    no_candidate = 0
    normal_probability, normal_top_score = [], []
    for batch in loader(Radiographs(records, cfg, sg), cfg):
        images = batch["image"].to(device)
        results = model.predict(images)
        for i, result in enumerate(results):
            boxes, scores = result["boxes"].cpu(), result["scores"].cpu()
            truth_boxes = batch["boxes"][i]
            if not len(truth_boxes):
                normal_probability.append(result["probability"])
                if len(scores):
                    normal_top_score.append(float(scores[0]))
                continue
            tumours += 1
            if len(scores) and float(scores[0]) >= cfg.conf:
                continue  # already has a box
            probability.append(result["probability"])
            if not len(scores):
                no_candidate += 1
                top_iou.append(0.0)
                best_iou.append(0.0)
                dice_top.append(0.0)
                top_score.append(0.0)
                continue
            overlaps = ops.box_iou(boxes, truth_boxes)
            top_iou.append(float(overlaps[0].max()))
            best_iou.append(float(overlaps.max()))
            top_score.append(float(scores[0]))
            single = model.predict(images[i : i + 1], [boxes[:1].to(device)])
            truth = batch["mask"][i, 0].numpy()
            predicted = (single[0]["mask"] > 0.5).cpu().numpy()
            dice_top.append(metrics.overlap(predicted, truth)["dice"])
    cuts = (0.3, 0.5, 0.7, 0.9)
    result = {
        "part": "val",
        "tumour_images": tumours,
        "no_box_images": len(probability),
        "no_box": {
            "share_of_tumour_images": len(probability) / max(tumours, 1),
            "no_candidate_at_all": no_candidate,
            "best_scoring_candidate": _buckets(top_iou),
            "best_overlapping_candidate": _buckets(best_iou),
            "mean_dice_if_best_scoring_candidate_used": float(np.mean(dice_top))
            if dice_top
            else None,
            "classifier_probability_at_least": {
                str(c): sum(p >= c for p in probability) for c in cuts
            },
            "score_of_best_candidate_p10_p50_p90": _quantiles(top_score),
            "mean_dice_gain_if_used_when_probability_at_least": {
                str(c): float(
                    sum(d for d, p in zip(dice_top, probability) if p >= c)
                    / max(tumours, 1)
                )
                for c in cuts
            },
        },
        "normal": {
            "images": len(normal_probability),
            "classifier_probability_at_least": {
                str(c): sum(p >= c for p in normal_probability) for c in cuts
            },
            "score_of_best_candidate_p10_p50_p90": _quantiles(normal_top_score),
        },
    }
    (out_dir / "rescue_diagnostic.json").write_text(json.dumps(result, indent=2))
    return result


def _score(model, records, cfg, sg, device, **settings):
    model.cfg = Config.from_dict({**cfg.to_dict(), **settings})
    rows, _ = evaluate(model, records, model.cfg, sg, device, with_hd95=False)
    found = metrics.summarise(rows)
    return rows, {
        "score": mask_score(rows),
        "dice_on_tumours": found["dice_per_image"],
        "false_mask_rate": found["false_mask_rate"],
    }


def tune(
    data_dir: Path,
    out_dir: Path,
    fold: int,
    device: str,
    settings: dict | None = None,
    tag: str = "_rescue",
) -> dict:
    """Pick the rescue settings on the validation images, then apply a rule
    fixed in advance: adopt only if the paired Dice gain on the validation
    tumour images has a 95% interval above zero and false masks on normal
    images rise by no more than FALSE_MASK_RISE. Only then are the test images
    scored, once."""
    model, cfg, sg = _load(out_dir, device, settings)
    records = load_split(data_dir, fold, cfg)["val"]
    plain_rows, plain = _score(model, records, cfg, sg, device, rescue_prob=2.0)
    table, best = {}, None

    def tried(prob, low, k):
        nonlocal best
        rows, found = _score(
            model, records, cfg, sg, device,
            rescue_prob=prob, rescue_min=low, rescue_k=k,
        )  # fmt: skip
        key = f"prob{prob}_min{low}_k{k}"
        table[key] = found
        allowed = found["false_mask_rate"] <= plain["false_mask_rate"] + FALSE_MASK_RISE
        if allowed and (best is None or found["score"] > best["score"]):
            best = {**found, "prob": prob, "min": low, "k": k, "rows": rows}

    for prob in PROB_GRID:
        for low in MIN_GRID:
            tried(prob, low, 1)
    if best is not None:
        for k in K_GRID[1:]:
            tried(best["prob"], best["min"], k)
    decision = {"adopted": False, "reason": "no setting kept false masks in bounds"}
    chosen = None
    if best is not None:
        chosen = {
            "rescue_prob": best["prob"],
            "rescue_min": best["min"],
            "rescue_k": best["k"],
        }
        difference = [
            b["dice"] - a["dice"]
            for a, b in zip(plain_rows, best["rows"])
            if a["has_tumour"]
        ]
        interval = metrics.bootstrap(difference, np.mean)
        adopted = interval[0] > 0
        decision = {
            "adopted": bool(adopted),
            "paired_dice_difference": {
                "mean": float(np.mean(difference)),
                "ci95": interval,
            },
            "reason": "interval above zero"
            if adopted
            else "interval includes zero, so the test images stay untouched",
        }
    sweep = {
        "plain": plain,
        "validation": table,
        "chosen": chosen,
        "decision": decision,
        "false_mask_rise_allowed": FALSE_MASK_RISE,
    }
    (out_dir / f"rescue_sweep{tag}.json").write_text(json.dumps(sweep, indent=2))
    if decision["adopted"]:
        sweep["test"] = test_fold(
            data_dir, out_dir, fold, device, {**(settings or {}), **chosen}, tag=tag
        )
    return sweep
