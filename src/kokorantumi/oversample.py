"""Show images with a small tumour more often, and judge whether it helped.

Only the training list changes: the same images, some of them repeated (each
repeat gets its own random rotation, zoom, flip and contrast). The model, the
losses and the validation and test images stay as they are.

Lowering the confidence cut-off also raises Dice, by drawing more masks on
healthy bone. So runs are compared at a cut-off that leaves the same minimum
share of normal validation images clean. The test images are never read here."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from . import metrics
from .config import Config
from .data import load_split

CONF_GRID = tuple(round(0.05 * step, 2) for step in range(1, 19))
MAX_FALSE_MASKS = 0.05  # pre-set: at least 95% of normal images stay clean


def _shares(records: list[dict]) -> dict[str, float]:
    from .verify import _polygon_share

    return {
        Path(r["image_path"]).name: _polygon_share(Path(r["label_path"]))
        for r in records
        if r["has_tumour"]
    }


def repeat_small(records: list[dict], times: int) -> list[dict]:
    """The training list with every image from the smallest third of its tumour
    images (by tumour area as a share of the image) present `times` times."""
    if times <= 1:
        return records
    shares = _shares(records)
    smallest = set(sorted(shares, key=lambda n: shares[n])[: len(shares) // 3])
    small = [r for r in records if Path(r["image_path"]).name in smallest]
    return records + small * (times - 1)


def _measure(rows: list[dict], shares: dict[str, float]) -> dict:
    tumours = sorted(
        (r for r in rows if r["has_tumour"]), key=lambda r: shares[r["name"]]
    )
    thirds = {}
    names = ("smallest", "middle", "largest")
    for name, index in zip(names, np.array_split(np.arange(len(tumours)), 3)):
        group = [tumours[i] for i in index]
        if group:
            thirds[name] = {
                "dice": float(np.mean([r["dice"] for r in group])),
                "mask_touches_tumour": float(np.mean([r["inter"] > 0 for r in group])),
            }
    found = metrics.summarise(rows)
    return {
        "dice_on_tumours": found["dice_per_image"],
        "mask_touches_tumour": float(np.mean([r["inter"] > 0 for r in tumours])),
        "false_mask_rate": found["false_mask_rate"],
        "auc": found["auc"],
        "by_size": thirds,
    }


def _at_limit(data_dir: Path, weights: Path, fold: int, device: str, grid) -> tuple:
    """Validation rows at the cut-off with the best Dice inside the limit."""
    from .engine import evaluate
    from .model import Kokorantumi

    state = torch.load(weights, map_location="cpu", weights_only=False)
    cfg = Config.from_dict({**state["config"], "pretrained": ""})
    model = Kokorantumi(cfg).to(device)
    model.load_state_dict(state["model"])
    records = load_split(data_dir, fold, cfg)["val"]
    shares = _shares(records)
    best = None
    for conf in grid:
        model.cfg = Config.from_dict({**cfg.to_dict(), "conf": conf})
        rows, _ = evaluate(
            model, records, model.cfg, state["sg"], device, with_hd95=False
        )
        found = {"conf": conf, **_measure(rows, shares)}
        if found["false_mask_rate"] > MAX_FALSE_MASKS:
            continue
        if best is None or found["dice_on_tumours"] > best[0]["dice_on_tumours"]:
            best = (found, rows)
    if best is None:
        raise SystemExit(f"{weights}: no cut-off keeps enough normal images clean")
    return best


def judge(
    data_dir: Path,
    out_dir: Path,
    fold: int,
    device: str,
    pairs=(("full", "oversample"), ("full_seed43", "oversample_seed43")),
    grid=CONF_GRID,
    save_as: str = "oversample_result.json",
) -> dict:
    """Validation images only. Each pair is (plain, changed) with one seed; a
    name is a run, or run/weights-file for weights other than best.pt.
    Adopt the change only if the Dice gain, averaged over the seeds for each
    tumour image, has a 95% interval above zero."""
    runs, gains, by_seed = {}, [], {}
    for plain, changed in pairs:
        rows = {}
        for name in (plain, changed):
            run, _, file = name.partition("/")
            weights = out_dir / run / f"fold_{fold}" / (file or "best.pt")
            runs[name], rows[name] = _at_limit(data_dir, weights, fold, device, grid)
        if [r["name"] for r in rows[plain]] != [r["name"] for r in rows[changed]]:
            raise SystemExit("the runs were scored on different images")
        gain = [
            b["dice"] - a["dice"]
            for a, b in zip(rows[plain], rows[changed])
            if a["has_tumour"]
        ]
        gains.append(gain)
        by_seed[f"{changed} minus {plain}"] = float(np.mean(gain))
    average = np.mean(gains, axis=0)
    interval = metrics.bootstrap(average, np.mean)
    result = {
        "part": "val",
        "false_mask_limit": MAX_FALSE_MASKS,
        "runs": runs,
        "dice_gain_by_seed": by_seed,
        "dice_gain": {"mean": float(np.mean(average)), "ci95": interval},
        "adopted": bool(interval[0] > 0),
    }
    (out_dir / save_as).write_text(json.dumps(result, indent=2))
    return result
