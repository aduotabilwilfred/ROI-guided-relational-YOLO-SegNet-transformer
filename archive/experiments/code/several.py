"""Should the model draw more than one tumour per X-ray?

The reported results use one box per X-ray, for our model and for YOLOv8s-seg.
Both were trained on every outlined tumour, so the limit can be lifted without
training again. `select` decides on the validation images, `test` scores the
test images with one box (the reported setting) and with the chosen number.

Only the number of drawn boxes changes a mask, so each image is run once and
the mask is scored for its best 0, 1, 2 ... MAX boxes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import HOLDOUT, Radiographs, load_split, loader
from ..models import yolo_baseline
from ..settings import Settings
from . import metrics
from .final_test import (
    CONF_GRID,
    FOLDER,
    _interval,
    draw_examples,
    load_model,
    measure,
    tumour_shares,
)

BOXES = (1, 2, 3, 5)


def _image(name, tumours, probability, scores, masks, truth) -> dict:
    """masks[n] is the mask drawn with the best n boxes."""
    return {
        "name": name,
        "tumours": tumours,
        "probability": probability,
        "scores": [float(s) for s in scores[: max(BOXES)]],
        "drawn": [metrics.overlap(mask, truth) for mask in masks],
    }


@torch.no_grad()
def _ours(data_dir, folder, device, part) -> list[dict]:
    model, cfg, sg = load_model(folder, 0.0, device)
    images = []
    records = load_split(data_dir, HOLDOUT, cfg)[part]
    for batch in loader(Radiographs(records, cfg, sg), cfg):
        features, raw, logits = model.encode(batch["image"].to(device))
        for i, (boxes, scores) in enumerate(model.detections(raw, 0.001, 100)):
            boxes = boxes[: max(BOXES)]
            truth = batch["mask"][i, 0].numpy()
            masks = [np.zeros(truth.shape, bool)]
            if len(boxes):
                index = torch.full((len(boxes),), i, device=boxes.device)
                drawn = model.decoder(features, boxes, index)
                masks += [
                    (model.paste(drawn[:n], boxes[:n]) > 0.5).cpu().numpy()
                    for n in range(1, len(boxes) + 1)
                ]
            images.append(
                _image(
                    batch["name"][i],
                    len(batch["boxes"][i]),
                    float(logits[i].sigmoid()),
                    scores,
                    masks,
                    truth,
                )
            )
    return images


def _yolo(data_dir, folder, cfg, device, part) -> list[dict]:
    images = []
    for record, truth, boxes, _, scores, shapes in yolo_baseline.predictions(
        data_dir, folder, HOLDOUT, cfg, device, part
    ):
        count = min(len(scores), max(BOXES))
        masks = [
            yolo_baseline._mask([s for s in shapes[:n] if len(s) > 2], cfg.image_size)
            for n in range(count + 1)
        ]
        probability = float(scores[0]) if len(scores) else 0.0
        name = Path(record["image_path"]).name
        images.append(_image(name, len(boxes), probability, scores, masks, truth))
    return images


def _run(data_dir, runs_dir, settings, name, device, part) -> list[dict]:
    folder = runs_dir / name / FOLDER
    if name in settings.ours:
        return _ours(data_dir, folder, device, part)
    return _yolo(data_dir, folder, settings.config(name), device, part)


def rows(images: list[dict], conf: float, boxes: int) -> list[dict]:
    result = []
    for image in images:
        count = min(sum(s >= conf for s in image["scores"]), boxes)
        result.append(
            {
                "name": image["name"],
                "has_tumour": image["tumours"] > 0,
                "tumours": image["tumours"],
                "probability": image["probability"],
                "hd95": float("nan"),
                **image["drawn"][count],
            }
        )
    return result


def _best(images, shares, boxes, limit, grid) -> dict | None:
    """The confidence with the best Dice that leaves enough normals clean."""
    best = None
    for conf in grid:
        found = {"conf": conf, "boxes": boxes}
        found.update(measure(rows(images, conf, boxes), shares))
        if found["false_mask_rate"] > limit:
            continue
        if best is None or found["dice_on_tumours"] > best["dice_on_tumours"]:
            best = found
    return best


def _dice(images, setting) -> np.ndarray:
    found = rows(images, setting["conf"], setting["boxes"])
    return np.array([r["dice"] for r in found if r["has_tumour"]])


def select(
    data_dir: Path, runs_dir: Path, settings: Settings, device: str, grid=CONF_GRID
) -> dict:
    """Validation images only. For each model, the number of boxes with the best
    average Dice over its two runs. Used only if the gain over one box has a 95%
    interval above zero; otherwise that model stays at one box."""
    shares = tumour_shares(load_split(data_dir, HOLDOUT, settings.config())["val"])
    result = {"part": "val", "models": {}}
    for model, runs in (("ours", settings.ours), ("yolov8s_seg", settings.yolo)):
        images = {n: _run(data_dir, runs_dir, settings, n, device, "val") for n in runs}
        table = {}
        for boxes in BOXES:
            chosen = {
                n: _best(images[n], shares, boxes, settings.max_false_masks, grid)
                for n in runs
            }
            if all(chosen.values()):
                table[boxes] = chosen
        if 1 not in table:
            raise SystemExit(f"{model}: no confidence keeps enough normals clean")
        average = {
            k: float(np.mean([c["dice_on_tumours"] for c in v.values()]))
            for k, v in table.items()
        }
        best = max(average, key=average.get)  # the smaller number wins a tie
        gain = np.mean(
            [_dice(images[n], table[best][n]) - _dice(images[n], table[1][n]) for n in runs],
            axis=0,
        )  # fmt: skip
        gain = _interval(gain)
        use = best if best > 1 and gain["ci95"][0] > 0 else 1
        result["models"][model] = {
            "average_dice_by_boxes": average,
            "best": best,
            "gain_over_one_box": gain,
            "boxes": use,
            "one_box": table[1],
            "chosen": table[use],
        }
    (runs_dir / "several_settings.json").write_text(json.dumps(result, indent=2))
    return result


def _summary(images, setting, shares) -> tuple[dict, dict]:
    """(scores of one run, Dice of its tumour images by group)"""
    found = rows(images, setting["conf"], setting["boxes"])
    tumours = [r for r in found if r["has_tumour"]]
    groups = {
        "all": np.array([r["dice"] for r in tumours]),
        "one_tumour": np.array([r["dice"] for r in tumours if r["tumours"] == 1]),
        "several_tumours": np.array([r["dice"] for r in tumours if r["tumours"] > 1]),
    }
    return {
        "conf": setting["conf"],
        "boxes": setting["boxes"],
        **measure(found, shares),
    }, groups


def test(
    data_dir: Path, runs_dir: Path, out_dir: Path, settings: Settings, device: str
) -> dict:
    """The test images with the reported one-box settings and with the settings
    `select` saved."""
    saved = runs_dir / "several_settings.json"
    if not saved.exists():
        raise SystemExit("run several-select first: nothing is chosen here")
    chosen = json.loads(saved.read_text())["models"]
    shares = tumour_shares(load_split(data_dir, HOLDOUT, settings.config())["test"])
    result = {"part": "test"}
    dice = {}
    several = set()
    for model, runs in (("ours", settings.ours), ("yolov8s_seg", settings.yolo)):
        images = {
            n: _run(data_dir, runs_dir, settings, n, device, "test") for n in runs
        }
        several = {i["name"] for i in next(iter(images.values())) if i["tumours"] > 1}
        for label in ("one_box", "chosen"):
            scores, groups = {}, []
            for name, run in runs.items():
                setting = chosen[model]["chosen"][name]
                if label == "one_box":
                    setting = {"conf": run["confidence"], "boxes": 1}
                scores[name], group = _summary(images[name], setting, shares)
                groups.append(group)
            average = {g: np.mean([x[g] for x in groups], axis=0) for g in groups[0]}
            dice[model, label] = average["all"]
            result.setdefault(label, {})[model] = {
                "dice": {g: _interval(v) for g, v in average.items() if len(v)},
                "false_mask_rate": float(
                    np.mean([s["false_mask_rate"] for s in scores.values()])
                ),
                "runs": scores,
            }
    result["images_with_several_tumours"] = len(several)
    result["gain_over_one_box"] = {
        m: _interval(dice[m, "chosen"] - dice[m, "one_box"])
        for m in ("ours", "yolov8s_seg")
    }
    result["ours_minus_yolov8s_seg"] = {
        label: _interval(dice["ours", label] - dice["yolov8s_seg", label])
        for label in ("one_box", "chosen")
    }
    first = next(iter(settings.ours))
    setting = chosen["ours"]["chosen"][first]
    out_dir.mkdir(parents=True, exist_ok=True)
    if several:
        draw_examples(
            data_dir, runs_dir / first / FOLDER, setting["conf"], device,
            out_dir / "several_examples", setting["boxes"], several,
        )  # fmt: skip
    (out_dir / "several_result.json").write_text(json.dumps(result, indent=2))
    return result
