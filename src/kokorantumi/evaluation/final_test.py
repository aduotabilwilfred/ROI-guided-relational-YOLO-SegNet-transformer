"""Choose confidences on the validation images, score the test images, and
compare the scores with the reported ones."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from ..config import Config
from ..data.dataset import (
    HOLDOUT,
    Radiographs,
    load_example,
    load_split,
    targets,
)
from ..models import yolo_baseline
from ..models.network import Kokorantumi
from ..settings import Settings
from . import metrics
from .predict import evaluate, report

CONF_GRID = tuple(round(0.05 * step, 2) for step in range(1, 19))
EXAMPLES = 12
FOLDER = f"fold_{HOLDOUT}"


def load_model(folder: Path, conf: float, device: str, max_tumours: int):
    """(model, its settings, its filter) from a trained run's best.pt."""
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
    cfg = Config.from_dict(
        {
            **state["config"],
            "conf": conf,
            "max_rois": max_tumours,
            "pretrained": "",
        }
    )
    model = Kokorantumi(cfg).to(device).eval()
    model.load_state_dict(state["model"])
    return model, cfg, state["sg"]


def polygon_share(label_file: Path) -> float:
    """Share of the image covered by the (largest) tumour outline."""
    best = 0.0
    for line in label_file.read_text().splitlines():
        values = [float(v) for v in line.split()[1:]]
        points = np.array(values).reshape(-1, 2)
        if len(points) >= 3:
            x, y = points[:, 0], points[:, 1]
            area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
            best = max(best, float(area))
    return best


def tumour_shares(records: list[dict]) -> dict[str, float]:
    return {
        Path(r["image_path"]).name: polygon_share(Path(r["label_path"]))
        for r in records
        if r["has_tumour"]
    }


def measure(rows: list[dict], shares: dict[str, float]) -> dict:
    """Dice, false masks and AUC, and Dice in three equal groups by size."""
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


def rows_by_confidence(data_dir, folder, name, settings, device, part, grid):
    """({confidence: rows}, detections) of one trained run."""
    if name in settings.yolo:
        cfg = settings.config(name)
        cfg = Config.from_dict({**cfg.to_dict(), "max_rois": settings.max_tumours})
        return yolo_baseline.rows_at(data_dir, folder, HOLDOUT, cfg, device, part, grid)
    model, cfg, sg = load_model(folder, grid[0], device, settings.max_tumours)
    records = load_split(data_dir, HOLDOUT, cfg)[part]
    by_conf, detections = {}, []
    for conf in grid:
        model.cfg = Config.from_dict({**cfg.to_dict(), "conf": conf})
        by_conf[conf], detections = evaluate(model, records, model.cfg, sg, device)
    return by_conf, detections


def select(
    data_dir: Path, runs_dir: Path, settings: Settings, device: str, grid=CONF_GRID
) -> dict:
    """Validation images only: each run's confidence with the best Dice that
    leaves enough normal images clean."""
    split = load_split(data_dir, HOLDOUT, settings.config())
    shares = tumour_shares(split["val"])
    chosen = {}
    for name in settings.runs:
        by_conf, _ = rows_by_confidence(
            data_dir, runs_dir / name / FOLDER, name, settings, device, "val", grid
        )
        best = None
        for conf, rows in by_conf.items():
            found = {"conf": conf, **measure(rows, shares)}
            if found["false_mask_rate"] > settings.max_false_masks:
                continue
            if best is None or found["dice_on_tumours"] > best["dice_on_tumours"]:
                best = found
        if best is None:
            raise SystemExit(f"{name}: no confidence keeps enough normal images clean")
        chosen[name] = best
    result = {
        "part": "val",
        "confidence": {name: best["conf"] for name, best in chosen.items()},
        "validation": chosen,
    }
    (runs_dir / "confidences.json").write_text(json.dumps(result, indent=2))
    return result


def _interval(values) -> dict:
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "ci95": [float(v) for v in metrics.bootstrap(values, np.mean)],
    }


def draw_examples(data_dir, folder, conf, device, max_tumours, out_dir) -> None:
    """Test tumours spread evenly from smallest to largest, not hand-picked.
    Green: the expert's outline. Red: ours."""
    model, cfg, sg = load_model(folder, conf, device, max_tumours)
    records = [r for r in load_split(data_dir, HOLDOUT, cfg)["test"] if r["has_tumour"]]
    shares = tumour_shares(records)
    records.sort(key=lambda r: shares[Path(r["image_path"]).name])
    picks = np.linspace(0, len(records) - 1, min(EXAMPLES, len(records))).astype(int)
    records = [records[i] for i in picks]
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = Radiographs(records, cfg, sg)
    for number, record in enumerate(records):
        found = model.predict(dataset[number]["image"][None].to(device))[0]["mask"]
        image, polygons = load_example(record, cfg.image_size)
        truth, _ = targets(polygons, cfg.image_size)
        canvas = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        ours = (found > 0.5).cpu().numpy().astype(np.uint8).squeeze()
        for mask, colour in ((truth, (0, 255, 0)), (ours, (0, 0, 255))):
            edges, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(canvas, edges, -1, colour, 2)
        name = f"{number + 1:02d}_{Path(record['image_path']).stem}.png"
        cv2.imwrite(str(out_dir / name), canvas)


def test(
    data_dir: Path,
    runs_dir: Path,
    out_dir: Path,
    settings: Settings,
    device: str,
    confidence: dict[str, float],
    ours_only: bool = False,
) -> dict:
    """Score every run on the test images and write the results to out_dir.
    With ours_only, the YOLOv8s-seg runs and the comparison are left out."""
    split = load_split(data_dir, HOLDOUT, settings.config())
    shares = tumour_shares(split["test"])
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    models, dice, normals, names = {}, {}, 0, None
    for name in settings.ours if ours_only else settings.runs:
        conf = confidence[name]
        by_conf, detections = rows_by_confidence(
            data_dir, runs_dir / name / FOLDER, name, settings, device, "test", (conf,)
        )
        rows = by_conf[conf]
        names = names or [r["name"] for r in rows]
        if names != [r["name"] for r in rows]:
            raise SystemExit("the models were tested on different images")
        (out_dir / "predictions" / f"{name}.json").write_text(json.dumps(rows))
        dice[name] = [r["dice"] for r in rows if r["has_tumour"]]
        clean = [r["predicted_pixels"] == 0 for r in rows if not r["has_tumour"]]
        normals = len(clean)
        measured = measure(rows, shares)
        interval = _interval(dice[name])
        models[name] = {
            "confidence": conf,
            "dice": interval["mean"],
            "dice_ci95": interval["ci95"],
            "normal_left_clean": float(np.mean(clean)),
            "mask_touches_tumour": measured["mask_touches_tumour"],
            "by_size": measured["by_size"],
            "all_metrics": report(rows, detections),
        }

    def average(group):
        per_image = np.mean([dice[n] for n in group], axis=0)
        interval = _interval(per_image)
        return per_image, {
            "dice": interval["mean"],
            "dice_ci95": interval["ci95"],
            "dice_by_seed": [models[n]["dice"] for n in group],
            **{
                key: float(np.mean([models[n][key] for n in group]))
                for key in ("normal_left_clean", "mask_touches_tumour")
            },
            "auc": float(np.mean([models[n]["all_metrics"]["auc"] for n in group])),
        }

    ours, ours_summary = average(settings.ours)
    result = {
        "part": "test",
        "max_tumours": settings.max_tumours,
        "tumour_images": len(ours),
        "normal_images": normals,
        "ours": ours_summary,
        "ours_only": ours_only,
    }
    if not ours_only:
        yolo, result["yolov8s_seg"] = average(settings.yolo)
        result["dice_difference"] = {
            "meaning": "ours minus yolov8s_seg, seed average, same tumour images",
            **_interval(ours - yolo),
        }
    result["models"] = models
    first = next(iter(settings.ours))
    draw_examples(
        data_dir,
        runs_dir / first / FOLDER,
        confidence[first],
        device,
        settings.max_tumours,
        out_dir / "examples",
    )
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    return result


def _numbers(value, path="") -> dict[str, float]:
    if isinstance(value, dict):
        return {
            k: v
            for key in value
            for k, v in _numbers(value[key], f"{path}{key}.").items()
        }
    if isinstance(value, list):
        return {
            k: v
            for i, x in enumerate(value)
            for k, v in _numbers(x, f"{path}{i}.").items()
        }
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {path[:-1]: float(value)}
    return {}


def check(result: dict, expected: dict, tolerance: float) -> list[str]:
    """Lines describing every score further than `tolerance` from the reported
    one. Counts of images may differ by two, distances in pixels by one."""
    if result.get("ours_only"):
        expected = {
            "ours": expected["ours"],
            "tumour_images": expected["tumour_images"],
            "normal_images": expected["normal_images"],
            "models": {n: expected["models"][n] for n in result["models"]},
        }
    ours, reported = _numbers(result), _numbers(expected)
    problems = [f"{key}: missing" for key in reported if key not in ours]
    for key in reported.keys() & ours.keys():
        last = key.rsplit(".", 1)[-1]
        allowed = tolerance
        if last in ("tp", "tn", "fp", "fn", "hd95_images"):
            allowed = 2
        elif last in ("tumour_images", "normal_images"):
            allowed = 0
        elif last == "hd95":
            allowed = 1
        if not abs(ours[key] - reported[key]) <= allowed:
            problems.append(f"{key}: got {ours[key]:.4f}, reported {reported[key]:.4f}")
    return sorted(problems)
