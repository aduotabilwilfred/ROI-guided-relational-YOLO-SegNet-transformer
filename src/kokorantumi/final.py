"""The final comparison: our model with averaged weights against YOLOv8s-seg.

Two trainings of each, so no conclusion rests on one lucky seed. `settle`
fixes every confidence cut-off on the validation images by one rule for both
models. `test` needs those saved settings, scores the test images once and
returns the saved result if it is called again."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import baseline, engine, metrics, oversample
from .config import Config
from .data import Radiographs, load_example, load_split, targets

OURS = ("ema_seed44", "ema_seed45")
YOLO = ("yolov8s_seg_seed44", "yolov8s_seg_seed45")
EXAMPLES = 12


def _load(folder: Path, conf: float, device: str):
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
    cfg = Config.from_dict({**state["config"], "conf": conf, "pretrained": ""})
    model = engine.Kokorantumi(cfg).to(device).eval()
    model.load_state_dict(state["model"])
    return model, cfg, state["sg"]


def settle(
    data_dir: Path, out_dir: Path, fold: int, cfg: Config, args, grid=None
) -> dict:
    """Validation images only. Ours keep the cut-offs chosen when averaging was
    judged; YOLOv8s-seg gets its own by the same rule: best Dice with at least
    95% of normal images clean."""
    earlier = out_dir / "ema_result.json"
    if not earlier.exists():
        raise SystemExit(f"{earlier} is missing: add the EMA notebook's output")
    chosen = json.loads(earlier.read_text())["runs"]
    confidence = {name: chosen[name]["conf"] for name in OURS}
    validation = {name: chosen[name] for name in OURS}
    shares = oversample._shares(load_split(data_dir, fold, cfg)["val"])
    for name in YOLO:
        by_conf, _ = baseline.rows_at(
            data_dir,
            out_dir / name / f"fold_{fold}",
            fold,
            cfg,
            args,
            "val",
            grid or oversample.CONF_GRID,
        )
        best = None
        for (conf, tag), rows in by_conf.items():
            if tag:
                continue
            found = {"conf": conf, **oversample._measure(rows, shares)}
            if found["false_mask_rate"] > oversample.MAX_FALSE_MASKS:
                continue
            if best is None or found["dice_on_tumours"] > best["dice_on_tumours"]:
                best = found
        if best is None:
            raise SystemExit(f"{name}: no cut-off keeps enough normal images clean")
        confidence[name], validation[name] = best["conf"], best
    result = {
        "part": "val",
        "false_mask_limit": oversample.MAX_FALSE_MASKS,
        "confidence": confidence,
        "validation": validation,
    }
    (out_dir / "final_settings.json").write_text(json.dumps(result, indent=2))
    return result


def _rows(data_dir, folder, fold, cfg, args, name, conf):
    if name in YOLO:
        rows, detections = baseline.rows_at(
            data_dir, folder, fold, cfg, args, "test", (conf,)
        )
        return rows[conf, ""], detections
    model, own, sg = _load(folder, conf, args.device)
    records = load_split(data_dir, fold, own)["test"]
    return engine.evaluate(model, records, own, sg, args.device)


def _interval(values) -> dict:
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "ci95": [float(v) for v in metrics.bootstrap(values, np.mean)],
    }


def _examples(data_dir, out_dir, fold, conf, device) -> None:
    """Test tumours spread evenly from smallest to largest, not hand-picked.
    Green: the radiologist's outline. Red: ours (first seed)."""
    model, cfg, sg = _load(out_dir / OURS[0] / f"fold_{fold}", conf, device)
    records = [r for r in load_split(data_dir, fold, cfg)["test"] if r["has_tumour"]]
    shares = oversample._shares(records)
    records.sort(key=lambda r: shares[Path(r["image_path"]).name])
    picks = np.linspace(0, len(records) - 1, min(EXAMPLES, len(records))).astype(int)
    records = [records[i] for i in picks]
    folder = out_dir / "examples"
    folder.mkdir(exist_ok=True)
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
        cv2.imwrite(str(folder / name), canvas)


def test(data_dir: Path, out_dir: Path, fold: int, cfg: Config, args) -> dict:
    saved, settings = out_dir / "final_result.json", out_dir / "final_settings.json"
    if saved.exists():
        print("already tested: this is the saved result")
        return json.loads(saved.read_text())
    if not settings.exists():
        raise SystemExit("run final-settings first: no cut-off is chosen here")
    confidence = json.loads(settings.read_text())["confidence"]
    shares = oversample._shares(load_split(data_dir, fold, cfg)["test"])
    models, dice, clean, names = {}, {}, {}, None
    for name in (*OURS, *YOLO):
        folder = out_dir / name / f"fold_{fold}"
        rows, detections = _rows(
            data_dir, folder, fold, cfg, args, name, confidence[name]
        )
        if names is None:
            names = [r["name"] for r in rows]
        if names != [r["name"] for r in rows]:
            raise SystemExit("the models were tested on different images")
        (folder / "predictions_final.json").write_text(json.dumps(rows))
        dice[name] = [r["dice"] for r in rows if r["has_tumour"]]
        clean[name] = [r["predicted_pixels"] == 0 for r in rows if not r["has_tumour"]]
        measured = oversample._measure(rows, shares)
        interval = _interval(dice[name])
        models[name] = {
            "confidence": confidence[name],
            "dice": interval["mean"],
            "dice_ci95": interval["ci95"],
            "normal_left_clean": float(np.mean(clean[name])),
            "mask_touches_tumour": measured["mask_touches_tumour"],
            "by_size": measured["by_size"],
            "all_metrics": engine.report(rows, detections),
        }

    def both(group):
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

    ours, ours_summary = both(OURS)
    yolo, yolo_summary = both(YOLO)
    result = {
        "part": "test",
        "tumour_images": len(ours),
        "normal_images": len(clean[OURS[0]]),
        "ours": ours_summary,
        "yolov8s_seg": yolo_summary,
        "dice_difference": {
            "meaning": "ours minus yolov8s_seg, seed average, same tumour images",
            **_interval(ours - yolo),
        },
        "models": models,
    }
    _examples(data_dir, out_dir, fold, confidence[OURS[0]], args.device)
    saved.write_text(json.dumps(result, indent=2))
    return result
