"""
Per-image comparison of the relational head against the detector's own masks.

Built from what the test evaluation already computes (no extra inference):
per test image, the ground-truth area and each model's predicted area and
intersection with the ground truth. `diagnose` turns those rows into the
numbers that show where the head gains or loses against the detector:
edge quality where both find the tumour, missed tumours, false alarms,
per-image wins, and Dice by tumour size.
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

MODELS = ("head", "detector")
ROW_FIELDS = (
    "fold",
    "image",
    "gt_area",
    "head_area",
    "head_inter",
    "head_default_area",
    "head_default_inter",
    "detector_area",
    "detector_inter",
)


def _dice(inter: np.ndarray, area: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Per-image Dice; 1.0 where both masks are empty."""
    denom = area + gt
    return np.where(denom > 0, 2.0 * inter / np.maximum(denom, 1), 1.0)


def _pooled(inter: np.ndarray, area: np.ndarray, gt: np.ndarray) -> float | None:
    denom = float(area.sum() + gt.sum())
    return 2.0 * float(inter.sum()) / denom if denom > 0 else None


def diagnose(
    rows: list[dict], presence_min_pixels: int = 20, head_key: str = "head"
) -> dict:
    """
    Head vs detector on the same images.

    A model "finds" a tumour when its mask has more than presence_min_pixels
    pixels, the same rule as the mask-derived accuracy.
      both_found  : tumour images both models found; mean per-image and
                    pooled Dice there (edge quality, detection aside).
      missed      : tumour images a model did not find.
      false_alarm : normal images where a model's mask is non-empty.
      per_image   : on tumour images, how often the head's Dice is higher,
                    lower or equal (within 1e-6) to the detector's.
      by_size     : pooled Dice per tercile of ground-truth area.

    head_key picks the head's columns: "head" (the val-tuned cut-off) or
    "head_default" (probability > 0.5).
    """
    keys = {"head": head_key, "detector": "detector"}
    gt = np.array([r["gt_area"] for r in rows], dtype=np.float64)
    tumour = gt > 0
    area = {m: np.array([r[f"{keys[m]}_area"] for r in rows], float) for m in MODELS}
    inter = {m: np.array([r[f"{keys[m]}_inter"] for r in rows], float) for m in MODELS}
    found = {m: area[m] > presence_min_pixels for m in MODELS}
    dice = {m: _dice(inter[m], area[m], gt) for m in MODELS}

    n_tum, n_norm = int(tumour.sum()), int((~tumour).sum())
    both = tumour & found["head"] & found["detector"]
    out: dict = {
        "n_images": len(rows),
        "n_tumour": n_tum,
        "n_normal": n_norm,
        "presence_min_pixels": presence_min_pixels,
        "head_columns": head_key,
        "both_found": {"n": int(both.sum())},
        "missed": {},
        "false_alarm": {},
    }
    for m in MODELS:
        out["both_found"][f"{m}_mean_dice"] = (
            float(dice[m][both].mean()) if both.any() else None
        )
        out["both_found"][f"{m}_pooled_dice"] = _pooled(
            inter[m][both], area[m][both], gt[both]
        )
        miss = int((tumour & ~found[m]).sum())
        alarm = int((~tumour & found[m]).sum())
        out["missed"][m] = {"n": miss, "rate": miss / n_tum if n_tum else None}
        out["false_alarm"][m] = {
            "n": alarm,
            "rate": alarm / n_norm if n_norm else None,
        }

    diff = dice["head"][tumour] - dice["detector"][tumour]
    out["per_image"] = {
        "head_better": int((diff > 1e-6).sum()),
        "detector_better": int((diff < -1e-6).sum()),
        "tie": int((np.abs(diff) <= 1e-6).sum()),
        "mean_dice_difference": float(diff.mean()) if diff.size else None,
    }

    sizes = []
    if n_tum:
        cuts = np.quantile(gt[tumour], [1 / 3, 2 / 3])
        bins = (
            ("small", tumour & (gt <= cuts[0])),
            ("medium", tumour & (gt > cuts[0]) & (gt <= cuts[1])),
            ("large", tumour & (gt > cuts[1])),
        )
        for name, sel in bins:
            entry = {
                "size": name,
                "n": int(sel.sum()),
                "gt_area_min": float(gt[sel].min()) if sel.any() else None,
                "gt_area_max": float(gt[sel].max()) if sel.any() else None,
            }
            for m in MODELS:
                entry[f"{m}_pooled_dice"] = _pooled(
                    inter[m][sel], area[m][sel], gt[sel]
                )
            sizes.append(entry)
    out["by_size"] = sizes
    return out


def format_table(d: dict) -> str:
    """Compact side-by-side text table of a diagnose() result."""

    def f(v, pct=False):
        if v is None:
            return "n/a"
        return f"{100 * v:.1f}%" if pct else f"{v:.4f}"

    bf, lines = d["both_found"], []
    lines.append(
        f"  {d['n_tumour']} tumour / {d['n_normal']} normal images; found = "
        f"mask > {d['presence_min_pixels']} px"
    )
    lines.append(f"  {'':34s}{'head':>12s}{'detector':>12s}")
    lines.append(
        f"  {'Dice where both found (n=' + str(bf['n']) + ')':34s}"
        f"{f(bf['head_mean_dice']):>12s}{f(bf['detector_mean_dice']):>12s}"
    )
    lines.append(
        f"  {'  pooled':34s}"
        f"{f(bf['head_pooled_dice']):>12s}{f(bf['detector_pooled_dice']):>12s}"
    )
    for key, label in (("missed", "missed tumours"), ("false_alarm", "false alarms")):
        h, t = d[key]["head"], d[key]["detector"]
        lines.append(
            f"  {label:34s}"
            f"{str(h['n']) + ' (' + f(h['rate'], True) + ')':>12s}"
            f"{str(t['n']) + ' (' + f(t['rate'], True) + ')':>12s}"
        )
    for s in d["by_size"]:
        label = f"Dice, {s['size']} tumours (n={s['n']})"
        lines.append(
            f"  {label:34s}{f(s['head_pooled_dice']):>12s}"
            f"{f(s['detector_pooled_dice']):>12s}"
        )
    p = d["per_image"]
    lines.append(
        f"  per tumour image: head better {p['head_better']}, detector better "
        f"{p['detector_better']}, tie {p['tie']}; mean Dice difference "
        f"(head - detector) {f(p['mean_dice_difference'])}"
    )
    return "\n".join(lines)


def mlflow_metrics(d: dict, prefix: str) -> dict[str, float]:
    """Key numbers of a diagnose() result, flat, for MLflow."""
    out = {}
    for m in MODELS:
        out[f"{prefix}both_found_{m}_dice"] = d["both_found"][f"{m}_mean_dice"]
        out[f"{prefix}missed_{m}"] = d["missed"][m]["n"]
        out[f"{prefix}false_alarm_{m}"] = d["false_alarm"][m]["n"]
        for s in d["by_size"]:
            out[f"{prefix}{s['size']}_{m}_dice"] = s[f"{m}_pooled_dice"]
    out[f"{prefix}head_better"] = d["per_image"]["head_better"]
    out[f"{prefix}detector_better"] = d["per_image"]["detector_better"]
    return {k: float(v) for k, v in out.items() if v is not None}


def write_rows_csv(rows: list[dict], path: Path) -> None:
    with Path(path).open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=[*ROW_FIELDS, "head_dice", "detector_dice"]
        )
        writer.writeheader()
        for r in rows:
            gt = r["gt_area"]
            extra = {
                f"{m}_dice": float(
                    _dice(
                        np.array(r[f"{m}_inter"]),
                        np.array(r[f"{m}_area"]),
                        np.array(gt),
                    )
                )
                for m in MODELS
            }
            writer.writerow({k: r[k] for k in ROW_FIELDS} | extra)


def read_rows_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="") as fh:
        return [
            {
                k: (v if k == "image" else int(float(v)))
                for k, v in row.items()
                if k in ROW_FIELDS
            }
            for row in csv.DictReader(fh)
        ]


def save_example_grid(
    rows: list[dict], thumbs: dict[str, dict], path: Path, n_each: int = 4
) -> list[str]:
    """
    PNG grid of test images where the head wins most and loses most against
    the detector (per-image Dice, tumour images): columns image, ground
    truth, detector mask, head mask. Returns the image names shown.
    """
    tum = [r for r in rows if r["gt_area"] > 0 and r["image"] in thumbs]
    if not tum:
        return []

    def diff(r):
        g = r["gt_area"]
        dh = _dice(np.array(r["head_inter"]), np.array(r["head_area"]), np.array(g))
        dd = _dice(
            np.array(r["detector_inter"]), np.array(r["detector_area"]), np.array(g)
        )
        return float(dh), float(dd)

    ranked = sorted(tum, key=lambda r: diff(r)[0] - diff(r)[1])
    losses = ranked[:n_each]
    wins = [r for r in ranked[::-1][:n_each] if r not in losses]
    chosen = wins + losses
    tiles = []
    for r in chosen:
        t = thumbs[r["image"]]
        dh, dd = diff(r)
        row = np.concatenate(
            [t["image"], t["gt"] * 255, t["detector"] * 255, t["head"] * 255], axis=1
        ).astype(np.uint8)
        row = cv2.cvtColor(row, cv2.COLOR_GRAY2BGR)
        label = (
            f"{'head wins' if dh > dd else 'head loses'}  head {dh:.2f}  det {dd:.2f}"
        )
        cv2.putText(
            row, label, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1
        )
        tiles.append(row)
    w = tiles[0].shape[1]
    header = np.zeros((16, w, 3), np.uint8)
    size = tiles[0].shape[0]
    for i, name in enumerate(("image", "ground truth", "detector", "head")):
        cv2.putText(
            header,
            name,
            (i * size + 4, 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )
    cv2.imwrite(str(path), np.concatenate([header, *tiles], axis=0))
    return [r["image"] for r in chosen]
