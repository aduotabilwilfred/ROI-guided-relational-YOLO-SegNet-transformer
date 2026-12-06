from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fold_calibration import load_fold_params
from make_folds import cv_roles, load_manifest
from osgdf_preprocessing import apply_sg_filter
from prepare_dataset import Letterbox


def letterbox_label_file(
    label_path: Path, dest: Path, height: int, width: int, target: int
) -> None:
    """Write the label with its coordinates mapped into the letterboxed frame.

    The fold image is letterboxed (scaled and padded onto a target x target
    canvas), so its labels must follow the same transform. Copying the raw
    label unchanged puts every mask in the wrong place on any non-square image.
    Polygon lines (class x1 y1 x2 y2 ...) map point by point; box lines
    (class cx cy w h) map their centre and scale their size. Output
    coordinates are normalised to the canvas. A background image gets an
    empty label file.
    """
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    if not label_path.exists():
        dest.write_text("")
        return
    lb = Letterbox.build(height, width, target)
    out_w, out_h = lb.output_size[1], lb.output_size[0]

    def clip(v: float) -> float:
        return min(1.0, max(0.0, v))

    out_lines = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 5:
            cx, cy, bw, bh = (float(v) for v in parts[1:])
            ((px, py),) = lb.apply_points([(cx, cy)])
            nw = bw * width * lb.scale / out_w
            nh = bh * height * lb.scale / out_h
            coords = (clip(px / out_w), clip(py / out_h), clip(nw), clip(nh))
        elif len(parts) >= 7 and len(parts) % 2 == 1:
            vals = [float(v) for v in parts[1:]]
            pts = list(zip(vals[0::2], vals[1::2]))
            coords = []
            for px, py in lb.apply_points(pts):
                coords.extend((clip(px / out_w), clip(py / out_h)))
        else:
            continue
        out_lines.append(parts[0] + " " + " ".join(f"{c:.6f}" for c in coords))
    dest.write_text("\n".join(out_lines) + ("\n" if out_lines else ""))


def denoise_to_disk(
    image_path: Path, out_path: Path, window: int, poly: int, target: int
) -> None:
    """Letterbox to target size, denoise with the fold's filter, write as PNG.

    PNG is lossless, so it does not add compression artefacts on top of the
    denoised result. Ordering (resize then denoise) matches the paper's
    preprocessing block operating on resized images.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"could not read image: {image_path}")
    h, w = image.shape[:2]
    resized = Letterbox.build(h, w, target).apply_image(image, pad_value=0)
    resized = resized.astype(np.float64) / 255.0

    filtered = apply_sg_filter(resized, window, poly)
    out = np.rint(np.clip(filtered, 0.0, 1.0) * 255.0).astype(np.uint8)
    if not cv2.imwrite(str(out_path), out):
        raise OSError(f"could not write image: {out_path}")


def write_dataset_yaml(fold_dir: Path, class_names: list[str], has_test: bool) -> Path:
    """Write the dataset.yaml Ultralytics reads for this fold.

    `path` is the fold root; train/val/test are relative to it. Only train and
    val are required by Ultralytics; test is included for final evaluation.
    """
    lines = [
        f"path: {fold_dir.resolve()}",
        "train: train/images",
        "val: val/images",
    ]
    if has_test:
        lines.append("test: test/images")
    lines.append("names:")
    for i, name in enumerate(class_names):
        lines.append(f"  {i}: {name}")
    yaml_path = fold_dir / "dataset.yaml"
    yaml_path.write_text("\n".join(lines) + "\n")
    return yaml_path


def build_fold(
    records: list[dict],
    fold: int,
    n_folds: int,
    params: dict,
    out_root: Path,
    class_names: list[str],
    target: int,
    image_format: str,
) -> dict:
    """Materialise one cross-validation iteration into an Ultralytics dataset."""
    roles = cv_roles(fold, n_folds)
    window, poly = int(params["window_size"]), int(params["poly_order"])
    fold_dir = out_root / f"fold_{fold}"

    counts = {"train": 0, "val": 0, "test": 0}
    for record in records:
        role = roles[record["fold"]]
        images_dir = fold_dir / role / "images"
        labels_dir = fold_dir / role / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        stem = record["image_path"].stem
        denoise_to_disk(
            record["image_path"],
            images_dir / f"{stem}.{image_format}",
            window,
            poly,
            target,
        )
        img_h, img_w = cv2.imread(
            str(record["image_path"]), cv2.IMREAD_GRAYSCALE
        ).shape[:2]
        letterbox_label_file(
            record["label_path"], labels_dir / f"{stem}.txt", img_h, img_w, target
        )
        counts[role] += 1

    yaml_path = write_dataset_yaml(fold_dir, class_names, has_test=counts["test"] > 0)
    return {
        "fold": fold,
        "dir": str(fold_dir),
        "yaml": str(yaml_path),
        "window": window,
        "poly": poly,
        **counts,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialise per-fold denoised datasets for Ultralytics YOLOv8-seg."
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("outputs/folds/cv_manifest.csv")
    )
    parser.add_argument(
        "--fold-params", type=Path, default=Path("outputs/folds/fold_params.json")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/ultralytics_folds")
    )
    parser.add_argument("--target-size", type=int, default=512)
    parser.add_argument("--image-format", choices=["png", "jpg"], default="png")
    parser.add_argument(
        "--class-names", nargs="+", default=["cancer"], help="class names in id order"
    )
    parser.add_argument(
        "--only-fold",
        type=int,
        default=-1,
        help="build a single fold instead of all (-1 = all)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        raise SystemExit(f"manifest not found: {args.manifest}")
    if not args.fold_params.exists():
        raise SystemExit(
            f"fold params not found: {args.fold_params}\nrun fold_calibration.py first"
        )

    records, _, n_folds = load_manifest(args.manifest)
    fold_params = load_fold_params(args.fold_params)

    folds = range(n_folds) if args.only_fold < 0 else [args.only_fold]
    for fold in folds:
        summary = build_fold(
            records,
            fold,
            n_folds,
            fold_params[fold],
            args.output_dir,
            args.class_names,
            args.target_size,
            args.image_format,
        )
        print(
            f"fold {summary['fold']}: window {summary['window']}, "
            f"poly {summary['poly']} | "
            f"train {summary['train']}, val {summary['val']}, "
            f"test {summary['test']} -> {summary['yaml']}"
        )

    print(f"\ndatasets written under {args.output_dir}")
    print("train one fold with, e.g.:")
    print(
        f"  yolo segment train data={args.output_dir}/fold_0/dataset.yaml "
        f"model=yolov8s-seg.pt imgsz={args.target_size}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
