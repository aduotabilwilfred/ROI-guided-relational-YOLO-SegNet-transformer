from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.train_handoff import FrozenYOLOFeatures
from utils.cutoffs import DEFAULT_CUTOFF, GATE_MIN_CONF, CutoffGrid, apply_cutoff
from utils.head_diagnostics import (
    diagnose,
    format_table,
    mlflow_metrics,
    read_rows_csv,
    save_example_grid,
    write_rows_csv,
)
from utils.losses import seg_objective
from utils.relational_head import HeadConfig, buildHead


class MLflowRun:
    def __init__(
        self, enabled: bool, experiment_name: str, run_name: str, tracking_uri: str = ""
    ):
        self.enabled = enabled
        self.mlflow = None
        self.experiments = experiment_name
        self.run_name = run_name

        if not enabled:
            return
        try:
            import mlflow

            self.mlflow = mlflow

            uri = tracking_uri or "sqlite:///mlflow.db"
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(self.experiments)
            mlflow.start_run(run_name=self.run_name)
        except Exception as exc:  # noqa: BLE001
            print(f"MLflow disabled (init failed): {exc}")
            self.enabled = False
            self.mlflow = None

    def log_params(self, params: dict) -> None:
        if self.enabled and self.mlflow:
            try:
                self.mlflow.log_params(params)
            except Exception as exc:  # noqa: BLE001
                print(f"MLflow log_params failed: {exc}")

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        if self.enabled and self.mlflow:
            try:
                self.mlflow.log_metric(key, value, step=step)
            except Exception as exc:  # noqa: BLE001
                print(f"MLflow log_metric failed: {exc}")

    def end(self) -> None:
        if self.enabled and self.mlflow:
            try:
                self.mlflow.end_run()
            except Exception:  # noqa: BLE001, S110
                pass


class FoldImageDataset(Dataset):
    """
    Serves denoised images and box-derived masks from a materialised fold.

    Reads the images YOLO trained on (fold_k/role/images) and their labels
    (fold_k/role/labels), so detection and segmentation share identical input.
    Returns the image as a 3-channel tensor (YOLO expects RGB), the path (the
    detector predicts from files), and the ground-truth mask.
    """

    # Training augmentation (paper: flips, random rotation, zoom and contrast
    # jitter; it gives no magnitudes). Rotation, flip and brightness gain
    # match the stage-1 detector's settings (degrees 10, fliplr 0.5,
    # hsv_v 0.2); zoom is kept to 0.75-1.25 so small tumours stay in frame.
    AUG_DEGREES = 10.0
    AUG_ZOOM = (0.75, 1.25)
    AUG_FLIP_P = 0.5
    AUG_GAIN = (0.8, 1.2)
    AUG_CONTRAST = (0.8, 1.2)

    def __init__(
        self,
        fold_dir: Path,
        role: str,
        image_size: int = 512,
        augment: bool = False,
    ):
        self.image_dir = fold_dir / role / "images"
        self.labels_dir = fold_dir / role / "labels"
        self.size = image_size
        self.augment = augment
        self.paths = sorted(self.image_dir.glob("*.png")) + sorted(
            self.image_dir.glob("*.jpg")
        )

    def __len__(self):
        return len(self.paths)

    def _polygons(self, label_path: Path) -> list[np.ndarray]:
        """Label polygons in pixel coordinates of the size x size image."""
        polys = []
        if not label_path.exists():
            return polys
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 7:
                continue
            coords = np.array([float(v) for v in parts[1:]], dtype=np.float64)
            polys.append(coords.reshape(-1, 2) * self.size)
        return polys

    def _rasterise(self, polys: list[np.ndarray]) -> np.ndarray:
        mask = np.zeros((self.size, self.size), dtype=np.uint8)
        for pts in polys:
            cv2.fillPoly(mask, [pts.astype(np.int32)], 1)
        return mask

    def _mask_from_labels(self, label_path: Path) -> np.ndarray:
        return self._rasterise(self._polygons(label_path))

    def _augment(
        self, img: np.ndarray, polys: list[np.ndarray], rng: np.random.Generator
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """
        One random rotation + zoom about the centre and a horizontal flip,
        applied to the image and the polygon points together (so the mask
        follows exactly), then brightness gain and contrast jitter on the
        image only. Uncovered borders are 0, like the letterbox padding.
        """
        size = self.size
        angle = rng.uniform(-self.AUG_DEGREES, self.AUG_DEGREES)
        zoom = rng.uniform(*self.AUG_ZOOM)
        mat = cv2.getRotationMatrix2D((size / 2, size / 2), angle, zoom)
        if rng.random() < self.AUG_FLIP_P:
            flip = np.array([[-1.0, 0.0, size - 1.0], [0.0, 1.0, 0.0], [0, 0, 1]])
            mat = (flip @ np.vstack([mat, [0, 0, 1]]))[:2]
        img = cv2.warpAffine(
            img, mat, (size, size), flags=cv2.INTER_LINEAR, borderValue=0
        )
        polys = [np.c_[p, np.ones(len(p))] @ mat.T for p in polys]
        gain = rng.uniform(*self.AUG_GAIN)
        contrast = rng.uniform(*self.AUG_CONTRAST)
        f = img.astype(np.float32)
        f = (f - f.mean()) * contrast + f.mean()
        img = np.clip(np.rint(f * gain), 0, 255).astype(np.uint8)
        return img, polys

    def _first_polygon_box(
        self, polys: list[np.ndarray], mask: np.ndarray
    ) -> np.ndarray:
        """
        Ground-truth box for box IoU: bounds of the first polygon, normalised xyxy.

        Uses the first polygon with a non-empty clipped box, and only when
        the mask is non-empty. Returns zeros when there is no such box.
        """
        box = np.zeros(4, dtype=np.float32)
        if not mask.any():
            return box
        for pts in polys:
            x1, y1 = np.clip(pts.min(axis=0), 0, self.size)
            x2, y2 = np.clip(pts.max(axis=0), 0, self.size)
            if x2 > x1 and y2 > y1:
                return np.array([x1, y1, x2, y2], dtype=np.float32) / self.size
        return box

    def __getitem__(self, index: int) -> dict:
        """
        YOLOv8's first conv expects 3 channels so the single
        grayscale channels is replicated to R=G=B
        """
        path = self.paths[index]
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (self.size, self.size))
        rgb = np.repeat(img[None], 3, axis=0).astype(np.float32) / 255.0
        label_path = self.labels_dir / f"{path.stem}.txt"
        polys = self._polygons(label_path)
        if self.augment:
            # Drawn from torch's RNG, so a seeded (or resumed) run augments
            # the same way every time.
            seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
            img, polys = self._augment(img, polys, np.random.default_rng(seed))
            rgb = np.repeat(img[None], 3, axis=0).astype(np.float32) / 255.0
        mask = self._rasterise(polys)
        gt_box = self._first_polygon_box(polys, mask)
        return {
            "image": torch.from_numpy(rgb),
            "mask": torch.from_numpy(mask).float(),
            "path": str(path),
            "gt_box": torch.from_numpy(gt_box),
            "has_box": bool(gt_box[2] > gt_box[0]),
        }


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and CUDA) random generators."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def get_rng_state() -> dict:
    """Python, NumPy and torch (CPU and CUDA) RNG states, for resuming."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def atomic_torch_save(obj, path: Path) -> None:
    """torch.save to a temporary file, then rename, so a kill mid-write
    never leaves a broken file behind."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def collate(batch: list[dict]) -> dict:
    return {
        "image": torch.stack([b["image"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
        "path": [b["path"] for b in batch],
        "gt_box": torch.stack([b["gt_box"] for b in batch]),
        "has_box": torch.tensor([b["has_box"] for b in batch], dtype=torch.bool),
    }


def box_iou_xyxy(a: torch.Tensor, b: torch.Tensor) -> float:
    """IoU of two (4,) xyxy boxes."""
    ix = (torch.minimum(a[2], b[2]) - torch.maximum(a[0], b[0])).clamp(min=0)
    iy = (torch.minimum(a[3], b[3]) - torch.maximum(a[1], b[1])).clamp(min=0)
    inter = ix * iy
    area_a = (a[2] - a[0]).clamp(min=0) * (a[3] - a[1]).clamp(min=0)
    area_b = (b[2] - b[0]).clamp(min=0) * (b[3] - b[1]).clamp(min=0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def train_one_fold(
    fold_dir: Path,
    weights: Path,
    cfg: HeadConfig,
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    mlrun: MLflowRun = None,
    fold_idx: int = 0,
    pos_weight: float = 1.0,
    select_on_val: bool = True,
    schedule_epochs: int | None = None,
    patience: int = 0,
    augment: bool = True,
    resume_path: Path | None = None,
) -> tuple[torch.nn.Module, FrozenYOLOFeatures, dict]:
    """
    Train the head on the fold's train subsets and return (head, detector, info).

    With select_on_val, the head is scored after every epoch by pooled Dice
    on the fold's val subset (eval mode, no augmentation), and the weights
    of the best epoch (earliest on ties) are restored before returning, so
    saving and testing use the selected epoch. The test subset is not read.
    If the val subset is empty, a warning is printed and the last epoch is
    kept. info holds selected_epoch (1-based), best_val_dice and the
    per-epoch val_dice and lr lists, and stopped_epoch (the last epoch
    trained).

    With augment, training images get FoldImageDataset's random flip,
    rotation, zoom and intensity jitter, and the frozen detector predicts
    boxes from the augmented image itself, so features, boxes and mask all
    describe the same picture. Val and test are never augmented.

    With select_on_val and patience > 0, training stops once val Dice has
    not improved for patience epochs; the best epoch is restored as usual.

    The cosine schedule spans schedule_epochs (default: epochs). FHEO sets
    it to the final run's epoch count while training a candidate for fewer
    epochs, so a candidate sees exactly the learning rates of the final
    run's first epochs rather than a schedule squeezed into a few epochs.

    With resume_path, a resumable checkpoint (weights, optimiser, scheduler,
    best epoch so far, histories, RNG states, and the settings it was trained
    with) is written there atomically after every epoch, and an existing one
    is resumed from the next epoch. A checkpoint from different settings is
    refused.
    """
    detector = FrozenYOLOFeatures(str(weights), imgsz=cfg.image_size)
    detector.model.to(device)
    # Feature widths come from the detector actually loaded (n, s, m, ...).
    cfg = replace(
        cfg,
        backbone_channels=detector.source_channels,
        stride4_channels=detector.stride4_channels,
    )
    head = buildHead(cfg).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr)
    # Cosine annealing from lr to 0 over the run, as in the paper.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=schedule_epochs or epochs
    )

    train_ds = FoldImageDataset(fold_dir, "train", cfg.image_size, augment=augment)
    loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate
    )

    val_size = len(FoldImageDataset(fold_dir, "val", cfg.image_size))
    if select_on_val and val_size == 0:
        print(
            f"WARNING: {fold_dir / 'val'} has no images; "
            "keeping the last epoch instead of selecting on validation"
        )
        select_on_val = False
    best_state, best_val, best_epoch = None, -1.0, epochs
    val_history: list[float] = []
    lr_history: list[float] = []
    stopped_epoch = 0
    start_epoch, done = 0, False
    settings = {
        "fold_dir": str(fold_dir),
        "weights": str(weights),
        "head_config": asdict(cfg),
        "epochs": epochs,
        "schedule_epochs": schedule_epochs,
        "batch_size": batch_size,
        "lr": lr,
        "pos_weight": pos_weight,
        "select_on_val": select_on_val,
        "patience": patience,
        "augment": augment,
    }
    if resume_path is not None and Path(resume_path).exists():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        if ck["settings"] != settings:
            raise SystemExit(
                f"{resume_path} was saved with different settings:\n"
                f"  saved:   {ck['settings']}\n  current: {settings}\n"
                "Rerun with the saved settings to resume, or delete the file "
                "to start this fold again."
            )
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        best_state, best_val, best_epoch = (
            ck["best_state"],
            ck["best_val"],
            ck["best_epoch"],
        )
        val_history, lr_history = ck["val_history"], ck["lr_history"]
        start_epoch = stopped_epoch = ck["epoch"]
        done = ck["stopped"]
        set_rng_state(ck["rng"])
        print(
            f" fold {fold_dir.name} | resumed from {resume_path}: {start_epoch} of "
            f"{epochs} epochs done, best val dice {best_val:.4f} at epoch "
            f"{best_epoch}" + (" (training had already stopped)" if done else "")
        )

    for epoch in range(start_epoch, epochs):
        if done:
            break
        head.train()  # evaluate_fold leaves it in eval mode
        start = time.time()
        running = 0.0
        train_inter = train_pred = train_gt = 0
        train_correct = train_total = 0
        for batch in loader:
            images = batch["image"].to(device)
            targets = batch["mask"].unsqueeze(1).to(device)

            """
            frozen detector runs twice per image
            once on the tensor to hook neck features, once on the image itself so ultralytics predict
            does its own letterbox + NMS for boxes. Both see identical content: the file when not
            augmenting, the augmented image (as uint8 BGR, as predict reads files) when augmenting
            """
            feats = detector.extract_features(images)
            if augment:
                sources = [
                    np.ascontiguousarray(
                        (im.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                    )
                    for im in batch["image"]
                ]
            else:
                sources = batch["path"]
            boxes = detector.detect_boxes(sources)
            opt.zero_grad()
            logits = head(feats, boxes)
            loss = seg_objective(logits, targets, pos_weight)
            loss.backward()
            opt.step()
            running += loss.item()

            with torch.no_grad():
                pred = (logits > 0).float()
                train_inter += int((pred * targets).sum().item())
                train_pred += int(pred.sum().item())
                train_gt += int(targets.sum().item())

                pred_per_img = pred.flatten(1).sum(dim=1)
                gt_per_img = targets.flatten(1).sum(dim=1)
                train_correct += int(
                    ((pred_per_img > 20) == (gt_per_img > 0)).sum().item()
                )
                train_total += images.shape[0]

        epoch_loss = running / len(loader)
        epoch_lr = opt.param_groups[0]["lr"]
        sched.step()
        eps = 1e-7
        train_dice = (2 * train_inter + eps) / (train_pred + train_gt + eps)
        train_acc = train_correct / train_total if train_total > 0 else 0.0
        train_time = time.time() - start
        lr_history.append(epoch_lr)

        val_text = ""
        if select_on_val:
            v = evaluate_fold(
                head,
                detector,
                fold_dir,
                cfg,
                device,
                batch_size,
                role="val",
                pos_weight=pos_weight,
            )
            val_dice = (2 * v["inter"] + eps) / (v["pred_area"] + v["gt_area"] + eps)
            val_history.append(val_dice)
            if val_dice > best_val:
                best_val, best_epoch = val_dice, epoch + 1
                best_state = {
                    k: t.detach().cpu().clone() for k, t in head.state_dict().items()
                }
            val_text = f" | val dice {val_dice:.4f}"
            if mlrun is not None:
                mlrun.log_metric(f"fold_{fold_idx}_val_dice", val_dice, step=epoch)

        print(
            f" fold {fold_dir.name} | epoch {epoch + 1}/{epochs} | lr {epoch_lr:.2e} | loss {epoch_loss:.4f} | dice {train_dice:.4f} | acc {train_acc:.4f}{val_text} | {train_time:.0f}s train, {time.time() - start:.0f}s total"
        )

        if mlrun is not None:
            #  global step across folds keeps curves distinct per fold
            mlrun.log_metric(f"fold_{fold_idx}_train_loss", epoch_loss, step=epoch)
            mlrun.log_metric(f"fold_{fold_idx}_train_dice", train_dice, step=epoch)
            mlrun.log_metric(f"fold_{fold_idx}_train_acc", train_acc, step=epoch)

        stopped_epoch = epoch + 1
        stop = bool(
            select_on_val and patience > 0 and stopped_epoch - best_epoch >= patience
        )
        if resume_path is not None:
            atomic_torch_save(
                {
                    "settings": settings,
                    "epoch": stopped_epoch,
                    "stopped": stop,
                    "head": head.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(),
                    "best_state": best_state,
                    "best_val": best_val,
                    "best_epoch": best_epoch,
                    "val_history": val_history,
                    "lr_history": lr_history,
                    "rng": get_rng_state(),
                },
                resume_path,
            )
        if stop:
            if stopped_epoch < epochs:
                print(
                    f" fold {fold_dir.name} | early stop after epoch {stopped_epoch}: "
                    f"no val Dice gain for {patience} epochs"
                )
            break

    if best_state is not None:
        head.load_state_dict(best_state)
        print(
            f" fold {fold_dir.name} | selected epoch {best_epoch} "
            f"(val dice {best_val:.4f})"
        )
    if mlrun is not None:
        mlrun.log_metric(f"fold_{fold_idx}_selected_epoch", best_epoch)
        mlrun.log_metric(f"fold_{fold_idx}_stopped_epoch", stopped_epoch)
    info = {
        "selected_epoch": best_epoch,
        "best_val_dice": best_val if best_state is not None else None,
        "val_dice": val_history,
        "lr": lr_history,
        "stopped_epoch": stopped_epoch,
    }
    return head, detector, info


@torch.no_grad()
def evaluate_fold(
    head,
    detector,
    fold_dir: Path,
    cfg: HeadConfig,
    device: str,
    batch_size: int,
    presence_min_pixels: int = 20,
    role: str = "test",
    pos_weight: float = 1.0,
    collect_images: bool = False,
    thumb_size: int = 128,
    cutoff: tuple[float, int, float] | None = None,
) -> dict:
    """
    Evaluate the head and, as a baseline, the frozen detector on one split.

    With collect_images, also returns per-image rows (ground-truth area and
    each model's area and intersection) for the head-vs-detector diagnostic,
    and thumb_size thumbnails of image, ground truth and both masks for the
    example grid. These reuse the predictions already made here.

    The top-level head counts (inter, pred_area, correct) use the default
    rule, probability > 0.5. With cutoff=(threshold, min_area, gate_conf),
    tuned on validation by tune_cutoffs, the same probabilities are also
    scored under that rule (tuned_inter, tuned_pred_area, tuned_correct),
    and rows and thumbnails carry both. With a gate, the detector runs down
    to GATE_MIN_CONF for the gate; the head and the detector baseline still
    use only the detections above its usual confidence.

    One predict call per batch gives both the boxes the head uses and the
    detector's own merged masks, so the baseline costs no extra inference.
    Returns pixel counts for pooled Dice, image-level counts for the
    mask-derived accuracy (predicted area > presence_min_pixels vs
    non-empty ground truth) for head and detector, the mean loss, and one
    box IoU per ground-truth tumour image (top-confidence detector box vs
    the first polygon's box; 0.0 when the detector finds no box).
    """
    head.eval()
    ds = FoldImageDataset(fold_dir, role, cfg.image_size)
    loader = DataLoader(ds, batch_size=batch_size, collate_fn=collate, shuffle=False)

    out = dict.fromkeys(
        ("inter", "pred_area", "gt_area", "correct", "total"), 0
    ) | dict.fromkeys(
        (
            "det_inter",
            "det_pred_area",
            "det_correct",
            "tuned_inter",
            "tuned_pred_area",
            "tuned_correct",
        ),
        0,
    )
    running_loss = 0.0
    box_ious: list[float] = []
    rows: list[dict] = []
    thumbs: dict[str, dict] = {}

    for batch in loader:
        images = batch["image"].to(device)
        targets = batch["mask"].unsqueeze(1).to(device)

        feats = detector.extract_features(images)
        gate = cutoff is not None and cutoff[2] > 0
        dets = detector.detect(
            batch["path"],
            mask_size=cfg.image_size,
            conf=GATE_MIN_CONF if gate else None,
        )
        head_boxes = detector.strong(dets)
        logits = head(feats, head_boxes)
        loss = seg_objective(logits, targets, pos_weight)
        running_loss += loss.item()
        probs = logits.sigmoid()
        pred = (probs > DEFAULT_CUTOFF[0]).float()
        if cutoff is not None:
            prob_np = probs[:, 0].float().cpu().numpy()
            tuned = torch.from_numpy(
                np.stack(
                    [
                        apply_cutoff(
                            p, *cutoff, boxes=dets.boxes[j], scores=dets.scores[j]
                        )
                        for j, p in enumerate(prob_np)
                    ]
                )
            )
            tuned = tuned.float().unsqueeze(1).to(device)
        else:
            tuned = pred

        out["inter"] += int((pred * targets).sum().item())
        out["pred_area"] += int(pred.sum().item())
        out["gt_area"] += int(targets.sum().item())

        gt_area_per_image = targets.flatten(1).sum(dim=1)
        actual_has_tumour = gt_area_per_image > 0
        pred_has_tumour = pred.flatten(1).sum(dim=1) > presence_min_pixels
        out["correct"] += int((pred_has_tumour == actual_has_tumour).sum().item())
        out["total"] += targets.shape[0]
        out["tuned_inter"] += int((tuned * targets).sum().item())
        out["tuned_pred_area"] += int(tuned.sum().item())
        tuned_has_tumour = tuned.flatten(1).sum(dim=1) > presence_min_pixels
        out["tuned_correct"] += int(
            (tuned_has_tumour == actual_has_tumour).sum().item()
        )

        # Detector baseline on the same images, same rules.
        det = torch.from_numpy(np.stack(dets.masks)).float().unsqueeze(1).to(device)
        out["det_inter"] += int((det * targets).sum().item())
        out["det_pred_area"] += int(det.sum().item())
        det_has_tumour = det.flatten(1).sum(dim=1) > presence_min_pixels
        out["det_correct"] += int((det_has_tumour == actual_has_tumour).sum().item())

        for i in range(targets.shape[0]):
            if not batch["has_box"][i]:
                continue
            boxes = head_boxes[i]
            if boxes.shape[0] == 0:
                box_ious.append(0.0)
            else:
                box_ious.append(box_iou_xyxy(boxes[0], batch["gt_box"][i]))

        if collect_images:
            for i, path in enumerate(batch["path"]):
                name = Path(path).name
                g, h, d = targets[i, 0], tuned[i, 0], det[i, 0]
                h0 = pred[i, 0]
                rows.append(
                    {
                        "image": name,
                        "gt_area": int(g.sum().item()),
                        "head_area": int(h.sum().item()),
                        "head_inter": int((h * g).sum().item()),
                        "head_default_area": int(h0.sum().item()),
                        "head_default_inter": int((h0 * g).sum().item()),
                        "detector_area": int(d.sum().item()),
                        "detector_inter": int((d * g).sum().item()),
                    }
                )
                small = (thumb_size, thumb_size)
                img = (batch["image"][i, 0].numpy() * 255).astype(np.uint8)
                thumbs[name] = {
                    "image": cv2.resize(img, small, interpolation=cv2.INTER_AREA),
                    **{
                        k: cv2.resize(
                            m.cpu().numpy().astype(np.uint8),
                            small,
                            interpolation=cv2.INTER_NEAREST,
                        )
                        for k, m in (("gt", g), ("head", h), ("detector", d))
                    },
                }

    out["loss"] = running_loss / len(loader)
    out["box_ious"] = box_ious
    if collect_images:
        out["rows"], out["thumbs"] = rows, thumbs
    return out


def load_finished_head(head_path: Path, weights: Path, device: str):
    """Rebuild a saved head, its detector, training record and cut-off."""
    ck = torch.load(head_path, map_location=device, weights_only=False)
    if "info" not in ck:
        raise SystemExit(
            f"{head_path} has no training record (saved by an older version); "
            "delete it to retrain this fold"
        )
    cfg = HeadConfig(**ck["head_config"])
    head = buildHead(cfg).to(device)
    head.load_state_dict(ck["head_state_dict"])
    detector = FrozenYOLOFeatures(str(weights), imgsz=cfg.image_size)
    detector.model.to(device)
    return head, detector, ck["info"], ck["cutoff_tuning"], cfg


@torch.no_grad()
def tune_cutoffs(
    head,
    detector,
    fold_dir: Path,
    cfg: HeadConfig,
    device: str,
    batch_size: int,
) -> dict | None:
    """
    Pick the head's decision cut-off on the fold's VALIDATION split.

    Grid-searches the pixel threshold, the minimum component area and the
    detector local-gate confidence (utils.cutoffs) for the highest pooled
    val Dice, accumulating counts batch by batch, so no probability maps
    are stored. The head gets its usual boxes; the gate sees the detector's
    boxes down to GATE_MIN_CONF. Only fold_dir/val is
    read; there is deliberately no role argument, so the test split cannot
    influence the choice. Returns None when val has no images.
    """
    ds = FoldImageDataset(fold_dir, "val", cfg.image_size)
    assert ds.image_dir.parent.name == "val", ds.image_dir
    if len(ds) == 0:
        return None
    head.eval()
    grid = CutoffGrid()
    loader = DataLoader(ds, batch_size=batch_size, collate_fn=collate, shuffle=False)
    for batch in loader:
        images = batch["image"].to(device)
        feats = detector.extract_features(images)
        dets = detector.detect(batch["path"], conf=GATE_MIN_CONF)
        probs = head(feats, detector.strong(dets)).sigmoid()[:, 0].float().cpu().numpy()
        grid.add(probs, batch["mask"].numpy() > 0, dets.boxes, dets.scores)
    return grid.best()


def accumulate_fold_dice(
    head,
    detector,
    fold_dir: Path,
    cfg: HeadConfig,
    device: str,
    batch_size: int,
    presence_min_pixels: int = 20,
    role: str = "test",
    pos_weight: float = 1.0,
) -> tuple[int, int, int, float, int, int]:
    """
    Return (intersection, pred_area, gt_area, test_loss, correct, total) over a fold's test images
    """
    r = evaluate_fold(
        head,
        detector,
        fold_dir,
        cfg,
        device,
        batch_size,
        presence_min_pixels=presence_min_pixels,
        role=role,
        pos_weight=pos_weight,
    )
    return (
        r["inter"],
        r["pred_area"],
        r["gt_area"],
        r["loss"],
        r["correct"],
        r["total"],
    )


def box_iou_summary(ious: list[float]) -> tuple[float, float]:
    """Mean IoU and the fraction with IoU >= 0.5; (0, 0) for an empty list."""
    if not ious:
        return 0.0, 0.0
    arr = np.asarray(ious, dtype=np.float64)
    return float(arr.mean()), float((arr >= 0.5).mean())


TUNED_DEFAULTS = {
    "lr": 1e-4,
    "batch_size": 16,
    "dropout": 0.0,
    "embed_dim": HeadConfig.embed_dim,
    "pos_weight": 55.0,
}
TUNED_TYPES = {
    "lr": float,
    "batch_size": int,
    "dropout": float,
    "embed_dim": int,
    "pos_weight": float,
}


def fheo_params_path(args: argparse.Namespace, fold: int) -> Path | None:
    """The FHEO file for this fold: --fheo-params with {fold} filled in."""
    if args.fheo_params is None:
        return None
    return Path(str(args.fheo_params).format(fold=fold))


def resolve_hyperparameters(
    args: argparse.Namespace, fold: int = 0
) -> tuple[dict, dict[str, str]]:
    """
    Decide each tunable hyperparameter for one fold and where it came from.

    Precedence, highest first: an explicit command-line flag, then the FHEO
    best_params.json given with --fheo-params, then the built-in default
    (the paper's lr 1e-4 and batch 16, HeadConfig's embed_dim, dropout
    0.0). A flag beats the file so a single run can still override one
    tuned value.

    The FHEO file must have been tuned on this same fold (its train and val
    subsets). Every other fold's train or val contains this fold's test
    subset, so parameters tuned there have seen this fold's test images.
    A mismatch, or an older file that does not record its fold, stops the
    run unless --allow-fheo-leak is given.
    """
    fheo = {}
    path = fheo_params_path(args, fold)
    if path is not None:
        if not path.exists():
            raise SystemExit(f"FHEO params not found: {path}")
        data = json.loads(path.read_text())
        fheo = data.get("best_params", data)
        tuned_aug = data.get("augment")
        if tuned_aug is not None and tuned_aug != args.augment:
            print(
                f"WARNING: {path} was tuned with augment={tuned_aug} but this "
                f"run uses augment={args.augment}"
            )
        tuned_for = data.get("final_epochs")
        if tuned_for is not None and tuned_for != args.epochs:
            print(
                f"WARNING: {path} was tuned for a {tuned_for}-epoch schedule but "
                f"this run uses --epochs {args.epochs}; the tuned lr assumed "
                "the other schedule"
            )
        tuned_on = data.get("fold")
        if tuned_on != f"fold_{fold}":
            msg = (
                f"{path} was tuned on {tuned_on or 'an unrecorded fold'}, not "
                f"fold_{fold}: its train/val data include fold_{fold}'s test "
                "images, so the test score would be optimistic. Tune each fold "
                "on its own split (fheo.py --fold-dir .../fold_K) and pass "
                "--fheo-params 'outputs/fheo/fold_{fold}/best_params.json'"
            )
            if not args.allow_fheo_leak:
                raise SystemExit(msg)
            print(f"WARNING (--allow-fheo-leak): {msg}")
        ignored = sorted(set(fheo) - set(TUNED_DEFAULTS))
        if ignored:
            print(f"ignoring FHEO keys the head does not use: {ignored}")

    values, sources = {}, {}
    for name, default in TUNED_DEFAULTS.items():
        cli = getattr(args, name)
        if cli is not None:
            values[name], sources[name] = cli, "flag"
        elif name in fheo:
            values[name], sources[name] = fheo[name], "fheo"
        else:
            values[name], sources[name] = default, "default"
        values[name] = TUNED_TYPES[name](values[name])
    return values, sources


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Training the relational head across folds, frozen two-stage."
    )

    parser.add_argument(
        "--folds-root", type=Path, default=Path("outputs/ultralytics_folds")
    )
    parser.add_argument(
        "--detector-project",
        type=Path,
        default=Path("runs/segment_cv"),
        help="where train_folds.py wrote each fold's weights",
    )
    parser.add_argument("--output", type=Path, default=Path("runs/relational_head"))
    parser.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="folds in the CV; the summary covers every fold with results",
    )
    parser.add_argument(
        "--only-fold",
        type=int,
        default=None,
        help="train and test one fold, then re-summarise all folds that have "
        "results (for splitting a 5-fold run over sessions)",
    )
    parser.add_argument("--epochs", type=int, default=50)
    # Tunable hyperparameters default to None so an explicit flag can be told
    # apart from the default; resolve_hyperparameters fills them in.
    parser.add_argument(
        "--batch-size", type=int, default=None, help="default 16 (paper)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="peak lr, cosine-annealed; default 1e-4 (paper)",
    )
    parser.add_argument("--dropout", type=float, default=None, help="default 0.0")
    parser.add_argument(
        "--embed-dim", type=int, default=None, help="head embedding width; default 128"
    )
    parser.add_argument(
        "--fheo-params",
        type=Path,
        default=None,
        help="FHEO best_params.json; '{fold}' in the path is replaced by "
        "the fold index. Its values replace the defaults, explicit flags "
        "above still win",
    )
    parser.add_argument(
        "--select-on-val",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep the epoch with the best val Dice (default) or the last",
    )
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="augment training images (flip, rotation, zoom, intensity); "
        "--no-augment turns it off. Val and test are never augmented",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="stop after this many epochs without a val Dice gain; 0 disables. "
        "Only with --select-on-val. Not in the paper: since the epoch is "
        "already selected on val, this only saves time",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="each fold's head training is seeded with seed + fold",
    )
    parser.add_argument(
        "--allow-fheo-leak",
        action="store_true",
        help="use FHEO params tuned on another fold (test images leak)",
    )
    parser.add_argument(
        "--pos-weight",
        type=float,
        default=None,
        help="BCE weight on tumour pixels (1.0 disables it); default 55, or "
        "the fold's FHEO value with --fheo-params. Not tuned in the paper",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument(
        "--no-mlflow", action="store_true", help="disable MLflow logging"
    )
    parser.add_argument(
        "--mlflow-experiment", default="relational_head", help="MLflow experiment name"
    )
    parser.add_argument(
        "--mlflow-run-name", default="two_stage_cv", help="MLflow run name"
    )
    parser.add_argument(
        "--mlflow-uri",
        default="",
        help="MLflow tracking URI; empty uses local ./mlruns",
    )
    return parser.parse_args()


FOLD_CSV_COLUMNS = (
    "fold",
    "dice",
    "acc",
    "dice_default",
    "acc_default",
    "threshold",
    "min_area",
    "gate_conf",
    "detector_dice",
    "detector_acc",
    "box_iou",
    "selected_epoch",
)
ACROSS_FOLD_METRICS = {
    "dice": "dice",
    "acc_mask_derived": "acc",
    "dice_default_cutoff": "dice_default",
    "acc_mask_derived_default_cutoff": "acc_default",
    "detector_dice": "detector_dice",
    "box_iou": "box_iou",
}


def mean_sd(values: list[float]) -> dict:
    """Mean and sample SD (ddof=1) across folds; SD is None for one fold."""
    arr = np.asarray(values, dtype=np.float64)
    sd = float(arr.std(ddof=1)) if arr.size > 1 else None
    return {"mean": float(arr.mean()), "sd": sd, "n": int(arr.size)}


def summarise_folds(per_fold: dict[int, dict]) -> dict:
    """
    Pooled metrics over all folds' test images, plus mean +/- SD across folds.

    Pooled Dice sums intersections and areas over every test image; the
    across-fold mean +/- SD treats each fold's metric as one sample, as the
    paper reports it (its Table 3 lists per-fold values).
    """
    eps = 1e-7
    tot = {
        k: sum(r[k] for r in per_fold.values())
        for k in (
            "intersection",
            "pred_area",
            "gt_area",
            "correct",
            "total",
            "detector_intersection",
            "detector_pred_area",
            "detector_correct",
            "box_iou_n",
            "box_iou_sum",
            "box_iou_hits",
            "intersection_default",
            "pred_area_default",
            "correct_default",
        )
    }
    n_img, n_box = tot["total"], tot["box_iou_n"]
    return {
        "folds": sorted(per_fold),
        "pooled_dice": (2 * tot["intersection"] + eps)
        / (tot["pred_area"] + tot["gt_area"] + eps),
        "pooled_acc": tot["correct"] / n_img if n_img else 0.0,
        "pooled_dice_default_cutoff": (2 * tot["intersection_default"] + eps)
        / (tot["pred_area_default"] + tot["gt_area"] + eps),
        "pooled_acc_default_cutoff": tot["correct_default"] / n_img if n_img else 0.0,
        "pooled_detector_dice": (2 * tot["detector_intersection"] + eps)
        / (tot["detector_pred_area"] + tot["gt_area"] + eps),
        "pooled_detector_acc": tot["detector_correct"] / n_img if n_img else 0.0,
        "pooled_box_iou": tot["box_iou_sum"] / n_box if n_box else 0.0,
        "pooled_box_iou_at_0.5": tot["box_iou_hits"] / n_box if n_box else 0.0,
        "pooled_box_iou_n": n_box,
        "across_folds": {
            name: mean_sd([r[key] for r in per_fold.values()])
            for name, key in ACROSS_FOLD_METRICS.items()
        }
        if per_fold
        else {},
        "notes": {
            "acc": "mask-derived: predicted area > 20 px vs non-empty ground truth",
            "cutoff": "head metrics use each fold's val-tuned cut-off (threshold, "
            "min component area, detector local-gate confidence: keep only head "
            "components touching a detector box of at least that confidence, the "
            "box scaled by 1.5); *_default_cutoff use probability > 0.5",
            "box_iou": "top-confidence detector box vs first-polygon box, "
            "tumour images only; 0.0 when the detector finds no box",
            "sd": "sample standard deviation (ddof=1) across folds",
        },
        "per_fold": per_fold,
    }


def write_fold_csv(per_fold: dict[int, dict], path: Path) -> None:
    """One row per fold, for paired tests on fold-wise metrics."""
    import csv

    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(FOLD_CSV_COLUMNS)
        for fold in sorted(per_fold):
            r = per_fold[fold]
            writer.writerow([fold] + [r.get(c, "") for c in FOLD_CSV_COLUMNS[1:]])


def main() -> int:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # Resolve every fold's hyperparameters up front so a leak or a missing
    # FHEO file stops the run before any training.
    run_folds = range(args.n_folds) if args.only_fold is None else [args.only_fold]
    fold_hp = {fold: resolve_hyperparameters(args, fold) for fold in run_folds}

    mlrun = MLflowRun(
        enabled=not args.no_mlflow,
        experiment_name=args.mlflow_experiment,
        run_name=args.mlflow_run_name,
        tracking_uri=args.mlflow_uri,
    )
    mlrun.log_params(
        {
            "epochs": args.epochs,
            "image_size": args.image_size,
            "n_folds": args.n_folds,
            "num_heads": HeadConfig.num_heads,
            "dilation": HeadConfig.dilation,
            "use_bilra_in_head": HeadConfig.use_bilra_in_head,
            "fheo_params": str(args.fheo_params) if args.fheo_params else "",
            "allow_fheo_leak": args.allow_fheo_leak,
        }
    )
    for fold, (hp, hp_source) in fold_hp.items():
        mlrun.log_params(
            {
                **{f"fold_{fold}_{k}": v for k, v in hp.items()},
                **{f"fold_{fold}_{k}_source": v for k, v in hp_source.items()},
            }
        )

    eps = 1e-7
    folds_to_run = range(args.n_folds) if args.only_fold is None else [args.only_fold]
    # Check every detector first so a missing one does not stop a long run
    # halfway.
    missing = [
        str(args.detector_project / f"fold_{k}/weights/best.pt")
        for k in folds_to_run
        if not (args.detector_project / f"fold_{k}/weights/best.pt").exists()
    ]
    if missing:
        raise SystemExit(
            "detector weights not found:\n  "
            + "\n  ".join(missing)
            + "\ntrain the YOLOv8 detectors (train_folds.py) first"
        )
    # best.pt exists from the first epoch on, so also require that the
    # detector's training finished (Ultralytics sets epoch -1 in last.pt).
    unfinished = []
    for k in folds_to_run:
        last = args.detector_project / f"fold_{k}/weights/last.pt"
        if last.exists():
            ck = torch.load(last, map_location="cpu", weights_only=False)
            if ck.get("epoch", -1) != -1 or ck.get("optimizer") is not None:
                unfinished.append(f"{last} (stopped after epoch {ck['epoch'] + 1})")
    if unfinished:
        raise SystemExit(
            "detector training did not finish:\n  "
            + "\n  ".join(unfinished)
            + "\nrerun train_folds.py for these folds; it resumes from last.pt"
        )

    for fold in folds_to_run:
        fold_dir = args.folds_root / f"fold_{fold}"
        weights = args.detector_project / f"fold_{fold}/weights/best.pt"

        hp, hp_source = fold_hp[fold]
        args.lr, args.batch_size = hp["lr"], hp["batch_size"]
        args.pos_weight = hp["pos_weight"]
        cfg = HeadConfig(
            image_size=args.image_size,
            embed_dim=hp["embed_dim"],
            dropout=hp["dropout"],
        )
        head_path = args.output / f"head_fold{fold}.pth"
        metrics_path = args.output / f"fold_{fold}_metrics.json"
        resume_path = args.output / f"head_fold{fold}_resume.pth"
        if head_path.exists() and metrics_path.exists():
            if "gate_conf" in json.loads(metrics_path.read_text()):
                print(
                    f"=== fold {fold}: already finished ({head_path.name} and "
                    f"{metrics_path.name} exist), skipping"
                )
                continue
            print(
                f"=== fold {fold}: scored with a cut-off that predates the detector "
                "gate; re-tuning it on val and re-scoring test (no retraining)"
            )
        print(f"=== training relational head, fold {fold} ==")
        print("hyperparameters (source: flag > fheo > default)")
        if args.fheo_params is not None:
            print(f"  fheo file: {fheo_params_path(args, fold)}")
        for name, value in hp.items():
            print(f"  {name}: {value} ({hp_source[name]})")

        if head_path.exists():
            # Trained and saved, but the test evaluation did not finish.
            print(
                f" fold {fold} | found the finished head {head_path}; re-scoring "
                "test without retraining"
            )
            head, detector, info, tuned, cfg = load_finished_head(
                head_path, weights, args.device
            )
            if "gate_conf" not in tuned:
                tuned = None  # older cut-off without the gate: tune again below
        else:
            seed_everything(args.seed + fold)
            head, detector, info = train_one_fold(
                fold_dir=fold_dir,
                weights=weights,
                cfg=cfg,
                device=args.device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                mlrun=mlrun,
                fold_idx=fold,
                pos_weight=args.pos_weight,
                select_on_val=args.select_on_val,
                patience=args.patience,
                augment=args.augment,
                resume_path=resume_path,
            )
            tuned = None

        if tuned is None:
            t0 = time.time()
            tuned = tune_cutoffs(
                head, detector, fold_dir, cfg, args.device, args.batch_size
            )
            if tuned is None:
                print(
                    f"WARNING: {fold_dir / 'val'} has no images; using the default "
                    f"cut-off {DEFAULT_CUTOFF}"
                )
                tuned = {
                    "threshold": DEFAULT_CUTOFF[0],
                    "min_area": DEFAULT_CUTOFF[1],
                    "gate_conf": DEFAULT_CUTOFF[2],
                    "val_dice_tuned": None,
                    "val_dice_default": None,
                    "val_images": 0,
                }
            tuned["tuning_seconds"] = time.time() - t0
            if tuned["val_dice_tuned"] is not None:
                print(
                    f" fold {fold} cut-off tuned on val: threshold "
                    f"{tuned['threshold']:.2f}, min area {tuned['min_area']} px, "
                    f"detector gate {tuned['gate_conf']:.2f} "
                    f"(val Dice {tuned['val_dice_default']:.4f} at default, "
                    f"{tuned['val_dice_best_ungated']:.4f} best without the gate -> "
                    f"{tuned['val_dice_tuned']:.4f}; {tuned['tuning_seconds']:.0f}s)"
                )
            # Weights, cut-off and training record together, so a later
            # re-score (or a rerun after a crash in the test evaluation)
            # reproduces them without retraining.
            atomic_torch_save(
                {
                    "head_state_dict": head.state_dict(),
                    "head_config": asdict(head.cfg),
                    "cutoff": {
                        "threshold": tuned["threshold"],
                        "min_area": tuned["min_area"],
                        "gate_conf": tuned["gate_conf"],
                    },
                    "cutoff_tuning": tuned,
                    "selected_epoch": info["selected_epoch"],
                    "info": info,
                    "hyperparameters": hp,
                },
                head_path,
            )
            resume_path.unlink(missing_ok=True)
        cut = (tuned["threshold"], tuned["min_area"], tuned["gate_conf"])

        r = evaluate_fold(
            head=head,
            detector=detector,
            fold_dir=fold_dir,
            cfg=cfg,
            device=args.device,
            batch_size=args.batch_size,
            pos_weight=args.pos_weight,
            collect_images=True,
            cutoff=cut,
        )
        # Headline: the val-tuned cut-off; the default (> 0.5) alongside.
        inter, pred, gt = r["tuned_inter"], r["tuned_pred_area"], r["gt_area"]
        test_loss, test_correct, test_total = (
            r["loss"],
            r["tuned_correct"],
            r["total"],
        )

        fold_dice = (2 * inter + eps) / (pred + gt + eps)
        test_acc = test_correct / test_total if test_total > 0 else 0.0
        dice_default = (2 * r["inter"] + eps) / (r["pred_area"] + gt + eps)
        acc_default = r["correct"] / test_total if test_total > 0 else 0.0
        det_dice = (2 * r["det_inter"] + eps) / (r["det_pred_area"] + gt + eps)
        det_acc = r["det_correct"] / test_total if test_total > 0 else 0.0
        box_iou, box_hit = box_iou_summary(r["box_ious"])
        record = {
            "fold": fold,
            "dice": fold_dice,
            "acc": test_acc,
            "intersection": inter,
            "pred_area": pred,
            "gt_area": gt,
            "test_loss": test_loss,
            "detector_dice": det_dice,
            "detector_acc": det_acc,
            "detector_intersection": r["det_inter"],
            "detector_pred_area": r["det_pred_area"],
            "box_iou": box_iou,
            "box_iou_at_0.5": box_hit,
            "box_iou_n": len(r["box_ious"]),
            "box_iou_sum": float(sum(r["box_ious"])),
            "box_iou_hits": int(sum(v >= 0.5 for v in r["box_ious"])),
            "correct": test_correct,
            "total": test_total,
            "threshold": cut[0],
            "min_area": cut[1],
            "gate_conf": cut[2],
            "cutoff_tuning": tuned,
            "dice_default": dice_default,
            "acc_default": acc_default,
            "intersection_default": r["inter"],
            "pred_area_default": r["pred_area"],
            "correct_default": r["correct"],
            "detector_correct": r["det_correct"],
            "selected_epoch": info["selected_epoch"],
            "stopped_epoch": info["stopped_epoch"],
            "best_val_dice": info["best_val_dice"],
            "val_dice_per_epoch": info["val_dice"],
            "hyperparameters": hp,
            "hyperparameter_sources": hp_source,
            "settings": {
                "epochs": args.epochs,
                "select_on_val": args.select_on_val,
                "patience": args.patience,
                "augment": args.augment,
                "image_size": args.image_size,
            },
        }
        rows = [{"fold": fold, **row} for row in r["rows"]]
        write_rows_csv(rows, args.output / f"fold_{fold}_test_images.csv")
        diag = diagnose(rows)
        record["diagnostic"] = diag
        record["diagnostic_default_cutoff"] = diagnose(rows, head_key="head_default")
        record["example_images"] = save_example_grid(
            rows, r["thumbs"], args.output / f"fold_{fold}_examples.png"
        )
        for key, value in mlflow_metrics(diag, f"fold_{fold}_diag_").items():
            mlrun.log_metric(key, value)
        (args.output / f"fold_{fold}_metrics.json").write_text(
            json.dumps(record, indent=2)
        )
        print(
            f" fold {fold} test loss {test_loss:.4f} | selected epoch "
            f"{info['selected_epoch']}\n"
            f"   head, tuned cut-off   | dice {fold_dice:.4f} | acc (mask-derived) "
            f"{test_acc:.4f}\n"
            f"   head, default (>0.5)  | dice {dice_default:.4f} | acc (mask-derived) "
            f"{acc_default:.4f}\n"
            f"   detector              | dice {det_dice:.4f} | acc (mask-derived) {det_acc:.4f}\n"
            f"   detector box IoU {box_iou:.4f} | IoU>=0.5 {box_hit:.4f} "
            f"(n={len(r['box_ious'])} tumour images)"
        )
        print("   head (val-tuned cut-off) vs detector:")
        print(format_table(diag))
        for key, value in (
            ("test_loss", test_loss),
            ("test_dice", fold_dice),
            ("test_acc", test_acc),
            ("test_dice_default_cutoff", dice_default),
            ("test_acc_default_cutoff", acc_default),
            ("cutoff_threshold", cut[0]),
            ("cutoff_min_area", cut[1]),
            ("cutoff_gate_conf", cut[2]),
            ("detector_dice", det_dice),
            ("detector_acc", det_acc),
            ("test_box_iou", box_iou),
            ("test_box_iou_at_0.5", box_hit),
        ):
            mlrun.log_metric(f"fold_{fold}_{key}", value, step=args.epochs)

    # Summarise every fold that has results, including folds trained in
    # earlier sessions (--only-fold), so a 5-fold run can be split.
    per_fold = {}
    for fold in range(args.n_folds):
        path = args.output / f"fold_{fold}_metrics.json"
        if path.exists():
            per_fold[fold] = json.loads(path.read_text())
    absent = [k for k in range(args.n_folds) if k not in per_fold]
    if absent:
        print(
            f"\nWARNING: no results yet for folds {absent}; summary covers "
            f"folds {sorted(per_fold)} only"
        )
    settings = {
        json.dumps(r.get("settings"), sort_keys=True) for r in per_fold.values()
    }
    if len(settings) > 1:
        print(
            "\nWARNING: the summarised folds were trained with different "
            f"settings: {sorted(settings)}; delete stale fold_K_metrics.json "
            "files from earlier runs if that is not intended"
        )
    report = summarise_folds(per_fold)
    all_rows = []
    for fold in per_fold:
        csv_path = args.output / f"fold_{fold}_test_images.csv"
        if csv_path.exists():
            all_rows += read_rows_csv(csv_path)
    if all_rows:
        report["diagnostic"] = diagnose(all_rows)
        report["diagnostic_default_cutoff"] = diagnose(
            all_rows, head_key="head_default"
        )
        for key, value in mlflow_metrics(report["diagnostic"], "diag_").items():
            mlrun.log_metric(key, value)
    (args.output / "pooled_metrics.json").write_text(json.dumps(report, indent=2))
    write_fold_csv(per_fold, args.output / "per_fold_metrics.csv")

    for key in (
        "pooled_dice",
        "pooled_acc",
        "pooled_dice_default_cutoff",
        "pooled_acc_default_cutoff",
        "pooled_detector_dice",
        "pooled_detector_acc",
        "pooled_box_iou",
        "pooled_box_iou_at_0.5",
    ):
        mlrun.log_metric(key, report[key])
    for name, stats in report["across_folds"].items():
        mlrun.log_metric(f"mean_{name}", stats["mean"])
        if stats["sd"] is not None:
            mlrun.log_metric(f"sd_{name}", stats["sd"])
    mlrun.end()

    print(f"\npooled over the test sets of folds {sorted(per_fold)}")
    print(
        f"  head, tuned cut-off   | dice {report['pooled_dice']:.4f} | acc "
        f"(mask-derived) {report['pooled_acc']:.4f}\n"
        f"  head, default (>0.5)  | dice {report['pooled_dice_default_cutoff']:.4f} "
        f"| acc (mask-derived) {report['pooled_acc_default_cutoff']:.4f}\n"
        f"  detector              | dice {report['pooled_detector_dice']:.4f} | acc "
        f"(mask-derived) {report['pooled_detector_acc']:.4f}\n"
        f"  detector box IoU {report['pooled_box_iou']:.4f} | IoU>=0.5 "
        f"{report['pooled_box_iou_at_0.5']:.4f} (n={report['pooled_box_iou_n']} "
        "tumour images)"
    )
    print(f"mean +/- SD across folds (n={len(per_fold)}, sample SD)")
    for name, stats in report["across_folds"].items():
        sd = "n/a" if stats["sd"] is None else f"{stats['sd']:.4f}"
        print(f"  {name:32s} {stats['mean']:.4f} +/- {sd}")
    if "diagnostic" in report:
        print(
            "head (val-tuned cut-off) vs detector, all test images of folds "
            f"{sorted(per_fold)}"
        )
        print(format_table(report["diagnostic"]))
    print(f"metrics written to {args.output / 'pooled_metrics.json'}")
    print(f"per-fold table written to {args.output / 'per_fold_metrics.csv'}")
    print(
        f"per-image tables and example grids: {args.output}/fold_K_test_images.csv, "
        "fold_K_examples.png"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
