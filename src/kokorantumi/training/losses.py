"""Detection, image classification and mask losses."""

from __future__ import annotations

import random
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torchvision import ops
from ultralytics.utils.loss import v8DetectionLoss

from ..config import Config
from ..models.network import MASK_SIZE, Kokorantumi, expand_boxes


def dice_loss(
    logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Soft Dice loss for binary segmentation.

    logits: (B, 1, H, W) raw scores. target: (B, 1, H, W) or (B, H, W) in {0,1}.
    """
    if target.dim() == 3:
        target = target.unsqueeze(1)
    probs = torch.sigmoid(logits)
    dims = (2, 3)
    inter = (probs * target).sum(dims)
    union = probs.sum(dims) + target.sum(dims)
    dice = (2 * inter + eps) / (union + eps)
    return 1 - dice.mean()


def teacher_boxes(truth, found, cfg: Config):
    """For each true box use the detector's box if it overlaps (IoU >= 0.5),
    half the time; otherwise a jittered copy of the true box. So the decoder
    always has a region to learn from, even before the detector works."""
    chosen = []
    predicted = found[0]
    for box in truth:
        use_truth = random.random() < cfg.gt_box_prob
        if not use_truth and len(predicted):
            ious = ops.box_iou(box[None], predicted)[0]
            if ious.max() >= 0.5:
                chosen.append(predicted[ious.argmax()])
                continue
        size = box[2:] - box[:2]
        centre = (box[:2] + box[2:]) / 2
        centre = centre + size * (torch.rand(2, device=box.device) * 0.2 - 0.1)
        half = size * (0.9 + 0.4 * random.random()) / 2
        chosen.append(torch.cat([centre - half, centre + half]))
    return torch.stack(chosen).clamp(0, cfg.image_size)


class Losses:
    def __init__(self, model: Kokorantumi):
        model.detector.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        self.detection = v8DetectionLoss(model.detector)

    def __call__(self, model, batch, device, joint: bool):
        cfg = model.cfg
        images = batch["image"].to(device)
        boxes = [b.to(device) for b in batch["boxes"]]
        features, raw, logits = model.encode(images)

        counts = [len(b) for b in boxes]
        index = torch.cat(
            [torch.full((n,), i, device=device) for i, n in enumerate(counts)]
        )
        every = torch.cat(boxes)
        xywh = torch.cat(
            [(every[:, :2] + every[:, 2:]) / 2, every[:, 2:] - every[:, :2]], 1
        )
        detection = self.detection(
            raw,
            {
                "batch_idx": index,
                "cls": torch.zeros(len(every), 1, device=device),
                "bboxes": xywh / cfg.image_size,
            },
        )[0].sum() / len(images)
        label = torch.tensor([float(n > 0) for n in counts], device=device)
        classification = F.binary_cross_entropy_with_logits(logits, label)
        total = detection + cfg.cls_weight * classification

        # Mask loss on tumour images only, one ROI per lesion.
        segmentation = images.new_zeros(())
        if joint and len(every):
            found = model.detections(raw, cfg.conf, 20)
            rois = torch.cat(
                [teacher_boxes(b, found[i], cfg) for i, b in enumerate(boxes) if len(b)]
            )
            predicted = model.decoder(features, rois, index)
            predicted = F.interpolate(
                predicted.float(), size=MASK_SIZE, mode="bilinear", align_corners=False
            )
            regions = expand_boxes(rois, cfg.tumour_scale, cfg.image_size)
            truth = ops.roi_align(
                batch["mask"].to(device),
                torch.cat([index[:, None].float(), regions], dim=1),
                MASK_SIZE,
                1.0,
                aligned=True,
            )
            truth = (truth > 0.5).float()
            segmentation = F.binary_cross_entropy_with_logits(predicted, truth)
            segmentation = segmentation + dice_loss(predicted, truth)
            total = total + cfg.mask_weight * segmentation
        parts = {
            "detection": float(detection.detach()),
            "classification": float(classification.detach()),
            "segmentation": float(segmentation.detach()),
        }
        return total, parts
