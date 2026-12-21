"""Test-time augmentation: merge the boxes found in several views of one image.

Weighted boxes fusion (Solovyev et al., arXiv 1910.13302) for a single class:
boxes that overlap are merged into one box, averaged by score, and a box seen
in only some of the views has its score scaled down by the share of views."""

from __future__ import annotations

import torch
from torchvision import ops


def flip_boxes(boxes: torch.Tensor, size: int) -> torch.Tensor:
    """Boxes (x1, y1, x2, y2) found in a left-right flipped image, mapped back."""
    out = boxes.clone()
    out[:, 0], out[:, 2] = size - boxes[:, 2], size - boxes[:, 0]
    return out


def fuse_boxes(views, iou: float = 0.55, limit: int = 100):
    """views: list of (boxes [n, 4], scores [n]). Returns fused (boxes, scores),
    best first."""
    count = len(views)
    boxes = torch.cat([b for b, _ in views]).float()
    scores = torch.cat([s for _, s in views]).float()
    if not len(scores):
        return boxes.reshape(0, 4), scores
    order = scores.argsort(descending=True)
    boxes, scores = boxes[order], scores[order]
    clusters: list[list[int]] = []
    fused = torch.zeros(0, 4, device=boxes.device)
    for i in range(len(scores)):
        if len(fused):
            overlap = ops.box_iou(boxes[i : i + 1], fused)[0]
            best = int(overlap.argmax())
            if overlap[best] > iou:
                clusters[best].append(i)
                members = torch.tensor(clusters[best], device=boxes.device)
                weight = scores[members][:, None]
                fused[best] = (boxes[members] * weight).sum(0) / weight.sum()
                continue
        clusters.append([i])
        fused = torch.cat([fused, boxes[i : i + 1]])
    out_scores = torch.stack(
        [
            scores[torch.tensor(c, device=boxes.device)].mean()
            * min(len(c), count)
            / count
            for c in clusters
        ]
    )
    top = out_scores.argsort(descending=True)[:limit]
    return fused[top], out_scores[top]
