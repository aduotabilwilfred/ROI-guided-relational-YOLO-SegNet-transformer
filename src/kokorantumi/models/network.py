"""The network.

YOLOv8s (one class) with a BiFormer bottleneck in place of SPPF, followed by a
decoder that works only inside tumour regions: ROI-Align at four scales, one
relational transformer block per scale (Eqs. 15-20) and an all-MLP fusion
(Eqs. 11-14). A small head on N5 classifies the whole image.

Boxes are xyxy in input-image pixels throughout.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.flop_counter import FlopCounterMode
from torchvision import ops
from ultralytics.nn.tasks import DetectionModel

from ..config import Config
from .attention import BiLevelRoutingAttention

TARGET_PARAMS, TARGET_GFLOPS = 12.3e6, 18.6e9  # the paper's
SPPF_INDEX = 9
FEATURE_LAYERS = (2, 15, 18, 21)  # P2, N3, N4, N5
FEATURE_CHANNELS = (64, 128, 256, 512)
FEATURE_STRIDES = (4, 8, 16, 32)
ROI_GRIDS = (32, 16, 8, 4)  # a virtual 128 x 128 crop at strides 4..32
MASK_SIZE = 128  # resolution of the training target inside an ROI


def conv_bn(c_in: int, c_out: int, k: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, k, padding=k // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.SiLU(),
    )


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class BiFormerBottleneck(nn.Module):
    """512 -> 256 -> BiFormer block -> 512. Stands where SPPF stood."""

    def __init__(self, channels: int = 512, dim: int = 256):
        super().__init__()
        self.reduce = conv_bn(channels, dim)
        self.position = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.norm1 = LayerNorm2d(dim)
        self.attention = BiLevelRoutingAttention(dim, num_heads=8, n_regions=4, topk=4)
        self.attention.lce = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.norm2 = LayerNorm2d(dim)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, 3 * dim, 1), nn.GELU(), nn.Conv2d(3 * dim, dim, 1)
        )
        self.expand = conv_bn(dim, channels)

    def forward(self, x):
        x = self.reduce(x)
        x = x + self.position(x)
        x = x + self.attention(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return self.expand(x)


class AttentionHead(nn.Module):
    """One RTrB head: query from f_m, key and value from `source`."""

    def __init__(self, dim: int, residual: str):
        super().__init__()
        self.q = nn.Conv2d(dim, dim // 8, 3, padding=1)
        self.k = nn.Conv2d(dim, dim // 8, 3, padding=1)
        self.v = nn.Conv2d(dim, dim // 2, 1)
        self.w = nn.Sequential(
            nn.Conv2d(dim // 2, dim, 1, bias=False), nn.BatchNorm2d(dim)
        )
        self.residual = residual

    def forward(self, f_m, source):
        b, _, h, w = f_m.shape
        q = self.q(f_m).flatten(2).transpose(1, 2)  # (B, Nq, d)
        k = self.k(source).flatten(2)  # (B, d, Nk)
        v = self.v(source).flatten(2).transpose(1, 2)  # (B, Nk, E/2)
        weights = (q @ k * q.shape[-1] ** -0.5).softmax(dim=-1)
        attended = (weights @ v).transpose(1, 2).reshape(b, -1, h, w)
        attended = self.w(attended)
        return attended * f_m if self.residual == "mul" else attended + f_m


class RTrB(nn.Module):
    """Self-attention over the tumour box plus cross-attention to its
    surroundings, concatenated (2E channels) and fused back to E."""

    def __init__(self, dim: int, mode: str = "both", residual: str = "add"):
        super().__init__()
        if mode not in ("both", "sa", "ca"):
            raise ValueError(f"attention must be both, sa or ca, not {mode!r}")
        self.sa = AttentionHead(dim, residual) if mode != "ca" else None
        self.ca = AttentionHead(dim, residual) if mode != "sa" else None
        self.fuse = conv_bn(dim * (2 if mode == "both" else 1), dim)

    def forward(self, f_m, f_w):
        heads = []
        if self.sa is not None:
            heads.append(self.sa(f_m, f_m))
        if self.ca is not None:
            heads.append(self.ca(f_m, f_w))
        return self.fuse(torch.cat(heads, dim=1))


def expand_boxes(boxes: torch.Tensor, scale: float, size: int) -> torch.Tensor:
    """Scale boxes about their centres, snap to whole pixels, clip to the image."""
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2
    half = (boxes[:, 2:] - boxes[:, :2]) * scale / 2
    low = (centre - half).floor().clamp(0, size - 1)
    high = (centre + half).ceil().clamp(1, size)
    high = torch.maximum(high, low + 1)
    return torch.cat([low, high], dim=1)


class RelationalDecoder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        dim = cfg.embed_dim
        self.embed = nn.ModuleList(nn.Conv2d(c, dim, 1) for c in FEATURE_CHANNELS)
        self.blocks = (
            nn.ModuleList(RTrB(dim, cfg.attention, cfg.residual) for _ in ROI_GRIDS)
            if cfg.use_rtrb
            else None
        )
        self.fuse = conv_bn(dim * len(ROI_GRIDS), dim)
        self.predict = nn.Conv2d(dim, 1, 1)

    def forward(self, features, boxes, batch_index):
        """boxes: (K, 4) detector or ground-truth boxes. batch_index: (K,).

        Returns (K, 1, 32, 32) logits covering each box expanded by tumour_scale.
        """
        size = self.cfg.image_size
        inner = expand_boxes(boxes, self.cfg.tumour_scale, size)
        outer = expand_boxes(boxes, self.cfg.context_scale, size)
        index = batch_index.to(inner.dtype)[:, None]
        rois_m = torch.cat([index, inner], dim=1)
        rois_w = torch.cat([index, outer], dim=1)

        scales = []
        for i, (feature, stride, grid) in enumerate(
            zip(features, FEATURE_STRIDES, ROI_GRIDS)
        ):
            f_m = self.embed[i](
                ops.roi_align(feature, rois_m, grid, 1.0 / stride, aligned=True)
            )
            if self.blocks is not None:
                f_w = ops.roi_align(feature, rois_w, grid, 1.0 / stride, aligned=True)
                if self.cfg.ring:
                    f_w = f_w * self._ring_mask(inner, outer, grid)
                f_m = self.blocks[i](f_m, self.embed[i](f_w))
            scales.append(
                F.interpolate(
                    f_m, size=ROI_GRIDS[0], mode="bilinear", align_corners=False
                )
            )
        return self.predict(self.fuse(torch.cat(scales, dim=1)))

    @staticmethod
    def _ring_mask(inner, outer, grid):
        """1 outside the tumour box, 0 inside, on the context box's grid."""
        steps = (torch.arange(grid, device=inner.device) + 0.5) / grid
        xs = outer[:, 0:1] + steps * (outer[:, 2:3] - outer[:, 0:1])
        ys = outer[:, 1:2] + steps * (outer[:, 3:4] - outer[:, 1:2])
        in_x = (xs >= inner[:, 0:1]) & (xs <= inner[:, 2:3])
        in_y = (ys >= inner[:, 1:2]) & (ys <= inner[:, 3:4])
        inside = in_y[:, :, None] & in_x[:, None, :]
        return (~inside)[:, None].float()


class Kokorantumi(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.detector = DetectionModel("yolov8s.yaml", nc=1, verbose=False)
        if cfg.pretrained:
            self._load_pretrained(cfg.pretrained)
        if cfg.use_biformer:
            old = self.detector.model[SPPF_INDEX]
            block = BiFormerBottleneck()
            block.i, block.f, block.type = old.i, old.f, "BiFormerBottleneck"
            self.detector.model[SPPF_INDEX] = block
        self.decoder = RelationalDecoder(cfg)
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(256, 1),
        )

    def _load_pretrained(self, path: str) -> None:
        """Copy every COCO weight whose shape matches the one-class model."""
        from ultralytics.nn.tasks import load_checkpoint
        from ultralytics.utils.downloads import attempt_download_asset

        source, _ = load_checkpoint(attempt_download_asset(path))
        self.detector.load(source, verbose=False)

    def encode(self, images):
        """Returns (features [P2, N3, N4, N5], detector output, image logits)."""
        x, outputs = images, []
        for layer in self.detector.model:
            if layer.f != -1:
                x = (
                    outputs[layer.f]
                    if isinstance(layer.f, int)
                    else [x if j == -1 else outputs[j] for j in layer.f]
                )
            x = layer(x)
            outputs.append(x)
        features = [outputs[i] for i in FEATURE_LAYERS]
        logits = self.classifier(features[-1].mean(dim=(2, 3)))[:, 0]
        return features, x, logits

    @torch.no_grad()
    def detections(self, raw, conf: float, limit: int):
        """Per image: (boxes, scores) after confidence filtering and NMS."""
        head = self.detector.model[-1]
        if self.training:
            decoded = head._inference(raw)
        else:
            decoded = raw[0]
        size = self.cfg.image_size
        results = []
        for prediction in decoded.float():
            scores = prediction[4]
            keep = scores >= conf
            cx, cy, w, h = prediction[:4][:, keep]
            boxes = torch.stack(
                [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1
            ).clamp(0, size)
            scores = scores[keep]
            top = scores.argsort(descending=True)[:1000]
            boxes, scores = boxes[top], scores[top]
            chosen = ops.nms(boxes, scores, self.cfg.nms_iou)[:limit]
            results.append((boxes[chosen], scores[chosen]))
        return results

    def paste(self, logits, boxes) -> torch.Tensor:
        """Union of ROI masks on an empty image-sized canvas of probabilities."""
        size = self.cfg.image_size
        canvas = torch.zeros(size, size, device=logits.device)
        expanded = expand_boxes(boxes, self.cfg.tumour_scale, size).long()
        for logit, (x1, y1, x2, y2) in zip(logits, expanded.tolist()):
            patch = F.interpolate(
                logit[None].float(),
                size=(y2 - y1, x2 - x1),
                mode="bilinear",
                align_corners=False,
            )[0, 0].sigmoid()
            canvas[y1:y2, x1:x2] = torch.maximum(canvas[y1:y2, x1:x2], patch)
        return canvas

    @torch.no_grad()
    def predict(self, images, oracle_boxes=None):
        """Inference. oracle_boxes (list per image) replaces the detector's ROI,
        to measure how much of the error the detector causes."""
        self.eval()
        features, raw, logits = self.encode(images)
        # Every box down to 0.001 is returned so mAP sees the whole ranking;
        # only boxes at or above cfg.conf become regions for the mask decoder.
        limit = max(100, self.cfg.max_rois)
        found = self.detections(raw, 0.001, limit)
        results = []
        for i, (boxes, scores) in enumerate(found):
            probability = float(logits[i].sigmoid())
            rois = boxes[scores >= self.cfg.conf][: self.cfg.max_rois]
            if oracle_boxes is not None:
                rois = oracle_boxes[i].to(images.device)
            if len(rois):
                index = torch.full((len(rois),), i, device=images.device)
                mask = self.paste(self.decoder(features, rois, index), rois)
            else:
                mask = images.new_zeros(images.shape[-2:])
            results.append(
                {
                    "mask": mask,
                    "probability": probability,
                    "boxes": boxes,
                    "scores": scores,
                }
            )
        return results


def budget(cfg: Config, device: str = "cpu") -> dict:
    """Count the parameters and FLOPs, against the paper's targets."""
    model = Kokorantumi(Config.from_dict({**cfg.to_dict(), "pretrained": ""}))
    model = model.to(device).eval()
    table = {
        name: sum(p.numel() for p in module.parameters())
        for name, module in (
            ("detector", model.detector),
            ("decoder", model.decoder),
            ("classifier", model.classifier),
        )
    }
    total = sum(table.values())
    image = torch.zeros(1, 3, cfg.image_size, cfg.image_size, device=device)
    with torch.no_grad():
        with FlopCounterMode(display=False) as counter:
            features = model.encode(image)[0]
        encoder = counter.get_total_flops()
        roi = torch.tensor([[100.0, 100.0, 300.0, 300.0]], device=device)
        with FlopCounterMode(display=False) as counter:
            model.decoder(features, roi, torch.zeros(1, device=device))
        decoder = counter.get_total_flops()
    return {
        "parameters": table,
        "total_parameters": total,
        "parameter_error_percent": round(100 * (total / TARGET_PARAMS - 1), 2),
        "gflops_detector": round(encoder / 1e9, 2),
        "gflops_per_roi": round(decoder / 1e9, 2),
        "gflops_one_roi": round((encoder + decoder) / 1e9, 2),
        "gflops_error_percent": round(
            100 * ((encoder + decoder) / TARGET_GFLOPS - 1), 2
        ),
    }
