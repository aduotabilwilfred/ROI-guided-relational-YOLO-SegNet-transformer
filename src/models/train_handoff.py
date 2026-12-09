from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn


@dataclass
class Detections:
    """
    One predict call's output for a batch of images.

    boxes  : per image (N_i, 4) normalised xyxy, highest confidence first.
    scores : per image (N_i,) confidences, same order as boxes.
    masks  : per image binary (size, size) uint8 union of the instance masks.
    """

    boxes: list[torch.Tensor]
    scores: list[torch.Tensor]
    masks: list[np.ndarray]


def merged_mask(result, size: int, min_conf: float = -1.0) -> np.ndarray:
    """
    Union of a result's instance masks (those with confidence > min_conf)
    as one binary (size, size) mask.

    With retina_masks=True the masks are in the image file's own frame; the
    fold images are already letterboxed to size x size, so no resize happens
    there. Any other image size is resized with nearest neighbour, the same
    way FoldImageDataset resizes the image the head sees.
    """
    if result.masks is None or len(result.masks) == 0:
        return np.zeros((size, size), dtype=np.uint8)
    data = result.masks.data.cpu().numpy()  # (n, h, w)
    data = data[result.boxes.conf.cpu().numpy() > min_conf]  # predict keeps conf > threshold
    if len(data) == 0:
        return np.zeros((size, size), dtype=np.uint8)
    union = (data.sum(axis=0) > 0).astype(np.uint8)
    if union.shape != (size, size):
        union = cv2.resize(union, (size, size), interpolation=cv2.INTER_NEAREST)
    return union


def _find_segment_source_layers(model: nn.Module) -> list[int]:
    """
    Return the layer indices that feed the Segment/Detect head.
    """
    for module in model.modules():
        if type(module).__name__ in ("Segment", "Detect"):
            f = module.f
            return list(f) if isinstance(f, (list, tuple)) else [f]
    raise RuntimeError("no Segment/Detect head found in model")


@torch.no_grad()
def _probe_layer_sizes(model: nn.Module, probe: int = 64) -> dict[int, tuple[int, int]]:
    """(channels, height) of every layer's output for a probe x probe input."""
    sizes: dict[int, tuple[int, int]] = {}
    hooks = [
        layer.register_forward_hook(
            lambda m, i, o, idx=idx: (
                sizes.__setitem__(idx, tuple(o.shape[1:3]))
                if torch.is_tensor(o)
                else None
            )
        )
        for idx, layer in enumerate(model.model)
    ]
    try:
        device = next(model.parameters()).device
        model(torch.zeros(1, 3, probe, probe, device=device))
    finally:
        for h in hooks:
            h.remove()
    return sizes


def _find_stride4_layer(
    sizes: dict[int, tuple[int, int]], probe: int = 64
) -> tuple[int, int]:
    """
    Index and channel count of the last layer whose output is at stride 4.

    In YOLOv8 that is the backbone's first C2f block (index 2: 32 channels
    in the nano model, 64 in the small one); the neck never returns to
    stride 4.
    """
    stride4 = [idx for idx, (_, hgt) in sizes.items() if hgt == probe // 4]
    if not stride4:
        raise RuntimeError("no stride-4 layer found in model")
    idx = max(stride4)
    return idx, sizes[idx][0]


class FrozenYOLOFeatures(nn.Module):
    """Wrap a trained YOLOv8 to yield frozen neck features and detected boxes.

    Parameters

    weights : path to trained YOLOv8-seg weights (a fold's best.pt).
    conf    : detection confidence threshold for box extraction.
    imgsz   : inference size (must match how the head expects features, 512).
    """

    def __init__(self, weights: str, conf: float = 0.25, imgsz: int = 512):
        super().__init__()
        from ultralytics import YOLO

        self.yolo = YOLO(weights)
        self.model = self.yolo.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.conf = conf
        self.imgsz = imgsz
        self.source_layers = _find_segment_source_layers(self.model)
        # Read the feature widths from the loaded model, so any YOLOv8-seg
        # size (n/s/m/...) works: P3/P4/P5 are 64/128/256 channels for n,
        # 128/256/512 for s.
        sizes = _probe_layer_sizes(self.model)
        self.source_channels = tuple(sizes[idx][0] for idx in self.source_layers)
        self.stride4_layer, self.stride4_channels = _find_stride4_layer(sizes)

        self._feats: dict = {}
        for idx in [*self.source_layers, self.stride4_layer]:
            self.model.model[idx].register_forward_hook(self._make_hook(idx))

    def _make_hook(self, idx: int):
        def hook(module, inp, out):
            self._feats[idx] = out

        return hook

    @torch.no_grad()
    def extract_features(self, images: torch.Tensor) -> list[torch.Tensor]:
        """
        Run the frozen backbone and return P3, P4, P5 and the stride-4 map.

        images : (B, 3, H, W) preprocessed tensor. Returns the neck features
        in source-layer order (finest first), followed by the backbone's last
        stride-4 feature map (H/4 x W/4), which the head's decoder uses.
        """
        self._feats.clear()
        self.model(images)
        return [self._feats[idx] for idx in self.source_layers] + [
            self._feats[self.stride4_layer]
        ]

    @torch.no_grad()
    def detect(
        self,
        image_paths: list[str | np.ndarray],
        mask_size: int | None = None,
        conf: float | None = None,
    ) -> Detections:
        """
        Run Ultralytics predict once and return boxes, scores and merged masks.

        Uses Ultralytics predict, which handles letterboxing and NMS. Boxes are
        per-image normalised xyxy, sorted by descending confidence; (0, 4) when
        nothing is detected. retina_masks=True makes Ultralytics return masks
        in the frame of the image file itself, not of its internal letterboxed
        input tensor, so they align with the fold's labels. Each image's
        instance masks are merged into one binary (mask_size, mask_size) mask
        (all zero when nothing is detected).

        conf: run predict down to this confidence (default self.conf), e.g.
        for the decision rule's local gate. Boxes and scores then include
        the weaker detections; the merged masks still use only detections
        above self.conf, so the detector baseline is unchanged. NMS only lets
        a box suppress lower-scoring ones, so the boxes at self.conf are
        the same either way.
        """
        size = mask_size or self.imgsz
        # Ultralytics predict sets torch's CPU thread count to 1 on first use;
        # restore it, so training runs the same before and after the first
        # predict (thread count changes float summation order, which made
        # identical seeded runs differ).
        threads = torch.get_num_threads()
        try:
            results = self.yolo.predict(
                image_paths,
                imgsz=self.imgsz,
                conf=self.conf if conf is None else conf,
                retina_masks=True,
                verbose=False,
            )
        finally:
            torch.set_num_threads(threads)
        boxes, scores, masks = [], [], []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                boxes.append(torch.zeros(0, 4))
                scores.append(torch.zeros(0))
                masks.append(np.zeros((size, size), dtype=np.uint8))
                continue
            conf = r.boxes.conf.cpu()
            order = conf.argsort(descending=True)
            boxes.append(r.boxes.xyxyn.cpu()[order])  # normalised xyxy
            scores.append(conf[order])
            masks.append(merged_mask(r, size, min_conf=self.conf))
        return Detections(boxes=boxes, scores=scores, masks=masks)

    def strong(self, dets: Detections) -> list[torch.Tensor]:
        """Per-image boxes above self.conf: what the head is trained with."""
        return [b[s > self.conf] for b, s in zip(dets.boxes, dets.scores)]

    @torch.no_grad()
    def detect_boxes(self, image_paths: list[str | np.ndarray]) -> list[torch.Tensor]:
        """
        Return per-image normalised xyxy boxes from the frozen detector.

        Each entry is (N_i, 4) in [0, 1]; empty (0, 4) when nothing is detected.
        Same predict call as detect(), so training and evaluation see the
        same boxes.
        """
        return self.detect(image_paths).boxes

    @torch.no_grad()
    def forward(
        self, images: torch.Tensor, image_paths: list[str]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """
        Return (neck features, per-image boxes) for a batch.

        images and image_paths must correspond: images is the tensor the head
        consumes, image_paths the same images on disk for the detector's own
        preprocessing. Both are needed because Ultralytics predict works from
        paths while the head works from the denoised tensor.
        """
        feats = self.extract_features(images)
        boxes = self.detect_boxes(image_paths)
        return feats, boxes
