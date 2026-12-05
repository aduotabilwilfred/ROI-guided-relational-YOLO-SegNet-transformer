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


def merged_mask(result, size: int) -> np.ndarray:
    """
    Union of a result's instance masks as one binary (size, size) mask.

    With retina_masks=True the masks are in the image file's own frame; the
    fold images are already letterboxed to size x size, so no resize happens
    there. Any other image size is resized with nearest neighbour, the same
    way FoldImageDataset resizes the image the head sees.
    """
    if result.masks is None or len(result.masks) == 0:
        return np.zeros((size, size), dtype=np.uint8)
    data = result.masks.data.cpu().numpy()  # (n, h, w)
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

        self._feats: dict = {}
        for idx in self.source_layers:
            self.model.model[idx].register_forward_hook(self._make_hook(idx))

    def _make_hook(self, idx: int):
        def hook(module, inp, out):
            self._feats[idx] = out

        return hook

    @torch.no_grad()
    def extract_features(self, images: torch.Tensor) -> list[torch.Tensor]:
        """
        Run the frozen backbone and return the neck features P3, P4, P5.

        images : (B, 3, H, W) preprocessed tensor. Returns the feature maps in
        source-layer order (finest first).
        """
        self._feats.clear()
        self.model(images)
        return [self._feats[idx] for idx in self.source_layers]

    @torch.no_grad()
    def detect(
        self, image_paths: list[str | np.ndarray], mask_size: int | None = None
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
        """
        size = mask_size or self.imgsz
        results = self.yolo.predict(
            image_paths,
            imgsz=self.imgsz,
            conf=self.conf,
            retina_masks=True,
            verbose=False,
        )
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
            masks.append(merged_mask(r, size))
        return Detections(boxes=boxes, scores=scores, masks=masks)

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
