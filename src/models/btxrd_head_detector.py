"""Isolated frozen handoff: one real YOLO prediction, same RGB tensor for ROIs/features."""
from __future__ import annotations

import torch

from .train_handoff import _find_segment_source_layers


class BTXRDFrozenDetector:
    def __init__(self, weights, device='cpu', confidence=.025, size=512):
        if not 0 < confidence <= 1:
            raise ValueError('Detector confidence must be in (0,1]')
        from ultralytics import YOLO
        self.yolo = YOLO(str(weights))
        self.model = self.yolo.model.float().to(device).eval()
        # Predict normally fuses on first call. Do it BEFORE freezing/hooks so
        # repeated prediction cannot replace frozen convs or invalidate hooks.
        self.model.fuse(verbose=False)
        self.model.requires_grad_(False)
        self.layers = _find_segment_source_layers(self.model)
        self.device, self.confidence, self.size = device, confidence, size
        self._features = {}
        self._handles = [self.model.model[i].register_forward_hook(self._hook(i)) for i in self.layers]

    def _hook(self, index):
        def capture(_module, _args, output):
            self._features[index] = output
        return capture

    @torch.no_grad()
    def __call__(self, images):
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, self.size, self.size):
            raise ValueError('Expected already-letterboxed RGB BCHW tensor')
        if images.dtype != torch.float32 or not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
            raise ValueError('Expected finite FP32 RGB/255 input')
        self._features.clear()
        results = None
        try:
            results = self.yolo.predict(source=images, conf=self.confidence, imgsz=self.size,
                device=self.device, iou=.7, max_det=300, augment=False, verbose=False,
                save=False, quantize=None)
            if len(self._features) != 3:
                raise RuntimeError('Expected exactly P3/P4/P5 hooks')
            # Predict uses inference_mode: clone outside that context so the
            # new head can save frozen features for weight-gradient backward.
            features = [self._features[i].detach().clone() for i in self.layers]
            boxes, masks, confidences = [], [], []
            for r in results:
                if r.orig_shape != (self.size, self.size):
                    raise RuntimeError('Detector changed coordinate frame')
                boxes.append(r.boxes.xyxyn.detach().clone())
                confidences.append([float(v) for v in r.boxes.conf.tolist()])
                mask = torch.zeros((1, self.size, self.size), dtype=torch.bool, device=images.device)
                if r.masks is not None:
                    if tuple(r.masks.data.shape[1:]) != (self.size, self.size):
                        raise RuntimeError('Native segmentation geometry mismatch')
                    mask[0] = r.masks.data.any(0)
                masks.append(mask)
            if any(p.requires_grad for p in self.model.parameters()):
                raise RuntimeError('Detector became trainable')
            if not all(torch.isfinite(f).all() and not f.requires_grad and not torch.is_inference(f) for f in features):
                raise RuntimeError('Invalid frozen features')
            return dict(features=features, boxes=boxes, native_masks=torch.stack(masks), confidences=confidences)
        finally:
            self._features.clear()
            # Ultralytics keeps the most recent Results/source batch internally.
            predictor = getattr(self.yolo, 'predictor', None)
            if predictor is not None:
                predictor.results = None
                predictor.batch = None
                predictor.dataset = None
            del results

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._features.clear()
        self.yolo.predictor = None
