"""Paper-aligned, segmentation-guided image-level binary classifier."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


FEATURE_DIM = 256
HIDDEN_DIM = 64
DROPOUT = 0.20


def segmentation_guided_features(
    fused_features: torch.Tensor, segmentation_logits: torch.Tensor
) -> torch.Tensor:
    """Return GAP(F) concatenated with GAP(F * sigmoid(mask)).

    Only model predictions are accepted. Ground-truth masks are deliberately
    absent from this interface.
    """
    if fused_features.ndim != 4 or segmentation_logits.ndim != 4:
        raise ValueError("Expected BCHW fused features and segmentation logits")
    if fused_features.shape[0] != segmentation_logits.shape[0]:
        raise ValueError("Feature/mask batch sizes differ")
    if fused_features.shape[1] != 128 or segmentation_logits.shape[1] != 1:
        raise ValueError("Expected 128 decoder channels and one mask-logit channel")
    if not torch.isfinite(fused_features).all() or not torch.isfinite(segmentation_logits).all():
        raise ValueError("Classifier inputs must be finite")
    soft_mask = torch.sigmoid(
        F.interpolate(
            segmentation_logits.float(),
            size=fused_features.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
    )
    features = fused_features.float()
    global_features = features.mean(dim=(-2, -1))
    guided_features = (features * soft_mask).mean(dim=(-2, -1))
    result = torch.cat((global_features, guided_features), dim=1)
    if result.shape[1] != FEATURE_DIM or not torch.isfinite(result).all():
        raise RuntimeError("Invalid segmentation-guided feature vector")
    return result


class BTXRDBinaryClassifier(nn.Module):
    """Low-capacity normal-versus-tumour classifier for cached 256-D features."""

    def __init__(self, dropout: float = DROPOUT):
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.network = nn.Sequential(
            nn.Linear(FEATURE_DIM, HIDDEN_DIM),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(HIDDEN_DIM, 1),
        )

    def forward(self, feature_vectors: torch.Tensor) -> torch.Tensor:
        if feature_vectors.ndim != 2 or feature_vectors.shape[1] != FEATURE_DIM:
            raise ValueError(f"Expected Bx{FEATURE_DIM} cached features")
        logits = self.network(feature_vectors.float()).squeeze(1)
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite classification logits")
        return logits


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
