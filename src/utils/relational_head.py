from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from utils.allmlp_decoder import AllMLPDecoder
from utils.bilra_attention import BiLevelRoutingAttention
from utils.roi_partition import build_roi_masks
from utils.rtrb import RelationalTransformerBlock


@dataclass
class HeadConfig:
    image_size: int = 512
    # P3, P4, P5 widths; train_one_fold sets them (and stride4_channels)
    # from the loaded detector. Defaults are YOLOv8n's.
    backbone_channels: tuple = (64, 128, 256)
    embed_dim: int = 128
    num_heads: int = 8
    # Unused: no module reads it (efficient_attention is not part of the
    # head), so it is not tuned or logged.
    reduction: int = 4
    dilation: float = 1.5  # f_w ring factor
    n_regions: int = 4  # BiLRA region grid
    top_k: int = 4  # BiLRA routing top_k
    num_classes: int = 1  # segmentation classes
    use_bilra_in_head: bool = True
    # Tuned by FHEO (paper range 0.1-0.5). The paper does not say where it is
    # applied; it is used on the RTrB attention branches and before the
    # decoder's classifier. 0.0 keeps the untuned behaviour.
    dropout: float = 0.0
    # Stride-4 backbone map fed to the decoder only (no attention there), so
    # the mask is decoded at h/4 x w/4 as the paper states, not at P3's h/8.
    # Its channel count is set from the detector (32 for YOLOv8n).
    use_stride4: bool = True
    stride4_channels: int = 32


class RelationalStage(nn.Module):
    """
    One head stage: optional BiLRA, then the RTrB dual-head block.

    BiLRA (when enabled) refines the full feature map first. The RTrB then
    receives the full feature map together with m_mask and w_mask; it gathers
    ROI tokens internally, so no explicit masking is needed here.
    """

    def __init__(self, cfg: HeadConfig, in_channels: int):
        super().__init__()
        self.use_bilra = cfg.use_bilra_in_head
        if self.use_bilra:
            self.bilra = BiLevelRoutingAttention(
                in_channels,
                num_heads=cfg.num_heads,
                n_regions=cfg.n_regions,
                top_k=cfg.top_k,
            )
        self.rtrb = RelationalTransformerBlock(
            in_channels,
            embed_dim=cfg.embed_dim,
            num_heads=cfg.num_heads,
            dropout=cfg.dropout,
        )
        self.project = nn.Conv2d(2 * cfg.embed_dim, cfg.embed_dim, kernel_size=1)

    def forward(
        self, feat: torch.Tensor, m_mask: torch.Tensor, w_mask: torch.Tensor
    ) -> torch.Tensor:
        if self.use_bilra:
            feat = self.bilra(feat)
        out = self.rtrb(feat, m_mask, w_mask)  # (B, 2*embed_dim, H, W)
        return self.project(out)  # (B, embed_dim, H, W)


class RelationalSegHead(nn.Module):
    """Full segmentation head composing all six tested components"""

    def __init__(self, cfg: HeadConfig | None = None):
        super().__init__()
        self.cfg = cfg or HeadConfig()
        c = self.cfg

        # Project each backbone to embed_dim
        self.scale_proj = nn.ModuleList(
            [nn.Conv2d(ch, c.embed_dim, kernel_size=1) for ch in c.backbone_channels]
        )

        # one relational stage per backbone scale
        self.stages = nn.ModuleList(
            [RelationalStage(c, c.embed_dim) for _ in c.backbone_channels]
        )

        # decoder fuses stage outputs (and the stride-4 map) to the mask
        extra = [c.stride4_channels] if c.use_stride4 else []
        self.decoder = AllMLPDecoder(
            in_channels=[c.embed_dim] * len(c.backbone_channels) + extra,
            embed_dim=c.embed_dim,
            num_classes=c.num_classes,
            out_size=c.image_size,
            dropout=c.dropout,
        )

    def forward(
        self, feats: list[torch.Tensor], boxes: list[torch.Tensor]
    ) -> torch.Tensor:
        """
        feats: P3, P4, P5 (one relational stage each), then the stride-4 map
        when cfg.use_stride4, which goes straight to the decoder.
        """
        c = self.cfg
        stage_outputs = []
        for proj, stage, feat in zip(self.scale_proj, self.stages, feats):
            x = proj(feat)
            h, w = x.shape[-2:]
            masks = build_roi_masks(boxes, h, w, dilation=c.dilation, device=x.device)

            stage_outputs.append(stage(x, masks.m_mask, masks.w_mask))
        if c.use_stride4:
            stage_outputs.append(feats[len(c.backbone_channels)])
        return self.decoder(stage_outputs)


def buildHead(cfg: HeadConfig | None = None) -> RelationalSegHead:
    return RelationalSegHead(cfg)
