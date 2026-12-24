"""Every setting in one place. [P] = paper, [R] = our research choice."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass
class Config:
    # data
    image_size: int = 512  # [P]
    n_folds: int = 5  # [P]
    seed: int = 42
    use_osgdf: bool = True
    sg_mode: str = "2d"  # "2d" surface fit, or "separable": rows then columns

    # model
    embed_dim: int = 128  # [R] lower end of the paper's 128-512 search
    dropout: float = 0.2  # [R] searched over 0.1-0.5 [P]
    use_biformer: bool = True
    use_rtrb: bool = True
    attention: str = "both"  # both | sa | ca
    residual: str = "add"  # add (Eq. 19) | mul (as drawn in Fig. 3)
    tumour_scale: float = 1.1  # f_m box [R]
    context_scale: float = 2.0  # f_w box [R]
    ring: bool = False  # blank the inner box out of f_w
    pretrained: str = "yolov8s.pt"  # "" trains from scratch

    # training
    det_epochs: int = 100  # [R] detector warm-up
    epochs: int = 50  # [P] joint training
    batch_size: int = 16  # [P]
    lr: float = 1e-4  # [P]
    weight_decay: float = 0.05  # [R]
    warmup_epochs: int = 3  # [R]
    gt_box_prob: float = 0.5  # [R] teacher forcing
    mask_weight: float = 1.0  # [R]
    cls_weight: float = 0.5  # [R]
    mosaic_prob: float = 0.0  # detector stage only: 4 images in one, then a crop
    small_repeat: int = 1  # times each small-tumour training image is shown
    ema: float = 0.0  # joint stage: decay of the averaged weights, 0 = off
    workers: int = 2

    # inference
    conf: float = 0.25  # [R]
    nms_iou: float = 0.7  # [R]
    max_rois: int = 1  # [R] top-1; raise to union several lesions
    decision: str = "classifier"  # "either": tumour if classifier or a box says so
    tta: int = 0  # 1: also look at the left-right flipped image and fuse the boxes
    mask_gate: float = 0.0  # draw no mask when the tumour probability is below this
    rescue_prob: float = 2.0  # no box above conf: still use the best weaker boxes
    rescue_min: float = 0.001  # ...when the tumour probability is at least this
    rescue_k: int = 1  # ...taking at most this many boxes, scores >= rescue_min

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> Config:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in values.items() if k in known})
