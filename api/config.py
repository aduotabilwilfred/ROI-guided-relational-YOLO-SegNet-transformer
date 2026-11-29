from dataclasses import dataclass
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


@dataclass(frozen=True)
class Settings:
    detector: Path
    head: Path
    classifier: Path | None = None
    mode: str = "legacy"
    device: str = "cpu"
    confidence: float = 0.25
    image_size: int = 512
    max_bytes: int = 10 * 1024 * 1024
    max_pixels: int = 20_000_000
    enable_segmentation: bool = True
    enable_classification: bool = True
    access_token: str | None = None
    rate_limit_requests: int = 30
    rate_limit_window_seconds: int = 60
    enable_docs: bool = True
    origins: tuple[str, ...] = ("http://localhost:3000", "http://127.0.0.1:3000")
    origin_regex: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        mode = os.getenv("MODEL_MODE", "legacy").strip().lower()
        if mode not in {"legacy", "btxrd_fold1"}:
            raise ValueError("MODEL_MODE must be legacy or btxrd_fold1")
        research = mode == "btxrd_fold1"
        confidence = float(os.getenv("DETECTOR_CONF", "0.025" if research else "0.25"))
        if not 0 < confidence <= 1:
            raise ValueError("DETECTOR_CONF must be greater than 0 and at most 1")
        if research and confidence != 0.025:
            raise ValueError("BTXRD Fold-1 research mode requires the frozen DETECTOR_CONF=0.025")
        rate_limit_requests = int(os.getenv("RATE_LIMIT_REQUESTS", "30"))
        max_bytes = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
        if not 0 < max_bytes <= 10 * 1024 * 1024:
            raise ValueError("MAX_UPLOAD_BYTES must be between 1 and 10485760")
        rate_limit_window_seconds = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
        if rate_limit_requests < 0 or rate_limit_window_seconds <= 0:
            raise ValueError("RATE_LIMIT_REQUESTS must be non-negative and RATE_LIMIT_WINDOW_SECONDS positive")
        detector_default = (
            "runs/btxrd_v1_fold1_detector_30ep_20261025/fold_1/weights/best.pt"
            if research else "runs/segment_cv/fold_0/weights/best.pt"
        )
        head_default = (
            "runs/btxrd_v1_relational_fold1_3ep_20261025/weights/best.pt"
            if research else "runs/relational_head/head_fold0.pth"
        )
        classifier_default = "runs/btxrd_v1_classifier_fold1_20ep_20261031/weights/best.pt"
        return cls(
            detector=resolve_path(os.getenv("DETECTOR_CHECKPOINT", detector_default)),
            head=resolve_path(os.getenv("HEAD_CHECKPOINT", head_default)),
            classifier=resolve_path(os.getenv("CLASSIFIER_CHECKPOINT", classifier_default)) if research else None,
            mode=mode,
            device=os.getenv("MODEL_DEVICE", "cpu"),
            max_bytes=max_bytes,
            confidence=confidence,
            enable_segmentation=os.getenv("ENABLE_SEGMENTATION", "true").lower() in {"1", "true", "yes"},
            enable_classification=os.getenv("ENABLE_CLASSIFICATION", "true").lower() in {"1", "true", "yes"},
            access_token=os.getenv("API_ACCESS_TOKEN") or None,
            rate_limit_requests=rate_limit_requests,
            rate_limit_window_seconds=rate_limit_window_seconds,
            enable_docs=os.getenv("ENABLE_API_DOCS", "true").lower() in {"1", "true", "yes"},
            origins=tuple(v.strip() for v in os.getenv("FRONTEND_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",") if v.strip()),
            origin_regex=os.getenv("FRONTEND_ORIGIN_REGEX") or None,
        )
