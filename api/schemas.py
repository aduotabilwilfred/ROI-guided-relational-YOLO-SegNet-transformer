from pydantic import BaseModel


class StageStatus(BaseModel):
    ready: bool
    checkpoint: str
    checkpoint_loaded: bool = False
    sha256: str | None = None
    reason: str | None = None


class ModelStatus(BaseModel):
    api: str = "running"
    detector: StageStatus
    relational: StageStatus
    classifier: StageStatus
    capabilities: list[str]
    model_configuration: str
    device: str
    detector_name: str = "YOLO detector"
    confidence_threshold: float
    image_size: int
    max_upload_bytes: int
    max_image_pixels: int
    limitations: list[str]


class Detection(BaseModel):
    id: int
    label: str
    confidence: float
    box: tuple[float, float, float, float]


class ImageInfo(BaseModel):
    filename: str
    width: int
    height: int


class SegmentationResult(BaseModel):
    stage: str = "experimental_relational_head"
    threshold: float = 0.5
    model_shape: tuple[int, int] = (512, 512)
    width: int
    height: int
    positive_pixels: int
    area_fraction: float
    checkpoint_sha256: str
    mask_image: str
    overlay_image: str


class ClassificationResult(BaseModel):
    stage: str = "experimental_binary_classifier"
    label: str
    score: float
    threshold: float = 0.5
    checkpoint_sha256: str
    interpretation: str = "Tumour-positive model score; not a calibrated probability of cancer."


class AnalysisResult(BaseModel):
    request_id: str
    stage: str = "yolo_roi_detection"
    image: ImageInfo
    detections: list[Detection]
    detection_count: int
    processing_ms: float
    confidence_threshold: float
    detector_sha256: str
    detector_name: str = "YOLO detector"
    annotated_image: str
    annotation_size: tuple[int, int]
    segmentation_available: bool = False
    segmentation: SegmentationResult | None = None
    classification_available: bool = False
    classification: ClassificationResult | None = None
    warnings: list[str]
