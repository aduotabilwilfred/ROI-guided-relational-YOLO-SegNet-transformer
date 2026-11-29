"""Application adapter. No training entry points are imported or executed.

The optional head is strictly loaded and forward-tested at startup. Its learned
output is labelled experimental; detection remains available if it fails.
"""
from __future__ import annotations

import base64
import gc
import hashlib
import io
import logging
import threading
import time
import uuid
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
import torch

from .config import ROOT, Settings
from .schemas import AnalysisResult, ClassificationResult, Detection, ImageInfo, ModelStatus, SegmentationResult, StageStatus
from src.data.prepare_dataset import Letterbox
from src.data.osgdf_preprocessing import apply_sg_filter

logger = logging.getLogger(__name__)
LEGACY_LIMITATIONS = [
    "The checkpoint was trained using rectangular annotations with a known letterbox-label alignment defect. Localization is exploratory.",
    "No verified tumour-boundary segmentation or separately trained classification model is available.",
    "Relational masks are preliminary predictions learned from rectangle-derived targets, not validated tumour boundaries. The exact detector/head training pairing is unrecorded.",
    "No detections does not establish the absence of a tumour. Confidence scores are model scores, not clinical probabilities.",
]
RESEARCH_LIMITATIONS = [
    "This is one Fold-1 research model, not an ensemble or a model retrained on all eligible BTXRD images.",
    "The binary classifier distinguishes normal versus tumour-positive only; it does not distinguish benign from malignant.",
    "The classifier score is an uncalibrated model score, not a probability of cancer or a clinical diagnosis.",
    "Relational masks are experimental predictions learned from BTXRD polygon annotations and have not been clinically validated.",
    "No detections does not establish the absence of a tumour; the classifier and relational residual path can still produce outputs.",
]
EXPECTED_FOLD1_HASHES = {
    "detector": "9833768c047a9afdeb29ce7dfbca808a453e8553ae69f9fc5032a81ab9f9654f",
    "head": "bcde0bee08c69afbf8c8d73ec8a6e5c7a82ec7e63526a5f61ef95fcec2663981",
    "classifier": "0aa59f4aa538f995435b61435406d6e79b2c6abb6bf9fc3cb108b75985168c3f",
}


class InvalidImage(ValueError):
    pass


class ModelUnavailable(RuntimeError):
    pass


class InferenceBusy(RuntimeError):
    pass


def checkpoint_name(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def decode_image(payload: bytes, settings: Settings) -> Image.Image:
    if not payload:
        raise InvalidImage("The uploaded file is empty.")
    if len(payload) > settings.max_bytes:
        raise InvalidImage(f"Choose an image no larger than {settings.max_bytes / 2**20:g} MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(payload)) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise InvalidImage("Only JPEG and PNG images are supported.")
                if getattr(image, "n_frames", 1) != 1:
                    raise InvalidImage("Animated images are not supported.")
                width, height = image.size
                if width < 32 or height < 32:
                    raise InvalidImage("The image must be at least 32 × 32 pixels.")
                if width * height > settings.max_pixels:
                    raise InvalidImage("Choose an image with at most 20 million pixels.")
                image.load()
                return ImageOps.exif_transpose(image).convert("RGB")
    except InvalidImage:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InvalidImage("The file could not be decoded as a JPEG or PNG image.") from exc


def preprocess(image: Image.Image, size: int = 512) -> tuple[np.ndarray, Letterbox]:
    """Match Fold-0 grayscale, letterbox and SG(5,4) preprocessing, in memory.

    SG parameters are the existing Fold-0 values; no optimization runs here.
    The exact transform is retained for mapping boxes to the uploaded image.
    """
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    transform = Letterbox.build(gray.shape[0], gray.shape[1], size)
    canvas = transform.apply_image(gray, pad_value=0)
    filtered = apply_sg_filter(canvas.astype(np.float64) / 255.0, 5, 4)
    canvas = np.rint(np.clip(filtered, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR), transform


def original_box(box: list[float], transform: Letterbox) -> tuple[float, float, float, float] | None:
    if len(box) != 4 or not np.isfinite(box).all():
        return None
    x0, y0, x1, y1 = box
    x0, x1 = np.clip((np.array([x0, x1]) - transform.pad_left) / transform.scale, 0, transform.original_w)
    y0, y1 = np.clip((np.array([y0, y1]) - transform.pad_top) / transform.scale, 0, transform.original_h)
    if x1 <= x0 or y1 <= y0:
        return None
    return tuple(float(v) for v in (x0, y0, x1, y1))


def annotate(image: Image.Image, detections: list[Detection]) -> tuple[str, tuple[int, int]]:
    # Bound visualization memory while preserving the original image's ratio.
    preview = image.copy()
    preview.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    sx, sy = preview.width / image.width, preview.height / image.height
    draw = ImageDraw.Draw(preview)
    for detection in detections:
        x0, y0, x1, y1 = detection.box
        box = (x0 * sx, y0 * sy, x1 * sx, y1 * sy)
        draw.rectangle(box, outline="#62e0bc", width=3)
        label = f"ROI {detection.id} | {detection.confidence:.1%}"
        bounds = draw.textbbox((0, 0), label)
        text_width = bounds[2] - bounds[0]
        tx = min(box[0], max(0, preview.width - text_width - 12))
        ty = max(0, box[1] - 23)
        draw.rectangle((tx, ty, tx + text_width + 12, ty + 22), fill="#132f2a")
        draw.text((tx + 6, ty + 4), label, fill="#c0f9e7")
    buffer = io.BytesIO()
    preview.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"), preview.size


def png_data_url(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def map_mask_to_original(mask: np.ndarray, transform: Letterbox) -> np.ndarray:
    """Remove exactly the image's letterbox padding, then invert its resize.

    Nearest-neighbour preserves the thresholded binary prediction. No ROI fill,
    mask cleanup, dilation or ground-truth annotation is used.
    """
    if mask.shape != (transform.target, transform.target):
        raise ValueError("Segmentation output does not match the model canvas")
    crop = mask[transform.pad_top:transform.pad_top + transform.new_h, transform.pad_left:transform.pad_left + transform.new_w]
    return cv2.resize(crop, (transform.original_w, transform.original_h), interpolation=cv2.INTER_NEAREST)


def segmentation_result(mask: np.ndarray, transform: Letterbox, sha256: str) -> SegmentationResult:
    original = map_mask_to_original(mask, transform)
    overlay = np.zeros((*original.shape, 4), dtype=np.uint8)
    overlay[original > 0] = (241, 176, 74, 255)
    positive = int(np.count_nonzero(original))
    return SegmentationResult(width=transform.original_w, height=transform.original_h, positive_pixels=positive, area_fraction=positive / original.size, checkpoint_sha256=sha256, mask_image=png_data_url(original), overlay_image=png_data_url(overlay))


class InferenceEngine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = None
        self.research_detector = None
        self.head = None
        self.classifier = None
        self.detector_name = "YOLO detector"
        self.lock = threading.Lock()
        self.detector_status = StageStatus(ready=False, checkpoint=checkpoint_name(settings.detector), reason="Not initialized.")
        self.head_status = StageStatus(ready=False, checkpoint=checkpoint_name(settings.head), reason="Not initialized.")
        classifier_name = checkpoint_name(settings.classifier) if settings.classifier else "not configured"
        self.classifier_status = StageStatus(ready=False, checkpoint=classifier_name, reason="Not initialized.")

    def load(self) -> None:
        torch.set_num_threads(2)
        if self.settings.mode == "btxrd_fold1":
            self._load_research()
        else:
            self._load_legacy()

    def _load_legacy(self) -> None:
        self.classifier_status.reason = "The legacy demonstration has no classifier checkpoint."
        if not self.settings.detector.is_file():
            self.detector_status.reason = "Detector checkpoint is missing. Set DETECTOR_CHECKPOINT to a local trained checkpoint."
            self.head_status.reason = "Detector is unavailable; compatibility cannot be checked."
            return
        try:
            from ultralytics import YOLO

            model = YOLO(str(self.settings.detector))
            model.model.eval()
            for parameter in model.model.parameters():
                parameter.requires_grad_(False)
            with torch.inference_mode():
                model.predict(np.zeros((512, 512, 3), dtype=np.uint8), imgsz=512, conf=self.settings.confidence, device=self.settings.device, verbose=False, save=False, plots=False)
            self.model = model
            self.detector_name = Path(model.ckpt.get("train_args", {}).get("model", "YOLO detector")).stem
            self.detector_status = StageStatus(ready=True, checkpoint=checkpoint_name(self.settings.detector), checkpoint_loaded=True, sha256=file_sha256(self.settings.detector))
        except Exception:
            logger.exception("Detector initialization failed")
            self.detector_status.reason = "Detector failed its load/inference check. Check the server console and MODEL_DEVICE."
            self.head_status.reason = "Detector is unavailable; compatibility cannot be checked."
            return
        self._verify_head()

    def _verified_research_hash(self, role: str, path: Path) -> str:
        if not path.is_file():
            raise FileNotFoundError(f"{role} checkpoint is missing: {checkpoint_name(path)}")
        actual = file_sha256(path)
        if actual != EXPECTED_FOLD1_HASHES[role]:
            raise ValueError(f"{role} checkpoint hash does not match frozen Fold-1 provenance")
        return actual

    def _load_research(self) -> None:
        detector_sha = head_sha = classifier_sha = None
        try:
            detector_sha = self._verified_research_hash("detector", self.settings.detector)
            from src.models.btxrd_head_detector import BTXRDFrozenDetector

            self.research_detector = BTXRDFrozenDetector(
                self.settings.detector,
                device=self.settings.device,
                confidence=self.settings.confidence,
                size=self.settings.image_size,
            )
            self.model = self.research_detector.yolo
            self.detector_name = Path(self.model.ckpt.get("train_args", {}).get("model", "YOLOv8n-seg")).stem
            self.detector_status = StageStatus(
                ready=True, checkpoint=checkpoint_name(self.settings.detector),
                checkpoint_loaded=True, sha256=detector_sha,
                reason="Frozen Fold-1 detector hash verified.",
            )
        except Exception:
            logger.exception("BTXRD detector initialization failed")
            self.detector_status.reason = "Fold-1 detector failed its hash/load check. Check the server console and MODEL_DEVICE."
            self.head_status.reason = "Detector is unavailable; relational compatibility cannot be checked."
            self.classifier_status.reason = "Detector is unavailable; classifier compatibility cannot be checked."
            return

        if not self.settings.enable_segmentation:
            self.head_status.reason = "Experimental segmentation is disabled by ENABLE_SEGMENTATION."
            self.classifier_status.reason = "Classification requires relational fused features, so it is unavailable."
            return
        try:
            head_sha = self._verified_research_hash("head", self.settings.head)
            from src.utils.relational_head import HeadConfig, buildHead

            checkpoint = torch.load(self.settings.head, map_location="cpu", weights_only=False)
            if checkpoint.get("provenance", {}).get("detector_sha256") != detector_sha:
                raise ValueError("Relational head was not trained with this detector")
            state = checkpoint["model"]
            if not all(torch.isfinite(value).all().item() for value in state.values()):
                raise ValueError("Relational checkpoint contains non-finite tensors")
            self.head = buildHead(HeadConfig(**checkpoint["head_config"]))
            self.head.load_state_dict(state, strict=True)
            self.head.requires_grad_(False).eval().to(self.settings.device)
            self.head_status = StageStatus(
                ready=True, checkpoint=checkpoint_name(self.settings.head),
                checkpoint_loaded=True, sha256=head_sha,
                reason="Strict Fold-1 load passed; trained with genuine BTXRD polygons.",
            )
        except Exception:
            logger.exception("BTXRD relational-head initialization failed")
            self.head = None
            self.head_status.reason = "Fold-1 relational head failed its provenance/strict-load check. Detection remains available."
            self.classifier_status.reason = "Classifier requires relational fused features and is unavailable."
            return

        if not self.settings.enable_classification:
            self.classifier_status.reason = "Experimental classification is disabled by ENABLE_CLASSIFICATION."
        elif self.settings.classifier is None:
            self.classifier_status.reason = "No classifier checkpoint is configured."
        else:
            try:
                classifier_sha = self._verified_research_hash("classifier", self.settings.classifier)
                from src.models.btxrd_classifier import BTXRDBinaryClassifier, trainable_parameter_count

                checkpoint = torch.load(self.settings.classifier, map_location="cpu", weights_only=False)
                if checkpoint.get("status") != "frozen_after_validation_selection" or checkpoint.get("fold") != 1:
                    raise ValueError("Classifier is not the frozen Fold-1 validation-selected checkpoint")
                if checkpoint.get("detector_sha256") != detector_sha or checkpoint.get("relational_head_sha256") != head_sha:
                    raise ValueError("Classifier detector/head provenance does not match")
                self.classifier = BTXRDBinaryClassifier()
                self.classifier.load_state_dict(checkpoint["model"], strict=True)
                self.classifier.requires_grad_(False).eval().to(self.settings.device)
                if trainable_parameter_count(BTXRDBinaryClassifier()) != checkpoint.get("trainable_parameters"):
                    raise ValueError("Classifier architecture metadata does not match")
                if not all(torch.isfinite(value).all().item() for value in self.classifier.state_dict().values()):
                    raise ValueError("Classifier checkpoint contains non-finite tensors")
                self.classifier_status = StageStatus(
                    ready=True, checkpoint=checkpoint_name(self.settings.classifier),
                    checkpoint_loaded=True, sha256=classifier_sha,
                    reason="Strict Fold-1 binary classifier load and provenance checks passed.",
                )
            except Exception:
                logger.exception("BTXRD classifier initialization failed")
                self.classifier = None
                self.classifier_status.reason = "Fold-1 classifier failed its provenance/strict-load check. Detection and segmentation remain available."

        try:
            handoff = self._research_handoff(np.zeros((self.settings.image_size, self.settings.image_size, 3), dtype=np.uint8))
            logits, fused = self._research_head_forward(handoff)
        except Exception:
            logger.exception("Combined BTXRD pipeline forward check failed")
            self.head_status.ready = False
            self.head_status.reason = "Strict load passed, but the combined detector/head forward check failed."
            self.classifier_status.ready = False
            self.classifier_status.reason = "The combined research pipeline forward check failed."
            self.head = None
            self.classifier = None
            return
        if self.classifier_status.ready:
            try:
                self._research_classify(fused, logits)
            except Exception:
                logger.exception("Combined BTXRD classifier forward check failed")
                self.classifier_status.ready = False
                self.classifier_status.reason = "Strict load passed, but the 256-D classifier forward check failed."
                self.classifier = None

    def _verify_head(self) -> None:
        if not self.settings.enable_segmentation:
            self.head_status.reason = "Experimental segmentation is disabled by ENABLE_SEGMENTATION. ROI detection remains available."
            return
        if not self.settings.head.is_file():
            self.head_status.reason = "Relational-head checkpoint is missing. ROI detection remains available."
            return
        head = state = None
        try:
            from src.utils.relational_head import HeadConfig, buildHead

            state = torch.load(self.settings.head, map_location="cpu", weights_only=True)
            if not all(torch.isfinite(value).all().item() for value in state.values()):
                raise ValueError("Checkpoint contains non-finite tensors")
            head = buildHead(HeadConfig()).eval().to(self.settings.device)
            head.load_state_dict(state, strict=True)
            for parameter in head.parameters():
                parameter.requires_grad_(False)
            self.head_status.checkpoint_loaded = True
            self.head_status.sha256 = file_sha256(self.settings.head)
            self._head_mask(np.zeros((512, 512, 3), dtype=np.uint8), torch.empty(0, 4), head=head)
            self.head = head
            self.head_status.ready = True
            self.head_status.reason = "Strict load and finite 512px forward check passed. Experimental rectangle-supervised output; original training-code revision and detector/head weight pairing are unrecorded."
        except RuntimeError as exc:
            if "non-singleton dimension 5" in str(exc):
                self.head_status.reason = "The checkpoint loads strictly, but the existing BiLRA spatial reconstruction fails its forward check (16 versus 64). Segmentation is unavailable."
            else:
                logger.exception("Head compatibility check failed")
                self.head_status.reason = "Relational head failed its compatibility/forward check. ROI detection remains available."
        except Exception:
            logger.exception("Head load check failed")
            self.head_status.reason = "Relational checkpoint could not be verified. ROI detection remains available."
        finally:
            del head, state
            gc.collect()

    @torch.no_grad()
    def _research_handoff(self, canvas: np.ndarray):
        if self.research_detector is None:
            raise ModelUnavailable("The BTXRD detector is unavailable.")
        from src.models.btxrd_head_data import rgb_tensor

        tensor = rgb_tensor(canvas).unsqueeze(0).to(self.settings.device)
        return self.research_detector(tensor)

    @torch.no_grad()
    def _research_head_forward(self, handoff):
        if self.head is None:
            raise ModelUnavailable("The BTXRD relational head is unavailable.")
        device_type = torch.device(self.settings.device).type
        with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=device_type == "cuda"):
            logits, fused = self.head(handoff["features"], handoff["boxes"], return_features=True)
        if logits.shape != (1, 1, self.settings.image_size, self.settings.image_size):
            raise ValueError("Relational output has invalid geometry")
        if fused.shape != (1, 128, 64, 64) or not torch.isfinite(logits).all() or not torch.isfinite(fused).all():
            raise ValueError("Relational fused features must be finite Bx128x64x64")
        return logits.float(), fused

    @torch.no_grad()
    def _research_classify(self, fused: torch.Tensor, logits: torch.Tensor) -> float:
        if self.classifier is None or not self.classifier_status.ready:
            raise ModelUnavailable("The BTXRD classifier is unavailable.")
        from src.models.btxrd_classifier import segmentation_guided_features

        vector = segmentation_guided_features(fused, logits)
        if vector.shape != (1, 256):
            raise ValueError("Classifier feature vector must be Bx256")
        score = float(torch.sigmoid(self.classifier(vector))[0].item())
        if not np.isfinite(score):
            raise ValueError("Classifier score is not finite")
        return score

    @torch.no_grad()
    def _research_forward(self, canvas: np.ndarray):
        handoff = self._research_handoff(canvas)
        logits, fused = self._research_head_forward(handoff)
        score = self._research_classify(fused, logits) if self.classifier_status.ready else None
        return handoff, logits.float(), fused, score

    @torch.inference_mode()
    def _head_mask(self, canvas: np.ndarray, boxes: torch.Tensor, head=None) -> np.ndarray:
        from src.models.train_handoff import _find_segment_source_layers

        head = head if head is not None else self.head
        features = {}
        handles = []
        try:
            layers = _find_segment_source_layers(self.model.model)
            for index in layers:
                def hook(_module, _inputs, output, index=index):
                    features[index] = output
                handles.append(self.model.model.model[index].register_forward_hook(hook))
            # Match FoldImageDataset: grayscale replicated to RGB, float32 [0,1].
            tensor = torch.from_numpy(canvas[:, :, 0].copy()).to(self.settings.device, dtype=torch.float32).div_(255).unsqueeze(0).unsqueeze(0).expand(1, 3, 512, 512).contiguous()
            self.model.model(tensor)
            logits = head([features[index] for index in layers], [boxes.to(self.settings.device)])
            if logits.shape != (1, 1, 512, 512) or not torch.isfinite(logits).all():
                raise ValueError("Relational output must be finite BCHW logits at 512px")
            return (logits.sigmoid() > .5).squeeze(0).squeeze(0).to("cpu", dtype=torch.uint8).numpy() * 255
        finally:
            for handle in handles:
                handle.remove()
            features.clear()

    def status(self) -> ModelStatus:
        capabilities = ["roi_detection", "annotated_image"] if self.detector_status.ready else []
        if self.head_status.ready:
            capabilities.append("experimental_relational_segmentation")
        if self.classifier_status.ready:
            capabilities.append("experimental_binary_classification")
        limitations = RESEARCH_LIMITATIONS if self.settings.mode == "btxrd_fold1" else LEGACY_LIMITATIONS
        return ModelStatus(detector=self.detector_status, relational=self.head_status, classifier=self.classifier_status, capabilities=capabilities, model_configuration=self.settings.mode, device=self.settings.device, detector_name=self.detector_name, confidence_threshold=self.settings.confidence, image_size=self.settings.image_size, max_upload_bytes=self.settings.max_bytes, max_image_pixels=self.settings.max_pixels, limitations=limitations)

    def analyze(self, payload: bytes, filename: str) -> AnalysisResult:
        if not self.detector_status.ready or self.model is None:
            raise ModelUnavailable("The detector is unavailable. Check model status and the server console.")
        if not self.lock.acquire(blocking=False):
            raise InferenceBusy("Another image is being analyzed. Please retry in a moment.")
        try:
            started = time.perf_counter()
            image = decode_image(payload, self.settings)
            canvas, transform = preprocess(image)
            handoff = logits = fused = score = None
            stage_warnings = []
            if self.settings.mode == "btxrd_fold1":
                handoff = self._research_handoff(canvas)
                if self.head_status.ready:
                    try:
                        logits, fused = self._research_head_forward(handoff)
                    except Exception:
                        logger.exception("Optional BTXRD segmentation failed; returning detector results")
                        stage_warnings.append("Segmentation failed for this image. Detector results remain available; no substitute mask was generated.")
                if logits is not None and self.classifier_status.ready:
                    try:
                        score = self._research_classify(fused, logits)
                    except Exception:
                        logger.exception("Optional BTXRD classification failed; returning other model results")
                        stage_warnings.append("Classification failed for this image. Available detector and segmentation results remain unchanged.")
                normalized_boxes = handoff["boxes"][0].detach().cpu()
                model_boxes = normalized_boxes * self.settings.image_size
                scores = handoff["confidences"][0]
            else:
                with torch.inference_mode():
                    result = self.model.predict(canvas, imgsz=self.settings.image_size, conf=self.settings.confidence, device=self.settings.device, verbose=False, save=False, plots=False, max_det=50)[0]
                model_boxes = result.boxes.xyxy.cpu()
                normalized_boxes = result.boxes.xyxyn
                scores = result.boxes.conf.cpu().tolist()
            detections = []
            for box, detection_score in zip(model_boxes.tolist(), scores):
                mapped = original_box(box, transform)
                if mapped is not None and np.isfinite(detection_score):
                    detections.append(Detection(id=len(detections) + 1, label="Tumour ROI candidate", confidence=float(detection_score), box=mapped))
            annotated, annotation_size = annotate(image, detections)
            segmentation = None
            classification = None
            limitations = RESEARCH_LIMITATIONS if self.settings.mode == "btxrd_fold1" else LEGACY_LIMITATIONS
            result_warnings = list(limitations)
            result_warnings.extend(stage_warnings)
            if self.settings.mode == "btxrd_fold1" and logits is not None:
                mask = (logits.sigmoid() > .5).squeeze(0).squeeze(0).to("cpu", dtype=torch.uint8).numpy() * 255
                segmentation = segmentation_result(mask, transform, self.head_status.sha256)
                if score is not None:
                    classification = ClassificationResult(
                        label="tumour-positive" if score >= .5 else "normal",
                        score=score,
                        checkpoint_sha256=self.classifier_status.sha256,
                    )
                if not detections:
                    message = "The detector returned no ROI. The relational residual path still ran"
                    message += " with the classifier" if score is not None else ""
                    result_warnings.append(message + ", but these outputs are particularly uncertain.")
            elif self.head_status.ready and self.head is not None:
                try:
                    mask = self._head_mask(canvas, normalized_boxes)
                    segmentation = segmentation_result(mask, transform, self.head_status.sha256)
                    if not detections:
                        result_warnings.append("The detector returned no ROI. The head's residual path can still predict mask pixels; this output is particularly uncertain.")
                except Exception:
                    logger.exception("Optional segmentation failed; returning detector results")
                    result_warnings.append("Segmentation failed for this image. Detector results remain available; no substitute mask was generated.")
            return AnalysisResult(request_id=str(uuid.uuid4()), image=ImageInfo(filename=filename, width=image.width, height=image.height), detections=detections, detection_count=len(detections), processing_ms=round((time.perf_counter() - started) * 1000, 1), confidence_threshold=self.settings.confidence, detector_sha256=self.detector_status.sha256, detector_name=self.detector_name, annotated_image=annotated, annotation_size=annotation_size, segmentation_available=segmentation is not None, segmentation=segmentation, classification_available=classification is not None, classification=classification, warnings=result_warnings)
        finally:
            self.lock.release()

    def close(self) -> None:
        if self.research_detector is not None:
            self.research_detector.close()
        self.research_detector = self.model = self.head = self.classifier = None
        gc.collect()
