export interface StageStatus {
  ready: boolean;
  checkpoint: string;
  checkpoint_loaded: boolean;
  sha256: string | null;
  reason: string | null;
}

export interface ModelStatus {
  api: string;
  detector: StageStatus;
  relational: StageStatus;
  classifier: StageStatus;
  capabilities: string[];
  model_configuration: "legacy" | "btxrd_fold1";
  device: string;
  detector_name: string;
  confidence_threshold: number;
  image_size: number;
  max_upload_bytes: number;
  max_image_pixels: number;
  limitations: string[];
}

export interface Detection {
  id: number;
  label: string;
  confidence: number;
  /** Pixel xyxy in the EXIF-oriented uploaded image. */
  box: [number, number, number, number];
}

export interface AnalysisResult {
  request_id: string;
  stage: "yolo_roi_detection";
  image: { filename: string; width: number; height: number };
  detections: Detection[];
  detection_count: number;
  processing_ms: number;
  confidence_threshold: number;
  detector_sha256: string;
  detector_name: string;
  annotated_image: string;
  annotation_size: [number, number];
  segmentation_available: boolean;
  segmentation: {
    stage: "experimental_relational_head";
    threshold: number;
    model_shape: [number, number];
    width: number;
    height: number;
    positive_pixels: number;
    area_fraction: number;
    checkpoint_sha256: string;
    mask_image: string;
    overlay_image: string;
  } | null;
  classification_available: boolean;
  classification: {
    stage: "experimental_binary_classifier";
    label: "normal" | "tumour-positive";
    score: number;
    threshold: number;
    checkpoint_sha256: string;
    interpretation: string;
  } | null;
  warnings: string[];
}

export interface SelectedImage {
  file: File;
  url: string;
  width: number;
  height: number;
}
