"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { AlertCircle, ArrowRight, ChevronDown, LoaderCircle, RefreshCw, ScanLine, ShieldCheck, X } from "lucide-react";
import { analyzeImage, getStatus } from "@/lib/api";
import { MAX_UPLOAD_BYTES, UPLOAD_LIMIT_LABEL } from "@/lib/upload-limit";
import type { AnalysisResult, ModelStatus, SelectedImage } from "@/lib/types";
import { Uploader } from "./uploader";
import { ImageViewer } from "./image-viewer";
import { ResultsPanel } from "./results-panel";

export function Workstation() {
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [connection, setConnection] = useState<"checking" | "online" | "offline">("checking");
  const [image, setImage] = useState<SelectedImage | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const request = useRef<AbortController | null>(null);
  const selection = useRef(0);
  const previewUrl = useRef<string | null>(null);
  const healthRequest = useRef<AbortController | null>(null);

  const refreshStatus = useCallback(async () => {
    healthRequest.current?.abort();
    const controller = new AbortController();
    healthRequest.current = controller;
    setConnection("checking");
    try {
      const next = await getStatus(controller.signal);
      if (!controller.signal.aborted) { setStatus(next); setConnection("online"); }
    } catch {
      if (!controller.signal.aborted) { setStatus(null); setConnection("offline"); }
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
    return () => { healthRequest.current?.abort(); request.current?.abort(); if (previewUrl.current) URL.revokeObjectURL(previewUrl.current); };
  }, [refreshStatus]);

  const clearImage = useCallback(() => {
    selection.current++;
    request.current?.abort();
    if (previewUrl.current) URL.revokeObjectURL(previewUrl.current);
    previewUrl.current = null;
    setImage(null); setResult(null); setError(null); setBusy(false);
  }, []);

  async function selectImage(file: File) {
    if (!["image/jpeg", "image/png"].includes(file.type)) { setError("Choose a JPEG or PNG image. Other formats are not supported."); return; }
    if (file.size > Math.min(status?.max_upload_bytes ?? MAX_UPLOAD_BYTES, MAX_UPLOAD_BYTES)) { setError(`Choose an image no larger than ${UPLOAD_LIMIT_LABEL}.`); return; }
    clearImage();
    const id = selection.current;
    const url = URL.createObjectURL(file);
    const probe = new Image();
    probe.src = url;
    try {
      await probe.decode();
      if (id !== selection.current) { URL.revokeObjectURL(url); return; }
      if (probe.naturalWidth < 32 || probe.naturalHeight < 32 || probe.naturalWidth * probe.naturalHeight > (status?.max_image_pixels ?? 20_000_000)) {
        URL.revokeObjectURL(url); setError("Choose an image at least 32 × 32 pixels and at most 20 million pixels."); return;
      }
      previewUrl.current = url;
      setImage({ file, url, width: probe.naturalWidth, height: probe.naturalHeight });
    } catch { URL.revokeObjectURL(url); if (id === selection.current) setError("This image could not be opened. Choose a valid JPEG or PNG file."); }
  }

  async function analyze() {
    if (!image || !status?.detector.ready || busy) return;
    const controller = new AbortController();
    request.current = controller;
    const timeout = window.setTimeout(() => controller.abort("timeout"), 300_000);
    setBusy(true); setError(null); setResult(null);
    try {
      const prediction = await analyzeImage(image.file, controller.signal);
      if (!controller.signal.aborted) setResult(prediction);
    } catch (cause) {
      if (!controller.signal.aborted || controller.signal.reason === "timeout") {
        setError(controller.signal.reason === "timeout" ? "Analysis timed out. Check the API console and retry." : cause instanceof TypeError ? "Could not reach the API. Start the backend and reconnect." : cause instanceof Error ? cause.message : "Analysis failed. Please retry.");
      }
    } finally { window.clearTimeout(timeout); if (request.current === controller) setBusy(false); }
  }

  const ready = connection === "online" && !!status?.detector.ready;
  return <div className="application">
    <header className="app-header"><a className="brand" href="/" aria-label="Bone Tumour Analysis home"><span className="brand-mark"><ScanLine size={23} strokeWidth={1.6} /></span><div><span className="brand-title">Bone Tumour Analysis</span><span className="brand-subtitle">Medical imaging research workstation</span></div></a><div className="header-right"><span className="research-label">RESEARCH PROTOTYPE</span><span className="header-separator" /><div className={`connection ${ready ? "connected" : ""}`} role="status"><span />{connection === "checking" ? "Connecting to API" : ready ? "Detector ready" : connection === "online" ? "Model unavailable" : "API offline"}</div><button className="icon-button" onClick={() => void refreshStatus()} aria-label="Refresh model status" title="Refresh model status"><RefreshCw size={15} className={connection === "checking" ? "spin" : ""} /></button></div></header>
    <main className="main-content"><div className="workspace-intro"><div><div className="eyebrow">ANALYSIS WORKSPACE</div><h1>X-ray region analysis</h1><p>Upload an image, inspect model detections, and compare the results.</p></div><div className="workflow-label"><span>01 Upload</span><ArrowRight size={12} /><span>02 Analyze</span><ArrowRight size={12} /><span>03 Review</span></div></div>
      {connection === "offline" && <div className="connection-banner" role="alert"><AlertCircle size={17} /><p><strong>The inference API is offline.</strong> Start the FastAPI backend, then reconnect.</p><button onClick={() => void refreshStatus()}>Reconnect<RefreshCw size={13} /></button></div>}
      {connection === "online" && !status?.detector.ready && <div className="connection-banner" role="alert"><AlertCircle size={17} /><p>{status?.detector.reason || "Detector is unavailable."}</p><button onClick={() => void refreshStatus()}>Check again</button></div>}
      <div className="workstation-grid"><aside className="input-panel"><div className="panel-heading"><h2>Input image</h2><span className="step-number">01</span></div><p className="panel-description">Select a radiograph for ROI detection.</p><Uploader image={image} busy={busy} onSelect={file => void selectImage(file)} onClear={clearImage} />
        {error && <div className="error-message" role="alert"><AlertCircle size={15} /><p>{error}</p><button className="icon-button" onClick={() => setError(null)} aria-label="Dismiss error"><X size={14} /></button></div>}
        <button className="button primary analyze-button" onClick={() => void analyze()} disabled={!image || !ready || busy}>{busy ? <><LoaderCircle size={16} className="spin" />Analyzing…</> : <><ScanLine size={16} />{result ? "Analyze again" : error && image ? "Retry analysis" : "Analyze image"}<ArrowRight size={15} /></>}</button>
        <p className="analysis-hint">{!image ? "Select an image to enable analysis." : !ready ? "Connect to a ready detector to analyze." : "Analysis runs on the configured research backend."}</p>
        <div className="active-model-mode"><span>Active mode</span><strong>{status?.model_configuration === "btxrd_fold1" ? "BTXRD Fold 1 research" : "Legacy demonstration"}</strong></div>
        <div className="model-details"><span className="section-label">MODEL CONFIGURATION</span><dl><div><dt>Detector</dt><dd>{status?.detector_name ?? "—"}</dd></div><div><dt>Checkpoint</dt><dd title={status?.detector.checkpoint}>{status?.detector.checkpoint.split("/").slice(-3).join("/") ?? "—"}</dd></div><div><dt>Processing</dt><dd>{status?.device.toUpperCase() ?? "—"}</dd></div><div><dt>Input resolution</dt><dd>512 × 512</dd></div></dl>{status?.detector.sha256 && <span className="checkpoint-hash" title={status.detector.sha256}>SHA-256 {status.detector.sha256.slice(0, 12)}…</span>}</div>
      </aside><ImageViewer image={image} result={result} busy={busy} /><ResultsPanel result={result} busy={busy} relationalReady={status?.relational.ready} classifierReady={status?.classifier.ready} hasImage={!!image} /></div>
      {status?.model_configuration === "btxrd_fold1" && <div className="research-mode-notice" role="note"><strong>BTXRD Fold 1 research mode.</strong> One frozen fold-specific detector, relational head and binary normal-versus-tumour classifier are active. Scores are experimental and are not calibrated cancer probabilities.</div>}
      <details id="research-notes" className="research-notes"><summary><span><InfoMark />About this research & current limitations</span><ChevronDown size={15} /></summary><div className="research-body">{status?.model_configuration === "btxrd_fold1" ? <><p>This demonstration uses one frozen Fold-1 BTXRD detector, relational head and binary classifier. It is not an ensemble or a model retrained on all eligible images.</p><p><strong>Research status.</strong> ROI confidence and the classifier score are different model outputs. Neither is a calibrated probability of cancer. No ROI does not rule out a tumour.</p><p><strong>Experimental components.</strong> The mask was learned from BTXRD polygons. The image-level classifier predicts normal versus tumour-positive only, not benign versus malignant. These outputs are not clinically validated.</p></> : <><p>This project studies ROI-guided relational YOLO–SegNet transformers for bone tumour segmentation and classification. The legacy demonstration uses the older Fold-0 YOLO detector.</p><p><strong>Research status.</strong> Its checkpoint learned from rectangular labels with a known letterbox alignment defect. Box confidence is not a calibrated disease probability. No detections does not rule out a tumour.</p><p><strong>Relational component.</strong> {status?.relational.reason || "Model compatibility has not yet been verified by the API."} Legacy masks are preliminary rectangle-supervised predictions, and no classifier is available in this mode.</p></>}<p><strong>Privacy.</strong> The application does not intentionally retain uploaded images or create patient records. The configured hosting providers still process each upload in memory, so use only permitted, de-identified images.</p></div></details>
      <footer className="app-footer"><ShieldCheck size={15} /><p>This application is an experimental research prototype and is not intended for clinical diagnosis.</p><span>Research inference · No application image storage</span></footer>
    </main>
  </div>;
}

function InfoMark() { return <span className="information-mark">i</span>; }
