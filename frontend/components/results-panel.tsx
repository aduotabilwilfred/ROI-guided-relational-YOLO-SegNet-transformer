import { ArrowUpRight, CircleCheck, Crosshair, Info, Layers } from "lucide-react";
import type { AnalysisResult } from "@/lib/types";

interface ResultsPanelProps {
  result: AnalysisResult | null;
  busy: boolean;
  relationalReady?: boolean;
  classifierReady?: boolean;
  hasImage?: boolean;
}

export function ResultsPanel({ result, busy, relationalReady = false, classifierReady = false, hasImage = false }: ResultsPanelProps) {
  const maskReady = result ? !!result.segmentation : relationalReady;
  return <aside className="results-panel" aria-label="Analysis results" aria-busy={busy}>
    <div className="panel-heading"><h2>Analysis results</h2><span className="step-number">03</span></div>
    <div className="results-scroll" tabIndex={0} role="region" aria-label="Results details">
      <div aria-live="polite">
        {busy ? <div className="results-empty"><span className="loader" /><h3>Running analysis</h3><p>Processing the image through the available model stages.</p></div> : result ? <>
          <section className="primary-results" aria-label="ROI detection results">
            <div className="result-summary">
              <div className="summary-caption"><CircleCheck size={16} />Analysis complete</div>
              <div className="detection-total"><strong>{result.detection_count}</strong><span>{result.detection_count === 1 ? "region detected" : "regions detected"}</span></div>
            </div>
            {result.detection_count === 0 ? <div className="no-detections"><Crosshair size={20} /><div><h3>No regions detected</h3><p>No boxes met the {(result.confidence_threshold * 100).toFixed(0)}% confidence threshold. This does not rule out a tumour.</p></div></div> : <div className="detection-list">{result.detections.map(detection => <div className="detection-row" key={detection.id}>
              <div className="roi-number">{String(detection.id).padStart(2, "0")}</div>
              <div className="roi-description"><strong>ROI candidate {detection.id}</strong><span>Model confidence</span><details className="roi-coordinates"><summary>Box coordinates</summary><small>{detection.box.map(v => Math.round(v)).join(", ")} px · xyxy</small></details></div>
              <strong className="confidence">{(detection.confidence * 100).toFixed(1)}<span>%</span></strong>
            </div>)}</div>}
          </section>
          <section className="classification-section" aria-label="Experimental binary classification result">
            {result.classification ? <div className={`classification-summary ${result.classification.label === "tumour-positive" ? "positive" : "normal"}`}>
              <span className="classification-kicker">EXPERIMENTAL IMAGE-LEVEL RESULT</span>
              <div><strong>{result.classification.label === "tumour-positive" ? "Tumour-positive" : "Normal"}</strong><span className="classification-score">Model score {(result.classification.score * 100).toFixed(1)}%</span></div>
              <p>Binary normal-versus-tumour output at a fixed {result.classification.threshold.toFixed(2)} threshold. This score is not a calibrated probability of cancer.</p>
            </div> : <div className="classification-unavailable"><strong>Classification unavailable</strong><p>No binary result was returned. Available detection and mask outputs remain usable.</p></div>}
          </section>
          <section className="segmentation-section" aria-label="Relational segmentation results">
            {result.segmentation ? <div className="segmentation-summary">
              <strong><span />Experimental relational mask</strong>
              <dl><div><dt>Predicted image area</dt><dd className="area-value">{(result.segmentation.area_fraction * 100).toFixed(2)}<span>%</span></dd></div><div><dt>Mask threshold</dt><dd>{result.segmentation.threshold.toFixed(2)}</dd></div></dl>
            </div> : <div className="segmentation-unavailable"><strong>Segmentation unavailable</strong><p>No mask was returned. Detection results remain available.</p></div>}
            {result.warnings.filter(warning => warning.startsWith("Segmentation failed") || warning.startsWith("The detector returned no ROI")).map(warning => <p key={warning} className="segmentation-warning" role="note">{warning}</p>)}
          </section>
        </> : <div className="results-empty"><Crosshair size={27} strokeWidth={1.3} /><h3>{hasImage ? "Image ready for analysis" : "Ready when you are"}</h3><p>{hasImage ? "Select Analyze image to view detected regions and available masks." : "Upload an X-ray to begin. Results will appear here after analysis."}</p></div>}
      </div>
      <div className="scientific-note"><Info size={17} /><p>Rectangle-derived training labels had known alignment issues. Predictions are preliminary; masks are not validated tumour boundaries.</p></div>
      {result && <details className="technical-section"><summary>Technical details</summary><dl className="technical-details">
        <div><dt>Inference & rendering</dt><dd>{(result.processing_ms / 1000).toFixed(2)} s</dd></div>
        <div><dt>Detector</dt><dd>{result.detector_name}</dd></div>
        <div><dt>Confidence threshold</dt><dd>{(result.confidence_threshold * 100).toFixed(0)}%</dd></div>
        <div><dt>Model input</dt><dd>512 × 512 px</dd></div>
        {result.segmentation && <div><dt>Mask output</dt><dd>{result.segmentation.model_shape.join(" × ")} px</dd></div>}
      </dl></details>}
      <div className="stage-status"><div><Layers size={17} /><strong>Model outputs</strong></div><p><span className="stage-dot" />Region localization<em>Detection</em></p><p><span className={`stage-dot ${maskReady ? "experimental" : "off"}`} />Relational mask<em>{maskReady ? "Experimental" : "Unavailable"}</em></p><p><span className={`stage-dot ${result?.classification || classifierReady ? "experimental" : "off"}`} />Binary classification<em>{result?.classification || classifierReady ? "Experimental" : "Unavailable"}</em></p></div>
      <a className="research-link" href="#research-notes" onClick={() => { const notes = document.getElementById("research-notes"); if (notes instanceof HTMLDetailsElement) notes.open = true; }}>Research notes & limitations<ArrowUpRight size={15} /></a>
    </div>
  </aside>;
}
