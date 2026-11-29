"use client";

import { useEffect, useState } from "react";
import { Download, Expand, Focus, ScanLine, ZoomIn, ZoomOut } from "lucide-react";
import type { AnalysisResult, SelectedImage } from "@/lib/types";

interface Props { image: SelectedImage | null; result: AnalysisResult | null; busy: boolean; }

export function ImageViewer({ image, result, busy }: Props) {
  const [mode, setMode] = useState<"original" | "analyzed">("original");
  const [zoom, setZoom] = useState(1);
  const [boxes, setBoxes] = useState(true);
  const [maskVisible, setMaskVisible] = useState(true);
  const [maskOpacity, setMaskOpacity] = useState(.35);
  useEffect(() => { setZoom(1); setMode(result ? "analyzed" : "original"); }, [image?.url, result]);
  const width = result?.image.width ?? image?.width ?? 1;
  const height = result?.image.height ?? image?.height ?? 1;
  return <section className="viewer-shell" aria-label="X-ray image viewer">
    <div className="viewer-topbar"><div className="viewer-title"><Focus size={16} /><h2>Image viewer</h2></div><div className="viewer-tabs" aria-label="Image comparison">
      <button aria-pressed={mode === "original"} onClick={() => setMode("original")}>Original</button>
      <button aria-pressed={mode === "analyzed"} disabled={!result} onClick={() => setMode("analyzed")}>Analyzed</button>
    </div></div>
    <div className={`image-viewport ${image ? "loaded" : ""}`}>
      {!image ? <div className="viewer-empty"><div className="empty-frame"><ScanLine size={38} strokeWidth={1} /><i /><i /><i /><i /></div><h3>Your image workspace</h3><p>Upload an X-ray to begin your analysis.</p><span>Images stay on this local workstation.</span></div> : <>
        <span className="viewport-label">{mode === "analyzed" ? result?.segmentation ? "ROI + relational mask · experimental" : "ROI detection" : "Original image"}</span>
        <div className="image-canvas" style={{ transform: `scale(${zoom})`, aspectRatio: `${width} / ${height}` }}>
          <img src={image.url} alt={mode === "analyzed" ? "Uploaded X-ray with model-predicted ROI boxes" : "Original uploaded X-ray"} draggable={false} />
          {result?.segmentation && mode === "analyzed" && maskVisible && <svg viewBox={`0 0 ${width} ${height}`} className="segmentation-overlay" role="img" aria-label="Experimental relational segmentation overlay" style={{ opacity: maskOpacity }}><image href={result.segmentation.overlay_image} width={width} height={height} /></svg>}
          {result && mode === "analyzed" && boxes && <svg viewBox={`0 0 ${width} ${height}`} className="box-overlay" role="img" aria-label={`${result.detection_count} predicted regions`}>
            {result.detections.map(detection => {
              const [x0, y0, x1, y1] = detection.box;
              const line = Math.max(width, height) / 650;
              const font = Math.max(width, height) / 48;
              const labelWidth = font * 6;
              const lx = Math.min(x0, Math.max(0, width - labelWidth));
              const ly = Math.max(0, y0 - font * 1.55);
              return <g key={detection.id}><rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} fill="none" stroke="#66e2be" strokeWidth={line * 2} /><rect x={lx} y={ly} width={labelWidth} height={font * 1.5} rx={line} fill="#163c32" /><text x={lx + font * .3} y={ly + font} fill="#d0ffed" fontSize={font} fontFamily="Arial, sans-serif">{detection.id} · {(detection.confidence * 100).toFixed(1)}%</text></g>;
            })}
          </svg>}
        </div>
        {busy && <div className="viewer-loading"><span className="loader" />Analyzing image</div>}
      </>}
    </div>
    {result?.segmentation && mode === "analyzed" && <div className="mask-controls"><label><input type="checkbox" checked={maskVisible} onChange={event => setMaskVisible(event.target.checked)} />Experimental mask</label><label>Opacity<input aria-label="Mask opacity" type="range" min="0" max="100" value={Math.round(maskOpacity * 100)} onChange={event => setMaskOpacity(Number(event.target.value) / 100)} disabled={!maskVisible} /><span>{Math.round(maskOpacity * 100)}%</span></label><a href={result.segmentation.mask_image} download="experimental-relational-mask.png">Download mask</a></div>}
    <div className="viewer-toolbar"><div className="zoom-controls"><button className="icon-button" disabled={!image || zoom <= 1} aria-label="Zoom out" onClick={() => setZoom(value => Math.max(1, value - .25))}><ZoomOut size={16} /></button><span aria-live="polite">{Math.round(zoom * 100)}%</span><button className="icon-button" disabled={!image || zoom >= 3} aria-label="Zoom in" onClick={() => setZoom(value => Math.min(3, value + .25))}><ZoomIn size={16} /></button><span className="toolbar-divider" /><button className="fit-button" disabled={!image} onClick={() => setZoom(1)}><Expand size={14} />Fit</button></div>
      {result && mode === "analyzed" && <label className="box-toggle"><input type="checkbox" checked={boxes} onChange={event => setBoxes(event.target.checked)} />ROI boxes</label>}
      {result ? <a className="download-button" href={result.annotated_image} download="xray-roi-analysis.png"><Download size={14} /><span>Download</span></a> : <span className="viewport-note">Aspect ratio preserved</span>}
    </div>
  </section>;
}
