"use client";

import { useRef, useState } from "react";
import { FileImage, FolderOpen, Upload, X } from "lucide-react";
import type { SelectedImage } from "@/lib/types";
import { UPLOAD_LIMIT_LABEL } from "@/lib/upload-limit";

interface Props {
  image: SelectedImage | null;
  busy: boolean;
  onSelect: (file: File) => void;
  onClear: () => void;
}

export function Uploader({ image, busy, onSelect, onClear }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  return <>
    <input ref={input} className="sr-only" type="file" accept="image/jpeg,image/png" aria-label="Upload X-ray image" onChange={event => {
      const file = event.target.files?.[0];
      if (file) onSelect(file);
      event.target.value = "";
    }} />
    <div className={`upload-area ${dragging ? "dragging" : ""} ${image ? "has-image" : ""}`}
      onDragOver={event => { event.preventDefault(); setDragging(true); }}
      onDragLeave={() => setDragging(false)}
      onDrop={event => { event.preventDefault(); setDragging(false); const file = event.dataTransfer.files[0]; if (file) onSelect(file); }}>
      {image ? <>
        <div className="selected-file"><span className="file-symbol"><FileImage size={21} /></span><div><strong title={image.file.name}>{image.file.name}</strong><span>{(image.file.size / 1024 / 1024).toFixed(2)} MB · {image.file.type === "image/png" ? "PNG" : "JPEG"}</span></div><button className="icon-button remove-file" onClick={onClear} aria-label="Remove image"><X size={16} /></button></div>
        <button className="text-button" onClick={() => input.current?.click()}><FolderOpen size={14} />Replace image</button>
      </> : <>
        <span className="upload-symbol"><Upload size={22} strokeWidth={1.5} /></span>
        <strong>Drop an X-ray here</strong>
        <span>or select a file from your device</span>
        <button className="button secondary" onClick={() => input.current?.click()}><FolderOpen size={15} />Choose image</button>
        <small>JPEG or PNG · up to {UPLOAD_LIMIT_LABEL}</small>
      </>}
    </div>
    {image && <dl className="image-metadata"><div><dt>Dimensions</dt><dd>{image.width} × {image.height} px</dd></div><div><dt>Image source</dt><dd>Local upload</dd></div><div><dt>Image retention</dt><dd>Not retained</dd></div></dl>}
    {busy && <p className="muted text-xs">You can replace the image to cancel this request.</p>}
  </>;
}
