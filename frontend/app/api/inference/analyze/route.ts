import { callBackend, MAX_PROXY_BODY_BYTES, proxyResponse, unavailableResponse } from "@/lib/backend-proxy";
import { UPLOAD_LIMIT_LABEL } from "@/lib/upload-limit";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";
export const maxDuration = 300;

export async function POST(request: Request): Promise<Response> {
  const contentType = request.headers.get("content-type") || "";
  if (!contentType.toLowerCase().startsWith("multipart/form-data;")) {
    return Response.json({ detail: "Upload a JPEG or PNG image." }, { status: 415 });
  }

  const declaredLength = Number(request.headers.get("content-length") || 0);
  if (Number.isFinite(declaredLength) && declaredLength > MAX_PROXY_BODY_BYTES) {
    return Response.json({ detail: `Choose an image no larger than ${UPLOAD_LIMIT_LABEL}.` }, { status: 413 });
  }

  try {
    const reader = request.body?.getReader();
    if (!reader) return Response.json({ detail: "Upload an image." }, { status: 400 });
    const chunks: Uint8Array[] = [];
    let size = 0;
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        size += value.byteLength;
        if (size > MAX_PROXY_BODY_BYTES) {
          await reader.cancel();
          return Response.json({ detail: `Choose an image no larger than ${UPLOAD_LIMIT_LABEL}.` }, { status: 413 });
        }
        chunks.push(value);
      }
    } finally {
      reader.releaseLock();
    }
    const body = new Uint8Array(size);
    let offset = 0;
    for (const chunk of chunks) { body.set(chunk, offset); offset += chunk.byteLength; }
    const upstream = await callBackend("/analyze", {
      method: "POST",
      headers: { "Content-Type": contentType },
      body,
    });
    return proxyResponse(upstream);
  } catch (error) {
    return unavailableResponse(error);
  }
}
