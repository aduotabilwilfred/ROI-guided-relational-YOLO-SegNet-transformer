import { callBackend, proxyResponse, unavailableResponse } from "@/lib/backend-proxy";
import { MAX_UPLOAD_BYTES } from "@/lib/upload-limit";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";
export const maxDuration = 300;

export async function GET(): Promise<Response> {
  try {
    const upstream = await callBackend("/health");
    if (!upstream.ok) return proxyResponse(upstream);
    const status = await upstream.json();
    return Response.json({ ...status, max_upload_bytes: Math.min(status.max_upload_bytes, MAX_UPLOAD_BYTES) }, {
      headers: { "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff" },
    });
  } catch (error) {
    return unavailableResponse(error);
  }
}
