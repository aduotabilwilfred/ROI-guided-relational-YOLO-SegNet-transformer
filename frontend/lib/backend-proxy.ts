import "server-only";
import { MAX_UPLOAD_BYTES } from "./upload-limit";

const DEFAULT_TIMEOUT_MS = 300_000;
export const MAX_PROXY_BODY_BYTES = MAX_UPLOAD_BYTES + 64 * 1024;

function backendUrl(path: string): string {
  const configured = process.env.BACKEND_API_URL?.trim();
  if (!configured) {
    throw new Error("BACKEND_API_URL is not configured.");
  }
  const url = new URL(configured);
  const loopback = ["127.0.0.1", "localhost", "[::1]"].includes(url.hostname);
  if (url.protocol !== "https:" && !(loopback && url.protocol === "http:")) {
    throw new Error("BACKEND_API_URL must use HTTPS (HTTP is allowed for local development only).");
  }
  if (url.username || url.password || url.search || url.hash) throw new Error("Invalid backend URL.");
  return `${configured.replace(/\/$/, "")}${path}`;
}

function backendHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra);
  const token = process.env.BACKEND_API_TOKEN?.trim();
  if (!token && process.env.NODE_ENV === "production") throw new Error("BACKEND_API_TOKEN is required.");
  if (token) headers.set("Authorization", `Bearer ${token}`);
  return headers;
}

function timeoutSignal(): AbortSignal {
  const parsed = Number(process.env.BACKEND_TIMEOUT_MS || DEFAULT_TIMEOUT_MS);
  const timeout = Number.isFinite(parsed) && parsed > 0 ? parsed : DEFAULT_TIMEOUT_MS;
  return AbortSignal.timeout(timeout);
}

export async function callBackend(path: string, init?: RequestInit): Promise<Response> {
  return fetch(backendUrl(path), {
    ...init,
    cache: "no-store",
    redirect: "error",
    headers: backendHeaders(init?.headers),
    signal: timeoutSignal(),
  });
}

export function proxyResponse(upstream: Response): Response {
  const headers = new Headers({
    "Cache-Control": "no-store",
    "Content-Type": upstream.headers.get("content-type") || "application/json",
    "X-Content-Type-Options": "nosniff",
  });
  const retryAfter = upstream.headers.get("retry-after");
  if (retryAfter) headers.set("Retry-After", retryAfter);
  return new Response(upstream.body, { status: upstream.status, headers });
}

export function unavailableResponse(error: unknown): Response {
  const timedOut = error instanceof Error && (error.name === "TimeoutError" || error.name === "AbortError");
  return Response.json(
    { detail: timedOut ? "The inference service timed out. Please retry." : "The inference service is unavailable." },
    { status: timedOut ? 504 : 503, headers: { "Cache-Control": "no-store" } },
  );
}
