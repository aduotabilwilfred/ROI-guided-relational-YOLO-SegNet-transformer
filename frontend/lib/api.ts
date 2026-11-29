import type { AnalysisResult, ModelStatus } from "./types";

const API = (process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

async function parseResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `The API returned an error (${response.status}). Please retry.`);
  }
  return response.json() as Promise<T>;
}

export async function getStatus(signal?: AbortSignal): Promise<ModelStatus> {
  const response = await fetch(`${API}/health`, { cache: "no-store", signal });
  return parseResponse<ModelStatus>(response);
}

export async function analyzeImage(file: File, signal: AbortSignal): Promise<AnalysisResult> {
  const data = new FormData();
  data.append("file", file);
  const response = await fetch(`${API}/analyze`, { method: "POST", body: data, signal });
  return parseResponse<AnalysisResult>(response);
}
