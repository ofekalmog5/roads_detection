/**
 * API client — talks to the FastAPI backend through the Vite proxy.
 * All endpoints are prefixed with /api which gets rewritten to the backend root.
 */
import type { ProgressEvent, DirEntry, RasterInfo } from "../types";

const BASE = "/api";

async function parseJson<T>(r: Response): Promise<T> {
  const text = await r.text();
  let data: any = null;
  if (text) {
    try { data = JSON.parse(text); } catch { data = null; }
  }
  if (!r.ok) {
    const msg = (data && (data.message || data.error || data.detail)) || text || `HTTP ${r.status}`;
    throw new Error(msg);
  }
  if (data === null) throw new Error("Invalid JSON response from backend");
  return data as T;
}

/* ── Health ──────────────────────────────────────────────────────── */

export async function healthCheck(): Promise<boolean> {
  try {
    const r = await fetch(`${BASE}/health`);
    return r.ok;
  } catch {
    return false;
  }
}

/* ── Device info ─────────────────────────────────────────────────── */

export async function fetchDeviceInfo() {
  const r = await fetch(`${BASE}/device-info`);
  return parseJson<{ cuda: boolean; device: string; gpuName: string; cpuCount: number }>(r);
}

/* ── File operations ─────────────────────────────────────────────── */

export async function listDir(path: string, extensions?: string[]) {
  const r = await fetch(`${BASE}/list-dir`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path, extensions }),
  });
  return parseJson<{ status: string; path: string; entries: DirEntry[] }>(r);
}

export async function fetchRasterInfo(path: string) {
  const r = await fetch(`${BASE}/raster-info`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  });
  return parseJson<RasterInfo>(r);
}

export async function fetchRasterPreview(path: string, maxSize = 1024): Promise<{ blob: Blob; bounds: string }> {
  const r = await fetch(`${BASE}/raster-as-png`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path, maxSize }),
  });
  if (!r.ok) throw new Error(`Failed to fetch preview: ${r.status}`);
  const bounds = r.headers.get("X-Bounds") || "";
  const blob = await r.blob();
  return { blob, bounds };
}

/* ── Recommendations ─────────────────────────────────────────────── */

export async function recommendPrepare(path: string) {
  const r = await fetch(`${BASE}/recommend-prepare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  });
  return parseJson<any>(r);
}

export async function fetchShapefileFields(path: string) {
  const r = await fetch(`${BASE}/shapefile-fields`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  });
  return parseJson<any>(r);
}

export async function recommendTrain(imagesDir: string, masksDir: string) {
  const r = await fetch(`${BASE}/recommend-train`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ imagesDir, masksDir }),
  });
  return parseJson<any>(r);
}

export async function recommendPredict(path: string) {
  const r = await fetch(`${BASE}/recommend-predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  });
  return parseJson<any>(r);
}

/* ── Core operations ─────────────────────────────────────────────── */

export async function runPrepareData(params: {
  orthoPath: string;
  shapefilePath: string;
  outputDir: string;
  tileSize: number;
  overlap: number;
  buffer: number;
  bufferMode: string;
  bufferField: string;
  minRoadPixels: number;
  emptyFraction: number;
  workers: number;
  taskId: string;
}) {
  const r = await fetch(`${BASE}/prepare-data`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  return parseJson<{ status: string; taskId: string }>(r);
}

export async function runTrain(params: {
  imagesDir: string;
  masksDir: string;
  epochs: number;
  batchSize: number;
  lr: number;
  numWorkers: number;
  model: string;
  pretrainedBackbone: boolean;
  freezeBackboneEpochs: number;
  initCheckpoint?: string;
  outputCheckpoint: string;
  taskId: string;
}) {
  const r = await fetch(`${BASE}/train`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  return parseJson<{ status: string; taskId: string }>(r);
}

export async function runPredict(params: {
  inputPath: string;
  checkpointPath: string;
  outputPath: string;
  tileSize: number;
  overlap: number;
  numThreads: number;
  threshold: number;
  model: string;
  taskId: string;
}) {
  const r = await fetch(`${BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  return parseJson<{ status: string; taskId: string }>(r);
}

/* ── Progress streaming ──────────────────────────────────────────── */

export function generateTaskId(): string {
  return crypto.randomUUID?.() ?? `task-${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

export function startProgressStream(
  taskId: string,
  onProgress: (evt: ProgressEvent) => void,
  onDone: () => void,
  onError?: (msg: string) => void,
): () => void {
  const es = new EventSource(`${BASE}/progress/${taskId}`);

  es.onmessage = (e) => {
    try {
      const data = JSON.parse(e.data);
      onProgress(data);
    } catch { /* ignore parse errors */ }
  };

  es.addEventListener("done", () => {
    es.close();
    onDone();
  });

  es.addEventListener("task-error", (e) => {
    es.close();
    try {
      const data = JSON.parse((e as MessageEvent).data);
      onError?.(data.message || "Task failed");
    } catch {
      onError?.("Task failed");
    }
  });

  es.addEventListener("error", (e) => {
    // EventSource auto-reconnects; only report if closed
    if (es.readyState === EventSource.CLOSED) {
      onError?.("Connection lost");
      es.close();
    }
  });

  es.onerror = () => {
    if (es.readyState === EventSource.CLOSED) {
      onError?.("Connection lost");
    }
  };

  return () => es.close();
}

/* ── Cancel ──────────────────────────────────────────────────────── */

export async function cancelTask(taskId: string) {
  const r = await fetch(`${BASE}/cancel/${taskId}`, { method: "POST" });
  return parseJson<{ status: string; message: string }>(r);
}
