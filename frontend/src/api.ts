import type {
  FrameInspectorData,
  FrameMetric,
  PresetVideo,
  RunRecord,
  SpatialHeatmaps,
  TrackPassport,
  TrackSummary,
} from './types';

const BASE = '/api/v1';

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const body = await res.text();
    throw new Error(body || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => apiJson<{ status: string; version: string; device_available: string }>(`${BASE}/health`),
  listPresets: () => apiJson<PresetVideo[]>(`${BASE}/videos/presets`),
  uploadVideo: (file: File, onProgress: (percent: number) => void) => new Promise<{
    video_id: string; filename: string; width: number; height: number; fps: number; duration_sec: number;
  }>((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open('POST', `${BASE}/videos/upload`);
    request.responseType = 'json';
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(Math.floor(event.loaded * 100 / event.total));
    };
    request.upload.onload = () => onProgress(100);
    request.onload = () => {
      if (request.status >= 200 && request.status < 300 && request.response?.video_id) resolve(request.response);
      else reject(new Error(String(request.response?.detail || `HTTP ${request.status}`)));
    };
    request.onerror = () => reject(new Error('Connection lost during upload.'));
    request.onabort = () => reject(new Error('Upload cancelled.'));
    const form = new FormData();
    form.append('file', file);
    request.send(form);
  }),
  listRuns: () => apiJson<RunRecord[]>(`${BASE}/runs`),
  getRun: (runId: string) => apiJson<RunRecord>(`${BASE}/runs/${runId}`),
  createRun: (payload: Record<string, unknown>) =>
    apiJson<RunRecord>(`${BASE}/runs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  cancelRun: (runId: string) => apiJson<{ run_id: string; cancelled: boolean }>(`${BASE}/runs/${runId}/cancel`, { method: 'POST' }),
  deleteRun: (runId: string) => apiJson<{ run_id: string; deleted: boolean }>(`${BASE}/runs/${runId}`, { method: 'DELETE' }),
  getFrameMetrics: (runId: string) => apiJson<FrameMetric[]>(`${BASE}/runs/${runId}/metrics/frames`),
  getTracks: (runId: string) => apiJson<TrackSummary[]>(`${BASE}/runs/${runId}/tracks`),
  getPassport: (runId: string, trackId: number) => apiJson<TrackPassport>(`${BASE}/runs/${runId}/tracks/${trackId}/passport`),
  getFrameInspector: (runId: string, frameIdx: number) => apiJson<FrameInspectorData>(`${BASE}/runs/${runId}/frames/${frameIdx}`),
  getHeatmaps: (runId: string) => apiJson<SpatialHeatmaps>(`${BASE}/runs/${runId}/heatmaps`),
};
