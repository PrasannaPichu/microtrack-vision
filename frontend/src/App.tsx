import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  Download,
  Eye,
  Film,
  Layers,
  Pause,
  Play,
  RefreshCw,
  ShieldCheck,
  SkipBack,
  SkipForward,
  Square,
  Trash2,
  Upload,
} from 'lucide-react';
import { api } from './api';
import { MotionPassportModal } from './components/MotionPassportModal';
import { SpatialHeatmapPanel } from './components/SpatialHeatmapPanel';
import { TelemetryCharts } from './components/TelemetryCharts';
import type {
  FrameInspectorData,
  FrameMetric,
  PresetVideo,
  RunRecord,
  SpatialHeatmaps,
  TrackPassport,
  TrackSummary,
} from './types';

type TabKey = 'playback' | 'inspector' | 'heatmaps' | 'charts' | 'tracks';

function cleanRunTitle(filename: string): string {
  const withoutExt = filename.replace(/\.[^.]+$/, '');
  const stripped = withoutExt
    .replace(/[_-]?\d{3,4}x\d{3,4}/gi, '')
    .replace(/[_-]?\d+fps/gi, '')
    .replace(/[_-]?normalized/gi, '');
  const words = stripped
    .replace(/[_-]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  if (words.length === 0) return filename;
  return words
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase())
    .join(' ');
}

function formatRunTimestamp(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const datePart = new Intl.DateTimeFormat('en-GB', {
    day: 'numeric',
    month: 'short',
    timeZone: 'Asia/Kolkata',
  }).format(d);
  const timePart = new Intl.DateTimeFormat('en-US', {
    hour: 'numeric',
    minute: '2-digit',
    hour12: true,
    timeZone: 'Asia/Kolkata',
  }).format(d);
  return `${datePart} · ${timePart}`;
}

function buildRunDisplayMap(runs: RunRecord[]): Map<string, { title: string; subtitle: string }> {
  const chronological = [...runs].sort((a, b) => {
    const t = a.created_at.localeCompare(b.created_at);
    return t !== 0 ? t : a.run_id.localeCompare(b.run_id);
  });
  const counts = new Map<string, number>();
  const map = new Map<string, { title: string; subtitle: string }>();
  for (const r of chronological) {
    const title = cleanRunTitle(r.source_filename);
    const baseSub = formatRunTimestamp(r.created_at);
    const key = `${title}||${baseSub}`;
    const idx = (counts.get(key) ?? 0) + 1;
    counts.set(key, idx);
    map.set(r.run_id, {
      title,
      subtitle: idx > 1 ? `${baseSub} · #${idx}` : baseSub,
    });
  }
  return map;
}

export function App() {
  const [health, setHealth] = useState<{ status: string; device_available: string } | null>(null);
  const [presets, setPresets] = useState<PresetVideo[]>([]);
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [activeRun, setActiveRun] = useState<RunRecord | null>(null);
  const [activeTab, setActiveTab] = useState<TabKey>('playback');

  // Form / upload state
  const [selectedSource, setSelectedSource] = useState<string>('');
  const [uploadedVideoId, setUploadedVideoId] = useState<string | null>(null);
  const [uploadStatus, setUploadStatus] = useState<string>('');
  const [submitting, setSubmitting] = useState(false);
  const submitLock = useRef(false);
  const [modelName, setModelName] = useState<'yolo26s' | 'yolo26n' | 'yolo11n'>('yolo26s');
  const [tilingMode, setTilingMode] = useState<'adaptive' | 'fixed_tile' | 'baseline'>('adaptive');
  const [inputSize, setInputSize] = useState<number>(960);
  const [maxFrames, setMaxFrames] = useState<string>('');
  const [debugOverlays, setDebugOverlays] = useState<boolean>(false);
  const [rewindRecovery, setRewindRecovery] = useState<boolean>(false);
  const [errorBanner, setErrorBanner] = useState<string>('');

  // Telemetry state
  const [frameMetrics, setFrameMetrics] = useState<FrameMetric[]>([]);
  const [tracks, setTracks] = useState<TrackSummary[]>([]);
  const [heatmaps, setHeatmaps] = useState<SpatialHeatmaps | null>(null);
  const [inspectorFrame, setInspectorFrame] = useState<number>(0);
  const [inspectorData, setInspectorData] = useState<FrameInspectorData | null>(null);
  const [passport, setPassport] = useState<TrackPassport | null>(null);

  // Dual video sync refs
  const origVideoRef = useRef<HTMLVideoElement>(null);
  const annVideoRef = useRef<HTMLVideoElement>(null);
  const [isPlaying, setIsPlaying] = useState(false);

  const refreshRuns = useCallback(async () => {
    try {
      const list = await api.listRuns();
      setRuns(list);
      setActiveRun((current) => current ?? list[0] ?? null);
    } catch (e) {
      setErrorBanner(String(e));
    }
  }, []);

  useEffect(() => {
    api.health().then(setHealth).catch(() => {});
    api.listPresets().then((p) => {
      setPresets(p);
      if (p.length > 0) setSelectedSource(p[0].path);
    }).catch(() => {});
    refreshRuns();
  }, [refreshRuns]);

  const activeRunId = activeRun?.run_id;
  const runInProgress = activeRun?.status === 'queued' || activeRun?.status === 'running';

  useEffect(() => {
    if (!activeRunId || !runInProgress) return;
    let cancelled = false;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const latest = await api.getRun(activeRunId);
        if (cancelled) return;
        setActiveRun((current) => current?.run_id === activeRunId ? latest : current);
        if (latest.status !== 'queued' && latest.status !== 'running') {
          void refreshRuns();
          return;
        }
      } catch {
        // Retry on the next tick after a transient connection error.
      }
      if (!cancelled) timer = window.setTimeout(poll, 700);
    };
    void poll();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [activeRunId, runInProgress, refreshRuns]);

  // Load telemetry when a completed run is selected
  useEffect(() => {
    if (!activeRun || activeRun.status !== 'completed') {
      setFrameMetrics([]);
      setTracks([]);
      setHeatmaps(null);
      setInspectorData(null);
      return;
    }
    const rid = activeRun.run_id;
    api.getFrameMetrics(rid).then(setFrameMetrics).catch(() => {});
    api.getTracks(rid).then(setTracks).catch(() => {});
    api.getHeatmaps(rid).then(setHeatmaps).catch(() => {});
    api.getFrameInspector(rid, inspectorFrame).then(setInspectorData).catch(() => {});
  }, [activeRun?.run_id, activeRun?.status, inspectorFrame]);

  const handleUpload = async (file: File | undefined) => {
    if (!file || submitLock.current) return;
    submitLock.current = true;
    setSubmitting(true);
    setUploadedVideoId(null);
    setErrorBanner('');
    setUploadStatus('Uploading video…');
    try {
      const res = await api.uploadVideo(file, (percent) => setUploadStatus(
        percent === 100 ? 'Upload complete. Validating video…' : `Uploading video… ${percent}%`,
      ));
      setUploadedVideoId(res.video_id);
      setUploadStatus(`Uploaded ${res.filename}. Starting tracking…`);
      await createTrackingRun(res.video_id);
      setUploadStatus(`Uploaded ${res.filename}. Follow tracking progress in the run panel.`);
    } catch (e) {
      setUploadStatus('');
      setErrorBanner(`Upload or tracking start failed: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      submitLock.current = false;
      setSubmitting(false);
    }
  };

  const createTrackingRun = async (videoId: string | null) => {
    setErrorBanner('');
    const payload: Record<string, unknown> = {
      model_name: modelName,
      tiling_mode: tilingMode,
      input_size: inputSize,
      show_debug_overlays: debugOverlays,
      enable_rewind_recovery: rewindRecovery,
    };
    if (videoId) {
      payload.video_id = videoId;
    } else if (selectedSource) {
      const presetMatch = presets.find((p) => p.path === selectedSource || p.id === selectedSource);
      if (presetMatch) {
        payload.preset_id = presetMatch.id;
      } else {
        payload.source_path = selectedSource;
      }
    } else {
      setErrorBanner('Please upload a video or select a normalized preset clip.');
      return;
    }
    if (maxFrames.trim()) {
      payload.max_frames = Number(maxFrames.trim());
    }
    const created = await api.createRun(payload);
    setActiveRun(created);
    void refreshRuns();
  };

  const handleStartRun = async () => {
    if (submitLock.current || runInProgress) return;
    submitLock.current = true;
    setSubmitting(true);
    setErrorBanner('');
    try {
      await createTrackingRun(uploadedVideoId);
    } catch (e) {
      setErrorBanner(String(e));
    } finally {
      submitLock.current = false;
      setSubmitting(false);
    }
  };

  const togglePlay = () => {
    const o = origVideoRef.current;
    const a = annVideoRef.current;
    if (!a) return;
    if (a.paused) {
      a.play();
      o?.play();
      setIsPlaying(true);
    } else {
      a.pause();
      o?.pause();
      setIsPlaying(false);
    }
  };

  const stepFrame = (delta: number) => {
    const a = annVideoRef.current;
    const o = origVideoRef.current;
    if (!a) return;
    a.pause();
    o?.pause();
    setIsPlaying(false);
    const nextTime = Math.max(0, a.currentTime + delta * 0.1);
    a.currentTime = nextTime;
    if (o) o.currentTime = nextTime;
    setInspectorFrame(Math.round(nextTime * 10));
  };

  const syncFromAnnotated = () => {
    const a = annVideoRef.current;
    const o = origVideoRef.current;
    if (!a) return;
    if (o && Math.abs(o.currentTime - a.currentTime) > 0.12) {
      o.currentTime = a.currentTime;
    }
    setInspectorFrame(Math.round(a.currentTime * 10));
  };

  const statusBadge = (status: RunRecord['status']) => {
    if (status === 'completed') return 'badge badge-teal';
    if (status === 'running' || status === 'queued') return 'badge badge-amber';
    if (status === 'failed') return 'badge badge-rose';
    return 'badge badge-slate';
  };

  const runDisplayMap = buildRunDisplayMap(runs);
  const activeDisplay = activeRun
    ? (runDisplayMap.get(activeRun.run_id) ?? {
        title: cleanRunTitle(activeRun.source_filename),
        subtitle: formatRunTimestamp(activeRun.created_at),
      })
    : null;

  const progressPct =
    activeRun && activeRun.total_frames > 0
      ? Math.min(100, Math.round((activeRun.processed_frames / activeRun.total_frames) * 100))
      : 0;

  return (
    <div className="traffic-grid-bg" style={{ minHeight: '100vh' }}>
      <div className="mt-shell">
      <header className="mt-header">
        <div
          style={{
            padding: '14px 22px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 12,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <div
              style={{
                width: 38,
                height: 38,
                borderRadius: 11,
                background: 'var(--accent-navy)',
                display: 'grid',
                placeItems: 'center',
                color: 'var(--accent-ivory)',
                fontWeight: 700,
                fontSize: 14,
              }}
            >
              MT
            </div>
            <div>
              <h1 className="mt-title" style={{ margin: 0 }}>
                MicroTrack Vision
              </h1>
              <div className="mt-subtitle">
                Small-vehicle detection and tracking
              </div>
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span className="badge badge-teal">
              <ShieldCheck size={12} /> Local-First · {health?.device_available?.toUpperCase() || 'MPS/CPU'}
            </span>
            <button className="btn" onClick={refreshRuns} type="button" aria-label="Refresh runs">
              <RefreshCw size={14} /> Refresh
            </button>
          </div>
        </div>
      </header>

      {errorBanner && (
        <div
          role="alert"
          style={{
            maxWidth: 1680,
            margin: '12px auto 0',
            padding: '10px 20px',
          }}
        >
          <div className="panel" style={{ padding: '10px 14px', borderColor: 'var(--border-strong)', background: 'var(--bg-elevated)', color: 'var(--text-primary)', fontSize: 13 }}>
            {errorBanner}
          </div>
        </div>
      )}

      <main className="layout-shell">
        {/* Left Sidebar: Configuration & Run History */}
        <aside className="sidebar-col">
          <div className="sidebar-inner">
          <section className="panel config-panel" aria-label="New Run Configuration">
            <div className="panel-header">
              <span>New Tracking Run</span>
              <span className="mono" style={{ fontSize: 12, fontWeight: 500, color: 'var(--text-muted)' }}>1280×720 @ 10 FPS</span>
            </div>
            <div style={{ padding: 14, display: 'grid', gap: 12, fontSize: 13 }}>
              <label style={{ display: 'grid', gap: 4 }}>
                <span style={{ color: 'var(--text-secondary)', fontSize: 12 }}>Preset Normalized Clip</span>
                <select
                  value={selectedSource}
                  onChange={(e) => {
                    setSelectedSource(e.target.value);
                    setUploadedVideoId(null);
                  }}
                  style={{
                    background: 'var(--bg-elevated)',
                    color: 'var(--text-primary)',
                    border: '1px solid var(--border-subtle)',
                    borderRadius: 8,
                    padding: '8px 10px',
                  }}
                >
                  {presets.length === 0 && <option value="">No preset clips found</option>}
                  {presets.map((p) => (
                    <option key={p.id} value={p.path}>
                      {p.filename} ({p.duration_sec}s · {p.frame_count}f)
                    </option>
                  ))}
                </select>
              </label>

              <div>
                <label className="btn" style={{ width: '100%', justifyContent: 'center' }}>
                  <Upload size={14} /> Upload Custom Video (.mp4/.webm)
                  <input
                    type="file"
                    accept="video/*"
                    disabled={submitting || runInProgress}
                    style={{ display: 'none' }}
                    onChange={(e) => handleUpload(e.target.files?.[0])}
                  />
                </label>
                {uploadStatus && (
                  <div role="status" className="mono" style={{ fontSize: 11, color: 'var(--accent-teal)', marginTop: 6 }}>
                    {uploadStatus}
                  </div>
                )}
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                <label style={{ display: 'grid', gap: 4 }}>
                  <span style={{ color: 'var(--text-secondary)', fontSize: 12 }}>Detector</span>
                  <select
                    value={modelName}
                    onChange={(e) => setModelName(e.target.value as 'yolo26s' | 'yolo26n' | 'yolo11n')}
                    style={{ background: 'var(--bg-elevated)', color: 'var(--text-primary)', border: '1px solid var(--border-subtle)', borderRadius: 8, padding: 7 }}
                  >
                    <option value="yolo26s">YOLO26s (Best Tiny)</option>
                    <option value="yolo26n">YOLO26n (Fastest)</option>
                    <option value="yolo11n">YOLO11n (Baseline)</option>
                  </select>
                </label>
                <label style={{ display: 'grid', gap: 4 }}>
                  <span style={{ color: 'var(--text-secondary)', fontSize: 12 }}>Vision Mode</span>
                  <select
                    value={tilingMode}
                    onChange={(e) => setTilingMode(e.target.value as 'adaptive' | 'fixed_tile' | 'baseline')}
                    style={{ background: 'var(--bg-elevated)', color: 'var(--text-primary)', border: '1px solid var(--border-subtle)', borderRadius: 8, padding: 7 }}
                  >
                    <option value="adaptive">Adaptive Vision (P1)</option>
                    <option value="fixed_tile">Fixed Overlap Tiles</option>
                    <option value="baseline">Full-Frame Only</option>
                  </select>
                </label>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                <label style={{ display: 'grid', gap: 4 }}>
                  <span style={{ color: 'var(--text-secondary)', fontSize: 12 }}>Input Size</span>
                  <select
                    value={inputSize}
                    onChange={(e) => setInputSize(Number(e.target.value))}
                    style={{ background: 'var(--bg-elevated)', color: 'var(--text-primary)', border: '1px solid var(--border-subtle)', borderRadius: 8, padding: 7 }}
                  >
                    <option value={640}>640 px</option>
                    <option value={960}>960 px</option>
                    <option value={1280}>1280 px</option>
                  </select>
                </label>
                <label style={{ display: 'grid', gap: 4 }}>
                  <span style={{ color: 'var(--text-secondary)', fontSize: 12 }}>Max Frames (opt)</span>
                  <input
                    type="number"
                    placeholder="All"
                    value={maxFrames}
                    onChange={(e) => setMaxFrames(e.target.value)}
                    style={{ background: 'var(--bg-elevated)', color: 'var(--text-primary)', border: '1px solid var(--border-subtle)', borderRadius: 8, padding: 7 }}
                  />
                </label>
              </div>

              <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, color: 'var(--text-secondary)' }}>
                <input type="checkbox" checked={debugOverlays} onChange={(e) => setDebugOverlays(e.target.checked)} />
                Include predicted, stationary and tentative debug overlays
              </label>
              <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, color: 'var(--text-secondary)' }}>
                <input type="checkbox" checked={rewindRecovery} onChange={(e) => setRewindRecovery(e.target.checked)} />
                Enable offline Time-Rewind Recovery (P2)
              </label>

              <button className="btn btn-primary" onClick={handleStartRun} disabled={submitting || runInProgress} type="button" style={{ justifyContent: 'center' }}>
                <Play size={14} /> Launch Tracking Run
              </button>
            </div>
          </section>

          <section className="panel history-panel" aria-label="Run History">
            <div className="panel-header">
              <span style={{ fontWeight: 600, fontSize: 14 }}>Run History ({runs.length})</span>
            </div>
            <div className="history-list">
              {runs.length === 0 && (
                <div style={{ padding: 14, color: 'var(--text-muted)', fontSize: 12 }}>
                  No runs recorded yet. Launch a run above to inspect live telemetry.
                </div>
              )}
              {runs.map((r) => {
                const isSelected = activeRun?.run_id === r.run_id;
                const display = runDisplayMap.get(r.run_id) ?? {
                  title: cleanRunTitle(r.source_filename),
                  subtitle: formatRunTimestamp(r.created_at),
                };
                return (
                  <button
                    key={r.run_id}
                    type="button"
                    onClick={() => setActiveRun(r)}
                    aria-pressed={isSelected}
                    aria-label={`${display.title}, ${display.subtitle}, ${r.status}`}
                    title={`${display.title} (${r.source_filename}) · Run ID ${r.run_id}`}
                    className={`history-card ${isSelected ? 'selected' : ''}`}
                  >
                    <div className="history-card-top">
                      <span className="history-card-title">{display.title}</span>
                      <span className={statusBadge(r.status)}>{r.status}</span>
                    </div>
                    <div className="mono history-card-subtitle">
                      {display.subtitle}
                    </div>
                    <div className="mono history-card-meta">
                      <span>{r.processed_frames}/{r.total_frames}f · {r.device}</span>
                      <span>{r.achieved_fps > 0 ? `${r.achieved_fps.toFixed(1)} FPS` : '—'}</span>
                    </div>
                  </button>
                );
              })}
            </div>
          </section>
          </div>
        </aside>

        {/* Main Workspace */}
        <section className="results-col">
          {!activeRun ? (
            <div className="panel" style={{ padding: 48, textAlign: 'center' }}>
              <Film size={32} style={{ color: 'var(--accent-teal)', marginBottom: 10 }} />
              <div style={{ fontSize: 17, fontWeight: 600 }}>Ready for Small-Vehicle Tracking</div>
              <div style={{ fontSize: 13, color: 'var(--text-secondary)', marginTop: 6 }}>
                Select a preset clip or upload a video on the left to inspect synchronized playback, Motion Passports, and spatial heatmaps.
              </div>
            </div>
          ) : (
            <>
              {/* Active Run Summary & Progress */}
              <div className="panel" style={{ padding: 16 }}>
                <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
                  <div>
                    <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
                      <span style={{ fontSize: 18, fontWeight: 700, letterSpacing: '-0.02em' }}>
                        {activeDisplay?.title ?? activeRun.source_filename}
                      </span>
                      <span className={statusBadge(activeRun.status)}>{activeRun.status}</span>
                      <span className="badge badge-slate">{activeRun.device}</span>
                    </div>
                    <div className="mono" style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 3 }}>
                      {activeDisplay?.subtitle}
                    </div>
                    <div className="mono wrap-anywhere" style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 4 }}>
                      Run ID: {activeRun.run_id} · Source: {activeRun.source_filename} · SHA {activeRun.source_sha256.slice(0, 12)} · Config {activeRun.config_sha256}
                    </div>
                  </div>

                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                    {(activeRun.status === 'running' || activeRun.status === 'queued') && (
                      <button className="btn btn-danger" onClick={() => api.cancelRun(activeRun.run_id)} type="button">
                        <Square size={14} /> Cancel
                      </button>
                    )}
                    {activeRun.status === 'completed' && (
                      <>
                        <a className="btn btn-primary" href={`/api/v1/runs/${activeRun.run_id}/artifacts/annotated.mp4`} download style={{ textDecoration: 'none' }}>
                          <Download size={14} /> Annotated MP4
                        </a>
                        <a className="btn" href={`/api/v1/runs/${activeRun.run_id}/artifacts/telemetry/tracks.parquet`} download style={{ textDecoration: 'none' }}>
                          <Download size={14} /> Parquet
                        </a>
                      </>
                    )}
                    <button
                      className="btn btn-danger"
                      onClick={async () => {
                        await api.deleteRun(activeRun.run_id);
                        setActiveRun(null);
                        refreshRuns();
                      }}
                      type="button"
                      aria-label="Delete run"
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                </div>

                {/* Progress Bar */}
                <div style={{ marginTop: 12 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: 'var(--text-secondary)', marginBottom: 4 }}>
                    <span>Frame Progress: {activeRun.processed_frames} / {activeRun.total_frames}</span>
                    <span className="mono">
                      {progressPct}% {activeRun.achieved_fps > 0 ? `· ${activeRun.achieved_fps.toFixed(2)} FPS · ${activeRun.wall_time_sec.toFixed(1)}s` : ''}
                    </span>
                  </div>
                  <div style={{ height: 6, background: 'var(--bg-elevated)', borderRadius: 999, overflow: 'hidden' }}>
                    <div
                      style={{
                        width: `${progressPct}%`,
                        height: '100%',
                        background: activeRun.status === 'failed' ? 'var(--accent-navy)' : 'var(--accent-teal)',
                        transition: 'width 0.3s ease',
                      }}
                    />
                  </div>
                  {activeRun.error_message && (
                    <div style={{ marginTop: 8, fontSize: 12, color: 'var(--accent-navy)', fontWeight: 500 }}>
                      Failure reason: {activeRun.error_message}
                    </div>
                  )}
                </div>

                {/* KPI Strip (from real run data) */}
                {activeRun.status === 'completed' && (
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: 10, marginTop: 14 }}>
                    <div style={{ background: 'var(--bg-elevated)', padding: 12, borderRadius: 10, border: '1px solid var(--border-subtle)' }}>
                      <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>End-to-End Throughput</div>
                      <div className="mono" style={{ fontSize: 16, fontWeight: 700, color: 'var(--accent-teal)' }}>
                        {activeRun.achieved_fps.toFixed(2)} FPS
                      </div>
                    </div>
                    <div style={{ background: 'var(--bg-elevated)', padding: 12, borderRadius: 10, border: '1px solid var(--border-subtle)' }}>
                      <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>Public Moving Tracks</div>
                      <div className="mono" style={{ fontSize: 16, fontWeight: 700 }}>
                        {tracks.filter((t) => t.is_public).length}
                      </div>
                    </div>
                    <div style={{ background: 'var(--bg-elevated)', padding: 12, borderRadius: 10, border: '1px solid var(--border-subtle)' }}>
                      <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>Suppressed / Internal</div>
                      <div className="mono" style={{ fontSize: 16, fontWeight: 700, color: 'var(--accent-navy)' }}>
                        {tracks.filter((t) => !t.is_public).length}
                      </div>
                    </div>
                    <div style={{ background: 'var(--bg-elevated)', padding: 12, borderRadius: 10, border: '1px solid var(--border-subtle)' }}>
                      <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>Mean Det Latency</div>
                      <div className="mono" style={{ fontSize: 16, fontWeight: 700 }}>
                        {frameMetrics.length > 0
                          ? `${(frameMetrics.reduce((s, m) => s + m.det_latency_ms, 0) / frameMetrics.length).toFixed(1)} ms`
                          : '—'}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* Navigation Tabs */}
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                <button className={`btn ${activeTab === 'playback' ? 'btn-primary' : ''}`} onClick={() => setActiveTab('playback')} type="button">
                  <Film size={14} /> Synchronized Playback
                </button>
                <button className={`btn ${activeTab === 'inspector' ? 'btn-primary' : ''}`} onClick={() => setActiveTab('inspector')} type="button">
                  <Eye size={14} /> Frame Inspector (F:{inspectorFrame})
                </button>
                <button className={`btn ${activeTab === 'heatmaps' ? 'btn-primary' : ''}`} onClick={() => setActiveTab('heatmaps')} type="button">
                  <Layers size={14} /> Blind-Spot Heatmaps
                </button>
                <button className={`btn ${activeTab === 'charts' ? 'btn-primary' : ''}`} onClick={() => setActiveTab('charts')} type="button">
                  <Activity size={14} /> Telemetry Charts
                </button>
                <button className={`btn ${activeTab === 'tracks' ? 'btn-primary' : ''}`} onClick={() => setActiveTab('tracks')} type="button">
                  Motion Passports ({tracks.length})
                </button>
              </div>

              {/* Tab Content */}
              <div className="panel">
                {activeTab === 'playback' && (
                  <div style={{ padding: 14 }}>
                    {activeRun.status !== 'completed' ? (
                      <div style={{ padding: 24, color: 'var(--text-muted)', fontSize: 13 }}>
                        Annotated video will appear here once run {activeRun.run_id} completes.
                      </div>
                    ) : (
                      <>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginBottom: 12, alignItems: 'center' }}>
                          <button className="btn btn-primary" onClick={togglePlay} type="button">
                            {isPlaying ? <Pause size={14} /> : <Play size={14} />}
                            {isPlaying ? 'Pause' : 'Play Sync'}
                          </button>
                          <button className="btn" onClick={() => stepFrame(-1)} type="button">
                            <SkipBack size={14} /> -1f
                          </button>
                          <button className="btn" onClick={() => stepFrame(1)} type="button">
                            <SkipForward size={14} /> +1f
                          </button>
                          <span className="mono" style={{ fontSize: 12, color: 'var(--text-secondary)', marginLeft: 'auto' }}>
                            Inspecting Frame #{inspectorFrame} ({(inspectorFrame * 0.1).toFixed(1)}s)
                          </span>
                        </div>

                        <div className="dual-video-grid">
                          <div>
                            <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 6 }}>Original Source</div>
                            <video
                              ref={origVideoRef}
                              src={`/api/v1/runs/${activeRun.run_id}/artifacts/source.mp4`}
                              muted
                              playsInline
                              controls
                              className="media-stage-16x9"
                            />
                          </div>
                          <div>
                            <div style={{ fontSize: 12, color: 'var(--accent-teal)', marginBottom: 6 }}>Annotated Output (1280×720 @ 10 FPS)</div>
                            <video
                              ref={annVideoRef}
                              src={`/api/v1/runs/${activeRun.run_id}/artifacts/annotated.mp4`}
                              muted
                              playsInline
                              controls
                              onTimeUpdate={syncFromAnnotated}
                              className="media-stage-16x9"
                            />
                          </div>
                        </div>
                        {activeRun.source_filename.includes('saigon') && (
                          <div style={{ marginTop: 10, fontSize: 11, color: 'var(--text-muted)' }}>
                            Sample footage attribution:{' '}
                            <a
                              href="https://commons.wikimedia.org/wiki/File:Saigon_traffic-oVbn3HeLDA0.webm"
                              target="_blank"
                              rel="noreferrer"
                              style={{ color: 'var(--accent-teal)', fontWeight: 500, textDecoration: 'none' }}
                            >
                              Saigon traffic, Karel Bilek
                            </a>{' '}
                            · CC BY-SA 4.0
                          </div>
                        )}
                      </>
                    )}
                  </div>
                )}

                {activeTab === 'inspector' && (
                  <div style={{ padding: 14 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 12 }}>
                      <label style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                        Frame Index:
                        <input
                          type="number"
                          min={0}
                          max={Math.max(0, activeRun.total_frames - 1)}
                          value={inspectorFrame}
                          onChange={(e) => setInspectorFrame(Math.max(0, Number(e.target.value)))}
                          style={{ marginLeft: 8, width: 90, background: 'var(--bg-elevated)', color: 'var(--text-primary)', border: '1px solid var(--border-subtle)', borderRadius: 6, padding: '4px 8px' }}
                        />
                      </label>
                    </div>
                    {!inspectorData ? (
                      <div style={{ color: 'var(--text-muted)', fontSize: 13 }}>No frame data available.</div>
                    ) : (
                      <div style={{ display: 'grid', gap: 14 }}>
                        <div>
                          <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 6 }}>
                            Inference Regions ({inspectorData.inference_regions.length})
                          </div>
                          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                            {inspectorData.inference_regions.map((reg, i) => (
                              <span key={i} className="badge badge-slate">
                                {reg.region_id}: {reg.reason} ({reg.latency_ms.toFixed(1)}ms, {reg.det_count} dets)
                              </span>
                            ))}
                          </div>
                        </div>
                        <div>
                          <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 6 }}>
                            Track States & Reasoning ({inspectorData.tracks.length})
                          </div>
                          <div style={{ maxHeight: 260, overflowY: 'auto', border: '1px solid var(--border-subtle)', borderRadius: 8 }}>
                            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
                              <thead>
                                <tr style={{ background: 'var(--bg-elevated)', color: 'var(--text-secondary)', textAlign: 'left' }}>
                                  <th style={{ padding: '6px 10px' }}>ID</th>
                                  <th style={{ padding: '6px 10px' }}>Public</th>
                                  <th style={{ padding: '6px 10px' }}>Class</th>
                                  <th style={{ padding: '6px 10px' }}>Identity</th>
                                  <th style={{ padding: '6px 10px' }}>Motion</th>
                                  <th style={{ padding: '6px 10px' }}>Health</th>
                                  <th style={{ padding: '6px 10px' }}>Provenance</th>
                                </tr>
                              </thead>
                              <tbody>
                                {inspectorData.tracks.map((t) => (
                                  <tr
                                    key={t.track_id}
                                    onClick={() => api.getPassport(activeRun.run_id, t.track_id).then(setPassport)}
                                    style={{ borderTop: '1px solid var(--border-subtle)', cursor: 'pointer' }}
                                  >
                                    <td className="mono" style={{ padding: '5px 10px', color: 'var(--accent-teal)' }}>#{t.track_id}</td>
                                    <td className="mono" style={{ padding: '5px 10px' }}>{t.public_id ?? 'suppressed'}</td>
                                    <td style={{ padding: '5px 10px' }}>{t.class_name}</td>
                                    <td className="mono" style={{ padding: '5px 10px' }}>{t.identity_state}</td>
                                    <td className="mono" style={{ padding: '5px 10px' }}>{t.motion_state}</td>
                                    <td className="mono" style={{ padding: '5px 10px' }}>{t.health_score.toFixed(2)}</td>
                                    <td className="mono" style={{ padding: '5px 10px' }}>{t.provenance}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {activeTab === 'heatmaps' && <SpatialHeatmapPanel heatmaps={heatmaps} />}

                {activeTab === 'charts' && (
                  <TelemetryCharts
                    metrics={frameMetrics}
                    onSelectFrame={(fidx) => {
                      setInspectorFrame(fidx);
                      setActiveTab('inspector');
                    }}
                  />
                )}

                {activeTab === 'tracks' && (
                  <div style={{ padding: 14, maxHeight: 420, overflowY: 'auto' }}>
                    <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
                      <thead>
                        <tr style={{ background: 'var(--bg-elevated)', color: 'var(--text-secondary)', textAlign: 'left' }}>
                          <th style={{ padding: '7px 10px' }}>Track ID</th>
                          <th style={{ padding: '7px 10px' }}>Public ID</th>
                          <th style={{ padding: '7px 10px' }}>Class</th>
                          <th style={{ padding: '7px 10px' }}>Motion</th>
                          <th style={{ padding: '7px 10px' }}>Span</th>
                          <th style={{ padding: '7px 10px' }}>Mean Health</th>
                          <th style={{ padding: '7px 10px' }}>Passport</th>
                        </tr>
                      </thead>
                      <tbody>
                        {tracks.map((t) => (
                          <tr key={t.track_id} style={{ borderTop: '1px solid var(--border-subtle)' }}>
                            <td className="mono" style={{ padding: '6px 10px' }}>#{t.track_id}</td>
                            <td className="mono" style={{ padding: '6px 10px', color: t.is_public ? 'var(--accent-teal)' : 'var(--text-muted)' }}>
                              {t.public_id ?? 'suppressed'}
                            </td>
                            <td style={{ padding: '6px 10px' }}>{t.class_name}</td>
                            <td className="mono" style={{ padding: '6px 10px' }}>{t.motion_state}</td>
                            <td className="mono" style={{ padding: '6px 10px' }}>{t.first_frame}–{t.last_frame}</td>
                            <td className="mono" style={{ padding: '6px 10px' }}>{t.mean_health.toFixed(3)}</td>
                            <td style={{ padding: '6px 10px' }}>
                              <button
                                className="btn"
                                style={{ padding: '4px 10px', fontSize: 11 }}
                                onClick={() => api.getPassport(activeRun.run_id, t.track_id).then(setPassport)}
                                type="button"
                              >
                                Inspect
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </>
          )}
        </section>
      </main>

      <MotionPassportModal passport={passport} onClose={() => setPassport(null)} />
      </div>
    </div>
  );
}

export default App;
