import { useEffect, useRef, useState } from 'react';
import { Camera, CircleDot, MapPin, Play, Square, Video } from 'lucide-react';

interface CameraRecord {
  camera_id: string;
  name: string;
  source_type: string;
  source_uri_masked?: string | null;
  approved_host?: string | null;
}

interface LiveTrackBox {
  track_id: number;
  public_id: number | null;
  class_name: string;
  motion_state: string;
  provenance: string;
  xyxy: [number, number, number, number];
  health_score: number;
}

type FeedState = 'stopped' | 'connecting' | 'receiving' | 'unavailable';

export function LiveView({ onReview, onOpenDemo }: { onReview: (cameraId: string) => void; onOpenDemo: () => void }) {
  const [cameras, setCameras] = useState<CameraRecord[]>([]);
  const [cameraId, setCameraId] = useState('caltrans_sr4_lonetree');
  const [recordingEnabled, setRecordingEnabled] = useState(false);
  const [roadPreview, setRoadPreview] = useState<string | null>(null);
  const sessionRef = useRef<string | null>(null);
  const previewUrlRef = useRef<string | null>(null);
  const [captureTime, setCaptureTime] = useState<string | null>(null);
  const [mode, setMode] = useState<'adaptive' | 'fixed_tile' | 'baseline'>('adaptive');

  const [sessionId, setSessionId] = useState<string | null>(null);
  const [feedState, setFeedState] = useState<FeedState>('stopped');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [metrics, setMetrics] = useState<{
    processed_fps: number;
    processed_frames: number;
    dropped_inference_frames: number;
    overlay_delay_ms: number;
    stationary_suppressed_count: number;
    segment_id: string | null;
    tracks: LiveTrackBox[];
  }>({
    processed_fps: 0,
    processed_frames: 0,
    dropped_inference_frames: 0,
    overlay_delay_ms: 0,
    stationary_suppressed_count: 0,
    segment_id: null,
    tracks: [],
  });

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const timerRef = useRef<number | null>(null);
  const pollRef = useRef<number | null>(null);
  const inFlightRef = useRef(false);

  const selectedCamera = cameras.find((c) => c.camera_id === cameraId) || null;
  const isPublicFeed = selectedCamera?.source_type === 'public_hls' || cameraId.startsWith('caltrans_');

  const loadCameras = async () => {
    try {
      const res = await fetch('/api/v1/cameras');
      if (res.ok) {
        const list: CameraRecord[] = await res.json();
        setCameras(list);
        if (!sessionRef.current && list.length > 0 && !list.some((c) => c.camera_id === cameraId)) {
          const firstPreset = list.find((c) => c.source_type === 'public_hls') || list[0];
          setCameraId(firstPreset.camera_id);
        }
      }
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    let mounted = true;
    loadCameras();
    void fetch('/api/v1/live/default')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!mounted || !data || sessionRef.current) return;
        if (data.camera_id) setCameraId(data.camera_id);
        if (data.session_id) {
          sessionRef.current = data.session_id;
          setSessionId(data.session_id);
          setFeedState('connecting');
          startServerPullPolling(data.session_id);
        } else if (data.error) {
          setFeedState('unavailable');
          setErrorMsg(data.error);
        }
      })
      .catch(() => null);
    return () => {
      mounted = false;
      cleanupLive();
    };
  }, []);

  const clearPreviewUrl = () => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
    setRoadPreview(null);
  };

  const cleanupLive = () => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (pollRef.current !== null) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    clearPreviewUrl();
    inFlightRef.current = false;
  };

  const drawOverlay = (tracks: LiveTrackBox[], srcW: number, srcH: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (canvas.width !== srcW || canvas.height !== srcH) {
      canvas.width = srcW;
      canvas.height = srcH;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    for (const t of tracks) {
      const [x1, y1, x2, y2] = t.xyxy;
      ctx.strokeStyle = t.provenance === 'predicted' ? '#f59e0b' : '#14b8a6';
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const label = `ID ${t.public_id ?? t.track_id} ${t.class_name}`;
      ctx.font = '12px ui-monospace, monospace';
      const tw = ctx.measureText(label).width + 8;
      ctx.fillStyle = 'rgba(12, 16, 22, 0.82)';
      ctx.fillRect(x1, Math.max(0, y1 - 18), tw, 17);
      ctx.fillStyle = '#e2f1f0';
      ctx.fillText(label, x1 + 4, Math.max(12, y1 - 5));
    }
  };

  const resetMetrics = () => {
    setCaptureTime(null);
    setMetrics({
      processed_fps: 0,
      processed_frames: 0,
      dropped_inference_frames: 0,
      overlay_delay_ms: 0,
      stationary_suppressed_count: 0,
      segment_id: null,
      tracks: [],
    });
  };

  const handleSelectCamera = async (nextId: string) => {
    if (nextId === cameraId && !sessionRef.current) return;
    if (sessionRef.current) {
      await handleStopLive();
    }
    setCameraId(nextId);
    setErrorMsg(null);
    resetMetrics();
    clearPreviewUrl();
    setFeedState('stopped');
    const nextCam = cameras.find((c) => c.camera_id === nextId);
    if (nextCam?.source_type === 'public_hls' || nextId.startsWith('caltrans_')) {
      setRecordingEnabled(false);
    }
  };

  const startServerPullPolling = (sid: string) => {
    pollRef.current = window.setInterval(async () => {
      if (sessionRef.current !== sid) return;
      try {
        const sRes = await fetch(`/api/v1/live/sessions/${sid}`);
        if (!sRes.ok) return;
        const sData = await sRes.json();
        if (sessionRef.current !== sid) return;

        if (sData.status === 'failed') {
          cleanupLive();
          sessionRef.current = null;
          setSessionId(null);
          setFeedState('unavailable');
          setErrorMsg(sData.error_message || 'Feed unavailable.');
          return;
        }
        if (sData.status === 'stopped') {
          cleanupLive();
          sessionRef.current = null;
          setSessionId(null);
          setFeedState('stopped');
          return;
        }

        const pFrames = sData.processed_frames ?? 0;
        if (pFrames > 0) setFeedState('receiving');
        if (sData.capture_ts_utc) setCaptureTime(sData.capture_ts_utc);
        setMetrics((prev) => ({
          ...prev,
          processed_fps: sData.processed_fps ?? prev.processed_fps,
          processed_frames: pFrames,
          dropped_inference_frames: sData.dropped_inference_frames ?? prev.dropped_inference_frames,
          overlay_delay_ms: sData.overlay_delay_ms ?? prev.overlay_delay_ms,
          stationary_suppressed_count: sData.stationary_suppressed_count ?? prev.stationary_suppressed_count,
          tracks: sData.tracks ?? prev.tracks,
        }));

        const pRes = await fetch(`/api/v1/live/sessions/${sid}/preview?t=${Date.now()}`, { cache: 'no-store' });
        if (pRes.status === 200 && sessionRef.current === sid) {
          const blob = await pRes.blob();
          const objUrl = URL.createObjectURL(blob);
          if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
          previewUrlRef.current = objUrl;
          setRoadPreview(objUrl);
          const tsHdr = pRes.headers.get('X-Capture-Timestamp');
          if (tsHdr) setCaptureTime(tsHdr);
        }
      } catch {
        // transient poll error
      }
    }, 300);
  };

  const handleStartLive = async () => {
    if (sessionRef.current) return;
    setErrorMsg(null);
    resetMetrics();
    clearPreviewUrl();
    setFeedState('connecting');

    const cam = cameras.find((c) => c.camera_id === cameraId);
    const isServerStream = cam?.source_type === 'public_hls' || cam?.source_type === 'rtsp';

    if (isServerStream) {
      try {
        const res = await fetch('/api/v1/live/sessions', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            camera_id: cameraId,
            recording_enabled: cam?.source_type === 'public_hls' ? false : recordingEnabled,
            mode,
          }),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || `HTTP ${res.status}`);
        }
        const sess = await res.json();
        sessionRef.current = sess.session_id;
        setSessionId(sess.session_id);
        startServerPullPolling(sess.session_id);
      } catch (err: any) {
        setFeedState('unavailable');
        setErrorMsg(err?.message || 'Feed unavailable.');
      }
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      setFeedState('unavailable');
      setErrorMsg('Browser camera API (navigator.mediaDevices.getUserMedia) is unavailable in this context.');
      return;
    }

    let mediaStream: MediaStream;
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 10, max: 15 } },
        audio: false,
      });
    } catch (err: any) {
      setFeedState('unavailable');
      const name = err?.name || '';
      if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
        setErrorMsg('Camera permission denied. Allow camera access in browser settings and retry.');
      } else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
        setErrorMsg('No attached camera device found.');
      } else {
        setErrorMsg(err?.message || 'Failed to access camera device.');
      }
      return;
    }

    streamRef.current = mediaStream;
    if (videoRef.current) {
      videoRef.current.srcObject = mediaStream;
      await videoRef.current.play().catch(() => null);
    }

    try {
      const res = await fetch('/api/v1/live/sessions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ camera_id: cameraId, recording_enabled: recordingEnabled, mode }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const sess = await res.json();
      sessionRef.current = sess.session_id;
      setSessionId(sess.session_id);

      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const ws = new WebSocket(`${proto}//${window.location.host}/api/v1/live/sessions/${sess.session_id}/ws`);
      wsRef.current = ws;

      ws.onopen = () => {
        timerRef.current = window.setInterval(() => {
          const vid = videoRef.current;
          if (!vid || vid.readyState < 2 || ws.readyState !== WebSocket.OPEN || ws.bufferedAmount > 262144) return;
          if (!captureCanvasRef.current) captureCanvasRef.current = document.createElement('canvas');
          const c = captureCanvasRef.current;
          const vw = vid.videoWidth || 1280;
          const vh = vid.videoHeight || 720;
          c.width = vw;
          c.height = vh;
          const cctx = c.getContext('2d');
          if (!cctx) return;
          cctx.drawImage(vid, 0, 0, vw, vh);
          const jpegB64 = c.toDataURL('image/jpeg', 0.8);
          const skipInf = inFlightRef.current;
          if (!skipInf) inFlightRef.current = true;
          ws.send(JSON.stringify({
            jpeg_b64: jpegB64,
            capture_ts_utc: new Date().toISOString(),
            skip_inference: skipInf,
          }));
        }, 100);
      };

      ws.onmessage = (ev) => {
        const data = JSON.parse(ev.data);
        if (!data.inference_skipped) inFlightRef.current = false;
        if (data.error) {
          setErrorMsg(data.error);
          setFeedState('unavailable');
          return;
        }
        if (data.inference_skipped) {
          setMetrics((prev) => ({ ...prev, dropped_inference_frames: data.dropped_inference_frames ?? prev.dropped_inference_frames }));
          return;
        }
        const tracks = data.tracks || [];
        setFeedState('receiving');
        if (data.capture_ts_utc) setCaptureTime(data.capture_ts_utc);
        setMetrics({
          processed_fps: data.processed_fps ?? 0,
          processed_frames: data.processed_frames ?? 0,
          dropped_inference_frames: data.dropped_inference_frames ?? 0,
          overlay_delay_ms: data.overlay_delay_ms ?? 0,
          stationary_suppressed_count: data.stationary_suppressed_count ?? 0,
          segment_id: data.segment_id ?? null,
          tracks,
        });
        if (data.frame_wh) {
          drawOverlay(tracks, data.frame_wh[0], data.frame_wh[1]);
        }
      };

      ws.onerror = () => {
        setFeedState('unavailable');
        setErrorMsg('Live WebSocket connection error.');
      };

      ws.onclose = () => {
        if (wsRef.current !== ws) return;
        cleanupLive();
        sessionRef.current = null;
        setSessionId(null);
        setFeedState('stopped');
      };
    } catch (err: any) {
      cleanupLive();
      setFeedState('unavailable');
      setErrorMsg(err?.message || 'Failed to start live session.');
    }
  };

  const handleStopLive = async () => {
    const sid = sessionRef.current || sessionId;
    sessionRef.current = null;
    cleanupLive();
    resetMetrics();
    setSessionId(null);
    setFeedState('stopped');
    if (sid) {
      await fetch(`/api/v1/live/sessions/${sid}/stop`, { method: 'POST' }).catch(() => null);
    }
  };

  const statusLabel =
    feedState === 'receiving' && metrics.processed_frames > 0
      ? (metrics.tracks.length > 0 ? 'Live' : 'Connected (0 detections)')
      : feedState === 'connecting'
      ? 'Connecting'
      : feedState === 'unavailable'
      ? 'Feed Unavailable'
      : 'Stopped';

  const statusBadgeClass =
    statusLabel === 'Live'
      ? 'badge-teal'
      : statusLabel === 'Connected (0 detections)'
      ? 'badge-teal'
      : statusLabel === 'Feed Unavailable'
      ? 'badge-rose'
      : 'badge-amber';

  return (
    <div className="camera-workspace">
      <aside className="panel" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <span style={{ fontWeight: 700, fontSize: 14, display: 'flex', alignItems: 'center', gap: 6 }}>
            <Camera size={15} /> Road Camera Console
          </span>
          <span className={`badge ${statusBadgeClass}`}>
            {statusLabel}
          </span>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          <span style={{ fontSize: 11, color: 'var(--text-muted)', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Select Road Source
          </span>
          {cameras.map((cam) => {
            const active = cameraId === cam.camera_id;
            const kindLabel = cam.source_type === 'public_hls' ? 'Caltrans D4 Public' : cam.source_type === 'browser' ? 'Local Camera' : cam.source_type;
            return (
              <button
                key={cam.camera_id}
                type="button"
                aria-pressed={active}
                onClick={() => handleSelectCamera(cam.camera_id)}
                className={`btn ${active ? 'btn-primary' : ''}`}
                style={{ justifyContent: 'flex-start', textAlign: 'left', minHeight: 44, fontSize: 12, padding: '8px 12px', borderRadius: 12 }}
              >
                <MapPin size={13} style={{ flexShrink: 0 }} />
                <span className="wrap-anywhere" style={{ flex: 1 }}>{cam.name}</span>
                <span style={{ fontSize: 10, opacity: 0.75 }}>{kindLabel}</span>
              </button>
            );
          })}
        </div>

        <label style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 4 }}>
          Tiling Mode
          <select value={mode} onChange={(e) => setMode(e.target.value as any)} disabled={!!sessionId}>
            <option value="adaptive">Adaptive Tiling</option>
            <option value="fixed_tile">Fixed 2×2 Tiles</option>
            <option value="baseline">Baseline Full Frame</option>
          </select>
        </label>

        <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, color: 'var(--text-secondary)' }}>
          <input
            type="checkbox"
            checked={isPublicFeed ? false : recordingEnabled}
            onChange={(e) => setRecordingEnabled(e.target.checked)}
            disabled={!!sessionId || isPublicFeed}
          />
          {isPublicFeed ? 'Recording disabled for public Caltrans feeds' : 'Opt-in: Record MP4 segments for Replay'}
        </label>

        <div style={{ display: 'flex', gap: 8 }}>
          <button
            type="button"
            className="btn btn-primary"
            disabled={!!sessionId || feedState === 'connecting'}
            onClick={handleStartLive}
            style={{ flex: 1, justifyContent: 'center' }}
          >
            <Play size={14} /> Start Live
          </button>
          <button
            type="button"
            className="btn"
            disabled={!sessionId && feedState !== 'connecting'}
            onClick={handleStopLive}
            style={{ flex: 1, justifyContent: 'center' }}
          >
            <Square size={14} /> Stop
          </button>
        </div>

        {errorMsg && (
          <div role="alert" style={{ fontSize: 12, color: '#9f1239', background: '#ffe4e6', border: '1px solid rgba(190,18,60,0.25)', padding: 10, borderRadius: 12 }}>
            {errorMsg}
          </div>
        )}

        {selectedCamera && (
          <div className="camera-actions">
            {isPublicFeed && (
              <a className="btn" target="_blank" rel="noreferrer"
                href={`https://www.openstreetmap.org/search?query=${encodeURIComponent(selectedCamera.name)}`}>
                <MapPin size={14} /> View location
              </a>
            )}
            <button className="btn" type="button" onClick={() => onReview(cameraId)}>
              Review time range
            </button>
            <button className="btn" type="button" onClick={onOpenDemo}>
              Recorded Road Demo (Saigon · 46.8s)
            </button>
          </div>
        )}

        <div style={{ fontSize: 11, color: 'var(--text-muted)', borderTop: '1px solid var(--border-subtle)', paddingTop: 8 }}>
          {isPublicFeed
            ? 'Attribution: Public road camera feed provided by Caltrans District 4 (CWWP2).'
            : 'Local browser or operator-authorized camera feed.'}
        </div>
      </aside>

      <section className="panel" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center', justifyContent: 'space-between' }}>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
            <span className="badge badge-teal"><Video size={12} /> {selectedCamera?.name || cameraId}</span>
            {sessionId && recordingEnabled && !isPublicFeed && (
              <span className="badge" style={{ background: 'rgba(244,63,94,0.18)', color: '#fda4af', borderColor: 'rgba(244,63,94,0.4)' }}>
                <CircleDot size={12} /> REC {metrics.segment_id || 'writing'}
              </span>
            )}
          </div>
          <div className="mono" style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'flex', gap: 12, flexWrap: 'wrap' }}>
            <span>FPS: {metrics.processed_fps.toFixed(1)}</span>
            <span>Frames: {metrics.processed_frames}</span>
            {captureTime && (
              <time dateTime={captureTime}>
                Acquired: {new Date(captureTime).toLocaleString('en-IN', { timeZone: 'Asia/Kolkata', hour12: false })} IST
              </time>
            )}
            <span>Dropped Inf: {metrics.dropped_inference_frames}</span>
            <span>Overlay Delay: {metrics.overlay_delay_ms.toFixed(1)}ms</span>
            <span>Stationary Suppressed: {metrics.stationary_suppressed_count}</span>
          </div>
        </div>

        <div style={{ position: 'relative', width: '100%', aspectRatio: '16 / 9', background: '#1c1917', borderRadius: 14, overflow: 'hidden', border: '1px solid var(--border-subtle)' }}>
          {roadPreview && (
            <img
              src={roadPreview}
              alt={`Live frame from ${selectedCamera?.name || cameraId}`}
              style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain' }}
            />
          )}
          <video ref={videoRef} playsInline muted style={{ width: '100%', height: '100%', objectFit: 'contain' }} />
          <canvas ref={canvasRef} style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'contain', pointerEvents: 'none' }} />
          {!roadPreview && !streamRef.current && (
            <div style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center', color: '#e7e5e4', fontSize: 13, padding: 20, textAlign: 'center' }}>
              {feedState === 'connecting'
                ? `Connecting to ${selectedCamera?.name || cameraId} and decoding first frame...`
                : feedState === 'unavailable'
                ? (errorMsg || 'Feed unavailable.')
                : `Select a camera preset and click Start Live to view real-time frames & detections.`}
            </div>
          )}
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center', fontSize: 12 }}>
          <span style={{ color: 'var(--text-secondary)', fontWeight: 600 }}>Active detection IDs</span>
          {metrics.tracks.length > 0 ? (
            metrics.tracks.map((t) => (
              <span key={t.track_id} className="badge badge-teal mono">
                ID #{t.public_id ?? t.track_id} · {t.class_name}
              </span>
            ))
          ) : (
            <span style={{ color: 'var(--text-muted)' }}>
              {feedState === 'receiving'
                ? '0 moving two-wheelers detected in current frame (video active).'
                : 'No active detections yet.'}
            </span>
          )}
        </div>
      </section>
    </div>
  );
}
