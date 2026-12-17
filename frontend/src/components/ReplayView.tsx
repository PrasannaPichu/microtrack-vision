import { useEffect, useState } from 'react';
import { CalendarClock, Download, Film, RefreshCw, Square, Trash2 } from 'lucide-react';
import type { RunRecord } from '../types';

interface SegmentRecord {
  segment_id: string;
  camera_id: string;
  session_id: string;
  start_ts_utc: string;
  end_ts_utc: string;
  frame_count: number;
  fps: number;
  width: number;
  height: number;
  byte_size: number;
  status: string;
}

interface TimelineData {
  camera_id: string;
  requested_start_utc: string;
  requested_end_utc: string;
  segments: SegmentRecord[];
  gaps: Array<{ start_ts_utc: string; end_ts_utc: string; reason: string }>;
  track_observations_count: number;
  available_frames: number;
}

interface TrackSummaryRow {
  session_id?: string;
  track_id: number;
  public_id: number | null;
  class_name: string;
  first_seen?: string;
  last_seen?: string;
  first_sec?: number;
  last_sec?: number;
  observations: number;
}

interface RangeAnalysis {
  unique_tracks: number;
  observations: number;
  classes: Array<{ name: string; tracks: number }>;
  tracks: TrackSummaryRow[];
}

const IST_TZ = 'Asia/Kolkata';

function formatIst(iso: string | undefined | null): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString('en-IN', {
    timeZone: IST_TZ,
    year: 'numeric',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  }) + ' IST';
}

function defaultKolkataDateTime(offsetHours = 0): string {
  const d = new Date(Date.now() + offsetHours * 3600 * 1000);
  const parts = new Intl.DateTimeFormat('en-CA', {
    timeZone: IST_TZ,
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  }).formatToParts(d);
  const get = (t: string) => parts.find((p) => p.type === t)?.value || '00';
  const hh = get('hour') === '24' ? '00' : get('hour');
  return `${get('year')}-${get('month')}-${get('day')}T${hh}:${get('minute')}`;
}

function formatSec(sec: number | undefined): string {
  if (sec === undefined) return '—';
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, '0');
  return `${String(m).padStart(2, '0')}:${s}`;
}

export function ReplayView({
  initialCameraId,
  initialRunId,
  runs = [],
}: {
  initialCameraId?: string;
  initialRunId?: string;
  runs?: RunRecord[];
}) {
  const completedRuns = runs.filter((r) => r.status === 'completed');
  const [sourceKind, setSourceKind] = useState<'camera' | 'run'>(initialRunId ? 'run' : 'camera');

  const [cameras, setCameras] = useState<Array<{ camera_id: string; name: string; source_type?: string }>>([]);
  const [cameraId, setCameraId] = useState(initialCameraId || 'browser_default');
  const [startLocal, setStartLocal] = useState(() => defaultKolkataDateTime(-2));
  const [endLocal, setEndLocal] = useState(() => defaultKolkataDateTime(0));
  const [includeOverlays, setIncludeOverlays] = useState(true);

  // Completed Upload Run clip-relative controls
  const [selectedRunId, setSelectedRunId] = useState<string>(initialRunId || completedRuns[0]?.run_id || '');
  const [startSec, setStartSec] = useState<number>(8);
  const [endSec, setEndSec] = useState<number>(20);
  const [runClipUrl, setRunClipUrl] = useState<string | null>(null);

  const [timeline, setTimeline] = useState<TimelineData | null>(null);
  const [analysis, setAnalysis] = useState<RangeAnalysis | null>(null);
  const [activeSeg, setActiveSeg] = useState<SegmentRecord | null>(null);
  const [exportJob, setExportJob] = useState<any>(null);
  const [retention, setRetention] = useState<{ max_age_hours: number; max_storage_mb: number } | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (initialCameraId) {
      setSourceKind('camera');
      setCameraId(initialCameraId);
    }
  }, [initialCameraId]);

  useEffect(() => {
    if (initialRunId) {
      setSourceKind('run');
      setSelectedRunId(initialRunId);
      setStartSec(8);
      setEndSec(20);
      void loadRunRange(initialRunId, 8, 20);
    }
  }, [initialRunId]);

  useEffect(() => {
    if (!selectedRunId && completedRuns.length > 0) {
      setSelectedRunId(completedRuns[0].run_id);
    }
  }, [completedRuns, selectedRunId]);

  useEffect(() => {
    fetch('/api/v1/cameras').then((r) => r.json()).then(setCameras).catch(() => null);
    fetch('/api/v1/retention').then((r) => r.json()).then(setRetention).catch(() => null);
  }, []);

  const loadRunRange = async (rid = selectedRunId, sSec = startSec, eSec = endSec) => {
    if (!rid) {
      setErrorMsg('No completed upload run selected.');
      return;
    }
    setErrorMsg(null);
    setTimeline(null);
    setExportJob(null);
    try {
      const qs = new URLSearchParams({ start_sec: String(sSec), end_sec: String(eSec) });
      const res = await fetch(`/api/v1/replay/runs/${rid}/range?${qs.toString()}`);
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      setAnalysis({
        unique_tracks: data.unique_tracks,
        observations: data.observations,
        classes: data.classes,
        tracks: data.tracks,
      });
      setRunClipUrl(`/api/v1/replay/runs/${rid}/clip?start_sec=${sSec}&end_sec=${eSec}&include_overlays=${includeOverlays}`);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Failed to load recorded run interval');
    }
  };

  const handleLoadTimeline = async () => {
    if (sourceKind === 'run') {
      await loadRunRange();
      return;
    }
    setErrorMsg(null);
    setRunClipUrl(null);
    const start = `${startLocal}:00`;
    const end = `${endLocal}:00`;
    try {
      const qs = new URLSearchParams({ camera_id: cameraId, start, end, tz: IST_TZ });
      const [tlRes, trkRes] = await Promise.all([
        fetch(`/api/v1/replay/timeline?${qs.toString()}`),
        fetch(`/api/v1/replay/tracks?${qs.toString()}`),
      ]);
      if (!tlRes.ok) {
        const err = await tlRes.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${tlRes.status}`);
      }
      const data: TimelineData = await tlRes.json();
      setTimeline(data);
      setActiveSeg(data.segments[0] ?? null);

      if (trkRes.ok) {
        const rows: any[] = await trkRes.json();
        const byTrack = new Map<string, TrackSummaryRow>();
        for (const r of rows) {
          const key = `${r.session_id}-${r.track_id}`;
          const cur = byTrack.get(key);
          if (!cur) {
            byTrack.set(key, {
              session_id: r.session_id,
              track_id: r.track_id,
              public_id: r.public_id,
              class_name: r.class_name,
              first_seen: r.capture_ts_utc,
              last_seen: r.capture_ts_utc,
              observations: 1,
            });
          } else {
            cur.observations += 1;
            if (r.capture_ts_utc < (cur.first_seen || '')) cur.first_seen = r.capture_ts_utc;
            if (r.capture_ts_utc > (cur.last_seen || '')) cur.last_seen = r.capture_ts_utc;
          }
        }
        const trackList = Array.from(byTrack.values()).sort((a, b) => b.observations - a.observations);
        const clsMap = new Map<string, number>();
        for (const t of trackList) clsMap.set(t.class_name, (clsMap.get(t.class_name) || 0) + 1);
        setAnalysis({
          unique_tracks: trackList.length,
          observations: rows.length,
          classes: Array.from(clsMap.entries()).map(([name, tracks]) => ({ name, tracks })),
          tracks: trackList.slice(0, 20),
        });
      }
    } catch (err: any) {
      setErrorMsg(err?.message || 'Failed to load replay timeline');
    }
  };

  const handleStartExport = async () => {
    if (sourceKind === 'run') {
      await loadRunRange();
      return;
    }
    setErrorMsg(null);
    const start = `${startLocal}:00`;
    const end = `${endLocal}:00`;
    try {
      const res = await fetch('/api/v1/replay/exports', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          camera_id: cameraId,
          start,
          end,
          timezone: IST_TZ,
          include_overlays: includeOverlays,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const job = await res.json();
      setExportJob(job);

      const poll = window.setInterval(async () => {
        const jr = await fetch(`/api/v1/replay/exports/${job.export_id}`);
        if (!jr.ok) {
          window.clearInterval(poll);
          return;
        }
        const jdata = await jr.json();
        setExportJob(jdata);
        if (['completed', 'failed', 'cancelled'].includes(jdata.status)) {
          window.clearInterval(poll);
        }
      }, 450);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Failed to start export');
    }
  };

  const handleCancelExport = async () => {
    if (!exportJob?.export_id) return;
    await fetch(`/api/v1/replay/exports/${exportJob.export_id}/cancel`, { method: 'POST' }).catch(() => null);
  };

  const handleCleanup = async () => {
    const res = await fetch('/api/v1/retention/cleanup', { method: 'POST' });
    if (res.ok) await handleLoadTimeline();
  };

  const selectedCamObj = cameras.find((c) => c.camera_id === cameraId);
  const isPublicNoRecord = selectedCamObj?.source_type === 'public_hls';

  return (
    <div className="camera-workspace">
      <aside className="panel" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <span style={{ fontWeight: 700, fontSize: 14, display: 'flex', alignItems: 'center', gap: 6 }}>
            <CalendarClock size={15} /> Time-Range Replay
          </span>
          <span className="badge badge-teal">IST (Asia/Kolkata)</span>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
          <button
            type="button"
            className={`btn ${sourceKind === 'camera' ? 'btn-primary' : ''}`}
            onClick={() => setSourceKind('camera')}
            style={{ justifyContent: 'center', fontSize: 12 }}
          >
            Live Cameras
          </button>
          <button
            type="button"
            className={`btn ${sourceKind === 'run' ? 'btn-primary' : ''}`}
            onClick={() => setSourceKind('run')}
            style={{ justifyContent: 'center', fontSize: 12 }}
          >
            Uploaded Runs ({completedRuns.length})
          </button>
        </div>

        {sourceKind === 'camera' ? (
          <>
            <label style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 4 }}>
              Camera Source
              <select value={cameraId} onChange={(e) => setCameraId(e.target.value)}>
                {cameras.map((c) => (
                  <option key={c.camera_id} value={c.camera_id}>{c.name}</option>
                ))}
              </select>
            </label>

            <label style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 4 }}>
              Start (IST · Asia/Kolkata)
              <input type="datetime-local" value={startLocal} onChange={(e) => setStartLocal(e.target.value)} />
            </label>

            <label style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 4 }}>
              End (IST · Asia/Kolkata)
              <input type="datetime-local" value={endLocal} onChange={(e) => setEndLocal(e.target.value)} />
            </label>
          </>
        ) : (
          <>
            <label style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 4 }}>
              Completed Upload / Demo Run
              <select value={selectedRunId} onChange={(e) => setSelectedRunId(e.target.value)}>
                {completedRuns.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.run_id} · {r.source_filename}
                  </option>
                ))}
              </select>
            </label>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
              <label style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 4 }}>
                Start (sec)
                <input type="number" min={0} step={1} value={startSec} onChange={(e) => setStartSec(Number(e.target.value))} />
              </label>
              <label style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 4 }}>
                End (sec)
                <input type="number" min={1} step={1} value={endSec} onChange={(e) => setEndSec(Number(e.target.value))} />
              </label>
            </div>
          </>
        )}

        <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, color: 'var(--text-secondary)' }}>
          <input type="checkbox" checked={includeOverlays} onChange={(e) => setIncludeOverlays(e.target.checked)} />
          Include original tracking overlays
        </label>

        <div style={{ display: 'flex', gap: 8 }}>
          <button type="button" className="btn btn-primary" onClick={handleLoadTimeline} style={{ flex: 1, justifyContent: 'center' }}>
            <RefreshCw size={14} /> Analyze Interval
          </button>
          {sourceKind === 'camera' && (
            <button
              type="button"
              className="btn"
              disabled={isPublicNoRecord}
              onClick={handleStartExport}
              style={{ flex: 1, justifyContent: 'center' }}
              title={isPublicNoRecord ? 'Recording is disabled for public feeds' : 'Export interval MP4'}
            >
              <Film size={14} /> Export MP4
            </button>
          )}
        </div>

        {isPublicNoRecord && sourceKind === 'camera' && (
          <div style={{ fontSize: 12, color: 'var(--accent-amber)', background: '#fef3c7', padding: 10, borderRadius: 12 }}>
            Public Caltrans feeds do not record video segments. Saved tracking observations for the interval are shown without video export.
          </div>
        )}

        {retention && sourceKind === 'camera' && (
          <div style={{ paddingTop: 8, borderTop: '1px solid var(--border-subtle)', fontSize: 12, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 6 }}>
            <div>Retention: {retention.max_age_hours}h · {retention.max_storage_mb} MB</div>
            <button type="button" className="btn" onClick={handleCleanup}>
              <Trash2 size={13} /> Run Retention Cleanup
            </button>
          </div>
        )}

        {errorMsg && (
          <div role="alert" style={{ fontSize: 12, color: '#9f1239', background: '#ffe4e6', border: '1px solid rgba(190,18,60,0.25)', padding: 10, borderRadius: 12 }}>
            {errorMsg}
          </div>
        )}
      </aside>

      <section className="panel" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 14 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
          <span style={{ fontWeight: 700, fontSize: 14 }}>
            {sourceKind === 'run' ? 'Clip-Relative Run Interval Analysis' : 'Time-Range Observations & Playback (IST)'}
          </span>
          {timeline && (
            <span className="mono" style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
              {timeline.segments.length} ready segment(s) · {timeline.available_frames} frames · {timeline.gaps.length} gap(s)
            </span>
          )}
        </div>

        {analysis && (
          <>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: 10 }} aria-label="Traffic observations in selected interval">
              <div style={{ background: 'var(--bg-elevated)', padding: '10px 14px', borderRadius: 12, border: '1px solid var(--border-subtle)', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Track identities</span>
                <strong className="mono" style={{ fontSize: 16 }}>{analysis.unique_tracks}</strong>
              </div>
              <div style={{ background: 'var(--bg-elevated)', padding: '10px 14px', borderRadius: 12, border: '1px solid var(--border-subtle)', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Observations</span>
                <strong className="mono" style={{ fontSize: 16 }}>{analysis.observations}</strong>
              </div>
              <div style={{ background: 'var(--bg-elevated)', padding: '10px 14px', borderRadius: 12, border: '1px solid var(--border-subtle)', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Vehicle classes</span>
                <strong className="mono" style={{ fontSize: 16 }}>{analysis.classes.length}</strong>
              </div>
            </div>

            {analysis.classes.length > 0 && (
              <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                {analysis.classes.map((item) => `${item.name}: ${item.tracks} track(s)`).join(' · ')}
              </div>
            )}

            {analysis.tracks.length > 0 ? (
              <div className="table-scroll" style={{ border: '1px solid var(--border-subtle)', borderRadius: 12 }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12, textAlign: 'left' }}>
                  <thead>
                    <tr style={{ background: 'var(--bg-elevated)', borderBottom: '1px solid var(--border-subtle)' }}>
                      <th style={{ padding: '8px 10px' }}>ID</th>
                      <th style={{ padding: '8px 10px' }}>Vehicle Class</th>
                      <th style={{ padding: '8px 10px' }}>First Seen</th>
                      <th style={{ padding: '8px 10px' }}>Last Seen</th>
                      <th style={{ padding: '8px 10px' }}>Observations</th>
                    </tr>
                  </thead>
                  <tbody>
                    {analysis.tracks.map((track) => (
                      <tr key={`${track.session_id || 'run'}-${track.track_id}`} style={{ borderBottom: '1px solid var(--border-subtle)' }}>
                        <td className="mono" style={{ padding: '8px 10px', fontWeight: 600 }}>#{track.public_id ?? track.track_id}</td>
                        <td style={{ padding: '8px 10px' }}>{track.class_name}</td>
                        <td className="mono" style={{ padding: '8px 10px' }}>
                          {track.first_seen ? formatIst(track.first_seen) : formatSec(track.first_sec)}
                        </td>
                        <td className="mono" style={{ padding: '8px 10px' }}>
                          {track.last_seen ? formatIst(track.last_seen) : formatSec(track.last_sec)}
                        </td>
                        <td className="mono" style={{ padding: '8px 10px' }}>{track.observations}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div style={{ fontSize: 12, color: 'var(--text-secondary)', padding: 12, background: 'var(--bg-elevated)', borderRadius: 12 }}>
                No moving-vehicle observations were saved for this interval.
              </div>
            )}
          </>
        )}

        {timeline && timeline.gaps.length > 0 && (
          <div style={{ fontSize: 12, color: 'var(--text-secondary)', background: 'var(--bg-elevated)', padding: 10, borderRadius: 12 }}>
            <strong>Coverage gaps (IST):</strong>
            <ul style={{ margin: '6px 0 0', paddingLeft: 18 }}>
              {timeline.gaps.map((gap, index) => (
                <li key={index} className="mono">
                  {formatIst(gap.start_ts_utc)} → {formatIst(gap.end_ts_utc)} ({gap.reason === 'no_recorded_footage' ? 'No footage recorded in this period' : gap.reason})
                </li>
              ))}
            </ul>
          </div>
        )}

        {sourceKind === 'run' && runClipUrl ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div className="media-stage-16x9">
              <video key={runClipUrl} src={runClipUrl} controls playsInline style={{ width: '100%', height: '100%', objectFit: 'contain' }} />
            </div>
            <div>
              <a className="btn btn-primary" href={runClipUrl} download style={{ textDecoration: 'none' }}>
                <Download size={14} /> Download Trimmed Clip ({formatSec(startSec)}–{formatSec(endSec)})
              </a>
            </div>
          </div>
        ) : exportJob?.status === 'completed' ? (
          <div className="media-stage-16x9">
            <video key={exportJob.export_id} src={`/api/v1/replay/exports/${exportJob.export_id}/video`} controls playsInline style={{ width: '100%', height: '100%', objectFit: 'contain' }} />
          </div>
        ) : activeSeg ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {timeline?.segments.map((seg) => (
                <button key={seg.segment_id} type="button" className={`btn ${activeSeg.segment_id === seg.segment_id ? 'btn-primary' : ''}`} onClick={() => setActiveSeg(seg)}>
                  {formatIst(seg.start_ts_utc)} ({seg.frame_count}f)
                </button>
              ))}
            </div>
            <div className="media-stage-16x9">
              <video key={activeSeg.segment_id} src={`/api/v1/replay/segments/${activeSeg.segment_id}/video`} controls playsInline style={{ width: '100%', height: '100%', objectFit: 'contain' }} />
            </div>
          </div>
        ) : (
          <div style={{ padding: 16, borderRadius: 12, background: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)', fontSize: 13, color: 'var(--text-secondary)' }}>
            {timeline && timeline.segments.length === 0
              ? 'No recorded video exists for this interval (the period was not recorded or is a public non-recording feed). Any saved tracking observations are shown above.'
              : 'Select a camera time range (IST) or a completed Upload run and click Analyze Interval.'}
          </div>
        )}

        {exportJob && (
          <div className="panel" style={{ padding: 12, background: '#f0fdfa', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
            <div className="mono" style={{ fontSize: 12 }}>
              Export {exportJob.export_id}: <strong>{exportJob.status}</strong> ({Math.round((exportJob.progress || 0) * 100)}%)
              {exportJob.actual_start_ts_utc && ` · Actual: ${formatIst(exportJob.actual_start_ts_utc)} → ${formatIst(exportJob.actual_end_ts_utc)}`}
              {exportJob.error_message && ` · ${exportJob.error_message}`}
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              {(exportJob.status === 'pending' || exportJob.status === 'running') && (
                <button type="button" className="btn" onClick={handleCancelExport}>
                  <Square size={13} /> Cancel
                </button>
              )}
              {exportJob.status === 'completed' && (
                <a className="btn btn-primary" href={`/api/v1/replay/exports/${exportJob.export_id}/video`} download>
                  <Download size={13} /> Download Exported MP4
                </a>
              )}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
