import { X } from 'lucide-react';
import type { TrackPassport } from '../types';

export function MotionPassportModal({
  passport,
  onClose,
}: {
  passport: TrackPassport | null;
  onClose: () => void;
}) {
  if (!passport) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Motion Passport for Track ${passport.track_id}`}
      style={{
        position: 'fixed',
        inset: 0,
        background: 'rgba(20, 34, 53, 0.56)',
        backdropFilter: 'blur(6px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: 20,
        zIndex: 50,
      }}
      onClick={onClose}
    >
      <div
        className="panel"
        style={{ maxWidth: 760, width: '100%', maxHeight: '85vh', overflowY: 'auto' }}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="panel-header">
          <div>
            <div style={{ fontSize: 16, fontWeight: 700 }}>
              Motion Passport · Track #{passport.track_id}
              {passport.public_id != null && (
                <span className="badge badge-teal" style={{ marginLeft: 8 }}>
                  Public ID {passport.public_id}
                </span>
              )}
            </div>
            <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 2 }}>
              {passport.privacy_notice}
            </div>
          </div>
          <button className="btn" onClick={onClose} aria-label="Close passport" type="button">
            <X size={16} />
          </button>
        </div>

        <div style={{ padding: 16, display: 'grid', gap: 14 }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(130px, 1fr))', gap: 10 }}>
            <div className="panel" style={{ padding: 10 }}>
              <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Class</div>
              <div className="mono" style={{ fontSize: 15, fontWeight: 600 }}>{passport.class_name}</div>
            </div>
            <div className="panel" style={{ padding: 10 }}>
              <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Frame Span</div>
              <div className="mono" style={{ fontSize: 15, fontWeight: 600 }}>
                {passport.first_frame} → {passport.last_frame} ({passport.duration_frames}f)
              </div>
            </div>
            <div className="panel" style={{ padding: 10 }}>
              <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Mean Health (Heuristic)</div>
              <div className="mono" style={{ fontSize: 15, fontWeight: 600, color: 'var(--accent-teal)' }}>
                {passport.mean_health_score.toFixed(3)}
              </div>
            </div>
            <div className="panel" style={{ padding: 10 }}>
              <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Occlusions / Recoveries</div>
              <div className="mono" style={{ fontSize: 15, fontWeight: 600 }}>
                {passport.occlusion_events} / {passport.recovery_events}
              </div>
            </div>
          </div>

          <div>
            <div style={{ fontSize: 13, fontWeight: 600, marginBottom: 6 }}>Provenance & Decision Timeline</div>
            <div style={{ maxHeight: 240, overflowY: 'auto', border: '1px solid var(--border-subtle)', borderRadius: 8 }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
                <thead>
                  <tr style={{ background: 'var(--bg-elevated)', textAlign: 'left', color: 'var(--text-secondary)' }}>
                    <th style={{ padding: '6px 10px' }}>Frame</th>
                    <th style={{ padding: '6px 10px' }}>Event</th>
                    <th style={{ padding: '6px 10px' }}>Reason</th>
                    <th style={{ padding: '6px 10px' }}>Cost</th>
                    <th style={{ padding: '6px 10px' }}>Provenance</th>
                  </tr>
                </thead>
                <tbody>
                  {passport.events.map((ev, i) => (
                    <tr key={i} style={{ borderTop: '1px solid var(--border-subtle)' }}>
                      <td className="mono" style={{ padding: '5px 10px' }}>{ev.frame_idx}</td>
                      <td className="mono" style={{ padding: '5px 10px', color: 'var(--accent-teal)' }}>{ev.event_type}</td>
                      <td style={{ padding: '5px 10px', color: 'var(--text-secondary)' }}>{ev.reason}</td>
                      <td className="mono" style={{ padding: '5px 10px' }}>{ev.cost != null ? ev.cost.toFixed(3) : '—'}</td>
                      <td className="mono" style={{ padding: '5px 10px' }}>{ev.provenance}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
