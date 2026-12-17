import { useState } from 'react';
import type { SpatialHeatmaps } from '../types';

type MapKey =
  | 'moving_density_rate_per_sec'
  | 'uncertainty_estimate'
  | 'occlusion_rate_per_sec'
  | 'extra_inference_rate_per_sec';

const MAP_LABELS: Record<MapKey, { label: string; unit: string; color: string }> = {
  moving_density_rate_per_sec: { label: 'Moving Density', unit: 'obs/sec', color: '15, 118, 110' },
  uncertainty_estimate: { label: 'Uncertainty Est.', unit: '1 - health', color: '20, 34, 53' },
  occlusion_rate_per_sec: { label: 'Occlusion Rate', unit: 'events/sec', color: '20, 34, 53' },
  extra_inference_rate_per_sec: { label: 'Extra Adaptive Inference', unit: 'passes/sec', color: '15, 118, 110' },
};

export function SpatialHeatmapPanel({ heatmaps }: { heatmaps: SpatialHeatmaps | null }) {
  const [activeKey, setActiveKey] = useState<MapKey>('moving_density_rate_per_sec');

  if (!heatmaps) {
    return <div style={{ padding: 20, color: 'var(--text-muted)', fontSize: 13 }}>Heatmap telemetry unavailable.</div>;
  }

  const grid = heatmaps[activeKey];
  const flatMax = Math.max(0.001, ...grid.flat());
  const meta = MAP_LABELS[activeKey];

  return (
    <div style={{ padding: 14 }}>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginBottom: 12, alignItems: 'center', justifyContent: 'space-between' }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {(Object.keys(MAP_LABELS) as MapKey[]).map((k) => (
            <button
              key={k}
              className={`btn ${activeKey === k ? 'btn-primary' : ''}`}
              onClick={() => setActiveKey(k)}
              type="button"
            >
              {MAP_LABELS[k].label}
            </button>
          ))}
        </div>
        <div className="mono" style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
          Exposure: {heatmaps.exposure_sec}s ({heatmaps.total_frames}f) · Unit: {meta.unit} · Max: {flatMax.toFixed(3)}
        </div>
      </div>

      <div
        style={{
          display: 'grid',
          gridTemplateColumns: `repeat(${heatmaps.grid_cols}, 1fr)`,
          gap: 2,
          background: 'var(--bg-ivory)',
          padding: 8,
          borderRadius: 8,
          border: '1px solid var(--border-subtle)',
          aspectRatio: '16 / 9',
        }}
        role="img"
        aria-label={`${meta.label} spatial heatmap`}
      >
        {grid.map((row, ri) =>
          row.map((val, ci) => {
            const norm = Math.min(1, val / flatMax);
            const alpha = val <= 0 ? 0.04 : 0.12 + 0.85 * norm;
            return (
              <div
                key={`${ri}-${ci}`}
                title={`Cell (${ci},${ri}): ${val.toFixed(3)} ${meta.unit}`}
                style={{
                  backgroundColor: `rgba(${meta.color}, ${alpha.toFixed(2)})`,
                  borderRadius: 2,
                }}
              />
            );
          }),
        )}
      </div>
      <div style={{ marginTop: 8, fontSize: 11, color: 'var(--text-muted)' }}>
        {heatmaps.note}
      </div>
    </div>
  );
}
