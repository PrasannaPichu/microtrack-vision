import { useEffect, useRef } from 'react';
import * as echarts from 'echarts';
import type { FrameMetric } from '../types';

interface Props {
  metrics: FrameMetric[];
  onSelectFrame: (frameIdx: number) => void;
}

export function TelemetryCharts({ metrics, onSelectFrame }: Props) {
  const latRef = useRef<HTMLDivElement>(null);
  const cntRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!latRef.current || !cntRef.current || metrics.length === 0) return;

    const latChart = echarts.init(latRef.current);
    const cntChart = echarts.init(cntRef.current);

    const frames = metrics.map((m) => m.frame_idx);

    latChart.setOption({
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis' },
      legend: { data: ['Detector (ms)', 'Tracker (ms)', '100ms Budget'], textStyle: { color: '#142235', fontSize: 11 } },
      grid: { left: 46, right: 16, top: 32, bottom: 26 },
      xAxis: { type: 'category', data: frames, axisLabel: { color: 'rgba(20, 34, 53, 0.65)', fontSize: 10 } },
      yAxis: { type: 'value', axisLabel: { color: 'rgba(20, 34, 53, 0.65)', fontSize: 10 }, splitLine: { lineStyle: { color: 'rgba(20, 34, 53, 0.12)' } } },
      series: [
        { name: 'Detector (ms)', type: 'line', smooth: false, showSymbol: false, data: metrics.map((m) => Number(m.det_latency_ms.toFixed(1))), lineStyle: { color: '#0F766E', width: 2.0 } },
        { name: 'Tracker (ms)', type: 'line', smooth: false, showSymbol: false, data: metrics.map((m) => Number(m.tracker_latency_ms.toFixed(1))), lineStyle: { color: '#142235', width: 1.6 } },
        { name: '100ms Budget', type: 'line', showSymbol: false, data: frames.map(() => 100), lineStyle: { color: 'rgba(20, 34, 53, 0.45)', type: 'dashed', width: 1.4 } },
      ],
    });

    cntChart.setOption({
      backgroundColor: 'transparent',
      tooltip: { trigger: 'axis' },
      legend: { data: ['Detections', 'Tiny (<40x40)', 'Public Moving'], textStyle: { color: '#142235', fontSize: 11 } },
      grid: { left: 40, right: 16, top: 32, bottom: 26 },
      xAxis: { type: 'category', data: frames, axisLabel: { color: 'rgba(20, 34, 53, 0.65)', fontSize: 10 } },
      yAxis: { type: 'value', axisLabel: { color: 'rgba(20, 34, 53, 0.65)', fontSize: 10 }, splitLine: { lineStyle: { color: 'rgba(20, 34, 53, 0.12)' } } },
      series: [
        { name: 'Detections', type: 'line', showSymbol: false, data: metrics.map((m) => m.det_count), lineStyle: { color: 'rgba(20, 34, 53, 0.48)', width: 1.5 } },
        { name: 'Tiny (<40x40)', type: 'line', showSymbol: false, data: metrics.map((m) => m.tiny_det_count), lineStyle: { color: '#142235', type: 'dashed', width: 1.6 } },
        { name: 'Public Moving', type: 'line', showSymbol: false, data: metrics.map((m) => m.public_moving_tracks), lineStyle: { color: '#0F766E', width: 2.2 } },
      ],
    });

    latChart.on('click', (p) => {
      if (typeof p.dataIndex === 'number') onSelectFrame(metrics[p.dataIndex].frame_idx);
    });
    cntChart.on('click', (p) => {
      if (typeof p.dataIndex === 'number') onSelectFrame(metrics[p.dataIndex].frame_idx);
    });

    const onResize = () => {
      latChart.resize();
      cntChart.resize();
    };
    window.addEventListener('resize', onResize);
    return () => {
      window.removeEventListener('resize', onResize);
      latChart.dispose();
      cntChart.dispose();
    };
  }, [metrics, onSelectFrame]);

  if (metrics.length === 0) {
    return <div style={{ padding: 24, color: 'var(--text-muted)', fontSize: 13 }}>No frame telemetry available for this run yet.</div>;
  }

  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: 14, padding: 14 }}>
      <div>
        <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 6 }}>Stage Latency vs 100 ms (10 FPS) Budget</div>
        <div ref={latRef} style={{ height: 220, width: '100%' }} />
      </div>
      <div>
        <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 6 }}>Detections, Tiny Bin (&lt;40×40 px), & Public Moving Tracks</div>
        <div ref={cntRef} style={{ height: 220, width: '100%' }} />
      </div>
    </div>
  );
}
