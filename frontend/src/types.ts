export interface PresetVideo {
  id: string;
  filename: string;
  path: string;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_sec: number;
}

export interface RunRecord {
  run_id: string;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  source_filename: string;
  source_sha256: string;
  config_sha256: string;
  weights_sha256: string;
  device: string;
  hardware_info: Record<string, unknown>;
  total_frames: number;
  processed_frames: number;
  achieved_fps: number;
  wall_time_sec: number;
  error_message?: string | null;
  created_at: string;
  completed_at?: string | null;
  config: Record<string, unknown>;
}

export interface FrameMetric {
  frame_idx: number;
  timestamp_sec: number;
  det_count: number;
  tiny_det_count: number;
  active_tracks: number;
  public_moving_tracks: number;
  stationary_suppressed: number;
  occluded_tracks: number;
  det_latency_ms: number;
  tracker_latency_ms: number;
  total_latency_ms: number;
  scene_dx: number;
  scene_dy: number;
  scene_reliable: boolean;
}

export interface TrackSummary {
  track_id: number;
  public_id: number | null;
  class_name: string;
  identity_state: string;
  motion_state: string;
  is_public: boolean;
  first_frame: number;
  last_frame: number;
  observed_or_predicted_frames: number;
  mean_health: number;
  max_missed_frames: number;
}

export interface TrackPassport {
  track_id: number;
  public_id: number | null;
  class_name: string;
  is_public_moving: boolean;
  first_frame: number;
  last_frame: number;
  duration_frames: number;
  mean_health_score: number;
  occlusion_events: number;
  recovery_events: number;
  privacy_notice: string;
  trajectory: Array<{
    frame_idx: number;
    timestamp_sec: number;
    cx: number;
    cy: number;
    w: number;
    h: number;
    motion_state: string;
    identity_state: string;
    health_score: number;
    provenance: string;
  }>;
  events: Array<{
    frame_idx: number;
    timestamp_sec: number;
    event_type: string;
    reason: string;
    cost: number | null;
    confidence: number | null;
    provenance: string;
  }>;
}

export interface FrameInspectorData {
  frame_idx: number;
  detections: Array<{
    det_idx: number;
    class_name: string;
    confidence: number;
    x1: number;
    y1: number;
    x2: number;
    y2: number;
    is_tiny: boolean;
    source_pass: string;
  }>;
  tracks: Array<{
    track_id: number;
    public_id: number | null;
    class_name: string;
    identity_state: string;
    motion_state: string;
    is_public: boolean;
    health_score: number;
    missed_frames: number;
    provenance: string;
  }>;
  events: Array<{
    track_id: number;
    public_id: number | null;
    event_type: string;
    reason: string;
    cost: number | null;
    provenance: string;
  }>;
  inference_regions: Array<{
    region_id: string;
    x1: number;
    y1: number;
    x2: number;
    y2: number;
    reason: string;
    latency_ms: number;
    det_count: number;
  }>;
}

export interface SpatialHeatmaps {
  grid_cols: number;
  grid_rows: number;
  exposure_sec: number;
  total_frames: number;
  note: string;
  moving_density_rate_per_sec: number[][];
  uncertainty_estimate: number[][];
  occlusion_rate_per_sec: number[][];
  extra_inference_rate_per_sec: number[][];
}
