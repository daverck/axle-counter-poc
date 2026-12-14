export type StudioRoute = '/' | '/roi' | '/ground-truth' | '/audit' | '/settings';

export interface DatasetInfo {
  splits: string[];
  class_names: string[];
}

export interface FrameItem {
  name: string;
  labeled: boolean;
  prelabeled: boolean;
  box_count: number;
}

export interface Box {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  class_id: number;
}

export interface RoiNormalized {
  x_min: number;
  x_max: number;
  y_min: number;
  y_max: number;
  line_x: number;
}

export interface RoiMeta {
  width: number;
  height: number;
  total_frames: number;
  initial_frame: number;
  hysteresis_px: number;
  roi: RoiNormalized;
  config_path?: string;
}

export interface AuditRow {
  status: 'MATCH' | 'MISMATCH' | 'CAMERA_ONLY' | 'REF_ONLY' | 'FBG_ONLY' | string;
  timestamp_utc: string;
  camera_axles: number | null;
  reference_axles: number | null;
  fbg_axles?: number | null;
  time_diff_seconds: number | null;
  debug_video_path?: string | null;
  clip_path?: string | null;
}

export interface AuditSummary {
  matched_total: number;
  matches: number;
  mismatches: number;
  camera_only: number;
  reference_only: number;
  fbg_only?: number;
  match_rate_percent: number;
  total_camera_axles: number;
  total_reference_axles: number;
  total_fbg_axles?: number;
  max_abs_dt: number | null;
}

export interface HeartbeatData {
  status?: string;
  disk_usage_percent?: number;
  clock_sync?: { ntp_synced?: boolean | null };
  mqtt?: {
    enabled?: boolean;
    connected?: boolean;
    queued_messages?: number;
    broker?: string;
    technology?: string;
  };
  last_passage?: { axle_count: number; direction: string; timestamp_utc: string } | null;
  clips_processed?: number;
  updated_utc?: string;
}

export interface ToastState {
  id: number;
  message: string;
  color: string;
}

declare global {
  interface Window {
    __STANDALONE_ROI__?: boolean;
    __FIELD_MODE__?: boolean;
  }
}
