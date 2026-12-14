"""Typed data models and YAML configuration loader."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_URI_CRED_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*://[^:/@\s]+:)([^@\s]+)(@)")


def redact_uri_credentials(uri: str) -> str:
    """Mask embedded password in RTSP/HTTP URLs before logging (e.g. rtsp://user:***@host/...)."""
    return _URI_CRED_RE.sub(r"\1***\3", uri)


def _read_env_field_value(key: str, env_file: Path = Path(".env.field")) -> str:
    if not env_file.exists():
        return ""
    for line in env_file.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, _, v = s.partition("=")
        if k.strip() == key:
            return v.strip().strip('"').strip("'")
    return ""


@dataclass
class SourceConfig:
    uri: str = "output/synth/train_01.mp4"
    fps: float = 30.0
    reconnect_delay_seconds: float = 2.0


@dataclass
class RecorderConfig:
    output_dir: str = "output/clips"
    pre_roll_seconds: float = 2.0
    post_roll_seconds: float = 2.0
    motion_threshold: float = 0.015
    pixel_diff_threshold: int = 25
    min_clip_frames: int = 15


@dataclass
class ROIConfig:
    x_min: float = 0.05
    x_max: float = 0.95
    y_min: float = 0.60
    y_max: float = 0.92
    line_x: float = 0.50

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int, int]:
        """Return (x1, y1, x2, y2, line_x_px) in pixel coordinates."""
        x1 = max(0, int(round(self.x_min * width)))
        y1 = max(0, int(round(self.y_min * height)))
        x2 = min(width, int(round(self.x_max * width)))
        y2 = min(height, int(round(self.y_max * height)))
        line_x_px = int(round(self.line_x * width))
        return x1, y1, x2, y2, line_x_px


@dataclass
class ClassicalConfig:
    min_wheel_area: int = 180
    max_wheel_area: int = 8000
    min_circularity: float = 0.25
    min_aspect_ratio: float = 0.45
    max_aspect_ratio: float = 2.2
    bg_diff_threshold: int = 28


@dataclass
class YoloConfig:
    weights: str = "yolov8s-worldv2.pt"
    confidence: float = 0.25
    imgsz: int = 640
    use_roi_crop: bool = False
    tracker: str = "bytetrack.yaml"
    target_classes: list[str] = field(default_factory=list)
    world_classes: list[str] = field(default_factory=lambda: ["train wheel", "wheel"])


@dataclass
class TrackerConfig:
    max_match_distance_px: float = 85.0
    max_missing_frames: int = 6
    min_frames_between_counts: int = 3
    hysteresis_px: int = 16


@dataclass
class CounterConfig:
    backend: str = "classical"
    output_csv: str = "output/camera_passages.csv"
    save_debug_video: bool = True
    debug_video_dir: str = "output/debug"
    classical: ClassicalConfig = field(default_factory=ClassicalConfig)
    yolo: YoloConfig = field(default_factory=YoloConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)


@dataclass
class CompareConfig:
    tolerance_seconds: float = 15.0


@dataclass
class WatchConfig:
    max_disk_usage_percent: float = 85.0
    min_clips_to_keep: int = 10
    heartbeat_file: str = "output/watch_heartbeat.json"
    process_existing_uncounted: bool = True


@dataclass
class MqttConfig:
    enabled: bool = False
    broker_host: str = "localhost"
    broker_port: int = 1883
    client_id: str = "axle-counter-camera-01"
    technology: str = "camera-yolo"
    topic_passages: str = "alstom/poc/axle-counter/camera-yolo/passages"
    topic_health: str = "alstom/poc/axle-counter/camera-yolo/health"
    qos: int = 1
    keepalive_seconds: int = 60
    heartbeat_interval_seconds: float = 60.0
    outbox_db: str = "output/mqtt_outbox.db"
    publish_zero_axle: bool = False
    tls_enabled: bool = False
    tls_ca_certs: str = ""
    tls_insecure: bool = False
    username_env: str = "AXLE_MQTT_USERNAME"
    password_env: str = "AXLE_MQTT_PASSWORD"


@dataclass
class AppConfig:
    source: SourceConfig = field(default_factory=SourceConfig)
    recorder: RecorderConfig = field(default_factory=RecorderConfig)
    roi: ROIConfig = field(default_factory=ROIConfig)
    counter: CounterConfig = field(default_factory=CounterConfig)
    compare: CompareConfig = field(default_factory=CompareConfig)
    watch: WatchConfig = field(default_factory=WatchConfig)
    mqtt: MqttConfig = field(default_factory=MqttConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> AppConfig:
        raw: dict[str, Any] = {}
        p = Path(path)
        if p.exists():
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}

        src = SourceConfig(**raw.get("source", {}))
        env_rtsp = os.environ.get("AXLE_RTSP_URI", "").strip() or _read_env_field_value("AXLE_RTSP_URI")
        if env_rtsp:
            src.uri = env_rtsp
        rec = RecorderConfig(**raw.get("recorder", {}))
        roi = ROIConfig(**raw.get("roi", {}))

        cnt_raw = dict(raw.get("counter", {}))
        classical = ClassicalConfig(**cnt_raw.pop("classical", {}))
        yolo = YoloConfig(**cnt_raw.pop("yolo", {}))
        tracker = TrackerConfig(**cnt_raw.pop("tracker", {}))
        cnt = CounterConfig(**cnt_raw, classical=classical, yolo=yolo, tracker=tracker)

        cmp = CompareConfig(**raw.get("compare", {}))
        watch = WatchConfig(**raw.get("watch", {}))
        mqtt = MqttConfig(**raw.get("mqtt", {}))
        return cls(source=src, recorder=rec, roi=roi, counter=cnt, compare=cmp, watch=watch, mqtt=mqtt)


@dataclass
class Detection:
    """Single wheel detection in full-frame pixel coordinates."""

    cx: float
    cy: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float = 1.0
    track_id: int | None = None


@dataclass
class PassageEvent:
    """Result of counting axles in a recorded train clip or trackside sensor."""

    passage_id: str
    timestamp_utc: str
    axle_count: int
    direction: str  # "L->R", "R->L", or "UNKNOWN"
    clip_path: str
    debug_video_path: str = ""
    backend: str = "classical"
    duration_seconds: float = 0.0
    notes: str = ""
    technology: str = "camera-yolo"
    sensor_id: str = ""


@dataclass
class CrossCheckRow:
    """Matched or unmatched comparison between camera and Bragg fiber (FBG)."""

    status: str  # "MATCH", "MISMATCH", "CAMERA_ONLY", "FBG_ONLY"
    timestamp_utc: str
    camera_axles: int | None
    fbg_axles: int | None
    time_diff_seconds: float | None
    clip_path: str = ""
    debug_video_path: str = ""
