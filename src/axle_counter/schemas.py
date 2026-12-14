"""Pydantic v2 event contracts and JSON Schema / AsyncAPI 3.0 exporter for multi-sensor MQTT telemetry."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

Technology = Literal["camera-yolo", "camera-classical", "magnetic-els95", "fbg"]
Direction = Literal["L->R", "R->L", "UNKNOWN"]
HealthStatus = Literal["running", "stopped", "error", "offline"]


class MqttPassagePayload(BaseModel):
    """Validated multi-sensor train passage event published over MQTT (QoS 1)."""

    model_config = ConfigDict(extra="ignore")

    schema_version: str = Field(default="1.0", description="Event payload schema version.")
    sensor_id: str = Field(min_length=1, description="Unique physical sensor / edge box identifier.")
    client_id: str = Field(min_length=1, description="MQTT client identifier (matches sensor_id).")
    technology: Technology = Field(
        default="camera-yolo",
        description="Axle counting sensing technology (camera-yolo, camera-classical, magnetic-els95, or fbg).",
    )
    passage_id: str = Field(min_length=1, description="Unique passage identifier (e.g. clip stem or sequence ID).")
    timestamp_utc: datetime = Field(description="ISO-8601 UTC timestamp of train arrival/passage.")
    axle_count: int = Field(ge=0, description="Total counted axles for this train passage.")
    direction: Direction = Field(default="UNKNOWN", description="Observed travel direction across the counting line.")
    backend: str = Field(default="yolo", description="Counting backend/driver name (e.g. yolo, classical, els95).")
    duration_seconds: float = Field(default=0.0, ge=0.0, description="Passage duration in seconds.")
    ntp_synced: bool | None = Field(default=None, description="Whether edge OS clock was NTP-synchronized.")
    clip_name: str = Field(default="", description="Local audit video filename (if camera-based).")


class MqttHealthPayload(BaseModel):
    """Validated edge sensor health / Last Will & Testament (LWT) payload published over MQTT."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = Field(default="1.0", description="Health payload schema version.")
    sensor_id: str = Field(min_length=1, description="Unique physical sensor / edge box identifier.")
    client_id: str = Field(min_length=1, description="MQTT client identifier.")
    technology: Technology = Field(default="camera-yolo", description="Axle counting sensing technology.")
    status: HealthStatus = Field(description="Current daemon state (running, stopped, error, or LWT offline).")
    started_utc: str | None = Field(default=None, description="ISO-8601 UTC timestamp when daemon started.")
    updated_utc: str | None = Field(default=None, description="ISO-8601 UTC timestamp of this heartbeat.")
    clips_processed: int | None = Field(default=None, ge=0, description="Number of passages processed since startup.")
    total_axles: int | None = Field(default=None, ge=0, description="Cumulative axles counted since startup.")
    pruned_files: int | None = Field(default=None, ge=0, description="Old files pruned by the disk-space guard.")
    disk_usage_percent: float | None = Field(default=None, ge=0.0, le=100.0, description="Storage usage percentage.")
    clock_sync: dict[str, Any] | None = Field(default=None, description="OS NTP synchronization metadata.")
    mqtt: dict[str, Any] | None = Field(default=None, description="MQTT connection & SQLite outbox queue status.")
    last_passage: dict[str, Any] | None = Field(default=None, description="Summary of most recent passage.")


def build_asyncapi_spec() -> dict[str, Any]:
    """Build an AsyncAPI 3.0.0 specification embedding the Pydantic JSON Schemas for MQTT topics."""
    passage_schema = MqttPassagePayload.model_json_schema()
    health_schema = MqttHealthPayload.model_json_schema()
    return {
        "asyncapi": "3.0.0",
        "info": {
            "title": "Alstom POC Axle Counter MQTT API",
            "version": "1.0.0",
            "description": (
                "Technology-agnostic MQTT event contract for cross-checking train axle counts across "
                "camera-yolo, magnetic-els95, and Fiber Bragg Grating (FBG) sensors."
            ),
        },
        "servers": {
            "alstomBroker": {
                "host": "{brokerHost}:{brokerPort}",
                "protocol": "mqtt",
                "description": "MQTT broker (plain TCP or TLS/MQTTS).",
                "variables": {
                    "brokerHost": {"default": "localhost"},
                    "brokerPort": {"default": "1883"},
                },
            }
        },
        "channels": {
            "passages": {
                "address": "alstom/poc/axle-counter/{technology}/passages",
                "parameters": {
                    "technology": {
                        "description": "Sensing technology namespace.",
                        "enum": ["camera-yolo", "camera-classical", "magnetic-els95", "fbg"],
                    }
                },
                "messages": {
                    "passageEvent": {"$ref": "#/components/messages/PassageEvent"},
                },
            },
            "health": {
                "address": "alstom/poc/axle-counter/{technology}/health",
                "parameters": {
                    "technology": {
                        "description": "Sensing technology namespace.",
                        "enum": ["camera-yolo", "camera-classical", "magnetic-els95", "fbg"],
                    }
                },
                "messages": {
                    "healthEvent": {"$ref": "#/components/messages/HealthEvent"},
                },
            },
        },
        "operations": {
            "publishPassage": {
                "action": "send",
                "channel": {"$ref": "#/channels/passages"},
                "summary": "Publish a counted train passage (QoS 1, backed by local SQLite store-and-forward outbox).",
            },
            "publishHealth": {
                "action": "send",
                "channel": {"$ref": "#/channels/health"},
                "summary": "Publish retained sensor health heartbeat or Last Will & Testament ('offline').",
            },
        },
        "components": {
            "messages": {
                "PassageEvent": {
                    "name": "PassageEvent",
                    "title": "Train Passage Axle Count",
                    "contentType": "application/json",
                    "payload": {"$ref": "#/components/schemas/MqttPassagePayload"},
                },
                "HealthEvent": {
                    "name": "HealthEvent",
                    "title": "Edge Sensor Health / LWT",
                    "contentType": "application/json",
                    "payload": {"$ref": "#/components/schemas/MqttHealthPayload"},
                },
            },
            "schemas": {
                "MqttPassagePayload": passage_schema,
                "MqttHealthPayload": health_schema,
            },
        },
    }


def export_schemas(out_dir: str | Path = "schemas") -> list[Path]:
    """Export JSON Schemas and AsyncAPI 3.0 YAML into out_dir."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    p_passage = root / "passage_event.schema.json"
    p_health = root / "health_event.schema.json"
    p_asyncapi = root / "asyncapi.yaml"

    p_passage.write_text(json.dumps(MqttPassagePayload.model_json_schema(), indent=2) + "\n", encoding="utf-8")
    p_health.write_text(json.dumps(MqttHealthPayload.model_json_schema(), indent=2) + "\n", encoding="utf-8")
    p_asyncapi.write_text(yaml.safe_dump(build_asyncapi_spec(), sort_keys=False), encoding="utf-8")
    return [p_passage, p_health, p_asyncapi]


# --- FastAPI / OpenAPI HTTP Request & Response Models ---


class BoxModel(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int = Field(default=0, ge=0)


class SaveLabelsRequest(BaseModel):
    dataset: str = Field(min_length=1)
    split: str = Field(min_length=1)
    name: str = Field(min_length=1)
    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)
    boxes: list[BoxModel] = Field(default_factory=list)


class SkipRequest(BaseModel):
    dataset: str = Field(min_length=1)
    split: str = Field(min_length=1)
    name: str = Field(default="")


class SplitRequest(BaseModel):
    dataset: str = Field(min_length=1)
    split_mode: Literal["random", "block", "group"] | None = None


class TrainRequest(BaseModel):
    dataset: str = Field(min_length=1)
    epochs: int = Field(default=35, ge=1, le=300)
    batch: int = Field(default=16, ge=1, le=128)
    imgsz: int = Field(default=640, ge=128, le=1280)
    base_model: str = Field(default="yolo11n.pt", min_length=1)
    out_weights: str = Field(default="models/eu_wheel_v3.pt", min_length=1)
    device: str = Field(default="auto")


class SaveRoiRequest(BaseModel):
    x_min: float = Field(ge=0.0, le=1.0)
    x_max: float = Field(ge=0.0, le=1.0)
    y_min: float = Field(ge=0.0, le=1.0)
    y_max: float = Field(ge=0.0, le=1.0)
    line_x: float = Field(ge=0.0, le=1.0)


class SaveGroundTruthRequest(BaseModel):
    path: str = Field(min_length=1)
    name: str = Field(default="")
    expected_axles: int = Field(ge=0)
    expected_direction: Direction = Field(default="L->R")
    roi: SaveRoiRequest | None = None
    enabled: bool = True


class CameraConfigRequest(BaseModel):
    uri: str = Field(min_length=1, description="RTSP URL (without or with credentials), webcam index, or clip path.")
    username: str = Field(default="", description="Optional RTSP username (merged into URI & stored in .env.field).")
    password: str = Field(default="", description="Optional RTSP password (stored only in gitignored .env.field).")
    fps: float = Field(default=30.0, gt=0.0, le=240.0)
    reconnect_delay_seconds: float = Field(default=2.0, ge=0.5, le=60.0)


class MqttSettingsRequest(BaseModel):
    enabled: bool = False
    broker_host: str = Field(default="localhost", min_length=1)
    broker_port: int = Field(default=1883, ge=1, le=65535)
    client_id: str = Field(default="axle-counter-camera-01", min_length=1)
    technology: Technology = "camera-yolo"
    topic_passages: str = Field(default="alstom/poc/axle-counter/camera-yolo/passages", min_length=1)
    topic_health: str = Field(default="alstom/poc/axle-counter/camera-yolo/health", min_length=1)
    publish_zero_axle: bool = False
    tls_enabled: bool = False
    tls_ca_certs: str = ""
    username: str = ""
    password: str = ""


class EvalRunRequest(BaseModel):
    manifest: str = Field(default="ground_truth_clips.yaml", min_length=1)
    backend: Literal["yolo", "classical"] = "yolo"
    weights: str = Field(default="models/eu_wheel_v2.pt", min_length=1)
    tracker: str = Field(default="bytetrack.yaml")
    conf: float = Field(default=0.3, gt=0.0, le=1.0)


class HealthApiResponse(BaseModel):
    exists: bool
    heartbeat: dict[str, Any] | None = None

