"""On-site pre-flight diagnostics (`axle-counter doctor`) for field POC deployment."""

from __future__ import annotations

import json
import os
import shutil
import socket
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

from axle_counter.models import AppConfig, redact_uri_credentials
from axle_counter.recorder import get_clock_sync_status


@dataclass
class CheckResult:
    name: str
    status: str  # "PASS" | "WARN" | "FAIL" | "SKIP"
    detail: str


def _check_roi(config: AppConfig) -> CheckResult:
    r = config.roi
    valid = (
        0.0 <= r.x_min < r.x_max <= 1.0
        and 0.0 <= r.y_min < r.y_max <= 1.0
        and r.x_min <= r.line_x <= r.x_max
    )
    if valid:
        return CheckResult(
            "ROI & Counting Line",
            "PASS",
            f"x=[{r.x_min:.3f}, {r.x_max:.3f}], y=[{r.y_min:.3f}, {r.y_max:.3f}], line_x={r.line_x:.3f} (±{config.counter.tracker.hysteresis_px}px)",
        )
    return CheckResult(
        "ROI & Counting Line",
        "FAIL",
        f"Invalid ROI bounds: x=[{r.x_min}, {r.x_max}], y=[{r.y_min}, {r.y_max}], line_x={r.line_x}",
    )


def _check_source(uri: str, *, skip_source: bool) -> CheckResult:
    if skip_source:
        return CheckResult("Video / RTSP Source", "SKIP", "Skipped via --skip-source")
    safe_uri = redact_uri_credentials(uri)
    src: int | str = int(uri) if uri.isdigit() else uri
    cap = cv2.VideoCapture(src)
    try:
        if not cap.isOpened():
            return CheckResult("Video / RTSP Source", "FAIL", f"Cannot open source: {safe_uri}")
        ok, frame = cap.read()
        if not ok or frame is None:
            return CheckResult("Video / RTSP Source", "FAIL", f"Opened source but failed to read a frame: {safe_uri}")
        h, w = frame.shape[:2]
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        fps_str = f"{fps:.1f} FPS" if fps > 0 else "unknown FPS"
        return CheckResult("Video / RTSP Source", "PASS", f"Opened {safe_uri} ({w}x{h}, {fps_str})")
    finally:
        cap.release()


def _check_detector(config: AppConfig, backend: str, weights_override: str | None) -> CheckResult:
    if backend == "classical":
        return CheckResult("Detector / Weights", "PASS", "classical OpenCV backend (no weights file required)")
    if backend != "yolo":
        return CheckResult("Detector / Weights", "FAIL", f"Unsupported backend: {backend}")
    weights = weights_override or config.counter.yolo.weights
    wpath = Path(weights)
    if not wpath.exists():
        return CheckResult("Detector / Weights", "FAIL", f"YOLO weights not found: {weights}")
    try:
        import ultralytics  # noqa: F401
    except ImportError as exc:
        return CheckResult("Detector / Weights", "FAIL", f"ultralytics import failed: {exc}")
    kind = "directory (NCNN/export)" if wpath.is_dir() else f"{wpath.stat().st_size / (1024 * 1024):.1f} MB"
    return CheckResult(
        "Detector / Weights",
        "PASS",
        f"yolo ready: {weights} ({kind}, tracker={config.counter.yolo.tracker}, conf={config.counter.yolo.confidence})",
    )


def _check_ntp(clock_fn: Callable[[], dict] = get_clock_sync_status) -> CheckResult:
    info = clock_fn()
    synced = info.get("ntp_synced")
    source = info.get("source", "unknown")
    detail = info.get("detail", "")
    if synced is True:
        return CheckResult("NTP Clock Sync", "PASS", f"Synchronized ({source}: {detail})")
    if synced is False:
        return CheckResult(
            "NTP Clock Sync",
            "FAIL",
            f"Clock NOT NTP-synced ({source}: {detail}) — timestamps may drift vs. FBG",
        )
    return CheckResult("NTP Clock Sync", "WARN", f"Unable to verify NTP sync ({source}: {detail})")


def _check_disk(
    config: AppConfig,
    disk_usage_fn: Callable[[Path], tuple[int, int, int]] = shutil.disk_usage,
) -> CheckResult:
    out_dir = Path(config.recorder.output_dir)
    probe = out_dir if out_dir.exists() else Path(".")
    total, used, free = disk_usage_fn(probe)
    if total <= 0:
        return CheckResult("Disk Space", "WARN", f"Unable to determine disk usage for {probe}")
    pct = 100.0 * used / float(total)
    free_gb = free / float(1024**3)
    limit = float(config.watch.max_disk_usage_percent)
    msg = f"{pct:.1f}% used ({free_gb:.1f} GB free; guard threshold {limit:.0f}%)"
    if pct > limit:
        return CheckResult("Disk Space", "FAIL", msg)
    if pct >= max(0.0, limit - 10.0):
        return CheckResult("Disk Space", "WARN", msg)
    return CheckResult("Disk Space", "PASS", msg)


def _check_mqtt(config: AppConfig, timeout_seconds: float = 3.0) -> CheckResult:
    m = config.mqtt
    if not m.enabled:
        return CheckResult("MQTT Broker", "SKIP", "Disabled in config.yaml (mqtt.enabled: false)")
    if m.tls_enabled and m.tls_ca_certs and not Path(m.tls_ca_certs).exists():
        return CheckResult("MQTT Broker", "FAIL", f"TLS CA cert file not found: {m.tls_ca_certs}")
    try:
        with socket.create_connection((m.broker_host, int(m.broker_port)), timeout=timeout_seconds):
            pass
    except OSError as exc:
        return CheckResult(
            "MQTT Broker",
            "FAIL",
            f"Cannot reach {m.broker_host}:{m.broker_port} ({exc}) — offline SQLite outbox will buffer until reachable",
        )
    auth_note = "env auth set" if (m.username_env and os.environ.get(m.username_env)) else "anonymous"
    tls_note = "TLS" if m.tls_enabled else "plain TCP"
    return CheckResult(
        "MQTT Broker",
        "PASS",
        f"Reachable at {m.broker_host}:{m.broker_port} ({tls_note}, {auth_note}, topic={m.topic_passages})",
    )


def run_doctor(
    config: AppConfig,
    *,
    source_uri: str | None = None,
    backend: str | None = None,
    weights: str | None = None,
    skip_source: bool = False,
    timeout_seconds: float = 3.0,
    clock_fn: Callable[[], dict] = get_clock_sync_status,
    disk_usage_fn: Callable[[Path], tuple[int, int, int]] = shutil.disk_usage,
) -> list[CheckResult]:
    """Run all field pre-flight checks and return structured CheckResult items."""
    chosen_backend = backend or config.counter.backend
    chosen_uri = source_uri or config.source.uri
    return [
        _check_roi(config),
        _check_source(chosen_uri, skip_source=skip_source),
        _check_detector(config, chosen_backend, weights),
        _check_ntp(clock_fn=clock_fn),
        _check_disk(config, disk_usage_fn=disk_usage_fn),
        _check_mqtt(config, timeout_seconds=timeout_seconds),
    ]


def format_doctor_report(results: list[CheckResult]) -> str:
    """Format doctor results into a concise terminal report."""
    lines = ["=== Axle Counter Pre-Flight Doctor ==="]
    for r in results:
        lines.append(f"[{r.status:<4}] {r.name:<20} {r.detail}")
    fails = sum(1 for r in results if r.status == "FAIL")
    warns = sum(1 for r in results if r.status == "WARN")
    if fails:
        verdict = f"NOT READY ({fails} failed, {warns} warning(s))"
    elif warns:
        verdict = f"READY WITH WARNINGS ({warns} warning(s))"
    else:
        verdict = "READY FOR FIELD DEPLOYMENT"
    lines.append(f"\nOverall: {verdict}")
    return "\n".join(lines)


def doctor_to_json(results: list[CheckResult]) -> str:
    return json.dumps(
        {
            "ok": all(r.status != "FAIL" for r in results),
            "checks": [asdict(r) for r in results],
        },
        indent=2,
    )
