"""Unattended field daemon: ring-buffer record + background count + CSV + disk guard."""

from __future__ import annotations

import csv
import json
import queue
import shutil
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from axle_counter.counter import (
    ClassicalWheelDetector,
    WheelDetector,
    YoloWheelDetector,
    count_clip,
    write_passages_csv,
)
from axle_counter.models import AppConfig, PassageEvent, redact_uri_credentials
from axle_counter.mqtt_client import MqttPublisher
from axle_counter.recorder import RingBufferRecorder, get_clock_sync_status


def _disk_usage_percent(path: Path, disk_usage_fn: Callable[[Path], tuple[int, int, int]]) -> float:
    total, used, _ = disk_usage_fn(path)
    if total <= 0:
        return 0.0
    return round(100.0 * used / float(total), 2)


def enforce_disk_guard(
    clips_dir: str | Path,
    debug_dir: str | Path | None = None,
    max_usage_percent: float = 85.0,
    min_keep: int = 10,
    disk_usage_fn: Callable[[Path], tuple[int, int, int]] = shutil.disk_usage,
) -> list[Path]:
    """Prune oldest clips (+ sidecars & debug videos) while disk usage exceeds threshold."""
    cdir = Path(clips_dir)
    if not cdir.exists():
        return []
    ddir = Path(debug_dir) if debug_dir is not None else None

    pruned: list[Path] = []
    clips = sorted(cdir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)

    while len(clips) > max(0, min_keep):
        usage_pct = _disk_usage_percent(cdir, disk_usage_fn)
        if usage_pct <= max_usage_percent:
            break
        oldest = clips.pop(0)
        oldest.unlink(missing_ok=True)
        oldest.with_suffix(".json").unlink(missing_ok=True)
        pruned.append(oldest)
        if ddir is not None:
            dbg = ddir / f"debug_{oldest.stem}.mp4"
            if dbg.exists():
                dbg.unlink(missing_ok=True)
                pruned.append(dbg)
    return pruned


def find_uncounted_clips(clips_dir: str | Path, csv_path: str | Path) -> list[Path]:
    """Return .mp4 clips in clips_dir whose stem is not yet recorded in camera_passages.csv."""
    cdir = Path(clips_dir)
    if not cdir.exists():
        return []
    counted_ids: set[str] = set()
    csv_p = Path(csv_path)
    if csv_p.exists():
        with csv_p.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                pid = row.get("passage_id", "").strip()
                if pid:
                    counted_ids.add(pid)
    return [
        p
        for p in sorted(cdir.glob("*.mp4"), key=lambda x: x.stat().st_mtime)
        if p.stem not in counted_ids
    ]


def _read_sidecar_ntp_synced(clip_path: Path) -> bool | None:
    sidecar = clip_path.with_suffix(".json")
    if sidecar.exists():
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            cs = meta.get("clock_sync")
            if isinstance(cs, dict) and "ntp_synced" in cs:
                return cs["ntp_synced"]
        except (json.JSONDecodeError, OSError):
            pass
    return get_clock_sync_status().get("ntp_synced")


def _write_heartbeat(
    heartbeat_path: Path,
    *,
    started_utc: str,
    clips_processed: int,
    total_axles: int,
    pruned_files: int,
    disk_usage_pct: float,
    last_event: PassageEvent | None,
    mqtt_status: dict[str, Any] | None = None,
    status: str = "running",
) -> dict[str, Any]:
    heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "status": status,
        "started_utc": started_utc,
        "updated_utc": datetime.now(UTC).isoformat(),
        "clips_processed": clips_processed,
        "total_axles": total_axles,
        "pruned_files": pruned_files,
        "disk_usage_percent": disk_usage_pct,
        "clock_sync": get_clock_sync_status(),
        "mqtt": mqtt_status if mqtt_status is not None else {"enabled": False},
        "last_passage": (
            {
                "passage_id": last_event.passage_id,
                "timestamp_utc": last_event.timestamp_utc,
                "axle_count": last_event.axle_count,
                "direction": last_event.direction,
                "clip_path": last_event.clip_path,
            }
            if last_event is not None
            else None
        ),
    }
    heartbeat_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_watch(
    config: AppConfig,
    source_uri: str | None = None,
    backend: str | None = None,
    max_clips: int | None = None,
    save_debug_video: bool | None = None,
    detector: WheelDetector | None = None,
    mqtt_publisher: MqttPublisher | None = None,
) -> list[PassageEvent]:
    """Run continuous motion-triggered recording with background axle counting, disk guard & optional MQTT."""
    chosen_backend = backend or config.counter.backend
    clips_dir = Path(config.recorder.output_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = Path(config.counter.debug_video_dir)
    csv_path = Path(config.counter.output_csv)
    heartbeat_path = Path(config.watch.heartbeat_file)
    started_utc = datetime.now(UTC).isoformat()

    owns_mqtt = False
    active_mqtt = mqtt_publisher
    if active_mqtt is None and config.mqtt.enabled:
        active_mqtt = MqttPublisher(config.mqtt)
        active_mqtt.start()
        owns_mqtt = True

    clip_queue: queue.Queue[Path | None] = queue.Queue()
    events: list[PassageEvent] = []
    worker_errors: list[BaseException] = []
    state_lock = threading.Lock()
    stats: dict[str, Any] = {
        "clips_processed": 0,
        "total_axles": 0,
        "pruned_files": 0,
        "last_event": None,
    }
    stop_heartbeat = threading.Event()

    def _emit_heartbeat(status: str = "running") -> None:
        with state_lock:
            hb_payload = _write_heartbeat(
                heartbeat_path,
                started_utc=started_utc,
                clips_processed=stats["clips_processed"],
                total_axles=stats["total_axles"],
                pruned_files=stats["pruned_files"],
                disk_usage_pct=_disk_usage_percent(clips_dir, shutil.disk_usage),
                last_event=stats["last_event"],
                mqtt_status=active_mqtt.status_dict() if active_mqtt is not None else {"enabled": False},
                status=status,
            )
        if active_mqtt is not None:
            active_mqtt.publish_health(hb_payload, retain=True)

    # Queue any uncounted clips left over from before a reboot/power cut
    if config.watch.process_existing_uncounted:
        for stale in find_uncounted_clips(clips_dir, csv_path):
            clip_queue.put(stale)

    def _build_detector() -> WheelDetector:
        if detector is not None:
            return detector
        if chosen_backend == "classical":
            return ClassicalWheelDetector(config)
        if chosen_backend == "yolo":
            return YoloWheelDetector(config)
        raise ValueError(f"Unknown backend: {chosen_backend}")

    def _worker() -> None:
        shared_det: WheelDetector | None = None
        try:
            while True:
                clip_path = clip_queue.get()
                try:
                    if clip_path is None:
                        break
                    if shared_det is None:
                        shared_det = _build_detector()
                    ev = count_clip(
                        clip_path,
                        config=config,
                        backend=chosen_backend,
                        detector=shared_det,
                        save_debug_video=save_debug_video,
                    )
                    write_passages_csv([ev], csv_path, append=True)
                    events.append(ev)
                    print(
                        f"[watch/{ev.backend}] {clip_path.name}: {ev.axle_count} axles ({ev.direction}) -> {csv_path}",
                        flush=True,
                    )
                    if active_mqtt is not None and (ev.axle_count > 0 or config.mqtt.publish_zero_axle):
                        ntp_synced = _read_sidecar_ntp_synced(clip_path)
                        active_mqtt.publish_passage(ev, ntp_synced=ntp_synced)

                    pruned = enforce_disk_guard(
                        clips_dir=clips_dir,
                        debug_dir=debug_dir,
                        max_usage_percent=config.watch.max_disk_usage_percent,
                        min_keep=config.watch.min_clips_to_keep,
                    )
                    if pruned:
                        print(
                            f"[watch/disk] Pruned {len(pruned)} old file(s) to stay under {config.watch.max_disk_usage_percent}%",
                            flush=True,
                        )
                    with state_lock:
                        stats["clips_processed"] = len(events)
                        stats["total_axles"] += ev.axle_count
                        stats["pruned_files"] += len(pruned)
                        stats["last_event"] = ev
                    _emit_heartbeat("running")
                finally:
                    clip_queue.task_done()
        except BaseException as exc:
            worker_errors.append(exc)

    def _heartbeat_loop() -> None:
        interval = max(1.0, float(config.mqtt.heartbeat_interval_seconds))
        while not stop_heartbeat.wait(interval):
            _emit_heartbeat("running")

    _emit_heartbeat("running")

    worker_thread = threading.Thread(target=_worker, name="axle-watch-worker", daemon=False)
    worker_thread.start()

    hb_thread = threading.Thread(target=_heartbeat_loop, name="axle-watch-heartbeat", daemon=True)
    hb_thread.start()

    recorder = RingBufferRecorder(config)
    mqtt_desc = (
        f"mqtt={config.mqtt.broker_host}:{config.mqtt.broker_port} ({config.mqtt.topic_passages})"
        if active_mqtt is not None
        else "mqtt=off"
    )
    print(
        f"[watch] Recording from {redact_uri_credentials(source_uri or config.source.uri)} (backend={chosen_backend}, "
        f"disk_guard={config.watch.max_disk_usage_percent}%, {mqtt_desc}). Press Ctrl+C to stop.",
        flush=True,
    )
    try:
        recorder.record(
            source_uri=source_uri,
            output_dir=clips_dir,
            max_clips=max_clips,
            on_clip_saved=clip_queue.put,
        )
    except KeyboardInterrupt:
        print("\n[watch] Stopping recorder, waiting for queued clips to finish counting...", flush=True)
    finally:
        clip_queue.put(None)
        worker_thread.join()
        stop_heartbeat.set()
        hb_thread.join(timeout=1.0)
        _emit_heartbeat("stopped" if not worker_errors else "error")
        if owns_mqtt and active_mqtt is not None:
            active_mqtt.close()

    if worker_errors:
        raise worker_errors[0]
    return events
