"""Unattended field daemon: ring-buffer record + background count + CSV + disk guard."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import shutil
import threading
from typing import Callable

from axle_counter.counter import (
    ClassicalWheelDetector,
    WheelDetector,
    YoloWheelDetector,
    count_clip,
    write_passages_csv,
)
from axle_counter.models import AppConfig, PassageEvent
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


def _write_heartbeat(
    heartbeat_path: Path,
    *,
    started_utc: str,
    clips_processed: int,
    total_axles: int,
    pruned_files: int,
    disk_usage_pct: float,
    last_event: PassageEvent | None,
    status: str = "running",
) -> None:
    heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": status,
        "started_utc": started_utc,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "clips_processed": clips_processed,
        "total_axles": total_axles,
        "pruned_files": pruned_files,
        "disk_usage_percent": disk_usage_pct,
        "clock_sync": get_clock_sync_status(),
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


def run_watch(
    config: AppConfig,
    source_uri: str | None = None,
    backend: str | None = None,
    max_clips: int | None = None,
    save_debug_video: bool | None = None,
    detector: WheelDetector | None = None,
) -> list[PassageEvent]:
    """Run continuous motion-triggered recording with background axle counting & disk guard."""
    chosen_backend = backend or config.counter.backend
    clips_dir = Path(config.recorder.output_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = Path(config.counter.debug_video_dir)
    csv_path = Path(config.counter.output_csv)
    heartbeat_path = Path(config.watch.heartbeat_file)
    started_utc = datetime.now(timezone.utc).isoformat()

    clip_queue: queue.Queue[Path | None] = queue.Queue()
    events: list[PassageEvent] = []
    worker_errors: list[BaseException] = []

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
        pruned_total = 0
        total_axles = 0
        last_ev: PassageEvent | None = None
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
                    total_axles += ev.axle_count
                    last_ev = ev
                    print(
                        f"[watch/{ev.backend}] {clip_path.name}: {ev.axle_count} axles ({ev.direction}) -> {csv_path}",
                        flush=True,
                    )
                    pruned = enforce_disk_guard(
                        clips_dir=clips_dir,
                        debug_dir=debug_dir,
                        max_usage_percent=config.watch.max_disk_usage_percent,
                        min_keep=config.watch.min_clips_to_keep,
                    )
                    pruned_total += len(pruned)
                    if pruned:
                        print(f"[watch/disk] Pruned {len(pruned)} old file(s) to stay under {config.watch.max_disk_usage_percent}%", flush=True)
                    _write_heartbeat(
                        heartbeat_path,
                        started_utc=started_utc,
                        clips_processed=len(events),
                        total_axles=total_axles,
                        pruned_files=pruned_total,
                        disk_usage_pct=_disk_usage_percent(clips_dir, shutil.disk_usage),
                        last_event=last_ev,
                        status="running",
                    )
                finally:
                    clip_queue.task_done()
        except BaseException as exc:
            worker_errors.append(exc)
        finally:
            _write_heartbeat(
                heartbeat_path,
                started_utc=started_utc,
                clips_processed=len(events),
                total_axles=total_axles,
                pruned_files=pruned_total,
                disk_usage_pct=_disk_usage_percent(clips_dir, shutil.disk_usage),
                last_event=last_ev,
                status="stopped" if not worker_errors else "error",
            )

    _write_heartbeat(
        heartbeat_path,
        started_utc=started_utc,
        clips_processed=0,
        total_axles=0,
        pruned_files=0,
        disk_usage_pct=_disk_usage_percent(clips_dir, shutil.disk_usage),
        last_event=None,
        status="running",
    )

    worker_thread = threading.Thread(target=_worker, name="axle-watch-worker", daemon=False)
    worker_thread.start()

    recorder = RingBufferRecorder(config)
    print(
        f"[watch] Recording from {source_uri or config.source.uri} (backend={chosen_backend}, "
        f"disk_guard={config.watch.max_disk_usage_percent}%). Press Ctrl+C to stop.",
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

    if worker_errors:
        raise worker_errors[0]
    return events
