"""Ring-buffer motion-triggered clip recorder for RTSP, webcam, or video files."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import time
from typing import Any, Callable

import cv2
import numpy as np

from axle_counter.models import AppConfig


def get_clock_sync_status() -> dict[str, Any]:
    """Query OS NTP clock synchronization status (Linux timedatectl / Windows w32tm)."""
    checked_utc = datetime.now(timezone.utc).isoformat()
    system = platform.system().lower()
    try:
        if system == "linux":
            res = subprocess.run(
                ["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
                capture_output=True,
                timeout=1.5,
            )
            if res.returncode == 0 and res.stdout is not None:
                val = res.stdout.decode("utf-8", errors="replace").strip().lower()
                if val in ("yes", "true", "1"):
                    return {"ntp_synced": True, "source": "timedatectl", "checked_utc": checked_utc}
                if val in ("no", "false", "0"):
                    return {"ntp_synced": False, "source": "timedatectl", "checked_utc": checked_utc}
        elif system == "windows":
            res = subprocess.run(
                ["w32tm", "/query", "/status"],
                capture_output=True,
                timeout=1.5,
            )
            if res.returncode == 0 and res.stdout is not None:
                out = res.stdout.decode("utf-8", errors="replace").lower()
                local_only = ("local cmos clock" in out) or ("free-running" in out) or ("horloge cmos locale" in out)
                return {
                    "ntp_synced": not local_only,
                    "source": "w32tm",
                    "checked_utc": checked_utc,
                }
    except (OSError, subprocess.SubprocessError):
        pass
    return {"ntp_synced": None, "source": "unavailable", "checked_utc": checked_utc}


def _open_capture(uri: str) -> cv2.VideoCapture:
    if uri.isdigit():
        return cv2.VideoCapture(int(uri))
    return cv2.VideoCapture(uri)


class RingBufferRecorder:
    """Continuously buffers frames and writes clips when motion enters the rail ROI."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def record(
        self,
        source_uri: str | None = None,
        output_dir: str | Path | None = None,
        max_clips: int | None = None,
        override_timestamp_utc: str | None = None,
        on_clip_saved: Callable[[Path], None] | None = None,
    ) -> list[Path]:
        uri = source_uri or self.config.source.uri
        out_dir = Path(output_dir or self.config.recorder.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # If replaying a local file with sidecar JSON, preserve its timestamp for testing
        if override_timestamp_utc is None and not uri.startswith(("rtsp://", "http://")) and not uri.isdigit():
            sidecar = Path(uri).with_suffix(".json")
            if sidecar.exists():
                try:
                    override_timestamp_utc = json.loads(sidecar.read_text(encoding="utf-8")).get("timestamp_utc")
                except json.JSONDecodeError:
                    pass

        is_stream = uri.startswith(("rtsp://", "http://", "https://")) or uri.isdigit()
        saved_clips: list[Path] = []
        clip_index = 0

        cap = _open_capture(uri)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video source: {uri}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or fps > 240:
            fps = self.config.source.fps

        pre_roll_frames = max(1, int(round(self.config.recorder.pre_roll_seconds * fps)))
        post_roll_frames = max(1, int(round(self.config.recorder.post_roll_seconds * fps)))
        ring_buffer: deque[np.ndarray] = deque(maxlen=pre_roll_frames)

        prev_roi_gray: np.ndarray | None = None
        recording = False
        post_roll_remaining = 0
        writer: cv2.VideoWriter | None = None
        active_clip_path: Path | None = None
        active_clip_start_utc: str = ""
        active_frames_written = 0

        def finalize_clip() -> None:
            nonlocal writer, recording, active_clip_path, active_frames_written
            if writer is not None:
                writer.release()
                writer = None
            if active_clip_path is not None:
                if active_frames_written >= self.config.recorder.min_clip_frames:
                    meta = {
                        "clip_path": str(active_clip_path),
                        "timestamp_utc": active_clip_start_utc,
                        "fps": fps,
                        "frame_count": active_frames_written,
                        "source_uri": uri,
                        "clock_sync": get_clock_sync_status(),
                    }
                    active_clip_path.with_suffix(".json").write_text(
                        json.dumps(meta, indent=2), encoding="utf-8"
                    )
                    saved_clips.append(active_clip_path)
                    if on_clip_saved is not None:
                        on_clip_saved(active_clip_path)
                else:
                    active_clip_path.unlink(missing_ok=True)
            active_clip_path = None
            active_frames_written = 0
            recording = False

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    if is_stream:
                        cap.release()
                        time.sleep(self.config.source.reconnect_delay_seconds)
                        cap = _open_capture(uri)
                        continue
                    break

                h, w = frame.shape[:2]
                x1, y1, x2, y2, _ = self.config.roi.to_pixels(w, h)
                roi_gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                roi_gray = cv2.GaussianBlur(roi_gray, (5, 5), 0)

                motion_detected = False
                if prev_roi_gray is not None and prev_roi_gray.shape == roi_gray.shape:
                    diff = cv2.absdiff(roi_gray, prev_roi_gray)
                    changed = np.count_nonzero(diff >= self.config.recorder.pixel_diff_threshold)
                    ratio = changed / float(roi_gray.size)
                    motion_detected = ratio >= self.config.recorder.motion_threshold
                prev_roi_gray = roi_gray

                if not recording:
                    if motion_detected:
                        clip_index += 1
                        now_utc = override_timestamp_utc or datetime.now(timezone.utc).isoformat()
                        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                        active_clip_path = out_dir / f"train_{stamp}_{clip_index:02d}.mp4"
                        active_clip_start_utc = now_utc
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(active_clip_path), fourcc, fps, (w, h))
                        if not writer.isOpened():
                            raise RuntimeError(f"Unable to open VideoWriter: {active_clip_path}")

                        # Flush pre-roll buffer
                        for buffered in ring_buffer:
                            writer.write(buffered)
                            active_frames_written += 1
                        ring_buffer.clear()

                        writer.write(frame)
                        active_frames_written += 1
                        recording = True
                        post_roll_remaining = post_roll_frames
                    else:
                        ring_buffer.append(frame.copy())
                else:
                    assert writer is not None
                    writer.write(frame)
                    active_frames_written += 1
                    if motion_detected:
                        post_roll_remaining = post_roll_frames
                    else:
                        post_roll_remaining -= 1
                        if post_roll_remaining <= 0:
                            finalize_clip()
                            if max_clips is not None and len(saved_clips) >= max_clips:
                                break
        finally:
            if recording:
                finalize_clip()
            cap.release()

        return saved_clips
