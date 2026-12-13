"""Axle counting engine supporting classical OpenCV and Ultralytics YOLO/YOLO-World."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from axle_counter.models import AppConfig, Detection, PassageEvent, TrackerConfig


class WheelDetector(Protocol):
    """Pluggable detector returning wheel detections in full-frame pixel coordinates."""

    def reset(self, background_frame: np.ndarray, roi_pixels: tuple[int, int, int, int]) -> None: ...

    def detect(self, frame: np.ndarray, roi_pixels: tuple[int, int, int, int]) -> list[Detection]: ...


@dataclass
class _Track:
    track_id: int
    prev_x: float
    curr_x: float
    curr_y: float
    missing_frames: int = 0
    counted: bool = False
    entry_side: str = ""  # "L" if first seen left of hysteresis band, "R" if right


class LineCrossingTracker:
    """Tracks wheel centroids across a vertical counting line with direction & debounce.

    Supports both external persistent track IDs (e.g. Ultralytics ByteTrack) and
    built-in nearest-neighbor centroid matching when track_id is None.
    """

    def __init__(self, line_x: int, config: TrackerConfig) -> None:
        self.line_x = line_x
        self.config = config
        self._next_id = 1
        self._tracks: list[_Track] = []
        self._id_tracks: dict[int, _Track] = {}
        self.count_lr = 0
        self.count_rl = 0
        self._last_count_frame = -10_000

    @property
    def total_count(self) -> int:
        return self.count_lr + self.count_rl

    @property
    def direction(self) -> str:
        if self.count_lr == 0 and self.count_rl == 0:
            return "UNKNOWN"
        return "L->R" if self.count_lr >= self.count_rl else "R->L"

    def _init_entry_side(self, x: float) -> str:
        h = max(0, self.config.hysteresis_px)
        if x < self.line_x - h:
            return "L"
        if x > self.line_x + h:
            return "R"
        return ""

    def _check_crossing(self, track: _Track, frame_idx: int) -> int:
        h = max(0, self.config.hysteresis_px)
        if not track.entry_side:
            track.entry_side = self._init_entry_side(track.curr_x)
        if track.counted:
            return 0
        if (frame_idx - self._last_count_frame) < self.config.min_frames_between_counts:
            return 0
        if h == 0:
            if track.prev_x < self.line_x <= track.curr_x:
                track.counted = True
                self.count_lr += 1
                self._last_count_frame = frame_idx
                return 1
            if track.prev_x > self.line_x >= track.curr_x:
                track.counted = True
                self.count_rl += 1
                self._last_count_frame = frame_idx
                return 1
            return 0

        # Dual-line hysteresis: must originate on one side of the band and fully exit the opposite side
        if track.entry_side == "L" and track.curr_x >= self.line_x + h:
            track.counted = True
            self.count_lr += 1
            self._last_count_frame = frame_idx
            return 1
        if track.entry_side == "R" and track.curr_x <= self.line_x - h:
            track.counted = True
            self.count_rl += 1
            self._last_count_frame = frame_idx
            return 1
        return 0

    def _update_with_ids(self, detections: list[Detection], frame_idx: int) -> int:
        new_crossings = 0
        seen_ids: set[int] = set()
        for det in detections:
            assert det.track_id is not None
            tid = det.track_id
            seen_ids.add(tid)
            if tid in self._id_tracks:
                track = self._id_tracks[tid]
                track.prev_x = track.curr_x
                track.curr_x = det.cx
                track.curr_y = det.cy
                track.missing_frames = 0
                new_crossings += self._check_crossing(track, frame_idx)
            else:
                self._id_tracks[tid] = _Track(
                    track_id=tid,
                    prev_x=det.cx,
                    curr_x=det.cx,
                    curr_y=det.cy,
                    entry_side=self._init_entry_side(det.cx),
                )

        # Keep missing tracks briefly (longer than centroid mode since ByteTrack handles occlusion)
        max_stale = max(30, self.config.max_missing_frames * 5)
        stale_ids = []
        for tid, track in self._id_tracks.items():
            if tid not in seen_ids:
                track.missing_frames += 1
                if track.missing_frames > max_stale:
                    stale_ids.append(tid)
        for tid in stale_ids:
            del self._id_tracks[tid]

        return new_crossings

    def update(self, detections: list[Detection], frame_idx: int) -> int:
        """Update tracks with current detections; return number of new crossings on this frame."""
        if detections and all(d.track_id is not None for d in detections):
            return self._update_with_ids(detections, frame_idx)
        if not detections and self._id_tracks:
            return self._update_with_ids([], frame_idx)

        new_crossings = 0
        unmatched_tracks = set(range(len(self._tracks)))
        unmatched_dets = set(range(len(detections)))

        # Greedy nearest-neighbor matching
        pairs: list[tuple[float, int, int]] = []
        for ti, track in enumerate(self._tracks):
            for di, det in enumerate(detections):
                dist = float(np.hypot(det.cx - track.curr_x, det.cy - track.curr_y))
                if dist <= self.config.max_match_distance_px:
                    pairs.append((dist, ti, di))
        pairs.sort(key=lambda item: item[0])

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for _, ti, di in pairs:
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)
            unmatched_tracks.discard(ti)
            unmatched_dets.discard(di)

            track = self._tracks[ti]
            det = detections[di]
            track.prev_x = track.curr_x
            track.curr_x = det.cx
            track.curr_y = det.cy
            track.missing_frames = 0
            det.track_id = track.track_id
            new_crossings += self._check_crossing(track, frame_idx)

        # Age unmatched tracks
        for ti in unmatched_tracks:
            self._tracks[ti].missing_frames += 1

        self._tracks = [t for t in self._tracks if t.missing_frames <= self.config.max_missing_frames]

        # Spawn new tracks for unmatched detections
        for di in unmatched_dets:
            det = detections[di]
            det.track_id = self._next_id
            self._tracks.append(
                _Track(
                    track_id=self._next_id,
                    prev_x=det.cx,
                    curr_x=det.cx,
                    curr_y=det.cy,
                    entry_side=self._init_entry_side(det.cx),
                )
            )
            self._next_id += 1

        return new_crossings


class ClassicalWheelDetector:
    """Zero-training OpenCV wheel-zone detector using pre-roll median background subtraction."""

    def __init__(self, config: AppConfig) -> None:
        self.cfg = config.counter.classical
        self._bg_roi_gray: np.ndarray | None = None
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def reset(self, background_frame: np.ndarray, roi_pixels: tuple[int, int, int, int]) -> None:
        x1, y1, x2, y2 = roi_pixels
        gray = cv2.cvtColor(background_frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        self._bg_roi_gray = cv2.GaussianBlur(gray, (5, 5), 0)

    def detect(self, frame: np.ndarray, roi_pixels: tuple[int, int, int, int]) -> list[Detection]:
        if self._bg_roi_gray is None:
            return []
        x1, y1, x2, y2 = roi_pixels
        roi_gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        roi_gray = cv2.GaussianBlur(roi_gray, (5, 5), 0)

        diff = cv2.absdiff(roi_gray, self._bg_roi_gray)
        _, mask = cv2.threshold(diff, self.cfg.bg_diff_threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.cfg.min_wheel_area or area > self.cfg.max_wheel_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bh == 0:
                continue
            aspect = bw / float(bh)
            if aspect < self.cfg.min_aspect_ratio or aspect > self.cfg.max_aspect_ratio:
                continue
            perimeter = cv2.arcLength(cnt, True)
            circularity = (4.0 * np.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0.0
            if circularity < self.cfg.min_circularity:
                continue

            cx = x1 + bx + bw / 2.0
            cy = y1 + by + bh / 2.0
            detections.append(
                Detection(
                    cx=cx,
                    cy=cy,
                    bbox=(x1 + bx, y1 + by, x1 + bx + bw, y1 + by + bh),
                    confidence=min(1.0, circularity),
                )
            )
        return detections


class YoloWheelDetector:
    """Ultralytics YOLO / YOLO-World wheel detector (.pt, .onnx, or Raspberry Pi .ncnn)."""

    def __init__(self, config: AppConfig, model: object | None = None) -> None:
        self.cfg = config.counter.yolo
        if model is not None:
            self._model = model
        else:
            from ultralytics import YOLO

            self._model = YOLO(self.cfg.weights)
            # Configure open-vocabulary prompts automatically when using YOLO-World
            if "world" in str(self.cfg.weights).lower() and hasattr(self._model, "set_classes"):
                self._model.set_classes(self.cfg.world_classes)

    def reset(self, background_frame: np.ndarray, roi_pixels: tuple[int, int, int, int]) -> None:
        # Reset Ultralytics ByteTrack/BoT-SORT state between clips so IDs never bleed across videos
        predictor = getattr(self._model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            for trk in getattr(predictor, "trackers", []) or []:
                if hasattr(trk, "reset"):
                    trk.reset()

    def detect(self, frame: np.ndarray, roi_pixels: tuple[int, int, int, int]) -> list[Detection]:
        x1, y1, x2, y2 = roi_pixels
        if self.cfg.use_roi_crop:
            infer_img = frame[y1:y2, x1:x2]
            ox, oy = x1, y1
        else:
            infer_img = frame
            ox, oy = 0, 0

        use_tracker = bool(self.cfg.tracker) and self.cfg.tracker.lower() != "none"
        if use_tracker and hasattr(self._model, "track"):
            results = self._model.track(
                infer_img,
                conf=self.cfg.confidence,
                imgsz=self.cfg.imgsz,
                tracker=self.cfg.tracker,
                persist=True,
                verbose=False,
            )
        else:
            results = self._model.predict(
                infer_img,
                conf=self.cfg.confidence,
                imgsz=self.cfg.imgsz,
                verbose=False,
            )

        detections: list[Detection] = []
        if not results:
            return detections
        boxes = results[0].boxes
        if boxes is None:
            return detections

        names = getattr(self._model, "names", None) or {}
        allowed = {c.lower() for c in self.cfg.target_classes}

        for box in boxes:
            if allowed and getattr(box, "cls", None) is not None:
                cls_id = int(box.cls[0].item())
                cls_name = str(names.get(cls_id, cls_id)).lower()
                if cls_name not in allowed:
                    continue
            bx1, by1, bx2, by2 = [int(round(v)) for v in box.xyxy[0].tolist()]
            conf = float(box.conf[0].item()) if box.conf is not None else 1.0
            raw_id = getattr(box, "id", None)
            track_id = int(raw_id[0].item()) if raw_id is not None else None
            fx1, fy1, fx2, fy2 = ox + bx1, oy + by1, ox + bx2, oy + by2
            cx = (fx1 + fx2) / 2.0
            cy = (fy1 + fy2) / 2.0
            if not (x1 <= cx <= x2 and y1 <= cy <= y2):
                continue
            detections.append(
                Detection(
                    cx=cx,
                    cy=cy,
                    bbox=(fx1, fy1, fx2, fy2),
                    confidence=conf,
                    track_id=track_id,
                )
            )
        return detections


def _estimate_background_frame(clip_path: Path, sample_frames: int = 12) -> np.ndarray:
    """Compute a robust median background frame from the opening pre-roll frames."""
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open clip: {clip_path}")
    frames: list[np.ndarray] = []
    try:
        while len(frames) < sample_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"Clip contains no readable frames: {clip_path}")
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def count_clip(
    clip_path: str | Path,
    config: AppConfig,
    backend: str | None = None,
    detector: WheelDetector | None = None,
    save_debug_video: bool | None = None,
) -> PassageEvent:
    """Count train axles in a single recorded clip and optionally save an annotated audit video."""
    clip = Path(clip_path)
    chosen_backend = backend or config.counter.backend
    write_debug = config.counter.save_debug_video if save_debug_video is None else save_debug_video

    if detector is None:
        if chosen_backend == "classical":
            detector = ClassicalWheelDetector(config)
        elif chosen_backend == "yolo":
            detector = YoloWheelDetector(config)
        else:
            raise ValueError(f"Unknown counter backend: {chosen_backend}")

    bg_frame = _estimate_background_frame(clip)
    h, w = bg_frame.shape[:2]
    x1, y1, x2, y2, line_x = config.roi.to_pixels(w, h)
    roi_pixels = (x1, y1, x2, y2)

    detector.reset(bg_frame, roi_pixels)
    tracker = LineCrossingTracker(line_x=line_x, config=config.counter.tracker)

    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open clip: {clip}")

    fps = cap.get(cv2.CAP_PROP_FPS) or config.source.fps
    debug_path_str = ""
    debug_writer: cv2.VideoWriter | None = None
    if write_debug:
        debug_dir = Path(config.counter.debug_video_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        debug_path = debug_dir / f"debug_{clip.stem}.mp4"
        debug_path_str = str(debug_path)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        debug_writer = cv2.VideoWriter(debug_path_str, fourcc, fps, (w, h))

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            detections = detector.detect(frame, roi_pixels)
            tracker.update(detections, frame_idx)

            if debug_writer is not None:
                annotated = frame.copy()
                # ROI rectangle
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 200, 0), 2)
                # Virtual counting line (+ hysteresis band boundaries when enabled)
                h_px = max(0, config.counter.tracker.hysteresis_px)
                if h_px > 0:
                    cv2.line(annotated, (max(x1, line_x - h_px), y1), (max(x1, line_x - h_px), y2), (0, 165, 255), 1)
                    cv2.line(annotated, (min(x2, line_x + h_px), y1), (min(x2, line_x + h_px), y2), (0, 165, 255), 1)
                cv2.line(annotated, (line_x, y1), (line_x, y2), (0, 255, 255), 2)
                # Detected wheels
                for det in detections:
                    bx1, by1, bx2, by2 = det.bbox
                    cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 220, 0), 2)
                    cv2.circle(annotated, (int(det.cx), int(det.cy)), 4, (0, 0, 255), -1)
                    if det.track_id is not None:
                        cv2.putText(
                            annotated,
                            f"#{det.track_id}",
                            (bx1, max(18, by1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 255, 120),
                            2,
                            cv2.LINE_AA,
                        )
                # HUD overlay
                hud = f"Axles: {tracker.total_count} | Dir: {tracker.direction} | Backend: {chosen_backend}"
                cv2.rectangle(annotated, (8, 8), (520, 38), (20, 20, 20), -1)
                cv2.putText(
                    annotated,
                    hud,
                    (16, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                debug_writer.write(annotated)
            frame_idx += 1
    finally:
        cap.release()
        if debug_writer is not None:
            debug_writer.release()

    # Read timestamp from sidecar metadata if available
    ts_utc = datetime.now(UTC).isoformat()
    sidecar = clip.with_suffix(".json")
    if sidecar.exists():
        try:
            ts_utc = json.loads(sidecar.read_text(encoding="utf-8")).get("timestamp_utc", ts_utc)
        except json.JSONDecodeError:
            pass

    return PassageEvent(
        passage_id=clip.stem,
        timestamp_utc=ts_utc,
        axle_count=tracker.total_count,
        direction=tracker.direction,
        clip_path=str(clip),
        debug_video_path=debug_path_str,
        backend=chosen_backend,
        duration_seconds=round(frame_idx / float(fps), 2) if fps > 0 else 0.0,
        technology="camera-yolo" if chosen_backend == "yolo" else "camera-classical",
        sensor_id=config.mqtt.client_id,
    )


CSV_COLUMNS = [
    "passage_id",
    "timestamp_utc",
    "axle_count",
    "direction",
    "clip_path",
    "debug_video_path",
    "backend",
    "duration_seconds",
    "technology",
    "sensor_id",
]


def write_passages_csv(events: list[PassageEvent], csv_path: str | Path, append: bool = False) -> Path:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not append or not path.exists()
    mode = "a" if append else "w"
    with path.open(mode, newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(CSV_COLUMNS)
        for ev in events:
            writer.writerow(
                [
                    ev.passage_id,
                    ev.timestamp_utc,
                    ev.axle_count,
                    ev.direction,
                    ev.clip_path,
                    ev.debug_video_path,
                    ev.backend,
                    ev.duration_seconds,
                    ev.technology,
                    ev.sensor_id,
                ]
            )
    return path
