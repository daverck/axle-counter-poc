"""Synthetic side-view train video & YOLO dataset generator for offline testing."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np


@dataclass
class SynthTrainSpec:
    name: str
    num_axles: int = 8
    direction: str = "L->R"  # "L->R" or "R->L"
    speed_px_per_frame: float = 12.0
    fps: float = 30.0
    width: int = 640
    height: int = 360
    lead_in_frames: int = 45
    tail_out_frames: int = 45
    noise_std: float = 4.0
    timestamp_utc: str | None = None


def _build_background(width: int, height: int, seed: int = 42) -> np.ndarray:
    """Render a static railway side-view background (sky, ballast, sleepers, rail)."""
    rng = np.random.default_rng(seed)
    bg = np.zeros((height, width, 3), dtype=np.uint8)

    rail_y = int(height * 0.84)
    horizon_y = int(height * 0.52)

    # Sky gradient (BGR)
    for y in range(horizon_y):
        t = y / max(1, horizon_y)
        bg[y, :] = (int(225 - 35 * t), int(205 - 25 * t), int(185 - 20 * t))

    # Distant embankment
    bg[horizon_y:rail_y - 10, :] = (120, 145, 115)

    # Gravel ballast band
    ballast_h = height - (rail_y - 10)
    base_ballast = np.full((ballast_h, width, 3), (110, 115, 122), dtype=np.int16)
    gravel = rng.integers(-18, 19, size=(ballast_h, width, 1))
    bg[rail_y - 10 :, :] = np.clip(base_ballast + gravel, 0, 255).astype(np.uint8)

    # Sleepers
    for x in range(10, width, 34):
        cv2.rectangle(bg, (x, rail_y + 2), (x + 14, rail_y + 12), (65, 72, 82), -1)

    # Steel rail
    cv2.rectangle(bg, (0, rail_y - 4), (width, rail_y + 2), (145, 150, 155), -1)
    cv2.line(bg, (0, rail_y - 4), (width, rail_y - 4), (195, 200, 205), 1)
    return bg


def _compute_axle_offsets(num_axles: int) -> tuple[list[float], list[tuple[float, float]]]:
    """Return relative x-offsets for each axle and (car_start, car_end) spans."""
    axle_offsets: list[float] = []
    car_spans: list[tuple[float, float]] = []

    bogie_wheelbase = 76.0
    intra_car_bogie_gap = 190.0
    car_overhang = 48.0
    coupler_gap = 26.0

    cursor = 0.0
    remaining = num_axles
    while remaining > 0:
        axles_this_car = min(4, remaining)
        car_start = cursor
        if axles_this_car >= 2:
            # Leading bogie
            a1 = car_start + car_overhang
            a2 = a1 + bogie_wheelbase
            axle_offsets.extend([a1, a2])
            if axles_this_car == 4:
                a3 = a2 + intra_car_bogie_gap
                a4 = a3 + bogie_wheelbase
                axle_offsets.extend([a3, a4])
                car_end = a4 + car_overhang
            elif axles_this_car == 3:
                a3 = a2 + intra_car_bogie_gap
                axle_offsets.append(a3)
                car_end = a3 + car_overhang
            else:
                car_end = a2 + car_overhang
        else:
            a1 = car_start + car_overhang
            axle_offsets.append(a1)
            car_end = a1 + car_overhang

        car_spans.append((car_start, car_end))
        cursor = car_end + coupler_gap
        remaining -= axles_this_car

    return axle_offsets, car_spans


def generate_synthetic_clip(
    spec: SynthTrainSpec,
    output_mp4: str | Path,
    export_yolo_dir: str | Path | None = None,
) -> dict:
    """Generate a synthetic side-view train passage MP4 and return ground-truth metadata."""
    output_mp4 = Path(output_mp4)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    bg = _build_background(spec.width, spec.height)
    rail_y = int(spec.height * 0.84)
    wheel_radius = 22
    wheel_cy = rail_y - wheel_radius - 2
    car_bottom_y = wheel_cy - wheel_radius - 16
    car_top_y = int(spec.height * 0.20)

    axle_offsets, car_spans = _compute_axle_offsets(spec.num_axles)
    train_length = car_spans[-1][1]

    travel_distance = train_length + spec.width + 120.0
    active_frames = int(np.ceil(travel_distance / spec.speed_px_per_frame))
    total_frames = spec.lead_in_frames + active_frames + spec.tail_out_frames

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_mp4), fourcc, spec.fps, (spec.width, spec.height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {output_mp4}")

    yolo_images_dir: Path | None = None
    yolo_labels_dir: Path | None = None
    if export_yolo_dir is not None:
        yolo_root = Path(export_yolo_dir)
        yolo_images_dir = yolo_root / "images"
        yolo_labels_dir = yolo_root / "labels"
        yolo_images_dir.mkdir(parents=True, exist_ok=True)
        yolo_labels_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(abs(hash(spec.name)) % (2**32))

    try:
        for frame_idx in range(total_frames):
            frame = bg.copy()
            yolo_boxes: list[tuple[float, float, float, float]] = []

            if spec.lead_in_frames <= frame_idx < spec.lead_in_frames + active_frames:
                t = frame_idx - spec.lead_in_frames
                if spec.direction == "L->R":
                    train_x0 = -train_length - 40.0 + t * spec.speed_px_per_frame
                else:
                    train_x0 = spec.width + 40.0 - t * spec.speed_px_per_frame

                # Draw train car bodies above the wheel zone
                for c_start, c_end in car_spans:
                    x1 = int(round(train_x0 + c_start))
                    x2 = int(round(train_x0 + c_end))
                    if x2 < 0 or x1 >= spec.width:
                        continue
                    cv2.rectangle(frame, (x1, car_top_y), (x2, car_bottom_y), (185, 175, 165), -1)
                    cv2.rectangle(frame, (x1, car_top_y), (x2, car_top_y + 18), (150, 75, 35), -1)
                    cv2.rectangle(frame, (x1, car_bottom_y - 10), (x2, car_bottom_y), (90, 95, 100), -1)
                    # Windows
                    for wx in range(x1 + 20, x2 - 36, 48):
                        cv2.rectangle(frame, (wx, car_top_y + 32), (wx + 32, car_top_y + 68), (55, 65, 75), -1)

                # Draw individual wheels/axles sitting on the rail
                for offset in axle_offsets:
                    wx = int(round(train_x0 + offset))
                    if wx + wheel_radius < 0 or wx - wheel_radius >= spec.width:
                        continue
                    # Outer dark wheel tire
                    cv2.circle(frame, (wx, wheel_cy), wheel_radius, (28, 30, 34), -1)
                    # Inner rim ring
                    cv2.circle(frame, (wx, wheel_cy), wheel_radius - 5, (52, 56, 62), 2)
                    # Bright axle hub
                    cv2.circle(frame, (wx, wheel_cy), 6, (170, 175, 180), -1)

                    if yolo_images_dir is not None and 0 <= wx < spec.width:
                        bw = (2 * wheel_radius) / spec.width
                        bh = (2 * wheel_radius) / spec.height
                        yolo_boxes.append((wx / spec.width, wheel_cy / spec.height, bw, bh))

            if spec.noise_std > 0:
                noise = rng.normal(0.0, spec.noise_std, frame.shape)
                frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)

            writer.write(frame)

            # Save every 3rd active frame with wheels for YOLO training dataset
            if (
                yolo_images_dir is not None
                and yolo_labels_dir is not None
                and yolo_boxes
                and frame_idx % 3 == 0
            ):
                stem = f"{spec.name}_f{frame_idx:04d}"
                cv2.imwrite(str(yolo_images_dir / f"{stem}.jpg"), frame)
                label_lines = [
                    f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for (cx, cy, bw, bh) in yolo_boxes
                ]
                (yolo_labels_dir / f"{stem}.txt").write_text("\n".join(label_lines) + "\n", encoding="utf-8")
    finally:
        writer.release()

    ts = spec.timestamp_utc or datetime.now(timezone.utc).isoformat()
    meta = {
        "name": spec.name,
        "clip_path": str(output_mp4),
        "timestamp_utc": ts,
        "num_axles": spec.num_axles,
        "direction": spec.direction,
        "speed_px_per_frame": spec.speed_px_per_frame,
        "fps": spec.fps,
        "total_frames": total_frames,
    }
    output_mp4.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def generate_demo_suite(
    out_dir: str | Path,
    export_yolo_dataset: bool = False,
) -> tuple[list[dict], Path]:
    """Generate a small multi-train synthetic suite + mock Alstom FBG CSV."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    yolo_dir = out_path / "yolo_dataset" if export_yolo_dataset else None

    base_time = datetime(2026, 2, 22, 9, 0, 0, tzinfo=timezone.utc)
    specs = [
        SynthTrainSpec(
            name="train_01",
            num_axles=8,
            direction="L->R",
            speed_px_per_frame=12.0,
            timestamp_utc=(base_time + timedelta(minutes=0)).isoformat(),
        ),
        SynthTrainSpec(
            name="train_02",
            num_axles=12,
            direction="R->L",
            speed_px_per_frame=15.0,
            timestamp_utc=(base_time + timedelta(minutes=5)).isoformat(),
        ),
        SynthTrainSpec(
            name="train_03",
            num_axles=6,
            direction="L->R",
            speed_px_per_frame=10.0,
            timestamp_utc=(base_time + timedelta(minutes=10)).isoformat(),
        ),
    ]

    metas: list[dict] = []
    for spec in specs:
        meta = generate_synthetic_clip(
            spec,
            output_mp4=out_path / f"{spec.name}.mp4",
            export_yolo_dir=yolo_dir,
        )
        metas.append(meta)

    if yolo_dir is not None:
        data_yaml = (
            f"path: {yolo_dir.resolve().as_posix()}\n"
            "train: images\n"
            "val: images\n"
            "names:\n"
            "  0: train_wheel\n"
        )
        (yolo_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")

    # Create mock Alstom Bragg-fiber CSV (with a 1-axle discrepancy on train_03 to demo auditing)
    fbg_csv = out_path / "fbg_passages.csv"
    with fbg_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["passage_id", "timestamp_utc", "axle_count", "direction"])
        for idx, meta in enumerate(metas):
            fbg_ts = datetime.fromisoformat(meta["timestamp_utc"]) + timedelta(seconds=2)
            fbg_axles = meta["num_axles"] - (1 if idx == 2 else 0)
            writer.writerow([f"fbg_{idx + 1:02d}", fbg_ts.isoformat(), fbg_axles, meta["direction"]])

    return metas, fbg_csv
