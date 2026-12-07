"""End-to-end and unit tests for the camera-based train axle counter POC."""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from axle_counter.compare import compare_csvs, format_report
from axle_counter.counter import YoloWheelDetector, count_clip, write_passages_csv
from axle_counter.labeler import (
    LabeledBox,
    build_yolo_split,
    create_labeler_server,
    discover_datasets,
    extract_frames,
    pixel_box_to_yolo,
    yolo_line_to_labeled_box,
    yolo_line_to_pixel_box,
)
from axle_counter.models import AppConfig, PassageEvent
from axle_counter.recorder import RingBufferRecorder
from axle_counter.synth import SynthTrainSpec, generate_demo_suite, generate_synthetic_clip


@pytest.mark.parametrize(
    ("num_axles", "direction", "speed"),
    [
        (4, "L->R", 10.0),
        (8, "L->R", 12.0),
        (12, "R->L", 15.0),
        (16, "L->R", 14.0),
    ],
)
def test_classical_counter_exact_on_synthetic_trains(
    tmp_path: Path,
    num_axles: int,
    direction: str,
    speed: float,
) -> None:
    clip_path = tmp_path / f"train_{num_axles}_{direction.replace('->', '_')}.mp4"
    spec = SynthTrainSpec(
        name=clip_path.stem,
        num_axles=num_axles,
        direction=direction,
        speed_px_per_frame=speed,
    )
    generate_synthetic_clip(spec, clip_path)

    cfg = AppConfig()
    event = count_clip(clip_path, config=cfg, backend="classical", save_debug_video=False)

    assert event.axle_count == num_axles
    assert event.direction == direction


def test_ring_buffer_recorder_and_count_pipeline(tmp_path: Path) -> None:
    synth_mp4 = tmp_path / "source.mp4"
    spec = SynthTrainSpec(
        name="rec_test",
        num_axles=8,
        direction="R->L",
        speed_px_per_frame=12.0,
        timestamp_utc="2026-02-22T10:00:00+00:00",
    )
    generate_synthetic_clip(spec, synth_mp4)

    cfg = AppConfig()
    recorder = RingBufferRecorder(cfg)
    clips = recorder.record(source_uri=str(synth_mp4), output_dir=tmp_path / "clips")

    assert len(clips) == 1
    assert clips[0].with_suffix(".json").exists()

    event = count_clip(clips[0], config=cfg, backend="classical", save_debug_video=False)
    assert event.axle_count == 8
    assert event.direction == "R->L"
    assert event.timestamp_utc == "2026-02-22T10:00:00+00:00"


def test_yolo_wheel_detector_with_stub_model(tmp_path: Path) -> None:
    """Verify YoloWheelDetector maps ROI-crop boxes to full frame and counts crossings."""
    clip_path = tmp_path / "stub_yolo.mp4"
    spec = SynthTrainSpec(name="stub_yolo", num_axles=2, direction="L->R", speed_px_per_frame=12.0)
    generate_synthetic_clip(spec, clip_path)

    class _FakeBox:
        def __init__(self, x1: float, y1: float, x2: float, y2: float) -> None:
            self.xyxy = [np.array([x1, y1, x2, y2], dtype=np.float32)]
            self.conf = [np.array(0.92, dtype=np.float32)]

    class _FakeYoloModel:
        def __init__(self) -> None:
            self.step = 0

        def predict(self, crop: np.ndarray, **_: object) -> list[SimpleNamespace]:
            # Move 2 synthetic wheels across the crop midpoint (line_x=0.50 -> ~288px in ROI)
            self.step += 1
            boxes = []
            for offset in (0, 80):
                cx = -40 + self.step * 15 - offset
                if 20 < cx < crop.shape[1] - 20:
                    boxes.append(_FakeBox(cx - 18, 40, cx + 18, 76))
            return [SimpleNamespace(boxes=boxes)]

    cfg = AppConfig()
    cfg.counter.yolo.use_roi_crop = True
    detector = YoloWheelDetector(cfg, model=_FakeYoloModel())
    event = count_clip(clip_path, config=cfg, backend="yolo", detector=detector, save_debug_video=False)

    assert event.axle_count == 2
    assert event.direction == "L->R"


def test_compare_csvs_statuses(tmp_path: Path) -> None:
    cam_csv = tmp_path / "camera.csv"
    fbg_csv = tmp_path / "fbg.csv"

    events = [
        PassageEvent("p1", "2026-02-22T09:00:00+00:00", 8, "L->R", "c1.mp4", "d1.mp4"),
        PassageEvent("p2", "2026-02-22T09:05:00+00:00", 12, "R->L", "c2.mp4", "d2.mp4"),
        PassageEvent("p3", "2026-02-22T09:10:00+00:00", 6, "L->R", "c3.mp4", "d3.mp4"),
    ]
    write_passages_csv(events, cam_csv)

    with fbg_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["passage_id", "timestamp_utc", "axle_count", "direction"])
        w.writerow(["f1", "2026-02-22T09:00:03+00:00", 8, "L->R"])   # MATCH
        w.writerow(["f2", "2026-02-22T09:05:02+00:00", 11, "R->L"])  # MISMATCH
        w.writerow(["f4", "2026-02-22T09:20:00+00:00", 4, "L->R"])   # FBG_ONLY

    rows = compare_csvs(cam_csv, fbg_csv, tolerance_seconds=15.0)
    statuses = [r.status for r in rows]
    assert statuses == ["MATCH", "MISMATCH", "CAMERA_ONLY", "FBG_ONLY"]

    report = format_report(rows)
    assert "MATCH: 1" in report
    assert "MISMATCH: 1" in report
    assert "d2.mp4" in report


def test_synth_yolo_dataset_export(tmp_path: Path) -> None:
    metas, fbg_csv = generate_demo_suite(tmp_path / "suite", export_yolo_dataset=True)
    assert len(metas) == 3
    assert fbg_csv.exists()
    yolo_dir = tmp_path / "suite" / "yolo_dataset"
    assert (yolo_dir / "data.yaml").exists()
    assert len(list((yolo_dir / "images").glob("*.jpg"))) > 0
    assert len(list((yolo_dir / "labels").glob("*.txt"))) > 0


def test_labeler_box_roundtrip_and_dataset_split(tmp_path: Path) -> None:
    # 1. Pixel <-> YOLO roundtrip
    box = (120, 200, 220, 300)
    line = pixel_box_to_yolo(box, width=1280, height=720, class_id=0)
    recovered = yolo_line_to_pixel_box(line, width=1280, height=720)
    assert recovered == box

    # 2. Extract frames from synthetic clip
    clip_path = tmp_path / "sample.mp4"
    generate_synthetic_clip(SynthTrainSpec(name="sample", num_axles=4), clip_path)
    ds_dir = tmp_path / "my_ds"
    frames = extract_frames(clip_path, ds_dir, per_video_max=10)
    assert len(frames) == 10

    # 3. Write labels (including an empty negative frame) & build train/val split
    raw_labels = ds_dir / "raw_labels"
    for i, img_p in enumerate(frames):
        lbl = raw_labels / f"{img_p.stem}.txt"
        lbl.write_text("" if i == 0 else f"{line}\n", encoding="utf-8")

    data_yaml, n_tr, n_va = build_yolo_split(ds_dir, val_ratio=0.2)
    assert data_yaml.exists()
    assert n_tr == 8
    assert n_va == 2
    assert len(list((ds_dir / "train" / "images").glob("*.jpg"))) == 8
    assert len(list((ds_dir / "valid" / "labels").glob("*.txt"))) == 2


def test_labeler_v2_multi_dataset_discovery_and_http_update(tmp_path: Path) -> None:
    import json
    import threading
    from urllib.request import ProxyHandler, Request, build_opener

    import cv2

    opener = build_opener(ProxyHandler({}))

    root = tmp_path / "datasets"
    # Dataset A: raw_images layout
    ds_a = root / "eu_trains"
    (ds_a / "raw_images").mkdir(parents=True)
    (ds_a / "raw_labels").mkdir(parents=True)
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.imwrite(str(ds_a / "raw_images" / "f001.jpg"), img)

    # Dataset B: Roboflow multi-class train/valid layout
    ds_b = root / "bogies"
    (ds_b / "train" / "images").mkdir(parents=True)
    (ds_b / "train" / "labels").mkdir(parents=True)
    cv2.imwrite(str(ds_b / "train" / "images" / "b001.jpg"), img)
    (ds_b / "data.yaml").write_text("nc: 2\nnames: ['bogie_a', 'bogie_b']\n", encoding="utf-8")
    init_line = pixel_box_to_yolo((100, 120, 220, 260), 640, 360, class_id=1)
    (ds_b / "train" / "labels" / "b001.txt").write_text(init_line + "\n", encoding="utf-8")

    # Discovery finds both datasets when pointed at either root or a child dataset
    found, initial = discover_datasets(ds_a)
    assert set(found.keys()) == {"eu_trains", "bogies"}
    assert initial == "eu_trains"
    assert found["bogies"].class_names == ["bogie_a", "bogie_b"]

    # Spin up server on ephemeral port and verify reading + updating existing multi-class box
    server, _ = create_labeler_server(root, port=0)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with opener.open(f"{base}/api/datasets") as r:
            ds_payload = json.loads(r.read().decode("utf-8"))
        assert "bogies" in ds_payload["datasets"]
        assert "train" in ds_payload["datasets"]["bogies"]["splits"]

        with opener.open(f"{base}/api/labels?dataset=bogies&split=train&name=b001.jpg") as r:
            lbl_payload = json.loads(r.read().decode("utf-8"))
        assert len(lbl_payload["boxes"]) == 1
        assert lbl_payload["boxes"][0]["class_id"] == 1

        # Simulate drag-resizing the box boundary and saving via POST /api/labels
        update_body = json.dumps(
            {
                "dataset": "bogies",
                "split": "train",
                "name": "b001.jpg",
                "width": 640,
                "height": 360,
                "boxes": [{"x1": 90, "y1": 110, "x2": 250, "y2": 280, "class_id": 1}],
            }
        ).encode("utf-8")
        req = Request(f"{base}/api/labels", data=update_body, headers={"Content-Type": "application/json"}, method="POST")
        with opener.open(req) as r:
            assert json.loads(r.read().decode("utf-8"))["ok"] is True

        # Verify persisted .txt file reflects updated coordinates and preserved class_id=1
        saved_lines = (ds_b / "train" / "labels" / "b001.txt").read_text(encoding="utf-8").strip().splitlines()
        assert len(saved_lines) == 1
        updated_box = yolo_line_to_labeled_box(saved_lines[0], 640, 360)
        assert updated_box == LabeledBox(90, 110, 250, 280, class_id=1)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


