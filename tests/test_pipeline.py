"""End-to-end and unit tests for the camera-based train axle counter POC."""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from axle_counter.compare import compare_csvs, format_report
from axle_counter.counter import LineCrossingTracker, YoloWheelDetector, count_clip, write_passages_csv
from axle_counter.eval import evaluate_clips, format_eval_report, load_ground_truth, save_eval_json
from axle_counter.labeler import (
    LabeledBox,
    build_yolo_split,
    create_labeler_server,
    create_roi_picker_server,
    discover_datasets,
    extract_frames,
    pixel_box_to_yolo,
    yolo_line_to_labeled_box,
    yolo_line_to_pixel_box,
)
from axle_counter.models import AppConfig, Detection, PassageEvent, TrackerConfig
from axle_counter.recorder import RingBufferRecorder
from axle_counter.synth import SynthTrainSpec, generate_demo_suite, generate_synthetic_clip
from axle_counter.watch import enforce_disk_guard, run_watch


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
    server, _ = create_labeler_server(root, port=0, allowed_roots=[tmp_path])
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

        # Verify /audit page and /api/audit cross-check endpoint
        cam_csv = tmp_path / "cam.csv"
        fbg_csv = tmp_path / "fbg.csv"
        write_passages_csv(
            [
                PassageEvent("p1", "2026-02-22T09:00:00+00:00", 8, "L->R", "c1.mp4", "d1.mp4"),
                PassageEvent("p2", "2026-02-22T09:05:00+00:00", 6, "L->R", "c2.mp4", "d2.mp4"),
            ],
            cam_csv,
        )
        fbg_csv.write_text(
            "passage_id,timestamp_utc,axle_count,direction\n"
            "f1,2026-02-22T09:00:02+00:00,8,L->R\n"
            "f2,2026-02-22T09:05:01+00:00,5,L->R\n",
            encoding="utf-8",
        )
        from urllib.parse import quote

        with opener.open(f"{base}/audit") as r:
            audit_html = r.read()
            assert b"Axle Counter Studio" in audit_html
            assert b'<div id="root">' in audit_html
        with opener.open(
            f"{base}/api/audit?camera_csv={quote(str(cam_csv))}&fbg_csv={quote(str(fbg_csv))}&tolerance=15"
        ) as r:
            audit_data = json.loads(r.read().decode("utf-8"))
        assert audit_data["ok"] is True
        assert audit_data["summary"]["matches"] == 1
        assert audit_data["summary"]["mismatches"] == 1
        assert audit_data["summary"]["match_rate_percent"] == 50.0

        # Verify unified Studio /roi tab, static JS asset serving, and /api/health endpoint
        with opener.open(f"{base}/roi") as r:
            roi_html = r.read()
            assert b"Axle Counter Studio" in roi_html
        import re

        m = re.search(rb'src="(/assets/[^"]+\.js)"', roi_html)
        assert m is not None
        with opener.open(f"{base}{m.group(1).decode('utf-8')}") as r:
            assert r.status == 200
            assert len(r.read()) > 1000
        with opener.open(f"{base}/api/health") as r:
            health_data = json.loads(r.read().decode("utf-8"))
        assert "exists" in health_data
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_bytetrack_persistent_id_handles_blink_and_prevents_double_count() -> None:
    """Verify persistent track_ids (ByteTrack) survive a 2-frame blink across the line without double-counting."""
    tracker = LineCrossingTracker(line_x=300, config=TrackerConfig(min_frames_between_counts=2))

    # Frame 0: Wheel #1 approaches line_x=300 from left
    tracker.update([Detection(cx=260, cy=200, bbox=(240, 180, 280, 220), track_id=1)], frame_idx=0)
    # Frames 1-2: 2-frame detection blink right as wheel crosses the line
    tracker.update([], frame_idx=1)
    tracker.update([], frame_idx=2)
    # Frame 3: ByteTrack re-associates same track_id=1 on the right side of the line -> counts once!
    crossed = tracker.update([Detection(cx=340, cy=200, bbox=(320, 180, 360, 220), track_id=1)], frame_idx=3)
    assert crossed == 1
    assert tracker.total_count == 1
    assert tracker.direction == "L->R"

    # Frames 4-5: Wheel #1 jitters back and forth near the line -> must NOT double-count
    tracker.update([Detection(cx=295, cy=200, bbox=(275, 180, 315, 220), track_id=1)], frame_idx=4)
    tracker.update([Detection(cx=310, cy=200, bbox=(290, 180, 330, 220), track_id=1)], frame_idx=5)
    assert tracker.total_count == 1

    # Frame 6-8: Second wheel #2 crosses cleanly past line_x + hysteresis_px (316)
    tracker.update([Detection(cx=270, cy=200, bbox=(250, 180, 290, 220), track_id=2)], frame_idx=6)
    tracker.update([Detection(cx=325, cy=200, bbox=(305, 180, 345, 220), track_id=2)], frame_idx=8)
    assert tracker.total_count == 2


def test_roi_picker_http_server_reads_frame_and_saves_config(tmp_path: Path) -> None:
    import json
    import threading
    from urllib.request import ProxyHandler, Request, build_opener

    import yaml

    clip_path = tmp_path / "roi_sample.mp4"
    generate_synthetic_clip(SynthTrainSpec(name="roi_sample", num_axles=2), clip_path)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("roi:\n  x_min: 0.05\n  x_max: 0.95\n  y_min: 0.6\n  y_max: 0.9\n  line_x: 0.5\n", encoding="utf-8")

    server, _ = create_roi_picker_server(clip_path, config_path=cfg_path, port=0)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = build_opener(ProxyHandler({}))
    try:
        base = f"http://127.0.0.1:{port}"
        with opener.open(f"{base}/api/meta") as r:
            meta = json.loads(r.read().decode("utf-8"))
        assert meta["width"] == 640
        assert meta["height"] == 360

        with opener.open(f"{base}/frame?idx=0") as r:
            jpg_bytes = r.read()
        assert jpg_bytes[:2] == b"\xff\xd8"  # valid JPEG header

        body = json.dumps({"x_min": 0.1, "x_max": 0.9, "y_min": 0.45, "y_max": 0.72, "line_x": 0.48}).encode("utf-8")
        req = Request(f"{base}/api/save", data=body, headers={"Content-Type": "application/json"}, method="POST")
        with opener.open(req) as r:
            resp = json.loads(r.read().decode("utf-8"))
        assert resp["ok"] is True

        saved = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert saved["roi"]["y_min"] == 0.45
        assert saved["roi"]["y_max"] == 0.72
        assert saved["roi"]["line_x"] == 0.48
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_eval_benchmark_reports_exact_mae_and_missing_clips(tmp_path: Path) -> None:
    import json

    import yaml

    c1 = tmp_path / "c1.mp4"
    c2 = tmp_path / "c2.mp4"
    generate_synthetic_clip(SynthTrainSpec(name="c1", num_axles=4, direction="L->R"), c1)
    generate_synthetic_clip(SynthTrainSpec(name="c2", num_axles=8, direction="R->L"), c2)

    manifest = tmp_path / "gt.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "clips": [
                    {"name": "exact_clip", "path": str(c1), "expected_axles": 4, "expected_direction": "L->R", "enabled": True},
                    {"name": "off_by_one", "path": str(c2), "expected_axles": 7, "expected_direction": "R->L", "enabled": True},
                    {"name": "missing_clip", "path": str(tmp_path / "nope.mp4"), "expected_axles": 6, "enabled": True},
                    {"name": "disabled_clip", "path": str(c1), "expected_axles": 4, "enabled": False},
                ]
            }
        ),
        encoding="utf-8",
    )

    specs = load_ground_truth(manifest)
    summary = evaluate_clips(specs, config=AppConfig(), backend="classical", save_debug_video=False)

    assert summary.evaluated_count == 2
    assert summary.exact_matches == 1
    assert summary.mae == 0.5
    assert summary.max_abs_error == 1
    statuses = {r.name: r.status for r in summary.results}
    assert statuses == {
        "exact_clip": "EXACT",
        "off_by_one": "ERROR",
        "missing_clip": "MISSING",
        "disabled_clip": "SKIPPED",
    }

    report = format_eval_report(summary)
    assert "Exact: 1/2 (50.0%)" in report
    assert "MAE: 0.50" in report

    out_json = save_eval_json(summary, tmp_path / "eval.json")
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["exact_matches"] == 1


def test_hysteresis_band_prevents_jitter_and_reverse_false_counts() -> None:
    """Verify dual-line hysteresis ignores rocking/reversing inside [line_x - h, line_x + h]."""
    tracker = LineCrossingTracker(line_x=300, config=TrackerConfig(min_frames_between_counts=2, hysteresis_px=20))

    # Wheel #1 enters from left (260 < 280), rocks right across 300 (298 <-> 305), then reverses back left -> 0 counts
    for f_idx, x in enumerate([260, 295, 304, 297, 306, 275, 255]):
        tracker.update([Detection(cx=x, cy=200, bbox=(x - 15, 185, x + 15, 215), track_id=1)], frame_idx=f_idx)
    assert tracker.total_count == 0

    # Now wheel #1 commits and exits past 320 -> counts exactly +1 (L->R)
    tracker.update([Detection(cx=325, cy=200, bbox=(310, 185, 340, 215), track_id=1)], frame_idx=10)
    assert tracker.total_count == 1
    assert tracker.direction == "L->R"


def test_watch_daemon_records_counts_and_writes_heartbeat(tmp_path: Path) -> None:
    import json

    src_mp4 = tmp_path / "incoming.mp4"
    generate_synthetic_clip(
        SynthTrainSpec(
            name="watch_test",
            num_axles=6,
            direction="L->R",
            speed_px_per_frame=12.0,
            timestamp_utc="2026-02-22T12:00:00+00:00",
        ),
        src_mp4,
    )

    cfg = AppConfig()
    cfg.recorder.output_dir = str(tmp_path / "clips")
    cfg.counter.output_csv = str(tmp_path / "camera_passages.csv")
    cfg.counter.debug_video_dir = str(tmp_path / "debug")
    cfg.watch.heartbeat_file = str(tmp_path / "heartbeat.json")

    events = run_watch(cfg, source_uri=str(src_mp4), backend="classical", max_clips=1, save_debug_video=False)
    assert len(events) == 1
    assert events[0].axle_count == 6
    assert events[0].direction == "L->R"
    assert (tmp_path / "camera_passages.csv").exists()

    hb = json.loads((tmp_path / "heartbeat.json").read_text(encoding="utf-8"))
    assert hb["clips_processed"] == 1
    assert hb["total_axles"] == 6
    assert hb["last_passage"]["axle_count"] == 6
    assert hb["status"] == "stopped"
    assert "clock_sync" in hb
    assert "ntp_synced" in hb["clock_sync"]
    sidecars = list((tmp_path / "clips").glob("*.json"))
    assert len(sidecars) == 1
    sidecar_data = json.loads(sidecars[0].read_text(encoding="utf-8"))
    assert "clock_sync" in sidecar_data
    assert "checked_utc" in sidecar_data["clock_sync"]


def test_disk_guard_prunes_oldest_clips_above_threshold(tmp_path: Path) -> None:
    import os

    clips_dir = tmp_path / "clips"
    debug_dir = tmp_path / "debug"
    clips_dir.mkdir()
    debug_dir.mkdir()

    # Create 4 fake clips with strictly increasing mtimes
    for i in range(4):
        mp4 = clips_dir / f"clip_{i}.mp4"
        js = clips_dir / f"clip_{i}.json"
        dbg = debug_dir / f"debug_clip_{i}.mp4"
        mp4.write_bytes(b"0" * 100)
        js.write_text("{}", encoding="utf-8")
        dbg.write_bytes(b"0" * 100)
        ts = 1_700_000_000 + i * 100
        os.utime(mp4, (ts, ts))

    # Fake disk usage: stays at 92% for the first 2 checks, then drops to 75%
    calls = {"n": 0}

    def _fake_usage(_: Path) -> tuple[int, int, int]:
        calls["n"] += 1
        return (1000, 920, 80) if calls["n"] <= 2 else (1000, 750, 250)

    pruned = enforce_disk_guard(
        clips_dir,
        debug_dir=debug_dir,
        max_usage_percent=85.0,
        min_keep=1,
        disk_usage_fn=_fake_usage,
    )
    assert (clips_dir / "clip_0.mp4") in pruned
    assert (clips_dir / "clip_1.mp4") in pruned
    assert not (clips_dir / "clip_0.mp4").exists()
    assert not (clips_dir / "clip_0.json").exists()
    assert not (debug_dir / "debug_clip_0.mp4").exists()
    assert (clips_dir / "clip_2.mp4").exists()
    assert (clips_dir / "clip_3.mp4").exists()


def test_labeler_split_modes_block_and_group(tmp_path: Path) -> None:
    import cv2

    ds = tmp_path / "eu_ds"
    raw_img = ds / "raw_images"
    raw_lbl = ds / "raw_labels"
    raw_img.mkdir(parents=True)
    raw_lbl.mkdir(parents=True)
    blank = np.zeros((120, 160, 3), dtype=np.uint8)

    # Create 3 videos with 10 ordered frames each
    for vid in ("vidA", "vidB", "vidC"):
        for fidx in range(0, 100, 10):
            stem = f"{vid}_f{fidx:05d}"
            cv2.imwrite(str(raw_img / f"{stem}.jpg"), blank)
            (raw_lbl / f"{stem}.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    # 1. Block mode: last 20% of each video's timeline (f00080, f00090) in valid, earlier frames in train
    _, n_tr, n_va = build_yolo_split(ds, val_ratio=0.2, split_mode="block")
    assert (n_tr, n_va) == (24, 6)
    val_names = sorted(p.stem for p in (ds / "valid" / "images").glob("*.jpg"))
    assert val_names == [
        "vidA_f00080", "vidA_f00090",
        "vidB_f00080", "vidB_f00090",
        "vidC_f00080", "vidC_f00090",
    ]

    # 2. Group mode: video stems in train and valid must be completely disjoint
    _, n_tr_g, n_va_g = build_yolo_split(ds, val_ratio=0.33, split_mode="group")
    assert n_tr_g > 0 and n_va_g > 0
    tr_vids = {p.stem.split("_f")[0] for p in (ds / "train" / "images").glob("*.jpg")}
    va_vids = {p.stem.split("_f")[0] for p in (ds / "valid" / "images").glob("*.jpg")}
    assert tr_vids.isdisjoint(va_vids)


def test_mqtt_outbox_persists_fifo_across_reopen(tmp_path: Path) -> None:
    from axle_counter.mqtt_client import MqttOutbox

    db_path = tmp_path / "mqtt_outbox.db"
    outbox = MqttOutbox(db_path)
    id1 = outbox.enqueue("alstom/poc/axle-counter/camera-yolo/passages", '{"passage_id":"p1"}', qos=1)
    id2 = outbox.enqueue("alstom/poc/axle-counter/camera-yolo/passages", '{"passage_id":"p2"}', qos=1)
    assert outbox.count() == 2
    outbox.close()

    # Reopen (simulating reboot / power recovery)
    reopened = MqttOutbox(db_path)
    batch = reopened.peek_batch(limit=10)
    assert [m.id for m in batch] == [id1, id2]
    assert [m.payload for m in batch] == ['{"passage_id":"p1"}', '{"passage_id":"p2"}']
    reopened.delete(id1)
    assert reopened.count() == 1
    reopened.close()


def test_mqtt_publisher_offline_spool_and_flush_on_reconnect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import time

    from axle_counter.models import MqttConfig
    from axle_counter.mqtt_client import MqttPublisher

    class _FakePublishInfo:
        def __init__(self, rc: int = 0) -> None:
            self.rc = rc
            self._published = rc == 0

        def wait_for_publish(self, timeout: float | None = None) -> None:
            return None

        def is_published(self) -> bool:
            return self._published

    class _FakePahoClient:
        def __init__(self, client_id: str) -> None:
            self.client_id = client_id
            self.will: tuple | None = None
            self.auth: tuple | None = None
            self.tls_ca: str | None = None
            self.tls_insecure: bool = False
            self.published: list[tuple[str, dict, int, bool]] = []
            self.on_connect = None
            self.on_disconnect = None

        def will_set(self, topic: str, payload: str, qos: int = 0, retain: bool = False) -> None:
            self.will = (topic, json.loads(payload), qos, retain)

        def username_pw_set(self, username: str, password: str | None = None) -> None:
            self.auth = (username, password)

        def tls_set(self, ca_certs: str | None = None) -> None:
            self.tls_ca = ca_certs

        def tls_insecure_set(self, value: bool) -> None:
            self.tls_insecure = value

        def reconnect_delay_set(self, min_delay: int = 1, max_delay: int = 120) -> None:
            return None

        def connect_async(self, host: str, port: int, keepalive: int = 60) -> None:
            return None

        def loop_start(self) -> None:
            return None

        def loop_stop(self) -> None:
            return None

        def disconnect(self) -> None:
            return None

        def publish(self, topic: str, payload: str, qos: int = 0, retain: bool = False) -> _FakePublishInfo:
            self.published.append((topic, json.loads(payload), qos, retain))
            return _FakePublishInfo(rc=0)

    monkeypatch.setenv("AXLE_MQTT_USERNAME", "alstom-poc")
    monkeypatch.setenv("AXLE_MQTT_PASSWORD", "super-secret")

    fake_holder: dict[str, _FakePahoClient] = {}

    def _factory(cid: str) -> _FakePahoClient:
        c = _FakePahoClient(cid)
        fake_holder["client"] = c
        return c

    cfg = MqttConfig(
        enabled=True,
        broker_host="broker.internal",
        broker_port=8883,
        client_id="cam-track-01",
        technology="camera-yolo",
        topic_passages="alstom/poc/axle-counter/camera-yolo/passages",
        topic_health="alstom/poc/axle-counter/camera-yolo/health",
        outbox_db=str(tmp_path / "outbox.db"),
        tls_enabled=True,
        tls_ca_certs="/etc/ssl/alstom-ca.pem",
    )
    pub = MqttPublisher(cfg, client_factory=_factory)
    client = fake_holder["client"]

    # Verify LWT, env-var auth, and TLS configuration
    assert client.will is not None
    assert client.will[0] == "alstom/poc/axle-counter/camera-yolo/health"
    assert client.will[1]["client_id"] == "cam-track-01"
    assert client.will[1]["sensor_id"] == "cam-track-01"
    assert client.will[1]["technology"] == "camera-yolo"
    assert client.will[1]["status"] == "offline"
    assert client.will[1]["schema_version"] == "1.0"
    assert client.will[2] == 1
    assert client.will[3] is True
    assert client.auth == ("alstom-poc", "super-secret")
    assert client.tls_ca == "/etc/ssl/alstom-ca.pem"

    # Broker is offline initially -> 2 passages spool in SQLite outbox
    pub.publish_passage(PassageEvent("p1", "2026-02-22T09:00:00+00:00", 8, "L->R", "output/clips/p1.mp4"), ntp_synced=True)
    pub.publish_passage(PassageEvent("p2", "2026-02-22T09:05:00+00:00", 12, "R->L", "output/clips/p2.mp4"), ntp_synced=False)
    assert pub.outbox.count() == 2
    assert len(client.published) == 0

    # Simulate broker reconnect -> triggers automatic FIFO flush
    client.on_connect(client, None, None, 0, None)
    deadline = time.monotonic() + 2.0
    while pub.outbox.count() > 0 and time.monotonic() < deadline:
        time.sleep(0.02)

    assert pub.outbox.count() == 0
    assert len(client.published) == 2
    assert [p[1]["passage_id"] for p in client.published] == ["p1", "p2"]
    assert client.published[0][0] == "alstom/poc/axle-counter/camera-yolo/passages"
    assert client.published[0][1]["technology"] == "camera-yolo"
    assert client.published[0][1]["ntp_synced"] is True
    assert client.published[0][1]["clip_name"] == "p1.mp4"
    assert client.published[0][2] == 1  # QoS 1
    pub.close()


def test_watch_daemon_publishes_mqtt_and_filters_zero_axle(tmp_path: Path) -> None:
    import json

    from axle_counter.watch import run_watch

    src_video = tmp_path / "stream.mp4"
    generate_synthetic_clip(
        SynthTrainSpec(
            name="watch_mqtt",
            num_axles=6,
            direction="L->R",
            speed_px_per_frame=11.0,
            fps=30.0,
            timestamp_utc="2026-02-22T12:00:00+00:00",
        ),
        src_video,
    )

    class _StubMqtt:
        def __init__(self) -> None:
            self.passages: list[tuple[PassageEvent, bool | None]] = []
            self.healths: list[dict] = []

        def publish_passage(self, event: PassageEvent, *, ntp_synced: bool | None = None) -> int:
            self.passages.append((event, ntp_synced))
            return len(self.passages)

        def publish_health(self, payload: dict, *, retain: bool = True) -> bool:
            self.healths.append(payload)
            return True

        def status_dict(self) -> dict:
            return {"enabled": True, "connected": True, "queued_messages": 0, "broker": "stub:1883"}

    cfg = AppConfig()
    cfg.recorder.output_dir = str(tmp_path / "clips")
    cfg.counter.output_csv = str(tmp_path / "camera_passages.csv")
    cfg.counter.debug_video_dir = str(tmp_path / "debug")
    cfg.watch.heartbeat_file = str(tmp_path / "watch_heartbeat.json")
    cfg.mqtt.enabled = True

    stub = _StubMqtt()
    events = run_watch(cfg, source_uri=str(src_video), backend="classical", max_clips=1, save_debug_video=False, mqtt_publisher=stub)
    assert len(events) == 1
    assert events[0].axle_count == 6
    assert len(stub.passages) == 1
    assert stub.passages[0][0].axle_count == 6
    assert len(stub.healths) >= 2  # initial running + clip processed + final stopped

    hb = json.loads((tmp_path / "watch_heartbeat.json").read_text(encoding="utf-8"))
    assert hb["mqtt"]["enabled"] is True
    assert hb["mqtt"]["connected"] is True
    assert hb["mqtt"]["queued_messages"] == 0


class _MiniMqttBroker:
    """Minimal in-process MQTT 3.1.1 TCP broker for real paho-mqtt wire-protocol integration tests."""

    def __init__(self) -> None:
        self._sock = None
        self._thread = None
        self._clients: list = []
        self._running = False
        self.port = 0
        self.connects: list[dict] = []
        self.published: list[tuple[str, dict, int, bool]] = []

    @staticmethod
    def _recv_exact(conn, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                raise EOFError("socket closed")
            buf.extend(chunk)
        return bytes(buf)

    @classmethod
    def _recv_packet(cls, conn) -> tuple[int, int, bytes]:
        b0 = cls._recv_exact(conn, 1)[0]
        ptype = b0 >> 4
        flags = b0 & 0x0F
        mult = 1
        rem_len = 0
        while True:
            b = cls._recv_exact(conn, 1)[0]
            rem_len += (b & 0x7F) * mult
            if not (b & 0x80):
                break
            mult *= 128
        body = cls._recv_exact(conn, rem_len) if rem_len else b""
        return ptype, flags, body

    @staticmethod
    def _read_str(buf: bytes, offset: int) -> tuple[str, int]:
        slen = int.from_bytes(buf[offset : offset + 2], "big")
        start = offset + 2
        return buf[start : start + slen].decode("utf-8"), start + slen

    def _handle_client(self, conn) -> None:
        import json

        try:
            while self._running:
                ptype, flags, body = self._recv_packet(conn)
                if ptype == 1:  # CONNECT
                    _, off = self._read_str(body, 0)  # protocol name
                    off += 1  # protocol level
                    cflags = body[off]
                    off += 3  # connect flags + keepalive
                    cid, off = self._read_str(body, off)
                    will_topic = will_msg = None
                    if cflags & 0x04:
                        will_topic, off = self._read_str(body, off)
                        will_msg, off = self._read_str(body, off)
                    self.connects.append(
                        {
                            "client_id": cid,
                            "will_topic": will_topic,
                            "will_payload": json.loads(will_msg) if will_msg else None,
                        }
                    )
                    conn.sendall(b"\x20\x02\x00\x00")  # CONNACK accepted
                elif ptype == 3:  # PUBLISH
                    qos = (flags >> 1) & 0x03
                    retain = bool(flags & 0x01)
                    topic, off = self._read_str(body, 0)
                    if qos > 0:
                        pid = body[off : off + 2]
                        off += 2
                        conn.sendall(b"\x40\x02" + pid)  # PUBACK
                    payload = json.loads(body[off:].decode("utf-8"))
                    self.published.append((topic, payload, qos, retain))
                elif ptype == 12:  # PINGREQ
                    conn.sendall(b"\xd0\x00")  # PINGRESP
                elif ptype == 14:  # DISCONNECT
                    break
        except (EOFError, OSError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def start(self, port: int = 0) -> int:
        import socket
        import threading

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", port))
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self.port = self._sock.getsockname()[1]
        self._running = True

        def _accept_loop() -> None:
            while self._running and self._sock is not None:
                try:
                    conn, _ = self._sock.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                self._clients.append(conn)
                threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()

        self._thread = threading.Thread(target=_accept_loop, name="mini-mqtt-broker", daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        self._running = False
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        for c in list(self._clients):
            try:
                c.close()
            except OSError:
                pass
        self._clients.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None


def test_mqtt_real_tcp_end_to_end_and_reconnect_flush(tmp_path: Path) -> None:
    import time

    from axle_counter.models import MqttConfig
    from axle_counter.mqtt_client import MqttPublisher

    broker = _MiniMqttBroker()
    port = broker.start(0)
    try:
        # 1. End-to-end run_watch() with real paho-mqtt over TCP
        src_video = tmp_path / "real_tcp_stream.mp4"
        generate_synthetic_clip(
            SynthTrainSpec(
                name="tcp_e2e",
                num_axles=6,
                direction="L->R",
                speed_px_per_frame=12.0,
                timestamp_utc="2026-02-22T14:00:00+00:00",
            ),
            src_video,
        )
        cfg = AppConfig()
        cfg.recorder.output_dir = str(tmp_path / "clips")
        cfg.counter.output_csv = str(tmp_path / "camera_passages.csv")
        cfg.counter.debug_video_dir = str(tmp_path / "debug")
        cfg.watch.heartbeat_file = str(tmp_path / "watch_heartbeat.json")
        cfg.mqtt = MqttConfig(
            enabled=True,
            broker_host="127.0.0.1",
            broker_port=port,
            client_id="cam-tcp-test",
            technology="camera-yolo",
            topic_passages="alstom/poc/axle-counter/camera-yolo/passages",
            topic_health="alstom/poc/axle-counter/camera-yolo/health",
            outbox_db=str(tmp_path / "watch_outbox.db"),
        )

        events = run_watch(cfg, source_uri=str(src_video), backend="classical", max_clips=1, save_debug_video=False)
        assert len(events) == 1
        assert events[0].axle_count == 6

        # Verify LWT registered in real CONNECT packet and QoS 1 passage received over TCP
        assert len(broker.connects) >= 1
        assert broker.connects[0]["will_topic"] == "alstom/poc/axle-counter/camera-yolo/health"
        assert broker.connects[0]["will_payload"]["status"] == "offline"
        passages = [p for p in broker.published if p[0] == "alstom/poc/axle-counter/camera-yolo/passages"]
        assert len(passages) == 1
        assert passages[0][1]["axle_count"] == 6
        assert passages[0][1]["technology"] == "camera-yolo"
        assert passages[0][2] == 1  # QoS 1

        # 2. Simulate broker outage -> SQLite outbox spool -> broker restart -> real TCP reconnect & auto-flush
        broker.published.clear()
        pub_cfg = MqttConfig(
            enabled=True,
            broker_host="127.0.0.1",
            broker_port=port,
            client_id="cam-reconnect-test",
            outbox_db=str(tmp_path / "reconnect_outbox.db"),
        )
        pub = MqttPublisher(pub_cfg)
        pub.start()
        try:
            deadline = time.monotonic() + 3.0
            while not pub.is_connected and time.monotonic() < deadline:
                time.sleep(0.05)
            assert pub.is_connected

            # Drop the broker mid-session
            broker.stop()
            deadline = time.monotonic() + 3.0
            while pub.is_connected and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not pub.is_connected

            # Passage recorded while offline must spool safely in SQLite
            pub.publish_passage(
                PassageEvent("offline_p1", "2026-02-22T14:10:00+00:00", 10, "R->L", "output/clips/offline_p1.mp4"),
                ntp_synced=True,
            )
            assert pub.outbox.count() == 1

            # Restart broker on same port -> paho reconnects and flushes outbox automatically
            broker.start(port=port)
            deadline = time.monotonic() + 6.0
            while pub.outbox.count() > 0 and time.monotonic() < deadline:
                time.sleep(0.05)
            assert pub.outbox.count() == 0
            flushed = [p for p in broker.published if p[0] == pub_cfg.topic_passages]
            assert len(flushed) == 1
            assert flushed[0][1]["passage_id"] == "offline_p1"
            assert flushed[0][1]["axle_count"] == 10
            assert flushed[0][2] == 1
        finally:
            pub.close()
    finally:
        broker.stop()


def test_studio_field_mode_starts_without_datasets_and_injects_flag(tmp_path: Path) -> None:
    import json
    import threading
    from urllib.request import ProxyHandler, build_opener

    opener = build_opener(ProxyHandler({}))
    # Must start cleanly even when target_path does not exist (Raspberry Pi field box)
    server, initial_ds = create_labeler_server(tmp_path / "no_datasets_here", port=0, field_mode=True)
    assert initial_ds == ""
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with opener.open(f"{base}/") as r:
            html = r.read()
            assert r.status == 200
            assert b"window.__FIELD_MODE__ = true;" in html
        with opener.open(f"{base}/api/health") as r:
            health = json.loads(r.read().decode("utf-8"))
            assert "exists" in health
        with opener.open(f"{base}/api/roi/clips") as r:
            clips = json.loads(r.read().decode("utf-8"))
            assert "clips" in clips
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_doctor_checks_all_components_and_reports_verdict(tmp_path: Path) -> None:
    import json

    from axle_counter.doctor import doctor_to_json, format_doctor_report, run_doctor

    clip = tmp_path / "sample.mp4"
    generate_synthetic_clip(
        SynthTrainSpec(name="doc_test", num_axles=4, direction="L->R", speed_px_per_frame=12.0),
        clip,
    )
    fake_weights = tmp_path / "eu_wheel.pt"
    fake_weights.write_bytes(b"weights")

    broker = _MiniMqttBroker()
    port = broker.start(0)
    try:
        cfg = AppConfig()
        cfg.source.uri = str(clip)
        cfg.recorder.output_dir = str(tmp_path)
        cfg.counter.backend = "yolo"
        cfg.counter.yolo.weights = str(fake_weights)
        cfg.mqtt.enabled = True
        cfg.mqtt.broker_host = "127.0.0.1"
        cfg.mqtt.broker_port = port

        results = run_doctor(
            cfg,
            clock_fn=lambda: {"ntp_synced": True, "source": "stub", "detail": "ok"},
            disk_usage_fn=lambda _p: (100 * 1024**3, 40 * 1024**3, 60 * 1024**3),
        )
        statuses = {r.name: r.status for r in results}
        assert statuses["ROI & Counting Line"] == "PASS"
        assert statuses["Video / RTSP Source"] == "PASS"
        assert statuses["Detector / Weights"] == "PASS"
        assert statuses["NTP Clock Sync"] == "PASS"
        assert statuses["Disk Space"] == "PASS"
        assert statuses["MQTT Broker"] == "PASS"
        assert "READY FOR FIELD DEPLOYMENT" in format_doctor_report(results)
        assert json.loads(doctor_to_json(results))["ok"] is True

        # Missing weights + unreachable broker + unsynced NTP should fail cleanly
        broker.stop()
        bad_results = run_doctor(
            cfg,
            weights=str(tmp_path / "missing.pt"),
            skip_source=True,
            timeout_seconds=0.3,
            clock_fn=lambda: {"ntp_synced": False, "source": "stub", "detail": "unsynced"},
            disk_usage_fn=lambda _p: (100 * 1024**3, 92 * 1024**3, 8 * 1024**3),
        )
        bad_map = {r.name: r.status for r in bad_results}
        assert bad_map["Video / RTSP Source"] == "SKIP"
        assert bad_map["Detector / Weights"] == "FAIL"
        assert bad_map["NTP Clock Sync"] == "FAIL"
        assert bad_map["Disk Space"] == "FAIL"
        assert bad_map["MQTT Broker"] == "FAIL"
        assert "NOT READY" in format_doctor_report(bad_results)
        assert json.loads(doctor_to_json(bad_results))["ok"] is False
    finally:
        broker.stop()


def test_pydantic_schemas_validate_and_export_asyncapi(tmp_path: Path) -> None:
    import json

    import yaml
    from pydantic import ValidationError

    from axle_counter.schemas import MqttPassagePayload, export_schemas

    valid = MqttPassagePayload(
        sensor_id="els95-track-01",
        client_id="els95-track-01",
        technology="magnetic-els95",
        passage_id="m_001",
        timestamp_utc="2026-02-22T09:00:00+00:00",  # type: ignore[arg-type]
        axle_count=16,
        direction="R->L",
        backend="els95",
    )
    assert valid.axle_count == 16
    assert valid.technology == "magnetic-els95"

    # Negative axle count and unsupported technology must fail validation
    with pytest.raises(ValidationError):
        MqttPassagePayload(
            sensor_id="cam-01",
            client_id="cam-01",
            technology="camera-yolo",
            passage_id="p_bad",
            timestamp_utc="2026-02-22T09:00:00+00:00",  # type: ignore[arg-type]
            axle_count=-1,
        )
    with pytest.raises(ValidationError):
        MqttPassagePayload(
            sensor_id="cam-01",
            client_id="cam-01",
            technology="radar-unknown",  # type: ignore[arg-type]
            passage_id="p_bad",
            timestamp_utc="2026-02-22T09:00:00+00:00",  # type: ignore[arg-type]
            axle_count=4,
        )

    written = export_schemas(tmp_path / "schemas")
    assert len(written) == 3
    passage_schema = json.loads((tmp_path / "schemas" / "passage_event.schema.json").read_text(encoding="utf-8"))
    assert "axle_count" in passage_schema["properties"]
    assert "technology" in passage_schema["properties"]
    asyncapi = yaml.safe_load((tmp_path / "schemas" / "asyncapi.yaml").read_text(encoding="utf-8"))
    assert asyncapi["asyncapi"] == "3.0.0"
    assert "passages" in asyncapi["channels"]
    assert "health" in asyncapi["channels"]


def test_studio_fastapi_serves_openapi_and_swagger_docs(tmp_path: Path) -> None:
    import json
    import threading
    from urllib.request import ProxyHandler, build_opener

    opener = build_opener(ProxyHandler({}))
    server, _ = create_labeler_server(tmp_path / "no_ds", port=0, field_mode=True)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with opener.open(f"{base}/openapi.json") as r:
            spec = json.loads(r.read().decode("utf-8"))
        assert spec["openapi"].startswith("3.")
        assert spec["info"]["title"] == "Axle Counter Studio API"
        for expected_path in ("/api/health", "/api/audit", "/api/roi/save", "/api/labels"):
            assert expected_path in spec["paths"]

        with opener.open(f"{base}/docs") as r:
            docs_html = r.read()
            assert r.status == 200
            assert b"swagger-ui" in docs_html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_studio_ground_truth_save_and_read_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import threading
    from urllib.request import ProxyHandler, Request, build_opener

    monkeypatch.chdir(tmp_path)
    opener = build_opener(ProxyHandler({}))
    server, _ = create_labeler_server(tmp_path / "no_ds", port=0, field_mode=True)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        body = json.dumps(
            {
                "path": "output/clips/youtube/yt_04_5riaYNKJtu8.mp4",
                "expected_axles": 16,
                "expected_direction": "L->R",
                "roi": {"x_min": 0.05, "x_max": 0.95, "y_min": 0.4, "y_max": 0.75, "line_x": 0.5},
                "enabled": True,
            }
        ).encode("utf-8")
        req = Request(f"{base}/api/ground-truth/save", data=body, headers={"Content-Type": "application/json"}, method="POST")
        with opener.open(req) as r:
            saved = json.loads(r.read().decode("utf-8"))
        assert saved["ok"] is True
        assert saved["entry"]["expected_axles"] == 16

        with opener.open(f"{base}/api/ground-truth") as r:
            gt = json.loads(r.read().decode("utf-8"))
        entry = gt["by_path"]["output/clips/youtube/yt_04_5riaYNKJtu8.mp4"]
        assert entry["expected_axles"] == 16
        assert entry["expected_direction"] == "L->R"
        assert entry["enabled"] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_studio_train_status_idle_and_missing_yaml_guard(tmp_path: Path) -> None:
    import json
    import threading
    from urllib.error import HTTPError
    from urllib.request import ProxyHandler, Request, build_opener

    import cv2

    ds = tmp_path / "eu_ds"
    (ds / "raw_images").mkdir(parents=True)
    (ds / "raw_labels").mkdir(parents=True)
    cv2.imwrite(str(ds / "raw_images" / "f1.jpg"), np.zeros((120, 160, 3), dtype=np.uint8))

    opener = build_opener(ProxyHandler({}))
    server, _ = create_labeler_server(ds, port=0)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with opener.open(f"{base}/api/train/status") as r:
            st = json.loads(r.read().decode("utf-8"))
        assert st["status"] == "idle"

        # Starting train before data.yaml is built should return HTTP 400 with a clear message
        req = Request(
            f"{base}/api/train/start",
            data=json.dumps({"dataset": "eu_ds", "epochs": 5}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc_info:
            opener.open(req)
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_studio_blocks_path_traversal_outside_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import threading
    from urllib.error import HTTPError
    from urllib.parse import quote
    from urllib.request import ProxyHandler, build_opener

    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    outside_mp4 = tmp_path / "secret.mp4"
    outside_mp4.write_bytes(b"not-allowed")
    outside_csv = tmp_path / "secret.csv"
    outside_csv.write_text("passage_id,timestamp_utc,axle_count,direction\n", encoding="utf-8")

    opener = build_opener(ProxyHandler({}))
    server, _ = create_labeler_server(tmp_path / "no_ds", port=0, field_mode=True)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # /video must reject paths outside output/ with 403
        with pytest.raises(HTTPError) as e1:
            opener.open(f"{base}/video?path={quote('../secret.mp4')}")
        assert e1.value.code == 403

        # /api/roi/frame must reject paths outside output/ with 403
        with pytest.raises(HTTPError) as e2:
            opener.open(f"{base}/api/roi/frame?video={quote(str(outside_mp4))}&idx=0")
        assert e2.value.code == 403

        # /api/audit must reject CSV paths outside output/
        with opener.open(
            f"{base}/api/audit?camera_csv={quote(str(outside_csv))}&reference_csv={quote(str(outside_csv))}"
        ) as r:
            audit = json.loads(r.read().decode("utf-8"))
        assert audit["ok"] is False
        assert "output/" in audit["error"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_axle_rtsp_uri_env_override_and_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from axle_counter.models import redact_uri_credentials

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("source:\n  uri: output/synth/train_01.mp4\n", encoding="utf-8")

    monkeypatch.setenv("AXLE_RTSP_URI", "rtsp://admin:SuperSecret123@192.168.1.50:554/stream1")
    cfg = AppConfig.from_yaml(cfg_path)
    assert cfg.source.uri == "rtsp://admin:SuperSecret123@192.168.1.50:554/stream1"
    assert redact_uri_credentials(cfg.source.uri) == "rtsp://admin:***@192.168.1.50:554/stream1"
    assert redact_uri_credentials("output/clips/clip.mp4") == "output/clips/clip.mp4"


def test_studio_camera_config_save_redacts_password_and_tests_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import threading
    from urllib.request import ProxyHandler, Request, build_opener

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AXLE_RTSP_URI", raising=False)
    (tmp_path / "config.yaml").write_text("source:\n  uri: output/synth/train_01.mp4\n  fps: 30.0\n", encoding="utf-8")

    sample_clip = tmp_path / "cam_test.mp4"
    generate_synthetic_clip(
        SynthTrainSpec(name="cam_snap", num_axles=4, direction="L->R", speed_px_per_frame=12.0),
        sample_clip,
    )

    opener = build_opener(ProxyHandler({}))
    server, _ = create_labeler_server(tmp_path / "no_ds", port=0, field_mode=True)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # 1. Save RTSP credentials -> must store in .env.field, never in config.yaml, and redact response
        save_body = json.dumps(
            {
                "uri": "rtsp://192.168.1.50:554/stream1",
                "username": "alstom",
                "password": "TopSecretPassword",
                "fps": 60,
                "reconnect_delay_seconds": 3.0,
            }
        ).encode("utf-8")
        req = Request(f"{base}/api/camera/save", data=save_body, headers={"Content-Type": "application/json"}, method="POST")
        with opener.open(req) as r:
            saved = json.loads(r.read().decode("utf-8"))
        assert saved["ok"] is True
        assert "TopSecretPassword" not in saved["redacted_uri"]
        assert saved["redacted_uri"] == "rtsp://alstom:***@192.168.1.50:554/stream1"
        assert "TopSecretPassword" not in (tmp_path / "config.yaml").read_text(encoding="utf-8")
        assert "AXLE_RTSP_URI=rtsp://alstom:TopSecretPassword@192.168.1.50:554/stream1" in (
            tmp_path / ".env.field"
        ).read_text(encoding="utf-8")

        # 2. GET /api/camera/config must never expose raw password
        with opener.open(f"{base}/api/camera/config") as r:
            cfg_resp = json.loads(r.read().decode("utf-8"))
        assert cfg_resp["username"] == "alstom"
        assert cfg_resp["has_password"] is True
        assert "TopSecretPassword" not in json.dumps(cfg_resp)

        # 3. POST /api/camera/test grabs a real frame and returns base64 JPEG preview
        test_body = json.dumps({"uri": str(sample_clip)}).encode("utf-8")
        req_t = Request(f"{base}/api/camera/test", data=test_body, headers={"Content-Type": "application/json"}, method="POST")
        with opener.open(req_t) as r:
            test_resp = json.loads(r.read().decode("utf-8"))
        assert test_resp["ok"] is True
        assert test_resp["width"] == 640
        assert test_resp["snapshot_data_url"].startswith("data:image/jpeg;base64,")
    finally:
        monkeypatch.delenv("AXLE_RTSP_URI", raising=False)
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_studio_settings_doctor_mqtt_and_eval_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import threading
    from urllib.request import ProxyHandler, Request, build_opener

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AXLE_MQTT_USERNAME", raising=False)
    monkeypatch.delenv("AXLE_MQTT_PASSWORD", raising=False)
    (tmp_path / "config.yaml").write_text("source:\n  uri: output/synth/train_01.mp4\n", encoding="utf-8")

    opener = build_opener(ProxyHandler({}))
    server, _ = create_labeler_server(tmp_path / "no_ds", port=0, field_mode=True)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # 1. /api/doctor returns structured checks
        with opener.open(f"{base}/api/doctor?skip_source=true") as r:
            doc = json.loads(r.read().decode("utf-8"))
        assert "verdict" in doc and len(doc["checks"]) == 6

        # 2. /api/mqtt/save stores password only in .env.field and /api/mqtt/config redacts it
        mqtt_body = json.dumps(
            {
                "enabled": True,
                "broker_host": "mqtt.alstom.local",
                "broker_port": 8883,
                "client_id": "cam-01",
                "technology": "camera-yolo",
                "topic_passages": "alstom/poc/axle-counter/camera-yolo/passages",
                "topic_health": "alstom/poc/axle-counter/camera-yolo/health",
                "tls_enabled": True,
                "username": "poc_user",
                "password": "MqttSecretValue",
            }
        ).encode("utf-8")
        req = Request(f"{base}/api/mqtt/save", data=mqtt_body, headers={"Content-Type": "application/json"}, method="POST")
        with opener.open(req) as r:
            saved = json.loads(r.read().decode("utf-8"))
        assert saved["ok"] is True
        assert "MqttSecretValue" not in (tmp_path / "config.yaml").read_text(encoding="utf-8")
        assert "AXLE_MQTT_PASSWORD=MqttSecretValue" in (tmp_path / ".env.field").read_text(encoding="utf-8")

        with opener.open(f"{base}/api/mqtt/config") as r:
            mcfg = json.loads(r.read().decode("utf-8"))
        assert mcfg["username"] == "poc_user"
        assert mcfg["has_password"] is True
        assert "MqttSecretValue" not in json.dumps(mcfg)

        # 3. /api/eval/status returns idle cleanly before any run
        with opener.open(f"{base}/api/eval/status") as r:
            ev = json.loads(r.read().decode("utf-8"))
        assert ev["status"] == "idle"
    finally:
        monkeypatch.delenv("AXLE_MQTT_USERNAME", raising=False)
        monkeypatch.delenv("AXLE_MQTT_PASSWORD", raising=False)
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)









