# Train Axle Counter POC (Camera + CV)

Low-cost, non-intrusive camera-based train axle counter designed as an auditable cross-check for Fiber Bragg Grating (FBG) axle-counting POCs.

## Architecture: Record-then-Process

1. **Ring-Buffer Motion Recorder (`recorder.py`)** — Keeps a rolling RAM buffer of frames from a PoE IP camera (RTSP), webcam, or video file. When motion enters the rail ROI, saves a UTC-timestamped `.mp4` clip (with pre-roll & post-roll) + `.json` metadata.
2. **Axle Counter (`counter.py`)** — Processes saved clips using either:
   - `classical`: Zero-training OpenCV wheel-zone detector + virtual line-crossing tracker (works out of the box).
   - `yolo`: Ultralytics YOLO detector supporting custom wheel models (`.pt`, `.onnx`, Raspberry Pi `.ncnn`) and zero-shot **YOLO-World** (`yolov8s-worldv2.pt`).
   - Writes an annotated debug video (`output/debug/debug_*.mp4`) for manual visual auditing and appends results to `output/camera_passages.csv`.
3. **FBG Cross-Check Comparator (`compare.py`)** — Aligns `camera_passages.csv` against Alstom's `fbg_passages.csv` within a configurable time tolerance and flags any count mismatches with direct links to the audit clips.

## Quickstart

```powershell
# 1. Run the full end-to-end demo (synthetic train -> record -> count -> compare)
uv run axle-counter demo

# 2. Run automated tests
uv run pytest -v
```

## CLI Commands

```powershell
# Generate synthetic train videos + ground truth + mock FBG CSV (optionally export YOLO labels)
uv run axle-counter synth --out-dir output/synth --export-yolo-dataset

# Record motion-triggered clips from a PoE IP camera RTSP stream or video file
uv run axle-counter record --source "rtsp://user:pass@192.168.1.50:554/stream1"

# Count axles in a clip or folder of clips
uv run axle-counter count output/clips --backend classical
uv run axle-counter count output/clips --backend yolo --weights yolov8s-worldv2.pt

# Cross-check camera counts against Bragg fiber counts
uv run axle-counter compare output/camera_passages.csv output/synth/fbg_passages.csv
```

## Deploying YOLO to Raspberry Pi 5 (NCNN Export)

Once you have fine-tuned a nano wheel detector (`models/wheel_yolo11n.pt`) on POC site frames:

```powershell
uv run python -c "from ultralytics import YOLO; YOLO('models/wheel_yolo11n.pt').export(format='ncnn', imgsz=640)"
```

Then point `counter.yolo.weights` in `config.yaml` to `models/wheel_yolo11n_ncnn_model`.
