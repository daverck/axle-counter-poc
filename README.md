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

# Extract frames, label in browser, and train a custom YOLO11n wheel detector
uv run axle-counter extract-frames output/clips --out-dir datasets/eu_trains --per-video-max 20
uv run axle-counter label datasets/eu_trains
uv run axle-counter train datasets/eu_trains/data.yaml --epochs 35 --batch 16 --workers 2 --device 0 --out-weights models/eu_wheel_v2.pt
```

## Syncing the Dataset Across Machines (Private Hugging Face Repo)

The `eu_trains` dataset and `models/eu_wheel_v2.pt` are hosted in a private Hugging Face Dataset repo (`serckdavid/axle-counter-eu-trains`) so the GitHub code repo stays lightweight.

### 1. One-time login (per machine)
```powershell
uv run --no-project --with huggingface_hub hf auth login
```

### 2. Pull dataset & model (e.g. on a laptop after `git clone`)
```powershell
$env:HF_HUB_DISABLE_XET = '1'
uv run --no-project --with huggingface_hub python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='serckdavid/axle-counter-eu-trains', repo_type='dataset', local_dir='datasets/eu_trains')"
```

### 3. Label in the browser
```powershell
uv run axle-counter label datasets\eu_trains
```
* **Drag empty:** draw box | **Shift+Drag (or `E`):** superpose box | **Drag handles:** resize | **Drag inside:** move
* **`Ctrl+Z` / `Z`:** undo | **`U`:** undo skip | **`H`:** only `train_wheel` | **`Space` / `D`:** save & next

### 4. Push updated labels back to Hugging Face
```powershell
$env:HF_HUB_DISABLE_XET = '1'
uv run --no-project --with huggingface_hub python -c "from huggingface_hub import HfApi; HfApi().upload_folder(folder_path='datasets/eu_trains', repo_id='serckdavid/axle-counter-eu-trains', repo_type='dataset', ignore_patterns=['train/**', 'valid/**', 'skipped/**', 'data_resolved.yaml', 'models/**'])"
```

## Deploying YOLO to Raspberry Pi 5 (NCNN Export)

Once you have fine-tuned a nano wheel detector (`models/wheel_yolo11n.pt`) on POC site frames:

```powershell
uv run python -c "from ultralytics import YOLO; YOLO('models/wheel_yolo11n.pt').export(format='ncnn', imgsz=640)"
```

Then point `counter.yolo.weights` in `config.yaml` to `models/wheel_yolo11n_ncnn_model`.
