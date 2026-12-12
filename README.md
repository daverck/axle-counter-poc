# Train Axle Counter POC (Camera + CV)

Low-cost, non-intrusive camera-based train axle counter designed as an auditable cross-check for Fiber Bragg Grating (FBG) axle-counting POCs.

## Architecture: Record-then-Process

1. **Ring-Buffer Motion Recorder (`recorder.py`)** — Keeps a rolling RAM buffer of frames from a PoE IP camera (RTSP), webcam, or video file. When motion enters the rail ROI, saves a UTC-timestamped `.mp4` clip (with pre-roll & post-roll) + `.json` metadata.
2. **Axle Counter (`counter.py`)** — Processes saved clips using either:
   - `yolo` *(recommended for real trains)*: Custom fine-tuned Ultralytics YOLO11n wheel detector (`.pt`, `.onnx`, or Raspberry Pi 5 `.ncnn`) paired with **ByteTrack** (`bytetrack.yaml`) and one-shot virtual line crossing.
   - `classical`: Zero-training OpenCV wheel-zone detector (fast baseline for synthetic tests).
   - Writes an annotated audit video (`output/debug/debug_*.mp4` with `#ID` wheel overlays) and appends results to `output/camera_passages.csv`.
3. **FBG Cross-Check Comparator (`compare.py`)** — Aligns `camera_passages.csv` against Alstom's `fbg_passages.csv` within a configurable time tolerance and flags any count mismatches with direct links to the audit clips.
4. **Browser Labeler & ROI Picker (`labeler.py`)** — Zero-dependency local web UIs for labeling wheels/axleboxes (`http://127.0.0.1:8765/`) and aiming the ROI & counting line (`http://127.0.0.1:8766/`).

## Prerequisites & Setup

* Install [`uv`](https://docs.astral.sh/uv/) (manages Python 3.11+ and `.venv` automatically).
* Clone the repo and sync dependencies:
  ```powershell
  git clone <YOUR_REPO_URL>
  cd axle-counter-poc
  uv sync
  ```
* **GPU note:** `pyproject.toml` pins `torch 2.6.x+cu124` for Pascal GPUs (GTX 1080, `sm_61`). On a non-NVIDIA laptop or Raspberry Pi, CPU inference and the browser labeler/ROI picker work automatically (for Raspberry Pi deployment, export to NCNN below so PyTorch isn't needed at runtime).

## Quickstart

```powershell
# 1. Run the full end-to-end synthetic demo (synth -> record -> count -> compare)
uv run axle-counter demo

# 2. Run automated tests
uv run pytest -v
```

## CLI Commands

```powershell
# Generate synthetic train videos + ground truth + mock FBG CSV
uv run axle-counter synth --out-dir output/synth --export-yolo-dataset

# Aim the rail ROI & counting line visually in the browser (saves to config.yaml)
uv run axle-counter roi-picker output/clips/4b079767-53ab-4330-9be2-8e6dbf0801ba.mp4

# Record motion-triggered clips from a PoE IP camera RTSP stream or video file
uv run axle-counter record --source "rtsp://user:pass@192.168.1.50:554/stream1"

# Unattended field daemon: record + background count + CSV + disk-space guard (>85% pruning)
uv run axle-counter watch --source "rtsp://user:pass@192.168.1.50:554/stream1" --backend yolo --weights models/eu_wheel_v2.pt

# Count axles in a clip or folder of clips (ByteTrack is enabled by default for YOLO)
uv run axle-counter count output/clips/4b079767-53ab-4330-9be2-8e6dbf0801ba.mp4 --backend yolo --weights models/eu_wheel_v2.pt --roi-y 0.45,0.75
uv run axle-counter count output/clips --backend yolo --weights models/eu_wheel_v2.pt --tracker bytetrack.yaml
uv run axle-counter count output/clips --backend classical

# Cross-check camera counts against Bragg fiber (FBG) counts
uv run axle-counter compare output/camera_passages.csv output/synth/fbg_passages.csv

# Benchmark model/tracker accuracy against hand-counted real clips (ground_truth_clips.yaml)
uv run axle-counter eval --weights models/eu_wheel_v2.pt --tracker bytetrack.yaml

# Extract frames, open 3-tab Studio (Labeler | ROI Picker | Audit), and train YOLO11n
uv run axle-counter extract-frames output/clips --out-dir datasets/eu_trains --per-video-max 20
uv run axle-counter studio datasets/eu_trains
uv run axle-counter train datasets/eu_trains/data.yaml --epochs 35 --batch 16 --workers 2 --device 0 --out-weights models/eu_wheel_v2.pt
```

## Expected `fbg_passages.csv` Schema

To cross-check against Alstom's Bragg fiber system (`axle-counter compare`), format the FBG export with these columns:

```csv
passage_id,timestamp_utc,axle_count,direction
fbg_01,2026-02-22T09:00:02+00:00,8,L->R
fbg_02,2026-02-22T09:05:02+00:00,12,R->L
```

Timestamps must be ISO-8601 UTC (`+00:00` or `Z`). Matching tolerance defaults to `15.0` seconds (`compare.tolerance_seconds` in `config.yaml`).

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

### 3. Open the Studio in your browser
```powershell
uv run axle-counter studio datasets\eu_trains
```
* **Drag empty:** draw box | **Shift+Drag (or `E`):** superpose box | **Drag handles:** resize | **Drag inside:** move
* **`Ctrl+Z` / `Z`:** undo | **`U`:** undo skip | **`H`:** only `train_wheel` | **`Space` / `D`:** save & next

### 4. Push updated labels back to Hugging Face
```powershell
$env:HF_HUB_DISABLE_XET = '1'
uv run --no-project --with huggingface_hub python -c "from huggingface_hub import HfApi; HfApi().upload_folder(folder_path='datasets/eu_trains', repo_id='serckdavid/axle-counter-eu-trains', repo_type='dataset', ignore_patterns=['train/**', 'valid/**', 'skipped/**', 'data_resolved.yaml', 'models/**'])"
```

## Deploying YOLO to Raspberry Pi 5 (NCNN Export)

Once you have fine-tuned a nano wheel detector (`models/eu_wheel_v2.pt`) on POC site frames:

```powershell
uv run python -c "from ultralytics import YOLO; YOLO('models/eu_wheel_v2.pt').export(format='ncnn', imgsz=640)"
```

Then point `counter.yolo.weights` in `config.yaml` to `models/eu_wheel_v2_ncnn_model`.

## Field Deployment Checklist (POC Site)

* **Shutter speed:** Lock camera manual exposure to **1/1000 s – 1/2000 s** to prevent wheel motion blur on fast trains.
* **Night / low-light:** Enable camera IR LEDs (or add an external 850 nm IR illuminator) if validating overnight passages.
* **Time sync:** Sync edge compute clock with NTP (or USB GPS / DS3231 RTC if offline) so UTC timestamps align with the Bragg fiber logger.
* **On-site aiming:** Record one test pass, run `uv run axle-counter roi-picker <clip.mp4>`, and save the ROI + counting line into `config.yaml`.
* **Auto-restart on Linux / Raspberry Pi:** Copy `deploy/axle-counter.service` to `/etc/systemd/system/`, adjust paths/user, and run `sudo systemctl enable --now axle-counter`.
