# Train Axle Counter POC (Camera + CV)

Low-cost, non-intrusive camera-based train axle counter designed as an auditable cross-check for Alstom's Fiber Bragg Grating (FBG) axle-counting POCs (and ready to merge with a local magnetic head such as ELS-95/96).

## Architecture: Record-then-Process

1. **Ring-Buffer Motion Recorder (`recorder.py`)** — Keeps a rolling RAM buffer of frames from a PoE IP camera (RTSP), webcam, or video file. When motion enters the rail ROI, saves a UTC-timestamped `.mp4` clip (with pre-roll & post-roll) + `.json` metadata (including OS NTP clock-sync health).
2. **Axle Counter (`counter.py`)** — Processes saved clips using either:
   - `yolo` *(recommended for real trains)*: Custom fine-tuned Ultralytics YOLO11n wheel detector (`.pt`, `.onnx`, or Raspberry Pi 5 `.ncnn`) paired with **ByteTrack** (`bytetrack.yaml`) and dual-line hysteresis (`±16 px`) virtual line crossing.
   - `classical`: Zero-training OpenCV wheel-zone detector (fast baseline for synthetic tests).
   - Writes an annotated audit video (`output/debug/debug_*.mp4` with `#ID` wheel overlays & hysteresis band) and appends results (including `technology` and `sensor_id`) to `output/camera_passages.csv`.
3. **Unattended Field Daemon & Resilient MQTT (`watch.py`, `mqtt_client.py`, `schemas.py`)** — Combines continuous recording, background axle counting, >85% disk-space pruning, `output/watch_heartbeat.json`, and optional **Pydantic-validated MQTT publishing** (`paho-mqtt`, QoS 1, Last Will & Testament, TLS, env-var auth, and a crash-safe SQLite store-and-forward outbox in `output/mqtt_outbox.db`).
4. **4-Tab React Studio + FastAPI Backend (`web/` → `src/axle_counter/static/`, served by `studio_api.py`)** — Unified FastAPI + Uvicorn web app (`http://127.0.0.1:8765/`) with:
   - **Labeler (`/`)**: Multi-dataset YOLO wheel editor, live **Build Train/Val Split** progress bar (`block`/`random`/`group`), and **Train YOLO Model** card with live epoch progress bar.
   - **ROI Picker (`/roi`)**: Visual cyan ROI box, draggable yellow counting line, and orange `±hysteresis_px` buffer saved to `config.yaml`.
   - **Ground Truth (`/ground-truth`)**: Slow-motion video counter (`0.1×`–`4×` speed input + presets), editable axle stepper (`Space` = `+1`), live ROI + hysteresis overlay, automatic H.264 browser transcoding (`imageio-ffmpeg`), and direct save to `ground_truth_clips.yaml`.
   - **Audit Report (`/audit`)**: Sensor-neutral Camera vs. Magnetic Head / Reference CSV cross-check with `Δ` mismatch badges, CSV autocomplete, 5s live field health polling, and inline HTTP 206 video playback.
   - **Live OpenAPI (`/docs`, `/openapi.json`)**: Automatic Swagger UI and OpenAPI 3.1 schema for all REST endpoints.
   - Pre-built into `src/axle_counter/static/` so the Raspberry Pi needs **zero** Node.js or pnpm at runtime.
5. **On-Site Diagnostics (`doctor.py`)** — Single pre-flight command (`axle-counter doctor`) verifying ROI bounds, RTSP/video source, YOLO weights, OS NTP sync, disk usage, and MQTT broker reachability.

## Prerequisites & Setup

* Install [`uv`](https://docs.astral.sh/uv/) (manages Python 3.11+ and `.venv` automatically).
* Clone the repo and sync dependencies:
  ```powershell
  git clone https://github.com/daverck/axle-counter-poc.git
  cd axle-counter-poc
  uv sync
  ```
* **GPU note:** `pyproject.toml` pins `torch 2.6.x+cu124` for Pascal GPUs (GTX 1080, `sm_61`). On a non-NVIDIA laptop or Raspberry Pi, CPU inference and the Studio work automatically (for Raspberry Pi deployment, export to NCNN below).

## Quickstart & Quality Checks

```powershell
# 1. Run the full end-to-end synthetic demo (synth -> record -> count -> compare)
uv run axle-counter demo

# 2. Run automated tests (29 tests: pipeline, real-TCP MQTT, FastAPI/OpenAPI, path security, doctor)
uv run pytest -v

# 3. Lint Python code (ruff)
uv run ruff check src/ tests/

# 4. Frontend development / rebuild (only needed when editing web/)
cd web
pnpm install
pnpm lint
pnpm build   # outputs to src/axle_counter/static/
pnpm dev     # optional hot-reload dev server proxied to :8765
```

## CLI Commands

```powershell
# Generate synthetic train videos + ground truth + mock reference CSV
uv run axle-counter synth --out-dir output/synth --export-yolo-dataset

# Launch the 4-tab Studio (Labeler | ROI Picker | Ground Truth | Audit Report | /docs)
uv run axle-counter studio datasets/eu_trains

# Launch headless Raspberry Pi Field Mode (ROI Picker | Audit Report only, no datasets/ needed)
uv run axle-counter studio --field-mode --host 0.0.0.0

# Standalone ROI Picker on a specific clip (saves to config.yaml)
uv run axle-counter roi-picker output/clips/4b079767-53ab-4330-9be2-8e6dbf0801ba.mp4

# Record motion-triggered clips from a PoE IP camera RTSP stream or video file
uv run axle-counter record --source "rtsp://user:pass@192.168.1.50:554/stream1"

# Unattended field daemon: record + background count + CSV + disk guard + optional MQTT
uv run axle-counter watch --backend yolo --weights models/eu_wheel_v2.pt

# On-site pre-flight check (ROI, RTSP stream, YOLO weights, NTP clock, disk space, MQTT broker)
uv run axle-counter doctor --backend yolo --weights models/eu_wheel_v2.pt

# Count axles in a clip or folder of clips (ByteTrack is enabled by default for YOLO)
uv run axle-counter count output/clips/4b079767-53ab-4330-9be2-8e6dbf0801ba.mp4 --backend yolo --weights models/eu_wheel_v2.pt --roi-y 0.45,0.75
uv run axle-counter count output/clips --backend yolo --weights models/eu_wheel_v2.pt --tracker bytetrack.yaml
uv run axle-counter count output/clips --backend classical

# Cross-check camera counts against a reference sensor CSV (e.g. magnetic head or exported FBG log)
uv run axle-counter compare output/camera_passages.csv output/magnetic_passages.csv

# Benchmark model/tracker accuracy against hand-counted clips (ground_truth_clips.yaml)
uv run axle-counter eval --weights models/eu_wheel_v2.pt --tracker bytetrack.yaml

# Export Pydantic JSON Schemas + AsyncAPI 3.0 MQTT contract into schemas/
uv run axle-counter export-schemas

# Extract frames, build leak-free train/val split (block/group/random), and train YOLO11n via CLI
uv run axle-counter extract-frames output/clips --out-dir datasets/eu_trains --per-video-max 20
uv run axle-counter studio datasets/eu_trains --split-only --split-mode block
uv run axle-counter train datasets/eu_trains/data.yaml --epochs 35 --batch 16 --workers 2 --device 0 --out-weights models/eu_wheel_v3.pt
```

## MQTT Telemetry, Schemas & Security

Configured under `mqtt:` in `config.yaml` (disabled by default: `enabled: false`):

* **Topics (technology-namespaced):**
  * Passages (QoS 1): `alstom/poc/axle-counter/camera-yolo/passages`
  * Health & LWT (retained `"offline"` on unexpected drop): `alstom/poc/axle-counter/camera-yolo/health`
* **Machine-readable contracts (`schemas/`):** Generated via `uv run axle-counter export-schemas` from Pydantic v2 models (`schemas/passage_event.schema.json`, `schemas/health_event.schema.json`, `schemas/asyncapi.yaml`) to share with Alstom's backend team.
* **Offline resilience:** Every passage is written to `output/camera_passages.csv` first, then spooled into a WAL-mode SQLite outbox (`output/mqtt_outbox.db`) and flushed in FIFO order on reconnect. Zero-axle false motion triggers are skipped on MQTT by default (`publish_zero_axle: false`). Video `.mp4` clips remain stored locally and are referenced by `clip_name`.
* **Security & environment variables:**
  * `AXLE_MQTT_USERNAME` / `AXLE_MQTT_PASSWORD` — MQTT broker credentials (never stored in `config.yaml`).
  * `AXLE_RTSP_URI` — Overrides `source.uri` from the environment; embedded RTSP passwords are automatically redacted (`***`) in `watch` and `doctor` logs.
  * Studio file endpoints (`/video`, `/api/roi/*`, `/api/audit`) are strictly sandboxed inside `output/` to prevent path traversal.
  * For remote Raspberry Pi access on a shared LAN, prefer keeping `--host 127.0.0.1` behind an SSH tunnel (`ssh -L 8765:127.0.0.1:8765 pi@<ip>`).
* **Local test with Docker Mosquitto:**
  ```powershell
  # Terminal 1: start local broker
  docker run --rm --name mqtt-test -p 1883:1883 eclipse-mosquitto:2 mosquitto -c /mosquitto-no-auth.conf
  # Terminal 2: subscribe
  docker exec -it mqtt-test mosquitto_sub -t "alstom/poc/axle-counter/#" -v
  # Terminal 3: set mqtt.enabled: true in config.yaml, then run watch
  uv run axle-counter watch --source output/synth/train_01.mp4 --max-clips 1
  ```

## Expected Reference CSV Schema

For `axle-counter compare` or the Studio `/audit` tab (Camera vs. Magnetic Head / exported FBG CSV):

```csv
passage_id,timestamp_utc,axle_count,direction
ref_01,2026-02-22T09:00:02+00:00,8,L->R
ref_02,2026-02-22T09:05:02+00:00,12,R->L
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
Press **`?`** inside the Studio anytime to open the keyboard shortcuts dialog.

### 4. Push updated labels back to Hugging Face
```powershell
$env:HF_HUB_DISABLE_XET = '1'
uv run --no-project --with huggingface_hub python -c "from huggingface_hub import HfApi; HfApi().upload_folder(folder_path='datasets/eu_trains', repo_id='serckdavid/axle-counter-eu-trains', repo_type='dataset', ignore_patterns=['train/**', 'valid/**', 'skipped/**', 'data_resolved.yaml', 'models/**'])"
```

## Deploying YOLO to Raspberry Pi 5 (NCNN Export)

Once you have fine-tuned a nano wheel detector (`models/eu_wheel_v3.pt`) on POC site frames:

```powershell
uv run python -c "from ultralytics import YOLO; YOLO('models/eu_wheel_v3.pt').export(format='ncnn', imgsz=640)"
```

Then point `counter.yolo.weights` in `config.yaml` to `models/eu_wheel_v3_ncnn_model`.

## Field Deployment Checklist (POC Site)

* **Pre-flight:** Run `uv run axle-counter doctor` to verify RTSP stream, weights, NTP sync, disk space, and MQTT broker.
* **Shutter speed:** Lock camera manual exposure to **1/1000 s – 1/2000 s** to prevent wheel motion blur on fast trains.
* **Night / low-light:** Enable camera IR LEDs (or add an external 850 nm IR illuminator) if validating overnight passages.
* **Time sync:** Sync edge compute clock with NTP (or USB GPS / DS3231 RTC if offline) so UTC timestamps align with Alstom's backend (verified automatically in `watch_heartbeat.json` and `/audit`).
* **On-site aiming:** Record one test pass, open `/roi` in the Studio (`--field-mode`), and save the ROI + counting line into `config.yaml`.
* **Auto-restart on Linux / Raspberry Pi:** Run `sudo bash deploy/install_service.sh` (auto-detects user, repo path, and `uv` binary to install `deploy/axle-counter.service`).
