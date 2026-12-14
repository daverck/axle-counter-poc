# AGENTS.md — Context for AI Coding Agents

## Project Overview
This repository (`axle-counter-poc`, GitHub remote `https://github.com/daverck/axle-counter-poc.git`) is a **6-week Alstom internship POC** (Jan 25 – Mar 5; POC site hardware installation on **Feb 22**) to build a low-cost, non-intrusive, auditable **camera-based train axle counter** that cross-checks Alstom's **Fiber Bragg Grating (FBG)** optical axle-counting system (with MQTT output to Alstom's backend, and ready to later merge a local **ELS-95/96 magnetic head** sensor).

- **Architecture split with Alstom:** Alstom's own backend handles the FBG data and final FBG comparison. This edge box runs the camera-YOLO counter (and potentially a magnetic head later), keeps local audit clips + CSVs, and publishes Pydantic-validated passage/health events over MQTT.
- **User hardware:** PoE injector + 24V/230V PSU, Raspberry Pi 3B (target POC compute: Raspberry Pi 5 or Intel N100 mini-PC), desktop with **NVIDIA GeForce GTX 1080 (8 GB VRAM, Pascal `sm_61`)**.

---

## Architecture: Record-then-Process
1. **Ring-Buffer Motion Recorder (`src/axle_counter/recorder.py`):** Buffers RTSP/webcam/MP4 frames in RAM, triggers on ROI motion, saves UTC-timestamped `.mp4` clips + sidecar `.json` metadata (with cross-platform OS NTP sync status via `get_clock_sync_status()`). Supports `AXLE_RTSP_URI` env override and credential redaction (`redact_uri_credentials`).
2. **Axle Counter (`src/axle_counter/counter.py`):**
   - `ClassicalWheelDetector`: Zero-training OpenCV baseline (synthetic trains).
   - `YoloWheelDetector`: Ultralytics YOLO (`.pt`, `.onnx`, or Raspberry Pi 5 `.ncnn`) using **ByteTrack** (`model.track(..., tracker="bytetrack.yaml", persist=True)`, `lap>=0.5.12`) + `LineCrossingTracker` with **dual-line hysteresis** (`hysteresis_px: 16`), persistent track IDs, direction `L->R` / `R->L`, and automatic tracker reset between clips.
   - Outputs `output/camera_passages.csv` (including `technology` and `sensor_id`) and annotated audit videos (`output/debug/debug_*.mp4`).
3. **Unattended Field Daemon, MQTT & Contracts (`watch.py`, `mqtt_client.py`, `schemas.py`, `doctor.py`):**
   - `axle-counter watch`: Continuous motion-triggered recording + background counting worker thread + >85% disk-space guard (`enforce_disk_guard`) + `output/watch_heartbeat.json` + Linux installer (`deploy/install_service.sh`, `deploy/axle-counter.service`).
   - Optional resilient MQTT (`paho-mqtt>=2.1.0`, disabled by default): technology-namespaced topics (`alstom/poc/axle-counter/camera-yolo/passages` and `.../health`), QoS 1, retained LWT (`"offline"`), WAL-mode SQLite store-and-forward outbox (`output/mqtt_outbox.db`), TLS, and env-var credentials (`AXLE_MQTT_USERNAME`, `AXLE_MQTT_PASSWORD`). Skips 0-axle clips by default (`publish_zero_axle: false`).
   - Pydantic v2 contracts (`schemas.py`) + `axle-counter export-schemas` generating `schemas/passage_event.schema.json`, `schemas/health_event.schema.json`, and `schemas/asyncapi.yaml` (AsyncAPI 3.0.0).
   - `axle-counter doctor`: Pre-flight check for ROI, RTSP/video, YOLO weights, NTP clock sync, disk space, and MQTT broker reachability.
4. **4-Tab React Studio + FastAPI Server (`web/` → `src/axle_counter/static/`, served by `studio_api.py` & re-exported in `labeler.py`):**
   - Built with **React 19 + Vite + TypeScript + lightweight CSS** (`pnpm build` outputs to `src/axle_counter/static/` so Raspberry Pi needs zero Node.js/pnpm).
   - Served by **FastAPI + Uvicorn** with automatic OpenAPI 3.1 (`/openapi.json`) and Swagger UI (`/docs`).
   - Tabs: **Labeler** (`/` — box editor, live Split progress bar, live Train YOLO Model progress bar), **ROI Picker** (`/roi`), **Ground Truth** (`/ground-truth` — slow-motion `0.1×`–`4×` counter, editable stepper, live ROI/hysteresis overlay, saves to `ground_truth_clips.yaml`), and **Audit Report** (`/audit` — sensor-neutral Camera vs. Magnetic/Reference CSV, `Δ` column, CSV autocomplete, 5s live field health).
   - Supports `--field-mode --host 0.0.0.0 --no-browser` for headless Raspberry Pi (hides Labeler & Ground Truth tabs, skips dataset discovery, opens on `/audit`).
   - Security: `/video`, `/api/roi/*`, and `/api/audit` are strictly sandboxed inside `output/`; `/video` auto-transcodes OpenCV `FMP4`/`mp4v` clips to H.264 (`output/.web_cache/`) via `imageio-ffmpeg` for browser playback.
   - **Note:** OpenCV `cv2.imshow` HighGUI did not open visibly on the user's Windows setup; keep all interactive tools browser-based. Do **not** re-add the removed `label` CLI alias or CLI `--html` export.
5. **Comparator, Benchmark & Synthetic Generator (`compare.py`, `eval.py`, `synth.py`):** Timestamp-aligned CSV comparator, real-clip `axle-counter eval` benchmark (`ground_truth_clips.yaml`), and synthetic train video suite (`axle-counter demo`).

---

## Key Empirical Findings (Do Not Repeat Dead Ends)
- **Zero-shot `YOLO-World` (`yolov8s-worldv2.pt`) returns 0 detections** on real European shrouded passenger bogies (e.g., Belgian SNCB Desiro ML).
- **Public Roboflow datasets (`train_wheels`, `bogie_type_v2`) failed to generalize** because they are macro close-ups.
- **Custom fine-tuned `yolo11n` on `datasets/eu_trains` (single class `0: train_wheel`) works very well:**
  - `models/eu_wheel_v2.pt` achieved **94.7% recall, 93.1% mAP50, `2.2 ms`/frame** on GTX 1080 (`5.5 MB`), scoring **EXACT 6 / 6 axles (`R->L`)** on the real Belgian SNCB Desiro clip.
- **Scene-cut scan on `output/clips/youtube/`:** All 11 trimmed clips (`yt_02`–`yt_11`) are clean single shots suitable for `ground_truth_clips.yaml`; only the untrimmed 31-minute `yt_01_DKwXHoYX7ts.mp4` has cuts.
- **Copyright note:** External YouTube clips in `datasets/eu_trains/SOURCES.md` are strictly for offline POC prototyping. Retrain exclusively on Alstom-owned / self-recorded footage for site handover.

---

## Environment, Tooling & Windows Quirks
- **Package manager & Python lint:** `uv` (`uv run pytest -v`, `uv run ruff check src/ tests/`, `uv run axle-counter ...`).
- **Frontend build & lint:** Node 24+ & `pnpm` in `web/` (`pnpm lint`, `pnpm build`). Always rebuild `src/axle_counter/static/` when editing `web/src/`.
- **Windows Python 3.13 + Uvicorn:** `studio_api.py` passes `loop_factory=asyncio.SelectorEventLoop` to `asyncio.run()` on `win32` to avoid `ProactorEventLoop` `WinError 10054` spam when browsers abort HTTP 206 video ranges.
- **PyTorch / GTX 1080 (`pyproject.toml`):** Pinned to `torch>=2.6.0,<2.7.0` (`cu124` index) because **GTX 1080 is Pascal (`sm_61`)**.
- **Hugging Face dataset sync (private repo):** `serckdavid/axle-counter-eu-trains`. Use `uv run --no-project --with huggingface_hub` and `$env:HF_HUB_DISABLE_XET = '1'` on Windows.

---

## Current Status & Next Priorities
- **Tests:** `uv run pytest -v` (**29 / 29 tests passing**, including real-TCP MQTT 3.1.1 reconnect/flush, FastAPI `/openapi.json` & `/docs`, Ground Truth API, Train API, path-traversal security, `AXLE_RTSP_URI`, and `doctor`).
- **Dataset:** All **621 / 621** frames in `datasets/eu_trains/raw_images/` are hand-reviewed and ready for a leak-free `--split-mode block` split and `models/eu_wheel_v3.pt` training.
- **Next steps:**
  1. Build the `block` split and train `models/eu_wheel_v3.pt` (via Studio UI or CLI) and sync to Hugging Face.
  2. Hand-count 5–6 clean clips (`yt_02`–`yt_11`) in the `/ground-truth` tab and run `uv run axle-counter eval --weights models/eu_wheel_v3.pt`.
  3. Export `models/eu_wheel_v3.pt` to **NCNN** for Raspberry Pi 5 and run a Linux/Pi dry run (`doctor` + `watch` + `studio --field-mode`).
