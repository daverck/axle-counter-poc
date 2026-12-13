# AGENTS.md — Context for AI Coding Agents

## Project Overview
This repository (`axle-counter-poc`) is a **6-week Alstom internship POC** (Jan 25 – Mar 5; POC site hardware installation on **Feb 22**) to build a low-cost, non-intrusive, auditable **camera-based train axle counter** that cross-checks Alstom's **Fiber Bragg Grating (FBG)** optical axle-counting system.

- **Why camera instead of ELS-95/96 magnetic head:** Alstom's ELS-95/96 are SIL-4 rail-mounted systems costing several thousand euros with long internal lead times and rail-clamping/vital-protocol overhead. A PoE IP camera + edge compute (~€300–€450) ships fast, installs trackside without touching the rail, and records **auditable video clips** whenever FBG and camera counts disagree.
- **User hardware:** PoE injector + 24V/230V PSU, Raspberry Pi 3B (target POC compute: Raspberry Pi 5 or Intel N100 mini-PC), desktop with **NVIDIA GeForce GTX 1080 (8 GB VRAM, Pascal `sm_61`)**.

---

## Architecture: Record-then-Process
1. **Ring-Buffer Motion Recorder (`src/axle_counter/recorder.py`):** Buffers RTSP/webcam/MP4 frames in RAM, triggers on ROI motion, saves UTC-timestamped `.mp4` clips + sidecar `.json` metadata (with cross-platform OS NTP sync status via `get_clock_sync_status()`).
2. **Axle Counter (`src/axle_counter/counter.py`):**
   - `ClassicalWheelDetector`: Zero-training OpenCV baseline (works on synthetic trains; struggles on real shrouded bogies).
   - `YoloWheelDetector`: Ultralytics YOLO (`.pt`, `.onnx`, or Raspberry Pi 5 `.ncnn`) using **ByteTrack** (`model.track(..., tracker="bytetrack.yaml", persist=True)`, `lap>=0.5.12`) + `LineCrossingTracker` with **dual-line hysteresis** (`hysteresis_px: 16`), persistent track IDs, direction `L->R` / `R->L`, and automatic tracker reset between clips.
   - Outputs `output/camera_passages.csv` and annotated audit videos (`output/debug/debug_*.mp4` with `#ID` overlays and orange hysteresis lines).
3. **Unattended Field Daemon & MQTT Telemetry (`src/axle_counter/watch.py`, `src/axle_counter/mqtt_client.py`):**
   - `axle-counter watch`: Continuous motion-triggered recording + background counting worker thread + >85% disk-space guard (`enforce_disk_guard`) + `output/watch_heartbeat.json` + Linux installer (`deploy/install_service.sh`, `deploy/axle-counter.service`).
   - Optional resilient MQTT (`paho-mqtt>=2.1.0`, disabled by default): technology-namespaced topics (`alstom/poc/axle-counter/camera-yolo/passages` and `.../health`), QoS 1, retained LWT (`"offline"`), WAL-mode SQLite store-and-forward outbox (`output/mqtt_outbox.db`), TLS, and env-var credentials (`AXLE_MQTT_USERNAME`, `AXLE_MQTT_PASSWORD`). Skips 0-axle clips by default (`publish_zero_axle: false`).
4. **FBG Cross-Check Comparator & Real-Clip Benchmark (`src/axle_counter/compare.py`, `src/axle_counter/eval.py`):**
   - `compare.py` matches `camera_passages.csv` vs. Alstom's `fbg_passages.csv` within `tolerance_seconds`.
   - `eval.py` benchmarks model/tracker accuracy against `ground_truth_clips.yaml` (`axle-counter eval`).
5. **3-Tab React Studio (`web/` → `src/axle_counter/static/`, served by `src/axle_counter/labeler.py`):**
   - Built with **React 19 + Vite + TypeScript + lightweight CSS** (`pnpm build` outputs to `src/axle_counter/static/` so Python serves pre-built static assets with zero Node.js needed on Raspberry Pi).
   - `uv run axle-counter studio` (`http://127.0.0.1:8765/`) serves **Labeler** (`/`), **ROI Picker** (`/roi`), and **Audit Report + Live Field Health Bar** (`/audit`). Standalone `axle-counter roi-picker <clip>` also serves the same React bundle on port `8766`.
   - **Note:** OpenCV `cv2.imshow` HighGUI did not open visibly on the user's Windows setup; keep all interactive tools browser-based. Do **not** re-add the removed `label` CLI alias or CLI `--html` export (user explicitly prefers `studio` and web-only `/audit`).
   - Audited with Chrome DevTools Lighthouse: **100 / 100 / 100 / 100** across all 3 views.
6. **Synthetic Generator (`src/axle_counter/synth.py`):** Generates synthetic side-view train clips + ground truth + mock FBG CSV for automated testing (`uv run axle-counter demo`).

---

## Key Empirical Findings (Do Not Repeat Dead Ends)
- **Zero-shot `YOLO-World` (`yolov8s-worldv2.pt`) returns 0 detections** on real European shrouded passenger bogies (e.g., Belgian SNCB Desiro ML).
- **Public Roboflow datasets (`train_wheels`, `bogie_type_v2`) failed to generalize** because they are macro/tight-zoom close-ups that don't match trackside European side-view scale.
- **Custom fine-tuned `yolo11n` on `datasets/eu_trains` (single class `0: train_wheel`) works very well:**
  - `models/eu_wheel_v2.pt` achieved **94.7% recall, 93.1% mAP50, `2.2 ms`/frame** on GTX 1080 (`5.5 MB` model).
  - Verified live with ByteTrack + `±16 px` hysteresis on the real Belgian SNCB Desiro clip (`4b079767-53ab-4330-9be2-8e6dbf0801ba.mp4`): **EXACT 6 / 6 axles (`R->L`)**.
- **Copyright note:** External YouTube clips in `datasets/eu_trains/SOURCES.md` are strictly for offline POC prototyping. Retrain exclusively on Alstom-owned / self-recorded footage for site handover.

---

## Environment, Tooling & Windows Quirks
- **Package manager & Python lint:** `uv` (`uv run pytest -v`, `uv run ruff check src/ tests/`, `uv run axle-counter ...`).
- **Frontend build & lint:** Node 24+ & `pnpm` in `web/` (`pnpm lint`, `pnpm build`). Always rebuild `src/axle_counter/static/` when editing `web/src/`.
- **PyTorch / GTX 1080 (`pyproject.toml`):** Pinned to `torch>=2.6.0,<2.7.0` (`cu124` index) because **GTX 1080 is Pascal (`sm_61`)**, which newer CUDA 12.8+ PyTorch wheels dropped.
- **Hugging Face dataset sync (private repo):** `serckdavid/axle-counter-eu-trains` (`raw_images/`, `raw_labels/`, `prelabeled.json`, `SOURCES.md`, `models/eu_wheel_v2.pt`). Always use `uv run --no-project --with huggingface_hub` and `$env:HF_HUB_DISABLE_XET = '1'` on Windows.
- **YouTube downloads (`yt-dlp`):** Use `uv run --no-project --with yt-dlp --with imageio-ffmpeg`, direct HTTPS H.264 (`avc1`) streams + local `ffmpeg` trim (avoid HLS `m3u8`).

---

## Current Status & Next Priorities
- **Tests:** `uv run pytest -v` (**21 / 21 tests passing**, including real-TCP MQTT 3.1.1 end-to-end + reconnect-flush integration test).
- **Dataset:** `datasets/eu_trains` has **621 images** (**489 hand-reviewed**, **132 remaining** in `prelabeled.json`).
- **Next steps:**
  1. Finish reviewing the remaining 132 frames in `datasets/eu_trains`, sync to Hugging Face, rebuild with `--split-mode block`, and train `models/eu_wheel_v3.pt`.
  2. Hand-count more real clips in `ground_truth_clips.yaml` and benchmark with `uv run axle-counter eval --weights models/eu_wheel_v3.pt`.
  3. Export `models/eu_wheel_v3.pt` to **NCNN** for Raspberry Pi 5 and add an `axle-counter doctor` on-site pre-flight check (RTSP + weights + NTP + disk + MQTT) ahead of Feb 22.
