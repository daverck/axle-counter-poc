# AGENTS.md — Context for AI Coding Agents

## Project Overview
This repository (`axle-counter-poc`) is a **6-week Alstom internship POC** (Jan 25 – Mar 5; POC site hardware installation on **Feb 22**) to build a low-cost, non-intrusive, auditable **camera-based train axle counter** that cross-checks Alstom's **Fiber Bragg Grating (FBG)** optical axle-counting system.

- **Why camera instead of ELS-95/96 magnetic head:** Alstom's ELS-95/96 are SIL-4 rail-mounted systems costing several thousand euros with long internal lead times and rail-clamping/vital-protocol overhead. A PoE IP camera + edge compute (~€300–€450) ships fast, installs trackside without touching the rail, and records **auditable video clips** whenever FBG and camera counts disagree.
- **User already owns:** PoE injector + 24V/230V PSU, Raspberry Pi 3B (target POC compute is ideally a Raspberry Pi 5 or Intel N100 mini-PC), desktop with **NVIDIA GeForce GTX 1080 (8 GB VRAM, Pascal `sm_61`)**.

---

## Architecture: Record-then-Process
1. **Ring-Buffer Motion Recorder (`src/axle_counter/recorder.py`):** Buffers RTSP/webcam/MP4 frames in RAM, triggers on ROI motion, saves UTC-timestamped `.mp4` clips + sidecar `.json` metadata.
2. **Axle Counter (`src/axle_counter/counter.py`):**
   - `ClassicalWheelDetector`: Zero-training OpenCV baseline (works on synthetic trains; struggles on real shrouded bogies).
   - `YoloWheelDetector`: Ultralytics YOLO (`.pt`, `.onnx`, or Raspberry Pi 5 `.ncnn`) using **ByteTrack** (`model.track(..., tracker="bytetrack.yaml", persist=True)`, `lap>=0.5.12`) + `LineCrossingTracker` (persistent track IDs with one-shot `counted = True` virtual line crossing, direction `L->R` / `R->L`, and automatic tracker reset between clips). Configurable via `--tracker bytetrack.yaml|botsort.yaml|none`.
   - Outputs `output/camera_passages.csv` and annotated audit videos (`output/debug/debug_*.mp4` with `#ID` overlays).
3. **FBG Cross-Check Comparator (`src/axle_counter/compare.py`):** Matches `camera_passages.csv` vs. Alstom's `fbg_passages.csv` within `tolerance_seconds` and links any `MISMATCH` directly to its audit video.
4. **3-Tab Browser Studio (`src/axle_counter/labeler.py`):**
   - `uv run axle-counter studio` (`http://127.0.0.1:8765/`) serves **Labeler** (`/`), **ROI Picker** (`/roi`), and **Audit Report + Live Field Health Bar** (`/audit`) in one zero-dependency local HTTP + HTML5 `<canvas>` app (`axle-counter roi-picker <clip>` also remains available standalone on port `8766`).
   - **Note:** OpenCV `cv2.imshow` HighGUI did not open visibly on the user's Windows setup; keep all interactive tools browser-based.
   - Labeler supports multi-dataset & split browsing, 8-handle drag-to-resize, drag-to-move, box superposition (`Shift+Drag` or `E`), `Undo` (`Ctrl+Z`), `Undo Skip` (`U`), `Only train_wheel` filter (`H`), and `Pre-labeled / To Review` tracking via `prelabeled.json`.
5. **Synthetic Generator (`src/axle_counter/synth.py`):** Generates synthetic side-view train clips + ground truth + mock FBG CSV for automated testing (`uv run axle-counter demo`).

---

## Key Empirical Findings (Do Not Repeat Dead Ends)
- **Zero-shot `YOLO-World` (`yolov8s-worldv2.pt`) returns 0 detections** on real European shrouded passenger bogies (e.g., Belgian SNCB Desiro ML).
- **Public Roboflow datasets (`train_wheels`, `bogie_type_v2`) failed to generalize** because they are macro/tight-zoom close-ups (wayside portal or Indian bogies) that don't match trackside European side-view scale.
- **Custom fine-tuned `yolo11n` on `datasets/eu_trains` (single class `0: train_wheel`) works very well:**
  - `models/eu_wheel_v2.pt` (trained on 284 train / 50 valid real European frames) achieved **94.7% recall, 93.1% mAP50, `2.2 ms`/frame** on GTX 1080 (`5.5 MB` model).
  - Verified live with ByteTrack on the user's real Belgian SNCB Desiro clip (`4b079767-53ab-4330-9be2-8e6dbf0801ba.mp4`): counted **6 axles (`R->L`)** with clean `#ID` tracking on each wheel/axlebox.
- **Copyright note:** External YouTube clips in `datasets/eu_trains/SOURCES.md` are strictly for offline POC prototyping. Retrain exclusively on Alstom-owned / self-recorded footage for production/site handover.

---

## Environment, Tooling & Windows Quirks
- **Package manager:** `uv` (`uv run pytest -v`, `uv run axle-counter ...`).
- **PyTorch / GTX 1080 (`pyproject.toml`):** Pinned to `torch>=2.6.0,<2.7.0` (`cu124` index) because **GTX 1080 is Pascal (`sm_61`)**, which newer CUDA 12.8+ PyTorch wheels dropped. On a non-NVIDIA laptop, CPU inference and the browser UIs still work fine.
- **Hugging Face dataset sync (private repo):** `serckdavid/axle-counter-eu-trains`
  - Contains `raw_images/`, `raw_labels/`, `prelabeled.json`, `SOURCES.md`, and `models/eu_wheel_v2.pt`.
  - Always use `uv run --no-project --with huggingface_hub ...` and set `HF_HUB_DISABLE_XET=1` on Windows (avoids `.venv` SSL conflicts and `hf_xet` middleware errors). See `README.md` for exact pull/push commands.
- **YouTube downloads (`yt-dlp`):** Also run with `uv run --no-project --with yt-dlp --with imageio-ffmpeg` and select direct HTTPS H.264 (`avc1`) streams + local `ffmpeg` trim (avoid HLS `m3u8`).

---

## Current Status & Next Priorities
- **Tests:** `uv run pytest -v` (**12 / 12 tests passing**).
- **Dataset:** `datasets/eu_trains` has **621 images** (**489 hand-reviewed**, **132 remaining** in `prelabeled.json`).
- **Next steps:**
  1. Make `build_yolo_split` leak-free (group splits by video/time block instead of random adjacent frames).
  2. Finish reviewing the remaining 132 frames in `datasets/eu_trains`, sync to Hugging Face, and train `models/eu_wheel_v3.pt`.
  3. Add a real-clip `axle-counter eval` benchmark (`ground_truth_clips.yaml`) to measure end-to-end axle count accuracy across all real clips.
  4. Add an unattended `axle-counter watch` daemon mode (record → auto-count → disk guard) + export final `yolo11n` weights to **NCNN** for Raspberry Pi 5.
