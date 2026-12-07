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
   - `YoloWheelDetector`: Ultralytics YOLO (`.pt`, `.onnx`, or Raspberry Pi 5 `.ncnn`) + shared `LineCrossingTracker` (one-shot virtual line crossing with `counted = True` + debounce + direction `L->R` / `R->L`).
   - Outputs `output/camera_passages.csv` and annotated audit videos (`output/debug/debug_*.mp4`).
3. **FBG Cross-Check Comparator (`src/axle_counter/compare.py`):** Matches `camera_passages.csv` vs. Alstom's `fbg_passages.csv` within `tolerance_seconds` and links any `MISMATCH` directly to its audit video.
4. **Browser YOLO Labeler & ROI Picker (`src/axle_counter/labeler.py`):**
   - Zero-dependency local HTTP + HTML5 `<canvas>` labeler (`uv run axle-counter label datasets\eu_trains`, opens `http://127.0.0.1:8765/`).
   - **Note:** OpenCV `cv2.imshow` HighGUI had visibility issues on the user's Windows setup; keep the labeler browser-based.
   - Supports multi-dataset & split browsing, 8-handle drag-to-resize, drag-to-move, box superposition (`Shift+Drag` or `E`), `Undo` (`Ctrl+Z`), `Undo Skip` (`U`), `Only train_wheel` filter (`H`), and `Pre-labeled / To Review` tracking via `prelabeled.json`.
5. **Synthetic Generator (`src/axle_counter/synth.py`):** Generates synthetic side-view train clips + ground truth + mock FBG CSV for automated testing (`uv run axle-counter demo`).

---

## Key Empirical Findings (Do Not Repeat Dead Ends)
- **Zero-shot `YOLO-World` (`yolov8s-worldv2.pt`) returns 0 detections** on real European shrouded passenger bogies (e.g., Belgian SNCB Desiro ML).
- **Public Roboflow datasets (`train_wheels`, `bogie_type_v2`) failed to generalize** because they are macro/tight-zoom close-ups (wayside portal or Indian bogies) that don't match trackside European side-view scale.
- **Custom fine-tuned `yolo11n` on `datasets/eu_trains` (single class `0: train_wheel`) works very well:**
  - `models/eu_wheel_v2.pt` (trained on 284 train / 50 valid real European frames) achieved **94.7% recall, 93.1% mAP50, `2.2 ms`/frame** on GTX 1080 (`5.5 MB` model).
- **Copyright note:** External YouTube clips in `datasets/eu_trains/SOURCES.md` are strictly for offline POC prototyping. Retrain exclusively on Alstom-owned / self-recorded footage for production/site handover.

---

## Environment, Tooling & Windows Quirks
- **Package manager:** `uv` (`uv run pytest -v`, `uv run axle-counter ...`).
- **PyTorch / GTX 1080 (`pyproject.toml`):** Pinned to `torch>=2.6.0,<2.7.0` (`cu124` index) because **GTX 1080 is Pascal (`sm_61`)**, which newer CUDA 12.8+ PyTorch wheels dropped. On a non-NVIDIA laptop, CPU inference and the browser labeler still work fine.
- **Hugging Face dataset sync (private repo):** `serckdavid/axle-counter-eu-trains`
  - Contains `raw_images/`, `raw_labels/`, `prelabeled.json`, `SOURCES.md`, and `models/eu_wheel_v2.pt`.
  - Always use `uv run --no-project --with huggingface_hub ...` and set `HF_HUB_DISABLE_XET=1` on Windows (avoids `.venv` SSL conflicts and `hf_xet` middleware errors). See `README.md` for exact pull/push commands.
- **YouTube downloads (`yt-dlp`):** Also run with `uv run --no-project --with yt-dlp --with imageio-ffmpeg` and select direct HTTPS H.264 (`avc1`) streams + local `ffmpeg` trim (avoid HLS `m3u8`).

---

## Current Status & Next Priorities
- **Tests:** `uv run pytest -v` (10 tests passing).
- **Dataset:** `datasets/eu_trains` has ~336 hand-reviewed frames + ~421 pre-labeled frames (tracked in `prelabeled.json`) from SNCB Desiro + European YouTube clips.
- **Next steps:**
  1. Finish reviewing `Pre-labeled / To Review` frames in `datasets/eu_trains` (on laptop or desktop) and sync back to Hugging Face.
  2. Rebuild split (`uv run axle-counter label datasets\eu_trains --split-only`) and train `models/eu_wheel_v3.pt`.
  3. Benchmark end-to-end axle counting on full real clips (`axle-counter count ... --backend yolo`) and evaluate upgrading `LineCrossingTracker` to **ByteTrack** (`model.track(..., tracker="bytetrack.yaml")`) if fast trains cause 1–2 frame detection blinks.
  4. Export final `yolo11n` weights to **NCNN** (`model.export(format="ncnn", imgsz=640)`) for Raspberry Pi 5 deployment.
