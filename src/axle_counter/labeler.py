"""Local frame extractor, multi-dataset browser YOLO labeler, and ROI picker."""

from __future__ import annotations

from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import random
import re
import shutil
from typing import Iterable
from urllib.parse import parse_qs, urlparse
import webbrowser

import cv2
import numpy as np
import yaml

from axle_counter.compare import compare_csvs

PixelBox = tuple[int, int, int, int]  # (x1, y1, x2, y2)
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


@dataclass
class LabeledBox:
    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int = 0


@dataclass
class DatasetSplit:
    name: str  # "raw", "train", "valid", "test"
    images_dir: Path
    labels_dir: Path


@dataclass
class DatasetInfo:
    name: str
    root: Path
    splits: dict[str, DatasetSplit]
    class_names: list[str]


def pixel_box_to_yolo(box: PixelBox, width: int, height: int, class_id: int = 0) -> str:
    """Convert pixel (x1, y1, x2, y2) box to normalized YOLO label line."""
    x1, y1, x2, y2 = box
    x1, x2 = max(0, min(x1, x2)), min(width, max(x1, x2))
    y1, y2 = max(0, min(y1, y2)), min(height, max(y1, y2))
    bw = max(1, x2 - x1) / float(width)
    bh = max(1, y2 - y1) / float(height)
    cx = (x1 + x2) / 2.0 / float(width)
    cy = (y1 + y2) / 2.0 / float(height)
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def yolo_line_to_labeled_box(line: str, width: int, height: int) -> LabeledBox | None:
    """Parse a YOLO label line into a LabeledBox with class_id."""
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cls_raw, cx, cy, bw, bh = parts[:5]
    class_id = int(float(cls_raw))
    cx_px = float(cx) * width
    cy_px = float(cy) * height
    w_px = float(bw) * width
    h_px = float(bh) * height
    x1 = max(0, int(round(cx_px - w_px / 2.0)))
    y1 = max(0, int(round(cy_px - h_px / 2.0)))
    x2 = min(width, int(round(cx_px + w_px / 2.0)))
    y2 = min(height, int(round(cy_px + h_px / 2.0)))
    return LabeledBox(x1=x1, y1=y1, x2=x2, y2=y2, class_id=class_id)


def yolo_line_to_pixel_box(line: str, width: int, height: int) -> PixelBox | None:
    """Parse a YOLO label line back into pixel (x1, y1, x2, y2)."""
    lb = yolo_line_to_labeled_box(line, width, height)
    if lb is None:
        return None
    return (lb.x1, lb.y1, lb.x2, lb.y2)


def _save_labeled_boxes(label_path: Path, boxes: Iterable[LabeledBox], width: int, height: int) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        pixel_box_to_yolo((b.x1, b.y1, b.x2, b.y2), width, height, class_id=b.class_id)
        for b in boxes
    ]
    label_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def _load_labeled_boxes(label_path: Path, width: int, height: int) -> list[LabeledBox]:
    if not label_path.exists():
        return []
    boxes: list[LabeledBox] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        lb = yolo_line_to_labeled_box(raw, width, height)
        if lb is not None:
            boxes.append(lb)
    return boxes


def _list_images(images_dir: Path) -> list[Path]:
    if not images_dir.exists():
        return []
    return sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _read_class_names(dataset_root: Path, default_class: str = "train_wheel") -> list[str]:
    for yaml_name in ("data.yaml", "data_resolved.yaml"):
        yp = dataset_root / yaml_name
        if not yp.exists():
            continue
        try:
            raw = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError:
            continue
        names = raw.get("names")
        if isinstance(names, list) and names:
            return [str(n) for n in names]
        if isinstance(names, dict) and names:
            return [str(names[k]) for k in sorted(names.keys(), key=lambda x: int(x))]
    return [default_class]


def _inspect_single_dataset(ds_dir: Path, default_class: str = "train_wheel") -> DatasetInfo | None:
    splits: dict[str, DatasetSplit] = {}
    candidates = [
        ("raw", ds_dir / "raw_images", ds_dir / "raw_labels"),
        ("train", ds_dir / "train" / "images", ds_dir / "train" / "labels"),
        ("valid", ds_dir / "valid" / "images", ds_dir / "valid" / "labels"),
        ("test", ds_dir / "test" / "images", ds_dir / "test" / "labels"),
    ]
    for split_name, img_dir, lbl_dir in candidates:
        if img_dir.is_dir() and _list_images(img_dir):
            splits[split_name] = DatasetSplit(name=split_name, images_dir=img_dir, labels_dir=lbl_dir)
    if not splits:
        return None
    return DatasetInfo(
        name=ds_dir.name,
        root=ds_dir.resolve(),
        splits=splits,
        class_names=_read_class_names(ds_dir, default_class=default_class),
    )


def discover_datasets(
    target_path: str | Path,
    default_class: str = "train_wheel",
) -> tuple[dict[str, DatasetInfo], str]:
    """Discover all datasets under target_path (or siblings if target_path is a single dataset).

    Returns (datasets_by_name, initial_dataset_name).
    """
    p = Path(target_path).resolve()
    single = _inspect_single_dataset(p, default_class=default_class)

    scan_root = p.parent if single is not None else p
    datasets: dict[str, DatasetInfo] = {}
    if scan_root.is_dir():
        for child in sorted(scan_root.iterdir()):
            if child.is_dir():
                info = _inspect_single_dataset(child, default_class=default_class)
                if info is not None:
                    datasets[info.name] = info

    if single is not None and single.name not in datasets:
        datasets[single.name] = single

    if not datasets:
        raise FileNotFoundError(
            f"No datasets with images found at {p}. Expected raw_images/ or train/images/."
        )

    initial_name = single.name if single is not None else next(iter(datasets.keys()))
    return datasets, initial_name


def extract_frames(
    input_path: str | Path,
    out_dir: str | Path,
    every: int = 10,
    max_frames: int | None = None,
    per_video_max: int | None = None,
) -> list[Path]:
    """Extract evenly spaced frames from a video or directory of videos into raw_images/."""
    src = Path(input_path)
    videos = sorted(src.glob("*.mp4")) if src.is_dir() else [src]
    if not videos:
        raise FileNotFoundError(f"No .mp4 files found at {src}")

    dataset_root = Path(out_dir)
    raw_images = dataset_root / "raw_images"
    raw_labels = dataset_root / "raw_labels"
    raw_images.mkdir(parents=True, exist_ok=True)
    raw_labels.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    stride = max(1, every)

    for vid in videos:
        cap = cv2.VideoCapture(str(vid))
        if not cap.isOpened():
            continue
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        vid_stride = stride
        if per_video_max is not None and total_frames > 0:
            vid_stride = max(1, total_frames // per_video_max)

        idx = 0
        vid_saved = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % vid_stride == 0:
                    out_file = raw_images / f"{vid.stem}_f{idx:05d}.jpg"
                    cv2.imwrite(str(out_file), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    saved.append(out_file)
                    vid_saved += 1
                    if per_video_max is not None and vid_saved >= per_video_max:
                        break
                    if max_frames is not None and len(saved) >= max_frames:
                        return saved
                idx += 1
        finally:
            cap.release()

    return saved


_VIDEO_FRAME_RE = re.compile(r"^(.+)_f(\d+)$")


def _extract_video_key(stem: str) -> tuple[str, int]:
    """Return (video_group_key, frame_index) parsed from '<video_stem>_f<idx>'."""
    m = _VIDEO_FRAME_RE.match(stem)
    if m:
        return m.group(1), int(m.group(2))
    return stem, 0


def build_yolo_split(
    dataset_dir: str | Path,
    val_ratio: float = 0.15,
    class_name: str = "train_wheel",
    seed: int = 42,
    split_mode: str = "random",
) -> tuple[Path, int, int]:
    """Build train/ and valid/ YOLO folders + data.yaml from labeled raw_images/raw_labels.

    split_mode:
      - "random": random shuffle across all labeled frames (default).
      - "block": contiguous time-block split per video (first 1-val_ratio in train, last val_ratio in valid).
      - "group": hold out whole videos into valid/ (falls back to "block" if only 1 video exists).
    """
    if split_mode not in ("random", "block", "group"):
        raise ValueError(f"Unsupported split_mode: {split_mode}")

    root = Path(dataset_dir).resolve()
    raw_images = root / "raw_images"
    raw_labels = root / "raw_labels"

    labeled_pairs: list[tuple[Path, Path]] = []
    for img_path in _list_images(raw_images):
        lbl_path = raw_labels / f"{img_path.stem}.txt"
        if lbl_path.exists():
            labeled_pairs.append((img_path, lbl_path))

    if not labeled_pairs:
        raise ValueError(f"No labeled frames found in {raw_labels}")

    rng = random.Random(seed)
    train_pairs: list[tuple[Path, Path]] = []
    val_pairs: list[tuple[Path, Path]] = []

    if split_mode == "random" or len(labeled_pairs) <= 1:
        rng.shuffle(labeled_pairs)
        n_val = max(1, int(round(len(labeled_pairs) * val_ratio))) if len(labeled_pairs) > 1 else 0
        val_pairs = labeled_pairs[:n_val]
        train_pairs = labeled_pairs[n_val:] if n_val < len(labeled_pairs) else labeled_pairs
    else:
        groups: dict[str, list[tuple[int, Path, Path]]] = {}
        for img_p, lbl_p in labeled_pairs:
            vkey, fidx = _extract_video_key(img_p.stem)
            groups.setdefault(vkey, []).append((fidx, img_p, lbl_p))

        effective_mode = "block" if (split_mode == "group" and len(groups) < 2) else split_mode

        if effective_mode == "block":
            for vkey in sorted(groups.keys()):
                ordered = sorted(groups[vkey], key=lambda t: t[0])
                n_v = len(ordered)
                if n_v == 1:
                    train_pairs.append((ordered[0][1], ordered[0][2]))
                else:
                    n_val_v = max(1, int(round(n_v * val_ratio)))
                    n_val_v = min(n_val_v, n_v - 1)
                    for _, ip, lp in ordered[:-n_val_v]:
                        train_pairs.append((ip, lp))
                    for _, ip, lp in ordered[-n_val_v:]:
                        val_pairs.append((ip, lp))
        else:  # "group" — whole-video holdout
            group_keys = sorted(groups.keys())
            rng.shuffle(group_keys)
            target_val = max(1, int(round(len(labeled_pairs) * val_ratio)))
            for idx_g, vkey in enumerate(group_keys):
                items = [(ip, lp) for _, ip, lp in sorted(groups[vkey], key=lambda t: t[0])]
                # Ensure at least 1 group remains in train
                remaining_groups = len(group_keys) - idx_g - 1
                if len(val_pairs) < target_val and remaining_groups >= 1:
                    val_pairs.extend(items)
                else:
                    train_pairs.extend(items)

    for split_name, pairs in (("train", train_pairs), ("valid", val_pairs)):
        img_dir = root / split_name / "images"
        lbl_dir = root / split_name / "labels"
        if img_dir.exists():
            shutil.rmtree(img_dir)
        if lbl_dir.exists():
            shutil.rmtree(lbl_dir)
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for img_p, lbl_p in pairs:
            shutil.copy2(img_p, img_dir / img_p.name)
            shutil.copy2(lbl_p, lbl_dir / lbl_p.name)

    existing_names = _read_class_names(root, default_class=class_name)
    data_yaml = root / "data.yaml"
    yaml_content = {
        "path": root.as_posix(),
        "train": "train/images",
        "val": "valid/images" if val_pairs else "train/images",
        "nc": len(existing_names),
        "names": existing_names,
    }
    data_yaml.write_text(yaml.safe_dump(yaml_content, sort_keys=False), encoding="utf-8")
    return data_yaml, len(train_pairs), len(val_pairs)


_LABELER_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Axle Counter YOLO Labeler</title>
<style>
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #14171c; color: #e8edf2; display: flex; flex-direction: column; height: 100vh; user-select: none; }
  header { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 8px 14px; background: #1e232b; border-bottom: 1px solid #2e3542; }
  .group { display: flex; align-items: center; gap: 6px; }
  label { font-size: 12px; color: #94a3b8; }
  select { background: #262e3d; color: #f1f5f9; border: 1px solid #475569; border-radius: 6px; padding: 5px 8px; font-size: 13px; max-width: 240px; }
  .stat { font-weight: 600; color: #7dd3fc; font-size: 13px; margin-left: auto; margin-right: 6px; }
  .nav-tabs { display: flex; gap: 4px; margin-right: 8px; }
  .nav-tab { text-decoration: none; color: #cbd5e1; background: #262e3d; border: 1px solid #475569; border-radius: 6px; padding: 5px 10px; font-size: 13px; font-weight: 600; }
  .nav-tab.active { background: #0284c7; border-color: #0369a1; color: #fff; }
  button { background: #2d3646; color: #f1f5f9; border: 1px solid #475569; border-radius: 6px; padding: 5px 10px; cursor: pointer; font-size: 13px; }
  button:hover { background: #3b475c; }
  button.primary { background: #0284c7; border-color: #0369a1; }
  button.primary:hover { background: #0369a1; }
  button.success { background: #16a34a; border-color: #15803d; }
  button.success:hover { background: #15803d; }
  button.danger { background: #b91c1c; border-color: #991b1b; }
  button.dirty { border-color: #facc15; color: #fde047; }
  .progress-bar { height: 5px; width: 100%; background: #262e3d; display: flex; overflow: hidden; }
  .pb-reviewed { background: #22c55e; height: 100%; transition: width 0.2s; }
  .pb-pre { background: #f59e0b; height: 100%; transition: width 0.2s; }
  main { flex: 1; display: flex; justify-content: center; align-items: center; overflow: hidden; padding: 10px; position: relative; }
  canvas { width: 100%; height: 100%; border: 2px solid #334155; border-radius: 4px; background: #0b0d11; display: block; }
  footer { padding: 7px 14px; background: #1e232b; border-top: 1px solid #2e3542; font-size: 12px; color: #94a3b8; display: flex; justify-content: space-between; gap: 12px; }
  #toast { position: fixed; bottom: 44px; right: 20px; background: #16a34a; color: #fff; padding: 10px 16px; border-radius: 6px; display: none; font-weight: 600; box-shadow: 0 4px 14px rgba(0,0,0,0.45); z-index: 99; }
</style>
</head>
<body>
<header>
  <nav class="nav-tabs">
    <a class="nav-tab active" href="/">Labeler</a>
    <a class="nav-tab" href="/roi">ROI Picker</a>
    <a class="nav-tab" href="/audit">Audit Report</a>
  </nav>
  <div class="group">
    <label for="dsSelect">Dataset</label>
    <select id="dsSelect" onchange="onDatasetChange()"></select>
  </div>
  <div class="group">
    <label for="splitSelect">Split</label>
    <select id="splitSelect" onchange="onSplitChange()"></select>
  </div>
  <div class="group">
    <label for="filterSelect">Show</label>
    <select id="filterSelect" onchange="applyFilter()">
      <option value="all">All</option>
      <option value="prelabeled">Pre-labeled / To Review</option>
      <option value="unlabeled">New (Unlabeled)</option>
      <option value="labeled">Labeled (Reviewed)</option>
    </select>
  </div>
  <div class="group">
    <label for="frameSelect">Frame</label>
    <select id="frameSelect" onchange="onFrameJump()"></select>
  </div>
  <div class="group">
    <label for="classSelect">Class</label>
    <select id="classSelect" onchange="onClassChange()"></select>
  </div>

  <div class="stat" id="status">Loading...</div>

  <button onclick="prevImg()">&larr; Prev (A)</button>
  <button id="modeBtn" onclick="toggleDrawMode()">Mode: Edit (E)</button>
  <button id="wheelOnlyBtn" onclick="toggleWheelOnly()">Only train_wheel (H)</button>
  <button id="undoBtn" onclick="undoAction()">Undo (Ctrl+Z)</button>
  <button id="saveBtn" onclick="saveCurrent(true)">Save</button>
  <button class="primary" onclick="nextImg()">Save &amp; Next (Space/D) &rarr;</button>
  <button onclick="deleteSelected()">Del Box (Del)</button>
  <button onclick="clearBoxes()">Clear (C)</button>
  <button class="danger" onclick="skipImg()">Skip (S)</button>
  <button id="unskipBtn" onclick="undoSkip()">Undo Skip (U)</button>
  <button id="zoomBtn" onclick="resetZoom()">1.0x (0)</button>
  <select id="splitModeSelect" title="Train/Val split mode">
    <option value="block">Split: block</option>
    <option value="random">Split: random</option>
    <option value="group">Split: group</option>
  </select>
  <button class="success" id="splitBtn" onclick="buildSplit()">Build Split</button>
</header>
<div class="progress-bar" title="Green: Reviewed | Amber: Pre-labeled | Grey: Unlabeled">
  <div class="pb-reviewed" id="pbReviewed" style="width:0%"></div>
  <div class="pb-pre" id="pbPre" style="width:0%"></div>
</div>
<main>
  <canvas id="canvas"></canvas>
</main>
<footer>
  <div><b>Wheel:</b> Zoom &nbsp;|&nbsp; <b>Mid-Drag / Alt+Drag:</b> Pan &nbsp;|&nbsp; <b>0:</b> Reset Zoom &nbsp;|&nbsp; <b>Shift+Drag (E):</b> Superpose &nbsp;|&nbsp; <b>Ctrl+Z:</b> Undo &nbsp;|&nbsp; <b>U:</b> Undo Skip &nbsp;|&nbsp; <b>H:</b> Only train_wheel</div>
  <div id="filename"></div>
</footer>
<div id="toast"></div>
<script>
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const PALETTE = ['#22c55e', '#38bdf8', '#f97316', '#e879f9', '#facc15', '#fb7185', '#2dd4bf'];

let datasets = {};
let activeDataset = '';
let activeSplit = '';
let allImages = [];
let viewImages = [];
let idx = 0;
let boxes = []; // [{x1, y1, x2, y2, class_id}]
let selectedIdx = -1;
let activeClassId = 0;
let dirty = false;
let imgObj = new Image();

// Interaction state: 'none' | 'draw' | 'move' | 'resize' | 'pan'
let mode = 'none';
let drawOnlyMode = false;
let wheelOnlyMode = false;
let undoStack = [];
let skippedStack = [];
let resizeHandle = '';
let startPt = null;
let currPt = null;
let hoverPt = null;
let origBox = null;
let preDragSnapshot = null;

// Viewport zoom & pan (in canvas CSS pixels)
let zoom = 1.0;
let panX = 0;
let panY = 0;
let panStartScreen = null;
let panStartOffset = null;

function fitViewport() {
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.round(rect.width));
  canvas.height = Math.max(1, Math.round(rect.height));
}

function getBaseFit() {
  if (!imgObj.naturalWidth || !imgObj.naturalHeight) return {scale: 1, ox: 0, oy: 0};
  const baseScale = Math.min(canvas.width / imgObj.naturalWidth, canvas.height / imgObj.naturalHeight);
  const effScale = baseScale * zoom;
  const ox = (canvas.width - imgObj.naturalWidth * effScale) / 2 + panX;
  const oy = (canvas.height - imgObj.naturalHeight * effScale) / 2 + panY;
  return {scale: effScale, ox, oy};
}

function resetZoom() {
  zoom = 1.0;
  panX = 0;
  panY = 0;
  const btn = document.getElementById('zoomBtn');
  if (btn) btn.textContent = '1.0x (0)';
  redraw();
}

window.addEventListener('resize', () => {
  fitViewport();
  redraw();
});

function cloneBoxes(arr) {
  return arr.map(b => ({...b}));
}

function pushUndo(snapshot=null) {
  undoStack.push(snapshot || cloneBoxes(boxes));
  if (undoStack.length > 50) undoStack.shift();
}

function undoAction() {
  if (!undoStack.length) {
    if (skippedStack.length) {
      undoSkip();
      return;
    }
    toast('Nothing to undo', '#475569');
    return;
  }
  boxes = undoStack.pop();
  if (selectedIdx >= boxes.length) selectedIdx = boxes.length - 1;
  if (selectedIdx >= 0 && !isBoxVisible(boxes[selectedIdx])) selectedIdx = -1;
  markDirty(true);
  redraw();
}

function isBoxVisible(b) {
  if (!wheelOnlyMode) return true;
  return className(b.class_id).toLowerCase() === 'train_wheel';
}

function toggleWheelOnly() {
  wheelOnlyMode = !wheelOnlyMode;
  const btn = document.getElementById('wheelOnlyBtn');
  btn.textContent = wheelOnlyMode ? 'Only train_wheel: ON (H)' : 'Only train_wheel (H)';
  btn.classList.toggle('primary', wheelOnlyMode);
  if (wheelOnlyMode) {
    const ds = datasets[activeDataset];
    if (ds) {
      const twIdx = ds.class_names.findIndex(n => n.toLowerCase() === 'train_wheel');
      if (twIdx >= 0) {
        activeClassId = twIdx;
        document.getElementById('classSelect').value = String(twIdx);
      }
    }
    if (selectedIdx >= 0 && boxes[selectedIdx] && !isBoxVisible(boxes[selectedIdx])) {
      selectedIdx = -1;
    }
  }
  redraw();
}

function toggleDrawMode() {
  drawOnlyMode = !drawOnlyMode;
  const btn = document.getElementById('modeBtn');
  btn.textContent = drawOnlyMode ? 'Mode: Draw/Superpose (E)' : 'Mode: Edit (E)';
  btn.classList.toggle('primary', drawOnlyMode);
  canvas.style.cursor = drawOnlyMode ? 'crosshair' : 'default';
}

function toast(msg, color='#16a34a') {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.background = color;
  el.style.display = 'block';
  setTimeout(() => { el.style.display = 'none'; }, 2800);
}

function classColor(cid) {
  return PALETTE[Math.abs(cid || 0) % PALETTE.length];
}

function className(cid) {
  const names = (datasets[activeDataset] && datasets[activeDataset].class_names) || ['train_wheel'];
  return names[cid] !== undefined ? names[cid] : `cls_${cid}`;
}

function markDirty(val) {
  dirty = val;
  const btn = document.getElementById('saveBtn');
  btn.textContent = dirty ? 'Save *' : 'Save';
  btn.classList.toggle('dirty', dirty);
}

async function init() {
  const res = await fetch('/api/datasets');
  const data = await res.json();
  datasets = data.datasets || {};
  const dsSelect = document.getElementById('dsSelect');
  dsSelect.innerHTML = '';
  for (const name of Object.keys(datasets)) {
    const opt = document.createElement('option');
    opt.value = name;
    opt.textContent = name;
    dsSelect.appendChild(opt);
  }
  activeDataset = data.initial_dataset || Object.keys(datasets)[0] || '';
  dsSelect.value = activeDataset;
  populateSplitsAndClasses();
  await loadSplitImages(true);
}

function populateSplitsAndClasses() {
  const ds = datasets[activeDataset];
  const splitSelect = document.getElementById('splitSelect');
  splitSelect.innerHTML = '';
  if (!ds) return;
  for (const s of ds.splits) {
    const opt = document.createElement('option');
    opt.value = s;
    opt.textContent = s;
    splitSelect.appendChild(opt);
  }
  activeSplit = ds.splits.includes('raw') ? 'raw' : ds.splits[0];
  splitSelect.value = activeSplit;

  const classSelect = document.getElementById('classSelect');
  classSelect.innerHTML = '';
  ds.class_names.forEach((cname, i) => {
    const opt = document.createElement('option');
    opt.value = String(i);
    opt.textContent = `${i}: ${cname}`;
    classSelect.appendChild(opt);
  });
  activeClassId = 0;
  classSelect.value = '0';
  const showRaw = activeSplit === 'raw' ? 'inline-block' : 'none';
  document.getElementById('splitBtn').style.display = showRaw;
  document.getElementById('splitModeSelect').style.display = showRaw;
}

async function onDatasetChange() {
  if (dirty) await saveCurrent(false);
  activeDataset = document.getElementById('dsSelect').value;
  populateSplitsAndClasses();
  await loadSplitImages(true);
}

async function onSplitChange() {
  if (dirty) await saveCurrent(false);
  activeSplit = document.getElementById('splitSelect').value;
  const showRaw = activeSplit === 'raw' ? 'inline-block' : 'none';
  document.getElementById('splitBtn').style.display = showRaw;
  document.getElementById('splitModeSelect').style.display = showRaw;
  await loadSplitImages(true);
}

async function loadSplitImages(jumpToFirstUnlabeled=false, selectName=null) {
  const url = `/api/list?dataset=${encodeURIComponent(activeDataset)}&split=${encodeURIComponent(activeSplit)}`;
  const res = await fetch(url);
  const data = await res.json();
  allImages = data.images || [];
  await applyFilter(jumpToFirstUnlabeled, selectName);
}

async function applyFilter(jumpToFirstUnlabeled=false, selectName=null) {
  const f = document.getElementById('filterSelect').value;
  if (f === 'prelabeled') viewImages = allImages.filter(x => x.prelabeled);
  else if (f === 'unlabeled') viewImages = allImages.filter(x => !x.labeled);
  else if (f === 'labeled') viewImages = allImages.filter(x => x.labeled && !x.prelabeled);
  else viewImages = [...allImages];

  const frameSelect = document.getElementById('frameSelect');
  frameSelect.innerHTML = '';
  viewImages.forEach((item, i) => {
    const opt = document.createElement('option');
    opt.value = String(i);
    const badge = item.prelabeled ? `[auto ${item.box_count}] ` : (item.labeled ? `[${item.box_count}] ` : '[new] ');
    opt.textContent = `${i + 1}. ${badge}${item.name}`;
    frameSelect.appendChild(opt);
  });

  if (!viewImages.length) {
    boxes = [];
    selectedIdx = -1;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    updateStatus();
    return;
  }

  if (selectName) {
    const foundIdx = viewImages.findIndex(x => x.name === selectName);
    idx = foundIdx >= 0 ? foundIdx : Math.min(Math.max(0, idx), viewImages.length - 1);
  } else if (jumpToFirstUnlabeled && f === 'all') {
    const firstNew = viewImages.findIndex(x => !x.labeled);
    idx = firstNew >= 0 ? firstNew : 0;
  } else {
    idx = Math.min(idx, viewImages.length - 1);
    if (idx < 0) idx = 0;
  }
  frameSelect.value = String(idx);
  await loadCurrent();
}

async function onFrameJump() {
  if (dirty) await saveCurrent(false);
  idx = parseInt(document.getElementById('frameSelect').value, 10) || 0;
  await loadCurrent();
}

function onClassChange() {
  activeClassId = parseInt(document.getElementById('classSelect').value, 10) || 0;
  if (selectedIdx >= 0 && selectedIdx < boxes.length && isBoxVisible(boxes[selectedIdx])) {
    pushUndo();
    boxes[selectedIdx].class_id = activeClassId;
    markDirty(true);
    redraw();
  }
}

async function loadCurrent() {
  const item = viewImages[idx];
  if (!item) return;
  document.getElementById('frameSelect').value = String(idx);
  const url = `/api/labels?dataset=${encodeURIComponent(activeDataset)}&split=${encodeURIComponent(activeSplit)}&name=${encodeURIComponent(item.name)}`;
  const res = await fetch(url);
  const data = await res.json();
  boxes = data.boxes || [];
  undoStack = [];
  selectedIdx = boxes.findIndex(b => isBoxVisible(b));
  markDirty(false);

  imgObj = new Image();
  imgObj.onload = () => {
    fitViewport();
    zoom = 1.0;
    panX = 0;
    panY = 0;
    const zbtn = document.getElementById('zoomBtn');
    if (zbtn) zbtn.textContent = '1.0x (0)';
    redraw();
  };
  imgObj.src = `/image?dataset=${encodeURIComponent(activeDataset)}&split=${encodeURIComponent(activeSplit)}&name=${encodeURIComponent(item.name)}&t=${Date.now()}`;
  updateStatus();
}

function updateStatus() {
  const preCount = allImages.filter(x => x.prelabeled).length;
  const reviewedCount = allImages.filter(x => x.labeled && !x.prelabeled).length;
  const newCount = allImages.filter(x => !x.labeled).length;
  const total = Math.max(1, allImages.length);
  const pbRev = document.getElementById('pbReviewed');
  const pbPre = document.getElementById('pbPre');
  if (pbRev) pbRev.style.width = `${(100 * reviewedCount / total).toFixed(1)}%`;
  if (pbPre) pbPre.style.width = `${(100 * preCount / total).toFixed(1)}%`;

  const fSel = document.getElementById('filterSelect');
  if (fSel && fSel.options.length >= 4) {
    fSel.options[0].textContent = `All (${allImages.length})`;
    fSel.options[1].textContent = `Pre-labeled / To Review (${preCount})`;
    fSel.options[2].textContent = `New / Unlabeled (${newCount})`;
    fSel.options[3].textContent = `Labeled (${reviewedCount})`;
  }
  const pos = viewImages.length ? `${idx + 1} / ${viewImages.length}` : '0 / 0';
  document.getElementById('status').textContent =
    `${pos} | Reviewed: ${reviewedCount}/${allImages.length} | Boxes: ${boxes.length}`;
  document.getElementById('filename').textContent = viewImages[idx] ? `${activeDataset}/${activeSplit}/${viewImages[idx].name}` : '';
}

function getScaleFactor() {
  const {scale} = getBaseFit();
  return scale > 0 ? 1.0 / scale : 1.0;
}

function getHandles(b) {
  const mx = (b.x1 + b.x2) / 2, my = (b.y1 + b.y2) / 2;
  return {
    nw: {x: b.x1, y: b.y1, cursor: 'nwse-resize'},
    n:  {x: mx,   y: b.y1, cursor: 'ns-resize'},
    ne: {x: b.x2, y: b.y1, cursor: 'nesw-resize'},
    e:  {x: b.x2, y: my,   cursor: 'ew-resize'},
    se: {x: b.x2, y: b.y2, cursor: 'nwse-resize'},
    s:  {x: mx,   y: b.y2, cursor: 'ns-resize'},
    sw: {x: b.x1, y: b.y2, cursor: 'nesw-resize'},
    w:  {x: b.x1, y: my,   cursor: 'ew-resize'},
  };
}

function hitTest(pt) {
  const tol = Math.max(8, Math.round(10 * getScaleFactor()));
  // 1. Check handles of selected visible box first, then all other visible boxes
  const order = [];
  if (selectedIdx >= 0 && selectedIdx < boxes.length && isBoxVisible(boxes[selectedIdx])) {
    order.push(selectedIdx);
  }
  for (let i = boxes.length - 1; i >= 0; i--) {
    if (i !== selectedIdx && isBoxVisible(boxes[i])) order.push(i);
  }
  for (const bi of order) {
    const handles = getHandles(boxes[bi]);
    for (const [hname, hp] of Object.entries(handles)) {
      if (Math.abs(pt.x - hp.x) <= tol && Math.abs(pt.y - hp.y) <= tol) {
        return {type: 'handle', boxIdx: bi, handle: hname, cursor: hp.cursor};
      }
    }
  }
  // 2. Check interior of visible boxes (topmost first)
  for (const bi of order) {
    const b = boxes[bi];
    if (pt.x >= b.x1 && pt.x <= b.x2 && pt.y >= b.y1 && pt.y <= b.y2) {
      return {type: 'box', boxIdx: bi, cursor: 'move'};
    }
  }
  return {type: 'empty', boxIdx: -1, cursor: 'crosshair'};
}

function redraw() {
  if (!canvas.width || !canvas.height || !imgObj.naturalWidth) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const {scale, ox, oy} = getBaseFit();
  ctx.save();
  ctx.translate(ox, oy);
  ctx.scale(scale, scale);

  ctx.drawImage(imgObj, 0, 0);

  const sf = 1.0 / Math.max(0.05, scale);
  const lw = Math.max(1.5 * sf, 1);
  const hSize = Math.max(4.5 * sf, 2);
  const fontSize = Math.max(12 * sf, 6);
  ctx.font = `600 ${fontSize}px system-ui, sans-serif`;

  boxes.forEach((b, i) => {
    if (!isBoxVisible(b)) return;
    const col = classColor(b.class_id);
    const isSel = i === selectedIdx;
    ctx.lineWidth = isSel ? lw * 1.5 : lw;
    ctx.strokeStyle = isSel ? '#facc15' : col;
    ctx.fillStyle = isSel ? 'rgba(250, 204, 21, 0.16)' : 'rgba(34, 197, 94, 0.10)';
    ctx.fillRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
    ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);

    // Label pill
    const lbl = className(b.class_id);
    const tw = ctx.measureText(lbl).width + 8 * sf;
    const th = fontSize + 6 * sf;
    const ly = Math.max(0, b.y1 - th);
    ctx.fillStyle = isSel ? '#facc15' : col;
    ctx.fillRect(b.x1, ly, tw, th);
    ctx.fillStyle = '#0f172a';
    ctx.fillText(lbl, b.x1 + 4 * sf, ly + fontSize + 1 * sf);

    // Draw 8 resize handles on selected box
    if (isSel) {
      const handles = getHandles(b);
      ctx.fillStyle = '#ffffff';
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = Math.max(1 * sf, 0.5);
      for (const hp of Object.values(handles)) {
        ctx.fillRect(hp.x - hSize, hp.y - hSize, hSize * 2, hSize * 2);
        ctx.strokeRect(hp.x - hSize, hp.y - hSize, hSize * 2, hSize * 2);
      }
    }
  });

  if (mode === 'draw' && startPt && currPt) {
    const x1 = Math.min(startPt.x, currPt.x), y1 = Math.min(startPt.y, currPt.y);
    const w = Math.abs(currPt.x - startPt.x), h = Math.abs(currPt.y - startPt.y);
    ctx.lineWidth = lw;
    ctx.strokeStyle = '#facc15';
    ctx.strokeRect(x1, y1, w, h);
  }

  // Full-frame crosshair guides following cursor
  if (hoverPt && mode !== 'pan') {
    ctx.save();
    ctx.strokeStyle = 'rgba(250, 204, 21, 0.45)';
    ctx.lineWidth = Math.max(1 * sf, 0.5);
    ctx.setLineDash([6 * sf, 4 * sf]);
    ctx.beginPath();
    ctx.moveTo(0, hoverPt.y);
    ctx.lineTo(imgObj.naturalWidth, hoverPt.y);
    ctx.moveTo(hoverPt.x, 0);
    ctx.lineTo(hoverPt.x, imgObj.naturalHeight);
    ctx.stroke();
    ctx.restore();
  }

  ctx.restore();
  updateStatus();
}

function toImgCoords(e) {
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;
  const {scale, ox, oy} = getBaseFit();
  const ix = (sx - ox) / Math.max(0.05, scale);
  const iy = (sy - oy) / Math.max(0.05, scale);
  return {
    x: Math.max(0, Math.min(imgObj.naturalWidth || 0, Math.round(ix))),
    y: Math.max(0, Math.min(imgObj.naturalHeight || 0, Math.round(iy))),
  };
}

canvas.addEventListener('wheel', (e) => {
  if (!imgObj.naturalWidth) return;
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  const before = getBaseFit();
  const imgX = (mx - before.ox) / before.scale;
  const imgY = (my - before.oy) / before.scale;

  const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
  zoom = Math.max(1.0, Math.min(6.0, zoom * factor));
  if (zoom <= 1.01) {
    zoom = 1.0;
    panX = 0;
    panY = 0;
  } else {
    const baseScale = Math.min(canvas.width / imgObj.naturalWidth, canvas.height / imgObj.naturalHeight);
    const newScale = baseScale * zoom;
    const centeredOx = (canvas.width - imgObj.naturalWidth * newScale) / 2;
    const centeredOy = (canvas.height - imgObj.naturalHeight * newScale) / 2;
    panX = (mx - imgX * newScale) - centeredOx;
    panY = (my - imgY * newScale) - centeredOy;
  }
  const btn = document.getElementById('zoomBtn');
  if (btn) btn.textContent = `${zoom.toFixed(1)}x (0)`;
  redraw();
}, {passive: false});

canvas.addEventListener('mouseleave', () => {
  hoverPt = null;
  redraw();
});

canvas.addEventListener('mousedown', (e) => {
  if (!viewImages[idx]) return;
  if (e.button === 1 || (e.button === 0 && e.altKey)) {
    e.preventDefault();
    mode = 'pan';
    panStartScreen = {x: e.clientX, y: e.clientY};
    panStartOffset = {x: panX, y: panY};
    canvas.style.cursor = 'grabbing';
    return;
  }
  if (e.button !== 0) return;
  const pt = toImgCoords(e);
  startPt = pt;
  currPt = pt;

  if (drawOnlyMode || e.shiftKey) {
    selectedIdx = -1;
    mode = 'draw';
    redraw();
    return;
  }

  const hit = hitTest(pt);
  if (hit.type === 'handle') {
    selectedIdx = hit.boxIdx;
    mode = 'resize';
    resizeHandle = hit.handle;
    origBox = {...boxes[selectedIdx]};
    preDragSnapshot = cloneBoxes(boxes);
    document.getElementById('classSelect').value = String(origBox.class_id);
  } else if (hit.type === 'box') {
    selectedIdx = hit.boxIdx;
    mode = 'move';
    origBox = {...boxes[selectedIdx]};
    preDragSnapshot = cloneBoxes(boxes);
    document.getElementById('classSelect').value = String(origBox.class_id);
  } else {
    selectedIdx = -1;
    mode = 'draw';
  }
  redraw();
});

canvas.addEventListener('mousemove', (e) => {
  if (!viewImages[idx]) return;
  if (mode === 'pan' && panStartScreen && panStartOffset) {
    panX = panStartOffset.x + (e.clientX - panStartScreen.x);
    panY = panStartOffset.y + (e.clientY - panStartScreen.y);
    redraw();
    return;
  }
  const pt = toImgCoords(e);
  hoverPt = pt;
  if (mode === 'none') {
    canvas.style.cursor = (drawOnlyMode || e.shiftKey) ? 'crosshair' : hitTest(pt).cursor;
    redraw();
    return;
  }
  currPt = pt;
  if (mode === 'resize' && selectedIdx >= 0 && origBox) {
    const b = {...origBox};
    if (resizeHandle.includes('w')) b.x1 = pt.x;
    if (resizeHandle.includes('e')) b.x2 = pt.x;
    if (resizeHandle.includes('n')) b.y1 = pt.y;
    if (resizeHandle.includes('s')) b.y2 = pt.y;
    boxes[selectedIdx] = b;
    markDirty(true);
  } else if (mode === 'move' && selectedIdx >= 0 && origBox) {
    const dx = pt.x - startPt.x;
    const dy = pt.y - startPt.y;
    const bw = origBox.x2 - origBox.x1;
    const bh = origBox.y2 - origBox.y1;
    const nx1 = Math.max(0, Math.min(imgObj.naturalWidth - bw, origBox.x1 + dx));
    const ny1 = Math.max(0, Math.min(imgObj.naturalHeight - bh, origBox.y1 + dy));
    boxes[selectedIdx] = {x1: nx1, y1: ny1, x2: nx1 + bw, y2: ny1 + bh, class_id: origBox.class_id};
    if (dx !== 0 || dy !== 0) markDirty(true);
  }
  redraw();
});

window.addEventListener('mouseup', (e) => {
  if (mode === 'pan') {
    mode = 'none';
    panStartScreen = null;
    panStartOffset = null;
    canvas.style.cursor = 'crosshair';
    return;
  }
  if (e.button !== 0 || mode === 'none') return;
  if (mode === 'draw' && startPt && currPt) {
    const x1 = Math.min(startPt.x, currPt.x), y1 = Math.min(startPt.y, currPt.y);
    const x2 = Math.max(startPt.x, currPt.x), y2 = Math.max(startPt.y, currPt.y);
    if (x2 - x1 >= 6 && y2 - y1 >= 6) {
      pushUndo();
      boxes.push({x1, y1, x2, y2, class_id: activeClassId});
      selectedIdx = boxes.length - 1;
      markDirty(true);
    }
  } else if (mode === 'resize' && selectedIdx >= 0) {
    const b = boxes[selectedIdx];
    const x1 = Math.min(b.x1, b.x2), x2 = Math.max(b.x1, b.x2);
    const y1 = Math.min(b.y1, b.y2), y2 = Math.max(b.y1, b.y2);
    boxes[selectedIdx] = {
      x1, y1,
      x2: Math.max(x1 + 4, x2),
      y2: Math.max(y1 + 4, y2),
      class_id: b.class_id,
    };
    if (preDragSnapshot && origBox && (origBox.x1 !== boxes[selectedIdx].x1 || origBox.y1 !== boxes[selectedIdx].y1 || origBox.x2 !== boxes[selectedIdx].x2 || origBox.y2 !== boxes[selectedIdx].y2)) {
      pushUndo(preDragSnapshot);
    }
  } else if (mode === 'move' && selectedIdx >= 0 && preDragSnapshot && origBox) {
    const b = boxes[selectedIdx];
    if (origBox.x1 !== b.x1 || origBox.y1 !== b.y1) {
      pushUndo(preDragSnapshot);
    }
  }
  mode = 'none';
  resizeHandle = '';
  origBox = null;
  preDragSnapshot = null;
  redraw();
});

canvas.addEventListener('contextmenu', (e) => {
  e.preventDefault();
  if (!viewImages[idx]) return;
  const pt = toImgCoords(e);
  for (let i = boxes.length - 1; i >= 0; i--) {
    const b = boxes[i];
    if (!isBoxVisible(b)) continue;
    if (pt.x >= b.x1 && pt.x <= b.x2 && pt.y >= b.y1 && pt.y <= b.y2) {
      pushUndo();
      boxes.splice(i, 1);
      if (selectedIdx === i) selectedIdx = -1;
      else if (selectedIdx > i) selectedIdx--;
      markDirty(true);
      redraw();
      return;
    }
  }
});

async function saveCurrent(showToast=false) {
  const item = viewImages[idx];
  if (!item || !imgObj.naturalWidth || !imgObj.naturalHeight) return;
  await fetch('/api/labels', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      dataset: activeDataset,
      split: activeSplit,
      name: item.name,
      width: imgObj.naturalWidth,
      height: imgObj.naturalHeight,
      boxes,
    }),
  });
  item.labeled = true;
  item.prelabeled = false;
  item.box_count = boxes.length;
  const orig = allImages.find(x => x.name === item.name);
  if (orig) { orig.labeled = true; orig.prelabeled = false; orig.box_count = boxes.length; }
  const opt = document.getElementById('frameSelect').options[idx];
  if (opt) opt.textContent = `${idx + 1}. [${boxes.length}] ${item.name}`;
  markDirty(false);
  updateStatus();
  if (showToast) toast(`Saved ${boxes.length} box(es) for ${item.name}`);
}

async function nextImg() {
  await saveCurrent(false);
  if (idx + 1 < viewImages.length) {
    idx++;
    await loadCurrent();
  } else {
    toast('Last image saved!');
  }
}
async function prevImg() {
  await saveCurrent(false);
  if (idx > 0) {
    idx--;
    await loadCurrent();
  }
}
function deleteSelected() {
  const visibleIndices = boxes.map((b, i) => isBoxVisible(b) ? i : -1).filter(i => i >= 0);
  if (!visibleIndices.length) return;
  const target = (selectedIdx >= 0 && isBoxVisible(boxes[selectedIdx]))
    ? selectedIdx
    : visibleIndices[visibleIndices.length - 1];
  pushUndo();
  boxes.splice(target, 1);
  selectedIdx = -1;
  markDirty(true);
  redraw();
}
function clearBoxes() {
  const remaining = wheelOnlyMode ? boxes.filter(b => !isBoxVisible(b)) : [];
  if (remaining.length === boxes.length) return;
  pushUndo();
  boxes = remaining;
  selectedIdx = -1;
  markDirty(true);
  redraw();
}
async function skipImg() {
  const item = viewImages[idx];
  if (!item) return;
  const res = await fetch('/api/skip', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({dataset: activeDataset, split: activeSplit, name: item.name}),
  });
  const data = await res.json();
  if (data.ok) {
    skippedStack.push({dataset: activeDataset, split: activeSplit, name: item.name, prevIdx: idx});
    allImages = allImages.filter(x => x.name !== item.name);
    applyFilter(false);
    toast(`Skipped ${item.name} (press U to undo)`, '#b45309');
  }
}

async function undoSkip() {
  const last = skippedStack.length ? skippedStack.pop() : {dataset: activeDataset, split: activeSplit, name: ''};
  const res = await fetch('/api/unskip', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({dataset: last.dataset, split: last.split, name: last.name}),
  });
  const data = await res.json();
  if (!data.ok) {
    toast(data.error || 'No skipped frame to restore', '#475569');
    return;
  }
  const restoredName = data.name || last.name;
  if (last.dataset === activeDataset && last.split === activeSplit) {
    await loadSplitImages(false, restoredName);
  }
  toast(`Restored ${restoredName}`);
}
async function buildSplit() {
  await saveCurrent(false);
  const chosenMode = document.getElementById('splitModeSelect').value || 'block';
  const res = await fetch('/api/split', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({dataset: activeDataset, split_mode: chosenMode}),
  });
  const data = await res.json();
  if (data.ok) {
    toast(`Split (${chosenMode}) built: ${data.train} train / ${data.valid} valid -> data.yaml`);
    // Refresh dataset splits so train/valid appear in dropdown
    const dsRes = await fetch('/api/datasets');
    const dsData = await dsRes.json();
    datasets = dsData.datasets || datasets;
    const prevSplit = activeSplit;
    populateSplitsAndClasses();
    activeSplit = prevSplit;
    document.getElementById('splitSelect').value = activeSplit;
  } else {
    toast(data.error || 'Error building split', '#b91c1c');
  }
}

window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  if ((e.ctrlKey || e.metaKey) && (e.key === 'z' || e.key === 'Z')) {
    e.preventDefault(); undoAction();
  } else if (e.code === 'Space' || e.key === 'Enter' || e.key === 'd' || e.key === 'D' || e.key === 'ArrowRight') {
    e.preventDefault(); nextImg();
  } else if (e.key === 'a' || e.key === 'A' || e.key === 'ArrowLeft') {
    e.preventDefault(); prevImg();
  } else if (e.key === 'z' || e.key === 'Z') {
    e.preventDefault(); undoAction();
  } else if (e.key === 'Delete' || e.key === 'Backspace') {
    e.preventDefault(); deleteSelected();
  } else if (e.key === 'h' || e.key === 'H') {
    toggleWheelOnly();
  } else if (e.key === 'c' || e.key === 'C') {
    clearBoxes();
  } else if (e.key === 'e' || e.key === 'E') {
    toggleDrawMode();
  } else if (e.key === 'u' || e.key === 'U') {
    undoSkip();
  } else if (e.key === '0') {
    resetZoom();
  } else if (e.key === 's' || e.key === 'S') {
    skipImg();
  } else if (e.key >= '1' && e.key <= '9') {
    const cid = parseInt(e.key, 10) - 1;
    const ds = datasets[activeDataset];
    if (ds && cid < ds.class_names.length) {
      activeClassId = cid;
      document.getElementById('classSelect').value = String(cid);
      if (selectedIdx >= 0 && selectedIdx < boxes.length && isBoxVisible(boxes[selectedIdx])) {
        pushUndo();
        boxes[selectedIdx].class_id = cid;
        markDirty(true);
        redraw();
      }
    }
  }
});

init();
</script>
</body>
</html>
"""


_AUDIT_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Axle Counter — FBG Cross-Check Audit Report</title>
<style>
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #14171c; color: #e8edf2; min-height: 100vh; display: flex; flex-direction: column; }
  header { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 10px 16px; background: #1e232b; border-bottom: 1px solid #2e3542; }
  .nav-tabs { display: flex; gap: 4px; margin-right: 10px; }
  .nav-tab { text-decoration: none; color: #cbd5e1; background: #262e3d; border: 1px solid #475569; border-radius: 6px; padding: 5px 10px; font-size: 13px; font-weight: 600; }
  .nav-tab.active { background: #0284c7; border-color: #0369a1; color: #fff; }
  .group { display: flex; align-items: center; gap: 6px; }
  label { font-size: 12px; color: #94a3b8; }
  input[type=text], input[type=number] { background: #262e3d; color: #f1f5f9; border: 1px solid #475569; border-radius: 6px; padding: 5px 8px; font-size: 13px; }
  button { background: #2d3646; color: #f1f5f9; border: 1px solid #475569; border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 13px; }
  button:hover { background: #3b475c; }
  button.primary { background: #0284c7; border-color: #0369a1; }
  main { padding: 18px 22px; max-width: 1280px; width: 100%; margin: 0 auto; box-sizing: border-box; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 18px; }
  .card { background: #1e232b; border: 1px solid #2e3542; border-radius: 8px; padding: 14px 16px; }
  .card .lbl { font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; }
  .card .val { font-size: 26px; font-weight: 700; margin-top: 4px; color: #f8fafc; }
  .card .sub { font-size: 12px; color: #94a3b8; margin-top: 2px; }
  .toolbar { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; gap: 10px; }
  .health-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 14px; padding: 9px 14px; background: #1e232b; border: 1px solid #2e3542; border-radius: 8px; margin-bottom: 14px; font-size: 13px; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 11px; }
  .p-ok { background: #14532d; color: #86efac; }
  .p-warn { background: #78350f; color: #fde68a; }
  .p-err { background: #7f1d1d; color: #fca5a5; }
  .p-muted { background: #334155; color: #cbd5e1; }
  .error-box { background: #450a0a; border: 1px solid #991b1b; color: #fecaca; padding: 10px 14px; border-radius: 6px; margin-bottom: 14px; display: none; }
  table { width: 100%; border-collapse: collapse; background: #1e232b; border-radius: 8px; overflow: hidden; border: 1px solid #2e3542; }
  th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid #2e3542; font-size: 13px; }
  th { background: #262e3d; color: #cbd5e1; font-weight: 600; }
  tr:hover td { background: #232a36; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 11px; }
  .b-MATCH { background: #14532d; color: #86efac; }
  .b-MISMATCH { background: #7f1d1d; color: #fca5a5; }
  .b-CAMERA_ONLY, .b-FBG_ONLY { background: #78350f; color: #fde68a; }
  #playerWrap { margin-top: 18px; background: #1e232b; border: 1px solid #2e3542; border-radius: 8px; padding: 14px; display: none; }
  #playerWrap h3 { margin: 0 0 10px 0; font-size: 14px; color: #7dd3fc; display: flex; justify-content: space-between; align-items: center; }
  video { width: 100%; max-height: 520px; background: #000; border-radius: 6px; }
</style>
</head>
<body>
<header>
  <nav class="nav-tabs">
    <a class="nav-tab" href="/">Labeler</a>
    <a class="nav-tab" href="/roi">ROI Picker</a>
    <a class="nav-tab active" href="/audit">Audit Report</a>
  </nav>
  <div class="group">
    <label for="camCsv">Camera CSV</label>
    <input id="camCsv" type="text" value="output/camera_passages.csv" size="26" />
  </div>
  <div class="group">
    <label for="fbgCsv">FBG CSV</label>
    <input id="fbgCsv" type="text" value="output/synth/fbg_passages.csv" size="26" />
  </div>
  <div class="group">
    <label for="tolInput">Tol (s)</label>
    <input id="tolInput" type="number" value="15" min="1" max="300" style="width:64px" />
  </div>
  <button class="primary" onclick="loadAudit()">Run Cross-Check</button>
</header>
<main>
  <div id="healthBar" class="health-bar">
    <span><b>Field Daemon:</b> <span id="hbStatus" class="pill p-muted">checking...</span></span>
    <span><b>Disk:</b> <span id="hbDisk">-</span></span>
    <span><b>NTP Clock:</b> <span id="hbNtp" class="pill p-muted">-</span></span>
    <span><b>Last Passage:</b> <span id="hbLast" style="color:#cbd5e1">-</span></span>
    <span id="hbUpdated" style="margin-left:auto;font-size:11px;color:#64748b"></span>
  </div>
  <div id="errBox" class="error-box"></div>
  <div class="kpis">
    <div class="card"><div class="lbl">Match Rate</div><div class="val" id="kpiRate">-</div><div class="sub" id="kpiMatches">-</div></div>
    <div class="card"><div class="lbl">Discrepancies</div><div class="val" id="kpiMismatch">-</div><div class="sub" id="kpiUnmatched">-</div></div>
    <div class="card"><div class="lbl">Total Axles (Cam / FBG)</div><div class="val" id="kpiAxles">-</div><div class="sub">Matched passages</div></div>
    <div class="card"><div class="lbl">Max |Clock Drift|</div><div class="val" id="kpiDrift">-</div><div class="sub">Seconds between logs</div></div>
  </div>
  <div class="toolbar">
    <div class="group">
      <button id="filterAllBtn" class="primary" onclick="setFilter('all')">All Events</button>
      <button id="filterErrBtn" onclick="setFilter('issues')">Mismatches &amp; Unmatched Only</button>
    </div>
    <div id="rowCount" style="font-size:12px;color:#94a3b8"></div>
  </div>
  <table>
    <thead>
      <tr>
        <th>Status</th>
        <th>Timestamp (UTC)</th>
        <th>Camera Axles</th>
        <th>FBG Axles</th>
        <th>dt (s)</th>
        <th>Audit Video</th>
      </tr>
    </thead>
    <tbody id="auditBody"></tbody>
  </table>

  <div id="playerWrap">
    <h3><span id="playerTitle">Audit Video</span> <button onclick="closePlayer()">Close</button></h3>
    <video id="auditVideo" controls preload="metadata"></video>
  </div>
</main>
<script>
let allRows = [];
let activeFilter = 'all';

function setFilter(f) {
  activeFilter = f;
  document.getElementById('filterAllBtn').classList.toggle('primary', f === 'all');
  document.getElementById('filterErrBtn').classList.toggle('primary', f === 'issues');
  renderRows();
}

function playVideo(path, label) {
  const wrap = document.getElementById('playerWrap');
  const vid = document.getElementById('auditVideo');
  document.getElementById('playerTitle').textContent = label + ' — ' + path;
  vid.src = '/video?path=' + encodeURIComponent(path) + '&t=' + Date.now();
  wrap.style.display = 'block';
  wrap.scrollIntoView({behavior: 'smooth'});
  vid.play().catch(() => {});
}

function closePlayer() {
  const vid = document.getElementById('auditVideo');
  vid.pause();
  vid.removeAttribute('src');
  document.getElementById('playerWrap').style.display = 'none';
}

function renderRows() {
  const rows = activeFilter === 'issues' ? allRows.filter(r => r.status !== 'MATCH') : allRows;
  document.getElementById('rowCount').textContent = `Showing ${rows.length} of ${allRows.length} event(s)`;
  const tbody = document.getElementById('auditBody');
  tbody.innerHTML = '';
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:#94a3b8">No events to display.</td></tr>';
    return;
  }
  for (const r of rows) {
    const tr = document.createElement('tr');
    const clip = r.debug_video_path || r.clip_path || '';
    const btnHtml = clip
      ? `<button onclick='playVideo(${JSON.stringify(clip)}, ${JSON.stringify(r.status + " " + r.timestamp_utc)})'>Play Clip</button> <span style="color:#94a3b8;font-size:11px">${clip}</span>`
      : '<span style="color:#64748b">-</span>';
    tr.innerHTML = `
      <td><span class="badge b-${r.status}">${r.status}</span></td>
      <td>${r.timestamp_utc}</td>
      <td>${r.camera_axles !== null ? r.camera_axles : '-'}</td>
      <td>${r.fbg_axles !== null ? r.fbg_axles : '-'}</td>
      <td>${r.time_diff_seconds !== null ? (r.time_diff_seconds >= 0 ? '+' : '') + r.time_diff_seconds.toFixed(2) : '-'}</td>
      <td>${btnHtml}</td>
    `;
    tbody.appendChild(tr);
  }
}

async function loadHealth() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    const stEl = document.getElementById('hbStatus');
    const diskEl = document.getElementById('hbDisk');
    const ntpEl = document.getElementById('hbNtp');
    const lastEl = document.getElementById('hbLast');
    const updEl = document.getElementById('hbUpdated');
    if (!data.exists || !data.heartbeat) {
      stEl.textContent = 'not running';
      stEl.className = 'pill p-muted';
      diskEl.textContent = '-';
      ntpEl.textContent = '-';
      ntpEl.className = 'pill p-muted';
      lastEl.textContent = 'No watch_heartbeat.json yet (start with: axle-counter watch)';
      updEl.textContent = '';
      return;
    }
    const hb = data.heartbeat;
    stEl.textContent = hb.status || 'unknown';
    stEl.className = 'pill ' + (hb.status === 'running' ? 'p-ok' : (hb.status === 'error' ? 'p-err' : 'p-muted'));
    const pct = Number(hb.disk_usage_percent || 0);
    diskEl.innerHTML = `<span class="pill ${pct >= 85 ? 'p-err' : (pct >= 75 ? 'p-warn' : 'p-ok')}">${pct.toFixed(1)}%</span>`;
    const ntp = hb.clock_sync ? hb.clock_sync.ntp_synced : null;
    if (ntp === true) { ntpEl.textContent = 'synced'; ntpEl.className = 'pill p-ok'; }
    else if (ntp === false) { ntpEl.textContent = 'unsynced'; ntpEl.className = 'pill p-err'; }
    else { ntpEl.textContent = 'unknown'; ntpEl.className = 'pill p-muted'; }
    if (hb.last_passage) {
      lastEl.textContent = `${hb.last_passage.axle_count} axles (${hb.last_passage.direction}) at ${hb.last_passage.timestamp_utc}`;
    } else {
      lastEl.textContent = `${hb.clips_processed || 0} clip(s) processed`;
    }
    updEl.textContent = hb.updated_utc ? `Updated: ${hb.updated_utc}` : '';
  } catch (_) {}
}

async function loadAudit() {
  loadHealth();
  const cam = document.getElementById('camCsv').value.trim();
  const fbg = document.getElementById('fbgCsv').value.trim();
  const tol = document.getElementById('tolInput').value || '15';
  const errBox = document.getElementById('errBox');
  errBox.style.display = 'none';
  try {
    const res = await fetch(`/api/audit?camera_csv=${encodeURIComponent(cam)}&fbg_csv=${encodeURIComponent(fbg)}&tolerance=${encodeURIComponent(tol)}`);
    const data = await res.json();
    if (!data.ok) {
      errBox.textContent = data.error || 'Unable to run cross-check.';
      errBox.style.display = 'block';
      allRows = [];
      renderRows();
      return;
    }
    const s = data.summary;
    document.getElementById('kpiRate').textContent = s.matched_total ? `${s.match_rate_percent.toFixed(1)}%` : '-';
    document.getElementById('kpiMatches').textContent = `${s.matches} exact of ${s.matched_total} paired`;
    document.getElementById('kpiMismatch').textContent = String(s.mismatches);
    document.getElementById('kpiUnmatched').textContent = `Cam-only: ${s.camera_only} | FBG-only: ${s.fbg_only}`;
    document.getElementById('kpiAxles').textContent = `${s.total_camera_axles} / ${s.total_fbg_axles}`;
    document.getElementById('kpiDrift').textContent = s.max_abs_dt !== null ? `${s.max_abs_dt.toFixed(2)} s` : '-';
    allRows = data.rows || [];
    renderRows();
  } catch (e) {
    errBox.textContent = String(e);
    errBox.style.display = 'block';
  }
}

loadAudit();
</script>
</body>
</html>
"""


def create_labeler_server(
    target_path: str | Path,
    val_ratio: float = 0.15,
    class_name: str = "train_wheel",
    port: int = 8765,
    split_mode: str = "random",
) -> tuple[HTTPServer, str]:
    """Create the multi-dataset labeler HTTPServer (returns server, initial_dataset_name)."""
    datasets, initial_dataset = discover_datasets(target_path, default_class=class_name)

    def _get_split(ds_name: str, split_name: str) -> tuple[DatasetInfo, DatasetSplit]:
        ds = datasets[ds_name]
        return ds, ds.splits[split_name]

    def _load_prelabeled(ds_root: Path) -> set[str]:
        p = ds_root / "prelabeled.json"
        if not p.exists():
            return set()
        try:
            return set(json.loads(p.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, TypeError):
            return set()

    def _clear_prelabeled(ds_root: Path, stem: str) -> None:
        p = ds_root / "prelabeled.json"
        if not p.exists():
            return
        stems = _load_prelabeled(ds_root)
        if stem in stems:
            stems.discard(stem)
            p.write_text(json.dumps(sorted(stems), indent=2), encoding="utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            if parsed.path == "/":
                body = _LABELER_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/audit":
                body = _AUDIT_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/roi":
                body = _ROI_PICKER_HTML.replace("__STUDIO_MODE__", "true").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/health":
                hb_path = Path("output/watch_heartbeat.json")
                if not hb_path.exists():
                    self._send_json({"exists": False, "heartbeat": None})
                    return
                try:
                    hb_data = json.loads(hb_path.read_text(encoding="utf-8"))
                    self._send_json({"exists": True, "heartbeat": hb_data})
                except json.JSONDecodeError:
                    self._send_json({"exists": False, "heartbeat": None})
                return

            if parsed.path == "/api/roi/clips":
                clips_root = Path("output/clips")
                found = sorted(p.as_posix() for p in clips_root.rglob("*.mp4")) if clips_root.exists() else []
                self._send_json({"clips": found})
                return

            if parsed.path == "/api/roi/meta":
                vpath = Path(qs.get("video", [""])[0])
                cfg_p = Path("config.yaml")
                init_roi = {"x_min": 0.05, "x_max": 0.95, "y_min": 0.45, "y_max": 0.75, "line_x": 0.50}
                hyst = 16
                if cfg_p.exists():
                    rc = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
                    if isinstance(rc.get("roi"), dict):
                        init_roi.update(rc["roi"])
                    trk = (rc.get("counter") or {}).get("tracker") or {}
                    if "hysteresis_px" in trk:
                        hyst = int(trk["hysteresis_px"])
                if not vpath.exists():
                    self._send_json({"error": "No video selected", "width": 1280, "height": 720, "total_frames": 1, "initial_frame": 0, "hysteresis_px": hyst, "roi": init_roi, "config_path": str(cfg_p)})
                    return
                cap = cv2.VideoCapture(str(vpath))
                total_f = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
                vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
                self._send_json({"width": vw, "height": vh, "total_frames": total_f, "initial_frame": min(total_f - 1, int(total_f * 0.15)), "hysteresis_px": hyst, "roi": init_roi, "config_path": str(cfg_p)})
                return

            if parsed.path == "/api/roi/frame":
                vpath = Path(qs.get("video", [""])[0])
                req_idx = max(0, int(qs.get("idx", ["0"])[0]))
                if not vpath.exists():
                    self.send_error(404)
                    return
                cap = cv2.VideoCapture(str(vpath))
                cap.set(cv2.CAP_PROP_POS_FRAMES, req_idx)
                ok, frame = cap.read()
                cap.release()
                if not ok or frame is None:
                    self.send_error(404)
                    return
                ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok_enc:
                    self.send_error(500)
                    return
                data = buf.tobytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if parsed.path == "/api/audit":
                cam_csv = Path(qs.get("camera_csv", ["output/camera_passages.csv"])[0])
                fbg_csv = Path(qs.get("fbg_csv", ["output/synth/fbg_passages.csv"])[0])
                tol = float(qs.get("tolerance", ["15.0"])[0])
                if not cam_csv.exists():
                    self._send_json({"ok": False, "error": f"Camera CSV not found: {cam_csv}"}, status=404)
                    return
                if not fbg_csv.exists():
                    self._send_json({"ok": False, "error": f"FBG CSV not found: {fbg_csv}"}, status=404)
                    return
                rows = compare_csvs(cam_csv, fbg_csv, tolerance_seconds=tol)
                matches = sum(1 for r in rows if r.status == "MATCH")
                mismatches = sum(1 for r in rows if r.status == "MISMATCH")
                cam_only = sum(1 for r in rows if r.status == "CAMERA_ONLY")
                fbg_only = sum(1 for r in rows if r.status == "FBG_ONLY")
                matched_total = matches + mismatches
                dts = [abs(r.time_diff_seconds) for r in rows if r.time_diff_seconds is not None]
                self._send_json(
                    {
                        "ok": True,
                        "summary": {
                            "total": len(rows),
                            "matches": matches,
                            "mismatches": mismatches,
                            "camera_only": cam_only,
                            "fbg_only": fbg_only,
                            "matched_total": matched_total,
                            "match_rate_percent": (100.0 * matches / matched_total) if matched_total else 0.0,
                            "total_camera_axles": sum(r.camera_axles or 0 for r in rows if r.status in ("MATCH", "MISMATCH")),
                            "total_fbg_axles": sum(r.fbg_axles or 0 for r in rows if r.status in ("MATCH", "MISMATCH")),
                            "max_abs_dt": max(dts) if dts else None,
                        },
                        "rows": [
                            {
                                "status": r.status,
                                "timestamp_utc": r.timestamp_utc,
                                "camera_axles": r.camera_axles,
                                "fbg_axles": r.fbg_axles,
                                "time_diff_seconds": r.time_diff_seconds,
                                "clip_path": r.clip_path,
                                "debug_video_path": r.debug_video_path,
                            }
                            for r in rows
                        ],
                    }
                )
                return

            if parsed.path == "/video":
                raw_vpath = qs.get("path", [""])[0]
                vpath = Path(raw_vpath).resolve()
                if not vpath.exists() or vpath.suffix.lower() not in (".mp4", ".webm", ".avi"):
                    self.send_error(404)
                    return
                file_size = vpath.stat().st_size
                range_hdr = self.headers.get("Range")
                if range_hdr and range_hdr.startswith("bytes="):
                    start_s, _, end_s = range_hdr[6:].partition("-")
                    start = int(start_s) if start_s else 0
                    end = int(end_s) if end_s else file_size - 1
                    end = min(end, file_size - 1)
                    length = max(0, end - start + 1)
                    with vpath.open("rb") as fh:
                        fh.seek(start)
                        chunk = fh.read(length)
                    self.send_response(206)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                else:
                    data = vpath.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                return

            if parsed.path == "/api/datasets":
                nonlocal datasets
                datasets, _ = discover_datasets(target_path, default_class=class_name)
                payload = {
                    "initial_dataset": initial_dataset if initial_dataset in datasets else next(iter(datasets)),
                    "datasets": {
                        name: {
                            "splits": list(info.splits.keys()),
                            "class_names": info.class_names,
                        }
                        for name, info in datasets.items()
                    },
                }
                self._send_json(payload)
                return

            if parsed.path == "/api/list":
                ds_name = qs.get("dataset", [initial_dataset])[0]
                split_name = qs.get("split", [""])[0]
                if ds_name not in datasets or split_name not in datasets[ds_name].splits:
                    self._send_json({"images": []})
                    return
                ds, split = _get_split(ds_name, split_name)
                prelabeled = _load_prelabeled(ds.root) if split_name == "raw" else set()
                items = []
                for p in _list_images(split.images_dir):
                    lbl_p = split.labels_dir / f"{p.stem}.txt"
                    if lbl_p.exists():
                        n_boxes = sum(1 for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip())
                        items.append(
                            {
                                "name": p.name,
                                "labeled": True,
                                "prelabeled": p.stem in prelabeled,
                                "box_count": n_boxes,
                            }
                        )
                    else:
                        items.append({"name": p.name, "labeled": False, "prelabeled": False, "box_count": 0})
                self._send_json({"images": items})
                return

            if parsed.path == "/api/labels":
                ds_name = qs.get("dataset", [initial_dataset])[0]
                split_name = qs.get("split", [""])[0]
                name = Path(qs.get("name", [""])[0]).name
                if ds_name not in datasets or split_name not in datasets[ds_name].splits:
                    self._send_json({"boxes": []})
                    return
                _, split = _get_split(ds_name, split_name)
                img_p = split.images_dir / name
                if not img_p.exists():
                    self._send_json({"boxes": []})
                    return
                img = cv2.imread(str(img_p))
                h, w = img.shape[:2]
                boxes = _load_labeled_boxes(split.labels_dir / f"{img_p.stem}.txt", w, h)
                self._send_json(
                    {
                        "boxes": [
                            {"x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2, "class_id": b.class_id}
                            for b in boxes
                        ]
                    }
                )
                return

            if parsed.path == "/image":
                ds_name = qs.get("dataset", [initial_dataset])[0]
                split_name = qs.get("split", [""])[0]
                name = Path(qs.get("name", [""])[0]).name
                if ds_name not in datasets or split_name not in datasets[ds_name].splits:
                    self.send_error(404)
                    return
                _, split = _get_split(ds_name, split_name)
                img_p = split.images_dir / name
                if not img_p.exists():
                    self.send_error(404)
                    return
                data = img_p.read_bytes()
                ctype = "image/png" if img_p.suffix.lower() == ".png" else "image/jpeg"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw_body.decode("utf-8") or "{}")

            if parsed.path == "/api/labels":
                ds_name = payload.get("dataset", initial_dataset)
                split_name = payload.get("split", "")
                name = Path(payload["name"]).name
                if ds_name not in datasets or split_name not in datasets[ds_name].splits:
                    self._send_json({"ok": False, "error": "Invalid dataset/split"}, status=400)
                    return
                ds, split = _get_split(ds_name, split_name)
                w = int(payload.get("width", 0))
                h = int(payload.get("height", 0))
                if w <= 0 or h <= 0:
                    img_p = split.images_dir / name
                    if img_p.exists():
                        img = cv2.imread(str(img_p))
                        if img is not None:
                            h, w = img.shape[:2]
                if w <= 0 or h <= 0:
                    self._send_json({"ok": False, "error": "Invalid image dimensions"}, status=400)
                    return
                boxes = [
                    LabeledBox(
                        x1=int(b["x1"]),
                        y1=int(b["y1"]),
                        x2=int(b["x2"]),
                        y2=int(b["y2"]),
                        class_id=int(b.get("class_id", 0)),
                    )
                    for b in payload.get("boxes", [])
                ]
                _save_labeled_boxes(split.labels_dir / f"{Path(name).stem}.txt", boxes, w, h)
                if split_name == "raw":
                    _clear_prelabeled(ds.root, Path(name).stem)
                self._send_json({"ok": True})
                return

            if parsed.path == "/api/skip":
                ds_name = payload.get("dataset", initial_dataset)
                split_name = payload.get("split", "")
                name = Path(payload["name"]).name
                if ds_name not in datasets or split_name not in datasets[ds_name].splits:
                    self._send_json({"ok": False}, status=400)
                    return
                ds, split = _get_split(ds_name, split_name)
                img_p = split.images_dir / name
                if img_p.exists():
                    skipped_dir = ds.root / "skipped"
                    skipped_dir.mkdir(parents=True, exist_ok=True)
                    lbl_p = split.labels_dir / f"{img_p.stem}.txt"
                    if lbl_p.exists():
                        shutil.move(str(lbl_p), str(skipped_dir / lbl_p.name))
                    shutil.move(str(img_p), str(skipped_dir / img_p.name))
                self._send_json({"ok": True})
                return

            if parsed.path == "/api/unskip":
                ds_name = payload.get("dataset", initial_dataset)
                split_name = payload.get("split", "")
                raw_name = str(payload.get("name", "") or "").strip()
                if ds_name not in datasets or split_name not in datasets[ds_name].splits:
                    self._send_json({"ok": False, "error": "Invalid dataset/split"}, status=400)
                    return
                ds, split = _get_split(ds_name, split_name)
                skipped_dir = ds.root / "skipped"
                if raw_name:
                    skipped_img = skipped_dir / Path(raw_name).name
                else:
                    # Fall back to most recently skipped image on disk
                    skipped_imgs = _list_images(skipped_dir)
                    if not skipped_imgs:
                        self._send_json({"ok": False, "error": "No skipped frames on disk"}, status=404)
                        return
                    skipped_img = max(skipped_imgs, key=lambda p: p.stat().st_mtime)

                if not skipped_img.exists():
                    self._send_json({"ok": False, "error": "Skipped image not found"}, status=404)
                    return
                name = skipped_img.name
                split.images_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(skipped_img), str(split.images_dir / name))
                skipped_lbl = skipped_dir / f"{Path(name).stem}.txt"
                if skipped_lbl.exists():
                    split.labels_dir.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(skipped_lbl), str(split.labels_dir / skipped_lbl.name))
                self._send_json({"ok": True, "name": name})
                return

            if parsed.path == "/api/split":
                ds_name = payload.get("dataset", initial_dataset)
                req_mode = str(payload.get("split_mode", split_mode) or split_mode)
                if ds_name not in datasets:
                    self._send_json({"ok": False, "error": "Unknown dataset"}, status=400)
                    return
                try:
                    data_yaml, n_tr, n_va = build_yolo_split(
                        datasets[ds_name].root,
                        val_ratio=val_ratio,
                        class_name=class_name,
                        split_mode=req_mode,
                    )
                    self._send_json({"ok": True, "train": n_tr, "valid": n_va, "split_mode": req_mode, "data_yaml": str(data_yaml)})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=400)
                return

            if parsed.path == "/api/roi/save":
                cfg_p = Path("config.yaml")
                result = {
                    "x_min": round(float(payload["x_min"]), 4),
                    "x_max": round(float(payload["x_max"]), 4),
                    "y_min": round(float(payload["y_min"]), 4),
                    "y_max": round(float(payload["y_max"]), 4),
                    "line_x": round(float(payload["line_x"]), 4),
                }
                raw = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
                raw = raw or {}
                raw["roi"] = result
                cfg_p.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
                self._send_json({"ok": True, "config_path": str(cfg_p), "roi": result})
                return

            self.send_error(404)

    server = HTTPServer(("127.0.0.1", port), _Handler)
    return server, initial_dataset


def run_interactive_labeler(
    dataset_dir: str | Path = "datasets",
    val_ratio: float = 0.15,
    class_name: str = "train_wheel",
    port: int = 8765,
    split_mode: str = "random",
) -> None:
    """Launch the multi-dataset browser YOLO labeler and open it in the default web browser."""
    server, initial_ds = create_labeler_server(
        dataset_dir, val_ratio=val_ratio, class_name=class_name, port=port, split_mode=split_mode
    )
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Axle Counter Studio running at {url} (initial dataset: {initial_ds})", flush=True)
    print("Tabs: / (Labeler) | /roi (ROI Picker) | /audit (Audit Report). Press Ctrl+C to stop.", flush=True)
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping labeler...", flush=True)
    finally:
        server.server_close()

    # Auto-build split for raw datasets that have labels
    datasets, _ = discover_datasets(dataset_dir, default_class=class_name)
    if initial_ds in datasets and "raw" in datasets[initial_ds].splits:
        raw_split = datasets[initial_ds].splits["raw"]
        if any(raw_split.labels_dir.glob("*.txt")):
            data_yaml, n_tr, n_va = build_yolo_split(
                datasets[initial_ds].root,
                val_ratio=val_ratio,
                class_name=class_name,
                split_mode=split_mode,
            )
            print(f"Dataset split ready: {n_tr} train / {n_va} valid -> {data_yaml}", flush=True)


_ROI_PICKER_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Axle Counter ROI Picker</title>
<style>
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #14171c; color: #e8edf2; display: flex; flex-direction: column; height: 100vh; user-select: none; }
  header { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 10px 16px; background: #1e232b; border-bottom: 1px solid #2e3542; }
  .nav-tabs { display: flex; gap: 4px; margin-right: 6px; }
  .nav-tab { text-decoration: none; color: #cbd5e1; background: #262e3d; border: 1px solid #475569; border-radius: 6px; padding: 5px 10px; font-size: 13px; font-weight: 600; }
  .nav-tab.active { background: #0284c7; border-color: #0369a1; color: #fff; }
  select { background: #262e3d; color: #f1f5f9; border: 1px solid #475569; border-radius: 6px; padding: 5px 8px; font-size: 13px; max-width: 260px; }
  .stat { font-weight: 600; color: #7dd3fc; font-size: 13px; }
  button { background: #2d3646; color: #f1f5f9; border: 1px solid #475569; border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 13px; }
  button:hover { background: #3b475c; }
  button.primary { background: #0284c7; border-color: #0369a1; }
  button.success { background: #16a34a; border-color: #15803d; }
  button.success:hover { background: #15803d; }
  input[type=range] { width: 220px; accent-color: #38bdf8; }
  main { flex: 1; display: flex; justify-content: center; align-items: center; overflow: hidden; padding: 12px; }
  canvas { max-width: 100%; max-height: 100%; border: 2px solid #334155; border-radius: 4px; cursor: crosshair; background: #000; }
  footer { padding: 8px 16px; background: #1e232b; border-top: 1px solid #2e3542; font-size: 12px; color: #94a3b8; display: flex; justify-content: space-between; gap: 12px; }
  code { color: #fde047; }
  #toast { position: fixed; bottom: 44px; right: 20px; background: #16a34a; color: #fff; padding: 10px 16px; border-radius: 6px; display: none; font-weight: 600; box-shadow: 0 4px 14px rgba(0,0,0,0.45); }
</style>
</head>
<body>
<header>
  <nav id="studioNav" class="nav-tabs" style="display:none">
    <a class="nav-tab" href="/">Labeler</a>
    <a class="nav-tab active" href="/roi">ROI Picker</a>
    <a class="nav-tab" href="/audit">Audit Report</a>
  </nav>
  <select id="clipSelect" style="display:none" onchange="onClipChange()"></select>
  <button onclick="stepFrame(-15)">&larr; -15 (P)</button>
  <input id="frameSlider" type="range" min="0" max="0" value="0" oninput="onSlider()" />
  <button onclick="stepFrame(15)">+15 (N) &rarr;</button>
  <span class="stat" id="frameStat">Frame 0 / 0</span>
  <button id="lineModeBtn" onclick="toggleLineMode()">Mode: Draw ROI</button>
  <button class="success" onclick="saveRoi()">Save to config.yaml</button>
</header>
<main>
  <canvas id="canvas"></canvas>
</main>
<footer>
  <div><b>Drag white handles:</b> Resize ROI edges &nbsp;|&nbsp; <b>Drag yellow line (or Right-Click):</b> Move counting line &nbsp;|&nbsp; <b>Drag empty:</b> New ROI &nbsp;|&nbsp; <b>P / N:</b> Step frame</div>
  <div id="coords"></div>
</footer>
<div id="toast"></div>
<script>
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const STUDIO_MODE = __STUDIO_MODE__;
let selectedVideo = '';
let meta = {width: 1280, height: 720, total_frames: 1, initial_frame: 0, hysteresis_px: 16, roi: {x_min: 0.05, x_max: 0.95, y_min: 0.45, y_max: 0.75, line_x: 0.5}};
let frameIdx = 0;
let roi = {x1: 64, y1: 324, x2: 1216, y2: 540};
let lineX = 640;
let lineMode = false;
// Interaction mode: 'none' | 'draw' | 'resize' | 'line'
let mode = 'none';
let resizeHandle = '';
let startPt = null;
let origRoi = null;
let imgObj = new Image();

function toast(msg, color='#16a34a') {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.background = color;
  el.style.display = 'block';
  setTimeout(() => { el.style.display = 'none'; }, 3000);
}

function toggleLineMode() {
  lineMode = !lineMode;
  const btn = document.getElementById('lineModeBtn');
  btn.textContent = lineMode ? 'Mode: Click Counting Line' : 'Mode: Draw ROI';
  btn.classList.toggle('primary', lineMode);
}

function getScaleFactor() {
  const rect = canvas.getBoundingClientRect();
  return rect.width > 0 ? canvas.width / rect.width : 1;
}

function normRect() {
  return {
    x1: Math.min(roi.x1, roi.x2),
    y1: Math.min(roi.y1, roi.y2),
    x2: Math.max(roi.x1, roi.x2),
    y2: Math.max(roi.y1, roi.y2),
  };
}

function getRoiHandles() {
  const r = normRect();
  const mx = (r.x1 + r.x2) / 2, my = (r.y1 + r.y2) / 2;
  return {
    nw: {x: r.x1, y: r.y1, cursor: 'nwse-resize'},
    n:  {x: mx,   y: r.y1, cursor: 'ns-resize'},
    ne: {x: r.x2, y: r.y1, cursor: 'nesw-resize'},
    e:  {x: r.x2, y: my,   cursor: 'ew-resize'},
    se: {x: r.x2, y: r.y2, cursor: 'nwse-resize'},
    s:  {x: mx,   y: r.y2, cursor: 'ns-resize'},
    sw: {x: r.x1, y: r.y2, cursor: 'nesw-resize'},
    w:  {x: r.x1, y: my,   cursor: 'ew-resize'},
  };
}

function hitTestRoi(pt) {
  const tol = Math.max(8, Math.round(11 * getScaleFactor()));
  const handles = getRoiHandles();
  for (const [hname, hp] of Object.entries(handles)) {
    if (Math.abs(pt.x - hp.x) <= tol && Math.abs(pt.y - hp.y) <= tol) {
      return {type: 'handle', handle: hname, cursor: hp.cursor};
    }
  }
  const r = normRect();
  if (Math.abs(pt.x - lineX) <= tol && pt.y >= r.y1 && pt.y <= r.y2) {
    return {type: 'line', handle: '', cursor: 'ew-resize'};
  }
  return {type: 'empty', handle: '', cursor: 'crosshair'};
}

function normalizedRoi() {
  const r = normRect();
  const w = Math.max(1, meta.width), h = Math.max(1, meta.height);
  return {
    x_min: Number((r.x1 / w).toFixed(4)),
    x_max: Number((r.x2 / w).toFixed(4)),
    y_min: Number((r.y1 / h).toFixed(4)),
    y_max: Number((r.y2 / h).toFixed(4)),
    line_x: Number((lineX / w).toFixed(4)),
  };
}

function redraw() {
  if (!canvas.width || !canvas.height) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(imgObj, 0, 0);

  const r = normRect();
  const sf = getScaleFactor();
  const lw = Math.max(2, Math.round(2 * sf));
  const hSize = Math.max(5, Math.round(5.5 * sf));

  // Cyan ROI box
  ctx.lineWidth = lw;
  ctx.strokeStyle = '#38bdf8';
  ctx.fillStyle = 'rgba(56, 189, 248, 0.10)';
  ctx.fillRect(r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1);
  ctx.strokeRect(r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1);

  // Orange hysteresis trigger band (line_x +/- hysteresis_px)
  const hpx = Math.max(0, meta.hysteresis_px || 0);
  if (hpx > 0) {
    const bx1 = Math.max(r.x1, lineX - hpx);
    const bx2 = Math.min(r.x2, lineX + hpx);
    ctx.fillStyle = 'rgba(251, 146, 60, 0.18)';
    ctx.fillRect(bx1, r.y1, Math.max(0, bx2 - bx1), r.y2 - r.y1);
    ctx.strokeStyle = '#fb923c';
    ctx.lineWidth = Math.max(1, Math.round(1.5 * sf));
    ctx.beginPath();
    ctx.moveTo(bx1, r.y1); ctx.lineTo(bx1, r.y2);
    ctx.moveTo(bx2, r.y1); ctx.lineTo(bx2, r.y2);
    ctx.stroke();
  }

  // Yellow center counting line
  ctx.lineWidth = lw;
  ctx.strokeStyle = '#facc15';
  ctx.beginPath();
  ctx.moveTo(lineX, r.y1);
  ctx.lineTo(lineX, r.y2);
  ctx.stroke();

  // 8 draggable white resize handles on ROI
  const handles = getRoiHandles();
  ctx.fillStyle = '#ffffff';
  ctx.strokeStyle = '#0f172a';
  ctx.lineWidth = Math.max(1, Math.round(1.2 * sf));
  for (const hp of Object.values(handles)) {
    ctx.fillRect(hp.x - hSize, hp.y - hSize, hSize * 2, hSize * 2);
    ctx.strokeRect(hp.x - hSize, hp.y - hSize, hSize * 2, hSize * 2);
  }

  const nr = normalizedRoi();
  document.getElementById('coords').innerHTML =
    `<code>y_min=${nr.y_min}, y_max=${nr.y_max}, line_x=${nr.line_x} (±${hpx}px)</code> &nbsp;(--roi-y ${nr.y_min},${nr.y_max})`;
}

function loadFrame(idx) {
  frameIdx = Math.max(0, Math.min(meta.total_frames - 1, idx));
  document.getElementById('frameSlider').value = String(frameIdx);
  document.getElementById('frameStat').textContent = `Frame ${frameIdx} / ${meta.total_frames - 1}`;
  imgObj = new Image();
  imgObj.onload = () => {
    canvas.width = imgObj.naturalWidth;
    canvas.height = imgObj.naturalHeight;
    redraw();
  };
  imgObj.src = STUDIO_MODE
    ? `/api/roi/frame?video=${encodeURIComponent(selectedVideo)}&idx=${frameIdx}&t=${Date.now()}`
    : `/frame?idx=${frameIdx}&t=${Date.now()}`;
}

function stepFrame(delta) { loadFrame(frameIdx + delta); }
function onSlider() { loadFrame(parseInt(document.getElementById('frameSlider').value, 10) || 0); }

function toImgCoords(e) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(canvas.width, Math.round((e.clientX - rect.left) * (canvas.width / rect.width)))),
    y: Math.max(0, Math.min(canvas.height, Math.round((e.clientY - rect.top) * (canvas.height / rect.height)))),
  };
}

canvas.addEventListener('mousedown', (e) => {
  if (e.button !== 0) return;
  const pt = toImgCoords(e);
  if (lineMode) {
    lineX = pt.x;
    mode = 'line';
    redraw();
    return;
  }
  const hit = hitTestRoi(pt);
  startPt = pt;
  if (hit.type === 'handle') {
    mode = 'resize';
    resizeHandle = hit.handle;
    origRoi = normRect();
  } else if (hit.type === 'line') {
    mode = 'line';
    lineX = pt.x;
  } else {
    mode = 'draw';
    roi = {x1: pt.x, y1: pt.y, x2: pt.x, y2: pt.y};
  }
  redraw();
});
canvas.addEventListener('mousemove', (e) => {
  const pt = toImgCoords(e);
  if (mode === 'none') {
    canvas.style.cursor = lineMode ? 'ew-resize' : hitTestRoi(pt).cursor;
    return;
  }
  if (mode === 'line') {
    lineX = pt.x;
  } else if (mode === 'resize' && origRoi) {
    const r = {...origRoi};
    if (resizeHandle.includes('w')) r.x1 = pt.x;
    if (resizeHandle.includes('e')) r.x2 = pt.x;
    if (resizeHandle.includes('n')) r.y1 = pt.y;
    if (resizeHandle.includes('s')) r.y2 = pt.y;
    roi = r;
  } else if (mode === 'draw' && startPt) {
    roi = {x1: startPt.x, y1: startPt.y, x2: pt.x, y2: pt.y};
  }
  redraw();
});
window.addEventListener('mouseup', (e) => {
  if (e.button === 0 && mode !== 'none') {
    const r = normRect();
    roi = {x1: r.x1, y1: r.y1, x2: Math.max(r.x1 + 10, r.x2), y2: Math.max(r.y1 + 10, r.y2)};
    mode = 'none';
    resizeHandle = '';
    origRoi = null;
    redraw();
  }
});
canvas.addEventListener('contextmenu', (e) => {
  e.preventDefault();
  lineX = toImgCoords(e).x;
  redraw();
});

async function saveRoi() {
  const payload = normalizedRoi();
  const res = await fetch(STUDIO_MODE ? '/api/roi/save' : '/api/save', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (data.ok) toast(`Saved ROI to ${data.config_path}`);
  else toast(data.error || 'Failed to save ROI', '#b91c1c');
}

async function loadSelectedVideoMeta() {
  const url = STUDIO_MODE
    ? `/api/roi/meta?video=${encodeURIComponent(selectedVideo)}`
    : '/api/meta';
  const res = await fetch(url);
  meta = await res.json();
  document.getElementById('frameSlider').max = String(Math.max(0, meta.total_frames - 1));
  const r = meta.roi;
  roi = {
    x1: Math.round(r.x_min * meta.width),
    y1: Math.round(r.y_min * meta.height),
    x2: Math.round(r.x_max * meta.width),
    y2: Math.round(r.y_max * meta.height),
  };
  lineX = Math.round(r.line_x * meta.width);
  if (!STUDIO_MODE || selectedVideo) loadFrame(meta.initial_frame || 0);
}

async function onClipChange() {
  selectedVideo = document.getElementById('clipSelect').value;
  await loadSelectedVideoMeta();
}

window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'SELECT') return;
  if (e.key === 'n' || e.key === 'N' || e.key === 'ArrowRight') stepFrame(15);
  else if (e.key === 'p' || e.key === 'P' || e.key === 'ArrowLeft') stepFrame(-15);
  else if (e.key === 'Enter') saveRoi();
});

(async function init() {
  if (STUDIO_MODE) {
    document.getElementById('studioNav').style.display = 'flex';
    const sel = document.getElementById('clipSelect');
    sel.style.display = 'inline-block';
    const res = await fetch('/api/roi/clips');
    const data = await res.json();
    sel.innerHTML = '';
    for (const c of (data.clips || [])) {
      const opt = document.createElement('option');
      opt.value = c;
      opt.textContent = c.replace('output/clips/', '');
      sel.appendChild(opt);
    }
    if (data.clips && data.clips.length) {
      selectedVideo = data.clips[0];
      sel.value = selectedVideo;
    }
  }
  await loadSelectedVideoMeta();
})();
</script>
</body>
</html>
"""


def create_roi_picker_server(
    video_path: str | Path,
    config_path: str | Path = "config.yaml",
    port: int = 8766,
) -> tuple[HTTPServer, dict]:
    """Create the browser-based ROI picker HTTPServer."""
    vid = Path(video_path)
    cap = cv2.VideoCapture(str(vid))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {vid}")
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    cfg_p = Path(config_path)
    init_roi = {"x_min": 0.05, "x_max": 0.95, "y_min": 0.45, "y_max": 0.75, "line_x": 0.50}
    hysteresis_px = 16
    if cfg_p.exists():
        raw_cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
        if isinstance(raw_cfg.get("roi"), dict):
            init_roi.update(raw_cfg["roi"])
        trk = (raw_cfg.get("counter") or {}).get("tracker") or {}
        if "hysteresis_px" in trk:
            hysteresis_px = int(trk["hysteresis_px"])

    saved_state: dict = {"roi": dict(init_roi)}

    class _RoiHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path == "/":
                body = _ROI_PICKER_HTML.replace("__STUDIO_MODE__", "false").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/meta":
                self._send_json(
                    {
                        "width": width,
                        "height": height,
                        "total_frames": total_frames,
                        "initial_frame": min(total_frames - 1, int(total_frames * 0.15)),
                        "hysteresis_px": hysteresis_px,
                        "roi": saved_state["roi"],
                        "config_path": str(cfg_p),
                    }
                )
                return

            if parsed.path == "/frame":
                req_idx = max(0, min(total_frames - 1, int(qs.get("idx", ["0"])[0])))
                c = cv2.VideoCapture(str(vid))
                c.set(cv2.CAP_PROP_POS_FRAMES, req_idx)
                ok, frame = c.read()
                c.release()
                if not ok or frame is None:
                    self.send_error(404)
                    return
                ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok_enc:
                    self.send_error(500)
                    return
                data = buf.tobytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw_body.decode("utf-8") or "{}")

            if parsed.path == "/api/save":
                result = {
                    "x_min": round(float(payload["x_min"]), 4),
                    "x_max": round(float(payload["x_max"]), 4),
                    "y_min": round(float(payload["y_min"]), 4),
                    "y_max": round(float(payload["y_max"]), 4),
                    "line_x": round(float(payload["line_x"]), 4),
                }
                saved_state["roi"] = result
                raw = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
                raw = raw or {}
                raw["roi"] = result
                cfg_p.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
                yaml_str = yaml.safe_dump({"roi": result}, sort_keys=False)
                print(f"\nSaved ROI to {cfg_p}:\n{yaml_str}", flush=True)
                self._send_json({"ok": True, "config_path": str(cfg_p), "roi": result, "yaml": yaml_str})
                return

            self.send_error(404)

    server = HTTPServer(("127.0.0.1", port), _RoiHandler)
    return server, saved_state


def run_roi_picker(
    video_path: str | Path,
    config_path: str | Path = "config.yaml",
    save_config: bool = False,
    port: int = 8766,
) -> dict[str, float]:
    """Launch the browser-based ROI and virtual counting-line picker."""
    server, saved_state = create_roi_picker_server(video_path, config_path=config_path, port=port)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"ROI Picker running at {url} (video: {video_path})", flush=True)
    print("Opening in your browser... Click 'Save to config.yaml' then press Ctrl+C here when done.", flush=True)
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping ROI picker...", flush=True)
    finally:
        server.server_close()

    return saved_state["roi"]
