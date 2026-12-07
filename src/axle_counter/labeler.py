"""Local frame extractor, multi-dataset browser YOLO labeler, and ROI picker."""

from __future__ import annotations

from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import random
import shutil
from typing import Iterable
from urllib.parse import parse_qs, urlparse
import webbrowser

import cv2
import numpy as np
import yaml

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


def build_yolo_split(
    dataset_dir: str | Path,
    val_ratio: float = 0.15,
    class_name: str = "train_wheel",
    seed: int = 42,
) -> tuple[Path, int, int]:
    """Build train/ and valid/ YOLO folders + data.yaml from labeled raw_images/raw_labels."""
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
    rng.shuffle(labeled_pairs)

    n_val = max(1, int(round(len(labeled_pairs) * val_ratio))) if len(labeled_pairs) > 1 else 0
    val_pairs = labeled_pairs[:n_val]
    train_pairs = labeled_pairs[n_val:] if n_val < len(labeled_pairs) else labeled_pairs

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
  button { background: #2d3646; color: #f1f5f9; border: 1px solid #475569; border-radius: 6px; padding: 5px 10px; cursor: pointer; font-size: 13px; }
  button:hover { background: #3b475c; }
  button.primary { background: #0284c7; border-color: #0369a1; }
  button.primary:hover { background: #0369a1; }
  button.success { background: #16a34a; border-color: #15803d; }
  button.success:hover { background: #15803d; }
  button.danger { background: #b91c1c; border-color: #991b1b; }
  button.dirty { border-color: #facc15; color: #fde047; }
  main { flex: 1; display: flex; justify-content: center; align-items: center; overflow: hidden; padding: 10px; position: relative; }
  canvas { max-width: 100%; max-height: 100%; border: 2px solid #334155; border-radius: 4px; background: #000; }
  footer { padding: 7px 14px; background: #1e232b; border-top: 1px solid #2e3542; font-size: 12px; color: #94a3b8; display: flex; justify-content: space-between; gap: 12px; }
  #toast { position: fixed; bottom: 44px; right: 20px; background: #16a34a; color: #fff; padding: 10px 16px; border-radius: 6px; display: none; font-weight: 600; box-shadow: 0 4px 14px rgba(0,0,0,0.45); z-index: 99; }
</style>
</head>
<body>
<header>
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
  <button class="success" id="splitBtn" onclick="buildSplit()">Build Split</button>
</header>
<main>
  <canvas id="canvas"></canvas>
</main>
<footer>
  <div><b>Shift+Drag (or E):</b> Draw/superpose &nbsp;|&nbsp; <b>Drag handle:</b> Resize &nbsp;|&nbsp; <b>Drag box:</b> Move &nbsp;|&nbsp; <b>Ctrl+Z / Z:</b> Undo &nbsp;|&nbsp; <b>U:</b> Undo Skip &nbsp;|&nbsp; <b>H:</b> Only train_wheel &nbsp;|&nbsp; <b>Right-click / Del:</b> Delete</div>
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

// Interaction state: 'none' | 'draw' | 'move' | 'resize'
let mode = 'none';
let drawOnlyMode = false;
let wheelOnlyMode = false;
let undoStack = [];
let skippedStack = [];
let resizeHandle = '';
let startPt = null;
let currPt = null;
let origBox = null;
let preDragSnapshot = null;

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
  document.getElementById('splitBtn').style.display = activeSplit === 'raw' ? 'inline-block' : 'none';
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
  document.getElementById('splitBtn').style.display = activeSplit === 'raw' ? 'inline-block' : 'none';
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
    canvas.width = imgObj.naturalWidth;
    canvas.height = imgObj.naturalHeight;
    redraw();
  };
  imgObj.src = `/image?dataset=${encodeURIComponent(activeDataset)}&split=${encodeURIComponent(activeSplit)}&name=${encodeURIComponent(item.name)}&t=${Date.now()}`;
  updateStatus();
}

function updateStatus() {
  const preCount = allImages.filter(x => x.prelabeled).length;
  const reviewedCount = allImages.filter(x => x.labeled && !x.prelabeled).length;
  const newCount = allImages.filter(x => !x.labeled).length;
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
  const rect = canvas.getBoundingClientRect();
  return rect.width > 0 ? canvas.width / rect.width : 1;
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
  if (!canvas.width || !canvas.height) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(imgObj, 0, 0);

  const sf = getScaleFactor();
  const lw = Math.max(2, Math.round(2 * sf));
  const hSize = Math.max(5, Math.round(5 * sf));
  const fontSize = Math.max(12, Math.round(13 * sf));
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
      ctx.lineWidth = Math.max(1, Math.round(1.2 * sf));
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
  updateStatus();
}

function toImgCoords(e) {
  const rect = canvas.getBoundingClientRect();
  const sx = canvas.width / rect.width;
  const sy = canvas.height / rect.height;
  return {
    x: Math.max(0, Math.min(canvas.width, Math.round((e.clientX - rect.left) * sx))),
    y: Math.max(0, Math.min(canvas.height, Math.round((e.clientY - rect.top) * sy))),
  };
}

canvas.addEventListener('mousedown', (e) => {
  if (e.button !== 0 || !viewImages[idx]) return;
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
  const pt = toImgCoords(e);
  if (mode === 'none') {
    canvas.style.cursor = (drawOnlyMode || e.shiftKey) ? 'crosshair' : hitTest(pt).cursor;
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
    const nx1 = Math.max(0, Math.min(canvas.width - bw, origBox.x1 + dx));
    const ny1 = Math.max(0, Math.min(canvas.height - bh, origBox.y1 + dy));
    boxes[selectedIdx] = {x1: nx1, y1: ny1, x2: nx1 + bw, y2: ny1 + bh, class_id: origBox.class_id};
    if (dx !== 0 || dy !== 0) markDirty(true);
  }
  redraw();
});

window.addEventListener('mouseup', (e) => {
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
  if (!item || !canvas.width || !canvas.height) return;
  await fetch('/api/labels', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      dataset: activeDataset,
      split: activeSplit,
      name: item.name,
      width: canvas.width,
      height: canvas.height,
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
  const res = await fetch('/api/split', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({dataset: activeDataset}),
  });
  const data = await res.json();
  if (data.ok) {
    toast(`Split built: ${data.train} train / ${data.valid} valid -> data.yaml`);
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


def create_labeler_server(
    target_path: str | Path,
    val_ratio: float = 0.15,
    class_name: str = "train_wheel",
    port: int = 8765,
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
                if ds_name not in datasets:
                    self._send_json({"ok": False, "error": "Unknown dataset"}, status=400)
                    return
                try:
                    data_yaml, n_tr, n_va = build_yolo_split(
                        datasets[ds_name].root, val_ratio=val_ratio, class_name=class_name
                    )
                    self._send_json({"ok": True, "train": n_tr, "valid": n_va, "data_yaml": str(data_yaml)})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, status=400)
                return

            self.send_error(404)

    server = HTTPServer(("127.0.0.1", port), _Handler)
    return server, initial_dataset


def run_interactive_labeler(
    dataset_dir: str | Path = "datasets",
    val_ratio: float = 0.15,
    class_name: str = "train_wheel",
    port: int = 8765,
) -> None:
    """Launch the multi-dataset browser YOLO labeler and open it in the default web browser."""
    server, initial_ds = create_labeler_server(
        dataset_dir, val_ratio=val_ratio, class_name=class_name, port=port
    )
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"YOLO Labeler running at {url} (initial dataset: {initial_ds})", flush=True)
    print("Opening in your browser... Press Ctrl+C in this terminal when finished.", flush=True)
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
                datasets[initial_ds].root, val_ratio=val_ratio, class_name=class_name
            )
            print(f"Dataset split ready: {n_tr} train / {n_va} valid -> {data_yaml}", flush=True)


def run_roi_picker(
    video_path: str | Path,
    config_path: str | Path = "config.yaml",
    save_config: bool = False,
) -> dict[str, float]:
    """Interactive OpenCV tool to pick wheel ROI (left-drag) and counting line (right-click)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    frame_idx = min(total_frames - 1, int(total_frames * 0.15))

    def _read_at(i: int) -> np.ndarray:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        if not ok:
            raise RuntimeError(f"Failed to read frame {i} from {video_path}")
        return fr

    frame = _read_at(frame_idx)
    h, w = frame.shape[:2]
    scale = min(1.0, 1280.0 / float(w))

    state = {
        "roi": (int(w * 0.05), int(h * 0.45), int(w * 0.95), int(h * 0.75)),
        "line_x": int(w * 0.50),
        "dragging": False,
        "start_pt": (0, 0),
    }

    win_name = "Axle Counter ROI Picker"
    print(f"Opening ROI picker for {video_path}...", flush=True)
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, int(w * scale), int(h * scale))
    cv2.moveWindow(win_name, 80, 50)

    def _on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        ox = max(0, min(w - 1, int(round(x / scale))))
        oy = max(0, min(h - 1, int(round(y / scale))))
        if event == cv2.EVENT_LBUTTONDOWN:
            state["dragging"] = True
            state["start_pt"] = (ox, oy)
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
            sx, sy = state["start_pt"]
            state["roi"] = (min(sx, ox), min(sy, oy), max(sx, ox), max(sy, oy))
        elif event == cv2.EVENT_LBUTTONUP and state["dragging"]:
            state["dragging"] = False
            sx, sy = state["start_pt"]
            if abs(ox - sx) >= 10 and abs(oy - sy) >= 10:
                state["roi"] = (min(sx, ox), min(sy, oy), max(sx, ox), max(sy, oy))
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["line_x"] = ox

    cv2.setMouseCallback(win_name, _on_mouse)

    try:
        while True:
            disp = cv2.resize(frame, (int(w * scale), int(h * scale)))
            x1, y1, x2, y2 = state["roi"]
            lx = state["line_x"]
            cv2.rectangle(disp, (int(x1 * scale), int(y1 * scale)), (int(x2 * scale), int(y2 * scale)), (255, 200, 0), 2)
            cv2.line(disp, (int(lx * scale), int(y1 * scale)), (int(lx * scale), int(y2 * scale)), (0, 255, 255), 2)

            hud = (
                f"Frame {frame_idx}/{total_frames - 1} | Left-Drag=ROI  Right-Click=Line  "
                "N/P=Step Frame  Enter/Space=Confirm  Q=Quit"
            )
            cv2.rectangle(disp, (0, 0), (disp.shape[1], 32), (25, 25, 25), -1)
            cv2.putText(disp, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(win_name, disp)

            key = cv2.waitKey(20) & 0xFF
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (13, ord(" "), ord("q"), ord("Q"), 27):
                break
            elif key in (ord("n"), ord("N")):
                frame_idx = min(total_frames - 1, frame_idx + 15)
                frame = _read_at(frame_idx)
            elif key in (ord("p"), ord("P")):
                frame_idx = max(0, frame_idx - 15)
                frame = _read_at(frame_idx)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    x1, y1, x2, y2 = state["roi"]
    result = {
        "x_min": round(x1 / float(w), 4),
        "x_max": round(x2 / float(w), 4),
        "y_min": round(y1 / float(h), 4),
        "y_max": round(y2 / float(h), 4),
        "line_x": round(state["line_x"] / float(w), 4),
    }
    print("Selected ROI (normalized):")
    print(yaml.safe_dump({"roi": result}, sort_keys=False))

    if save_config:
        cfg_p = Path(config_path)
        raw = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
        raw = raw or {}
        raw["roi"] = result
        cfg_p.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        print(f"Updated ROI in {cfg_p}")

    return result
