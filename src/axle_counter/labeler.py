"""Local frame extractor, multi-dataset browser YOLO labeler, and ROI picker."""

from __future__ import annotations

import json
import mimetypes
import random
import re
import shutil
import webbrowser
from collections.abc import Iterable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import yaml

from axle_counter.compare import compare_csvs

PixelBox = tuple[int, int, int, int]  # (x1, y1, x2, y2)
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _serve_spa_index(
    handler: BaseHTTPRequestHandler,
    standalone_roi: bool = False,
    field_mode: bool = False,
) -> None:
    index_path = _STATIC_DIR / "index.html"
    if not index_path.exists():
        msg = b"Studio frontend not built. Run: cd web && npm install && npm run build"
        handler.send_response(503)
        handler.send_header("Content-Type", "text/plain; charset=utf-8")
        handler.send_header("Content-Length", str(len(msg)))
        handler.end_headers()
        handler.wfile.write(msg)
        return
    html = index_path.read_text(encoding="utf-8")
    flags: list[str] = []
    if standalone_roi:
        flags.append("window.__STANDALONE_ROI__ = true;")
    if field_mode:
        flags.append("window.__FIELD_MODE__ = true;")
    if flags:
        html = html.replace("</head>", f"<script>{' '.join(flags)}</script></head>", 1)
    body = html.encode("utf-8")
    handler.send_response(200)
    handler.send_header("Content-Type", "text/html; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _serve_static_asset(handler: BaseHTTPRequestHandler, req_path: str) -> bool:
    rel = req_path.lstrip("/")
    if not rel or ".." in Path(rel).parts:
        return False
    target = (_STATIC_DIR / rel).resolve()
    try:
        target.relative_to(_STATIC_DIR.resolve())
    except ValueError:
        return False
    if not target.is_file():
        return False
    data = target.read_bytes()
    ctype, _ = mimetypes.guess_type(target.name)
    handler.send_response(200)
    handler.send_header("Content-Type", ctype or "application/octet-stream")
    handler.send_header("Content-Length", str(len(data)))
    handler.send_header("Cache-Control", "public, max-age=31536000, immutable" if rel.startswith("assets/") else "no-cache")
    handler.end_headers()
    handler.wfile.write(data)
    return True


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


def create_labeler_server(
    target_path: str | Path,
    val_ratio: float = 0.15,
    class_name: str = "train_wheel",
    port: int = 8765,
    split_mode: str = "random",
    host: str = "127.0.0.1",
    field_mode: bool = False,
) -> tuple[HTTPServer, str]:
    """Create the Studio HTTPServer (returns server, initial_dataset_name).

    When field_mode=True (e.g. on a Raspberry Pi), dataset discovery is skipped and
    only the ROI Picker (/roi) and Audit Report (/audit) tabs are exposed.
    """
    if field_mode:
        datasets: dict[str, DatasetInfo] = {}
        initial_dataset = ""
    else:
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

            if parsed.path in ("/", "/roi", "/audit"):
                _serve_spa_index(self, standalone_roi=False, field_mode=field_mode)
                return

            if parsed.path.startswith("/assets/") and _serve_static_asset(self, parsed.path):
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
                    self._send_json({"ok": False, "error": f"Camera CSV not found: {cam_csv}"})
                    return
                if not fbg_csv.exists():
                    self._send_json({"ok": False, "error": f"FBG CSV not found: {fbg_csv}"})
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

    server = HTTPServer((host, port), _Handler)
    return server, initial_dataset


def run_interactive_labeler(
    dataset_dir: str | Path = "datasets",
    val_ratio: float = 0.15,
    class_name: str = "train_wheel",
    port: int = 8765,
    split_mode: str = "random",
    host: str = "127.0.0.1",
    field_mode: bool = False,
    no_browser: bool = False,
) -> None:
    """Launch the Studio HTTP server (full 3-tab mode or headless Raspberry Pi --field-mode)."""
    server, initial_ds = create_labeler_server(
        dataset_dir,
        val_ratio=val_ratio,
        class_name=class_name,
        port=port,
        split_mode=split_mode,
        host=host,
        field_mode=field_mode,
    )
    display_host = "127.0.0.1" if host == "0.0.0.0" else host
    default_path = "/audit" if field_mode else "/"
    url = f"http://{display_host}:{server.server_port}{default_path}"
    if field_mode:
        print(f"Axle Counter Studio (Field Mode) listening on http://{host}:{server.server_port}/audit", flush=True)
        print("Tabs: /roi (ROI Picker) | /audit (Audit Report). Press Ctrl+C to stop.", flush=True)
    else:
        print(f"Axle Counter Studio running at {url} (initial dataset: {initial_ds})", flush=True)
        print("Tabs: / (Labeler) | /roi (ROI Picker) | /audit (Audit Report). Press Ctrl+C to stop.", flush=True)
    if not no_browser and not field_mode:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping studio...", flush=True)
    finally:
        server.server_close()

    if field_mode:
        return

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
                _serve_spa_index(self, standalone_roi=True)
                return

            if parsed.path.startswith("/assets/") and _serve_static_asset(self, parsed.path):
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
