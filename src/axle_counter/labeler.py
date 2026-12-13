"""Local frame extractor, multi-dataset YOLO utilities, and FastAPI Studio re-exports."""

from __future__ import annotations

import random
import re
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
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
    on_progress: Callable[[int, int, str], None] | None = None,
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

    total_to_copy = len(train_pairs) + len(val_pairs)
    copied = 0
    if on_progress is not None:
        on_progress(0, total_to_copy, "Preparing folders...")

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
            copied += 1
            if on_progress is not None:
                on_progress(copied, total_to_copy, f"Copying {split_name} ({copied}/{total_to_copy})...")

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
    if on_progress is not None:
        on_progress(total_to_copy, total_to_copy, "Done")
    return data_yaml, len(train_pairs), len(val_pairs)

from axle_counter.studio_api import (  # noqa: E402, F401
    create_labeler_server,
    create_roi_picker_app,
    create_roi_picker_server,
    create_studio_app,
    run_interactive_labeler,
    run_roi_picker,
)
