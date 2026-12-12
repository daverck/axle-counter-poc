"""Real-clip axle-counting evaluation benchmark."""

from __future__ import annotations

import json
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from axle_counter.counter import ClassicalWheelDetector, WheelDetector, YoloWheelDetector, count_clip
from axle_counter.models import AppConfig, ROIConfig


@dataclass
class EvalClipSpec:
    name: str
    path: str
    expected_axles: int | None = None
    expected_direction: str | None = None
    roi: dict[str, float] | None = None
    enabled: bool = True


@dataclass
class EvalClipResult:
    name: str
    status: str  # "EXACT", "ERROR", "MISSING", "SKIPPED"
    expected_axles: int | None
    predicted_axles: int | None = None
    error: int | None = None
    expected_direction: str | None = None
    predicted_direction: str = ""
    dir_match: bool | None = None
    elapsed_seconds: float = 0.0
    debug_video_path: str = ""


@dataclass
class EvalSummary:
    backend: str
    weights: str
    tracker: str
    results: list[EvalClipResult] = field(default_factory=list)
    evaluated_count: int = 0
    exact_matches: int = 0
    mae: float = 0.0
    max_abs_error: int = 0
    total_expected_axles: int = 0
    total_predicted_axles: int = 0
    total_seconds: float = 0.0


def load_ground_truth(yaml_path: str | Path) -> list[EvalClipSpec]:
    """Load clip ground-truth definitions from a YAML manifest."""
    p = Path(yaml_path)
    if not p.exists():
        raise FileNotFoundError(f"Ground-truth manifest not found: {p}")
    raw: dict[str, Any] = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    specs: list[EvalClipSpec] = []
    for item in raw.get("clips", []) or []:
        specs.append(
            EvalClipSpec(
                name=str(item["name"]),
                path=str(item["path"]),
                expected_axles=int(item["expected_axles"]) if item.get("expected_axles") is not None else None,
                expected_direction=str(item["expected_direction"]) if item.get("expected_direction") else None,
                roi=dict(item["roi"]) if isinstance(item.get("roi"), dict) else None,
                enabled=bool(item.get("enabled", True)),
            )
        )
    return specs


def evaluate_clips(
    specs: list[EvalClipSpec],
    config: AppConfig,
    backend: str | None = None,
    detector: WheelDetector | None = None,
    save_debug_video: bool = False,
    only_name: str | None = None,
    base_dir: str | Path | None = None,
) -> EvalSummary:
    """Run the axle counter across enabled ground-truth clips and compute accuracy metrics."""
    chosen_backend = backend or config.counter.backend
    weights_label = config.counter.yolo.weights if chosen_backend == "yolo" else "classical"
    tracker_label = config.counter.yolo.tracker if chosen_backend == "yolo" else "centroid"

    # Build detector once so YOLO weights are not reloaded per clip
    shared_detector = detector
    results: list[EvalClipResult] = []
    t_total_start = time.perf_counter()

    for spec in specs:
        if only_name and spec.name != only_name:
            continue
        if not spec.enabled or spec.expected_axles is None:
            results.append(
                EvalClipResult(
                    name=spec.name,
                    status="SKIPPED",
                    expected_axles=spec.expected_axles,
                    expected_direction=spec.expected_direction,
                )
            )
            continue

        clip_path = Path(spec.path)
        if not clip_path.is_absolute() and base_dir is not None:
            clip_path = Path(base_dir) / clip_path
        if not clip_path.exists():
            results.append(
                EvalClipResult(
                    name=spec.name,
                    status="MISSING",
                    expected_axles=spec.expected_axles,
                    expected_direction=spec.expected_direction,
                )
            )
            continue

        if shared_detector is None:
            if chosen_backend == "classical":
                shared_detector = ClassicalWheelDetector(config)
            elif chosen_backend == "yolo":
                shared_detector = YoloWheelDetector(config)
            else:
                raise ValueError(f"Unknown backend: {chosen_backend}")

        clip_cfg = deepcopy(config)
        if spec.roi:
            merged_roi = {
                "x_min": clip_cfg.roi.x_min,
                "x_max": clip_cfg.roi.x_max,
                "y_min": clip_cfg.roi.y_min,
                "y_max": clip_cfg.roi.y_max,
                "line_x": clip_cfg.roi.line_x,
            }
            merged_roi.update(spec.roi)
            clip_cfg.roi = ROIConfig(**merged_roi)

        t0 = time.perf_counter()
        event = count_clip(
            clip_path,
            config=clip_cfg,
            backend=chosen_backend,
            detector=shared_detector,
            save_debug_video=save_debug_video,
        )
        elapsed = round(time.perf_counter() - t0, 2)

        err = event.axle_count - spec.expected_axles
        dir_match = (
            (event.direction == spec.expected_direction)
            if spec.expected_direction is not None
            else None
        )
        results.append(
            EvalClipResult(
                name=spec.name,
                status="EXACT" if err == 0 else "ERROR",
                expected_axles=spec.expected_axles,
                predicted_axles=event.axle_count,
                error=err,
                expected_direction=spec.expected_direction,
                predicted_direction=event.direction,
                dir_match=dir_match,
                elapsed_seconds=elapsed,
                debug_video_path=event.debug_video_path,
            )
        )

    evaluated = [r for r in results if r.status in ("EXACT", "ERROR")]
    n_eval = len(evaluated)
    exact = sum(1 for r in evaluated if r.status == "EXACT")
    abs_errors = [abs(r.error or 0) for r in evaluated]
    mae = round(sum(abs_errors) / float(n_eval), 3) if n_eval else 0.0
    max_err = max(abs_errors) if abs_errors else 0
    total_exp = sum(r.expected_axles or 0 for r in evaluated)
    total_pred = sum(r.predicted_axles or 0 for r in evaluated)

    return EvalSummary(
        backend=chosen_backend,
        weights=weights_label,
        tracker=tracker_label,
        results=results,
        evaluated_count=n_eval,
        exact_matches=exact,
        mae=mae,
        max_abs_error=max_err,
        total_expected_axles=total_exp,
        total_predicted_axles=total_pred,
        total_seconds=round(time.perf_counter() - t_total_start, 2),
    )


def format_eval_report(summary: EvalSummary) -> str:
    """Render a console/Markdown benchmark report."""
    pct = (100.0 * summary.exact_matches / summary.evaluated_count) if summary.evaluated_count else 0.0
    lines = [
        f"=== Axle Counter Benchmark ({summary.backend} | weights={summary.weights} | tracker={summary.tracker}) ===",
        (
            f"Evaluated: {summary.evaluated_count} | Exact: {summary.exact_matches}/{summary.evaluated_count} ({pct:.1f}%) | "
            f"MAE: {summary.mae:.2f} | Max |Err|: {summary.max_abs_error} | "
            f"Total Axles: {summary.total_predicted_axles}/{summary.total_expected_axles} | Time: {summary.total_seconds:.1f}s"
        ),
        "",
        "| Clip | Status | Expected | Predicted | Error | Dir | Time (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summary.results:
        exp_s = str(r.expected_axles) if r.expected_axles is not None else "-"
        pred_s = str(r.predicted_axles) if r.predicted_axles is not None else "-"
        err_s = f"{r.error:+d}" if r.error is not None else "-"
        dir_s = r.predicted_direction or "-"
        if r.dir_match is False:
            dir_s += " (!)"
        t_s = f"{r.elapsed_seconds:.2f}" if r.status in ("EXACT", "ERROR") else "-"
        lines.append(f"| {r.name} | {r.status} | {exp_s} | {pred_s} | {err_s} | {dir_s} | {t_s} |")
    return "\n".join(lines)


def save_eval_json(summary: EvalSummary, out_path: str | Path) -> Path:
    """Save EvalSummary as formatted JSON for cross-run comparison."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    return p
