"""Cross-check comparator between camera axle counts and Alstom Bragg fiber (FBG) logs."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from axle_counter.models import CrossCheckRow


def _load_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def compare_csvs(
    camera_csv: str | Path,
    fbg_csv: str | Path,
    tolerance_seconds: float = 15.0,
) -> list[CrossCheckRow]:
    """Match camera and FBG passages by nearest UTC timestamp within tolerance."""
    cam_rows = _load_csv(camera_csv)
    fbg_rows = _load_csv(fbg_csv)

    cam_parsed = [(i, _parse_ts(r["timestamp_utc"]), r) for i, r in enumerate(cam_rows)]
    fbg_parsed = [(j, _parse_ts(r["timestamp_utc"]), r) for j, r in enumerate(fbg_rows)]

    # Build candidate pairs within tolerance sorted by |dt|
    candidates: list[tuple[float, int, int]] = []
    for i, c_ts, _ in cam_parsed:
        for j, f_ts, _ in fbg_parsed:
            dt = (c_ts - f_ts).total_seconds()
            if abs(dt) <= tolerance_seconds:
                candidates.append((abs(dt), i, j))
    candidates.sort(key=lambda item: item[0])

    matched_cam: set[int] = set()
    matched_fbg: set[int] = set()
    results: list[CrossCheckRow] = []

    for _, i, j in candidates:
        if i in matched_cam or j in matched_fbg:
            continue
        matched_cam.add(i)
        matched_fbg.add(j)

        _, c_ts, c_row = cam_parsed[i]
        _, f_ts, f_row = fbg_parsed[j]
        c_axles = int(c_row["axle_count"])
        f_axles = int(f_row["axle_count"])
        dt = round((c_ts - f_ts).total_seconds(), 2)
        status = "MATCH" if c_axles == f_axles else "MISMATCH"
        results.append(
            CrossCheckRow(
                status=status,
                timestamp_utc=c_row["timestamp_utc"],
                camera_axles=c_axles,
                fbg_axles=f_axles,
                time_diff_seconds=dt,
                clip_path=c_row.get("clip_path", ""),
                debug_video_path=c_row.get("debug_video_path", ""),
            )
        )

    for i, _, c_row in cam_parsed:
        if i not in matched_cam:
            results.append(
                CrossCheckRow(
                    status="CAMERA_ONLY",
                    timestamp_utc=c_row["timestamp_utc"],
                    camera_axles=int(c_row["axle_count"]),
                    fbg_axles=None,
                    time_diff_seconds=None,
                    clip_path=c_row.get("clip_path", ""),
                    debug_video_path=c_row.get("debug_video_path", ""),
                )
            )

    for j, _, f_row in fbg_parsed:
        if j not in matched_fbg:
            results.append(
                CrossCheckRow(
                    status="FBG_ONLY",
                    timestamp_utc=f_row["timestamp_utc"],
                    camera_axles=None,
                    fbg_axles=int(f_row["axle_count"]),
                    time_diff_seconds=None,
                )
            )

    results.sort(key=lambda r: r.timestamp_utc)
    return results


def format_report(rows: list[CrossCheckRow]) -> str:
    """Render a concise Markdown/console cross-check report."""
    total = len(rows)
    matches = sum(1 for r in rows if r.status == "MATCH")
    mismatches = sum(1 for r in rows if r.status == "MISMATCH")
    cam_only = sum(1 for r in rows if r.status == "CAMERA_ONLY")
    fbg_only = sum(1 for r in rows if r.status == "FBG_ONLY")

    lines = [
        "=== Camera vs. Bragg Fiber (FBG) Cross-Check Report ===",
        f"Total Events: {total} | MATCH: {matches} | MISMATCH: {mismatches} | CAMERA_ONLY: {cam_only} | FBG_ONLY: {fbg_only}",
        "",
        "| Status | Timestamp (UTC) | Camera | FBG | dt (s) | Audit Video |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        cam_str = str(r.camera_axles) if r.camera_axles is not None else "-"
        fbg_str = str(r.fbg_axles) if r.fbg_axles is not None else "-"
        dt_str = f"{r.time_diff_seconds:+.2f}" if r.time_diff_seconds is not None else "-"
        audit = r.debug_video_path or r.clip_path or "-"
        lines.append(f"| {r.status} | {r.timestamp_utc} | {cam_str} | {fbg_str} | {dt_str} | {audit} |")
    return "\n".join(lines)
