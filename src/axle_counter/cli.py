"""Command-line interface for the camera-based train axle counter POC."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

from axle_counter.compare import compare_csvs, format_report
from axle_counter.counter import count_clip, write_passages_csv
from axle_counter.doctor import doctor_to_json, format_doctor_report, run_doctor
from axle_counter.eval import evaluate_clips, format_eval_report, load_ground_truth, save_eval_json
from axle_counter.labeler import build_yolo_split, extract_frames, run_interactive_labeler, run_roi_picker
from axle_counter.models import AppConfig
from axle_counter.recorder import RingBufferRecorder
from axle_counter.schemas import export_schemas
from axle_counter.synth import generate_demo_suite
from axle_counter.watch import run_watch


def _cmd_synth(args: argparse.Namespace) -> None:
    metas, fbg_csv = generate_demo_suite(
        out_dir=args.out_dir,
        export_yolo_dataset=args.export_yolo_dataset,
    )
    print(f"Generated {len(metas)} synthetic clips in {args.out_dir}")
    for m in metas:
        print(f"  - {m['name']}: {m['num_axles']} axles ({m['direction']}) -> {m['clip_path']}")
    print(f"Mock FBG CSV: {fbg_csv}")


def _cmd_record(args: argparse.Namespace, config: AppConfig) -> None:
    recorder = RingBufferRecorder(config)
    clips = recorder.record(
        source_uri=args.source,
        output_dir=args.out_dir,
        max_clips=args.max_clips,
    )
    print(f"Saved {len(clips)} motion-triggered clip(s):")
    for c in clips:
        print(f"  - {c}")


def _cmd_count(args: argparse.Namespace, config: AppConfig) -> None:
    target = Path(args.input)
    if target.is_dir():
        clips = sorted(target.glob("*.mp4"))
    else:
        clips = [target]

    if args.weights:
        config.counter.yolo.weights = args.weights
    if args.tracker is not None:
        config.counter.yolo.tracker = args.tracker
    if args.conf is not None:
        config.counter.yolo.confidence = args.conf
    if args.target_classes:
        config.counter.yolo.target_classes = [c.strip() for c in args.target_classes.split(",") if c.strip()]
    if args.roi_y:
        y_min, y_max = [float(v) for v in args.roi_y.split(",")]
        config.roi.y_min, config.roi.y_max = y_min, y_max

    events = []
    for clip in clips:
        ev = count_clip(
            clip,
            config=config,
            backend=args.backend,
            save_debug_video=not args.no_debug_video,
        )
        events.append(ev)
        print(f"[{ev.backend}] {clip.name}: {ev.axle_count} axles ({ev.direction})")

    out_csv = write_passages_csv(events, args.output_csv or config.counter.output_csv, append=args.append)
    print(f"Wrote {len(events)} passage(s) to {out_csv}")


def _cmd_compare(args: argparse.Namespace, config: AppConfig) -> None:
    tol = args.tolerance if args.tolerance is not None else config.compare.tolerance_seconds
    rows = compare_csvs(args.camera_csv, args.fbg_csv, tolerance_seconds=tol)
    print(format_report(rows))


def _cmd_eval(args: argparse.Namespace, config: AppConfig) -> None:
    if args.weights:
        config.counter.yolo.weights = args.weights
    if args.tracker is not None:
        config.counter.yolo.tracker = args.tracker
    if args.conf is not None:
        config.counter.yolo.confidence = args.conf

    specs = load_ground_truth(args.manifest)
    summary = evaluate_clips(
        specs,
        config=config,
        backend=args.backend,
        save_debug_video=args.save_debug_video,
        only_name=args.only,
    )
    print(format_eval_report(summary))
    if args.out_json:
        out_p = save_eval_json(summary, args.out_json)
        print(f"\nSaved JSON report to {out_p}")


def _cmd_watch(args: argparse.Namespace, config: AppConfig) -> None:
    if args.weights:
        config.counter.yolo.weights = args.weights
    if args.tracker is not None:
        config.counter.yolo.tracker = args.tracker
    if args.conf is not None:
        config.counter.yolo.confidence = args.conf
    if args.max_disk_percent is not None:
        config.watch.max_disk_usage_percent = args.max_disk_percent

    events = run_watch(
        config=config,
        source_uri=args.source,
        backend=args.backend,
        max_clips=args.max_clips,
        save_debug_video=not args.no_debug_video,
    )
    print(f"[watch] Finished cleanly. Processed {len(events)} passage(s).")


def _cmd_train(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    data_yaml = Path(args.data_yaml).resolve()
    ds_root = data_yaml.parent
    raw = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}

    # Normalize Roboflow relative paths (e.g. "../train/images") to absolute dataset root
    resolved_yaml = ds_root / "data_resolved.yaml"
    resolved = dict(raw)
    resolved["path"] = ds_root.as_posix()
    for split, folder in (("train", "train/images"), ("val", "valid/images"), ("test", "test/images")):
        if (ds_root / folder).exists():
            resolved[split] = folder
    resolved_yaml.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    model = YOLO(args.model)
    results = model.train(
        data=str(resolved_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(Path(args.project).resolve()),
        name=args.name,
        exist_ok=True,
        workers=args.workers,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    out_weights = Path(args.out_weights)
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    if best_pt.exists():
        shutil.copy2(best_pt, out_weights)
        print(f"Saved best trained weights to {out_weights}")
    else:
        print(f"Training finished, but {best_pt} was not found.")


def _cmd_extract_frames(args: argparse.Namespace) -> None:
    saved = extract_frames(
        input_path=args.input,
        out_dir=args.out_dir,
        every=args.every,
        max_frames=args.max_frames,
        per_video_max=args.per_video_max,
    )
    print(f"Extracted {len(saved)} frame(s) into {Path(args.out_dir) / 'raw_images'}")


def _cmd_label(args: argparse.Namespace) -> None:
    if args.split_only:
        data_yaml, n_tr, n_va = build_yolo_split(
            args.dataset_dir,
            val_ratio=args.val_ratio,
            class_name=args.class_name,
            split_mode=args.split_mode,
        )
        print(f"Built {args.split_mode} split: {n_tr} train / {n_va} valid -> {data_yaml}")
    else:
        run_interactive_labeler(
            args.dataset_dir,
            val_ratio=args.val_ratio,
            class_name=args.class_name,
            port=args.port,
            split_mode=args.split_mode,
            host=args.host,
            field_mode=args.field_mode,
            no_browser=args.no_browser,
        )


def _cmd_roi_picker(args: argparse.Namespace) -> None:
    run_roi_picker(
        video_path=args.video,
        config_path=args.config,
        save_config=args.save_config,
        port=args.port,
    )


def _cmd_demo(args: argparse.Namespace, config: AppConfig) -> None:
    out_root = Path(args.out_dir)
    synth_dir = out_root / "synth"
    clips_dir = out_root / "clips"
    debug_dir = out_root / "debug"
    config.counter.debug_video_dir = str(debug_dir)

    print("1/4 Generating synthetic train videos + mock FBG CSV...")
    metas, fbg_csv = generate_demo_suite(synth_dir, export_yolo_dataset=args.export_yolo_dataset)

    print("2/4 Running RingBufferRecorder on synthetic streams...")
    recorder = RingBufferRecorder(config)
    recorded_clips: list[Path] = []
    for m in metas:
        recorded_clips.extend(recorder.record(source_uri=m["clip_path"], output_dir=clips_dir))
    print(f"    Captured {len(recorded_clips)} clip(s) in {clips_dir}")

    print(f"3/4 Counting axles ({args.backend} backend) & writing annotated audit videos...")
    events = [count_clip(c, config=config, backend=args.backend, save_debug_video=True) for c in recorded_clips]
    cam_csv = write_passages_csv(events, out_root / "camera_passages.csv", append=False)

    print("4/4 Cross-checking camera counts against mock FBG CSV...\n")
    rows = compare_csvs(cam_csv, fbg_csv, tolerance_seconds=config.compare.tolerance_seconds)
    print(format_report(rows))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="axle-counter",
        description="Camera-based train axle counter POC (record-then-process + FBG cross-check)",
    )
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config file")
    sub = parser.add_subparsers(dest="command", required=True)

    p_synth = sub.add_parser("synth", help="Generate synthetic train clips + mock FBG CSV")
    p_synth.add_argument("--out-dir", default="output/synth")
    p_synth.add_argument("--export-yolo-dataset", action="store_true")

    p_rec = sub.add_parser("record", help="Record motion-triggered clips from RTSP, webcam, or video")
    p_rec.add_argument("--source", default=None, help="RTSP URL, webcam index, or video file path")
    p_rec.add_argument("--out-dir", default=None)
    p_rec.add_argument("--max-clips", type=int, default=None)

    p_cnt = sub.add_parser("count", help="Count axles in a video clip or directory of clips")
    p_cnt.add_argument("input", help="Path to an MP4 clip or folder of MP4 clips")
    p_cnt.add_argument("--backend", choices=["classical", "yolo"], default=None)
    p_cnt.add_argument("--weights", default=None, help="YOLO weights path (.pt/.onnx/.ncnn)")
    p_cnt.add_argument("--tracker", default=None, help="Ultralytics tracker (bytetrack.yaml, botsort.yaml, or none)")
    p_cnt.add_argument("--conf", type=float, default=None, help="YOLO confidence threshold")
    p_cnt.add_argument("--target-classes", default=None, help="Comma-separated YOLO class names to count")
    p_cnt.add_argument("--roi-y", default=None, help="Override ROI y_min,y_max (e.g. 0.45,0.75)")
    p_cnt.add_argument("--output-csv", default=None)
    p_cnt.add_argument("--append", action="store_true")
    p_cnt.add_argument("--no-debug-video", action="store_true")

    p_trn = sub.add_parser("train", help="Fine-tune a YOLO wheel detector on a labeled dataset")
    p_trn.add_argument("data_yaml", help="Path to dataset data.yaml (e.g. datasets/train_wheels/data.yaml)")
    p_trn.add_argument("--model", default="yolo11n.pt", help="Base YOLO weights to fine-tune")
    p_trn.add_argument("--epochs", type=int, default=20)
    p_trn.add_argument("--imgsz", type=int, default=640)
    p_trn.add_argument("--batch", type=int, default=16)
    p_trn.add_argument("--device", default="0", help="CUDA device id (e.g. '0') or 'cpu'")
    p_trn.add_argument("--workers", type=int, default=4)
    p_trn.add_argument("--project", default="runs/train")
    p_trn.add_argument("--name", default="wheel_yolo11n")
    p_trn.add_argument("--out-weights", default="models/wheel_yolo11n.pt")

    p_cmp = sub.add_parser("compare", help="Compare camera_passages.csv against fbg_passages.csv")
    p_cmp.add_argument("camera_csv")
    p_cmp.add_argument("fbg_csv")
    p_cmp.add_argument("--tolerance", type=float, default=None)

    p_eval = sub.add_parser("eval", help="Benchmark axle counting against ground_truth_clips.yaml")
    p_eval.add_argument("manifest", nargs="?", default="ground_truth_clips.yaml", help="Path to ground-truth YAML")
    p_eval.add_argument("--backend", choices=["classical", "yolo"], default="yolo")
    p_eval.add_argument("--weights", default=None, help="YOLO weights path (.pt/.onnx/.ncnn)")
    p_eval.add_argument("--tracker", default=None, help="Ultralytics tracker (bytetrack.yaml, botsort.yaml, or none)")
    p_eval.add_argument("--conf", type=float, default=None, help="YOLO confidence threshold")
    p_eval.add_argument("--only", default=None, help="Evaluate only a single named clip")
    p_eval.add_argument("--save-debug-video", action="store_true", help="Write annotated debug MP4s during eval")
    p_eval.add_argument("--out-json", default=None, help="Save benchmark summary to a JSON file")

    p_watch = sub.add_parser("watch", help="Run unattended record + background count + disk-guard daemon")
    p_watch.add_argument("--source", default=None, help="RTSP URL, webcam index, or video file path")
    p_watch.add_argument("--backend", choices=["classical", "yolo"], default=None)
    p_watch.add_argument("--weights", default=None, help="YOLO weights path (.pt/.onnx/.ncnn)")
    p_watch.add_argument("--tracker", default=None, help="Ultralytics tracker (bytetrack.yaml, botsort.yaml, or none)")
    p_watch.add_argument("--conf", type=float, default=None, help="YOLO confidence threshold")
    p_watch.add_argument("--max-clips", type=int, default=None, help="Stop after recording N clips (useful for testing)")
    p_watch.add_argument("--max-disk-percent", type=float, default=None, help="Prune oldest clips above this disk usage %")
    p_watch.add_argument("--no-debug-video", action="store_true")

    p_ext = sub.add_parser("extract-frames", help="Extract frames from a video or folder for labeling")
    p_ext.add_argument("input", help="Path to an MP4 clip or folder of MP4 clips")
    p_ext.add_argument("--out-dir", default="datasets/eu_trains")
    p_ext.add_argument("--every", type=int, default=10, help="Extract every N-th frame")
    p_ext.add_argument("--max-frames", type=int, default=None)
    p_ext.add_argument("--per-video-max", type=int, default=None, help="Max frames per video (balanced across clips)")

    p_lbl = sub.add_parser("studio", help="Launch 3-tab browser Studio (Labeler | ROI Picker | Audit Report)")
    p_lbl.add_argument(
        "dataset_dir",
        nargs="?",
        default="datasets",
        help="Datasets root folder (default: datasets) or a specific dataset folder",
    )
    p_lbl.add_argument("--val-ratio", type=float, default=0.15)
    p_lbl.add_argument(
        "--split-mode",
        choices=["random", "block", "group"],
        default="random",
        help="Train/val split strategy: random, block (contiguous per video), or group (whole videos)",
    )
    p_lbl.add_argument("--class-name", default="train_wheel")
    p_lbl.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 on a Raspberry Pi for LAN access)")
    p_lbl.add_argument("--port", type=int, default=8765)
    p_lbl.add_argument(
        "--field-mode",
        action="store_true",
        help="Raspberry Pi / field mode: skip datasets, hide Labeler tab, open directly to /audit",
    )
    p_lbl.add_argument("--no-browser", action="store_true", help="Do not auto-open a local browser window")
    p_lbl.add_argument("--split-only", action="store_true", help="Skip browser UI and rebuild train/valid split + data.yaml")

    p_roi = sub.add_parser("roi-picker", help="Launch browser UI to pick wheel ROI and counting line")
    p_roi.add_argument("video", help="Path to a video clip")
    p_roi.add_argument("--port", type=int, default=8766)
    p_roi.add_argument("--save-config", action="store_true", help="Kept for compatibility; Save button writes --config YAML")

    p_demo = sub.add_parser("demo", help="Run full end-to-end synthetic demo")
    p_demo.add_argument("--out-dir", default="output")
    p_demo.add_argument("--backend", choices=["classical", "yolo"], default="classical")
    p_demo.add_argument("--export-yolo-dataset", action="store_true")

    p_doc = sub.add_parser("doctor", help="Run on-site pre-flight checks (RTSP, weights, NTP, disk, MQTT)")
    p_doc.add_argument("--source", default=None, help="Override video/RTSP source URI")
    p_doc.add_argument("--backend", choices=["classical", "yolo"], default=None)
    p_doc.add_argument("--weights", default=None, help="Override YOLO weights path")
    p_doc.add_argument("--skip-source", action="store_true", help="Skip opening the video/RTSP source")
    p_doc.add_argument("--json", action="store_true", help="Output JSON instead of human-readable text")

    p_sch = sub.add_parser("export-schemas", help="Export Pydantic JSON Schemas & AsyncAPI 3.0 MQTT contract")
    p_sch.add_argument("--out-dir", default="schemas", help="Output directory (default: schemas)")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = AppConfig.from_yaml(args.config)

    if args.command == "synth":
        _cmd_synth(args)
    elif args.command == "record":
        _cmd_record(args, config)
    elif args.command == "count":
        _cmd_count(args, config)
    elif args.command == "train":
        _cmd_train(args)
    elif args.command == "extract-frames":
        _cmd_extract_frames(args)
    elif args.command == "studio":
        _cmd_label(args)
    elif args.command == "roi-picker":
        _cmd_roi_picker(args)
    elif args.command == "compare":
        _cmd_compare(args, config)
    elif args.command == "eval":
        _cmd_eval(args, config)
    elif args.command == "watch":
        _cmd_watch(args, config)
    elif args.command == "demo":
        _cmd_demo(args, config)
    elif args.command == "doctor":
        results = run_doctor(
            config,
            source_uri=args.source,
            backend=args.backend,
            weights=args.weights,
            skip_source=args.skip_source,
        )
        if args.json:
            print(doctor_to_json(results))
        else:
            print(format_doctor_report(results))
        if any(r.status == "FAIL" for r in results):
            raise SystemExit(1)
    elif args.command == "export-schemas":
        written = export_schemas(args.out_dir)
        for p in written:
            print(f"Exported: {p}")


if __name__ == "__main__":
    main()
