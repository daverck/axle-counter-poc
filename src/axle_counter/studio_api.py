"""FastAPI + Uvicorn HTTP/OpenAPI server for Axle Counter Studio and standalone ROI Picker."""

from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import os
import shutil
import socket
import subprocess
import sys
import threading
import uuid
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import cv2
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response

from axle_counter.compare import compare_csvs
from axle_counter.doctor import run_doctor
from axle_counter.eval import evaluate_clips, load_ground_truth
from axle_counter.models import AppConfig, _read_env_field_value, redact_uri_credentials
from axle_counter.schemas import (
    CameraConfigRequest,
    EvalRunRequest,
    HealthApiResponse,
    MqttSettingsRequest,
    SaveGroundTruthRequest,
    SaveLabelsRequest,
    SaveRoiRequest,
    SkipRequest,
    SplitRequest,
    TrainRequest,
)

_STATIC_DIR = Path(__file__).resolve().parent / "static"


_WEB_SAFE_FOURCCS = {"avc1", "h264", "H264", "X264", "vp80", "VP80", "vp90", "VP90", "av01"}
_TRANSCODE_LOCK = threading.Lock()


def _video_fourcc(vpath: Path) -> str:
    cap = cv2.VideoCapture(str(vpath))
    try:
        fc = int(cap.get(cv2.CAP_PROP_FOURCC))
    finally:
        cap.release()
    return "".join(chr((fc >> (8 * i)) & 0xFF) for i in range(4))


def _ensure_web_playable(vpath: Path) -> Path:
    """Return a browser-playable H.264 MP4 path (transcoding OpenCV FMP4/mp4v clips once into cache)."""
    if _video_fourcc(vpath) in _WEB_SAFE_FOURCCS:
        return vpath

    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        try:
            import imageio_ffmpeg

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return vpath

    cache_dir = Path("output/.web_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    mtime_tag = int(vpath.stat().st_mtime)
    cached = cache_dir / f"{vpath.stem}_{mtime_tag}_h264.mp4"
    if cached.exists() and cached.stat().st_size > 0:
        return cached

    with _TRANSCODE_LOCK:
        if cached.exists() and cached.stat().st_size > 0:
            return cached
        tmp_out = cached.with_suffix(".tmp.mp4")
        proc = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(vpath),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(tmp_out),
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and tmp_out.exists() and tmp_out.stat().st_size > 0:
            tmp_out.replace(cached)
            return cached
        tmp_out.unlink(missing_ok=True)
    return vpath


def _resolve_within_roots(raw_path: str, allowed_roots: list[Path]) -> Path | None:
    """Resolve raw_path and ensure it lies strictly inside one of allowed_roots (blocks path traversal)."""
    if not raw_path or not raw_path.strip():
        return None
    try:
        candidate = Path(raw_path).resolve()
    except OSError:
        return None
    for root in allowed_roots:
        try:
            candidate.relative_to(root.resolve())
            return candidate
        except ValueError:
            continue
    return None


def _compose_camera_uri(uri: str, username: str = "", password: str = "") -> str:
    raw = uri.strip()
    if not raw or "://" not in raw:
        return raw
    parts = urlsplit(raw)
    host = parts.hostname or ""
    if not host:
        return raw
    port_part = f":{parts.port}" if parts.port else ""
    user = username.strip() or (parts.username or "")
    pwd = password if password != "" else (parts.password or "")
    if user:
        userinfo = f"{quote(user, safe='')}:{quote(pwd, safe='')}@" if pwd else f"{quote(user, safe='')}@"
    else:
        userinfo = ""
    netloc = f"{userinfo}{host}{port_part}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def _strip_uri_credentials(uri: str) -> tuple[str, str, bool]:
    """Return (uri_without_userinfo, username, has_password)."""
    raw = uri.strip()
    if "://" not in raw:
        return raw, "", False
    parts = urlsplit(raw)
    host = parts.hostname or ""
    if not host:
        return raw, "", False
    port_part = f":{parts.port}" if parts.port else ""
    clean = urlunsplit((parts.scheme, f"{host}{port_part}", parts.path, parts.query, parts.fragment))
    return clean, parts.username or "", bool(parts.password)


def _write_env_field_key(key: str, value: str | None, env_file: Path = Path(".env.field")) -> None:
    lines: list[str] = []
    if env_file.exists():
        for ln in env_file.read_text(encoding="utf-8").splitlines():
            if ln.strip().startswith(f"{key}="):
                continue
            lines.append(ln)
    if value is not None:
        lines.append(f"{key}={value}")
    if lines:
        env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        if sys.platform != "win32":
            try:
                os.chmod(env_file, 0o600)
            except OSError:
                pass
    elif env_file.exists():
        env_file.unlink(missing_ok=True)


def _render_spa_html(standalone_roi: bool = False, field_mode: bool = False) -> Response:
    index_path = _STATIC_DIR / "index.html"
    if not index_path.exists():
        return PlainTextResponse(
            "Studio frontend not built. Run: cd web && pnpm install && pnpm build",
            status_code=503,
        )
    html = index_path.read_text(encoding="utf-8")
    flags: list[str] = []
    if standalone_roi:
        flags.append("window.__STANDALONE_ROI__ = true;")
    if field_mode:
        flags.append("window.__FIELD_MODE__ = true;")
    if flags:
        html = html.replace("</head>", f"<script>{' '.join(flags)}</script></head>", 1)
    return HTMLResponse(content=html)


def _serve_asset(asset_path: str) -> Response:
    rel = f"assets/{asset_path.lstrip('/')}"
    if ".." in Path(rel).parts:
        raise HTTPException(status_code=404)
    target = (_STATIC_DIR / rel).resolve()
    try:
        target.relative_to(_STATIC_DIR.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=404) from exc
    if not target.is_file():
        raise HTTPException(status_code=404)
    ctype, _ = mimetypes.guess_type(target.name)
    return Response(
        content=target.read_bytes(),
        media_type=ctype or "application/octet-stream",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


class UvicornServerAdapter:
    """HTTPServer-compatible lifecycle wrapper around uvicorn.Server (supports ephemeral port=0)."""

    def __init__(self, app: FastAPI, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.app = app
        self.host = host
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(64)
        self.server_port: int = int(self._sock.getsockname()[1])
        config = uvicorn.Config(
            app,
            host=host,
            port=self.server_port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        self._running = False

    def serve_forever(self) -> None:
        self._running = True
        try:
            if threading.current_thread() is not threading.main_thread():
                # Disable uvicorn's own signal handlers only when run inside worker threads (e.g. pytest)
                self._server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
            if sys.platform == "win32":
                # Python 3.13 + uvicorn ignores set_event_loop_policy(); pass loop_factory=SelectorEventLoop
                # directly so browser-aborted HTTP 206 video ranges don't spam Proactor WinError 10054.
                asyncio.run(
                    self._server.serve(sockets=[self._sock]),
                    loop_factory=asyncio.SelectorEventLoop,
                )
            else:
                self._server.run(sockets=[self._sock])
        finally:
            self._running = False
            try:
                self._sock.close()
            except OSError:
                pass

    def shutdown(self) -> None:
        self._server.should_exit = True

    def server_close(self) -> None:
        if not self._running:
            try:
                self._sock.close()
            except OSError:
                pass


def create_studio_app(
    target_path: str | Path,
    val_ratio: float = 0.15,
    class_name: str = "train_wheel",
    split_mode: str = "random",
    field_mode: bool = False,
    allowed_roots: list[Path] | None = None,
) -> tuple[FastAPI, str]:
    """Build the FastAPI application for Axle Counter Studio (full 3-tab or --field-mode)."""
    from axle_counter.labeler import (
        DatasetInfo,
        DatasetSplit,
        LabeledBox,
        _list_images,
        _load_labeled_boxes,
        _save_labeled_boxes,
        build_yolo_split,
        discover_datasets,
    )

    safe_roots = [p.resolve() for p in allowed_roots] if allowed_roots is not None else [Path("output").resolve()]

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

    app = FastAPI(
        title="Axle Counter Studio API",
        version="1.0.0",
        description=(
            "FastAPI backend for Axle Counter Studio: YOLO wheel labeler, ROI & hysteresis calibrator, "
            "FBG cross-check audit report, and live field daemon health."
        ),
    )

    # --- SPA & Static Assets ---

    @app.get("/", include_in_schema=False)
    @app.get("/roi", include_in_schema=False)
    @app.get("/ground-truth", include_in_schema=False)
    @app.get("/audit", include_in_schema=False)
    @app.get("/settings", include_in_schema=False)
    def spa_index() -> Response:
        return _render_spa_html(standalone_roi=False, field_mode=field_mode)

    @app.get("/assets/{asset_path:path}", include_in_schema=False)
    def static_assets(asset_path: str) -> Response:
        return _serve_asset(asset_path)

    # --- Field & Audit Endpoints ---

    @app.get("/api/health", response_model=HealthApiResponse, tags=["Field & Audit"])
    def get_health() -> HealthApiResponse:
        """Return live watch daemon heartbeat (disk usage, NTP clock sync, MQTT status, last passage)."""
        hb_path = Path("output/watch_heartbeat.json")
        if not hb_path.exists():
            return HealthApiResponse(exists=False, heartbeat=None)
        try:
            hb_data = json.loads(hb_path.read_text(encoding="utf-8"))
            return HealthApiResponse(exists=True, heartbeat=hb_data)
        except json.JSONDecodeError:
            return HealthApiResponse(exists=False, heartbeat=None)

    @app.get("/api/audit/csvs", tags=["Field & Audit"])
    def list_audit_csvs() -> dict[str, list[str]]:
        """List discovered CSV passage logs under output/ for quick selection in /audit."""
        out_root = Path("output")
        found = sorted(p.as_posix() for p in out_root.rglob("*.csv")) if out_root.exists() else []
        return {"csvs": found}

    @app.get("/api/audit", tags=["Field & Audit"])
    def get_audit(
        camera_csv: str = Query(default="output/camera_passages.csv"),
        reference_csv: str | None = Query(default=None, description="Reference sensor CSV (e.g. magnetic head ELS-95/96)."),
        fbg_csv: str | None = Query(default=None, description="Alias for reference_csv."),
        tolerance: float = Query(default=15.0, ge=0.0),
    ) -> dict[str, Any]:
        """Cross-check Camera CSV against a Reference Sensor CSV (e.g. Magnetic Head) within time tolerance."""
        ref_raw = reference_csv or fbg_csv or "output/magnetic_passages.csv"
        cam_p = _resolve_within_roots(camera_csv, safe_roots)
        ref_p = _resolve_within_roots(ref_raw, safe_roots)
        if cam_p is None:
            return {"ok": False, "error": f"Camera CSV path must be inside output/: {camera_csv}"}
        if ref_p is None:
            return {"ok": False, "error": f"Reference CSV path must be inside output/: {ref_raw}"}
        if not cam_p.exists():
            return {"ok": False, "error": f"Camera CSV not found: {cam_p}"}
        if not ref_p.exists():
            return {"ok": False, "error": f"Reference CSV not found: {ref_p}"}
        rows = compare_csvs(cam_p, ref_p, tolerance_seconds=tolerance)
        matches = sum(1 for r in rows if r.status == "MATCH")
        mismatches = sum(1 for r in rows if r.status == "MISMATCH")
        cam_only = sum(1 for r in rows if r.status == "CAMERA_ONLY")
        ref_only = sum(1 for r in rows if r.status == "FBG_ONLY")
        matched_total = matches + mismatches
        dts = [abs(r.time_diff_seconds) for r in rows if r.time_diff_seconds is not None]
        total_ref_axles = sum(r.fbg_axles or 0 for r in rows if r.status in ("MATCH", "MISMATCH"))
        return {
            "ok": True,
            "summary": {
                "total": len(rows),
                "matches": matches,
                "mismatches": mismatches,
                "camera_only": cam_only,
                "reference_only": ref_only,
                "fbg_only": ref_only,
                "matched_total": matched_total,
                "match_rate_percent": (100.0 * matches / matched_total) if matched_total else 0.0,
                "total_camera_axles": sum(r.camera_axles or 0 for r in rows if r.status in ("MATCH", "MISMATCH")),
                "total_reference_axles": total_ref_axles,
                "total_fbg_axles": total_ref_axles,
                "max_abs_dt": max(dts) if dts else None,
            },
            "rows": [
                {
                    "status": "REF_ONLY" if r.status == "FBG_ONLY" else r.status,
                    "timestamp_utc": r.timestamp_utc,
                    "camera_axles": r.camera_axles,
                    "reference_axles": r.fbg_axles,
                    "fbg_axles": r.fbg_axles,
                    "time_diff_seconds": r.time_diff_seconds,
                    "clip_path": r.clip_path,
                    "debug_video_path": r.debug_video_path,
                }
                for r in rows
            ],
        }

    @app.get("/video", tags=["Field & Audit"])
    def stream_video(path: str = Query(default="")) -> FileResponse:
        """Stream an audit/ground-truth MP4 clip inside output/ (auto-transcoding non-H.264 OpenCV clips)."""
        vpath = _resolve_within_roots(path, safe_roots)
        if vpath is None:
            raise HTTPException(status_code=403, detail="Video path must be inside output/")
        if not vpath.exists() or vpath.suffix.lower() not in (".mp4", ".webm", ".avi"):
            raise HTTPException(status_code=404, detail="Video clip not found")
        playable = _ensure_web_playable(vpath)
        return FileResponse(path=str(playable), media_type="video/mp4")

    # --- Camera / RTSP Configuration Endpoints ---

    @app.get("/api/camera/config", tags=["Camera"])
    def get_camera_config() -> dict[str, Any]:
        """Return current camera source configuration with password redacted."""
        cfg = AppConfig.from_yaml("config.yaml")
        env_set = bool(os.environ.get("AXLE_RTSP_URI", "").strip())
        env_file_exists = Path(".env.field").exists() and "AXLE_RTSP_URI=" in Path(".env.field").read_text(
            encoding="utf-8"
        )
        source_origin = "env" if env_set else (".env.field" if env_file_exists else "config.yaml")
        clean_uri, username, has_password = _strip_uri_credentials(cfg.source.uri)
        return {
            "uri": clean_uri,
            "redacted_uri": redact_uri_credentials(cfg.source.uri),
            "username": username,
            "has_password": has_password,
            "fps": cfg.source.fps,
            "reconnect_delay_seconds": cfg.source.reconnect_delay_seconds,
            "source_origin": source_origin,
        }

    @app.post("/api/camera/save", tags=["Camera"])
    def save_camera_config(payload: CameraConfigRequest) -> dict[str, Any]:
        """Save camera FPS/reconnect to config.yaml and store RTSP credentials safely in gitignored .env.field."""
        cfg_p = Path("config.yaml")
        raw = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
        raw = raw or {}
        src_cfg = dict(raw.get("source") or {})
        src_cfg["fps"] = float(payload.fps)
        src_cfg["reconnect_delay_seconds"] = float(payload.reconnect_delay_seconds)

        # Preserve existing password if user left password blank while updating host/fps
        existing_cfg = AppConfig.from_yaml(cfg_p)
        existing_parts = urlsplit(existing_cfg.source.uri) if "://" in existing_cfg.source.uri else None
        effective_pwd = payload.password
        if not effective_pwd and payload.username and existing_parts and existing_parts.password:
            effective_pwd = existing_parts.password

        composed = _compose_camera_uri(payload.uri, payload.username, effective_pwd)
        has_secret = bool(effective_pwd) or ("://" in composed and "@" in composed)

        if has_secret or composed.lower().startswith("rtsp://"):
            _write_env_field_key("AXLE_RTSP_URI", composed)
            os.environ["AXLE_RTSP_URI"] = composed
            saved_where = ".env.field (gitignored)"
        else:
            src_cfg["uri"] = composed
            _write_env_field_key("AXLE_RTSP_URI", None)
            os.environ.pop("AXLE_RTSP_URI", None)
            saved_where = str(cfg_p)

        raw["source"] = src_cfg
        cfg_p.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        return {
            "ok": True,
            "redacted_uri": redact_uri_credentials(composed),
            "saved_to": saved_where,
            "fps": payload.fps,
            "reconnect_delay_seconds": payload.reconnect_delay_seconds,
        }

    @app.post("/api/camera/test", tags=["Camera"])
    def test_camera_connection(payload: CameraConfigRequest) -> dict[str, Any]:
        """Open the camera/RTSP URI, grab one live frame, and return a base64 JPEG preview."""
        existing_cfg = AppConfig.from_yaml("config.yaml")
        existing_parts = urlsplit(existing_cfg.source.uri) if "://" in existing_cfg.source.uri else None
        effective_pwd = payload.password
        if not effective_pwd and payload.username and existing_parts and existing_parts.password:
            effective_pwd = existing_parts.password

        composed = _compose_camera_uri(payload.uri, payload.username, effective_pwd)
        safe_uri = redact_uri_credentials(composed)
        src: int | str = int(composed) if composed.isdigit() else composed
        cap = cv2.VideoCapture(src)
        try:
            if not cap.isOpened():
                return {"ok": False, "error": f"Unable to open camera source: {safe_uri}"}
            ok, frame = cap.read()
            if not ok or frame is None:
                return {"ok": False, "error": f"Connected to {safe_uri}, but could not read a frame"}
            h, w = frame.shape[:2]
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if w > 640:
                scale = 640.0 / float(w)
                preview = cv2.resize(frame, (640, max(1, int(round(h * scale)))))
            else:
                preview = frame
            ok_enc, buf = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if not ok_enc:
                return {"ok": False, "error": "Captured frame but JPEG encoding failed"}
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            return {
                "ok": True,
                "redacted_uri": safe_uri,
                "width": w,
                "height": h,
                "fps": round(fps, 1),
                "snapshot_data_url": f"data:image/jpeg;base64,{b64}",
            }
        finally:
            cap.release()

    # --- Pre-Flight Doctor & MQTT Configuration Endpoints ---

    @app.get("/api/doctor", tags=["Settings & Diagnostics"])
    def api_doctor(
        skip_source: bool = Query(default=False),
        backend: str | None = Query(default=None),
        weights: str | None = Query(default=None),
    ) -> dict[str, Any]:
        """Run on-site pre-flight checks (ROI, RTSP, YOLO weights, NTP, disk, MQTT)."""
        cfg = AppConfig.from_yaml("config.yaml")
        results = run_doctor(cfg, backend=backend, weights=weights, skip_source=skip_source)
        fails = sum(1 for r in results if r.status == "FAIL")
        warns = sum(1 for r in results if r.status == "WARN")
        verdict = (
            f"NOT READY ({fails} failed, {warns} warning(s))"
            if fails
            else (f"READY WITH WARNINGS ({warns} warning(s))" if warns else "READY FOR FIELD DEPLOYMENT")
        )
        return {
            "ok": fails == 0,
            "verdict": verdict,
            "checks": [{"name": r.name, "status": r.status, "detail": r.detail} for r in results],
        }

    @app.get("/api/mqtt/config", tags=["Settings & Diagnostics"])
    def get_mqtt_config() -> dict[str, Any]:
        """Return MQTT broker configuration (password never exposed)."""
        cfg = AppConfig.from_yaml("config.yaml").mqtt
        user = os.environ.get(cfg.username_env, "").strip() or _read_env_field_value(cfg.username_env)
        has_pwd = bool(os.environ.get(cfg.password_env, "") or _read_env_field_value(cfg.password_env))
        return {
            "enabled": cfg.enabled,
            "broker_host": cfg.broker_host,
            "broker_port": cfg.broker_port,
            "client_id": cfg.client_id,
            "technology": cfg.technology,
            "topic_passages": cfg.topic_passages,
            "topic_health": cfg.topic_health,
            "publish_zero_axle": cfg.publish_zero_axle,
            "tls_enabled": cfg.tls_enabled,
            "tls_ca_certs": cfg.tls_ca_certs,
            "username": user,
            "has_password": has_pwd,
        }

    @app.post("/api/mqtt/save", tags=["Settings & Diagnostics"])
    def save_mqtt_config(payload: MqttSettingsRequest) -> dict[str, Any]:
        """Save MQTT settings to config.yaml and credentials safely to gitignored .env.field."""
        cfg_p = Path("config.yaml")
        raw = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
        raw = raw or {}
        mqtt_cfg = dict(raw.get("mqtt") or {})
        user_env = str(mqtt_cfg.get("username_env") or "AXLE_MQTT_USERNAME")
        pwd_env = str(mqtt_cfg.get("password_env") or "AXLE_MQTT_PASSWORD")

        mqtt_cfg.update(
            {
                "enabled": payload.enabled,
                "broker_host": payload.broker_host.strip(),
                "broker_port": int(payload.broker_port),
                "client_id": payload.client_id.strip(),
                "technology": payload.technology,
                "topic_passages": payload.topic_passages.strip(),
                "topic_health": payload.topic_health.strip(),
                "publish_zero_axle": payload.publish_zero_axle,
                "tls_enabled": payload.tls_enabled,
                "tls_ca_certs": payload.tls_ca_certs.strip(),
                "username_env": user_env,
                "password_env": pwd_env,
            }
        )
        raw["mqtt"] = mqtt_cfg
        cfg_p.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

        if payload.username.strip():
            _write_env_field_key(user_env, payload.username.strip())
            os.environ[user_env] = payload.username.strip()
        else:
            _write_env_field_key(user_env, None)
            os.environ.pop(user_env, None)

        if payload.password != "":
            _write_env_field_key(pwd_env, payload.password)
            os.environ[pwd_env] = payload.password

        return {"ok": True, "config_path": str(cfg_p), "broker": f"{payload.broker_host}:{payload.broker_port}"}

    @app.post("/api/mqtt/test", tags=["Settings & Diagnostics"])
    def test_mqtt_broker(payload: MqttSettingsRequest) -> dict[str, Any]:
        """Test TCP reachability to the configured MQTT broker host & port."""
        if payload.tls_enabled and payload.tls_ca_certs.strip() and not Path(payload.tls_ca_certs.strip()).exists():
            return {"ok": False, "error": f"TLS CA cert file not found: {payload.tls_ca_certs}"}
        try:
            with socket.create_connection((payload.broker_host.strip(), int(payload.broker_port)), timeout=3.0):
                pass
        except OSError as exc:
            return {"ok": False, "error": f"Cannot reach {payload.broker_host}:{payload.broker_port} ({exc})"}
        return {
            "ok": True,
            "message": f"TCP reachable at {payload.broker_host}:{payload.broker_port} ({'TLS' if payload.tls_enabled else 'plain TCP'})",
        }

    # --- Eval Benchmark Endpoints ---
    eval_jobs: dict[str, dict[str, Any]] = {}
    latest_eval_job_id: str = ""

    @app.post("/api/eval/start", tags=["Ground Truth"])
    def start_eval_job(payload: EvalRunRequest) -> Response:
        """Run axle-counter eval on all enabled clips in ground_truth_clips.yaml in a background thread."""
        nonlocal latest_eval_job_id
        manifest_p = Path(payload.manifest)
        if not manifest_p.exists():
            return JSONResponse({"ok": False, "error": f"Manifest not found: {manifest_p}"}, status_code=400)
        if latest_eval_job_id and eval_jobs.get(latest_eval_job_id, {}).get("status") == "running":
            return JSONResponse(
                {"ok": False, "error": "An eval job is already running", "job_id": latest_eval_job_id},
                status_code=409,
            )

        job_id = uuid.uuid4().hex[:12]
        job: dict[str, Any] = {
            "ok": True,
            "job_id": job_id,
            "status": "running",
            "stage": f"Evaluating enabled clips with {payload.weights}...",
            "summary": None,
        }
        eval_jobs[job_id] = job
        latest_eval_job_id = job_id

        def _run_eval() -> None:
            try:
                cfg = AppConfig.from_yaml("config.yaml")
                cfg.counter.backend = payload.backend
                cfg.counter.yolo.weights = payload.weights
                cfg.counter.yolo.tracker = payload.tracker
                cfg.counter.yolo.confidence = payload.conf
                entries = load_ground_truth(manifest_p)
                summary = evaluate_clips(entries, config=cfg, backend=payload.backend, save_debug_video=False)
                job.update(
                    {
                        "status": "done",
                        "stage": f"Evaluated {summary.evaluated} clip(s) — Exact: {summary.exact_matches}/{summary.evaluated} ({summary.exact_rate_percent:.1f}%)",
                        "summary": {
                            "total_entries": summary.total_entries,
                            "evaluated": summary.evaluated,
                            "exact_matches": summary.exact_matches,
                            "exact_rate_percent": summary.exact_rate_percent,
                            "mae": summary.mae,
                            "total_expected_axles": summary.total_expected_axles,
                            "total_predicted_axles": summary.total_predicted_axles,
                            "results": [
                                {
                                    "name": r.name,
                                    "path": r.path,
                                    "status": r.status,
                                    "expected_axles": r.expected_axles,
                                    "predicted_axles": r.predicted_axles,
                                    "error": r.error,
                                    "expected_direction": r.expected_direction,
                                    "predicted_direction": r.predicted_direction,
                                    "elapsed_seconds": r.elapsed_seconds,
                                }
                                for r in summary.results
                            ],
                        },
                    }
                )
            except Exception as exc:
                job.update({"ok": False, "status": "error", "error": str(exc), "stage": "Eval failed"})

        threading.Thread(target=_run_eval, name=f"axle-eval-{job_id}", daemon=True).start()
        return JSONResponse({"ok": True, "job_id": job_id})

    @app.get("/api/eval/status", tags=["Ground Truth"])
    def get_eval_status(job_id: str = Query(default="")) -> Response:
        """Poll status and results of a ground-truth eval benchmark job."""
        target_id = job_id or latest_eval_job_id
        if not target_id or target_id not in eval_jobs:
            return JSONResponse({"ok": True, "status": "idle", "stage": "", "summary": None})
        return JSONResponse(eval_jobs[target_id])

    # --- ROI Picker Endpoints ---

    @app.get("/api/roi/clips", tags=["ROI Picker"])
    def list_roi_clips() -> dict[str, list[str]]:
        """List MP4 clips under output/clips/ for visual ROI calibration."""
        clips_root = Path("output/clips")
        found = sorted(p.as_posix() for p in clips_root.rglob("*.mp4")) if clips_root.exists() else []
        return {"clips": found}

    @app.get("/api/roi/meta", tags=["ROI Picker"])
    def get_roi_meta(video: str = Query(default="")) -> dict[str, Any]:
        """Return video dimensions, total frames, and current ROI/hysteresis from config.yaml."""
        vpath = _resolve_within_roots(video, safe_roots) if video else None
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
        if vpath is None or not vpath.exists():
            return {
                "error": "No video selected" if not video else "Video not found or outside output/",
                "width": 1280,
                "height": 720,
                "total_frames": 1,
                "initial_frame": 0,
                "hysteresis_px": hyst,
                "roi": init_roi,
                "config_path": str(cfg_p),
            }
        cap = cv2.VideoCapture(str(vpath))
        total_f = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return {
            "width": vw,
            "height": vh,
            "total_frames": total_f,
            "initial_frame": min(total_f - 1, int(total_f * 0.15)),
            "hysteresis_px": hyst,
            "roi": init_roi,
            "config_path": str(cfg_p),
        }

    @app.get("/api/roi/frame", tags=["ROI Picker"])
    def get_roi_frame(video: str = Query(default=""), idx: int = Query(default=0, ge=0)) -> Response:
        """Return a JPEG-encoded frame from a video clip inside output/ for ROI aiming."""
        vpath = _resolve_within_roots(video, safe_roots)
        if vpath is None:
            raise HTTPException(status_code=403, detail="Video path must be inside output/")
        if not vpath.exists():
            raise HTTPException(status_code=404, detail="Video not found")
        cap = cv2.VideoCapture(str(vpath))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise HTTPException(status_code=404, detail="Frame not found")
        ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok_enc:
            raise HTTPException(status_code=500, detail="JPEG encoding failed")
        return Response(content=buf.tobytes(), media_type="image/jpeg")

    @app.post("/api/roi/save", tags=["ROI Picker"])
    def save_roi(payload: SaveRoiRequest) -> dict[str, Any]:
        """Persist calibrated ROI & virtual counting line into config.yaml."""
        cfg_p = Path("config.yaml")
        result = {
            "x_min": round(payload.x_min, 4),
            "x_max": round(payload.x_max, 4),
            "y_min": round(payload.y_min, 4),
            "y_max": round(payload.y_max, 4),
            "line_x": round(payload.line_x, 4),
        }
        raw = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
        raw = raw or {}
        raw["roi"] = result
        cfg_p.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        return {"ok": True, "config_path": str(cfg_p), "roi": result}

    @app.get("/api/ground-truth", tags=["ROI Picker"])
    def get_ground_truth() -> dict[str, Any]:
        """Return entries from ground_truth_clips.yaml indexed by clip path."""
        gt_path = Path("ground_truth_clips.yaml")
        if not gt_path.exists():
            return {"manifest": str(gt_path), "clips": [], "by_path": {}}
        raw = yaml.safe_load(gt_path.read_text(encoding="utf-8")) or {}
        clips = raw.get("clips") or []
        by_path = {str(c.get("path", "")).replace("\\", "/"): c for c in clips if isinstance(c, dict) and c.get("path")}
        return {"manifest": str(gt_path), "clips": clips, "by_path": by_path}

    @app.post("/api/ground-truth/save", tags=["ROI Picker"])
    def save_ground_truth(payload: SaveGroundTruthRequest) -> dict[str, Any]:
        """Upsert a hand-counted clip entry (axles, direction, ROI) into ground_truth_clips.yaml."""
        gt_path = Path("ground_truth_clips.yaml")
        raw = yaml.safe_load(gt_path.read_text(encoding="utf-8")) if gt_path.exists() else {}
        raw = raw or {}
        clips: list[dict[str, Any]] = list(raw.get("clips") or [])
        norm_path = payload.path.replace("\\", "/")
        clip_name = payload.name.strip() or Path(norm_path).stem

        entry: dict[str, Any] = {
            "name": clip_name,
            "path": norm_path,
            "expected_axles": int(payload.expected_axles),
            "expected_direction": payload.expected_direction,
            "enabled": bool(payload.enabled),
        }
        if payload.roi is not None:
            entry["roi"] = {
                "x_min": round(payload.roi.x_min, 4),
                "x_max": round(payload.roi.x_max, 4),
                "y_min": round(payload.roi.y_min, 4),
                "y_max": round(payload.roi.y_max, 4),
                "line_x": round(payload.roi.line_x, 4),
            }

        replaced = False
        for i, existing in enumerate(clips):
            if isinstance(existing, dict) and str(existing.get("path", "")).replace("\\", "/") == norm_path:
                entry["name"] = str(existing.get("name") or clip_name)
                clips[i] = entry
                replaced = True
                break
        if not replaced:
            clips.append(entry)

        raw["clips"] = clips
        gt_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        return {"ok": True, "manifest": str(gt_path), "entry": entry}

    # --- Labeler Endpoints ---

    @app.get("/api/datasets", tags=["Labeler"])
    def get_datasets() -> dict[str, Any]:
        """Discover datasets, splits, and class names under the configured dataset root."""
        nonlocal datasets
        if field_mode:
            return {"initial_dataset": "", "datasets": {}}
        datasets, _ = discover_datasets(target_path, default_class=class_name)
        return {
            "initial_dataset": initial_dataset if initial_dataset in datasets else next(iter(datasets)),
            "datasets": {
                name: {
                    "splits": list(info.splits.keys()),
                    "class_names": info.class_names,
                }
                for name, info in datasets.items()
            },
        }

    @app.get("/api/list", tags=["Labeler"])
    def list_split_images(
        dataset: str = Query(default=""),
        split: str = Query(default=""),
    ) -> dict[str, list[dict[str, Any]]]:
        """List frames in a dataset split with reviewed/pre-labeled status and box counts."""
        ds_name = dataset or initial_dataset
        if ds_name not in datasets or split not in datasets[ds_name].splits:
            return {"images": []}
        ds, sp = _get_split(ds_name, split)
        prelabeled = _load_prelabeled(ds.root) if split == "raw" else set()
        items: list[dict[str, Any]] = []
        for p in _list_images(sp.images_dir):
            lbl_p = sp.labels_dir / f"{p.stem}.txt"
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
        return {"images": items}

    @app.get("/api/labels", tags=["Labeler"])
    def get_labels(
        dataset: str = Query(default=""),
        split: str = Query(default=""),
        name: str = Query(default=""),
    ) -> dict[str, list[dict[str, int]]]:
        """Load pixel bounding boxes for a single frame."""
        ds_name = dataset or initial_dataset
        fname = Path(name).name
        if ds_name not in datasets or split not in datasets[ds_name].splits:
            return {"boxes": []}
        _, sp = _get_split(ds_name, split)
        img_p = sp.images_dir / fname
        if not img_p.exists():
            return {"boxes": []}
        img = cv2.imread(str(img_p))
        if img is None:
            return {"boxes": []}
        h, w = img.shape[:2]
        boxes = _load_labeled_boxes(sp.labels_dir / f"{img_p.stem}.txt", w, h)
        return {
            "boxes": [
                {"x1": b.x1, "y1": b.y1, "x2": b.x2, "y2": b.y2, "class_id": b.class_id}
                for b in boxes
            ]
        }

    @app.get("/image", tags=["Labeler"])
    def get_image(
        dataset: str = Query(default=""),
        split: str = Query(default=""),
        name: str = Query(default=""),
    ) -> Response:
        """Serve a raw dataset image file."""
        ds_name = dataset or initial_dataset
        fname = Path(name).name
        if ds_name not in datasets or split not in datasets[ds_name].splits:
            raise HTTPException(status_code=404)
        _, sp = _get_split(ds_name, split)
        img_p = sp.images_dir / fname
        if not img_p.exists():
            raise HTTPException(status_code=404)
        ctype = "image/png" if img_p.suffix.lower() == ".png" else "image/jpeg"
        return Response(content=img_p.read_bytes(), media_type=ctype)

    @app.post("/api/labels", tags=["Labeler"])
    def save_labels(payload: SaveLabelsRequest) -> Response:
        """Save YOLO bounding boxes for a frame and mark it as hand-reviewed."""
        ds_name = payload.dataset or initial_dataset
        split_name = payload.split
        name = Path(payload.name).name
        if ds_name not in datasets or split_name not in datasets[ds_name].splits:
            return JSONResponse({"ok": False, "error": "Invalid dataset/split"}, status_code=400)
        ds, sp = _get_split(ds_name, split_name)
        w, h = payload.width, payload.height
        if w <= 0 or h <= 0:
            img_p = sp.images_dir / name
            if img_p.exists():
                img = cv2.imread(str(img_p))
                if img is not None:
                    h, w = img.shape[:2]
        if w <= 0 or h <= 0:
            return JSONResponse({"ok": False, "error": "Invalid image dimensions"}, status_code=400)
        boxes = [LabeledBox(x1=b.x1, y1=b.y1, x2=b.x2, y2=b.y2, class_id=b.class_id) for b in payload.boxes]
        _save_labeled_boxes(sp.labels_dir / f"{Path(name).stem}.txt", boxes, w, h)
        if split_name == "raw":
            _clear_prelabeled(ds.root, Path(name).stem)
        return JSONResponse({"ok": True})

    @app.post("/api/skip", tags=["Labeler"])
    def skip_frame(payload: SkipRequest) -> Response:
        """Move a frame (and any label) into skipped/ so it is excluded from training."""
        ds_name = payload.dataset or initial_dataset
        split_name = payload.split
        name = Path(payload.name).name
        if ds_name not in datasets or split_name not in datasets[ds_name].splits:
            return JSONResponse({"ok": False}, status_code=400)
        ds, sp = _get_split(ds_name, split_name)
        img_p = sp.images_dir / name
        if img_p.exists():
            skipped_dir = ds.root / "skipped"
            skipped_dir.mkdir(parents=True, exist_ok=True)
            lbl_p = sp.labels_dir / f"{img_p.stem}.txt"
            if lbl_p.exists():
                shutil.move(str(lbl_p), str(skipped_dir / lbl_p.name))
            shutil.move(str(img_p), str(skipped_dir / img_p.name))
        return JSONResponse({"ok": True})

    @app.post("/api/unskip", tags=["Labeler"])
    def unskip_frame(payload: SkipRequest) -> Response:
        """Restore a skipped frame (or the most recently skipped frame on disk)."""
        ds_name = payload.dataset or initial_dataset
        split_name = payload.split
        raw_name = payload.name.strip()
        if ds_name not in datasets or split_name not in datasets[ds_name].splits:
            return JSONResponse({"ok": False, "error": "Invalid dataset/split"}, status_code=400)
        ds, sp = _get_split(ds_name, split_name)
        skipped_dir = ds.root / "skipped"
        if raw_name:
            skipped_img = skipped_dir / Path(raw_name).name
        else:
            skipped_imgs = _list_images(skipped_dir)
            if not skipped_imgs:
                return JSONResponse({"ok": False, "error": "No skipped frames on disk"}, status_code=404)
            skipped_img = max(skipped_imgs, key=lambda p: p.stat().st_mtime)
        if not skipped_img.exists():
            return JSONResponse({"ok": False, "error": "Skipped image not found"}, status_code=404)
        name = skipped_img.name
        sp.images_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(skipped_img), str(sp.images_dir / name))
        skipped_lbl = skipped_dir / f"{Path(name).stem}.txt"
        if skipped_lbl.exists():
            sp.labels_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(skipped_lbl), str(sp.labels_dir / skipped_lbl.name))
        return JSONResponse({"ok": True, "name": name})

    split_jobs: dict[str, dict[str, Any]] = {}
    train_jobs: dict[str, dict[str, Any]] = {}
    latest_train_job_id: str = ""

    @app.post("/api/train/start", tags=["Labeler"])
    def start_train_job(payload: TrainRequest) -> Response:
        """Start an async YOLO fine-tuning job and return a job_id for live epoch progress polling."""
        nonlocal latest_train_job_id
        ds_name = payload.dataset or initial_dataset
        if ds_name not in datasets:
            return JSONResponse({"ok": False, "error": "Unknown dataset"}, status_code=400)
        if latest_train_job_id and train_jobs.get(latest_train_job_id, {}).get("status") == "running":
            return JSONResponse(
                {"ok": False, "error": "A training job is already running", "job_id": latest_train_job_id},
                status_code=409,
            )
        ds_root = datasets[ds_name].root
        data_yaml = ds_root / "data.yaml"
        if not data_yaml.exists():
            return JSONResponse(
                {"ok": False, "error": "data.yaml not found — click 'Build Train/Val Split' first"},
                status_code=400,
            )

        job_id = uuid.uuid4().hex[:12]
        job: dict[str, Any] = {
            "ok": True,
            "job_id": job_id,
            "status": "running",
            "epoch": 0,
            "total_epochs": payload.epochs,
            "percent": 0.0,
            "stage": "Loading YOLO model & dataset...",
            "out_weights": payload.out_weights,
            "metrics": {},
        }
        train_jobs[job_id] = job
        latest_train_job_id = job_id

        def _run_train() -> None:
            try:
                import torch
                from ultralytics import YOLO

                chosen_device = payload.device
                if chosen_device == "auto":
                    chosen_device = "0" if torch.cuda.is_available() else "cpu"

                model = YOLO(payload.base_model)

                def _on_epoch_end(trainer: Any) -> None:
                    ep = int(getattr(trainer, "epoch", 0)) + 1
                    tot = max(1, int(getattr(trainer, "epochs", payload.epochs)))
                    metrics_raw = getattr(trainer, "metrics", None) or {}
                    map50 = metrics_raw.get("metrics/mAP50(B)")
                    recall = metrics_raw.get("metrics/recall(B)")
                    precision = metrics_raw.get("metrics/precision(B)")
                    job["epoch"] = ep
                    job["total_epochs"] = tot
                    job["percent"] = round(min(99.0, 100.0 * ep / tot), 1)
                    parts = [f"Epoch {ep}/{tot}"]
                    if isinstance(map50, (int, float)):
                        parts.append(f"mAP50: {map50:.3f}")
                        job["metrics"]["mAP50"] = round(float(map50), 4)
                    if isinstance(recall, (int, float)):
                        parts.append(f"recall: {recall:.3f}")
                        job["metrics"]["recall"] = round(float(recall), 4)
                    if isinstance(precision, (int, float)):
                        job["metrics"]["precision"] = round(float(precision), 4)
                    job["stage"] = " — ".join(parts)

                model.add_callback("on_fit_epoch_end", _on_epoch_end)
                job["stage"] = f"Training on device={chosen_device} (epoch 1/{payload.epochs})..."
                results = model.train(
                    data=str(data_yaml.resolve()),
                    epochs=payload.epochs,
                    imgsz=payload.imgsz,
                    batch=payload.batch,
                    device=chosen_device,
                    workers=0,
                    project="runs/train",
                    name=Path(payload.out_weights).stem,
                    exist_ok=True,
                )
                save_dir = Path(getattr(results, "save_dir", f"runs/train/{Path(payload.out_weights).stem}"))
                best_pt = save_dir / "weights" / "best.pt"
                out_p = Path(payload.out_weights)
                if best_pt.exists():
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(best_pt, out_p)
                job.update(
                    {
                        "status": "done",
                        "epoch": payload.epochs,
                        "percent": 100.0,
                        "stage": f"Saved -> {out_p}",
                        "out_weights": str(out_p),
                    }
                )
            except Exception as exc:
                job.update({"ok": False, "status": "error", "error": str(exc), "stage": "Training failed"})

        threading.Thread(target=_run_train, name=f"axle-train-{job_id}", daemon=True).start()
        return JSONResponse({"ok": True, "job_id": job_id})

    @app.get("/api/train/status", tags=["Labeler"])
    def get_train_status(job_id: str = Query(default="")) -> Response:
        """Poll live epoch progress for a YOLO training job (defaults to latest job)."""
        target_id = job_id or latest_train_job_id
        if not target_id or target_id not in train_jobs:
            return JSONResponse({"ok": True, "status": "idle", "percent": 0.0, "stage": ""})
        return JSONResponse(train_jobs[target_id])

    @app.post("/api/split/start", tags=["Labeler"])
    def start_split_job(payload: SplitRequest) -> Response:
        """Start an async train/val split job and return a job_id for progress polling."""
        ds_name = payload.dataset or initial_dataset
        req_mode = payload.split_mode or split_mode
        if ds_name not in datasets:
            return JSONResponse({"ok": False, "error": "Unknown dataset"}, status_code=400)
        job_id = uuid.uuid4().hex[:12]
        job: dict[str, Any] = {
            "ok": True,
            "job_id": job_id,
            "status": "running",
            "done": 0,
            "total": 0,
            "percent": 0.0,
            "stage": "Scanning labeled frames...",
            "split_mode": req_mode,
        }
        split_jobs[job_id] = job
        ds_root = datasets[ds_name].root

        def _run() -> None:
            def _on_prog(done: int, total: int, stage: str) -> None:
                job["done"] = done
                job["total"] = total
                job["percent"] = round(100.0 * done / total, 1) if total > 0 else 0.0
                job["stage"] = stage

            try:
                data_yaml, n_tr, n_va = build_yolo_split(
                    ds_root,
                    val_ratio=val_ratio,
                    class_name=class_name,
                    split_mode=req_mode,
                    on_progress=_on_prog,
                )
                job.update(
                    {
                        "status": "done",
                        "percent": 100.0,
                        "stage": "Split ready",
                        "train": n_tr,
                        "valid": n_va,
                        "data_yaml": str(data_yaml),
                    }
                )
            except Exception as exc:
                job.update({"ok": False, "status": "error", "error": str(exc), "stage": "Failed"})

        threading.Thread(target=_run, name=f"axle-split-{job_id}", daemon=True).start()
        return JSONResponse({"ok": True, "job_id": job_id})

    @app.get("/api/split/status", tags=["Labeler"])
    def get_split_status(job_id: str = Query(default="")) -> Response:
        """Poll progress for an async train/val split job."""
        job = split_jobs.get(job_id)
        if not job:
            return JSONResponse({"ok": False, "error": "Unknown split job"}, status_code=404)
        return JSONResponse(job)

    @app.post("/api/split", tags=["Labeler"])
    def trigger_split(payload: SplitRequest) -> Response:
        """Rebuild train/ and valid/ folders + data.yaml using random, block, or group splitting."""
        ds_name = payload.dataset or initial_dataset
        req_mode = payload.split_mode or split_mode
        if ds_name not in datasets:
            return JSONResponse({"ok": False, "error": "Unknown dataset"}, status_code=400)
        try:
            data_yaml, n_tr, n_va = build_yolo_split(
                datasets[ds_name].root,
                val_ratio=val_ratio,
                class_name=class_name,
                split_mode=req_mode,
            )
            return JSONResponse(
                {"ok": True, "train": n_tr, "valid": n_va, "split_mode": req_mode, "data_yaml": str(data_yaml)}
            )
        except Exception as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    return app, initial_dataset


def create_labeler_server(
    target_path: str | Path,
    val_ratio: float = 0.15,
    class_name: str = "train_wheel",
    port: int = 8765,
    split_mode: str = "random",
    host: str = "127.0.0.1",
    field_mode: bool = False,
    allowed_roots: list[Path] | None = None,
) -> tuple[UvicornServerAdapter, str]:
    """Create the FastAPI/Uvicorn Studio server (returns server adapter, initial_dataset_name)."""
    app, initial_dataset = create_studio_app(
        target_path,
        val_ratio=val_ratio,
        class_name=class_name,
        split_mode=split_mode,
        field_mode=field_mode,
        allowed_roots=allowed_roots,
    )
    return UvicornServerAdapter(app, host=host, port=port), initial_dataset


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
    """Launch the FastAPI Studio server (full 3-tab mode or headless Raspberry Pi --field-mode)."""
    from axle_counter.labeler import build_yolo_split, discover_datasets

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
        print("Tabs: /roi (ROI Picker) | /audit (Audit Report) | /docs (OpenAPI). Press Ctrl+C to stop.", flush=True)
    else:
        print(f"Axle Counter Studio running at {url} (initial dataset: {initial_ds})", flush=True)
        print(
            "Tabs: / (Labeler) | /roi (ROI Picker) | /ground-truth (Ground Truth) | /audit (Audit) | /docs (OpenAPI). Press Ctrl+C to stop.",
            flush=True,
        )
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


def create_roi_picker_app(
    video_path: str | Path,
    config_path: str | Path = "config.yaml",
) -> tuple[FastAPI, dict[str, Any]]:
    """Build the FastAPI application for standalone ROI Picker."""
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

    saved_state: dict[str, Any] = {"roi": dict(init_roi)}

    app = FastAPI(title="Axle Counter ROI Picker API", version="1.0.0")

    @app.get("/", include_in_schema=False)
    def roi_index() -> Response:
        return _render_spa_html(standalone_roi=True, field_mode=False)

    @app.get("/assets/{asset_path:path}", include_in_schema=False)
    def roi_assets(asset_path: str) -> Response:
        return _serve_asset(asset_path)

    @app.get("/api/meta", tags=["ROI Picker"])
    def get_meta() -> dict[str, Any]:
        return {
            "width": width,
            "height": height,
            "total_frames": total_frames,
            "initial_frame": min(total_frames - 1, int(total_frames * 0.15)),
            "hysteresis_px": hysteresis_px,
            "roi": saved_state["roi"],
            "config_path": str(cfg_p),
        }

    @app.get("/frame", tags=["ROI Picker"])
    def get_frame(idx: int = Query(default=0, ge=0)) -> Response:
        req_idx = max(0, min(total_frames - 1, idx))
        c = cv2.VideoCapture(str(vid))
        c.set(cv2.CAP_PROP_POS_FRAMES, req_idx)
        ok, frame = c.read()
        c.release()
        if not ok or frame is None:
            raise HTTPException(status_code=404, detail="Frame not found")
        ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok_enc:
            raise HTTPException(status_code=500, detail="JPEG encoding failed")
        return Response(content=buf.tobytes(), media_type="image/jpeg")

    @app.post("/api/save", tags=["ROI Picker"])
    def save_config_roi(payload: SaveRoiRequest) -> dict[str, Any]:
        result = {
            "x_min": round(payload.x_min, 4),
            "x_max": round(payload.x_max, 4),
            "y_min": round(payload.y_min, 4),
            "y_max": round(payload.y_max, 4),
            "line_x": round(payload.line_x, 4),
        }
        saved_state["roi"] = result
        raw = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) if cfg_p.exists() else {}
        raw = raw or {}
        raw["roi"] = result
        cfg_p.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        yaml_str = yaml.safe_dump({"roi": result}, sort_keys=False)
        print(f"\nSaved ROI to {cfg_p}:\n{yaml_str}", flush=True)
        return {"ok": True, "config_path": str(cfg_p), "roi": result, "yaml": yaml_str}

    return app, saved_state


def create_roi_picker_server(
    video_path: str | Path,
    config_path: str | Path = "config.yaml",
    port: int = 8766,
) -> tuple[UvicornServerAdapter, dict[str, Any]]:
    """Create the FastAPI/Uvicorn standalone ROI Picker server."""
    app, saved_state = create_roi_picker_app(video_path, config_path=config_path)
    return UvicornServerAdapter(app, host="127.0.0.1", port=port), saved_state


def run_roi_picker(
    video_path: str | Path,
    config_path: str | Path = "config.yaml",
    save_config: bool = False,
    port: int = 8766,
) -> dict[str, float]:
    """Launch the standalone browser ROI and virtual counting-line picker."""
    _ = save_config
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
