import { useCallback, useEffect, useRef, useState } from 'react';
import { AppBar } from '../components/AppBar';
import { LoadingOverlay } from '../components/LoadingOverlay';
import type { RoiMeta, RoiNormalized, StudioRoute } from '../types';

interface RoiPickerPageProps {
  onNavigate: (route: StudioRoute) => void;
  standalone?: boolean;
  fieldMode?: boolean;
  onToast: (message: string, color?: string) => void;
  onOpenShortcuts: () => void;
}

interface PixelRoi {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

const DEFAULT_META: RoiMeta = {
  width: 1280,
  height: 720,
  total_frames: 1,
  initial_frame: 0,
  hysteresis_px: 16,
  roi: { x_min: 0.05, x_max: 0.95, y_min: 0.45, y_max: 0.75, line_x: 0.5 },
};

function normPixelRect(r: PixelRoi): PixelRoi {
  return {
    x1: Math.min(r.x1, r.x2),
    y1: Math.min(r.y1, r.y2),
    x2: Math.max(r.x1, r.x2),
    y2: Math.max(r.y1, r.y2),
  };
}

function getPixelRoiHandles(r: PixelRoi) {
  const n = normPixelRect(r);
  const mx = (n.x1 + n.x2) / 2;
  const my = (n.y1 + n.y2) / 2;
  return {
    nw: { x: n.x1, y: n.y1, cursor: 'nwse-resize' },
    n: { x: mx, y: n.y1, cursor: 'ns-resize' },
    ne: { x: n.x2, y: n.y1, cursor: 'nesw-resize' },
    e: { x: n.x2, y: my, cursor: 'ew-resize' },
    se: { x: n.x2, y: n.y2, cursor: 'nwse-resize' },
    s: { x: mx, y: n.y2, cursor: 'ns-resize' },
    sw: { x: n.x1, y: n.y2, cursor: 'nesw-resize' },
    w: { x: n.x1, y: my, cursor: 'ew-resize' },
  };
}

export function RoiPickerPage({
  onNavigate,
  standalone = false,
  fieldMode = false,
  onToast,
  onOpenShortcuts,
}: RoiPickerPageProps) {
  const studioMode = !standalone;
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [clips, setClips] = useState<string[]>([]);
  const [selectedVideo, setSelectedVideo] = useState('');
  const [meta, setMeta] = useState<RoiMeta>(DEFAULT_META);
  const [frameIdx, setFrameIdx] = useState(0);
  const [lineMode, setLineMode] = useState(false);
  const [loading, setLoading] = useState(true);
  const [loadingMsg, setLoadingMsg] = useState('Loading ROI Picker...');
  const [coordsText, setCoordsText] = useState('');

  // Mutable drawing refs so pointer dragging runs at 60fps without React re-renders
  const metaRef = useRef<RoiMeta>(DEFAULT_META);
  const roiRef = useRef<PixelRoi>({ x1: 64, y1: 324, x2: 1216, y2: 540 });
  const lineXRef = useRef<number>(640);
  const lineModeRef = useRef<boolean>(false);
  const modeRef = useRef<'none' | 'draw' | 'resize' | 'line'>('none');
  const resizeHandleRef = useRef<string>('');
  const startPtRef = useRef<{ x: number; y: number } | null>(null);
  const origRoiRef = useRef<PixelRoi | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);

  useEffect(() => {
    lineModeRef.current = lineMode;
  }, [lineMode]);

  const getScaleFactor = () => {
    const canvas = canvasRef.current;
    if (!canvas) return 1;
    const rect = canvas.getBoundingClientRect();
    return rect.width > 0 ? canvas.width / rect.width : 1;
  };

  const normalizedRoi = useCallback((): RoiNormalized => {
    const r = normPixelRect(roiRef.current);
    const w = Math.max(1, metaRef.current.width);
    const h = Math.max(1, metaRef.current.height);
    return {
      x_min: Number((r.x1 / w).toFixed(4)),
      x_max: Number((r.x2 / w).toFixed(4)),
      y_min: Number((r.y1 / h).toFixed(4)),
      y_max: Number((r.y2 / h).toFixed(4)),
      line_x: Number((lineXRef.current / w).toFixed(4)),
    };
  }, []);

  const redraw = useCallback(() => {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    if (!canvas || !canvas.width || !canvas.height || !img) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0);

    const r = normPixelRect(roiRef.current);
    const sf = getScaleFactor();
    const lw = Math.max(2, Math.round(2 * sf));
    const hSize = Math.max(5, Math.round(5.5 * sf));
    const lx = lineXRef.current;

    // Cyan ROI box
    ctx.lineWidth = lw;
    ctx.strokeStyle = '#38bdf8';
    ctx.fillStyle = 'rgba(56, 189, 248, 0.10)';
    ctx.fillRect(r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1);
    ctx.strokeRect(r.x1, r.y1, r.x2 - r.x1, r.y2 - r.y1);

    // Orange hysteresis band
    const hpx = Math.max(0, metaRef.current.hysteresis_px || 0);
    if (hpx > 0) {
      const bx1 = Math.max(r.x1, lx - hpx);
      const bx2 = Math.min(r.x2, lx + hpx);
      ctx.fillStyle = 'rgba(251, 146, 60, 0.18)';
      ctx.fillRect(bx1, r.y1, Math.max(0, bx2 - bx1), r.y2 - r.y1);
      ctx.strokeStyle = '#fb923c';
      ctx.lineWidth = Math.max(1, Math.round(1.5 * sf));
      ctx.beginPath();
      ctx.moveTo(bx1, r.y1);
      ctx.lineTo(bx1, r.y2);
      ctx.moveTo(bx2, r.y1);
      ctx.lineTo(bx2, r.y2);
      ctx.stroke();
    }

    // Yellow center counting line
    ctx.lineWidth = lw;
    ctx.strokeStyle = '#facc15';
    ctx.beginPath();
    ctx.moveTo(lx, r.y1);
    ctx.lineTo(lx, r.y2);
    ctx.stroke();

    // 8 draggable white resize handles
    const handles = getPixelRoiHandles(roiRef.current);
    ctx.fillStyle = '#ffffff';
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = Math.max(1, Math.round(1.2 * sf));
    for (const hp of Object.values(handles)) {
      ctx.fillRect(hp.x - hSize, hp.y - hSize, hSize * 2, hSize * 2);
      ctx.strokeRect(hp.x - hSize, hp.y - hSize, hSize * 2, hSize * 2);
    }

    const nr = normalizedRoi();
    setCoordsText(`y_min=${nr.y_min}, y_max=${nr.y_max}, line_x=${nr.line_x} (±${hpx}px)  --roi-y ${nr.y_min},${nr.y_max}`);
  }, [normalizedRoi]);

  const loadFrame = useCallback(
    (idx: number, videoOverride?: string) => {
      const m = metaRef.current;
      const clamped = Math.max(0, Math.min(m.total_frames - 1, idx));
      setFrameIdx(clamped);
      setLoading(true);
      setLoadingMsg(`Loading frame ${clamped}...`);

      const img = new Image();
      img.onload = () => {
        imgRef.current = img;
        const canvas = canvasRef.current;
        if (canvas) {
          canvas.width = img.naturalWidth;
          canvas.height = img.naturalHeight;
        }
        redraw();
        setLoading(false);
      };
      img.onerror = () => {
        setLoading(false);
        onToast('Failed to load video frame', '#b91c1c');
      };
      const vid = videoOverride !== undefined ? videoOverride : selectedVideo;
      img.src = studioMode
        ? `/api/roi/frame?video=${encodeURIComponent(vid)}&idx=${clamped}&t=${Date.now()}`
        : `/frame?idx=${clamped}&t=${Date.now()}`;
    },
    [onToast, redraw, selectedVideo, studioMode],
  );

  const loadVideoMeta = useCallback(
    async (videoPath: string) => {
      setLoading(true);
      setLoadingMsg('Loading video metadata...');
      try {
        const url = studioMode ? `/api/roi/meta?video=${encodeURIComponent(videoPath)}` : '/api/meta';
        const res = await fetch(url);
        const data: RoiMeta = await res.json();
        metaRef.current = data;
        setMeta(data);
        roiRef.current = {
          x1: Math.round(data.roi.x_min * data.width),
          y1: Math.round(data.roi.y_min * data.height),
          x2: Math.round(data.roi.x_max * data.width),
          y2: Math.round(data.roi.y_max * data.height),
        };
        lineXRef.current = Math.round(data.roi.line_x * data.width);
        if (!studioMode || videoPath) {
          loadFrame(data.initial_frame || 0, videoPath);
        } else {
          setLoading(false);
        }
      } catch {
        setLoading(false);
        onToast('Failed to load video metadata', '#b91c1c');
      }
    },
    [loadFrame, onToast, studioMode],
  );

  useEffect(() => {
    document.title = 'Axle Counter Studio — ROI Picker';
    void (async () => {
      if (studioMode) {
        try {
          const res = await fetch('/api/roi/clips');
          const data = await res.json();
          const list: string[] = data.clips || [];
          setClips(list);
          const first = list[0] || '';
          setSelectedVideo(first);
          await loadVideoMeta(first);
        } catch {
          setLoading(false);
        }
      } else {
        await loadVideoMeta('');
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [studioMode]);

  const saveRoi = useCallback(async () => {
    const payload = normalizedRoi();
    const res = await fetch(studioMode ? '/api/roi/save' : '/api/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (data.ok) onToast(`Saved ROI to ${data.config_path}`);
    else onToast(data.error || 'Failed to save ROI', '#b91c1c');
  }, [normalizedRoi, onToast, studioMode]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === 'SELECT') return;
      if (e.key === 'n' || e.key === 'N' || e.key === 'ArrowRight') {
        loadFrame(frameIdx + 15);
      } else if (e.key === 'p' || e.key === 'P' || e.key === 'ArrowLeft') {
        loadFrame(frameIdx - 15);
      } else if (e.key === 'Enter') {
        void saveRoi();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [frameIdx, loadFrame, saveRoi]);

  useEffect(() => {
    const onMouseUp = (e: MouseEvent) => {
      if (e.button === 0 && modeRef.current !== 'none') {
        const r = normPixelRect(roiRef.current);
        roiRef.current = {
          x1: r.x1,
          y1: r.y1,
          x2: Math.max(r.x1 + 10, r.x2),
          y2: Math.max(r.y1 + 10, r.y2),
        };
        modeRef.current = 'none';
        resizeHandleRef.current = '';
        origRoiRef.current = null;
        redraw();
      }
    };
    window.addEventListener('mouseup', onMouseUp);
    return () => window.removeEventListener('mouseup', onMouseUp);
  }, [redraw]);

  const toImgCoords = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(canvas.width, Math.round((e.clientX - rect.left) * (canvas.width / rect.width)))),
      y: Math.max(0, Math.min(canvas.height, Math.round((e.clientY - rect.top) * (canvas.height / rect.height)))),
    };
  };

  const hitTestRoi = (pt: { x: number; y: number }) => {
    const tol = Math.max(8, Math.round(11 * getScaleFactor()));
    const handles = getPixelRoiHandles(roiRef.current);
    for (const [hname, hp] of Object.entries(handles)) {
      if (Math.abs(pt.x - hp.x) <= tol && Math.abs(pt.y - hp.y) <= tol) {
        return { type: 'handle' as const, handle: hname, cursor: hp.cursor };
      }
    }
    const r = normPixelRect(roiRef.current);
    if (Math.abs(pt.x - lineXRef.current) <= tol && pt.y >= r.y1 && pt.y <= r.y2) {
      return { type: 'line' as const, handle: '', cursor: 'ew-resize' };
    }
    return { type: 'empty' as const, handle: '', cursor: 'crosshair' };
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (e.button !== 0) return;
    const pt = toImgCoords(e);
    if (lineModeRef.current) {
      lineXRef.current = pt.x;
      modeRef.current = 'line';
      redraw();
      return;
    }
    const hit = hitTestRoi(pt);
    startPtRef.current = pt;
    if (hit.type === 'handle') {
      modeRef.current = 'resize';
      resizeHandleRef.current = hit.handle;
      origRoiRef.current = normPixelRect(roiRef.current);
    } else if (hit.type === 'line') {
      modeRef.current = 'line';
      lineXRef.current = pt.x;
    } else {
      modeRef.current = 'draw';
      roiRef.current = { x1: pt.x, y1: pt.y, x2: pt.x, y2: pt.y };
    }
    redraw();
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    const pt = toImgCoords(e);
    if (modeRef.current === 'none') {
      if (canvas) {
        canvas.style.cursor = lineModeRef.current ? 'ew-resize' : hitTestRoi(pt).cursor;
      }
      return;
    }
    if (modeRef.current === 'line') {
      lineXRef.current = pt.x;
    } else if (modeRef.current === 'resize' && origRoiRef.current) {
      const r = { ...origRoiRef.current };
      const h = resizeHandleRef.current;
      if (h.includes('w')) r.x1 = pt.x;
      if (h.includes('e')) r.x2 = pt.x;
      if (h.includes('n')) r.y1 = pt.y;
      if (h.includes('s')) r.y2 = pt.y;
      roiRef.current = r;
    } else if (modeRef.current === 'draw' && startPtRef.current) {
      roiRef.current = { x1: startPtRef.current.x, y1: startPtRef.current.y, x2: pt.x, y2: pt.y };
    }
    redraw();
  };

  const handleContextMenu = (e: React.MouseEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    lineXRef.current = toImgCoords(e).x;
    redraw();
  };

  return (
    <div className="studio-shell">
      <AppBar
        activeRoute="/roi"
        onNavigate={onNavigate}
        showNav={studioMode}
        fieldMode={fieldMode}
        onOpenShortcuts={onOpenShortcuts}
        rightSlot={
          <>
            <button
              type="button"
              className={lineMode ? 'primary' : ''}
              onClick={() => setLineMode((v) => !v)}
            >
              {lineMode ? 'Mode: Click Counting Line' : 'Mode: Draw ROI'}
            </button>
            <button type="button" className="success" onClick={() => void saveRoi()}>
              Save to config.yaml
            </button>
          </>
        }
      />

      <div className="subbar">
        {studioMode && (
          <div className="group">
            <label htmlFor="clipSelect">Clip</label>
            <select
              id="clipSelect"
              value={selectedVideo}
              onChange={(e) => {
                const v = e.target.value;
                setSelectedVideo(v);
                void loadVideoMeta(v);
              }}
              style={{ maxWidth: 280 }}
            >
              {clips.map((c) => (
                <option key={c} value={c}>
                  {c.replace('output/clips/', '')}
                </option>
              ))}
            </select>
          </div>
        )}
        <button type="button" onClick={() => loadFrame(frameIdx - 15)}>
          ← -15 (P)
        </button>
        <input
          aria-label="Video frame"
          type="range"
          min={0}
          max={Math.max(0, meta.total_frames - 1)}
          value={frameIdx}
          onChange={(e) => loadFrame(parseInt(e.target.value, 10) || 0)}
        />
        <button type="button" onClick={() => loadFrame(frameIdx + 15)}>
          +15 (N) →
        </button>
        <span className="stat-pill">
          Frame {frameIdx} / {Math.max(0, meta.total_frames - 1)}
        </span>
      </div>

      <details className="info-banner" open>
        <summary>Guide: What is ROI &amp; how should I set the boundaries?</summary>
        <div className="info-grid">
          <div className="info-item">
            <strong>What does ROI stand for?</strong>
            <span>
              <b>Region of Interest</b> (cyan box) — the active zone where the YOLO detector searches for train wheels.
              Everything outside it (sky, trees, catenary, background traffic) is ignored.
            </span>
          </div>
          <div className="info-item">
            <strong>Where should the ROI boundaries be set?</strong>
            <span>
              Frame the <b>wheel &amp; rail corridor</b>: vertically from just below the railhead to slightly above the
              wheel tops / bogie skirt, and horizontally with generous margin on both sides of the{' '}
              <b>yellow counting line</b> so the tracker locks onto each wheel before and after crossing.
            </span>
          </div>
          <div className="info-item">
            <strong>What is the orange band?</strong>
            <span>
              The <b>hysteresis buffer</b> (±hysteresis_px around the yellow line). A wheel must enter one side and exit
              the other to count once — preventing double-counts from detection jitter.
            </span>
          </div>
        </div>
      </details>

      <main className="roi-stage">
        <canvas
          ref={canvasRef}
          width={1280}
          height={720}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onContextMenu={handleContextMenu}
        />
        <LoadingOverlay visible={loading} message={loadingMsg} />
      </main>

      <footer className="studio-footer">
        <div>
          <b>Drag white handles:</b> Resize ROI edges &nbsp;|&nbsp; <b>Drag yellow line (or Right-Click):</b> Move
          counting line &nbsp;|&nbsp; <b>Drag empty:</b> New ROI &nbsp;|&nbsp; <b>P / N:</b> Step frame
        </div>
        <div>
          <code>{coordsText}</code>
        </div>
      </footer>
    </div>
  );
}
