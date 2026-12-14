import { useCallback, useEffect, useRef, useState } from 'react';
import { AppBar } from '../components/AppBar';
import type { RoiMeta, RoiNormalized, StudioRoute } from '../types';

interface GroundTruthPageProps {
  onNavigate: (route: StudioRoute) => void;
  onToast: (message: string, color?: string) => void;
  onOpenShortcuts: () => void;
}

interface GroundTruthEntry {
  name?: string;
  path: string;
  expected_axles: number | null;
  expected_direction: 'L->R' | 'R->L' | 'UNKNOWN' | null;
  enabled?: boolean;
  roi?: RoiNormalized;
}

interface EvalClipResult {
  name: string;
  path: string;
  status: string;
  expected_axles: number | null;
  predicted_axles: number | null;
  error: number | null;
  expected_direction: string | null;
  predicted_direction: string | null;
  elapsed_seconds: number;
}

interface EvalSummary {
  total_entries: number;
  evaluated: number;
  exact_matches: number;
  exact_rate_percent: number;
  mae: number;
  total_expected_axles: number;
  total_predicted_axles: number;
  results: EvalClipResult[];
}

export function GroundTruthPage({ onNavigate, onToast, onOpenShortcuts }: GroundTruthPageProps) {
  const [clips, setClips] = useState<string[]>([]);
  const [selectedVideo, setSelectedVideo] = useState('');
  const [gtByPath, setGtByPath] = useState<Record<string, GroundTruthEntry>>({});
  const [gtAxles, setGtAxles] = useState<number>(0);
  const [gtDirection, setGtDirection] = useState<'L->R' | 'R->L'>('L->R');
  const [playbackRate, setPlaybackRate] = useState<number>(0.5);
  const [activeRoi, setActiveRoi] = useState<RoiNormalized>({
    x_min: 0.05,
    x_max: 0.95,
    y_min: 0.45,
    y_max: 0.75,
    line_x: 0.5,
  });
  const [videoWidth, setVideoWidth] = useState<number>(1280);
  const [hysteresisPx, setHysteresisPx] = useState<number>(16);
  const [lineFlash, setLineFlash] = useState<boolean>(false);
  const flashTimerRef = useRef<number | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const incrementAxles = useCallback(() => {
    setGtAxles((c) => c + 1);
    setLineFlash(true);
    if (flashTimerRef.current !== null) {
      window.clearTimeout(flashTimerRef.current);
    }
    flashTimerRef.current = window.setTimeout(() => {
      setLineFlash(false);
      flashTimerRef.current = null;
    }, 180);
  }, []);

  const stepFrame = useCallback((deltaFrames: number) => {
    const vid = videoRef.current;
    if (!vid) return;
    if (!vid.paused) vid.pause();
    const stepSec = deltaFrames / 30;
    const maxT = Number.isFinite(vid.duration) ? vid.duration : vid.currentTime + Math.max(0, stepSec);
    vid.currentTime = Math.max(0, Math.min(maxT, vid.currentTime + stepSec));
  }, []);

  // 1-Click Eval Benchmark state
  const [evalWeights, setEvalWeights] = useState('models/eu_wheel_v2.pt');
  const [evalRunning, setEvalRunning] = useState(false);
  const [evalStage, setEvalStage] = useState('');
  const [evalSummary, setEvalSummary] = useState<EvalSummary | null>(null);

  const loadClipContext = useCallback(async (clipPath: string, map: Record<string, GroundTruthEntry>) => {
    const entry = map[clipPath];
    if (entry) {
      setGtAxles(entry.expected_axles ?? 0);
      setGtDirection(entry.expected_direction === 'R->L' ? 'R->L' : 'L->R');
    } else {
      setGtAxles(0);
      setGtDirection('L->R');
    }
    if (!clipPath) return;
    try {
      const res = await fetch(`/api/roi/meta?video=${encodeURIComponent(clipPath)}`);
      const meta: RoiMeta = await res.json();
      setVideoWidth(Math.max(1, meta.width || 1280));
      setHysteresisPx(Math.max(0, meta.hysteresis_px ?? 16));
      setActiveRoi(entry?.roi ?? meta.roi);
    } catch {
      if (entry?.roi) setActiveRoi(entry.roi);
    }
  }, []);

  useEffect(() => {
    document.title = 'Axle Counter Studio — Ground Truth';
    void (async () => {
      try {
        const [clipsRes, gtRes] = await Promise.all([fetch('/api/roi/clips'), fetch('/api/ground-truth')]);
        const clipsData = await clipsRes.json();
        const gtData = await gtRes.json();
        const byPath: Record<string, GroundTruthEntry> = gtData.by_path || {};
        setGtByPath(byPath);

        const list: string[] = clipsData.clips || [];
        setClips(list);
        const first = list[0] || '';
        setSelectedVideo(first);
        await loadClipContext(first, byPath);
      } catch {
        onToast('Failed to load clips or ground truth manifest', '#b91c1c');
      }
    })();
  }, [loadClipContext, onToast]);

  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate, selectedVideo]);

  const saveGroundTruth = useCallback(async () => {
    if (!selectedVideo) return;
    const existingRoi = gtByPath[selectedVideo]?.roi;
    const res = await fetch('/api/ground-truth/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        path: selectedVideo,
        expected_axles: gtAxles,
        expected_direction: gtDirection,
        roi: existingRoi ?? null,
        enabled: true,
      }),
    });
    const data = await res.json();
    if (data.ok) {
      setGtByPath((prev) => ({ ...prev, [selectedVideo]: data.entry }));
      onToast(`Saved ground truth (${gtAxles} axles, ${gtDirection}) to ${data.manifest}`);
    } else {
      onToast(data.error || 'Failed to save ground truth', '#b91c1c');
    }
  }, [gtAxles, gtByPath, gtDirection, onToast, selectedVideo]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'SELECT' || tag === 'INPUT') return;
      if (e.code === 'Space' || e.key === '+') {
        e.preventDefault();
        e.stopPropagation();
        if (document.activeElement instanceof HTMLVideoElement) {
          document.activeElement.blur();
        }
        incrementAxles();
      } else if (e.key === ',') {
        e.preventDefault();
        stepFrame(-1);
      } else if (e.key === '.') {
        e.preventDefault();
        stepFrame(1);
      } else if (e.key === 'Backspace' || e.key === '-') {
        e.preventDefault();
        e.stopPropagation();
        setGtAxles((c) => Math.max(0, c - 1));
      } else if (e.key === '0') {
        setGtAxles(0);
      } else if (e.key === 'k' || e.key === 'K') {
        e.preventDefault();
        const vid = videoRef.current;
        if (vid) {
          if (vid.paused) void vid.play();
          else vid.pause();
        }
      } else if (e.key === 'Enter') {
        e.preventDefault();
        void saveGroundTruth();
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'SELECT' || tag === 'INPUT') return;
      if (e.code === 'Space') {
        e.preventDefault();
        e.stopPropagation();
      }
    };
    // Capture phase ensures Space never triggers native <video> play/pause even when video is focused
    window.addEventListener('keydown', onKeyDown, true);
    window.addEventListener('keyup', onKeyUp, true);
    return () => {
      window.removeEventListener('keydown', onKeyDown, true);
      window.removeEventListener('keyup', onKeyUp, true);
    };
  }, [incrementAxles, saveGroundTruth, stepFrame]);

  const runEvalBenchmark = useCallback(async () => {
    setEvalRunning(true);
    setEvalStage(`Starting eval with ${evalWeights}...`);
    try {
      const startRes = await fetch('/api/eval/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ weights: evalWeights.trim() || 'models/eu_wheel_v2.pt' }),
      });
      const startData = await startRes.json();
      if (!startData.ok || !startData.job_id) {
        onToast(startData.error || 'Failed to start eval benchmark', '#b91c1c');
        setEvalRunning(false);
        return;
      }
      const jobId: string = startData.job_id;
      while (true) {
        const stRes = await fetch(`/api/eval/status?job_id=${encodeURIComponent(jobId)}`);
        const st = await stRes.json();
        setEvalStage(st.stage || 'Evaluating clips...');
        if (st.status === 'done') {
          setEvalSummary(st.summary || null);
          onToast(st.stage || 'Eval benchmark complete');
          break;
        }
        if (st.status === 'error' || !st.ok) {
          onToast(st.error || 'Eval benchmark failed', '#b91c1c');
          break;
        }
        await new Promise((r) => window.setTimeout(r, 800));
      }
    } catch (e) {
      onToast(String(e), '#b91c1c');
    } finally {
      setEvalRunning(false);
    }
  }, [evalWeights, onToast]);

  const countedTotal = Object.values(gtByPath).filter((e) => e.enabled && e.expected_axles !== null).length;

  return (
    <div className="studio-shell scrollable">
      <AppBar
        activeRoute="/ground-truth"
        onNavigate={onNavigate}
        onOpenShortcuts={onOpenShortcuts}
        rightSlot={
          <>
            <span className="stat-pill">
              Counted: {countedTotal} / {clips.length} clip(s)
            </span>
            <button type="button" className="success" onClick={() => void saveGroundTruth()}>
              Save to ground_truth_clips.yaml
            </button>
          </>
        }
      />

      <div className="subbar">
        <div className="group">
          <label htmlFor="gtClipSelect">Clip</label>
          <select
            id="gtClipSelect"
            value={selectedVideo}
            onChange={(e) => {
              const v = e.target.value;
              setSelectedVideo(v);
              void loadClipContext(v, gtByPath);
            }}
            style={{ maxWidth: 290 }}
          >
            {clips.map((c) => {
              const gt = gtByPath[c];
              const prefix = gt?.enabled && gt.expected_axles !== null ? `✓ [${gt.expected_axles}] ` : '';
              return (
                <option key={c} value={c}>
                  {prefix}
                  {c.replace('output/clips/', '')}
                </option>
              );
            })}
          </select>
        </div>

        <div className="gt-stepper" role="group" aria-label="Playback Speed">
          <label htmlFor="gtSpeedInput" className="gt-stepper-lbl">
            Speed
          </label>
          <input
            id="gtSpeedInput"
            type="number"
            min={0.1}
            max={4}
            step={0.05}
            value={playbackRate}
            onChange={(e) => {
              const v = parseFloat(e.target.value);
              if (!Number.isNaN(v)) {
                setPlaybackRate(Math.max(0.1, Math.min(4, v)));
              }
            }}
            aria-label="Playback speed multiplier"
          />
          <span className="gt-stepper-lbl">×</span>
          <div className="toggle-group" role="group" aria-label="Speed Presets">
            {[0.25, 0.5, 1, 2].map((spd) => (
              <button
                key={spd}
                type="button"
                className={`toggle-btn${playbackRate === spd ? ' active' : ''}`}
                aria-pressed={playbackRate === spd}
                onClick={() => setPlaybackRate(spd)}
              >
                {spd}×
              </button>
            ))}
          </div>
        </div>

        <div className="gt-stepper" role="group" aria-label="Axle counter">
          <button
            type="button"
            aria-label="Decrease axle count"
            title="Decrease (-1 / Backspace)"
            onClick={() => setGtAxles((c) => Math.max(0, c - 1))}
          >
            −
          </button>
          <label htmlFor="gtAxlesInput" className="gt-stepper-lbl">
            Axles
          </label>
          <input
            id="gtAxlesInput"
            type="number"
            min={0}
            max={999}
            value={gtAxles}
            onChange={(e) => {
              const parsed = parseInt(e.target.value, 10);
              setGtAxles(Number.isNaN(parsed) ? 0 : Math.max(0, parsed));
            }}
            aria-label="Expected axle count"
          />
          <button
            type="button"
            className="primary"
            aria-label="Increase axle count"
            title="Increase (+1 / Space)"
            onClick={incrementAxles}
          >
            +1 (Space)
          </button>
        </div>

        <div className="toggle-group" role="group" aria-label="Single-frame step">
          <button
            type="button"
            className="toggle-btn"
            title="Step back 1 frame (,)"
            onClick={() => stepFrame(-1)}
          >
            ‹ -1f
          </button>
          <button
            type="button"
            className="toggle-btn"
            title="Step forward 1 frame (.)"
            onClick={() => stepFrame(1)}
          >
            +1f ›
          </button>
        </div>

        <button type="button" onClick={() => setGtAxles(0)}>
          Reset
        </button>

        <div className="toggle-group" role="group" aria-label="Train Direction">
          <button
            type="button"
            className={`toggle-btn${gtDirection === 'L->R' ? ' active' : ''}`}
            aria-pressed={gtDirection === 'L->R'}
            onClick={() => setGtDirection('L->R')}
          >
            L → R
          </button>
          <button
            type="button"
            className={`toggle-btn${gtDirection === 'R->L' ? ' active' : ''}`}
            aria-pressed={gtDirection === 'R->L'}
            onClick={() => setGtDirection('R->L')}
          >
            R → L
          </button>
        </div>
      </div>

      <details className="info-banner">
        <summary>Guide: How to hand-count clips for axle-counter eval</summary>
        <div className="info-grid">
          <div className="info-item">
            <strong>What is this tab for?</strong>
            <span>
              Creates verified ground-truth counts in <code>ground_truth_clips.yaml</code> so you can benchmark YOLO +
              ByteTrack accuracy automatically with <code>uv run axle-counter eval</code>.
            </span>
          </div>
          <div className="info-item">
            <strong>Workflow</strong>
            <span>
              Pick a clean single-shot clip, play at <b>0.5×</b> or <b>0.25×</b>, tap <b>Space</b> (or <b>+1</b>) as
              each wheel crosses the yellow reference line, pick the travel direction, and click <b>Save</b>.
            </span>
          </div>
        </div>
      </details>

      <main className="roi-stage">
        {selectedVideo ? (
          <div className="gt-video-wrap">
            <video
              ref={videoRef}
              key={selectedVideo}
              src={`/video?path=${encodeURIComponent(selectedVideo)}`}
              controls
              preload="metadata"
              onLoadedMetadata={(e) => {
                e.currentTarget.playbackRate = playbackRate;
                if (e.currentTarget.videoWidth > 0) {
                  setVideoWidth(e.currentTarget.videoWidth);
                }
              }}
              onPlay={(e) => {
                e.currentTarget.blur();
              }}
            />
            {(() => {
              const roiW = Math.max(0.01, activeRoi.x_max - activeRoi.x_min);
              const roiH = Math.max(0.01, activeRoi.y_max - activeRoi.y_min);
              const hystFrac = hysteresisPx / Math.max(1, videoWidth);
              const lineRelPct = ((activeRoi.line_x - activeRoi.x_min) / roiW) * 100;
              const bandLeftPct = Math.max(0, ((activeRoi.line_x - hystFrac - activeRoi.x_min) / roiW) * 100);
              const bandRightPct = Math.min(100, ((activeRoi.line_x + hystFrac - activeRoi.x_min) / roiW) * 100);
              return (
                <div className="gt-overlay-layer" aria-hidden="true">
                  <div
                    className="gt-roi-box"
                    style={{
                      left: `${(activeRoi.x_min * 100).toFixed(2)}%`,
                      top: `${(activeRoi.y_min * 100).toFixed(2)}%`,
                      width: `${(roiW * 100).toFixed(2)}%`,
                      height: `${(roiH * 100).toFixed(2)}%`,
                    }}
                  >
                    {hysteresisPx > 0 && (
                      <div
                        className="gt-hyst-band"
                        style={{
                          left: `${bandLeftPct.toFixed(2)}%`,
                          width: `${Math.max(0, bandRightPct - bandLeftPct).toFixed(2)}%`,
                        }}
                      />
                    )}
                    <div
                      className={`gt-center-line${lineFlash ? ' flash' : ''}`}
                      style={{ left: `${lineRelPct.toFixed(2)}%` }}
                    />
                  </div>
                </div>
              );
            })()}
          </div>
        ) : (
          <div style={{ color: '#9aa7b8' }}>No MP4 clips found in output/clips/.</div>
        )}
      </main>

      <section className="eval-panel" aria-labelledby="evalHeading">
        <div className="settings-card-hdr" style={{ marginBottom: 10 }}>
          <div>
            <h2 id="evalHeading" style={{ margin: 0, fontSize: 15 }}>
              1-Click Eval Benchmark (<code>axle-counter eval</code>)
            </h2>
            <p className="settings-sub">
              Runs YOLO + ByteTrack on all enabled clips in <code>ground_truth_clips.yaml</code> and compares against
              your hand-counted axles.
            </p>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <label htmlFor="evalWeightsInput" style={{ fontSize: 12, color: '#9aa7b8' }}>
              Weights
            </label>
            <input
              id="evalWeightsInput"
              type="text"
              value={evalWeights}
              onChange={(e) => setEvalWeights(e.target.value)}
              size={24}
            />
            <button
              type="button"
              className="primary"
              disabled={evalRunning}
              onClick={() => void runEvalBenchmark()}
            >
              {evalRunning ? 'Evaluating...' : 'Run Eval Benchmark'}
            </button>
          </div>
        </div>

        {evalStage && (
          <div style={{ fontSize: 12.5, color: '#38bdf8', marginBottom: 10 }}>
            {evalStage}
            {evalSummary && (
              <>
                {' '}
                &nbsp;|&nbsp; <b>MAE:</b> {evalSummary.mae.toFixed(2)} &nbsp;|&nbsp; <b>Total Axles:</b>{' '}
                {evalSummary.total_predicted_axles} / {evalSummary.total_expected_axles}
              </>
            )}
          </div>
        )}

        {evalSummary && evalSummary.results.length > 0 && (
          <table>
            <thead>
              <tr>
                <th>Clip</th>
                <th>Status</th>
                <th>Expected</th>
                <th>Predicted</th>
                <th>Δ</th>
                <th>Direction</th>
                <th>Time (s)</th>
              </tr>
            </thead>
            <tbody>
              {evalSummary.results.map((r) => {
                const pillCls =
                  r.status === 'EXACT'
                    ? 'p-ok'
                    : r.status === 'MISMATCH'
                      ? 'p-err'
                      : r.status === 'MISSING'
                        ? 'p-warn'
                        : 'p-muted';
                return (
                  <tr key={r.name}>
                    <td>
                      <b>{r.name}</b>
                    </td>
                    <td>
                      <span className={`pill ${pillCls}`}>{r.status}</span>
                    </td>
                    <td>{r.expected_axles ?? '-'}</td>
                    <td>{r.predicted_axles ?? '-'}</td>
                    <td>
                      {r.error === null ? (
                        '-'
                      ) : r.error === 0 ? (
                        <span style={{ color: '#86efac', fontWeight: 600 }}>0</span>
                      ) : (
                        <span className="pill p-err">{r.error > 0 ? `+${r.error}` : String(r.error)}</span>
                      )}
                    </td>
                    <td>
                      {r.predicted_direction || '-'}
                      {r.expected_direction && r.predicted_direction && r.expected_direction !== r.predicted_direction
                        ? ` (exp ${r.expected_direction})`
                        : ''}
                    </td>
                    <td>{r.elapsed_seconds.toFixed(1)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </section>

      <footer className="studio-footer">
        <div>
          <b>K:</b> Play / Pause &nbsp;|&nbsp; <b>, / .:</b> Step ±1 frame &nbsp;|&nbsp; <b>Space / +:</b> +1 Axle
          &nbsp;|&nbsp; <b>Backspace / -:</b> −1 &nbsp;|&nbsp; <b>0:</b> Reset &nbsp;|&nbsp; <b>Enter:</b> Save
        </div>
        <div>{selectedVideo}</div>
      </footer>
    </div>
  );
}
