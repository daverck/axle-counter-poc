import { useCallback, useEffect, useRef, useState } from 'react';
import { AppBar } from '../components/AppBar';
import { LoadingOverlay } from '../components/LoadingOverlay';
import type { AuditRow, AuditSummary, HeartbeatData, StudioRoute } from '../types';

interface AuditReportPageProps {
  onNavigate: (route: StudioRoute) => void;
  onOpenShortcuts: () => void;
}

export function AuditReportPage({ onNavigate, onOpenShortcuts }: AuditReportPageProps) {
  const [camCsv, setCamCsv] = useState('output/camera_passages.csv');
  const [fbgCsv, setFbgCsv] = useState('output/synth/fbg_passages.csv');
  const [tolerance, setTolerance] = useState('15');
  const [activeFilter, setActiveFilter] = useState<'all' | 'issues'>('all');
  const [rows, setRows] = useState<AuditRow[]>([]);
  const [summary, setSummary] = useState<AuditSummary | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const [heartbeat, setHeartbeat] = useState<HeartbeatData | null>(null);
  const [heartbeatChecked, setHeartbeatChecked] = useState(false);

  const [playingClip, setPlayingClip] = useState<{ path: string; label: string; src: string } | null>(null);
  const playerRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const loadHealth = useCallback(async () => {
    try {
      const res = await fetch('/api/health');
      const data = await res.json();
      setHeartbeat(data.exists && data.heartbeat ? data.heartbeat : null);
    } catch {
      setHeartbeat(null);
    } finally {
      setHeartbeatChecked(true);
    }
  }, []);

  const loadAudit = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    void loadHealth();
    try {
      const url = `/api/audit?camera_csv=${encodeURIComponent(camCsv.trim())}&fbg_csv=${encodeURIComponent(
        fbgCsv.trim(),
      )}&tolerance=${encodeURIComponent(tolerance || '15')}`;
      const res = await fetch(url);
      const data = await res.json();
      if (!data.ok) {
        setErrorMsg(data.error || 'Unable to run cross-check.');
        setRows([]);
        setSummary(null);
        return;
      }
      setSummary(data.summary);
      setRows(data.rows || []);
    } catch (e) {
      setErrorMsg(String(e));
      setRows([]);
      setSummary(null);
    } finally {
      setLoading(false);
    }
  }, [camCsv, fbgCsv, tolerance, loadHealth]);

  useEffect(() => {
    document.title = 'Axle Counter Studio — Audit Report';
    void loadAudit();
    // Only auto-run on initial mount; user clicks "Run Cross-Check" for updated paths.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const visibleRows = activeFilter === 'issues' ? rows.filter((r) => r.status !== 'MATCH') : rows;

  const playVideo = (path: string, label: string) => {
    const src = `/video?path=${encodeURIComponent(path)}&t=${Date.now()}`;
    setPlayingClip({ path, label, src });
    window.setTimeout(() => {
      playerRef.current?.scrollIntoView({ behavior: 'smooth' });
      videoRef.current?.play().catch(() => {});
    }, 50);
  };

  const closePlayer = () => {
    if (videoRef.current) {
      videoRef.current.pause();
    }
    setPlayingClip(null);
  };

  const diskPct = heartbeat ? Number(heartbeat.disk_usage_percent || 0) : null;
  const ntpVal = heartbeat?.clock_sync?.ntp_synced ?? null;

  return (
    <div className="studio-shell scrollable">
      <AppBar
        activeRoute="/audit"
        onNavigate={onNavigate}
        onOpenShortcuts={onOpenShortcuts}
        rightSlot={
          <button type="button" className="primary" onClick={() => void loadAudit()}>
            Run Cross-Check
          </button>
        }
      />

      <div className="subbar">
        <div className="group">
          <label htmlFor="camCsv">Camera CSV</label>
          <input id="camCsv" type="text" value={camCsv} onChange={(e) => setCamCsv(e.target.value)} size={28} />
        </div>
        <div className="group">
          <label htmlFor="fbgCsv">FBG CSV</label>
          <input id="fbgCsv" type="text" value={fbgCsv} onChange={(e) => setFbgCsv(e.target.value)} size={28} />
        </div>
        <div className="group">
          <label htmlFor="tolInput">Tolerance (s)</label>
          <input
            id="tolInput"
            type="number"
            value={tolerance}
            onChange={(e) => setTolerance(e.target.value)}
            min={1}
            max={300}
            style={{ width: 68 }}
          />
        </div>
      </div>

      <main className="audit-main">
        <div className="health-bar" aria-label="Field Daemon Health">
          <span>
            <b>Field Daemon:</b>{' '}
            {!heartbeatChecked ? (
              <span className="pill p-muted">checking...</span>
            ) : !heartbeat ? (
              <span className="pill p-muted">not running</span>
            ) : (
              <span
                className={`pill ${
                  heartbeat.status === 'running'
                    ? 'p-ok'
                    : heartbeat.status === 'error'
                      ? 'p-err'
                      : 'p-muted'
                }`}
              >
                {heartbeat.status || 'unknown'}
              </span>
            )}
          </span>
          <span>
            <b>Disk:</b>{' '}
            {diskPct !== null ? (
              <span className={`pill ${diskPct >= 85 ? 'p-err' : diskPct >= 75 ? 'p-warn' : 'p-ok'}`}>
                {diskPct.toFixed(1)}%
              </span>
            ) : (
              '-'
            )}
          </span>
          <span>
            <b>NTP Clock:</b>{' '}
            {ntpVal === true ? (
              <span className="pill p-ok">synced</span>
            ) : ntpVal === false ? (
              <span className="pill p-err">unsynced</span>
            ) : (
              <span className="pill p-muted">{heartbeat ? 'unknown' : '-'}</span>
            )}
          </span>
          <span>
            <b>Last Passage:</b>{' '}
            <span style={{ color: '#cbd5e1' }}>
              {!heartbeat
                ? 'No watch_heartbeat.json yet (start with: axle-counter watch)'
                : heartbeat.last_passage
                  ? `${heartbeat.last_passage.axle_count} axles (${heartbeat.last_passage.direction}) at ${heartbeat.last_passage.timestamp_utc}`
                  : `${heartbeat.clips_processed || 0} clip(s) processed`}
            </span>
          </span>
          {heartbeat?.updated_utc && (
            <span style={{ marginLeft: 'auto', fontSize: 11, color: '#9aa7b8' }}>
              Updated: {heartbeat.updated_utc}
            </span>
          )}
        </div>

        {errorMsg && (
          <div className="error-box" role="alert">
            {errorMsg}
          </div>
        )}

        <div className="kpis">
          <div className="card">
            <div className="lbl">Match Rate</div>
            <div className="val">
              {summary && summary.matched_total ? `${summary.match_rate_percent.toFixed(1)}%` : '-'}
            </div>
            <div className="sub">
              {summary ? `${summary.matches} exact of ${summary.matched_total} paired` : '-'}
            </div>
          </div>
          <div className="card">
            <div className="lbl">Discrepancies</div>
            <div className="val">{summary ? String(summary.mismatches) : '-'}</div>
            <div className="sub">
              {summary ? `Cam-only: ${summary.camera_only} | FBG-only: ${summary.fbg_only}` : '-'}
            </div>
          </div>
          <div className="card">
            <div className="lbl">Total Axles (Cam / FBG)</div>
            <div className="val">
              {summary ? `${summary.total_camera_axles} / ${summary.total_fbg_axles}` : '-'}
            </div>
            <div className="sub">Matched passages</div>
          </div>
          <div className="card">
            <div className="lbl">Max |Clock Drift|</div>
            <div className="val">
              {summary && summary.max_abs_dt !== null ? `${summary.max_abs_dt.toFixed(2)} s` : '-'}
            </div>
            <div className="sub">Seconds between logs</div>
          </div>
        </div>

        <div className="audit-toolbar">
          <div className="toggle-group" role="group" aria-label="Filter Audit Events">
            <button
              type="button"
              className={`toggle-btn${activeFilter === 'all' ? ' active' : ''}`}
              aria-pressed={activeFilter === 'all'}
              onClick={() => setActiveFilter('all')}
            >
              {activeFilter === 'all' && <span className="toggle-check">✓</span>}
              All Events
            </button>
            <button
              type="button"
              className={`toggle-btn${activeFilter === 'issues' ? ' active' : ''}`}
              aria-pressed={activeFilter === 'issues'}
              onClick={() => setActiveFilter('issues')}
            >
              {activeFilter === 'issues' && <span className="toggle-check">✓</span>}
              Mismatches &amp; Unmatched Only
            </button>
          </div>
          <div style={{ fontSize: 12, color: '#9aa7b8' }}>
            Showing {visibleRows.length} of {rows.length} event(s)
          </div>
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
          <tbody>
            {visibleRows.length === 0 ? (
              <tr>
                <td colSpan={6} style={{ textAlign: 'center', color: '#9aa7b8' }}>
                  No events to display.
                </td>
              </tr>
            ) : (
              visibleRows.map((r, i) => {
                const clip = r.debug_video_path || r.clip_path || '';
                return (
                  <tr key={`${r.timestamp_utc}-${i}`}>
                    <td>
                      <span className={`badge b-${r.status}`}>{r.status}</span>
                    </td>
                    <td>{r.timestamp_utc}</td>
                    <td>{r.camera_axles !== null ? r.camera_axles : '-'}</td>
                    <td>{r.fbg_axles !== null ? r.fbg_axles : '-'}</td>
                    <td>
                      {r.time_diff_seconds !== null
                        ? `${r.time_diff_seconds >= 0 ? '+' : ''}${r.time_diff_seconds.toFixed(2)}`
                        : '-'}
                    </td>
                    <td>
                      {clip ? (
                        <>
                          <button
                            type="button"
                            onClick={() => playVideo(clip, `${r.status} ${r.timestamp_utc}`)}
                          >
                            Play Clip
                          </button>{' '}
                          <span style={{ color: '#9aa7b8', fontSize: 11 }}>{clip}</span>
                        </>
                      ) : (
                        <span style={{ color: '#9aa7b8' }}>-</span>
                      )}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>

        {playingClip && (
          <div className="player-wrap" ref={playerRef}>
            <h3>
              <span>
                {playingClip.label} — {playingClip.path}
              </span>
              <button type="button" onClick={closePlayer}>
                Close
              </button>
            </h3>
            <video ref={videoRef} src={playingClip.src} controls preload="metadata" />
          </div>
        )}
      </main>

      <LoadingOverlay visible={loading} message="Running cross-check..." fixed />
    </div>
  );
}
