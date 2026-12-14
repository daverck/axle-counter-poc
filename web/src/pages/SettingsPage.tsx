import { useCallback, useEffect, useState } from 'react';
import { AppBar } from '../components/AppBar';
import type { StudioRoute } from '../types';

interface SettingsPageProps {
  onNavigate: (route: StudioRoute) => void;
  fieldMode?: boolean;
  onToast: (message: string, color?: string) => void;
  onOpenShortcuts: () => void;
}

interface DoctorCheck {
  name: string;
  status: 'PASS' | 'WARN' | 'FAIL' | 'SKIP' | string;
  detail: string;
}

export function SettingsPage({ onNavigate, fieldMode = false, onToast, onOpenShortcuts }: SettingsPageProps) {
  // Pre-Flight Doctor state
  const [doctorRunning, setDoctorRunning] = useState(false);
  const [doctorVerdict, setDoctorVerdict] = useState<string>('');
  const [doctorOk, setDoctorOk] = useState<boolean | null>(null);
  const [doctorChecks, setDoctorChecks] = useState<DoctorCheck[]>([]);

  // Camera / RTSP state
  const [camUri, setCamUri] = useState('');
  const [camUser, setCamUser] = useState('');
  const [camPass, setCamPass] = useState('');
  const [camHasPass, setCamHasPass] = useState(false);
  const [camFps, setCamFps] = useState('30');
  const [camReconnect, setCamReconnect] = useState('2');
  const [camRedacted, setCamRedacted] = useState('');
  const [camOrigin, setCamOrigin] = useState('config.yaml');
  const [camTesting, setCamTesting] = useState(false);
  const [camTestResult, setCamTestResult] = useState<{ ok: boolean; message: string; snapshot?: string } | null>(null);

  // MQTT Broker state
  const [mqttEnabled, setMqttEnabled] = useState(false);
  const [mqttHost, setMqttHost] = useState('localhost');
  const [mqttPort, setMqttPort] = useState('1883');
  const [mqttClientId, setMqttClientId] = useState('axle-counter-camera-01');
  const [mqttTech, setMqttTech] = useState('camera-yolo');
  const [mqttTopicPassages, setMqttTopicPassages] = useState('alstom/poc/axle-counter/camera-yolo/passages');
  const [mqttTopicHealth, setMqttTopicHealth] = useState('alstom/poc/axle-counter/camera-yolo/health');
  const [mqttZeroAxle, setMqttZeroAxle] = useState(false);
  const [mqttTls, setMqttTls] = useState(false);
  const [mqttCaCerts, setMqttCaCerts] = useState('');
  const [mqttUser, setMqttUser] = useState('');
  const [mqttPass, setMqttPass] = useState('');
  const [mqttHasPass, setMqttHasPass] = useState(false);
  const [mqttTesting, setMqttTesting] = useState(false);
  const [mqttTestResult, setMqttTestResult] = useState<{ ok: boolean; message: string } | null>(null);

  const runDoctor = useCallback(async () => {
    setDoctorRunning(true);
    try {
      const res = await fetch('/api/doctor');
      const data = await res.json();
      setDoctorOk(Boolean(data.ok));
      setDoctorVerdict(data.verdict || '');
      setDoctorChecks(data.checks || []);
    } catch (e) {
      onToast(`Doctor check failed: ${String(e)}`, '#b91c1c');
    } finally {
      setDoctorRunning(false);
    }
  }, [onToast]);

  useEffect(() => {
    document.title = 'Axle Counter Studio — Settings';
    void (async () => {
      try {
        const [camRes, mqttRes] = await Promise.all([fetch('/api/camera/config'), fetch('/api/mqtt/config')]);
        if (camRes.ok) {
          const c = await camRes.json();
          setCamUri(c.uri || '');
          setCamUser(c.username || '');
          setCamHasPass(Boolean(c.has_password));
          setCamFps(String(c.fps ?? 30));
          setCamReconnect(String(c.reconnect_delay_seconds ?? 2));
          setCamRedacted(c.redacted_uri || c.uri || '');
          setCamOrigin(c.source_origin || 'config.yaml');
        }
        if (mqttRes.ok) {
          const m = await mqttRes.json();
          setMqttEnabled(Boolean(m.enabled));
          setMqttHost(m.broker_host || 'localhost');
          setMqttPort(String(m.broker_port ?? 1883));
          setMqttClientId(m.client_id || 'axle-counter-camera-01');
          setMqttTech(m.technology || 'camera-yolo');
          setMqttTopicPassages(m.topic_passages || 'alstom/poc/axle-counter/camera-yolo/passages');
          setMqttTopicHealth(m.topic_health || 'alstom/poc/axle-counter/camera-yolo/health');
          setMqttZeroAxle(Boolean(m.publish_zero_axle));
          setMqttTls(Boolean(m.tls_enabled));
          setMqttCaCerts(m.tls_ca_certs || '');
          setMqttUser(m.username || '');
          setMqttHasPass(Boolean(m.has_password));
        }
      } catch {
        onToast('Failed to load settings', '#b91c1c');
      }
    })();
  }, [onToast]);

  const testCamera = async () => {
    if (!camUri.trim()) return;
    setCamTesting(true);
    setCamTestResult(null);
    try {
      const res = await fetch('/api/camera/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          uri: camUri.trim(),
          username: camUser.trim(),
          password: camPass,
          fps: parseFloat(camFps) || 30,
          reconnect_delay_seconds: parseFloat(camReconnect) || 2,
        }),
      });
      const data = await res.json();
      if (data.ok) {
        setCamTestResult({
          ok: true,
          message: `Connected: ${data.redacted_uri} (${data.width}×${data.height}, ${data.fps} FPS)`,
          snapshot: data.snapshot_data_url,
        });
      } else {
        setCamTestResult({ ok: false, message: data.error || 'Camera connection failed' });
      }
    } catch (e) {
      setCamTestResult({ ok: false, message: String(e) });
    } finally {
      setCamTesting(false);
    }
  };

  const saveCamera = async () => {
    if (!camUri.trim()) return;
    const res = await fetch('/api/camera/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        uri: camUri.trim(),
        username: camUser.trim(),
        password: camPass,
        fps: parseFloat(camFps) || 30,
        reconnect_delay_seconds: parseFloat(camReconnect) || 2,
      }),
    });
    const data = await res.json();
    if (data.ok) {
      setCamRedacted(data.redacted_uri);
      setCamOrigin(data.saved_to);
      if (camPass) {
        setCamHasPass(true);
        setCamPass('');
      }
      onToast(`Saved camera (${data.redacted_uri}) -> ${data.saved_to}`);
    } else {
      onToast(data.error || 'Failed to save camera config', '#b91c1c');
    }
  };

  const mqttPayload = () => ({
    enabled: mqttEnabled,
    broker_host: mqttHost.trim() || 'localhost',
    broker_port: parseInt(mqttPort, 10) || 1883,
    client_id: mqttClientId.trim() || 'axle-counter-camera-01',
    technology: mqttTech,
    topic_passages: mqttTopicPassages.trim(),
    topic_health: mqttTopicHealth.trim(),
    publish_zero_axle: mqttZeroAxle,
    tls_enabled: mqttTls,
    tls_ca_certs: mqttCaCerts.trim(),
    username: mqttUser.trim(),
    password: mqttPass,
  });

  const testMqtt = async () => {
    setMqttTesting(true);
    setMqttTestResult(null);
    try {
      const res = await fetch('/api/mqtt/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(mqttPayload()),
      });
      const data = await res.json();
      setMqttTestResult({ ok: Boolean(data.ok), message: data.message || data.error || 'Done' });
    } catch (e) {
      setMqttTestResult({ ok: false, message: String(e) });
    } finally {
      setMqttTesting(false);
    }
  };

  const saveMqtt = async () => {
    const res = await fetch('/api/mqtt/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(mqttPayload()),
    });
    const data = await res.json();
    if (data.ok) {
      if (mqttPass) {
        setMqttHasPass(true);
        setMqttPass('');
      }
      onToast(`Saved MQTT config (${data.broker}) -> ${data.config_path}`);
    } else {
      onToast(data.error || 'Failed to save MQTT config', '#b91c1c');
    }
  };

  const statusPillClass = (s: string) =>
    s === 'PASS' ? 'p-ok' : s === 'WARN' ? 'p-warn' : s === 'FAIL' ? 'p-err' : 'p-muted';

  return (
    <div className="studio-shell scrollable">
      <AppBar
        activeRoute="/settings"
        onNavigate={onNavigate}
        fieldMode={fieldMode}
        onOpenShortcuts={onOpenShortcuts}
        rightSlot={
          <button type="button" className="primary" disabled={doctorRunning} onClick={() => void runDoctor()}>
            {doctorRunning ? 'Running Doctor...' : 'Run Pre-Flight Check'}
          </button>
        }
      />

      <main className="audit-main">
        {/* 1. Pre-Flight Doctor Card */}
        <section className="card settings-card" aria-labelledby="doctorHeading">
          <div className="settings-card-hdr">
            <div>
              <h2 id="doctorHeading">On-Site Pre-Flight Check (Doctor)</h2>
              <p className="settings-sub">
                Verifies ROI bounds, RTSP/video source, YOLO weights, OS NTP clock sync, disk space, and MQTT broker
                reachability in one click.
              </p>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              {doctorVerdict && (
                <span className={`pill ${doctorOk ? 'p-ok' : 'p-err'}`}>{doctorVerdict}</span>
              )}
              <button type="button" className="primary" disabled={doctorRunning} onClick={() => void runDoctor()}>
                {doctorRunning ? 'Checking...' : 'Run Pre-Flight Check'}
              </button>
            </div>
          </div>

          {doctorChecks.length > 0 && (
            <table style={{ marginTop: 12 }}>
              <thead>
                <tr>
                  <th style={{ width: 90 }}>Status</th>
                  <th style={{ width: 200 }}>Component</th>
                  <th>Details</th>
                </tr>
              </thead>
              <tbody>
                {doctorChecks.map((c) => (
                  <tr key={c.name}>
                    <td>
                      <span className={`pill ${statusPillClass(c.status)}`}>{c.status}</span>
                    </td>
                    <td>
                      <b>{c.name}</b>
                    </td>
                    <td>{c.detail}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>

        {/* 2. Camera / RTSP Setup Card */}
        <section className="card settings-card" aria-labelledby="camHeading">
          <div className="settings-card-hdr">
            <div>
              <h2 id="camHeading">Camera / RTSP Setup</h2>
              <p className="settings-sub">
                Current: <code>{camRedacted || '(not set)'}</code> ({camOrigin}). RTSP passwords are stored only in
                gitignored <code>.env.field</code>.
              </p>
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              <button type="button" className="primary" disabled={camTesting} onClick={() => void testCamera()}>
                {camTesting ? 'Testing...' : 'Test & Snapshot'}
              </button>
              <button type="button" className="success" onClick={() => void saveCamera()}>
                Save Camera
              </button>
            </div>
          </div>

          <div className="settings-grid">
            <div className="field" style={{ gridColumn: 'span 2' }}>
              <label htmlFor="camUriInput">RTSP URL / Webcam Index / Video Path</label>
              <input
                id="camUriInput"
                type="text"
                placeholder="rtsp://192.168.1.50:554/stream1"
                value={camUri}
                onChange={(e) => setCamUri(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="camUserInput">RTSP Username</label>
              <input
                id="camUserInput"
                type="text"
                autoComplete="username"
                placeholder="admin"
                value={camUser}
                onChange={(e) => setCamUser(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="camPassInput">RTSP Password (.env.field)</label>
              <input
                id="camPassInput"
                type="password"
                autoComplete="current-password"
                placeholder={camHasPass ? '•••••••• (keep existing)' : 'password'}
                value={camPass}
                onChange={(e) => setCamPass(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="camFpsInput">Target FPS</label>
              <input
                id="camFpsInput"
                type="number"
                min={1}
                max={240}
                value={camFps}
                onChange={(e) => setCamFps(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="camRecInput">Reconnect Delay (s)</label>
              <input
                id="camRecInput"
                type="number"
                min={0.5}
                max={60}
                step={0.5}
                value={camReconnect}
                onChange={(e) => setCamReconnect(e.target.value)}
              />
            </div>
          </div>

          {camTestResult && (
            <div className="cam-preview" style={{ margin: '12px 0 0 0' }}>
              {camTestResult.snapshot && <img src={camTestResult.snapshot} alt="Live camera test snapshot" />}
              <div>
                <span className={`pill ${camTestResult.ok ? 'p-ok' : 'p-err'}`}>
                  {camTestResult.ok ? 'OK' : 'FAILED'}
                </span>{' '}
                <span>{camTestResult.message}</span>
              </div>
            </div>
          )}
        </section>

        {/* 3. MQTT Broker Setup Card */}
        <section className="card settings-card" aria-labelledby="mqttHeading">
          <div className="settings-card-hdr">
            <div>
              <h2 id="mqttHeading">MQTT Broker Setup (Alstom Telemetry)</h2>
              <p className="settings-sub">
                Publishes QoS 1 passage events and retained health/LWT with an offline SQLite store-and-forward queue.
                Credentials are saved in gitignored <code>.env.field</code>.
              </p>
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              <button type="button" className="primary" disabled={mqttTesting} onClick={() => void testMqtt()}>
                {mqttTesting ? 'Testing...' : 'Test Broker'}
              </button>
              <button type="button" className="success" onClick={() => void saveMqtt()}>
                Save MQTT
              </button>
            </div>
          </div>

          <div className="settings-toggles">
            <label className="checkbox-lbl">
              <input
                type="checkbox"
                checked={mqttEnabled}
                onChange={(e) => setMqttEnabled(e.target.checked)}
              />
              Enable MQTT publishing in <code>axle-counter watch</code>
            </label>
            <label className="checkbox-lbl">
              <input type="checkbox" checked={mqttTls} onChange={(e) => setMqttTls(e.target.checked)} />
              Use TLS (MQTTS)
            </label>
            <label className="checkbox-lbl">
              <input
                type="checkbox"
                checked={mqttZeroAxle}
                onChange={(e) => setMqttZeroAxle(e.target.checked)}
              />
              Publish 0-axle clips
            </label>
          </div>

          <div className="settings-grid">
            <div className="field">
              <label htmlFor="mqttHost">Broker Host</label>
              <input id="mqttHost" type="text" value={mqttHost} onChange={(e) => setMqttHost(e.target.value)} />
            </div>
            <div className="field">
              <label htmlFor="mqttPort">Broker Port</label>
              <input
                id="mqttPort"
                type="number"
                min={1}
                max={65535}
                value={mqttPort}
                onChange={(e) => setMqttPort(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="mqttClientId">Client / Sensor ID</label>
              <input
                id="mqttClientId"
                type="text"
                value={mqttClientId}
                onChange={(e) => setMqttClientId(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="mqttTech">Technology Namespace</label>
              <select id="mqttTech" value={mqttTech} onChange={(e) => setMqttTech(e.target.value)}>
                <option value="camera-yolo">camera-yolo</option>
                <option value="camera-classical">camera-classical</option>
                <option value="magnetic-els95">magnetic-els95</option>
              </select>
            </div>
            <div className="field" style={{ gridColumn: 'span 2' }}>
              <label htmlFor="mqttTopicP">Passages Topic (QoS 1)</label>
              <input
                id="mqttTopicP"
                type="text"
                value={mqttTopicPassages}
                onChange={(e) => setMqttTopicPassages(e.target.value)}
              />
            </div>
            <div className="field" style={{ gridColumn: 'span 2' }}>
              <label htmlFor="mqttTopicH">Health &amp; LWT Topic</label>
              <input
                id="mqttTopicH"
                type="text"
                value={mqttTopicHealth}
                onChange={(e) => setMqttTopicHealth(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="mqttUser">MQTT Username (.env.field)</label>
              <input
                id="mqttUser"
                type="text"
                autoComplete="username"
                value={mqttUser}
                onChange={(e) => setMqttUser(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="mqttPass">MQTT Password (.env.field)</label>
              <input
                id="mqttPass"
                type="password"
                autoComplete="current-password"
                placeholder={mqttHasPass ? '•••••••• (keep existing)' : 'optional'}
                value={mqttPass}
                onChange={(e) => setMqttPass(e.target.value)}
              />
            </div>
            {mqttTls && (
              <div className="field" style={{ gridColumn: 'span 2' }}>
                <label htmlFor="mqttCa">TLS CA Certificate Path (optional)</label>
                <input
                  id="mqttCa"
                  type="text"
                  placeholder="/etc/ssl/certs/alstom-ca.pem"
                  value={mqttCaCerts}
                  onChange={(e) => setMqttCaCerts(e.target.value)}
                />
              </div>
            )}
          </div>

          {mqttTestResult && (
            <div className="cam-preview" style={{ margin: '12px 0 0 0' }}>
              <span className={`pill ${mqttTestResult.ok ? 'p-ok' : 'p-err'}`}>
                {mqttTestResult.ok ? 'REACHABLE' : 'FAILED'}
              </span>
              <span>{mqttTestResult.message}</span>
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
