import { useCallback, useEffect, useRef, useState } from 'react';
import { Toast } from './components/Toast';
import { AuditReportPage } from './pages/AuditReportPage';
import { LabelerPage } from './pages/LabelerPage';
import { RoiPickerPage } from './pages/RoiPickerPage';
import type { StudioRoute, ToastState } from './types';

function normalizeRoute(pathname: string): StudioRoute {
  if (pathname.startsWith('/roi')) return '/roi';
  if (pathname.startsWith('/audit')) return '/audit';
  return '/';
}

export function App() {
  const standaloneRoi = Boolean(window.__STANDALONE_ROI__);
  const [route, setRoute] = useState<StudioRoute>(() =>
    standaloneRoi ? '/roi' : normalizeRoute(window.location.pathname),
  );
  const [toast, setToast] = useState<ToastState | null>(null);
  const toastIdRef = useRef(0);

  const showToast = useCallback((message: string, color = '#16a34a') => {
    toastIdRef.current += 1;
    setToast({ id: toastIdRef.current, message, color });
  }, []);

  const dismissToast = useCallback(() => setToast(null), []);

  const navigate = useCallback((next: StudioRoute) => {
    if (window.location.pathname !== next) {
      window.history.pushState({}, '', next);
    }
    setRoute(next);
  }, []);

  useEffect(() => {
    if (standaloneRoi) return;
    const onPopState = () => setRoute(normalizeRoute(window.location.pathname));
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, [standaloneRoi]);

  return (
    <>
      {standaloneRoi ? (
        <RoiPickerPage onNavigate={navigate} standalone onToast={showToast} />
      ) : route === '/roi' ? (
        <RoiPickerPage onNavigate={navigate} onToast={showToast} />
      ) : route === '/audit' ? (
        <AuditReportPage onNavigate={navigate} />
      ) : (
        <LabelerPage onNavigate={navigate} onToast={showToast} />
      )}
      <Toast toast={toast} onDismiss={dismissToast} />
    </>
  );
}
