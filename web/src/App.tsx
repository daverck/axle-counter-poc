import { useCallback, useEffect, useRef, useState } from 'react';
import { ShortcutsModal } from './components/ShortcutsModal';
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
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const toastIdRef = useRef(0);

  const showToast = useCallback((message: string, color = '#15803d') => {
    toastIdRef.current += 1;
    setToast({ id: toastIdRef.current, message, color });
  }, []);

  const dismissToast = useCallback(() => setToast(null), []);
  const openShortcuts = useCallback(() => setShortcutsOpen(true), []);
  const closeShortcuts = useCallback(() => setShortcutsOpen(false), []);

  const navigate = useCallback((next: StudioRoute) => {
    if (window.location.pathname !== next) {
      window.history.pushState({}, '', next);
    }
    setRoute(next);
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if (e.key === '?') {
        e.preventDefault();
        setShortcutsOpen((v) => !v);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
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
        <RoiPickerPage onNavigate={navigate} standalone onToast={showToast} onOpenShortcuts={openShortcuts} />
      ) : route === '/roi' ? (
        <RoiPickerPage onNavigate={navigate} onToast={showToast} onOpenShortcuts={openShortcuts} />
      ) : route === '/audit' ? (
        <AuditReportPage onNavigate={navigate} onOpenShortcuts={openShortcuts} />
      ) : (
        <LabelerPage onNavigate={navigate} onToast={showToast} onOpenShortcuts={openShortcuts} />
      )}
      <ShortcutsModal open={shortcutsOpen} onClose={closeShortcuts} />
      <Toast toast={toast} onDismiss={dismissToast} />
    </>
  );
}
