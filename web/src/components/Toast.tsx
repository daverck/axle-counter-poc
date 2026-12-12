import { useEffect } from 'react';
import type { ToastState } from '../types';

interface ToastProps {
  toast: ToastState | null;
  onDismiss: () => void;
}

export function Toast({ toast, onDismiss }: ToastProps) {
  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(onDismiss, 2800);
    return () => window.clearTimeout(timer);
  }, [toast, onDismiss]);

  if (!toast) return null;
  return (
    <div className="toast" style={{ background: toast.color }} role="status" aria-live="polite">
      {toast.message}
    </div>
  );
}
