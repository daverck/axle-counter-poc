interface LoadingOverlayProps {
  visible: boolean;
  message?: string;
  fixed?: boolean;
}

export function LoadingOverlay({ visible, message = 'Loading...', fixed = false }: LoadingOverlayProps) {
  if (!visible) return null;
  return (
    <div className={`loading-overlay${fixed ? ' fixed' : ''}`} role="status" aria-live="polite">
      <div className="spinner" aria-hidden="true" />
      <div className="loading-text">{message}</div>
    </div>
  );
}
