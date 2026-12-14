import type { ReactNode } from 'react';
import type { StudioRoute } from '../types';

interface AppBarProps {
  activeRoute: StudioRoute;
  onNavigate: (route: StudioRoute) => void;
  showNav?: boolean;
  fieldMode?: boolean;
  onOpenShortcuts?: () => void;
  rightSlot?: ReactNode;
}

const TABS: { route: StudioRoute; label: string }[] = [
  { route: '/', label: 'Labeler' },
  { route: '/roi', label: 'ROI Picker' },
  { route: '/ground-truth', label: 'Ground Truth' },
  { route: '/audit', label: 'Audit Report' },
  { route: '/settings', label: 'Settings' },
];

export function AppBar({
  activeRoute,
  onNavigate,
  showNav = true,
  fieldMode = false,
  onOpenShortcuts,
  rightSlot,
}: AppBarProps) {
  const visibleTabs = fieldMode
    ? TABS.filter((t) => t.route === '/roi' || t.route === '/audit' || t.route === '/settings')
    : TABS;
  return (
    <header className="appbar">
      <h1 className="brand">
        <span className="brand-dot" aria-hidden="true" />
        Axle Counter Studio
      </h1>
      {showNav && (
        <nav className="toggle-group" aria-label="Studio Views">
          {visibleTabs.map((tab) => {
            const isActive = activeRoute === tab.route;
            return (
              <a
                key={tab.route}
                href={tab.route}
                className={`toggle-btn${isActive ? ' active' : ''}`}
                aria-current={isActive ? 'page' : undefined}
                onClick={(e) => {
                  if (!e.metaKey && !e.ctrlKey && !e.shiftKey && e.button === 0) {
                    e.preventDefault();
                    onNavigate(tab.route);
                  }
                }}
              >
                {isActive && (
                  <span className="toggle-check" aria-hidden="true">
                    ✓
                  </span>
                )}
                {tab.label}
              </a>
            );
          })}
        </nav>
      )}
      <div className="appbar-right">
        {rightSlot}
        {onOpenShortcuts && (
          <button
            type="button"
            onClick={onOpenShortcuts}
            aria-label="Keyboard shortcuts"
            title="Keyboard shortcuts (?)"
          >
            ?
          </button>
        )}
      </div>
    </header>
  );
}
