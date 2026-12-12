import type { ReactNode } from 'react';
import type { StudioRoute } from '../types';

interface AppBarProps {
  activeRoute: StudioRoute;
  onNavigate: (route: StudioRoute) => void;
  showNav?: boolean;
  rightSlot?: ReactNode;
}

const TABS: { route: StudioRoute; label: string }[] = [
  { route: '/', label: 'Labeler' },
  { route: '/roi', label: 'ROI Picker' },
  { route: '/audit', label: 'Audit Report' },
];

export function AppBar({ activeRoute, onNavigate, showNav = true, rightSlot }: AppBarProps) {
  return (
    <header className="appbar">
      <div className="brand">
        <span className="brand-dot" aria-hidden="true" />
        Axle Counter Studio
      </div>
      {showNav && (
        <nav className="toggle-group" aria-label="Studio Views">
          {TABS.map((tab) => {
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
      {rightSlot && <div className="appbar-right">{rightSlot}</div>}
    </header>
  );
}
