import { useEffect, useRef } from 'react';

interface ShortcutsModalProps {
  open: boolean;
  onClose: () => void;
}

const LABELER_SHORTCUTS: [string, string][] = [
  ['Space / Enter / D / →', 'Save & go to next frame'],
  ['A / ←', 'Save & go to previous frame'],
  ['Wheel', 'Zoom in / out (1×–6×)'],
  ['Middle-Drag or Alt+Drag', 'Pan zoomed image'],
  ['0', 'Reset zoom & pan'],
  ['E or Shift+Drag', 'Draw / superpose box over existing boxes'],
  ['H', 'Toggle Only train_wheel view'],
  ['1–9', 'Switch active class (or re-class selected box)'],
  ['Ctrl+Z / Z', 'Undo last box edit'],
  ['Del / Backspace / Right-Click', 'Delete selected / hovered box'],
  ['C', 'Clear visible boxes'],
  ['S / U', 'Skip frame / Undo skip'],
  ['?', 'Open or close this shortcuts dialog'],
];

const ROI_SHORTCUTS: [string, string][] = [
  ['N / →', 'Step forward +15 frames'],
  ['P / ←', 'Step backward -15 frames'],
  ['Right-Click', 'Place yellow counting line'],
  ['Enter', 'Save ROI to config.yaml'],
];

const GROUND_TRUTH_SHORTCUTS: [string, string][] = [
  ['K', 'Play / Pause video'],
  [', / .', 'Step backward / forward 1 frame (pauses video)'],
  ['Space / +', 'Increment axle count (+1) & flash counting line'],
  ['Backspace / -', 'Decrement axle count (−1)'],
  ['0', 'Reset axle count to 0'],
  ['Enter', 'Save clip count to ground_truth_clips.yaml'],
];

export function ShortcutsModal({ open, onClose }: ShortcutsModalProps) {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!open) return;
    closeBtnRef.current?.focus();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="modal-card" role="dialog" aria-modal="true" aria-labelledby="shortcutsTitle">
        <div className="modal-header">
          <h2 id="shortcutsTitle">Keyboard Shortcuts</h2>
          <button ref={closeBtnRef} type="button" onClick={onClose} aria-label="Close shortcuts dialog">
            ✕ Close
          </button>
        </div>

        <div className="modal-body">
          <h3>Labeler</h3>
          <dl className="shortcut-list">
            {LABELER_SHORTCUTS.map(([keys, desc]) => (
              <div key={keys} className="shortcut-row">
                <dt>
                  <kbd>{keys}</kbd>
                </dt>
                <dd>{desc}</dd>
              </div>
            ))}
          </dl>

          <h3>ROI Picker</h3>
          <dl className="shortcut-list">
            {ROI_SHORTCUTS.map(([keys, desc]) => (
              <div key={keys} className="shortcut-row">
                <dt>
                  <kbd>{keys}</kbd>
                </dt>
                <dd>{desc}</dd>
              </div>
            ))}
          </dl>

          <h3>Ground Truth Counter</h3>
          <dl className="shortcut-list">
            {GROUND_TRUTH_SHORTCUTS.map(([keys, desc]) => (
              <div key={keys} className="shortcut-row">
                <dt>
                  <kbd>{keys}</kbd>
                </dt>
                <dd>{desc}</dd>
              </div>
            ))}
          </dl>
        </div>
      </div>
    </div>
  );
}
