import React, { useLayoutEffect, useRef } from "react";

export function Resizer({
  orientation,
  label,
  value,
  min,
  max,
  sign = 1,
  onChange,
}: {
  orientation: "vertical" | "horizontal";
  label: string;
  value: number;
  min: number;
  max: number;
  sign?: number;
  onChange: (v: number) => void;
}) {
  const dragging = useRef(false);
  const onPointerDown = (e: React.PointerEvent) => {
    e.preventDefault();
    dragging.current = true;
    const start = orientation === "vertical" ? e.clientX : e.clientY;
    const startVal = value;
    const move = (ev: PointerEvent) => {
      if (!dragging.current) return;
      const cur = orientation === "vertical" ? ev.clientX : ev.clientY;
      const next = Math.max(min, Math.min(max, startVal + sign * (cur - start)));
      onChange(next);
    };
    const up = () => {
      dragging.current = false;
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
  };
  const onKeyDown = (e: React.KeyboardEvent) => {
    const dec = orientation === "vertical" ? "ArrowLeft" : "ArrowUp";
    const inc = orientation === "vertical" ? "ArrowRight" : "ArrowDown";
    const step = e.shiftKey ? 48 : 16;
    let next = value;
    if (e.key === dec) next = value - sign * step;
    else if (e.key === inc) next = value + sign * step;
    else if (e.key === "Home") next = min;
    else if (e.key === "End") next = max;
    else return;
    e.preventDefault();
    onChange(Math.max(min, Math.min(max, next)));
  };
  return (
    <div
      className={`dock-resizer dock-resizer-${orientation}`}
      role="separator"
      tabIndex={0}
      aria-label={label}
      aria-orientation={orientation}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={Math.round(value)}
      onPointerDown={onPointerDown}
      onKeyDown={onKeyDown}
    />
  );
}

/** Trap Tab focus inside a dialog and close with Escape; restores the opener focus. */
export function useDialogFocus(open: boolean, onClose: () => void, ref: React.RefObject<HTMLElement | null>) {
  const opener = useRef<HTMLElement | null>(null);
  useLayoutEffect(() => {
    if (!open) return;
    opener.current = document.activeElement as HTMLElement | null;
    const node = ref.current;
    const focusFirst = () => {
      if (!node) return;
      const preferred = node.querySelector<HTMLElement>('[data-autofocus]');
      const first = preferred || node.querySelector<HTMLElement>(
        'input, select, textarea, button, [href], [tabindex]:not([tabindex="-1"])',
      );
      (first || node).focus();
    };
    focusFirst();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onClose();
        return;
      }
      if (e.key !== "Tab" || !node) return;
      const focusables = Array.from(
        node.querySelectorAll<HTMLElement>('input:not([disabled]), select:not([disabled]), textarea:not([disabled]), button:not([disabled]), [href], [tabindex]:not([tabindex="-1"])'),
      ).filter((el) => el.offsetParent !== null || el === document.activeElement);
      if (!focusables.length) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onKey, true);
    return () => {
      document.removeEventListener("keydown", onKey, true);
      const prev = opener.current;
      if (prev && document.contains(prev)) window.setTimeout(() => prev.focus(), 0);
    };
  }, [open, onClose, ref]);
}

export function DialogShell({
  title,
  subtitle,
  onClose,
  dialogRef,
  children,
  wide,
  testId,
}: {
  title: string;
  subtitle?: string;
  onClose: () => void;
  dialogRef: React.RefObject<HTMLDivElement | null>;
  children: React.ReactNode;
  wide?: boolean;
  testId?: string;
}) {
  return (
    <div className="shell-backdrop" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div
        className={`shell-dialog${wide ? " wide" : ""}`}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        aria-describedby={subtitle ? `${testId || "dialog"}-sub` : undefined}
        ref={dialogRef}
        tabIndex={-1}
        data-testid={testId}
      >
        <div className="shell-dialog-head">
          <div>
            <h2>{title}</h2>
            {subtitle && <p id={`${testId || "dialog"}-sub`} className="small muted">{subtitle}</p>}
          </div>
          <button type="button" className="btn sm" onClick={onClose}>Close</button>
        </div>
        <div className="shell-dialog-body">{children}</div>
      </div>
    </div>
  );
}
