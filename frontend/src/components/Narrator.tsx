import React from "react";

export function Narrator({
  stepLabel,
  caption,
  progress,
  sticky = false,
  action,
}: {
  stepLabel: string;
  caption: React.ReactNode;
  progress: number;
  sticky?: boolean;
  action?: React.ReactNode;
}) {
  const clamped = Math.max(0, Math.min(1, progress));
  return (
    <div className={`narrator${sticky ? " sticky" : ""}`} aria-live="polite">
      <div className="narrator-row">
        <p className="narrator-cap">
          <b className="narrator-step">{stepLabel}</b>
          <span className="narrator-text">{caption}</span>
        </p>
        {action}
      </div>
      <div className="narrator-progress" aria-hidden="true">
        <span style={{ transform: `scaleX(${clamped})` }} />
      </div>
    </div>
  );
}
