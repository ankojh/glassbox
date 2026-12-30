import React, { useEffect, useId, useRef, useState } from "react";
import { gradientCss, RampName } from "../lib/color";
import { Info } from "./Info";
import { wireField } from "./wireField";

export function TabHead({
  title,
  sub,
  analogy,
  info,
  children,
}: {
  title: string;
  sub: React.ReactNode;
  analogy?: React.ReactNode;
  info?: string;
  children?: React.ReactNode;
}) {
  return (
    <div className="tab-head">
      <div className="row">
        <h1 className="title-with-info">
          {title}
          {info && <Info term={info} />}
        </h1>
        <span className="spacer" />
        {children}
      </div>
      <p className="sub">{sub}</p>
      {analogy && <p className="tab-analogy">Analogy: <i>{analogy}</i></p>}
    </div>
  );
}

export function Card({
  title,
  hint,
  info,
  actions,
  children,
  style,
  interactive,
}: {
  title?: React.ReactNode;
  hint?: React.ReactNode;
  info?: string;
  actions?: React.ReactNode;
  children: React.ReactNode;
  style?: React.CSSProperties;
  interactive?: boolean;
}) {
  return (
    <section className={`card${interactive ? " interactive" : ""}`} style={style}>
      {(title || actions) && (
        <div className="card-head">
          <h3>
            {title}
            {info && <Info term={info} />}
            {hint && <span className="hint">{hint}</span>}
          </h3>
          {actions && <div className="row">{actions}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

/** A collapsible concept explanation. */
export function Explain({ title, children, open }: { title: string; children: React.ReactNode; open?: boolean }) {
  return (
    <details className="explain" open={open}>
      <summary>{title}</summary>
      <div className="body-text">{children}</div>
    </details>
  );
}

export function Slider({
  label, value, min, max, step = 0.01, onChange, onCommit, format, log, info, compact, disabled = false,
}: {
  label: React.ReactNode; value: number; min: number; max: number; step?: number;
  onChange?: (v: number) => void; onCommit?: (v: number) => void; format?: (v: number) => string; log?: boolean;
  info?: string; compact?: boolean; disabled?: boolean;
}) {
  const id = useId();
  const [v, setV] = useState(value);
  const latest = useRef(value);
  useEffect(() => {
    setV(value);
    latest.current = value;
  }, [value]);
  const toPos = (x: number) => (log ? Math.log10(Math.max(x, min)) : x);
  const fromPos = (p: number) => (log ? Math.pow(10, p) : p);
  const commit = (x: number) => onCommit?.(x);
  return (
    <div className="field">
      <div className="slider-head">
        <span className="label-row">
          <label id={`${id}-label`} htmlFor={id}>{label}</label>
          {info && <Info term={info} />}
        </span>
        <span className="val">{format ? format(v) : v}</span>
      </div>
      <div className={compact ? "slider compact" : "slider"}>
        <input
          type="range" id={id} aria-label={typeof label === "string" ? label : undefined}
          disabled={disabled}
          min={toPos(min)} max={toPos(max)} step={log ? 0.01 : step} value={toPos(v)}
          onChange={(e) => {
            if (disabled) return;
            const x = fromPos(parseFloat(e.target.value));
            const r = log ? parseFloat(x.toPrecision(3)) : x;
            latest.current = r;
            setV(r);
            onChange?.(r);
          }}
          onMouseUp={() => commit(latest.current)}
          onTouchEnd={() => commit(latest.current)}
          onKeyUp={() => commit(latest.current)}
        />
        {!compact && (
          <input
            className="input num" type="number" step={step} value={v}
            disabled={disabled}
            aria-label={typeof label === "string" ? `${label} value` : undefined} aria-labelledby={typeof label === "string" ? undefined : `${id}-label`}
            onChange={(e) => {
              if (disabled) return;
              const x = parseFloat(e.target.value);
              latest.current = x;
              setV(x);
            }}
            onBlur={() => commit(latest.current)}
            onKeyDown={(e) => e.key === "Enter" && commit(latest.current)}
          />
        )}
      </div>
    </div>
  );
}

export function Seg<T extends string | number>({ value, options, onChange, label, info }: { value: T; options: { v: T; l: React.ReactNode }[]; onChange: (v: T) => void; label?: string; info?: string }) {
  const seg = (
    <div className="seg" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={String(o.v)} type="button" className={o.v === value ? "on" : ""} onClick={() => onChange(o.v)}>
          {o.l}
        </button>
      ))}
    </div>
  );
  if (!info) return seg;
  return (
    <span className="seg-wrap">
      {seg}
      <Info term={info} />
    </span>
  );
}

export function Check({ label, checked, onChange, info }: { label: React.ReactNode; checked: boolean; onChange: (v: boolean) => void; info?: string }) {
  return (
    <span className="check-wrap">
      <label className="check">
        <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
        {label}
      </label>
      {info && <Info term={info} />}
    </span>
  );
}

/** Accessible toggle switch (thumb slides over 150ms). Used for enabling/disabling edits. */
export function Switch({
  checked,
  onChange,
  label,
  disabled,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label?: string;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label ?? (checked ? "Disable" : "Enable")}
      disabled={disabled}
      className={`switch${checked ? " on" : ""}`}
      onClick={() => !disabled && onChange(!checked)}
    />
  );
}

/** A caption over a control. Clicking the caption focuses the control; the (i) beside it stays a button of its own. */
export function Field({ label, info, hint, children }: { label: string; info?: string; hint?: React.ReactNode; children: React.ReactNode }) {
  const id = useId();
  const field = wireField(children, id, hint ? `${id}-hint` : undefined);
  const group = field.controls > 1 || !field.controlId;
  return (
    <div className="field" role={group ? "group" : undefined} aria-labelledby={group ? `${id}-label` : undefined}>
      <span className="label-row">
        {field.controlId ? <label id={`${id}-label`} htmlFor={field.controlId}>{label}</label> : <span id={`${id}-label`} className="label">{label}</span>}
        {info && <Info term={info} />}
      </span>
      {field.children}
      {hint && <span id={`${id}-hint`} className="faint small">{hint}</span>}
    </div>
  );
}

export function Num({ id, value, onChange, step = 1, min, max, label, width }: { id?: string; value: number; onChange: (v: number) => void; step?: number; min?: number; max?: number; label?: string; width?: number }) {
  return (
    <input
      id={id} className="input num" type="number" value={value} step={step} min={min} max={max} aria-label={label}
      style={width ? { width } : undefined}
      onChange={(e) => onChange(parseFloat(e.target.value))}
    />
  );
}

export function Empty({ children }: { children: React.ReactNode }) {
  return <div className="empty">{children}</div>;
}
/** Shown in place of anything that needs tokens to look at. */
export function NoPrompt() {
  return <Empty>There is no text to look at yet. Write a prompt in the Context panel and press <b>Apply prompt</b>.</Empty>;
}

export type SkeletonKind = "bars" | "heatmap" | "three" | "line" | "inline";

/** Static placeholder shaped like the content being loaded. Never mounted when idle. */
export function Skeleton({ kind = "bars", rows = 4, height }: { kind?: SkeletonKind; rows?: number; height?: number }) {
  if (kind === "inline") {
    return <span className="skel skel-inline" aria-hidden="true" />;
  }
  if (kind === "heatmap") {
    return <div className="skel skel-block" style={{ height: height ?? 220 }} aria-hidden="true" />;
  }
  if (kind === "three") {
    return <div className="skel skel-block" style={{ height: height ?? 360 }} aria-hidden="true" />;
  }
  if (kind === "line") {
    return <div className="skel skel-line" style={{ height: height ?? 16 }} aria-hidden="true" />;
  }
  return (
    <div className="skel-bars" aria-hidden="true">
      {Array.from({ length: rows }, (_, i) => (
        <div key={i} className="skel-bar-row">
          <span className="skel skel-lbl" />
          <span className="skel skel-track" />
          <span className="skel skel-val" />
        </div>
      ))}
    </div>
  );
}

/**
 * Loading placeholder using content-shaped Skeleton blocks.
 * Shows a small caption only if loading lasts longer than 2 seconds (or immediately when inline).
 */
export function Loading({
  on,
  label,
  kind = "inline",
  rows,
}: {
  on: boolean;
  label?: string;
  kind?: SkeletonKind;
  rows?: number;
}) {
  const [showCaption, setShowCaption] = useState(false);

  useEffect(() => {
    if (!on) {
      setShowCaption(false);
      return;
    }
    const timer = window.setTimeout(() => setShowCaption(true), 2000);
    return () => window.clearTimeout(timer);
  }, [on]);

  if (!on) return null;

  if (kind === "inline") {
    return (
      <span className="row faint" role="status" aria-live="polite">
        <Skeleton kind="inline" />
        {showCaption && <span>{label ?? "still working…"}</span>}
      </span>
    );
  }

  return (
    <div className="col" style={{ gap: 6 }} role="status" aria-live="polite">
      <Skeleton kind={kind} rows={rows} />
      {showCaption && <span className="faint">{label ?? "still working…"}</span>}
    </div>
  );
}

export function ErrorBox({ error }: { error: string | null | undefined }) {
  if (!error) return null;
  return <div className="error">{error}</div>;
}

export function Legend({ ramp, lo, hi, label }: { ramp: RampName; lo: string; hi: string; label?: string }) {
  return (
    <div className="legend">
      {label && <span>{label}</span>}
      <span>{lo}</span>
      <span className="bar" style={{ background: gradientCss(ramp) }} />
      <span>{hi}</span>
    </div>
  );
}

export function Stat({ label, value, sub, info }: { label: string; value: React.ReactNode; sub?: React.ReactNode; info?: string }) {
  return (
    <div className="col" style={{ gap: 2 }}>
      <span className="faint label-row">
        {label}
        {info && <Info term={info} />}
      </span>
      <span className="num" style={{ fontSize: 17, fontWeight: 600 }}>{value}</span>
      {sub && <span className="faint">{sub}</span>}
    </div>
  );
}
