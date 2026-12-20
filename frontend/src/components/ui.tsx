import React, { useEffect, useRef, useState } from "react";
import { gradientCss, RampName } from "../lib/color";
import { Info } from "./Info";

export function TabHead({ title, sub, info, children }: { title: string; sub: React.ReactNode; info?: string; children?: React.ReactNode }) {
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
    </div>
  );
}

export function Card({ title, hint, info, actions, children, style }: { title?: React.ReactNode; hint?: React.ReactNode; info?: string; actions?: React.ReactNode; children: React.ReactNode; style?: React.CSSProperties }) {
  return (
    <section className="card" style={style}>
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
  label, value, min, max, step = 0.01, onChange, onCommit, format, log, info, compact,
}: {
  label: React.ReactNode; value: number; min: number; max: number; step?: number;
  onChange?: (v: number) => void; onCommit?: (v: number) => void; format?: (v: number) => string; log?: boolean;
  info?: string; compact?: boolean;
}) {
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
          <label>{label}</label>
          {info && <Info term={info} />}
        </span>
        <span className="val">{format ? format(v) : v}</span>
      </div>
      <div className={compact ? "slider compact" : "slider"}>
        <input
          type="range" aria-label={typeof label === "string" ? label : undefined}
          min={toPos(min)} max={toPos(max)} step={log ? 0.01 : step} value={toPos(v)}
          onChange={(e) => {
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
            aria-label={typeof label === "string" ? `${label} value` : undefined}
            onChange={(e) => {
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

export function Field({ label, info, children }: { label: string; info?: string; children: React.ReactNode }) {
  return (
    <div className="field">
      <span className="label-row">
        <label>{label}</label>
        {info && <Info term={info} />}
      </span>
      {children}
    </div>
  );
}

export function Num({ value, onChange, step = 1, min, max, label, width }: { value: number; onChange: (v: number) => void; step?: number; min?: number; max?: number; label?: string; width?: number }) {
  return (
    <input
      className="input num" type="number" value={value} step={step} min={min} max={max} aria-label={label}
      style={width ? { width } : undefined}
      onChange={(e) => onChange(parseFloat(e.target.value))}
    />
  );
}

export function Empty({ children }: { children: React.ReactNode }) {
  return <div className="empty">{children}</div>;
}

export function Loading({ on, label }: { on: boolean; label?: string }) {
  if (!on) return null;
  return (
    <span className="row faint">
      <span className="spinner" /> {label ?? "computing on the Mac Mini…"}
    </span>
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
