import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useWidth, Tooltip } from "./Heatmap";
import { css, fmt, heatStyle, pct, vis } from "../lib/color";
import { AnimatedNumber, useFlipList, useReducedMotion } from "../lib/motion";

type Series = { name: string; values: (number | null)[]; color?: string; dashed?: boolean };

function AnimatedLinePath({
  d,
  color,
  dashed,
  animateFirst,
}: {
  d: string;
  color: string;
  dashed?: boolean;
  animateFirst: boolean;
}) {
  const pathRef = useRef<SVGPathElement>(null);
  const hasAnimated = useRef(false);
  const reduced = useReducedMotion();

  useLayoutEffect(() => {
    const el = pathRef.current;
    if (!el || hasAnimated.current || !d || dashed || !animateFirst || reduced) {
      if (d) hasAnimated.current = true;
      return;
    }
    let len = 0;
    try {
      len = el.getTotalLength();
    } catch {
      len = 0;
    }
    hasAnimated.current = true;
    if (!len || len < 2) return;
    el.style.strokeDasharray = `${len}`;
    el.style.setProperty("--len", `${len}`);
    el.classList.add("line-draw-in");
    const timer = window.setTimeout(() => {
      el.classList.remove("line-draw-in");
      el.style.strokeDasharray = "";
      el.style.removeProperty("--len");
    }, 540);
    return () => {
      window.clearTimeout(timer);
      el.classList.remove("line-draw-in");
      el.style.strokeDasharray = "";
      el.style.removeProperty("--len");
    };
  }, [d, dashed, animateFirst, reduced]);

  return (
    <path
      ref={pathRef}
      d={d}
      fill="none"
      stroke={color}
      strokeWidth={1.8}
      strokeDasharray={dashed ? "4 3" : undefined}
    />
  );
}

export function LineChart({
  series, height = 180, xLabels, yLabel, log, onClickX, selX, yFormat, markers,
}: {
  series: Series[]; height?: number; xLabels?: string[]; yLabel?: string; log?: boolean;
  onClickX?: (i: number) => void; selX?: number | null; yFormat?: (v: number) => string; markers?: boolean;
}) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);
  const mountedRef = useRef(true);
  useEffect(() => {
    const t = window.setTimeout(() => {
      mountedRef.current = false;
    }, 600);
    return () => window.clearTimeout(t);
  }, []);

  const n = Math.max(...series.map((s) => s.values.length), 1);
  const all = series.flatMap((s) => s.values.filter((v): v is number => v !== null && isFinite(v)));
  const tr = (v: number) => (log ? Math.log10(Math.max(v, 1e-9)) : v);
  let lo = Math.min(...all.map(tr)), hi = Math.max(...all.map(tr));
  if (!isFinite(lo)) { lo = 0; hi = 1; }
  if (lo === hi) { lo -= 1; hi += 1; }
  const padL = 54, padR = 10, padT = 10, padB = 22;
  const W = Math.max(100, w), H = height;
  const x = (i: number) => padL + (n === 1 ? 0 : (i / (n - 1)) * (W - padL - padR));
  const y = (v: number) => padT + (1 - (tr(v) - lo) / (hi - lo)) * (H - padT - padB);
  const colors = ["var(--accent)", "#d97706", "#16a34a", "#9333ea", "#dc2626", "#0891b2"];
  const ticks = [0, 0.5, 1].map((t) => lo + t * (hi - lo));
  const yf = yFormat ?? ((v: number) => fmt(v, 2));
  return (
    <div ref={ref} style={{ position: "relative" }}>
      <svg width={W} height={H} style={{ display: "block" }}
        onMouseMove={(e) => {
          const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
          const i = Math.round(((e.clientX - r.left - padL) / (W - padL - padR)) * (n - 1));
          setHover(i >= 0 && i < n ? i : null);
        }}
        onMouseLeave={() => setHover(null)}
        onClick={() => hover !== null && onClickX?.(hover)}
        role="img" aria-label={yLabel || "chart"}
      >
        {ticks.map((t, i) => (
          <g key={i}>
            <line x1={padL} x2={W - padR} y1={y(log ? 10 ** t : t)} y2={y(log ? 10 ** t : t)} stroke="var(--border)" />
            <text x={padL - 6} y={y(log ? 10 ** t : t)} textAnchor="end" dominantBaseline="middle" fontSize="10.5" fill="var(--text-3)">
              {yf(log ? 10 ** t : t)}
            </text>
          </g>
        ))}
        {selX !== null && selX !== undefined && <line x1={x(selX)} x2={x(selX)} y1={padT} y2={H - padB} stroke="var(--accent)" strokeOpacity={0.4} strokeWidth={6} />}
        {series.map((s, si) => {
          let d = "";
          s.values.forEach((v, i) => {
            if (v === null || !isFinite(v)) return;
            d += `${d ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
          });
          const color = s.color ?? colors[si % colors.length];
          return (
            <g key={s.name}>
              <AnimatedLinePath d={d} color={color} dashed={s.dashed} animateFirst={mountedRef.current} />
              {markers && s.values.map((v, i) => v !== null && isFinite(v) && <circle key={i} cx={x(i)} cy={y(v)} r={2.2} fill={color} />)}
            </g>
          );
        })}
        {xLabels && n <= 40 && xLabels.map((l, i) => (
          <text key={i} x={x(i)} y={H - 6} textAnchor="middle" fontSize="10" fill="var(--text-3)">{l}</text>
        ))}
        {xLabels && n > 40 && [0, Math.floor(n / 2), n - 1].map((i) => (
          <text key={i} x={x(i)} y={H - 6} textAnchor="middle" fontSize="10" fill="var(--text-3)">{xLabels[i]}</text>
        ))}
        {hover !== null && <line x1={x(hover)} x2={x(hover)} y1={padT} y2={H - padB} stroke="var(--text-3)" strokeDasharray="2 2" />}
      </svg>
      {series.length > 1 && (
        <div className="row small" style={{ gap: 14 }}>
          {series.map((s, si) => (
            <span key={s.name} className="row" style={{ gap: 5 }}>
              <span style={{ width: 12, height: 3, background: s.color ?? colors[si % colors.length], display: "inline-block" }} />
              <span className="muted">{s.name}</span>
            </span>
          ))}
        </div>
      )}
      {hover !== null && (
        <div className="faint num" style={{ position: "absolute", top: 0, right: 8 }}>
          {xLabels?.[hover] ?? hover}: {series.map((s) => `${s.name} ${s.values[hover] === null || s.values[hover] === undefined ? "–" : yf(s.values[hover] as number)}`).join(" · ")}
        </div>
      )}
    </div>
  );
}

export function ProbBars({
  rows, chosen, max, onPick, valueFmt,
}: {
  rows: { id: number; text: string; p: number }[]; chosen?: number; max?: number; onPick?: (id: number) => void; valueFmt?: (v: number) => string;
}) {
  const m = max ?? Math.max(...rows.map((r) => Math.abs(r.p)), 1e-9);
  const orderKey = rows.map((r) => r.id).join(",");
  const listRef = useFlipList(orderKey, 220);
  const formatVal = valueFmt ?? ((v: number) => pct(v));
  return (
    <div ref={listRef} className="col" style={{ gap: 3 }}>
      {rows.map((r) => {
        const ratio = Math.max(0, Math.min(1, Math.abs(r.p) / m));
        return (
          <div key={r.id} data-flip-key={String(r.id)} className={`probrow ${r.id === chosen ? "chosen" : ""}`} title={`#${r.id}`}>
            <span className="lbl">{onPick ? <button className="btn ghost sm" style={{ padding: "0 4px", fontFamily: "var(--mono)" }} onClick={() => onPick(r.id)}>{vis(r.text)}</button> : vis(r.text)}</span>
            <span className="track">
              <span
                className="fill"
                style={{
                  display: "block",
                  transform: `scaleX(${ratio})`,
                  background: r.p < 0 ? "#d97706" : undefined,
                }}
              />
            </span>
            <span className="v">
              <AnimatedNumber value={r.p} format={formatVal} />
            </span>
          </div>
        );
      })}
    </div>
  );
}

/** A vector drawn as a strip of coloured cells (diverging). */
export function VecStrip({ values, height = 22, label }: { values: number[]; height?: number; label?: string }) {
  const a = Math.max(...values.map(Math.abs), 1e-9);
  return (
    <div className="col" style={{ gap: 2 }}>
      {label && <span className="faint">{label}</span>}
      <div className="vecbar" style={{ height }} title={`${values.length} numbers, max |x| = ${fmt(a)}`}>
        {values.map((v, i) => <span key={i} style={{ height: "100%", background: css("div", 0.5 + v / a / 2) }} />)}
      </div>
    </div>
  );
}

/** Vertical bars for a vector (e.g. 64 numbers of a key). */
export function Bars({ values, compare, height = 90, labels }: { values: number[]; compare?: number[]; height?: number; labels?: boolean }) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const [tip, setTip] = useState<{ x: number; y: number; text: string } | null>(null);
  const all = [...values, ...(compare ?? [])];
  const a = Math.max(...all.map(Math.abs), 1e-9);
  const n = values.length;
  const bw = Math.max(1, w / n);
  const mid = height / 2;
  return (
    <div ref={ref}>
      <svg width={w} height={height} style={{ display: "block" }} onMouseLeave={() => setTip(null)}>
        <line x1={0} x2={w} y1={mid} y2={mid} stroke="var(--border)" />
        {values.map((v, i) => {
          const h = (v / a) * (mid - 2);
          return (
            <rect key={i} x={i * bw + 0.5} width={Math.max(0.5, bw - 1)} y={h > 0 ? mid - h : mid} height={Math.abs(h)} fill="var(--accent)"
              onMouseMove={(e) => setTip({ x: e.clientX, y: e.clientY, text: `[${i}] ${fmt(v)}${compare ? `  fresh ${fmt(compare[i])}` : ""}` })} />
          );
        })}
        {compare && compare.map((v, i) => {
          const yv = mid - (v / a) * (mid - 2);
          return <line key={i} x1={i * bw} x2={(i + 1) * bw} y1={yv} y2={yv} stroke="#d97706" strokeWidth={1.5} />;
        })}
      </svg>
      <Tooltip tip={tip} />
      {labels && <div className="row faint"><span>0</span><span className="spacer" /><span>{n - 1}</span></div>}
    </div>
  );
}

export function Histogram({ counts, lo, hi, height = 90 }: { counts: number[]; lo: number; hi: number; height?: number }) {
  const [ref, w] = useWidth<HTMLDivElement>();
  const m = Math.max(...counts, 1);
  const bw = w / counts.length;
  const zero = hi > lo ? ((0 - lo) / (hi - lo)) * w : -10;
  return (
    <div ref={ref}>
      <svg width={w} height={height} style={{ display: "block" }}>
        {counts.map((c, i) => {
          const h = (Math.sqrt(c) / Math.sqrt(m)) * (height - 14);
          return <rect key={i} x={i * bw} y={height - 14 - h} width={Math.max(1, bw - 1)} height={h} fill="var(--accent)" opacity={0.8} />;
        })}
        {zero >= 0 && zero <= w && <line x1={zero} x2={zero} y1={0} y2={height - 14} stroke="var(--text-3)" strokeDasharray="2 2" />}
        <text x={0} y={height - 2} fontSize="10" fill="var(--text-3)">{fmt(lo)}</text>
        <text x={w} y={height - 2} fontSize="10" fill="var(--text-3)" textAnchor="end">{fmt(hi)}</text>
      </svg>
    </div>
  );
}

export function TokenHeat({ tokens, values, symmetric, onClick, sel, fmtV }: { tokens: string[]; values: (number | null)[]; symmetric?: boolean; onClick?: (i: number) => void; sel?: number | null; fmtV?: (v: number) => string }) {
  const finite = values.filter((v): v is number => v !== null && isFinite(v));
  const a = Math.max(...finite.map(Math.abs), 1e-9);
  const mn = Math.min(...finite, 0), mx = Math.max(...finite, 1e-9);
  return (
    <div className="tokens">
      {tokens.map((t, i) => {
        const v = values[i];
        const st = v === null || v === undefined || !isFinite(v) ? {} : symmetric ? heatStyle("div", 0.5 + v / a / 2) : heatStyle("seq", (v - mn) / (mx - mn || 1));
        const nl = t.includes("\n");
        return (
          <React.Fragment key={i}>
            <span className={`tk ${sel === i ? "sel" : ""}`} style={st} title={`${i}: ${v === null || v === undefined ? "–" : fmtV ? fmtV(v) : fmt(v)}`} onClick={() => onClick?.(i)}>
              {vis(t)}
            </span>
            {nl && <span className="nl" />}
          </React.Fragment>
        );
      })}
    </div>
  );
}
