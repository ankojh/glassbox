import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { CHART_PAD, likelihoodPercent, pickPointAtX, wholeSeconds, type ScratchPoint } from "./scratch";

const RANDOM_GUESS_LOSS = 5.55;
const HEIGHT = 210;

export function LossChart({
  points,
  selected,
  totalSeconds,
  isTraining,
  onSelect,
  onLeave,
}: {
  points: readonly ScratchPoint[];
  selected: ScratchPoint | null;
  totalSeconds: number;
  isTraining: boolean;
  onSelect: (p: ScratchPoint) => void;
  onLeave: () => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(520);
  const dragging = useRef(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () => {
      if (el.clientWidth > 0) setWidth(el.clientWidth);
    };
    update();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const maxS = Math.max(1, totalSeconds);
  const maxLoss = Math.max(6, ...points.map((p) => (Number.isFinite(p.loss) ? Math.ceil(p.loss) : 6)));
  const L = CHART_PAD.left;
  const R = CHART_PAD.right;
  const T = CHART_PAD.top;
  const B = CHART_PAD.bottom;
  const x = (s: number) => L + (Math.min(maxS, Math.max(0, s)) / maxS) * (width - L - R);
  const y = (loss: number) => T + (1 - Math.min(maxLoss, Math.max(0, loss)) / maxLoss) * (HEIGHT - T - B);

  const line = points
    .map((q, i) => `${i ? "L" : "M"}${x(q.s).toFixed(1)} ${y(q.loss).toFixed(1)}`)
    .join("");
  const tickStep = maxS <= 60 ? 20 : maxS <= 120 ? 40 : Math.ceil(maxS / 3 / 10) * 10;
  const xTicks: number[] = [];
  for (let v = 0; v < maxS; v += tickStep) xTicks.push(v);
  xTicks.push(maxS);

  const yTicks = [0, 2, 4, 6];
  if (maxLoss > 6) yTicks.push(maxLoss);

  const pickEvent = (e: PointerEvent<HTMLDivElement>) => {
    const box = ref.current?.getBoundingClientRect();
    if (!box) return;
    const found = pickPointAtX(points, e.clientX - box.left, width, maxS);
    if (found) onSelect(found);
  };

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const delta = e.key === "ArrowLeft" ? -1 : e.key === "ArrowRight" ? 1 : 0;
    if (!delta || !points.length) return;
    e.preventDefault();
    const idx = selected ? points.findIndex((p) => p.rounds === selected.rounds) : points.length - 1;
    const cur = idx >= 0 ? idx : points.length - 1;
    const next = Math.max(0, Math.min(points.length - 1, cur + delta));
    onSelect(points[next]);
  };

  const active = selected ?? points[points.length - 1] ?? null;
  const labelFlip = active ? x(active.s) > width - R - 42 : false;
  const activeSec = active ? wholeSeconds(active.s) : 0;
  const pct = active ? likelihoodPercent(active.loss) : "—";

  return (
    <section className="ty-chart">
      <div className="ty-h">
        <h2>How wrong its guesses are</h2>
        <span className="muted">Lower is better</span>
      </div>
      <div
        ref={ref}
        className="ty-plot"
        tabIndex={0}
        role="slider"
        aria-label="Moment in the training"
        aria-valuemin={0}
        aria-valuemax={maxS}
        aria-valuenow={activeSec}
        aria-valuetext={active ? `${activeSec} seconds, error ${active.loss.toFixed(2)}` : "Waiting for first measurement"}
        onPointerDown={(e) => {
          dragging.current = true;
          e.currentTarget.setPointerCapture?.(e.pointerId);
          pickEvent(e);
        }}
        onPointerMove={(e) => {
          if (dragging.current || e.buttons > 0 || !isTraining) {
            if (dragging.current || e.buttons > 0) pickEvent(e);
          }
        }}
        onPointerUp={() => {
          dragging.current = false;
          if (isTraining) onLeave();
        }}
        onPointerCancel={() => {
          dragging.current = false;
          if (isTraining) onLeave();
        }}
        onPointerLeave={() => {
          if (!dragging.current && isTraining) onLeave();
        }}
        onKeyDown={onKeyDown}
      >
        <svg viewBox={`0 0 ${width} ${HEIGHT}`} aria-hidden="true">
          {yTicks.map((v) => (
            <g key={v}>
              <line x1={L} x2={width - R} y1={y(v)} y2={y(v)} stroke="var(--border)" />
              <text x={L - 8} y={y(v) + 4} textAnchor="end">{v}</text>
            </g>
          ))}
          <line x1={L} x2={width - R} y1={y(RANDOM_GUESS_LOSS)} y2={y(RANDOM_GUESS_LOSS)} stroke="var(--text-3)" strokeDasharray="4 4" />
          <text x={width - R} y={y(RANDOM_GUESS_LOSS) + 16} textAnchor="end">guessing at random</text>
          {xTicks.map((v) => (
            <text key={v} x={x(v)} y={HEIGHT - 6} textAnchor="middle">{v} s</text>
          ))}
          {line && <path d={line} fill="none" stroke="var(--accent)" strokeWidth={2} strokeLinejoin="round" />}
          {active && (
            <g>
              <line x1={x(active.s)} x2={x(active.s)} y1={y(active.loss)} y2={y(0)} stroke="var(--accent)" strokeOpacity={0.35} />
              <circle cx={x(active.s)} cy={y(active.loss)} r={5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
              <text
                x={labelFlip ? x(active.s) - 9 : x(active.s) + 9}
                y={Math.max(T - 6, y(active.loss) - 8)}
                textAnchor={labelFlip ? "end" : "start"}
                style={{ fontWeight: 600, fill: "var(--text)" }}
              >
                {active.loss.toFixed(2)}
              </text>
            </g>
          )}
        </svg>
      </div>
      <p className="ty-say">
        On text it has not seen, it typically gives the right next letter a <b>{pct}</b> chance.
      </p>
    </section>
  );
}
