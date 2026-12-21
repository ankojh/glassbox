import React, { useEffect, useMemo, useState } from "react";
import {
  useLab,
  type ChartHistoryTraceGroupBy,
  type ChartHistoryTraceMetric,
  type ChartHistoryTraceSettings,
} from "../store";
import * as ctl from "./controller";
import type {
  ControlHistoryEvent,
  SliceCell,
  SliceChartData,
  SliceChartPoint,
  SliceChartScaleInfo,
} from "../control";

const METRICS: { id: ChartHistoryTraceMetric; label: string }[] = [
  { id: "mean", label: "mean" },
  { id: "min", label: "min" },
  { id: "max", label: "max" },
  { id: "absmax", label: "absmax" },
  { id: "numel", label: "numel" },
  { id: "finite", label: "finite count" },
];

const TP_W = 820;
const TP_H = 270;
const TM = { left: 66, right: 16, top: 16, bottom: 42 };
const TPW = TP_W - TM.left - TM.right;
const TPH = TP_H - TM.top - TM.bottom;

function fmtNum(v: number | null | undefined, digits = 5): string {
  if (v == null || !Number.isFinite(v)) return "—";
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return v.toExponential(Math.max(1, digits - 1));
  return String(Number(v.toPrecision(digits)));
}

function fmtAxis(v: number): string {
  if (!Number.isFinite(v)) return "—";
  if (v === 0) return "0";
  const av = Math.abs(v);
  if (av >= 1e6 || av < 1e-4) return v.toExponential(2);
  return Number(v.toPrecision(4)).toString();
}

function fmtTick(v: number): string {
  if (!Number.isFinite(v)) return "—";
  if (Number.isInteger(v)) return String(v);
  return Number(v.toPrecision(4)).toString();
}

function fmtCell(v: number | string, precision: number, scientific: boolean): string {
  if (typeof v === "string") {
    if (v === "-inf") return "-∞";
    if (v === "inf") return "∞";
    return v;
  }
  if (!Number.isFinite(v)) return String(v);
  const p = Math.max(1, Math.min(12, Math.round(precision || 6)));
  if (scientific) return v.toExponential(Math.max(0, p - 1));
  if (Object.is(v, -0)) return "-0";
  return v.toPrecision(p);
}

function linearScale(): SliceChartScaleInfo {
  return {
    requested: "linear",
    effective: "linear",
    valid: true,
    fallback: false,
    fallback_reason: null,
    available: { linear: true, log: true, symlog: true },
    constant: false,
    symlog_c: 1,
    nonpositive_count: 0,
    clipped_inputs: 0,
    domain: { min: null, max: null },
  };
}

function scaleTransform(v: number, scale: SliceChartScaleInfo): number {
  if (!Number.isFinite(v)) return NaN;
  if (scale.effective === "log") return v > 0 ? Math.log(v) : NaN;
  if (scale.effective === "symlog") {
    const c = scale.symlog_c || 1;
    return v === 0 ? 0 : Math.sign(v) * Math.log1p(Math.abs(v) / c);
  }
  return v;
}

function axisTicks(lo: number, hi: number, n = 5): number[] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
  if (lo === hi) return [lo];
  const out: number[] = [];
  for (let i = 0; i < n; i++) out.push(lo + ((hi - lo) * i) / (n - 1));
  return out;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function pointCell(p: SliceChartPoint): SliceCell {
  return {
    flat_index: p.flat_index,
    coord: p.coord,
    value: p.value,
    exact: p.exact,
    masked: p.masked,
    nonfinite: p.nonfinite,
  };
}

function samePointCell(selected: SliceCell | null, p: SliceChartPoint): boolean {
  return !!selected && selected.flat_index === p.flat_index && selected.exact === p.exact && selected.coord.join(",") === p.coord.join(",");
}

type PlotPoint = {
  key: string;
  x: number;
  y: number;
  label: string;
  title: string;
  gapAfter?: boolean;
};

type PlotGap = {
  x: number;
  label: string;
  title: string;
};

function TraceLinePlot({
  points,
  gaps,
  scale,
  rawDomain,
  xLabel,
  yLabel,
  selectedKey,
  onSelect,
  dataAttr,
  ariaLabel,
  xBounds,
}: {
  points: PlotPoint[];
  gaps: PlotGap[];
  scale: SliceChartScaleInfo;
  rawDomain: { min: number | null; max: number | null };
  xLabel: string;
  yLabel: string;
  selectedKey: string | null;
  onSelect: (key: string) => void;
  dataAttr?: string;
  ariaLabel: string;
  xBounds?: { min: number; max: number };
}) {
  const [activeIndex, setActiveIndex] = useState(0);
  const pointKey = points.map((p) => p.key).join("|");
  useEffect(() => {
    setActiveIndex(0);
  }, [pointKey]);

  const allXs = [...points.map((p) => p.x), ...gaps.map((g) => g.x)];
  const xMin = xBounds ? xBounds.min : (allXs.length ? Math.min(...allXs) : 0);
  const xMax = xBounds ? xBounds.max : (allXs.length ? Math.max(...allXs) : 1);
  const xPad = xMin === xMax ? 1 : 0;
  const xLo = xMin - xPad;
  const xHi = xMax + xPad;

  let rMin = rawDomain.min;
  let rMax = rawDomain.max;
  if (rMin == null || rMax == null) {
    const vals = points.map((p) => p.y).filter(Number.isFinite);
    rMin = vals.length ? Math.min(...vals) : 0;
    rMax = vals.length ? Math.max(...vals) : 1;
  }
  let pMin = scaleTransform(rMin, scale);
  let pMax = scaleTransform(rMax, scale);
  if (!Number.isFinite(pMin) || !Number.isFinite(pMax)) {
    pMin = 0;
    pMax = 1;
  }
  if (pMin === pMax) {
    pMin -= 1;
    pMax += 1;
  }
  if (pMin > pMax) [pMin, pMax] = [pMax, pMin];
  const plotLeft = TM.left;
  const plotRight = TM.left + TPW;
  const plotTop = TM.top;
  const plotBottom = TM.top + TPH;
  const xOf = (x: number) => plotLeft + ((x - xLo) / Math.max(1e-300, xHi - xLo)) * TPW;
  const yOf = (v: number) => {
    const p = scaleTransform(v, scale);
    return plotTop + TPH - ((p - pMin) / Math.max(1e-300, pMax - pMin)) * TPH;
  };
  const zeroIn = scale.effective !== "log" && rMin <= 0 && rMax >= 0;
  const yTicks = axisTicks(scale.effective === "log" && rMin > 0 ? Math.log(rMin) : rMin, scale.effective === "log" && rMax > 0 ? Math.log(rMax) : rMax, 5)
    .map((v) => (scale.effective === "log" ? Math.exp(v) : v));
  const xTicks = axisTicks(xLo, xHi, 5).map((v) => (xMax - xMin <= 12 ? Math.round(v) : v)).filter((v, i, a) => a.indexOf(v) === i);

  const segments: PlotPoint[][] = [];
  let seg: PlotPoint[] = [];
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    if (seg.length) {
      const prev = seg[seg.length - 1];
      const gapBetween = gaps.some((g) => g.x > Math.min(prev.x, p.x) && g.x < Math.max(prev.x, p.x));
      if (p.x !== prev.x && (gapBetween || p.gapAfter || prev.gapAfter)) {
        segments.push(seg);
        seg = [];
      }
    }
    seg.push(p);
    if (p.gapAfter) {
      segments.push(seg);
      seg = [];
    }
  }
  if (seg.length) segments.push(seg);

  const onKey = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (!points.length) return;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      e.preventDefault();
      e.stopPropagation();
      setActiveIndex((i) => (i + 1) % points.length);
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      e.preventDefault();
      e.stopPropagation();
      setActiveIndex((i) => (i - 1 + points.length) % points.length);
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      e.stopPropagation();
      const p = points[clamp(activeIndex, 0, points.length - 1)];
      if (p) onSelect(p.key);
    }
  };

  if (!points.length && !gaps.length) {
    return (
      <div className="dbg-chart-empty-plot" data-trace-plot>
        <div className="faint">No finite trace points and no gaps were recorded for this trace.</div>
      </div>
    );
  }

  return (
    <div className="dbg-chart-plot-wrap dbg-trace-plot" tabIndex={0} role="application" aria-label={ariaLabel} onKeyDown={onKey} data-trace-plot data-trace-source={dataAttr}>
      <svg className="dbg-chart-svg dbg-trace-svg" viewBox={`0 0 ${TP_W} ${TP_H}`} role="img" aria-label={ariaLabel}>
        <rect className="dbg-chart-plot-frame" x={plotLeft} y={plotTop} width={TPW} height={TPH} />
        {yTicks.map((v, i) => {
          const y = scaleTransform(v, scale);
          if (!Number.isFinite(y)) return null;
          const py = plotTop + TPH - ((y - pMin) / Math.max(1e-300, pMax - pMin)) * TPH;
          return (
            <g key={`y-${i}`}>
              <line className="dbg-chart-grid" x1={plotLeft} x2={plotRight} y1={clamp(py, plotTop, plotBottom)} y2={clamp(py, plotTop, plotBottom)} />
              <text className="dbg-chart-tick" x={plotLeft - 7} y={clamp(py, plotTop, plotBottom) + 3} textAnchor="end">{fmtAxis(v)}</text>
            </g>
          );
        })}
        {xTicks.map((v, i) => {
          const x = clamp(xOf(v), plotLeft, plotRight);
          return (
            <g key={`x-${i}`}>
              <line className="dbg-chart-grid" x1={x} x2={x} y1={plotTop} y2={plotBottom} />
              <text className="dbg-chart-tick" x={x} y={plotBottom + 16} textAnchor="middle">{fmtTick(v)}</text>
            </g>
          );
        })}
        {zeroIn && <line className="dbg-chart-baseline" x1={plotLeft} x2={plotRight} y1={yOf(0)} y2={yOf(0)} />}
        {gaps.map((g, i) => {
          const x = clamp(xOf(g.x), plotLeft, plotRight);
          return (
            <g key={`gap-${i}`}>
              <line className="dbg-trace-gap-line" x1={x} x2={x} y1={plotTop} y2={plotBottom} />
              <text className="dbg-trace-gap-label" x={x} y={plotTop + 10} textAnchor="middle">gap</text>
              <title>{g.title}</title>
            </g>
          );
        })}
        {segments.map((s, si) =>
          s.length > 1 ? (
            <polyline
              key={`seg-${si}`}
              className="dbg-chart-line dbg-trace-line"
              fill="none"
              points={s.map((p) => `${xOf(p.x)},${clamp(yOf(p.y), plotTop - 2, plotBottom + 2)}`).join(" ")}
            />
          ) : null,
        )}
        {points.map((p, i) => {
          const y = yOf(p.y);
          if (!Number.isFinite(y)) return null;
          const isSel = selectedKey === p.key;
          const isActive = i === activeIndex;
          return (
            <circle
              key={p.key}
              className={`dbg-chart-point dbg-trace-point ${isSel ? "selected" : ""} ${isActive ? "active" : ""}`}
              cx={clamp(xOf(p.x), plotLeft, plotRight)}
              cy={clamp(y, plotTop, plotBottom)}
              r={isSel ? 6 : 4}
              role="button"
              aria-label={p.label}
              onClick={() => {
                setActiveIndex(i);
                onSelect(p.key);
              }}
            >
              <title>{p.title}</title>
            </circle>
          );
        })}
        <line className="dbg-chart-axis" x1={plotLeft} y1={plotBottom} x2={plotRight} y2={plotBottom} />
        <line className="dbg-chart-axis" x1={plotLeft} y1={plotTop} x2={plotLeft} y2={plotBottom} />
        <text className="dbg-chart-axis-label" x={plotLeft + TPW / 2} y={TP_H - 5} textAnchor="middle">{xLabel}</text>
        <text className="dbg-chart-axis-label" x={14} y={plotTop + TPH / 2} textAnchor="middle" transform={`rotate(-90 14 ${plotTop + TPH / 2})`}>{yLabel}</text>
      </svg>
    </div>
  );
}

function AxisTraceSection() {
  const debug = useLab((s) => s.debug);
  const slice = debug.slice;
  const trace = slice.chart.trace;
  const data = trace.data;
  const view = slice.view;
  const axes = view?.axes ?? [];
  const shape = view?.shape ?? [];
  const selectedCell = slice.selectedCell;
  const precision = slice.precision;
  const scientific = slice.scientific;
  const tr = data?.trace ?? null;
  const points = data?.points ?? [];
  const gaps = data?.gaps ?? [];
  const scope = slice.scope;

  const fixedForAxis = (axis: string): Record<string, string> => {
    const out: Record<string, string> = {};
    axes.forEach((ax, i) => {
      if (ax === axis) return;
      const cur = trace.fixed[ax];
      if (cur !== undefined) out[ax] = cur;
      else out[ax] = selectedCell && selectedCell.coord.length === axes.length ? String(selectedCell.coord[i] ?? 0) : "0";
    });
    return out;
  };
  const currentFixed = fixedForAxis(trace.axis);

  const plotPoints: PlotPoint[] = useMemo(() => {
    return points.map((p) => {
      const ti = p.trace_index ?? 0;
      const uid = p.trace_token_uid;
      const tokenText = uid != null ? ` · token uid ${uid}` : "";
      return {
        key: `${p.flat_index}:${p.exact}:${ti}`,
        x: ti,
        y: typeof p.value === "number" ? p.value : 0,
        label: `${tr?.axis ?? "axis"}=${ti}${uid != null ? ` token ${uid}` : ""} value ${p.exact}`,
        title: `${tr?.axis ?? "axis"}=${ti}${tokenText}\ncoord [${p.coord.join(", ")}] · flat ${p.flat_index}\nexact ${p.exact}\nvalue ${fmtCell(p.value, precision, scientific)}`,
      };
    });
  }, [points, tr?.axis, precision, scientific]);

  const plotGaps: PlotGap[] = useMemo(() => {
    return gaps.map((g) => ({
      x: g.trace_index ?? 0,
      label: `${tr?.axis ?? "axis"}=${g.trace_index ?? "?"}`,
      title: `${tr?.axis ?? "axis"}=${g.trace_index ?? "?"}${g.trace_token_uid != null ? ` · token uid ${g.trace_token_uid}` : ""}\ncoord [${g.coord.join(", ")}] · gap ${g.reason}${g.masked ? " (masked)" : ""}`,
    }));
  }, [gaps, tr?.axis]);

  const selectedKey = useMemo(() => {
    const p = points.find((c) => samePointCell(selectedCell, c));
    if (!p) return null;
    return `${p.flat_index}:${p.exact}:${p.trace_index ?? 0}`;
  }, [points, selectedCell]);

  if (!view) return <div className="faint dbg-trace-empty">Apply a tensor slice selection to trace an axis.</div>;

  return (
    <div className="dbg-trace-section" data-trace-axis>
      <div className="row dbg-chart-controls">
        <label className="dbg-inline-label">
          <span className="faint">trace axis</span>
          <select
            className="input dbg-select"
            aria-label="Named trace axis"
            value={trace.axis}
            onChange={(e) => ctl.updateTraceAxisConfig({ axis: e.target.value })}
          >
            {axes.map((ax) => (
              <option key={ax} value={ax}>{ax} (size {shape[axes.indexOf(ax)] ?? "?"})</option>
            ))}
          </select>
        </label>
        {axes.filter((ax) => ax !== trace.axis).map((ax) => {
          const dim = shape[axes.indexOf(ax)] ?? 1;
          return (
            <label className="dbg-inline-label" key={ax}>
              <span className="faint">fixed {ax}</span>
              <input
                type="number"
                className="input dbg-num-input"
                aria-label={`Fixed coordinate for ${ax}`}
                min={0}
                max={Math.max(0, dim - 1)}
                step={1}
                value={currentFixed[ax] ?? "0"}
                onChange={(e) => ctl.updateTraceAxisConfig({ fixed: { ...currentFixed, [ax]: e.target.value } })}
              />
            </label>
          );
        })}
        <button
          type="button"
          className="btn sm primary"
          disabled={trace.loading || !trace.axis}
          onClick={() => void ctl.fetchAxisTrace()}
          title="Bounded replay reads exact raw cells along the named axis at fixed coordinates"
        >
          {trace.loading ? "Tracing…" : `Trace line along ${trace.axis || "axis"}`}
        </button>
        <button
          type="button"
          className="btn sm ghost"
          disabled={!selectedCell || selectedCell.coord.length !== axes.length}
          onClick={() => {
            const fixed: Record<string, string> = {};
            axes.forEach((ax, i) => {
              if (ax !== trace.axis && selectedCell) fixed[ax] = String(selectedCell.coord[i] ?? 0);
            });
            ctl.updateTraceAxisConfig({ fixed });
          }}
          title="Fill fixed coordinates from the currently selected grid cell"
        >
          Use selected cell coords
        </button>
      </div>
      {trace.error && (
        <div className="dbg-error-box" role="alert" data-trace-error>
          <strong>Axis trace refused</strong>
          <span>{trace.error}</span>
        </div>
      )}
      {trace.loading && <div className="faint">Reading exact raw cells along the named axis from the bound snapshot…</div>}
      {trace.notice && <div className="dbg-slice-notice" role="status" data-trace-notice>{trace.notice}</div>}
      {data && tr && (
        <>
          <div className="row dbg-trace-meta" data-trace-meta>
            <span className="pill accent">raw replay-derived axis trace</span>
            <span className="pill ghost">event #{slice.descriptor?.descriptor.event.index} · {slice.descriptor?.descriptor.event.operation}</span>
            <span className="pill ghost">run {scope?.runId} · rev {scope?.revision} · cursor {scope?.cursor}</span>
            <span className="pill">{tr.label}</span>
            <span className="pill ok">{`${tr.finite_positions}/${tr.total_positions} finite positions`}</span>
            <span className={`pill ${tr.gaps_total ? "warn" : "ghost"}`}>{`${tr.gaps_total} gap(s)`}</span>
            {tr.token_uids_matched && <span className="pill accent">token UIDs mapped by axis index</span>}
            {data.window?.truncated && <span className="pill warn">{`bounded window ${tr.axis} positions 0..${(data.window.offset ?? 0) + (data.window.limit ?? 0) - 1} of ${tr.total_positions}`}</span>}
            {tr.gaps_truncated && <span className="pill warn">gaps list truncated to first 64</span>}
            <span className="faint">{tr.token_mapping_note}</span>
          </div>
          <div className="faint dbg-chart-hint">
            Trace points are exact cells of the current tensor view ({axes.join(", ") || "scalar"}). Click a point or table row to select
            that grid cell; when the trace axis maps token UIDs by index, clicking also links the matching prompt token selection.
            Keyboard on plot: arrows move active point, Enter selects.
          </div>
          <TraceLinePlot
            points={plotPoints}
            gaps={plotGaps}
            scale={data.scale}
            rawDomain={data.domains.axis}
            xLabel={`${tr.axis} coordinate (0..${Math.max(0, tr.axis_size - 1)})`}
            yLabel={`${data.units || "value"} (exact raw)`}
            selectedKey={selectedKey}
            onSelect={(key) => {
              const p = points.find((c) => `${c.flat_index}:${c.exact}:${c.trace_index ?? 0}` === key);
              if (p) ctl.selectChartCell(pointCell(p));
            }}
            dataAttr="axis"
            ariaLabel={`Named-axis trace along ${tr.axis} at fixed coordinates, ${tr.finite_positions} finite points and ${tr.gaps_total} gaps`}
            xBounds={{ min: 0, max: Math.max(0, tr.axis_size - 1) }}
          />
          {points.length > 0 && (
            <div className="dbg-chart-table-scroll">
              <table className="dbg-chart-table" data-trace-table="axis">
                <caption>
                  Raw replay-derived trace cells along {tr.axis}; fixed {Object.entries(tr.fixed_resolved ?? tr.fixed).map(([k, v]) => `${k}=${v}`).join(", ") || "none"}.
                  Gap positions are nonfinite entries excluded from the line, listed below.
                </caption>
                <thead>
                  <tr>
                    <th scope="col">{tr.axis}</th>
                    {tr.token_uids_matched && <th scope="col">token uid</th>}
                    <th scope="col">coord</th>
                    <th scope="col">flat</th>
                    <th scope="col">value</th>
                    <th scope="col">exact</th>
                    <th scope="col">action</th>
                  </tr>
                </thead>
                <tbody>
                  {points.map((p) => {
                    const isSel = samePointCell(selectedCell, p);
                    return (
                      <tr key={`${p.flat_index}:${p.exact}:${p.trace_index}`} className={isSel ? "sel" : ""}>
                        <td className="mono">{p.trace_index}</td>
                        {tr.token_uids_matched && <td className="mono">{p.trace_token_uid ?? "—"}</td>}
                        <td className="mono">[{p.coord.join(", ")}]</td>
                        <td className="mono">{p.flat_index}</td>
                        <td className="mono">{fmtCell(p.value, precision, scientific)}</td>
                        <td className="mono">{p.exact}</td>
                        <td>
                          <button type="button" className="btn sm" onClick={() => ctl.selectChartCell(pointCell(p))}>
                            Select in grid
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
          {gaps.length > 0 && (
            <div className="dbg-trace-gaps">
              <div className="dbg-subhead">
                <span>Trace gaps ({data.gaps_total ?? gaps.length}{data.gaps_truncated ? ` total, first ${gaps.length} shown` : ""})</span>
                <span className="faint">nonfinite positions break the line</span>
              </div>
              <div className="dbg-chart-table-scroll">
                <table className="dbg-chart-table">
                  <thead>
                    <tr>
                      <th scope="col">{tr.axis}</th>
                      {tr.token_uids_matched && <th scope="col">token uid</th>}
                      <th scope="col">coord</th>
                      <th scope="col">flat</th>
                      <th scope="col">reason</th>
                    </tr>
                  </thead>
                  <tbody>
                    {gaps.map((g, i) => (
                      <tr key={`${g.flat_index}:${g.reason}:${i}`}>
                        <td className="mono">{g.trace_index ?? "—"}</td>
                        {tr.token_uids_matched && <td className="mono">{g.trace_token_uid ?? "—"}</td>}
                        <td className="mono">[{g.coord.join(", ")}]</td>
                        <td className="mono">{g.flat_index}</td>
                        <td>{g.reason}{g.masked ? " · masked" : ""}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}

function historyMetricValue(ev: ControlHistoryEvent, metric: ChartHistoryTraceMetric): number | null {
  const m: any = ev.metrics;
  if (!m || typeof m !== "object") return null;
  const raw = m[metric];
  if (typeof raw === "number" && Number.isFinite(raw)) return raw;
  return null;
}

type HistoryPlotPoint = {
  key: string;
  x: number;
  y: number;
  eventIndex: number;
  layer: number;
  slot: number;
  phase: string | null;
  stage: string | null;
  operation: string;
  tokenUids: number[];
  eventCount: number;
  label: string;
  title: string;
};

type HistoryPlotGap = {
  key: string;
  x: number;
  eventIndex: number | null;
  layer: number | null;
  reason: string;
  label: string;
  title: string;
};

function HistoryTraceSection() {
  const debug = useLab((s) => s.debug);
  const trace = debug.slice.chart.trace;
  const settings = trace.history;
  const events = debug.events;
  const allOps = useMemo(() => {
    const ops: string[] = [];
    for (const ev of events) {
      if (ev.metrics && typeof ev.metrics === "object" && !ops.includes(ev.operation)) ops.push(ev.operation);
    }
    return ops.sort();
  }, [events]);
  const tokenOptions = useMemo(() => {
    const uids = new Set<number>();
    for (const ev of events) {
      if (ev.operation !== settings.operation) continue;
      for (const u of ev.token_uids) uids.add(u);
    }
    return Array.from(uids).sort((a, b) => a - b).slice(0, 128);
  }, [events, settings.operation]);
  const layerOptions = useMemo(() => {
    const layers = new Set<number>();
    for (const ev of events) {
      if (ev.operation === settings.operation && ev.source_layer >= 0) layers.add(ev.source_layer);
    }
    return Array.from(layers).sort((a, b) => a - b);
  }, [events, settings.operation]);

  const built = useMemo(() => {
    const sorted = events.slice().sort((a, b) => a.index - b.index);
    const tokenRaw = settings.tokenUid.trim();
    const tokenNum = /^\d+$/.test(tokenRaw) ? Number(tokenRaw) : null;
    const layerRaw = settings.layerFilter.trim();
    const layerNum = /^\d+$/.test(layerRaw) ? Number(layerRaw) : null;
    const baseFiltered = sorted
      .filter((ev) => ev.operation === settings.operation)
      .filter((ev) => tokenNum == null || ev.token_uids.includes(tokenNum))
      .filter((ev) => layerNum == null || ev.source_layer === layerNum);
    const points: HistoryPlotPoint[] = [];
    const gaps: HistoryPlotGap[] = [];
    const metric = settings.metric;
    let xMin: number | null = null;
    let xMax: number | null = null;
    let note = "";
    if (!settings.operation) {
      note = "No recorded operation with metrics in the bounded history index.";
    } else if (settings.groupBy === "event") {
      for (const ev of baseFiltered) {
        const val = historyMetricValue(ev, metric);
        if (xMin == null || ev.index < xMin) xMin = ev.index;
        if (xMax == null || ev.index > xMax) xMax = ev.index;
        if (val == null) {
          gaps.push({
            key: `g-${ev.index}`,
            x: ev.index,
            eventIndex: ev.index,
            layer: ev.source_layer,
            reason: ev.metrics ? `metric ${metric} unavailable/nonfinite` : "metrics not recorded",
            label: `event #${ev.index}`,
            title: `event #${ev.index} ${ev.operation} · L${ev.source_layer} s${ev.slot}\nmissing ${metric}`,
          });
          continue;
        }
        const tokenText = ev.token_uids.length ? ` · token_uids ${ev.token_uids.join(",")}` : "";
        points.push({
          key: `e-${ev.index}`,
          x: ev.index,
          y: val,
          eventIndex: ev.index,
          layer: ev.source_layer,
          slot: ev.slot,
          phase: ev.phase,
          stage: ev.stage,
          operation: ev.operation,
          tokenUids: ev.token_uids,
          eventCount: 1,
          label: `event #${ev.index} ${metric}=${fmtNum(val)}`,
          title: `event #${ev.index} ${ev.operation} · ${ev.phase ?? "?"}/${ev.stage ?? "?"} · L${ev.source_layer} s${ev.slot} o${ev.occurrence}${tokenText}\n${metric} ${val} (recorded Python metric)`,
        });
      }
      note = "one raw recorded metric value per matching event (no aggregation)";
      if (xMin == null || xMax == null) {
        xMin = 0;
        xMax = 1;
      }
    } else {
      const source = baseFiltered.length
        ? baseFiltered
        : sorted.filter((ev) => ev.operation === settings.operation && ev.source_layer >= 0);
      const layerSet = Array.from(new Set(source.map((ev) => ev.source_layer).filter((n) => n >= 0))).sort((a, b) => a - b);
      if (layerSet.length) {
        xMin = layerSet[0];
        xMax = layerSet[layerSet.length - 1];
        for (let layer = xMin; layer <= xMax; layer++) {
          const matching = baseFiltered.filter((ev) => ev.source_layer === layer);
          if (!matching.length) {
            gaps.push({
              key: `gl-${layer}`,
              x: layer,
              eventIndex: null,
              layer,
              reason: "no matching recorded event in bounded index",
              label: `layer ${layer}`,
              title: `layer ${layer}: no matching ${settings.operation} event in bounded history`,
            });
            continue;
          }
          const latest = matching[matching.length - 1];
          const val = historyMetricValue(latest, metric);
          if (val == null) {
            gaps.push({
              key: `gl-${layer}-${latest.index}`,
              x: layer,
              eventIndex: latest.index,
              layer,
              reason: `latest event #${latest.index} has no finite ${metric}`,
              label: `layer ${layer}`,
              title: `layer ${layer}: latest event #${latest.index} missing ${metric}`,
            });
            continue;
          }
          points.push({
            key: `l-${layer}-${latest.index}`,
            x: layer,
            y: val,
            eventIndex: latest.index,
            layer,
            slot: latest.slot,
            phase: latest.phase,
            stage: latest.stage,
            operation: latest.operation,
            tokenUids: latest.token_uids,
            eventCount: matching.length,
            label: `L${layer} layer latest event #${latest.index} ${metric}=${fmtNum(val)}`,
            title: `layer ${layer} · latest matching event #${latest.index} (${matching.length} event(s) in layer) · ${latest.operation} L${latest.source_layer} s${latest.slot}\n${metric} ${val} (recorded Python metric; no averaging)\ntoken_uids ${latest.token_uids.join(",") || "—"}`,
          });
        }
      } else {
        xMin = 0;
        xMax = 1;
      }
      note = "latest recorded matching event per layer from bounded history (no averaging; missing layers/events listed as gaps)";
    }
    return { points, gaps, xMin, xMax, baseFiltered, note, sorted };
  }, [events, settings.operation, settings.metric, settings.groupBy, settings.tokenUid, settings.layerFilter]);

  const plotPoints: PlotPoint[] = useMemo(() => {
    const gapXs = built.gaps.map((g) => g.x);
    return built.points
      .slice()
      .sort((a, b) => a.x - b.x || a.eventIndex - b.eventIndex)
      .map((p) => {
        const gapBetween = gapXs.some((gx) => gx > p.x && gx < p.x + 1);
        return {
          key: p.key,
          x: p.x,
          y: p.y,
          label: p.label,
          title: p.title,
          gapAfter: gapBetween,
        };
      });
  }, [built]);

  const yDomain = useMemo(() => {
    const vals = built.points.map((p) => p.y).filter(Number.isFinite);
    if (!vals.length) return { min: null as number | null, max: null as number | null };
    let min = Math.min(...vals, 0);
    let max = Math.max(...vals, 0);
    if (!Number.isFinite(min) || !Number.isFinite(max)) return { min: null, max: null };
    return { min, max };
  }, [built.points]);
  const scaleInfo = useMemo(() => linearScale(), []);
  const gapPlot: PlotGap[] = built.gaps.map((g) => ({
    x: g.x,
    label: g.label,
    title: g.title,
  }));
  const selectedEventIndex = debug.selectedEventIndex;
  const selectedKey = useMemo(() => {
    if (selectedEventIndex == null) return null;
    const p = built.points.find((x) => x.eventIndex === selectedEventIndex);
    return p ? p.key : null;
  }, [built.points, selectedEventIndex]);

  const update = (patch: Partial<ChartHistoryTraceSettings>) => ctl.updateTraceHistorySettings(patch);

  if (!events.length) {
    return (
      <div className="faint dbg-trace-empty" data-trace-history>
        No recorded events are loaded. Step or run a control and refresh the event index to trace recorded operations/layers.
      </div>
    );
  }

  return (
    <div className="dbg-trace-section" data-trace-history>
      <div className="row dbg-chart-controls">
        <label className="dbg-inline-label">
          <span className="faint">operation</span>
          <select
            className="input dbg-select"
            aria-label="History trace operation"
            value={settings.operation}
            onChange={(e) => update({ operation: e.target.value })}
          >
            {allOps.length === 0 && <option value="">(no metric-bearing ops)</option>}
            {allOps.map((op) => (
              <option key={op} value={op}>{op}</option>
            ))}
          </select>
        </label>
        <label className="dbg-inline-label">
          <span className="faint">metric</span>
          <select
            className="input dbg-select"
            aria-label="History trace metric"
            value={settings.metric}
            onChange={(e) => update({ metric: e.target.value as ChartHistoryTraceMetric })}
          >
            {METRICS.map((m) => (
              <option key={m.id} value={m.id}>{m.label}</option>
            ))}
          </select>
        </label>
        <label className="dbg-inline-label">
          <span className="faint">x grouping</span>
          <select
            className="input dbg-select"
            aria-label="History trace grouping"
            value={settings.groupBy}
            onChange={(e) => update({ groupBy: e.target.value as ChartHistoryTraceGroupBy })}
          >
            <option value="event">per event (event index)</option>
            <option value="layer">per layer (latest recorded event)</option>
          </select>
        </label>
        <label className="dbg-inline-label">
          <span className="faint">token UID</span>
          <select
            className="input dbg-select"
            aria-label="History trace token UID filter"
            value={settings.tokenUid}
            onChange={(e) => update({ tokenUid: e.target.value })}
          >
            <option value="">all tokens</option>
            {tokenOptions.map((u) => (
              <option key={u} value={String(u)}>{u}</option>
            ))}
          </select>
        </label>
        {settings.groupBy === "event" && (
          <label className="dbg-inline-label">
            <span className="faint">layer</span>
            <select
              className="input dbg-select"
              aria-label="History trace layer filter"
              value={settings.layerFilter}
              onChange={(e) => update({ layerFilter: e.target.value })}
            >
              <option value="">all layers</option>
              {layerOptions.map((l) => (
                <option key={l} value={String(l)}>L{l}</option>
              ))}
            </select>
          </label>
        )}
      </div>
      {allOps.length === 0 && (
        <div className="faint">No metric-bearing recorded events are loaded in the bounded history index yet.</div>
      )}
      {trace.error && <div className="dbg-error-box" role="alert">{trace.error}</div>}
      {trace.notice && <div className="dbg-slice-notice" role="status" data-trace-notice>{trace.notice}</div>}
      <div className="row dbg-trace-meta" data-trace-history-meta>
        <span className="pill accent">bounded recorded history metrics (Python-derived)</span>
        <span className="pill ghost">{`${built.sorted.length} loaded event(s) of ${Math.max(debug.eventTotal, built.sorted.length)} · floor #${debug.eventFloor}`}</span>
        <span className="pill ghost">{`operation ${settings.operation || "—"} · metric ${settings.metric}`}</span>
        <span className="pill ok">{`${built.points.length} point(s)`}</span>
        <span className={`pill ${built.gaps.length ? "warn" : "ghost"}`}>{`${built.gaps.length} gap(s)`}</span>
        <span className="faint">{built.note}</span>
      </div>
      <div className="faint dbg-chart-hint">
        Points use recorded metrics from the bounded event index, not live or recomputed tensors. Click a point or table row to
        select its recorded event in the history index (then Inspect tensor where available). Keyboard on plot: arrows move active
        point, Enter selects the event. Missing/nonfinite metric points are drawn as labelled gaps and break the line.
      </div>
      <TraceLinePlot
        points={plotPoints}
        gaps={gapPlot}
        scale={scaleInfo}
        rawDomain={yDomain}
        xLabel={settings.groupBy === "layer" ? "source layer" : "recorded event index"}
        yLabel={`${settings.metric} (${settings.metric === "numel" || settings.metric === "finite" ? "count" : "recorded metric"})`}
        selectedKey={selectedKey}
        onSelect={(key) => {
          const p = built.points.find((x) => x.key === key);
          if (p) ctl.linkHistoryTraceEvent(p.eventIndex);
        }}
        dataAttr="history"
        ariaLabel={`History trace of ${settings.operation} ${settings.metric} by ${settings.groupBy}, ${built.points.length} points and ${built.gaps.length} gaps`}
      />
      {built.points.length > 0 && (
        <div className="dbg-chart-table-scroll">
          <table className="dbg-chart-table" data-trace-table="history">
            <caption>
              Recorded history metric points: {built.points.length} point(s), {built.gaps.length} gap(s). Bounded index loads{" "}
              {built.sorted.length} event(s) (floor #{debug.eventFloor}, total {Math.max(debug.eventTotal, built.sorted.length)}).
              Values are recorded Python metrics from the event index; no tensor recomputation or averaging is performed.
            </caption>
            <thead>
              <tr>
                <th scope="col">{settings.groupBy === "layer" ? "layer" : "event"}</th>
                <th scope="col">event #</th>
                <th scope="col">operation</th>
                <th scope="col">layer/slot</th>
                <th scope="col">phase/stage</th>
                <th scope="col">token uids</th>
                <th scope="col">{settings.metric}</th>
                <th scope="col">action</th>
              </tr>
            </thead>
            <tbody>
              {built.points.map((p) => {
                const isSel = debug.selectedEventIndex === p.eventIndex;
                return (
                  <tr key={p.key} className={isSel ? "sel" : ""}>
                    <td className="mono">{p.x}</td>
                    <td className="mono">#{p.eventIndex}</td>
                    <td className="mono">{p.operation}</td>
                    <td className="mono">L{p.layer} · s{p.slot}{settings.groupBy === "layer" ? ` · ${p.eventCount} ev` : ""}</td>
                    <td className="faint">{p.phase ?? "—"}/{p.stage ?? "—"}</td>
                    <td className="mono">{p.tokenUids.join(",") || "—"}</td>
                    <td className="mono">{fmtNum(p.y, 8)}</td>
                    <td>
                      <button type="button" className="btn sm" onClick={() => ctl.linkHistoryTraceEvent(p.eventIndex)}>
                        Select event #{p.eventIndex}
                      </button>
                    </td>
                  </tr>
                );
              })}
              {built.points.length === 0 && (
                <tr>
                  <td colSpan={8} className="faint">No finite metric points for these filters in the bounded history index.</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}
      {built.gaps.length > 0 && (
        <div className="dbg-trace-gaps">
          <div className="dbg-subhead">
            <span>History trace gaps ({built.gaps.length})</span>
            <span className="faint">missing/unavailable recorded metric points break the line</span>
          </div>
          <div className="dbg-chart-table-scroll">
            <table className="dbg-chart-table" data-trace-gaps="history">
              <thead>
                <tr>
                  <th scope="col">x</th>
                  <th scope="col">event #</th>
                  <th scope="col">reason</th>
                  <th scope="col">action</th>
                </tr>
              </thead>
              <tbody>
                {built.gaps.map((g) => (
                  <tr key={g.key}>
                    <td className="mono">{g.x}</td>
                    <td className="mono">{g.eventIndex != null ? `#${g.eventIndex}` : "—"}</td>
                    <td>{g.reason}</td>
                    <td>
                      {g.eventIndex != null ? (
                        <button type="button" className="btn sm" onClick={() => ctl.linkHistoryTraceEvent(g.eventIndex!)}>
                          Select event #{g.eventIndex}
                        </button>
                      ) : (
                        <span className="faint">no event</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

export function TensorTracePanel() {
  const debug = useLab((s) => s.debug);
  const slice = debug.slice;
  const trace = slice.chart.trace;
  const view = slice.view;
  const axes = view?.axes ?? [];
  if (!view || !axes.length) return null;
  return (
    <section className="dbg-trace-panel" aria-label="Named-axis traces" data-trace-panel>
      <div className="dbg-subhead">
        <span>Named-axis traces · token at fixed coordinates &amp; comparable recorded operations/layers</span>
        <span className="faint">bounded replay for axis cells · bounded history metrics for recorded operations/layers</span>
      </div>
      <div className="row dbg-chart-controls dbg-trace-mode-row" role="group" aria-label="Trace mode">
        <button
          type="button"
          className={`btn sm ${trace.mode === "axis" ? "primary" : "ghost"}`}
          aria-pressed={trace.mode === "axis"}
          data-trace-mode="axis"
          onClick={() => ctl.openTraceMode(trace.mode === "axis" ? "off" : "axis")}
        >
          Axis trace (current tensor)
        </button>
        <button
          type="button"
          className={`btn sm ${trace.mode === "history" ? "primary" : "ghost"}`}
          aria-pressed={trace.mode === "history"}
          data-trace-mode="history"
          onClick={() => ctl.openTraceMode(trace.mode === "history" ? "off" : "history")}
        >
          History trace (recorded ops/layers)
        </button>
        {trace.mode !== "off" && (
          <button type="button" className="btn sm ghost" onClick={() => ctl.openTraceMode("off")}>Close trace</button>
        )}
        <span className="faint">
          bound to run {slice.scope?.runId} · rev {slice.scope?.revision} · event #{slice.descriptor?.descriptor.event.index}
        </span>
      </div>
      {trace.mode === "axis" && <AxisTraceSection />}
      {trace.mode === "history" && <HistoryTraceSection />}
    </section>
  );
}
