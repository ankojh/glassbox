import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import { useLab, type ChartBaseline, type ChartRange } from "../store";
import * as ctl from "./controller";
import type {
  SliceCell,
  SliceChartBin,
  SliceChartData,
  SliceChartKind,
  SliceChartOrder,
  SliceChartPoint,
  SliceChartScale,
  SliceChartScaleInfo,
} from "../control";
import { TensorTracePanel } from "./trace";

const VB_W = 840;
const VB_H = 360;
const M = { left: 68, right: 18, top: 18, bottom: 44 };
const PW = VB_W - M.left - M.right;
const PH = VB_H - M.top - M.bottom;

const KINDS: { id: SliceChartKind; label: string }[] = [
  { id: "histogram", label: "Histogram" },
  { id: "heatmap", label: "Heatmap" },
  { id: "signed_bars", label: "Signed bars" },
  { id: "scatter", label: "Scatter" },
  { id: "line", label: "Line" },
];

const ORDERS: { id: SliceChartOrder; label: string }[] = [
  { id: "index", label: "index (flat order)" },
  { id: "abs_desc", label: "|value| descending" },
  { id: "value_desc", label: "value descending" },
  { id: "value_asc", label: "value ascending" },
];

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function fmtAxis(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "—";
  if (Object.is(v, -0) || v === 0) return "0";
  const av = Math.abs(v);
  if (av >= 1e6 || av < 1e-4) return v.toExponential(2);
  return Number(v.toPrecision(4)).toString();
}

function fmtStat(v: number | null | undefined, digits = 5): string {
  if (v == null || !Number.isFinite(v)) return "—";
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return v.toExponential(Math.max(1, digits - 1));
  return String(Number(v.toPrecision(digits)));
}

function formatCell(v: number | string, precision: number, scientific: boolean): string {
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

function scaleTransform(v: number, scale: SliceChartScaleInfo): number {
  if (!Number.isFinite(v)) return NaN;
  const kind = scale.effective;
  if (kind === "log") return v > 0 ? Math.log(v) : NaN;
  if (kind === "symlog") {
    const c = scale.symlog_c || 1;
    return v === 0 ? 0 : Math.sign(v) * Math.log1p(Math.abs(v) / c);
  }
  return v;
}

function scaleInverse(p: number, scale: SliceChartScaleInfo): number {
  if (!Number.isFinite(p)) return NaN;
  const kind = scale.effective;
  if (kind === "log") return Math.exp(p);
  if (kind === "symlog") {
    const c = scale.symlog_c || 1;
    return Math.sign(p) * c * Math.expm1(Math.abs(p));
  }
  return p;
}

function axisTicks(lo: number, hi: number, scale: SliceChartScaleInfo, count = 5): number[] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
  if (lo === hi) return [lo];
  const n = Math.max(2, count);
  const out: number[] = [];
  if (scale.effective === "log" && lo > 0 && hi > 0) {
    const a = Math.log(lo);
    const b = Math.log(hi);
    for (let i = 0; i < n; i++) out.push(Math.exp(a + ((b - a) * i) / (n - 1)));
  } else {
    for (let i = 0; i < n; i++) out.push(lo + ((hi - lo) * i) / (n - 1));
  }
  return out;
}

function rgb(hex: string): [number, number, number] {
  const h = hex.replace("#", "");
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

function mixColor(a: string, b: string, t: number): string {
  const ca = rgb(a);
  const cb = rgb(b);
  const c = ca.map((v, i) => Math.round(v + (cb[i] - v) * clamp(t, 0, 1)));
  return `rgb(${c[0]}, ${c[1]}, ${c[2]})`;
}

function heatColor(t: number, diverging: boolean): string {
  const x = clamp(t, 0, 1);
  if (diverging) {
    return x < 0.5
      ? mixColor("#2563eb", "#f1f5f9", x / 0.5)
      : mixColor("#f1f5f9", "#dc2626", (x - 0.5) / 0.5);
  }
  return mixColor("#e0e7ff", "#4338ca", x);
}

function heatGradient(diverging: boolean): string {
  return diverging
    ? "linear-gradient(90deg, #2563eb 0%, #f1f5f9 50%, #dc2626 100%)"
    : "linear-gradient(90deg, #e0e7ff 0%, #4338ca 100%)";
}

function pointPlot(v: SliceChartPoint, scale: SliceChartScaleInfo): number | null {
  if (typeof v.value === "number" && Number.isFinite(v.value)) {
    return scaleTransform(v.value, scale);
  }
  return v.plot_value;
}

function isPointClipped(p: SliceChartPoint, range: ChartRange | null): boolean {
  if (!range) return false;
  if (typeof p.value !== "number" || !Number.isFinite(p.value)) return false;
  return p.value < range.min || p.value > range.max;
}

function sameCell(cell: SliceCell | null, p: { flat_index: number; coord: number[]; exact: string }): boolean {
  return !!cell && cell.flat_index === p.flat_index && cell.exact === p.exact && cell.coord.join(",") === p.coord.join(",");
}

function cellKey(p: { flat_index: number; coord: number[]; exact: string }): string {
  return `${p.flat_index}:${p.coord.join(",")}:${p.exact}`;
}

function normalizeRange(a: number, b: number): ChartRange | null {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  const lo = Math.min(a, b);
  const hi = Math.max(a, b);
  if (!(hi > lo)) return null;
  return { min: lo, max: hi };
}

function binsForAxis(chart: SliceChartData): SliceChartBin[] {
  return chart.bins ?? [];
}

function binContains(b: SliceChartBin, index: number, count: number, value: number): boolean {
  if (b.lo == null || b.hi == null) return false;
  if (b.lo === b.hi) return value === b.lo;
  if (index === count - 1) return value >= b.lo && value <= b.hi;
  return value >= b.lo && value < b.hi;
}

export function TensorCharts() {
  const debug = useLab((s) => s.debug);
  const slice = debug.slice;
  const chart = slice.chart;
  const data = chart.data;
  const view = slice.view;
  const selectedCell = slice.selectedCell;
  const clipId = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const [tableOpen, setTableOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(0);
  const [drag, setDrag] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null);
  const dragRef = useRef<{ x0: number; y0: number; x1: number; y1: number; moved: boolean } | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const dataKey = `${data?.kind ?? "none"}:${data?.shape.join("x") ?? ""}:${data?.window?.offset ?? 0}:${data?.window?.returned ?? 0}:${data?.binning?.bin_count ?? 0}:${chart.fetchedAt ?? 0}`;
  useEffect(() => {
    setActiveIndex(0);
    setDrag(null);
    dragRef.current = null;
  }, [dataKey]);

  // Reset local preview if the chart is cleared or the event/slice changes.
  useEffect(() => {
    if (!data) {
      setDrag(null);
      dragRef.current = null;
    }
  }, [data]);

  const scale: SliceChartScaleInfo | null = data?.scale ?? null;
  const axes = data?.axes ?? view?.axes ?? [];
  const shape = data?.shape ?? view?.shape ?? [];
  const precision = slice.precision;
  const scientific = slice.scientific;

  const dataAxis = data?.domains.axis ?? { min: null, max: null };
  const fallbackRange: ChartRange | null =
    dataAxis.min != null && dataAxis.max != null ? { min: dataAxis.min, max: dataAxis.max } : null;
  const lockedRange: ChartRange | null = chart.lockScale && chart.lockedDomain ? chart.lockedDomain : null;
  const zoomRange: ChartRange | null = chart.zoomDomain ? chart.zoomDomain : null;
  const baseline = chart.baseline;
  const baselineCompatible = !!(
    baseline && data && data.kind !== "histogram" && baseline.kind !== "histogram" &&
    baseline.axes.join(",") === axes.join(",") && baseline.shape.join("x") === shape.join("x")
  );
  const baselineNumericVals = useMemo(() => {
    if (!baselineCompatible || !baseline) return [] as number[];
    return baseline.points
      .map((p) => p.value)
      .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
  }, [baseline, baselineCompatible]);
  const sharedFallbackRange = useMemo((): ChartRange | null => {
    if (!baselineCompatible || !baseline || !fallbackRange || !scale || !data) return fallbackRange;
    let min = fallbackRange.min;
    let max = fallbackRange.max;
    if (scale.effective === "log") {
      for (const v of baselineNumericVals) {
        if (v > 0) {
          min = Math.min(min, v);
          max = Math.max(max, v);
        }
      }
    } else {
      for (const v of baselineNumericVals) {
        min = Math.min(min, v);
        max = Math.max(max, v);
      }
      if (data.kind !== "heatmap") {
        min = Math.min(min, 0);
        max = Math.max(max, 0);
      }
    }
    if (!Number.isFinite(min) || !Number.isFinite(max)) return fallbackRange;
    return { min, max };
  }, [baselineCompatible, baseline, fallbackRange, scale, data, baselineNumericVals]);
  const activeRange: ChartRange | null = zoomRange ?? lockedRange ?? sharedFallbackRange;
  const baselineScaleClipped = useMemo(() => {
    if (!baselineCompatible || !scale || scale.effective !== "log") return 0;
    return baselineNumericVals.reduce((n, v) => n + (v <= 0 ? 1 : 0), 0);
  }, [baselineCompatible, scale, baselineNumericVals]);
  const baselineRangeClipped = useMemo(() => {
    if (!baselineCompatible || !activeRange) return 0;
    return baselineNumericVals.reduce((n, v) => {
      if (scale?.effective === "log" && v <= 0) return n;
      return n + (v < activeRange.min || v > activeRange.max ? 1 : 0);
    }, 0);
  }, [baselineCompatible, activeRange, baselineNumericVals, scale]);
  const baselineByFlat = useMemo(() => {
    const map = new Map<number, SliceChartPoint>();
    if (!baselineCompatible || !baseline) return map;
    for (const p of baseline.points) map.set(p.flat_index, p);
    return map;
  }, [baseline, baselineCompatible]);

  const binList = data && data.kind === "histogram" ? binsForAxis(data) : [];
  const heatCells = data?.kind === "heatmap" ? (data.cells ?? []) : [];
  const rawPoints = useMemo(() => {
    if (!data || data.kind === "heatmap" || data.kind === "histogram") return [];
    const pts = (data.points ?? []).slice();
    if (data.kind === "line" || data.kind === "scatter") {
      pts.sort((a, b) => a.flat_index - b.flat_index);
    }
    return pts;
  }, [data]);
  const pointCount = binList.length || (data?.kind === "heatmap" ? heatCells.length : rawPoints.length);

  const activeRangePlot = useMemo(() => {
    if (!data || !scale || !activeRange) return null;
    let pMin = scaleTransform(activeRange.min, scale);
    let pMax = scaleTransform(activeRange.max, scale);
    if (!Number.isFinite(pMin) || !Number.isFinite(pMax)) return null;
    if (pMin === pMax) {
      if (scale.effective === "log") {
        pMin -= 1;
        pMax += 1;
      } else {
        pMin -= 1;
        pMax += 1;
      }
    }
    return { pMin: Math.min(pMin, pMax), pMax: Math.max(pMin, pMax) };
  }, [data, scale, activeRange]);

  const clippedPoints = useMemo(() => {
    if (!data || !activeRange || !scale) return 0;
    if (data.kind === "histogram") {
      return binList.reduce(
        (n, b) => n + ((b.hi != null && b.hi < activeRange.min) || (b.lo != null && b.lo > activeRange.max) ? b.count : 0),
        0,
      );
    }
    if (data.kind === "heatmap") {
      return heatCells.reduce((n, c) => n + (isPointClipped(c, activeRange) ? 1 : 0), 0);
    }
    return rawPoints.reduce((n, p) => n + (isPointClipped(p, activeRange) ? 1 : 0), 0);
  }, [data, activeRange, scale, binList, rawPoints, heatCells]);

  const matchedBinIndex = useMemo(() => {
    if (!data || data.kind !== "histogram" || !selectedCell || selectedCell.nonfinite || typeof selectedCell.value !== "number") {
      return null;
    }
    for (let i = 0; i < binList.length; i++) {
      if (binContains(binList[i], i, binList.length, selectedCell.value)) return i;
    }
    return null;
  }, [data, selectedCell, binList]);

  const isDiverging = !!activeRange && activeRange.min < 0 && activeRange.max > 0;

  const update = (patch: Parameters<typeof ctl.updateChartSettings>[0]) => ctl.updateChartSettings(patch);

  const localPoint = (e: React.PointerEvent): { x: number; y: number } => {
    const el = svgRef.current;
    if (!el) return { x: M.left, y: M.top };
    const r = el.getBoundingClientRect();
    const sx = r.width > 0 ? VB_W / r.width : 1;
    const sy = r.height > 0 ? VB_H / r.height : 1;
    return { x: (e.clientX - r.left) * sx, y: (e.clientY - r.top) * sy };
  };

  const zoomBy = (factor: number) => {
    if (!data || !scale || !activeRange) return;
    let pMin = scaleTransform(activeRange.min, scale);
    let pMax = scaleTransform(activeRange.max, scale);
    if (!Number.isFinite(pMin) || !Number.isFinite(pMax)) return;
    if (pMin === pMax) {
      pMin -= 1;
      pMax += 1;
    }
    const mid = (pMin + pMax) / 2;
    const half = (pMax - pMin) / (2 * factor);
    let a = scaleInverse(mid - half, scale);
    let b = scaleInverse(mid + half, scale);
    if (!Number.isFinite(a) || !Number.isFinite(b)) return;
    if (a > b) [a, b] = [b, a];
    if (scale.effective === "log" && a <= 0) a = Math.max(Number.MIN_VALUE, activeRange.min / factor);
    const next = normalizeRange(a, b);
    if (next) update({ zoomDomain: next });
  };

  const applyBrushFromDrag = (d: { x0: number; y0: number; x1: number; y1: number }) => {
    if (!data || !scale) return;
    if (data.kind === "heatmap") return;
    let valueA: number | null = null;
    let valueB: number | null = null;
    if (data.kind === "histogram") {
      if (!activeRangePlot) return;
      const xToPlot = (x: number) =>
        activeRangePlot.pMin + ((clamp(x, M.left, M.left + PW) - M.left) / PW) * (activeRangePlot.pMax - activeRangePlot.pMin);
      valueA = scaleInverse(xToPlot(d.x0), scale);
      valueB = scaleInverse(xToPlot(d.x1), scale);
    } else {
      if (!activeRangePlot) return;
      const yToPlot = (y: number) =>
        activeRangePlot.pMax - ((clamp(y, M.top, M.top + PH) - M.top) / PH) * (activeRangePlot.pMax - activeRangePlot.pMin);
      valueA = scaleInverse(yToPlot(d.y0), scale);
      valueB = scaleInverse(yToPlot(d.y1), scale);
    }
    const next = normalizeRange(valueA, valueB);
    if (next) update({ brush: next });
  };

  const onBgPointerDown = (e: React.PointerEvent<SVGRectElement>) => {
    if (!data || data.kind === "heatmap" || e.button !== 0) return;
    const pt = localPoint(e);
    const p = { x0: clamp(pt.x, M.left, M.left + PW), y0: clamp(pt.y, M.top, M.top + PH), x1: clamp(pt.x, M.left, M.left + PW), y1: clamp(pt.y, M.top, M.top + PH) };
    dragRef.current = { ...p, moved: false };
    setDrag({ ...p });
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {}
    e.preventDefault();
  };

  const onBgPointerMove = (e: React.PointerEvent<SVGRectElement>) => {
    const ref = dragRef.current;
    if (!ref) return;
    const pt = localPoint(e);
    const next = {
      x0: ref.x0,
      y0: ref.y0,
      x1: clamp(pt.x, M.left, M.left + PW),
      y1: clamp(pt.y, M.top, M.top + PH),
    };
    if (Math.abs(next.x1 - next.x0) > 4 || Math.abs(next.y1 - next.y0) > 4) ref.moved = true;
    ref.x1 = next.x1;
    ref.y1 = next.y1;
    setDrag(next);
  };

  const onBgPointerUp = (e: React.PointerEvent<SVGRectElement>) => {
    const ref = dragRef.current;
    if (!ref) return;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {}
    const finished = { x0: ref.x0, y0: ref.y0, x1: ref.x1, y1: ref.y1 };
    dragRef.current = null;
    setDrag(null);
    if (ref.moved) applyBrushFromDrag(finished);
  };

  const cellOf = (p: SliceChartPoint): SliceCell => ({
    flat_index: p.flat_index,
    coord: p.coord,
    value: p.value,
    exact: p.exact,
    masked: p.masked,
    nonfinite: p.nonfinite,
  });

  const onPlotKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (!data) return;
    const key = e.key;
    const count = pointCount;
    const move = (delta: number) => {
      if (!count) return;
      setActiveIndex((i) => ((i + delta) % count + count) % count);
    };
    const selectActive = () => {
      if (!count) return;
      const idx = clamp(activeIndex, 0, count - 1);
      if (data.kind === "histogram") {
        const b = binList[idx];
        if (b) ctl.drillChartBin(b.index);
      } else if (data.kind === "heatmap") {
        const c = heatCells[idx];
        if (c) ctl.selectChartCell(cellOf(c));
      } else {
        const p = rawPoints[idx];
        if (p) ctl.selectChartCell(cellOf(p));
      }
    };
    if (key === "ArrowRight") {
      e.preventDefault();
      e.stopPropagation();
      if (data.kind === "heatmap") move(1);
      else move(1);
    } else if (key === "ArrowLeft") {
      e.preventDefault();
      e.stopPropagation();
      move(-1);
    } else if (key === "ArrowDown") {
      e.preventDefault();
      e.stopPropagation();
      move(data.kind === "heatmap" ? Math.max(1, data.layout?.cols ?? 1) : 1);
    } else if (key === "ArrowUp") {
      e.preventDefault();
      e.stopPropagation();
      move(data.kind === "heatmap" ? -Math.max(1, data.layout?.cols ?? 1) : -1);
    } else if (key === "Home") {
      e.preventDefault();
      e.stopPropagation();
      setActiveIndex(0);
    } else if (key === "End") {
      e.preventDefault();
      e.stopPropagation();
      setActiveIndex(Math.max(0, count - 1));
    } else if (key === "Enter" || key === " ") {
      e.preventDefault();
      e.stopPropagation();
      selectActive();
    } else if (key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      if (chart.drill || chart.selectedBin != null || chart.selectedGroup != null) ctl.clearChartDrill();
      else if (chart.brush) update({ brush: null });
      else if (chart.zoomDomain) update({ zoomDomain: null });
    } else if (key === "+" || key === "=") {
      e.preventDefault();
      e.stopPropagation();
      zoomBy(2);
    } else if (key === "-" || key === "_") {
      e.preventDefault();
      e.stopPropagation();
      zoomBy(0.5);
    } else if (key === "0") {
      e.preventDefault();
      e.stopPropagation();
      ctl.resetChartView();
    }
  };

  const scope = slice.scope;
  const descriptor = slice.descriptor?.descriptor;
  const loading = chart.loading || slice.pageLoading;
  const canChart = !!view && !!descriptor && !!descriptor.available && descriptor.kind === "tensor";

  if (!canChart) return null;

  const scaleMeta = data?.scale ?? null;
  const scaleFallback = !!scaleMeta && (scaleMeta.fallback || !scaleMeta.valid);
  const lockedDisplay = chart.lockScale && chart.lockedDomain
    ? `[${fmtAxis(chart.lockedDomain.min)}, ${fmtAxis(chart.lockedDomain.max)}]`
    : chart.lockScale
      ? "pending first domain"
      : "";
  const zoomDisplay = chart.zoomDomain ? `[${fmtAxis(chart.zoomDomain.min)}, ${fmtAxis(chart.zoomDomain.max)}]` : "";
  const brushDisplay = chart.brush ? `[${fmtAxis(chart.brush.min)}, ${fmtAxis(chart.brush.max)}]` : "";
  const total = data?.totals;
  const acct = data?.accounting;

  const selectRawCell = (p: SliceChartPoint) => {
    if (dragRef.current?.moved) return;
    ctl.selectChartCell(cellOf(p));
  };

  return (
    <section className="dbg-chart-panel" aria-label="Linked tensor charts" data-chart-panel>
      <div className="dbg-subhead">
        <span>Linked charts · raw points vs aggregated bins</span>
        <span className="faint">
          event #{descriptor.event.index} · {descriptor.event.operation} · [{shape.join("×") || "scalar"}] · axes{" "}
          {axes.join(", ") || "scalar"} · units {data?.units ?? descriptor.tensor.units}
        </span>
      </div>
      <div className="row dbg-chart-scope">
        <span className="pill accent" title="Charts are bound to the same run, revision, cursor, event fingerprint and named axes as the grid">
          bound · run {scope?.runId ?? descriptor.run_id} · rev {scope?.revision ?? descriptor.revision} · cursor {scope?.cursor ?? descriptor.cursor}
        </span>
        <span className="pill ghost">branch {scope?.branch ?? descriptor.branch} · seq {scope?.sequence ?? descriptor.sequence}</span>
        <span className="pill ok" title={data?.labels.values ?? "Replay-derived exact values"}>replay-derived · detached snapshot</span>
        <span className="pill">axes {axes.join(", ") || "scalar"}</span>
        <span className="pill ghost">units {data?.units ?? descriptor.tensor.units}</span>
      </div>

      <div className="row dbg-chart-controls" role="toolbar" aria-label="Chart type and controls">
        <div className="dbg-chart-kind-group" role="group" aria-label="Chart kind">
          {KINDS.map((k) => (
            <button
              type="button"
              key={k.id}
              className={`btn sm ${chart.kind === k.id ? "primary" : "ghost"}`}
              aria-pressed={chart.kind === k.id}
              data-chart-kind={k.id}
              disabled={loading && chart.kind === k.id}
              onClick={() => update({ kind: k.id })}
            >
              {k.label}
            </button>
          ))}
        </div>
        <label className="dbg-inline-label">
          <span className="faint">scale</span>
          <select
            className="input dbg-select"
            aria-label="Chart value scale"
            value={chart.scale}
            onChange={(e) => update({ scale: e.target.value as SliceChartScale })}
          >
            {(["linear", "log", "symlog"] as SliceChartScale[]).map((s) => {
              const available = scaleMeta?.available?.[s] ?? s === "linear";
              return (
                <option key={s} value={s} disabled={!available && chart.scale !== s}>
                  {s}{!available ? " (unavailable)" : ""}
                </option>
              );
            })}
          </select>
        </label>
        {chart.kind === "histogram" && (
          <label className="dbg-inline-label">
            <span className="faint">bins</span>
            <input
              type="number"
              className="input dbg-num-input"
              aria-label="Histogram bins"
              min={1}
              max={128}
              step={1}
              value={chart.bins}
              onChange={(e) => update({ bins: Number(e.target.value) })}
            />
          </label>
        )}
        {chart.kind !== "heatmap" && chart.kind !== "histogram" && (
          <>
            <label className="dbg-inline-label">
              <span className="faint">top-N</span>
              <input
                type="number"
                className="input dbg-num-input"
                aria-label="Top N raw points (0 = all within window)"
                min={0}
                max={100000}
                step={1}
                value={chart.topN}
                onChange={(e) => update({ topN: Number(e.target.value), order: chart.topN === 0 && Number(e.target.value) > 0 && chart.order === "index" ? "abs_desc" : chart.order })}
              />
            </label>
            <label className="dbg-inline-label">
              <span className="faint">order</span>
              <select
                className="input dbg-select"
                aria-label="Chart point order"
                value={chart.order}
                onChange={(e) => update({ order: e.target.value as SliceChartOrder })}
              >
                {ORDERS.map((o) => (
                  <option key={o.id} value={o.id}>{o.label}</option>
                ))}
              </select>
            </label>
          </>
        )}
        <label className="dbg-inline-label" title="Lock the raw value domain across selection changes, chart kinds and scale changes">
          <input
            type="checkbox"
            checked={chart.lockScale}
            aria-label="Lock value scale"
            onChange={(e) => update({ lockScale: e.target.checked })}
          />
          <span>lock scale {lockedDisplay}</span>
        </label>
        <button
          type="button"
          className="btn sm"
          id="dbg-chart-pin-baseline"
          disabled={!data || data.kind === "histogram" || loading}
          onClick={() => ctl.pinChartBaseline()}
          title="Pin the current raw series as a baseline overlay (same axes & shape required; uses the shared value scale with provenance)"
        >
          Pin series baseline
        </button>
        {baseline && (
          <button type="button" className="btn sm ghost" onClick={() => ctl.clearChartBaseline()}>
            Clear baseline
          </button>
        )}
        <div className="row dbg-chart-zoom" role="group" aria-label="Zoom and reset">
          <button type="button" className="btn sm" aria-label="Zoom in" onClick={() => zoomBy(2)} disabled={!data || !activeRange}>+</button>
          <button type="button" className="btn sm" aria-label="Zoom out" onClick={() => zoomBy(0.5)} disabled={!data || !activeRange}>−</button>
          <button type="button" className="btn sm ghost" aria-label="Reset chart view" onClick={() => ctl.resetChartView()}>Reset</button>
          <button type="button" className="btn sm ghost" aria-pressed={tableOpen} onClick={() => setTableOpen((v) => !v)}>
            {tableOpen ? "Hide table" : "Table fallback"}
          </button>
        </div>
      </div>

      {chart.kind !== "heatmap" && data && (
        <div className="faint dbg-chart-hint">
          Drag on the plot background to brush the {chart.kind === "histogram" ? "value (x)" : "value (y)"} axis. Click bars/points/cells to
          select the exact raw cell in the grid; click a histogram bar to drill into its raw members. Keyboard when plot focused: arrows
          move, Enter picks/drills, Esc clears drill/brush/zoom, + / − zoom, 0 resets.
        </div>
      )}

      {slice.pageError && !loading && !data && (
        <div className="dbg-error-box" role="alert">
          <strong>Chart unavailable: slice selection failed</strong>
          <span>{slice.pageError}</span>
        </div>
      )}
      {loading && <div className="faint dbg-chart-loading" role="status">Computing chart from the selected tensor view…</div>}
      {chart.error && !loading && (
        <div className="dbg-error-box" role="alert" data-chart-error>
          <strong>Chart refused</strong>
          <span>{chart.error}</span>
        </div>
      )}
      {data && scaleFallback && (
        <div className="dbg-alert dbg-alert-info dbg-chart-scale-warning" role="status" data-chart-scale-warning>
          <strong>Scale fallback</strong>
          <span>
            requested {scaleMeta?.requested} → effective {scaleMeta?.effective}. {scaleMeta?.fallback_reason ?? ""}
            {scaleMeta && scaleMeta.clipped_inputs > 0 ? ` · ${scaleMeta.clipped_inputs} nonpositive value(s) excluded from log domain` : ""}
          </span>
        </div>
      )}

      {chart.notice && <div className="dbg-slice-notice" role="status" data-chart-notice>{chart.notice}</div>}

      {data && total && (
        <>
          <div className="row dbg-chart-totals" data-chart-totals>
            <span className="pill ghost" title="Total entries in the selected view">{`total ${total.total_entries}`}</span>
            <span className="pill ok" title="Finite entries included in chart calculations">{`finite ${total.included_finite}`}</span>
            <button
              type="button"
              className="pill danger dbg-chart-chip-btn"
              title="Nonfinite entries excluded from finite plots; click to drill exact member cells in histogram"
              disabled={total.excluded.total === 0 || data.kind !== "histogram"}
              onClick={() => ctl.drillChartGroup("nonfinite")}
            >
              {`excluded nonfinite ${total.excluded.total} (nan ${total.excluded.nan} · +inf ${total.excluded.posinf} · -inf ${total.excluded.neginf})`}
            </button>
            <button
              type="button"
              className="pill warn dbg-chart-chip-btn"
              title="Masked entries; click to drill exact masked member cells in histogram"
              disabled={total.masked.count === 0 || data.kind !== "histogram"}
              onClick={() => ctl.drillChartGroup("masked")}
            >
              {`masked ${total.masked.count} · ${total.masked.semantics}`}
            </button>
            {total.rendered_entries != null && <span className="pill ghost">{`rendered raw cells ${total.rendered_entries}`}</span>}
            {total.rendered_points != null && <span className="pill ghost">{`rendered raw points ${total.rendered_points}`}</span>}
            {data.window?.truncated && (
              <span className="pill warn" title="Response point/cell window is bounded; full-data counts remain exact">
                bounded window {data.window.returned}/{data.window.total_cells ?? data.window.selected_total ?? "?"}
              </span>
            )}
            {data.ranking?.truncated_by_top_n && (
              <span className="pill warn">
                top-{data.ranking.top_n} of {data.ranking.ranked_over_total_finite} finite
              </span>
            )}
            {clippedPoints > 0 && (
              <span className="pill warn" data-chart-clipped>
                {clippedPoints} entry/entries clipped by {zoomRange ? "zoom" : "locked"} value range
              </span>
            )}
            {baselineRangeClipped > 0 && (
              <span className="pill warn" data-chart-baseline-clipped>
                baseline {baselineRangeClipped} value(s) clipped by {zoomRange ? "zoom" : lockedRange ? "locked" : "shared"} range
              </span>
            )}
            {chart.brush && (
              <>
                <span className="pill accent">{`brush ${brushDisplay}`}</span>
                <button type="button" className="btn sm" onClick={() => update({ zoomDomain: chart.brush, brush: null })}>Zoom to brush</button>
                <button type="button" className="btn sm ghost" onClick={() => update({ brush: null })}>Clear brush</button>
              </>
            )}
            {zoomRange && (
              <>
                <span className="pill accent">{`zoom value ${zoomDisplay}`}</span>
                <button type="button" className="btn sm ghost" onClick={() => update({ zoomDomain: null })}>Clear zoom</button>
              </>
            )}
          </div>

          {data.kind === "histogram" && acct && (
            <div className="row dbg-chart-accounting" data-chart-accounting>
              <span className={`pill ${acct.balanced ? "ok" : "danger"}`}>
                {`bins ${acct.sum_bin_counts} + outside ${acct.out_of_range} + nonfinite ${acct.excluded_nonfinite} = ${acct.sum_bin_counts + acct.out_of_range + acct.excluded_nonfinite}/${acct.total_entries}`}
              </span>
              <span className="pill ghost">aggregated histogram bins (derived) · members are raw cells</span>
              {data.binning && (
                <span className="pill ghost">
                  {data.binning.degenerate
                    ? `constant value ${fmtAxis(data.binning.range?.[0])} → 1 degenerate bin`
                    : `uniform linear bins · ${data.binning.bin_count} bin(s) · range [${fmtAxis(data.binning.range?.[0])}, ${fmtAxis(data.binning.range?.[1])}]`}
                </span>
              )}
              {selectedCell && (
                <button
                  type="button"
                  className="btn sm"
                  onClick={() => ctl.locateSelectedChartBin()}
                  title="Find and drill the histogram bin containing the selected cell"
                >
                  {matchedBinIndex != null ? `Locate selected in bin #${matchedBinIndex}` : "Locate selected in bins"}
                </button>
              )}
            </div>
          )}

          <div className="dbg-chart-legend" data-chart-legend>
            <div className="row">
              <span className={`pill ${data.aggregated ? "warn" : "accent"}`}>
                {data.kind === "histogram" ? "aggregated bins (derived from full tensor)" : "raw replay-derived cells (no aggregation)"}
              </span>
              <span className="pill ghost">sampled {String(data.sampled)}</span>
              <span className="pill ghost">units {data.units}</span>
              {scaleMeta && (
                <span className={`pill ${scaleMeta.effective === "linear" ? "ghost" : "accent"}`}>
                  {`scale ${scaleMeta.effective}${scaleMeta.fallback ? ` (requested ${scaleMeta.requested})` : ""}`}
                </span>
              )}
              {scaleMeta?.domain.min != null && scaleMeta.domain.max != null && (
                <span className="pill ghost">{`data domain [${fmtAxis(scaleMeta.domain.min)}, ${fmtAxis(scaleMeta.domain.max)}]`}</span>
              )}
            </div>
            <div className="row dbg-chart-swatches">
              {data.kind === "heatmap" && activeRange && (
                <span className="dbg-chart-colorbar-wrap">
                  <span className="faint">{`color ${isDiverging ? "diverging" : "sequential"} (${fmtAxis(activeRange.min)} → ${fmtAxis(activeRange.max)})`}</span>
                  <span className="dbg-chart-colorbar" style={{ background: heatGradient(isDiverging) }} />
                  <span className="faint mono">{fmtAxis(activeRange.min)}</span>
                  <span className="faint mono">{fmtAxis((activeRange.min + activeRange.max) / 2)}</span>
                  <span className="faint mono">{fmtAxis(activeRange.max)}</span>
                </span>
              )}
              <span className="faint"><i className="dbg-swatch dbg-swatch-raw" /> raw cell</span>
              <span className="faint"><i className="dbg-swatch dbg-swatch-agg" /> aggregated bin</span>
              <span className="faint"><i className="dbg-swatch dbg-swatch-masked" /> masked</span>
              <span className="faint"><i className="dbg-swatch dbg-swatch-nonfinite" /> nonfinite excluded</span>
              <span className="faint"><i className="dbg-swatch dbg-swatch-sel" /> selected cell</span>
              <span className="faint"><i className="dbg-swatch dbg-swatch-baseline" /> zero baseline</span>
              {baseline && <span className="faint"><i className="dbg-swatch dbg-swatch-baseline-series" /> pinned baseline series</span>}
            </div>
          </div>

          {baseline && (
            <div className={`dbg-chart-baseline-box ${baselineCompatible ? "" : "incompatible"}`} data-chart-baseline>
              <div className="row">
                <span className="pill ghost">pinned baseline</span>
                <span className="pill"><strong>{baseline.kind}</strong> · event #{baseline.eventIndex} {baseline.operation}</span>
                <span className="pill ghost">run {baseline.runId} · branch {baseline.branch} · rev {baseline.revision} · cursor {baseline.cursor}</span>
                <span className="pill ghost">fp {baseline.eventFingerprint.slice(0, 16)}…</span>
                <span className="pill ghost">axes {baseline.axes.join(", ") || "scalar"} · shape [{baseline.shape.join("×") || "scalar"}]</span>
                <span className="pill ok">
                  shared value scale [{fmtAxis(activeRange?.min)}, {fmtAxis(activeRange?.max)}]
                </span>
                {baseline.truncated ? (
                  <span className="pill warn">bounded baseline subset {baseline.returnedPoints}/{baseline.totalPoints}</span>
                ) : (
                  <span className="pill ghost">{baseline.returnedPoints} raw cell(s)</span>
                )}
                {baselineCompatible ? (
                  <span className="pill ok">compatible · same named axes &amp; shape</span>
                ) : (
                  <span className="pill warn">incompatible · overlay needs same named axes &amp; shape (raw series)</span>
                )}
                {baselineScaleClipped > 0 && (
                  <span className="pill warn">{`baseline ${baselineScaleClipped} nonpositive value(s) clipped from log scale`}</span>
                )}
                {baselineCompatible && data.kind === "heatmap" && (
                  <span className="faint">heatmap draws a baseline tick per cell; table lists baseline values</span>
                )}
              </div>
              <div className="faint">
                {baseline.sourceLabel}. Baseline is a pinned raw replay-derived series from its stated revision; overlay is a visual
                comparison on the shared current value scale, not current live data, and never replaces exact values.
              </div>
            </div>
          )}

          <div
            className="dbg-chart-plot-wrap"
            tabIndex={0}
            role="application"
            aria-label={`${data.kind} chart of ${axes.join(", ") || "scalar"} tensor, ${total.total_entries} entries, ${total.included_finite} finite`}
            onKeyDown={onPlotKeyDown}
            data-chart-plot
          >
            <ChartSvg
              chart={data}
              scale={scaleMeta}
              activeRange={activeRange}
              activeRangePlot={activeRangePlot}
              activeIndex={activeIndex}
              selectedCell={selectedCell}
              matchedBinIndex={matchedBinIndex}
              drag={drag}
              clipId={clipId}
              brush={chart.brush}
              selectedBin={chart.selectedBin}
              baselineSeries={baselineCompatible ? baseline : null}
              svgRef={svgRef}
              onBgPointerDown={onBgPointerDown}
              onBgPointerMove={onBgPointerMove}
              onBgPointerUp={onBgPointerUp}
              onSelectPoint={selectRawCell}
              onDrillBin={(idx) => ctl.drillChartBin(idx)}
              bins={binList}
              heatCells={heatCells}
              points={rawPoints}
              precision={precision}
              scientific={scientific}
            />
          </div>

          {data.gaps && data.gaps.length > 0 && (
            <div className="faint dbg-chart-gaps">
              gaps / nonfinite ({data.gaps_total ?? data.gaps.length}
              {data.gaps_truncated ? " total, first shown" : ""}):{" "}
              {data.gaps.slice(0, 12).map((g) => `[${g.coord.join(",")}] ${g.reason}${g.masked ? " (masked)" : ""}`).join(" · ")}
            </div>
          )}

          {(chart.selectedBin != null || chart.selectedGroup != null || chart.drillLoading || chart.drillError || chart.drill) && (
            <div className="dbg-chart-drill" data-chart-drill>
              <div className="dbg-subhead">
                <span>
                  Drill: {chart.drill?.group_label ?? (chart.selectedGroup ? `excluded group ${chart.selectedGroup}` : `bin #${chart.selectedBin ?? "?"}`)}
                </span>
                <span className="faint">
                  aggregated tip → raw replay-derived members → exact grid cell
                </span>
              </div>
              {chart.drillLoading && <div className="faint">Loading raw bin members…</div>}
              {chart.drillError && (
                <div className="dbg-error-box" role="alert">
                  <strong>Drill refused</strong>
                  <span>{chart.drillError}</span>
                </div>
              )}
              {chart.drill && (
                <>
                  <div className="row dbg-chart-drill-head">
                    <span className="pill accent">{`${chart.drill.total_members} raw member(s)`}</span>
                    <span className="pill ghost">{`showing ${chart.drill.cells.length}`}</span>
                    <span className="pill ok">members are raw cells, not aggregated</span>
                    <span className="faint">{chart.drill.source}</span>
                    <button type="button" className="btn sm ghost" onClick={() => ctl.clearChartDrill()}>Back to full histogram</button>
                    {chart.drill.has_more && (
                      <button type="button" className="btn sm" onClick={() => ctl.loadMoreChartDrill()}>
                        Load more
                      </button>
                    )}
                  </div>
                  {chart.drill.cells.length === 0 ? (
                    <div className="faint">This bin/group has no member cells.</div>
                  ) : (
                    <div className="dbg-chart-table-scroll">
                      <table className="dbg-chart-table">
                        <thead>
                          <tr>
                            <th scope="col">coord</th>
                            <th scope="col">flat</th>
                            <th scope="col">value</th>
                            <th scope="col">exact</th>
                            <th scope="col">flags</th>
                            <th scope="col">action</th>
                          </tr>
                        </thead>
                        <tbody>
                          {chart.drill.cells.map((c) => {
                            const isSel = sameCell(selectedCell, c);
                            return (
                              <tr key={cellKey(c)} className={isSel ? "sel" : ""}>
                                <td className="mono">[{c.coord.join(", ")}]</td>
                                <td className="mono">{c.flat_index}</td>
                                <td className="mono">{formatCell(c.value, precision, scientific)}</td>
                                <td className="mono">{c.exact}</td>
                                <td>{c.masked ? "masked " : ""}{c.nonfinite ? "nonfinite" : ""}</td>
                                <td>
                                  <button type="button" className="btn sm" onClick={() => ctl.selectChartCell(cellOf(c))}>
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
                </>
              )}
            </div>
          )}

          {tableOpen && (
            <div className="dbg-chart-table-fallback" data-chart-table>
              <div className="dbg-subhead">
                <span>Table fallback ({data.kind})</span>
                <span className="faint">same raw/aggregated values as the chart, bound to rev {scope?.revision ?? descriptor.revision}</span>
              </div>
              {data.kind === "histogram" ? (
                <div className="dbg-chart-table-scroll">
                  <table className="dbg-chart-table">
                    <caption>
                      Aggregated histogram bins over all {total.included_finite} finite entries; excluded nonfinite{" "}
                      {total.excluded.total} (nan {total.excluded.nan}, +inf {total.excluded.posinf}, -inf {total.excluded.neginf}),
                      outside range {total.excluded.out_of_range}; masked {total.masked.count}.
                    </caption>
                    <thead>
                      <tr>
                        <th scope="col">bin</th>
                        <th scope="col">lo</th>
                        <th scope="col">hi</th>
                        <th scope="col">count</th>
                        <th scope="col">share of finite</th>
                        <th scope="col">rule</th>
                        <th scope="col">drill</th>
                      </tr>
                    </thead>
                    <tbody>
                      {binList.map((b, i) => (
                        <tr key={b.index} className={chart.selectedBin === b.index ? "sel" : matchedBinIndex === i ? "match" : ""}>
                          <td className="mono">#{b.index}</td>
                          <td className="mono">{fmtAxis(b.lo)}</td>
                          <td className="mono">{fmtAxis(b.hi)}</td>
                          <td className="mono">{b.count}</td>
                          <td className="mono">{total.included_finite ? `${((b.count / total.included_finite) * 100).toFixed(2)}%` : "—"}</td>
                          <td className="faint">{b.cell_expression}</td>
                          <td>
                            <button type="button" className="btn sm" onClick={() => ctl.drillChartBin(b.index)}>
                              Members
                            </button>
                          </td>
                        </tr>
                      ))}
                      {binList.length === 0 && (
                        <tr>
                          <td colSpan={7} className="faint">No finite entries to bin.</td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="dbg-chart-table-scroll">
                  <table className="dbg-chart-table">
                    <caption>
                      {data.kind === "heatmap" ? "Raw heatmap cells" : "Raw chart points"} ({data.kind === "heatmap" ? heatCells.length : rawPoints.length} rendered);
                      data counts are exact full-tensor totals. {data.window?.truncated ? "Bounded window is truncated." : ""}
                    </caption>
                    <thead>
                      <tr>
                        <th scope="col">coord</th>
                        <th scope="col">flat</th>
                        <th scope="col">value</th>
                        <th scope="col">exact</th>
                        <th scope="col">plot</th>
                        <th scope="col">flags</th>
                        {baseline && <th scope="col">baseline (pinned series)</th>}
                        <th scope="col">action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(data.kind === "heatmap" ? heatCells : rawPoints).map((p) => {
                        const isSel = sameCell(selectedCell, p);
                        const clipped = isPointClipped(p, activeRange);
                        const bp = baseline && baselineCompatible ? baselineByFlat.get(p.flat_index) : undefined;
                        const bpNum = bp && typeof bp.value === "number" && Number.isFinite(bp.value) ? bp.value : null;
                        const bpClipped = bpNum != null && activeRange != null && !(scale?.effective === "log" && bpNum <= 0) &&
                          (bpNum < activeRange.min || bpNum > activeRange.max);
                        return (
                          <tr key={cellKey(p)} className={isSel ? "sel" : clipped ? "clipped" : ""}>
                            <td className="mono">[{p.coord.join(", ")}]</td>
                            <td className="mono">{p.flat_index}</td>
                            <td className="mono">{formatCell(p.value, precision, scientific)}</td>
                            <td className="mono">{p.exact}</td>
                            <td className="mono">{p.plot_value != null ? fmtStat(p.plot_value, 5) : "—"}</td>
                            <td>
                              {p.masked ? "masked " : ""}{p.nonfinite ? "nonfinite " : ""}{clipped ? "clipped" : ""}
                            </td>
                            {baseline && (
                              <td className="mono" title={bp ? `baseline exact ${bp.exact} · event #${baseline.eventIndex} ${baseline.operation} · rev ${baseline.revision}` : undefined}>
                                {!baselineCompatible
                                  ? "incompatible"
                                  : bp && bpNum != null
                                    ? `${formatCell(bp.value, precision, scientific)}${bpClipped ? " (clipped)" : ""}`
                                    : "— not in bounded baseline"}
                              </td>
                            )}
                            <td>
                              <button type="button" className="btn sm" onClick={() => ctl.selectChartCell(cellOf(p))}>
                                Select in grid
                              </button>
                            </td>
                          </tr>
                        );
                      })}
                      {(data.kind === "heatmap" ? heatCells : rawPoints).length === 0 && (
                        <tr>
                          <td colSpan={baseline ? 8 : 7} className="faint">No plottable cells or points.</td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </>
      )}

      {!data && !loading && !chart.error && !slice.pageError && (
        <div className="faint dbg-chart-empty">Apply a slice selection above to compute a linked chart.</div>
      )}

      {canChart && <TensorTracePanel />}
    </section>
  );
}

export function ChartSvg({
  chart,
  scale,
  activeRange,
  activeRangePlot,
  activeIndex,
  selectedCell,
  matchedBinIndex,
  drag,
  clipId,
  brush,
  selectedBin,
  baselineSeries,
  svgRef,
  onBgPointerDown,
  onBgPointerMove,
  onBgPointerUp,
  onSelectPoint,
  onDrillBin,
  bins,
  heatCells,
  points,
  precision,
  scientific,
}: {
  chart: SliceChartData;
  scale: SliceChartScaleInfo | null;
  activeRange: ChartRange | null;
  activeRangePlot: { pMin: number; pMax: number } | null;
  activeIndex: number;
  selectedCell: SliceCell | null;
  matchedBinIndex: number | null;
  drag: { x0: number; y0: number; x1: number; y1: number } | null;
  clipId: string;
  brush: ChartRange | null;
  selectedBin: number | null;
  baselineSeries: ChartBaseline | null;
  svgRef: React.RefObject<SVGSVGElement | null>;
  onBgPointerDown: (e: React.PointerEvent<SVGRectElement>) => void;
  onBgPointerMove: (e: React.PointerEvent<SVGRectElement>) => void;
  onBgPointerUp: (e: React.PointerEvent<SVGRectElement>) => void;
  onSelectPoint: (p: SliceChartPoint) => void;
  onDrillBin: (binIndex: number) => void;
  bins: SliceChartBin[];
  heatCells: SliceChartPoint[];
  points: SliceChartPoint[];
  precision: number;
  scientific: boolean;
}) {
  if (!scale) return null;
  const empty =
    chart.kind === "histogram"
      ? bins.length === 0
      : chart.kind === "heatmap"
        ? heatCells.length === 0
        : points.length === 0;
  if (empty) {
    return (
      <div className="dbg-chart-empty-plot">
        <div className="faint">
          {chart.totals.empty
            ? "Empty tensor view (0 entries) · nothing to plot."
            : "No plottable finite entries for this chart/selection. Nonfinite and masked counts remain exact above."}
        </div>
      </div>
    );
  }

  const axisLabel = chart.units ? `value (${chart.units})` : "value";
  const axes = chart.axes;
  const plotLeft = M.left;
  const plotRight = M.left + PW;
  const plotTop = M.top;
  const plotBottom = M.top + PH;
  const range = activeRange ?? { min: 0, max: 1 };
  const rp = activeRangePlot ?? { pMin: 0, pMax: 1 };

  // Shared y mapping for raw charts.
  const yPlot = (p: number) => plotTop + PH - ((p - rp.pMin) / Math.max(1e-300, rp.pMax - rp.pMin)) * PH;
  const yRaw = (v: number) => yPlot(scaleTransform(v, scale));

  // Heatmap domain normalization.
  const heatNorm = (v: number): number | null => {
    if (!Number.isFinite(v)) return null;
    const p = scaleTransform(v, scale);
    if (!Number.isFinite(p)) return null;
    if (activeRange && activeRange.min === activeRange.max) return 0.5;
    return clamp((p - rp.pMin) / Math.max(1e-300, rp.pMax - rp.pMin), 0, 1);
  };

  const valueTicks = axisTicks(range.min, range.max, scale, 5);
  const baseline = chart.domains.baseline;
  const showBaseline =
    baseline.plottable && Number.isFinite(baseline.value) &&
    (chart.kind === "histogram" ? activeRange != null && activeRange.min <= 0 && activeRange.max >= 0 : activeRange != null && activeRange.min <= 0 && activeRange.max >= 0);
  const pinnedByFlat = new Map<number, SliceChartPoint>();
  if (baselineSeries) {
    for (const bp of baselineSeries.points) pinnedByFlat.set(bp.flat_index, bp);
  }
  const pinnedNumeric = (bp: SliceChartPoint | undefined): number | null =>
    bp && typeof bp.value === "number" && Number.isFinite(bp.value) ? bp.value : null;
  const pinnedInRange = (v: number): boolean => {
    if (!activeRange) return true;
    if (scale.effective === "log" && v <= 0) return false;
    return v >= activeRange.min && v <= activeRange.max;
  };
  const pinnedTooltip = (bp: SliceChartPoint | undefined, v: number | null): string => {
    if (!baselineSeries) return "";
    const exact = bp ? bp.exact : "missing";
    return `\nbaseline pinned series · event #${baselineSeries.eventIndex} ${baselineSeries.operation} · rev ${baselineSeries.revision} · run ${baselineSeries.runId} · exact ${exact}${v == null ? " (unavailable)" : ""}${baselineSeries.truncated ? " · bounded baseline subset" : ""}`;
  };

  // Shared drag preview & stored brush overlay.
  const renderBrushOverlay = () => {
    const els: React.ReactNode[] = [];
    if (drag && chart.kind !== "heatmap") {
      const x = Math.min(drag.x0, drag.x1);
      const y = Math.min(drag.y0, drag.y1);
      const w = Math.max(2, Math.abs(drag.x1 - drag.x0));
      const h = Math.max(2, Math.abs(drag.y1 - drag.y0));
      els.push(<rect key="drag" className="dbg-chart-brush-preview" x={x} y={y} width={w} height={h} />);
    }
    if (chart.kind === "histogram" && activeRangePlot && brush) {
      const xOfRaw = (v: number) => {
        const p = scaleTransform(v, scale);
        return plotLeft + ((p - activeRangePlot.pMin) / Math.max(1e-300, activeRangePlot.pMax - activeRangePlot.pMin)) * PW;
      };
      const xs = [clamp(xOfRaw(brush.min), plotLeft, plotRight), clamp(xOfRaw(brush.max), plotLeft, plotRight)];
      els.push(
        <rect key="brush" className="dbg-chart-brush-band" x={Math.min(...xs)} y={plotTop} width={Math.max(1, Math.abs(xs[1] - xs[0]))} height={PH} />,
      );
    }
    if (chart.kind !== "histogram" && chart.kind !== "heatmap" && brush) {
      const ys = [clamp(yRaw(brush.min), plotTop, plotBottom), clamp(yRaw(brush.max), plotTop, plotBottom)];
      els.push(
        <rect key="brush" className="dbg-chart-brush-band" x={plotLeft} y={Math.min(...ys)} width={PW} height={Math.max(1, Math.abs(ys[1] - ys[0]))} />,
      );
    }
    return els;
  };

  const gridAndAxes = (yTicks: { label: string; y: number }[], xAxisNode: React.ReactNode) => (
    <>
      {yTicks.map((t, i) => (
        <g key={`yt-${i}`}>
          <line className="dbg-chart-grid" x1={plotLeft} x2={plotRight} y1={clamp(t.y, plotTop, plotBottom)} y2={clamp(t.y, plotTop, plotBottom)} />
          <text className="dbg-chart-tick" x={plotLeft - 7} y={clamp(t.y, plotTop, plotBottom) + 3} textAnchor="end">{t.label}</text>
        </g>
      ))}
      {xAxisNode}
      <line className="dbg-chart-axis" x1={plotLeft} y1={plotBottom} x2={plotRight} y2={plotBottom} />
      <line className="dbg-chart-axis" x1={plotLeft} y1={plotTop} x2={plotLeft} y2={plotBottom} />
    </>
  );

  const axisBackground = (
    <rect
      className="dbg-chart-plot-bg"
      x={plotLeft}
      y={plotTop}
      width={PW}
      height={PH}
      fill="transparent"
      onPointerDown={onBgPointerDown}
      onPointerMove={onBgPointerMove}
      onPointerUp={onBgPointerUp}
      onPointerCancel={onBgPointerUp}
    />
  );

  let content: React.ReactNode = null;
  let xTicksNode: React.ReactNode = null;
  let yTicksForGrid: { label: string; y: number }[] = [];

  if (chart.kind === "histogram") {
    const maxCount = Math.max(1, chart.domains.count?.max ?? Math.max(...bins.map((b) => b.count), 1));
    const yOfCount = (c: number) => plotBottom - (c / maxCount) * PH;
    const countTicks = maxCount <= 1 ? [0, 1] : [0, Math.round(maxCount / 2), maxCount].filter((v, i, a) => a.indexOf(v) === i);
    yTicksForGrid = countTicks.map((c) => ({ label: String(c), y: yOfCount(c) }));
    const xMap = (v: number) => {
      const p = scaleTransform(v, scale);
      return plotLeft + ((p - rp.pMin) / Math.max(1e-300, rp.pMax - rp.pMin)) * PW;
    };
    const xTicks = axisTicks(range.min, range.max, scale, 5);
    xTicksNode = (
      <g>
        {xTicks.map((v, i) => {
          const p = scaleTransform(v, scale);
          if (!Number.isFinite(p)) return null;
          const x = clamp(plotLeft + ((p - rp.pMin) / Math.max(1e-300, rp.pMax - rp.pMin)) * PW, plotLeft, plotRight);
          return (
            <g key={`xt-${i}`}>
              <line className="dbg-chart-grid" x1={x} x2={x} y1={plotTop} y2={plotBottom} />
              <text className="dbg-chart-tick" x={x} y={plotBottom + 16} textAnchor="middle">{fmtAxis(v)}</text>
            </g>
          );
        })}
        <text className="dbg-chart-axis-label" x={plotLeft + PW / 2} y={VB_H - 6} textAnchor="middle">{axisLabel}</text>
        <text className="dbg-chart-axis-label" x={14} y={plotTop + PH / 2} textAnchor="middle" transform={`rotate(-90 14 ${plotTop + PH / 2})`}>count (entries)</text>
      </g>
    );
    const isDegenerate = chart.domains.degenerate || chart.binning?.degenerate;
    content = (
      <g clipPath={`url(#${clipId})`}>
        {showBaseline && (
          <line className="dbg-chart-baseline" x1={xMap(0)} x2={xMap(0)} y1={plotTop} y2={plotBottom} />
        )}
        {bins.map((b, i) => {
          if (b.lo == null || b.hi == null) return null;
          let x0 = xMap(b.lo);
          let x1 = xMap(b.hi);
          if (b.lo === b.hi) {
            x0 = clamp(x0, plotLeft, plotRight) - 10;
            x1 = x0 + 20;
          }
          const xa = clamp(Math.min(x0, x1), plotLeft - 12, plotRight + 12);
          const xb = clamp(Math.max(x0, x1), plotLeft - 12, plotRight + 12);
          const y = yOfCount(b.count);
          const h = Math.max(0, plotBottom - y);
          const classes = [
            "dbg-chart-bar",
            "dbg-chart-bar-agg",
            selectedBin === b.index ? "selected" : "",
            matchedBinIndex === i ? "match" : "",
            activeIndex === i ? "active" : "",
          ].filter(Boolean).join(" ");
          return (
            <g key={b.index}>
              <rect
                className={classes}
                x={xa}
                y={y}
                width={Math.max(isDegenerate ? 20 : 1, xb - xa)}
                height={Math.max(0, h)}
                role="button"
                aria-label={`bin ${b.index} [${b.lo}, ${b.hi}] count ${b.count}`}
                onClick={() => onDrillBin(b.index)}
              >
                <title>{`bin #${b.index} · [${b.lo}, ${b.hi}${i === bins.length - 1 ? "]" : ")"} · count ${b.count} (aggregated)\nclick to drill raw members`}</title>
              </rect>
            </g>
          );
        })}
      </g>
    );
  } else if (chart.kind === "heatmap") {
    const layout = chart.layout ?? { rows: 1, cols: Math.max(1, heatCells.length), total_cells: heatCells.length };
    const rows = Math.max(1, layout.rows || 1);
    const cols = Math.max(1, layout.cols || 1);
    const cw = PW / cols;
    const chh = PH / rows;
    yTicksForGrid = [];
    xTicksNode = null;
    content = (
      <g clipPath={`url(#${clipId})`}>
        {heatCells.map((cell, i) => {
          const row = Math.floor(cell.flat_index / cols);
          const col = cell.flat_index % cols;
          if (row < 0 || row >= rows) return null;
          const val = typeof cell.value === "number" && Number.isFinite(cell.value) ? cell.value : null;
          const norm = val != null ? heatNorm(val) : null;
          const clipped = isPointClipped(cell, activeRange);
          const isSel = sameCell(selectedCell, cell);
          const fill = cell.nonfinite
            ? (cell.masked ? "#fde68a" : "#fecaca")
            : cell.masked
              ? "#fde68a"
              : heatColor(norm ?? 0.5, isDivergingRange(activeRange));
          const stroke = isSel ? "var(--accent)" : activeIndex === i ? "var(--text)" : "var(--surface)";
          const bp = baselineSeries ? pinnedByFlat.get(cell.flat_index) : undefined;
          const bpNum = pinnedNumeric(bp);
          const bpNorm = bpNum != null ? heatNorm(bpNum) : null;
          const showBp = !!(baselineSeries && bpNum != null && bpNorm != null && pinnedInRange(bpNum));
          const title = `coord [${cell.coord.join(", ")}] (${cell.coord.map((c, k) => `${axes[k] ?? "?"}=${c}`).join(", ")})\nexact ${cell.exact}\nvalue ${formatCell(cell.value, precision, scientific)}\nraw replay-derived cell${cell.masked ? " · masked" : ""}${cell.nonfinite ? " · nonfinite" : ""}${clipped ? " · clipped by active value range" : ""}${baselineSeries ? pinnedTooltip(bp, bpNum) : ""}`;
          const fontSize = Math.min(11, Math.max(6, Math.min(cw, chh) * 0.45));
          const symbol = cell.nonfinite ? (String(cell.value) === "nan" ? "nan" : String(cell.value) === "inf" ? "∞" : "-∞") : "";
          return (
            <g key={cellKey(cell)}>
              <rect
                className={`dbg-chart-heat-cell ${isSel ? "selected" : ""} ${activeIndex === i ? "active" : ""} ${clipped ? "clipped" : ""}`}
                x={plotLeft + col * cw}
                y={plotTop + row * chh}
                width={Math.max(1, cw - 0.5)}
                height={Math.max(1, chh - 0.5)}
                fill={fill}
                stroke={stroke}
                strokeWidth={isSel ? 2 : 1}
                role="button"
                aria-label={`cell ${cell.coord.join(",")} value ${cell.exact}`}
                onClick={() => onSelectPoint(cell)}
              >
                <title>{title}</title>
              </rect>
              {showBp && bpNorm != null && (
                <line
                  className="dbg-chart-baseline-tick"
                  x1={plotLeft + col * cw + 2}
                  x2={plotLeft + col * cw + 2 + Math.max(1, bpNorm * Math.max(1, cw - 4))}
                  y1={plotTop + row * chh + chh - 2.5}
                  y2={plotTop + row * chh + chh - 2.5}
                />
              )}
              {symbol && cw >= 16 && chh >= 10 && (
                <text className="dbg-chart-heat-label" x={plotLeft + col * cw + cw / 2} y={plotTop + row * chh + chh / 2 + fontSize / 3} fontSize={fontSize} textAnchor="middle" pointerEvents="none">{symbol}</text>
              )}
            </g>
          );
        })}
      </g>
    );
  } else if (chart.kind === "signed_bars") {
    const keyVals = points.map((p) => typeof p.value === "number" ? p.value : NaN);
    const zeroY = showBaseline ? yRaw(0) : yRaw(range.min);
    const barW = PW / Math.max(1, points.length);
    const xTickIdx = points.length <= 8 ? points.map((_, i) => i) : [0, Math.floor(points.length / 4), Math.floor(points.length / 2), Math.floor((3 * points.length) / 4), points.length - 1];
    yTicksForGrid = valueTicks.reverse().map((v) => ({ label: fmtAxis(v), y: yRaw(v) }));
    xTicksNode = (
      <g>
        {xTickIdx.filter((v, i, a) => a.indexOf(v) === i).map((i) => {
          const p = points[i];
          if (!p) return null;
          const x = plotLeft + (i + 0.5) * barW;
          return (
            <g key={`bx-${i}`}>
              <text className="dbg-chart-tick" x={x} y={plotBottom + 15} textAnchor="middle">{`#${i + 1}`}</text>
              <text className="dbg-chart-tick dbg-chart-tick-sub" x={x} y={plotBottom + 29} textAnchor="middle">{`[${p.coord.join(",")}]`}</text>
            </g>
          );
        })}
        <text className="dbg-chart-axis-label" x={plotLeft + PW / 2} y={VB_H - 5} textAnchor="middle">{`ranked/returned raw point order · ${points.length} of ${chart.window?.total_points ?? chart.totals.included_finite} finite`}</text>
        <text className="dbg-chart-axis-label" x={14} y={plotTop + PH / 2} textAnchor="middle" transform={`rotate(-90 14 ${plotTop + PH / 2})`}>{axisLabel}</text>
      </g>
    );
    content = (
      <g clipPath={`url(#${clipId})`}>
        {showBaseline && <line className="dbg-chart-baseline" x1={plotLeft} x2={plotRight} y1={zeroY} y2={zeroY} />}
        {points.map((p, i) => {
          const v = keyVals[i];
          const clipped = isPointClipped(p, activeRange);
          const yVal = Number.isFinite(v) ? yRaw(v) : zeroY;
          const yTop = Math.min(yVal, zeroY);
          const h = Math.abs(yVal - zeroY);
          const isSel = sameCell(selectedCell, p);
          return (
            <rect
              key={cellKey(p)}
              className={`dbg-chart-bar dbg-chart-bar-raw ${v < 0 ? "neg" : "pos"} ${isSel ? "selected" : ""} ${activeIndex === i ? "active" : ""} ${clipped ? "clipped" : ""}`}
              x={plotLeft + i * barW + 1}
              y={yTop}
              width={Math.max(1, barW - 2)}
              height={Math.max(1, h)}
              role="button"
              aria-label={`point ${p.coord.join(",")} exact ${p.exact}`}
              onClick={() => onSelectPoint(p)}
            >
              <title>{`coord [${p.coord.join(", ")}] · flat ${p.flat_index}\nexact ${p.exact}\nraw replay-derived point${p.masked ? " · masked" : ""}${clipped ? " · clipped by active value range" : ""}${baselineSeries ? pinnedTooltip(pinnedByFlat.get(p.flat_index), pinnedNumeric(pinnedByFlat.get(p.flat_index))) : ""}`}</title>
            </rect>
          );
        })}
        {baselineSeries && (() => {
          const bpts: { i: number; x: number; y: number; bp: SliceChartPoint; v: number }[] = [];
          points.forEach((p, i) => {
            const bp = pinnedByFlat.get(p.flat_index);
            const v = pinnedNumeric(bp);
            if (!bp || v == null || !pinnedInRange(v)) return;
            bpts.push({ i, x: plotLeft + (i + 0.5) * barW, y: yRaw(v), bp, v });
          });
          if (!bpts.length) return null;
          const segs: typeof bpts[] = [];
          let seg: typeof bpts = [];
          let prevI: number | null = null;
          for (const it of bpts) {
            if (seg.length && prevI != null && it.i !== prevI + 1) {
              segs.push(seg);
              seg = [];
            }
            seg.push(it);
            prevI = it.i;
          }
          if (seg.length) segs.push(seg);
          return (
            <g className="dbg-chart-baseline-series" data-baseline-overlay="bars">
              {segs.map((s, si) =>
                s.length > 1 ? (
                  <polyline key={`pb-${si}`} className="dbg-chart-baseline-line" fill="none" points={s.map((it) => `${it.x},${it.y}`).join(" ")} />
                ) : null,
              )}
              {bpts.map((it) => (
                <circle key={`bp-${it.bp.flat_index}`} className="dbg-chart-baseline-point" cx={it.x} cy={it.y} r={3.4}>
                  <title>{`baseline series · event #${baselineSeries.eventIndex} ${baselineSeries.operation} · rev ${baselineSeries.revision}\ncoord [${it.bp.coord.join(", ")}] exact ${it.bp.exact}`}</title>
                </circle>
              ))}
            </g>
          );
        })()}
      </g>
    );
  } else {
    // line or scatter
    const xs = points.map((p) => p.flat_index);
    if (baselineSeries) {
      for (const bp of baselineSeries.points) {
        const bv = pinnedNumeric(bp);
        if (bv != null) xs.push(bp.flat_index);
      }
    }
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const padX = minX === maxX ? 1 : 0;
    const xMin = minX - padX;
    const xMax = maxX + padX;
    const xOf = (idx: number) => plotLeft + ((idx - xMin) / Math.max(1e-300, xMax - xMin)) * PW;
    const xTicks = axisTicks(xMin, xMax, { ...scale, effective: "linear" }, 5).map((v) => Math.round(v)).filter((v, i, a) => a.indexOf(v) === i);
    yTicksForGrid = valueTicks.slice().reverse().map((v) => ({ label: fmtAxis(v), y: yRaw(v) }));
    xTicksNode = (
      <g>
        {xTicks.map((v, i) => {
          const x = clamp(xOf(v), plotLeft, plotRight);
          return (
            <g key={`x-${i}`}>
              <line className="dbg-chart-grid" x1={x} x2={x} y1={plotTop} y2={plotBottom} />
              <text className="dbg-chart-tick" x={x} y={plotBottom + 16} textAnchor="middle">{v}</text>
            </g>
          );
        })}
        <text className="dbg-chart-axis-label" x={plotLeft + PW / 2} y={VB_H - 6} textAnchor="middle">flat index (element / token order)</text>
        <text className="dbg-chart-axis-label" x={14} y={plotTop + PH / 2} textAnchor="middle" transform={`rotate(-90 14 ${plotTop + PH / 2})`}>{axisLabel}</text>
      </g>
    );
    const visible = points.map((p, i) => ({ p, i, plot: pointPlot(p, scale), clipped: isPointClipped(p, activeRange) }));
    const segments: { p: SliceChartPoint; i: number; x: number; y: number }[][] = [];
    let currentSeg: { p: SliceChartPoint; i: number; x: number; y: number }[] = [];
    if (chart.kind === "line") {
      const breakOnJumps = (chart.ranking?.top_n ?? 0) === 0;
      let prevFlat: number | null = null;
      for (const it of visible) {
        if (it.plot == null || it.clipped) {
          if (currentSeg.length) segments.push(currentSeg);
          currentSeg = [];
          prevFlat = null;
          continue;
        }
        if (breakOnJumps && prevFlat != null && it.p.flat_index !== prevFlat + 1) {
          if (currentSeg.length) segments.push(currentSeg);
          currentSeg = [];
        }
        const x = xOf(it.p.flat_index);
        const y = yPlot(it.plot);
        currentSeg.push({ p: it.p, i: it.i, x, y });
        prevFlat = it.p.flat_index;
      }
      if (currentSeg.length) segments.push(currentSeg);
    }
    const baselineVisible = baselineSeries
      ? baselineSeries.points
          .map((bp) => ({ bp, v: pinnedNumeric(bp) }))
          .filter((it): it is { bp: SliceChartPoint; v: number } => it.v != null && pinnedInRange(it.v))
          .map((it) => ({ ...it, plot: scaleTransform(it.v, scale) }))
          .filter((it) => Number.isFinite(it.plot))
          .sort((a, b) => a.bp.flat_index - b.bp.flat_index)
      : [];
    const baselineSegments: typeof baselineVisible[] = [];
    {
      let bseg: typeof baselineVisible = [];
      let prevFlat: number | null = null;
      for (const it of baselineVisible) {
        if (bseg.length && prevFlat != null && it.bp.flat_index !== prevFlat + 1) {
          baselineSegments.push(bseg);
          bseg = [];
        }
        bseg.push(it);
        prevFlat = it.bp.flat_index;
      }
      if (bseg.length) baselineSegments.push(bseg);
    }
    content = (
      <g clipPath={`url(#${clipId})`}>
        {showBaseline && <line className="dbg-chart-baseline" x1={plotLeft} x2={plotRight} y1={yRaw(0)} y2={yRaw(0)} />}
        {chart.kind === "line" &&
          segments.map((seg, si) =>
            seg.length > 1 ? (
              <polyline
                key={`seg-${si}`}
                className="dbg-chart-line"
                fill="none"
                points={seg.map((s) => `${s.x},${s.y}`).join(" ")}
              />
            ) : null,
          )}
        {visible.map(({ p, i, plot, clipped }) => {
          if (plot == null) return null;
          const x = xOf(p.flat_index);
          const y = yPlot(plot);
          if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
          if (y < plotTop - 2 || y > plotBottom + 2) return null;
          const isSel = sameCell(selectedCell, p);
          const r = chart.kind === "line" ? (points.length > 250 ? 1.6 : 2.8) : (points.length > 250 ? 2 : 3.4);
          return (
            <circle
              key={cellKey(p)}
              className={`dbg-chart-point ${clipped ? "clipped" : ""} ${isSel ? "selected" : ""} ${activeIndex === i ? "active" : ""}`}
              cx={x}
              cy={y}
              r={isSel ? r + 2 : r}
              role="button"
              aria-label={`point ${p.coord.join(",")} exact ${p.exact}`}
              onClick={() => onSelectPoint(p)}
            >
              <title>{`coord [${p.coord.join(", ")}] · flat ${p.flat_index}\nexact ${p.exact}\nvalue ${formatCell(p.value, precision, scientific)}\nraw replay-derived point${p.masked ? " · masked" : ""}${clipped ? " · clipped by active value range" : ""}`}</title>
            </circle>
          );
        })}
        {baselineSeries && baselineVisible.length > 0 && (
          <g className="dbg-chart-baseline-series" data-baseline-overlay={chart.kind}>
            {chart.kind === "line" &&
              baselineSegments.map((s, si) =>
                s.length > 1 ? (
                  <polyline key={`bseg-${si}`} className="dbg-chart-baseline-line" fill="none" points={s.map((it) => `${xOf(it.bp.flat_index)},${yPlot(it.plot)}`).join(" ")} />
                ) : null,
              )}
            {baselineVisible.map((it) => (
              <circle
                key={`bp-${it.bp.flat_index}`}
                className="dbg-chart-baseline-point"
                cx={xOf(it.bp.flat_index)}
                cy={yPlot(it.plot)}
                r={3.2}
              >
                <title>{`baseline series · event #${baselineSeries.eventIndex} ${baselineSeries.operation} · rev ${baselineSeries.revision} · run ${baselineSeries.runId}\ncoord [${it.bp.coord.join(", ")}] exact ${it.bp.exact}${baselineSeries.truncated ? " · bounded baseline subset" : ""}`}</title>
              </circle>
            ))}
          </g>
        )}
      </g>
    );
  }

  return (
    <div className="dbg-chart-svg-wrap">
      <svg
        ref={svgRef}
        className="dbg-chart-svg"
        viewBox={`0 0 ${VB_W} ${VB_H}`}
        role="img"
        aria-label={`${chart.kind} plot; ${chart.totals.included_finite} finite of ${chart.totals.total_entries} entries; ${chart.aggregated ? "aggregated bins" : "raw replay-derived points"}`}
        preserveAspectRatio="xMidYMid meet"
      >
        <defs>
          <clipPath id={clipId}>
            <rect x={plotLeft} y={plotTop} width={PW} height={PH} />
          </clipPath>
        </defs>
        <rect className="dbg-chart-plot-frame" x={plotLeft} y={plotTop} width={PW} height={PH} />
        {axisBackground}
        {gridAndAxes(yTicksForGrid, xTicksNode)}
        {content}
        {chart.kind !== "heatmap" && renderBrushOverlay()}
        {chart.kind === "histogram" && activeIndex < bins.length && (
          <text className="dbg-chart-active-hint" x={plotRight - 4} y={plotTop + 12} textAnchor="end">
            {`active bin #${bins[activeIndex]?.index} · [${fmtAxis(bins[activeIndex]?.lo)}, ${fmtAxis(bins[activeIndex]?.hi)}] · count ${bins[activeIndex]?.count}`}
          </text>
        )}
      </svg>
    </div>
  );
}

function isDivergingRange(range: ChartRange | null): boolean {
  return !!range && range.min < 0 && range.max > 0;
}
