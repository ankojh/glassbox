import React, { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../api";
import { Card, Check, ErrorBox, Field, Seg } from "../components/ui";
import { Info } from "../components/Info";
import "./runtime.css";
import { ParallelWorkbench } from "../parallel/ParallelWorkbench";

type AnyRec = Record<string, any>;

function errText(e: any): string {
  const err = e?.data?.error || e?.error;
  if (!err) return String(e?.message || e || "request failed");
  const d = err?.details || {};
  const reason = d.reason ? ` (${d.reason})` : "";
  const field = d.field ? ` @ ${d.field}` : "";
  return `${err.code || "error"}${reason}${field}: ${err.message || e?.data?.detail || "request failed"}`;
}

function numf(v: any, digits = 4): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return String(v);
  if (n === 0) return "0";
  const a = Math.abs(n);
  if (a >= 1e6 || a < 1e-4) return n.toExponential(Math.max(2, digits - 2));
  return Number(n.toPrecision(digits)).toString();
}

function msf(v: any): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  if (Math.abs(n) >= 1000) return `${numf(n / 1000, 4)} s`;
  return `${numf(n, 4)} ms`;
}

function bytesf(v: any): string {
  if (v === null || v === undefined) return "—";
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  if (Math.abs(n) >= 1024 * 1024) return `${numf(n / (1024 * 1024), 4)} MiB`;
  if (Math.abs(n) >= 1024) return `${numf(n / 1024, 4)} KiB`;
  return `${numf(n, 5)} B`;
}

function bytesPair(v: any): string {
  if (v === null || v === undefined) return "—";
  return `${bytesf(v)} (${Number(v).toLocaleString()} B)`;
}

function digest(v: any, n = 12): string {
  const s = String(v ?? "");
  return s ? (s.length > n ? `${s.slice(0, n)}…` : s) : "—";
}

function spreadText(s: AnyRec | null | undefined): string {
  if (!s || !s.n) return "—";
  return `${msf(s.median)} · range ${msf(s.min)}–${msf(s.max)} · n=${s.n}`;
}

function Pill({ children, tone, title, testid }: { children: React.ReactNode; tone?: string; title?: string; testid?: string }) {
  return <span className={`pill${tone ? ` ${tone}` : ""}`} title={title} data-testid={testid}>{children}</span>;
}

const SPREAD_ROWS: { key: string; label: string; info?: string }[] = [
  { key: "prefill_ms", label: "Prefill forward" },
  { key: "ttft_ms", label: "Time to first token (TTFT)", info: "time_to_first_token" },
  { key: "sample_first_ms", label: "First sample" },
  { key: "decode_forward_ms", label: "Decode forward" },
  { key: "sample_ms", label: "Sampler per token" },
  { key: "inter_token_latency_ms", label: "Inter-token latency (ITL)", info: "inter_token_latency" },
  { key: "itl_trial_means_ms", label: "ITL trial means" },
  { key: "warmup_ms", label: "Warmup forward (excluded)" },
];

function SpreadTable({ spread }: { spread: AnyRec | null | undefined }) {
  if (!spread) return null;
  return (
    <div style={{ overflowX: "auto" }}>
      <table className="t small" data-testid="runtime-profile-spread">
        <thead>
          <tr>
            <th>metric (measured ms)</th><th style={{ textAlign: "right" }}>n</th>
            <th style={{ textAlign: "right" }}>min</th><th style={{ textAlign: "right" }}>median</th>
            <th style={{ textAlign: "right" }}>mean</th><th style={{ textAlign: "right" }}>max</th>
            <th style={{ textAlign: "right" }}>stdev</th><th>raw values</th>
          </tr>
        </thead>
        <tbody>
          {SPREAD_ROWS.map((row) => {
            const s = spread[row.key];
            if (!s || !s.n) return null;
            return (
              <tr key={row.key} data-testid={`runtime-spread-${row.key}`}>
                <td>{row.label}{row.info && <> <Info term={row.info} /></>}</td>
                <td className="num" style={{ textAlign: "right" }}>{s.n}</td>
                <td className="num" style={{ textAlign: "right" }}>{numf(s.min, 4)}</td>
                <td className="num" style={{ textAlign: "right" }}><b>{numf(s.median, 4)}</b></td>
                <td className="num" style={{ textAlign: "right" }}>{numf(s.mean, 4)}</td>
                <td className="num" style={{ textAlign: "right" }}>{numf(s.max, 4)}</td>
                <td className="num" style={{ textAlign: "right" }}>{numf(s.stdev, 3)}</td>
                <td className="mono rt-mono">{(s.values || []).slice(0, 12).map((v: any) => numf(v, 3)).join(", ")}{(s.values || []).length > 12 ? " …" : ""}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function StorageTable({ storage }: { storage: AnyRec | null | undefined }) {
  if (!storage) return null;
  const params = storage.parameters || {};
  const cache = storage.cache || {};
  const act = storage.activations || {};
  const opt = storage.optimizer_state || {};
  const trace = storage.trace || {};
  const rows: AnyRec[] = [
    {
      key: "parameters", label: "Parameter storage",
      measured: params.measured_bytes, logical: params.logical_bytes, estimated: null,
      detail: `${params.tensor_count ?? "?"} tensors · ${params.parameter_count ?? "?"} elements · groups: ` +
        Object.entries(params.groups || {}).map(([g, x]: any) => `${g} ${bytesf(x.measured_bytes)}`).join(", "),
    },
    {
      key: "cache", label: "KV cache (live session)",
      measured: cache.measured_bytes ?? cache.measured?.bytes,
      logical: cache.logical_bytes ?? cache.logical?.bytes,
      estimated: cache.estimated_bytes ?? cache.estimated?.bytes,
      detail: `${cache.slots ?? cache.measured?.slots ?? "?"} slots · ${cache.layers ?? "?"} layers · ${cache.kv_heads ?? "?"} kv heads · ${cache.head_dim ?? "?"} head dim · estimated at prompt+max_new slots (${cache.estimated?.context_slots ?? "?"})`,
    },
    {
      key: "activations_prefill", label: "Activations · prefill estimate",
      measured: act.measured_captured_bytes, logical: act.logical?.prefill_sum_bytes,
      estimated: act.estimated?.prefill_peak_bytes,
      detail: `batch ${act.prefill?.batch ?? "?"}, tokens ${act.prefill?.sequence_tokens ?? "?"} · ${act.formula || "shape formula"}`,
    },
    {
      key: "activations_decode", label: "Activations · single-token decode estimate",
      measured: null, logical: act.logical?.decode_sum_bytes,
      estimated: act.estimated?.decode_peak_bytes,
      detail: `batch ${act.decode?.batch ?? "?"}, tokens ${act.decode?.sequence_tokens ?? "?"}`,
    },
    {
      key: "optimizer", label: "Optimizer state (full model)",
      measured: opt.measured_bytes, logical: opt.logical_bytes,
      estimated: opt.estimated?.bytes,
      detail: opt.estimated?.formula || opt.measured?.reason || "",
    },
    {
      key: "trace", label: "Captured trace tensors",
      measured: trace.measured_captured_bytes, logical: null, estimated: null,
      detail: trace.measured_captured_bytes != null ? "live captured Trace tensor bytes from ensure_trace" : "caption trace overhead disabled or not captured",
    },
  ];
  return (
    <div style={{ overflowX: "auto" }} data-testid="runtime-storage">
      <table className="t small">
        <thead>
          <tr>
            <th>storage item</th>
            <th style={{ textAlign: "right" }}>measured</th>
            <th style={{ textAlign: "right" }}>logical</th>
            <th style={{ textAlign: "right" }}>estimated</th>
            <th>note / formula</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.key} data-testid={`runtime-storage-${r.key}`}>
              <td><b>{r.label}</b></td>
              <td className="num" style={{ textAlign: "right" }} title={r.measured != null ? bytesPair(r.measured) : undefined}>{bytesf(r.measured)}</td>
              <td className="num" style={{ textAlign: "right" }} title={r.logical != null ? bytesPair(r.logical) : undefined}>{bytesf(r.logical)}</td>
              <td className="num" style={{ textAlign: "right" }} title={r.estimated != null ? bytesPair(r.estimated) : undefined}>{bytesf(r.estimated)}</td>
              <td className="small faint">{r.detail}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="small faint" style={{ marginTop: 4 }}>
        measured = live tensor storage bytes; logical = elements × logical fp32 bytes without allocator overhead; estimated = architecture working-set formula (not an allocator measurement). <Info term="runtime_storage" />
      </div>
    </div>
  );
}

function PerOpTable({ perOp }: { perOp: AnyRec | null | undefined }) {
  if (!perOp) return null;
  const ops: AnyRec[] = perOp.operations || [];
  const maxTotal = Math.max(1e-9, ...ops.map((o) => Number(o.total_ms) || 0));
  return (
    <div data-testid="runtime-per-op">
      <div className="small" style={{ marginBottom: 4 }}>
        Stepped prefill total <b>{msf(perOp.stepped_total_ms)}</b> across {perOp.steps} operation steps ({perOp.operation_kinds} kinds) ·
        plain forward <b>{msf(perOp.plain_forward_ms)}</b> · stepping overhead <b>{msf(perOp.stepping_overhead_ms)}</b>
        {perOp.stepping_overhead_ratio != null ? ` (×${numf(perOp.stepping_overhead_ratio, 3)})` : ""} · <Info term="per_op_timing" />
      </div>
      <div className="small faint" style={{ marginBottom: 6 }}>{perOp.method}. {perOp.unobservable}</div>
      <div style={{ maxHeight: 240, overflowY: "auto", overflowX: "auto" }}>
        <table className="t small">
          <thead>
            <tr><th>operation</th><th style={{ textAlign: "right" }}>count</th><th style={{ textAlign: "right" }}>total ms</th><th style={{ textAlign: "right" }}>mean</th><th style={{ textAlign: "right" }}>max</th><th>share of stepped</th></tr>
          </thead>
          <tbody>
            {ops.slice(0, 16).map((o) => (
              <tr key={o.operation}>
                <td className="mono">{o.operation}</td>
                <td className="num" style={{ textAlign: "right" }}>{o.count}</td>
                <td className="num" style={{ textAlign: "right" }}>{numf(o.total_ms, 4)}</td>
                <td className="num" style={{ textAlign: "right" }}>{numf(o.mean_ms, 4)}</td>
                <td className="num" style={{ textAlign: "right" }}>{numf(o.max_ms, 4)}</td>
                <td>
                  <div className="rt-bar-track">
                    <div className="rt-bar-fill" style={{ width: `${Math.max(1, (Number(o.total_ms) / maxTotal) * 100)}%` }} />
                    <span className="rt-bar-label">{numf((Number(o.share_of_stepped) || 0) * 100, 2)}%</span>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function TraceOverhead({ trace }: { trace: AnyRec | null | undefined }) {
  if (!trace) return null;
  const u = trace.untraced?.timing;
  const t = trace.traced?.timing;
  return (
    <div className="small" data-testid="runtime-trace-overhead">
      <div><b>Trace overhead</b> <Info term="trace_overhead" /> · {trace.token_count} prompt tokens · {trace.kind}</div>
      <div className="rt-kv-grid">
        <div><span className="faint">untraced median</span><br /><b>{spreadText(u)}</b></div>
        <div><span className="faint">traced median (ensure_trace)</span><br /><b>{spreadText(t)}</b></div>
        <div><span className="faint">measured difference</span><br /><b>{msf(trace.overhead_ms_median)}</b>{trace.overhead_ratio_median != null && <> (×{numf(trace.overhead_ratio_median, 3)})</>}</div>
        <div><span className="faint">captured trace bytes</span><br /><b>{bytesf(trace.captured_trace_bytes?.measured_bytes)}</b> ({trace.captured_trace_bytes?.tensor_count ?? "—"} tensors)</div>
      </div>
      <div className="faint" style={{ marginTop: 4 }}>{trace.note}</div>
    </div>
  );
}

function AttentionTraceTable({ rows, selected, onSelect, blocks }: { rows: AnyRec[]; selected: number; onSelect: (i: number) => void; blocks: AnyRec[] }) {
  if (!rows?.length) return <div className="small faint">Run the comparison with tracing enabled to see running row maxima and normalization across key blocks.</div>;
  const row = rows[Math.min(selected, rows.length - 1)];
  const blockRows: AnyRec[] = row?.blocks || [];
  const maxSum = Math.max(1e-9, ...blockRows.map((b) => Number(b.running_sum) || 0));
  const maxAbsMax = Math.max(1e-9, ...blockRows.map((b) => Math.abs(Number(b.running_max) || 0)));
  const W = 600, H = 150, PAD = 28;
  const n = Math.max(1, blockRows.length);
  const x = (i: number) => PAD + (i / Math.max(1, n - 1)) * (W - 2 * PAD);
  const ySum = (v: number) => H - PAD - (v / maxSum) * (H - 2 * PAD);
  const yMax = (v: number) => H - PAD - ((v + maxAbsMax) / (2 * maxAbsMax)) * (H - 2 * PAD);
  const sumPts = blockRows.map((b, i) => `${x(i).toFixed(1)},${ySum(Number(b.running_sum) || 0).toFixed(1)}`).join(" ");
  const maxPts = blockRows.filter((b) => b.running_max !== null && b.running_max !== undefined)
    .map((b) => {
      const i = blockRows.indexOf(b);
      return `${x(i).toFixed(1)},${yMax(Number(b.running_max)).toFixed(1)}`;
    }).join(" ");
  return (
    <div data-testid="runtime-attn-trace">
      <div className="row" style={{ gap: 6, flexWrap: "wrap", marginBottom: 6 }}>
        <span className="label">Trace row</span>
        {rows.map((r, i) => (
          <button
            key={`${r.batch}-${r.head}-${r.query}`}
            type="button"
            className={`btn sm ${selected === i ? "primary" : ""}`}
            onClick={() => onSelect(i)}
            data-testid={`runtime-attn-trace-row-${i}`}
          >
            b{r.batch}·h{r.head}·q{r.query}{r.fully_masked_row ? " (masked)" : ""}
          </button>
        ))}
      </div>
      {row && (
        <>
          <div className="small" style={{ marginBottom: 4 }}>
            row b{row.batch} h{row.head} q{row.query} · allowed keys <b>{row.allowed_key_count}</b> ·{" "}
            {row.fully_masked_row ? <Pill tone="warn">fully masked row → output exactly 0</Pill> : <Pill tone="ok">defined running max/sum</Pill>} ·{" "}
            final max <b>{row.final?.running_max ?? "undefined (all masked)"}</b> · final sum <b>{numf(row.final?.running_sum, 6)}</b> ·
            normalization factor 1/l <b>{row.final?.normalization_factor == null ? "undefined (l = 0)" : numf(row.final.normalization_factor, 6)}</b> ·
            output norm <b>{numf(row.final?.output_norm, 6)}</b>
          </div>
          <svg className="rt-chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Running row sum and max across key blocks" data-testid="runtime-attn-trace-chart">
            <line x1={PAD} y1={H - PAD} x2={W - PAD} y2={H - PAD} stroke="var(--border-strong)" />
            <line x1={PAD} y1={PAD} x2={PAD} y2={H - PAD} stroke="var(--border-strong)" />
            {blockRows.length > 0 && <polyline fill="none" stroke="#f07a1a" strokeWidth="2" points={sumPts} />}
            {blockRows.length > 0 && maxPts && <polyline fill="none" stroke="#2563eb" strokeWidth="2" strokeDasharray="4 3" points={maxPts} />}
            {blockRows.map((b, i) => (
              <g key={i}>
                <circle cx={x(i)} cy={ySum(Number(b.running_sum) || 0)} r="3.5" fill="#f07a1a">
                  <title>block {b.key_start}–{b.key_end}: running sum {numf(b.running_sum, 6)}, running max {b.running_max ?? "undefined"}, alpha {numf(b.alpha_rescale, 5)}</title>
                </circle>
                {b.running_max !== null && b.running_max !== undefined && (
                  <circle cx={x(i)} cy={yMax(Number(b.running_max))} r="3" fill="#2563eb"><title>running max {numf(b.running_max, 5)}</title></circle>
                )}
                <text x={x(i)} y={H - 8} fontSize="12" textAnchor="middle" fill="currentColor" opacity="0.75">{b.key_end - b.key_start}</text>
              </g>
            ))}
            <text x={PAD} y={12} fontSize="12" fill="#f07a1a">running sum l (orange)</text>
            <text x={PAD + 130} y={12} fontSize="12" fill="#2563eb">running max m (blue dashed, centered zero)</text>
          </svg>
          <div style={{ overflowX: "auto" }}>
            <table className="t small" data-testid="runtime-attn-trace-table">
              <thead>
                <tr>
                  <th>block</th><th>keys</th><th style={{ textAlign: "right" }}>block max</th>
                  <th style={{ textAlign: "right" }}>running max</th><th style={{ textAlign: "right" }}>alpha rescale</th>
                  <th style={{ textAlign: "right" }}>block sum</th><th style={{ textAlign: "right" }}>running sum l</th>
                  <th style={{ textAlign: "right" }}>normalization 1/l</th>
                </tr>
              </thead>
              <tbody>
                {blockRows.map((b) => (
                  <tr key={b.block_index}>
                    <td className="num">{b.block_index}{b.block_all_masked ? " (all masked)" : ""}</td>
                    <td className="mono">[{b.key_start}, {b.key_end}) · {b.block_size}</td>
                    <td className="num" style={{ textAlign: "right" }}>{b.block_max ?? "— (all masked)"}</td>
                    <td className="num" style={{ textAlign: "right" }}>{b.running_max ?? "—"}</td>
                    <td className="num" style={{ textAlign: "right" }}>{numf(b.alpha_rescale, 5)}</td>
                    <td className="num" style={{ textAlign: "right" }}>{numf(b.block_sum, 5)}</td>
                    <td className="num" style={{ textAlign: "right" }}><b>{numf(b.running_sum, 6)}</b></td>
                    <td className="num" style={{ textAlign: "right" }}>{b.normalization_factor == null ? "undefined (l=0)" : numf(b.normalization_factor, 6)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="small faint" style={{ marginTop: 4 }}>
            output = acc / running_sum after the final block; alpha rescales the previous accumulator when the running max increases. <Info term="online_softmax" />
          </div>
        </>
      )}
    </div>
  );
}

function CostChart({
  cost, metric, selected, onSelect,
}: {
  cost: AnyRec;
  metric: "time" | "logical" | "estimated";
  selected: number | null;
  onSelect: (i: number) => void;
}) {
  const points: AnyRec[] = cost.points || [];
  const series = useMemo(() => {
    const valueOf = (p: AnyRec, backend: "dense" | "tiled" | "optimized"): number | null => {
      if (!p || !p.available) return null;
      if (metric === "time") {
        if (backend === "optimized" && !p.optimized?.verified) return null;
        const v = p[backend]?.timing?.median;
        return typeof v === "number" && Number.isFinite(v) ? v : null;
      }
      if (backend === "optimized") return null;
      const st = p.storage || {};
      if (metric === "logical") {
        const v = backend === "dense" ? st.logical?.dense_peak_logical_bytes : st.logical?.tiled_peak_logical_bytes;
        return typeof v === "number" ? v : null;
      }
      const v = backend === "dense" ? st.estimated?.dense_peak_bytes : st.estimated?.tiled_peak_bytes;
      return typeof v === "number" ? v : null;
    };
    const defs: { id: "dense" | "tiled" | "optimized"; label: string; color: string; dash?: string }[] = [
      { id: "dense", label: "reference dense", color: "#64748b" },
      { id: "tiled", label: "tiled online softmax", color: "#f07a1a" },
      { id: "optimized", label: "optimized (verified)", color: "#2563eb", dash: "4 3" },
    ];
    return defs.map((d) => ({
      ...d,
      values: points.map((p) => valueOf(p, d.id)),
    }));
  }, [points, metric]);
  const allVals = series.flatMap((s) => s.values).filter((v): v is number => v !== null);
  if (points.length === 0) return <div className="small faint">Run a cost sweep to measure points.</div>;
  const W = 640, H = 260, PADL = 64, PADR = 18, PADT = 20, PADB = 46;
  let lo = allVals.length ? Math.min(...allVals) : 0;
  let hi = allVals.length ? Math.max(...allVals) : 1;
  if (lo === hi) { lo = lo === 0 ? 0 : lo * 0.9; hi = hi === 0 ? 1 : hi * 1.1; }
  const span = Math.max(1e-12, hi - lo);
  const x = (i: number) => PADL + (points.length <= 1 ? 0.5 : i / (points.length - 1)) * (W - PADL - PADR);
  const y = (v: number) => H - PADB - ((v - lo) / span) * (H - PADT - PADB);
  const fmt = metric === "time" ? (v: number) => msf(v) : (v: number) => bytesf(v);
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => lo + t * span);
  return (
    <div data-testid="runtime-cost-chart-wrap">
      <div className="rt-legend small">
        {series.map((s) => (
          <span key={s.id}><i className="rt-dot" style={{ background: s.color }} />{s.label}{s.values.every((v) => v === null) ? " (no verified values)" : ""}</span>
        ))}
        <span className="faint">metric: {metric === "time" ? "measured median ms" : metric === "logical" ? "logical shape×dtype bytes" : "estimated peak bytes"}</span>
      </div>
      <svg className="rt-chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Interactive runtime cost chart across sweep values" data-testid="runtime-cost-chart">
        {yTicks.map((tv, i) => (
          <g key={i}>
            <line x1={PADL} y1={y(tv)} x2={W - PADR} y2={y(tv)} stroke="var(--border)" strokeDasharray="2 3" />
            <text x={PADL - 6} y={y(tv) + 3} fontSize="12" textAnchor="end" fill="currentColor" opacity="0.75">{fmt(tv)}</text>
          </g>
        ))}
        <line x1={PADL} y1={H - PADB} x2={W - PADR} y2={H - PADB} stroke="var(--border-strong)" />
        <line x1={PADL} y1={PADT} x2={PADL} y2={H - PADB} stroke="var(--border-strong)" />
        {series.map((s) => {
          const pts = s.values.map((v, i) => (v === null ? null : { x: x(i), y: y(v), i, v })).filter((p): p is { x: number; y: number; i: number; v: number } => p !== null);
          return (
            <g key={s.id}>
              {pts.length > 1 && (
                <polyline fill="none" stroke={s.color} strokeWidth="2" strokeDasharray={s.dash} points={pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ")} />
              )}
              {pts.map((p) => (
                <circle
                  key={`${s.id}-${p.i}`}
                  cx={p.x} cy={p.y} r={selected === p.i ? 5 : 3.5} fill={s.color}
                  stroke={selected === p.i ? "var(--text)" : "none"} strokeWidth="1.5"
                  style={{ cursor: "pointer" }}
                  data-testid={`runtime-cost-point-${s.id}-${p.i}`}
                  onClick={() => onSelect(p.i)}
                >
                  <title>{s.label} · {cost.sweep}={String(points[p.i]?.axis_value)} · {fmt(p.v)}</title>
                </circle>
              ))}
            </g>
          );
        })}
        {points.map((p, i) => (
          <g key={i} onClick={() => onSelect(i)} style={{ cursor: "pointer" }}>
            <rect x={x(i) - 16} y={PADT} width="32" height={H - PADT - PADB} fill="transparent">
              <title>{String(p.axis_value)}: click for details</title>
            </rect>
            <text x={x(i)} y={H - PADB + 14} fontSize="12" textAnchor="middle" fill="currentColor" opacity={selected === i ? 1 : 0.75} fontWeight={selected === i ? 700 : 400}>
              {String(p.axis_value)}
            </text>
          </g>
        ))}
        <text x={W / 2} y={H - 6} fontSize="12" textAnchor="middle" fill="currentColor" opacity="0.7">sweep: {cost.sweep}</text>
      </svg>
    </div>
  );
}

function SpreadPill({ s, bytes = false }: { s: AnyRec | null | undefined; bytes?: boolean }) {
  if (!s || !s.n) return <span className="faint">—</span>;
  return (
    <span title={`min ${numf(s.min, 4)} · median ${numf(s.median, 4)} · max ${numf(s.max, 4)} · n=${s.n}`}>
      {bytes ? bytesf(s.median) : msf(s.median)}
      <span className="faint small"> [{numf(s.min, 3)}–{numf(s.max, 3)}]</span>
    </span>
  );
}

export function RuntimeWorkbench() {
  const [data, setData] = useState<AnyRec | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // profile inputs
  const [prompt, setPrompt] = useState("The capital of France is");
  const [maxNew, setMaxNew] = useState(4);
  const [warmup, setWarmup] = useState(1);
  const [trials, setTrials] = useState(2);
  const [profileTrace, setProfileTrace] = useState(true);
  const [profilePerOp, setProfilePerOp] = useState(true);

  // attention inputs
  const [attnBatch, setAttnBatch] = useState(2);
  const [attnHeads, setAttnHeads] = useState(4);
  const [attnContext, setAttnContext] = useState(13);
  const [attnWidth, setAttnWidth] = useState(64);
  const [attnDtype, setAttnDtype] = useState("float32");
  const [attnMask, setAttnMask] = useState("causal_key_visible");
  const [attnKeyPattern, setAttnKeyPattern] = useState("all");
  const [attnTile, setAttnTile] = useState(5);
  const [attnBlocks, setAttnBlocks] = useState("3,4,6");
  const [attnMaskedRows, setAttnMaskedRows] = useState("2,7");
  const [attnSelectedRow, setAttnSelectedRow] = useState(0);

  // cost inputs
  const [sweep, setSweep] = useState<"batch" | "width" | "context" | "dtype">("context");
  const [costValues, setCostValues] = useState("16,64,128");
  const [costBatch, setCostBatch] = useState(1);
  const [costHeads, setCostHeads] = useState(4);
  const [costContext, setCostContext] = useState(16);
  const [costWidth, setCostWidth] = useState(64);
  const [costDtype, setCostDtype] = useState("float32");
  const [costTile, setCostTile] = useState(7);
  const [costRepeats, setCostRepeats] = useState(3);
  const [costMetric, setCostMetric] = useState<"time" | "logical" | "estimated">("time");
  const [costSelected, setCostSelected] = useState<number | null>(null);

  // precision inputs
  const [precPathId, setPrecPathId] = useState("full_fp32");
  const [precScale, setPrecScale] = useState(1);
  const [precAuto, setPrecAuto] = useState(false);
  const [precSteps, setPrecSteps] = useState(2);
  const [precLr, setPrecLr] = useState(0.01);
  const [precOptimizer, setPrecOptimizer] = useState("adamw");
  const [precInjectStep, setPrecInjectStep] = useState<string>("");
  const [precInjectKind, setPrecInjectKind] = useState("nan");

  const refreshState = useCallback(async () => {
    const d = await api.get<AnyRec>("/runtime/state");
    setData(d);
    return d;
  }, []);

  useEffect(() => {
    refreshState().catch((e) => setError(errText(e)));
  }, [refreshState]);

  const busyRun = useCallback(async (name: string, fn: () => Promise<void>) => {
    setBusy(name);
    setError(null);
    setNotice(null);
    try {
      await fn();
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(null);
    }
  }, []);

  const profile = data?.profile || null;
  const profResult = profile?.result || null;
  const attn = data?.attention_result || data?.attention || null;
  const cost = data?.cost_result || data?.cost || null;
  const prec = data?.precision_result || data?.precision || null;
  const paths: AnyRec[] = data?.precision_paths || [];
  const verifiedPaths = paths.filter((p) => p.verified);
  const selectedPath = paths.find((p) => p.id === precPathId) || null;
  const selectedCostPoint = cost && costSelected != null ? cost.points?.[costSelected] : null;

  useEffect(() => {
    if (paths.length > 0 && !paths.some((p) => p.id === precPathId && p.verified)) {
      const first = verifiedPaths[0];
      if (first) setPrecPathId(first.id);
    }
  }, [paths, precPathId, verifiedPaths]);

  const profileStart = () => busyRun("profile-start", async () => {
    const d = await api.post<AnyRec>("/runtime/profile/start", {
      prompt, max_new_tokens: maxNew, warmup, trials,
      trace_overhead: profileTrace, per_op: profilePerOp,
    });
    setData(d);
    setNotice(`Profile ${d.profile?.id} armed. Run or step to measure; pause/resume excludes user pause time.`);
  });

  const profileStep = () => busyRun("profile-step", async () => {
    const d = await api.post<AnyRec>("/runtime/profile/step", {});
    setData(d);
    setNotice(`Step ${d.step_result?.executed ? "executed" : "skipped"} · status ${d.profile?.status} · phase ${d.profile?.phase}.`);
  });

  const profileRun = () => busyRun("profile-run", async () => {
    const d = await api.post<AnyRec>("/runtime/profile/run", { max_steps: 256 });
    setData(d);
    setNotice(`Profile ${d.run_result?.status}: ${d.run_result?.executed_steps ?? 0} boundary step(s) executed, paused=${String(d.run_result?.paused)}.`);
  });

  const profileRunFromStart = () => busyRun("profile-all", async () => {
    await api.post<AnyRec>("/runtime/profile/start", {
      prompt, max_new_tokens: maxNew, warmup, trials,
      trace_overhead: profileTrace, per_op: profilePerOp,
    });
    const d = await api.post<AnyRec>("/runtime/profile/run", { max_steps: 256 });
    setData(d);
    setNotice(`Profile complete: ${d.profile?.result?.spread?.ttft_ms?.n ?? 0} trial(s), TTFT median ${msf(d.profile?.result?.spread?.ttft_ms?.median)}, ITL median ${msf(d.profile?.result?.spread?.inter_token_latency_ms?.median)}.`);
  });

  const profilePause = () => busyRun("profile-pause", async () => {
    const d = await api.post<AnyRec>("/runtime/profile/pause", {});
    setData(d);
    setNotice("Profile paused before the next operation boundary; pause time is excluded from timings.");
  });

  const profileResume = () => busyRun("profile-resume", async () => {
    const d = await api.post<AnyRec>("/runtime/profile/resume", {});
    setData(d);
    setNotice(`Profile resumed; excluded pause total now ${msf(d.profile?.timing_exclusions?.paused_ms)}.`);
  });

  const profileStop = () => busyRun("profile-stop", async () => {
    const d = await api.post<AnyRec>("/runtime/profile/stop", {});
    setData(d);
    setNotice("Profile stopped.");
  });

  const profileReset = () => busyRun("profile-reset", async () => {
    const d = await api.post<AnyRec>("/runtime/profile/reset", {});
    setData(d);
    setNotice("Profile cleared. Your live session is unchanged.");
  });

  const runAttention = () => busyRun("attention", async () => {
    const body: AnyRec = {
      batch: attnBatch, heads: attnHeads, context: attnContext, width: attnWidth,
      dtype: attnDtype, mask_mode: attnMask, tile_size: attnTile, repeats: 3, seed: 7,
    };
    if (attnBlocks.trim()) {
      const parsed = attnBlocks.split(",").map((x) => x.trim()).filter(Boolean).map((x) => Number(x));
      if (parsed.some((x) => !Number.isInteger(x) || x < 1)) throw new Error("block_sizes must be comma-separated positive integers (or blank)");
      body.block_sizes = parsed;
    }
    if (attnMask === "key_visible" || attnMask === "causal_key_visible") {
      body.key_visible = Array.from({ length: attnBatch }, () =>
        Array.from({ length: attnContext }, (_, j) => (attnKeyPattern === "hide_every_3rd" ? j % 3 !== 0 : true)));
    }
    if (attnMaskedRows.trim()) {
      const parsed = attnMaskedRows.split(",").map((x) => x.trim()).filter(Boolean).map((x) => Number(x));
      if (parsed.some((x) => !Number.isInteger(x) || x < 0)) throw new Error("masked_rows must be comma-separated non-negative integers (or blank)");
      body.masked_rows = parsed;
    }
    const d = await api.post<AnyRec>("/runtime/attention/compare", body);
    setData(d);
    const res = d.attention_result;
    const rows: AnyRec[] = res?.trace_rows || [];
    const firstDefined = rows.findIndex((r) => !r.fully_masked_row);
    setAttnSelectedRow(firstDefined >= 0 ? firstDefined : 0);
    setNotice(`Compared ${res?.blocks?.length ?? 0} block(s) · tiled parity max |Δ| ${numf(res?.parity_tiled_vs_dense?.max_abs_diff, 6)} · masked rows zero ${String(res?.masked_rows_zero_output)} · optimized ${res?.optimized?.verified ? "verified" : (res?.optimized?.reason || "unavailable")}.`);
  });

  const changeSweep = (s: "batch" | "width" | "context" | "dtype") => {
    setSweep(s);
    setCostSelected(null);
    if (s === "batch") setCostValues("1,2,4");
    else if (s === "width") { setCostWidth(64); setCostValues("64,128,256"); }
    else if (s === "context") setCostValues("16,64,128");
    else setCostValues("float32,bfloat16,float16,float64");
  };

  const runCost = () => busyRun("cost", async () => {
    const parts = costValues.split(",").map((x) => x.trim()).filter(Boolean);
    if (parts.length === 0) throw new Error("enter at least one sweep value");
    let values: any[];
    if (sweep === "dtype") values = parts;
    else {
      const nums = parts.map((x) => Number(x));
      if (nums.some((x) => !Number.isInteger(x))) throw new Error("numeric sweep values must be comma-separated integers");
      values = nums;
    }
    const d = await api.post<AnyRec>("/runtime/cost", {
      sweep, values, batch: costBatch, heads: costHeads, context: costContext, width: costWidth,
      dtype: costDtype, seed: 11, tile_size: costTile, mask_mode: "causal", repeats: costRepeats,
    });
    setData(d);
    setCostSelected(0);
    setNotice(`Cost chart computed: ${d.cost_result?.point_count ?? 0} live point(s) on ${d.cost_result?.sweep}.`);
  });

  const runPrecision = () => busyRun("precision", async () => {
    if (!selectedPath?.verified) throw new Error("choose a verified precision path first");
    const body: AnyRec = {
      path_id: precPathId, loss_scale: precScale, auto_loss_scale: precAuto,
      steps: precSteps, lr: precLr, optimizer: precOptimizer,
    };
    if (precInjectStep !== "") {
      body.inject_nonfinite_step = Number(precInjectStep);
      body.inject_nonfinite_kind = precInjectKind;
    }
    const d = await api.post<AnyRec>("/runtime/precision", body);
    setData(d);
    const sum = d.precision_result?.summary || {};
    setNotice(`${precPathId}: ${sum.optimizer_steps_executed ?? 0} optimizer step(s), ${sum.skipped_steps ?? 0} skipped, ${sum.overflow_events ?? 0} overflow event(s), final loss scale ${numf(sum.final_loss_scale, 6)}.`);
  });

  const resetAll = () => busyRun("reset", async () => {
    const d = await api.post<AnyRec>("/runtime/reset", {});
    setData(d);
    setCostSelected(null);
    setNotice("Volatile runtime results cleared; precision path verification kept.");
  });

  const bindingText = data ? `workspace ${digest(data.workspace_id, 14)} · model_revision ${data.model_revision} · ${data.model_id || "no model"} · ${data.model_state}` : "not loaded";

  return (
    <Card
      title="Measure memory, precision and execution cost"
      info="runtime_profile"
      hint="opt-in stepped CPU profiling · live cost chart · verified mixed precision"
    >
      <div className="rt-workbench" data-testid="runtime-workbench">
        <div className="rt-bind">
          <span className="small"><b>Bound to</b> {bindingText}</span>
          <span className="spacer" />
          <span className="small faint" data-testid="runtime-threads">
            threads {data?.thread_settings?.torch_intra_op_threads ?? "—"} intra / {data?.thread_settings?.torch_interop_threads ?? "—"} inter
            {data?.thread_settings?.LAB_THREADS_env ? ` · LAB_THREADS=${data.thread_settings.LAB_THREADS_env}` : ""} · torch {data?.thread_settings?.torch_version || "—"}
          </span>
          <button type="button" className="btn sm" onClick={() => busyRun("refresh", async () => { await refreshState(); setNotice("Refreshed runtime state."); })} disabled={!!busy} data-testid="runtime-refresh">Refresh</button>
          <button type="button" className="btn sm ghost" onClick={resetAll} disabled={!!busy} data-testid="runtime-reset">Reset runtime results</button>
        </div>
        {data?.invalidated && (
          <div className="rt-banner warn small">
            Last volatile runtime results invalidated: <b>{data.invalidated.reason}</b> — {data.invalidated.note}
          </div>
        )}
        {notice && <div className="rt-banner ok small" data-testid="runtime-notice">{notice}</div>}
        <ErrorBox error={error} />

        {/* ---------------------------------------------------------- profile */}
        <section className="rt-panel" data-testid="runtime-profile-panel">
          <div className="label-row" style={{ justifyContent: "space-between" }}>
            <span className="label">1 · Optional per-operation CPU profiling <Info term="runtime_profile" /></span>
            <span className="small faint">{profile ? <>status <b data-testid="runtime-profile-status">{profile.status}</b> · phase {profile.phase} · paused {String(profile.paused)} · steps {profile.steps_executed}</> : "no profile yet"}</span>
          </div>
          <div className="rt-controls">
            <Field label="Prompt (≤512 chars, ≤64 tokens)">
              <input className="input" value={prompt} maxLength={512} onChange={(e) => setPrompt(e.target.value)} data-testid="runtime-profile-prompt" style={{ minWidth: "min(240px, 100%)" }} />
            </Field>
            <Field label="Max new tokens (1–32)">
              <input className="input num" type="number" min={1} max={32} value={maxNew} onChange={(e) => setMaxNew(Math.max(1, Math.min(32, Math.round(Number(e.target.value) || 1))))} data-testid="runtime-profile-maxnew" style={{ width: 76 }} />
            </Field>
            <Field label="Warmup (0–3)">
              <input className="input num" type="number" min={0} max={3} value={warmup} onChange={(e) => setWarmup(Math.max(0, Math.min(3, Math.round(Number(e.target.value) || 0))))} data-testid="runtime-profile-warmup" style={{ width: 70 }} />
            </Field>
            <Field label="Trials (1–5)">
              <input className="input num" type="number" min={1} max={5} value={trials} onChange={(e) => setTrials(Math.max(1, Math.min(5, Math.round(Number(e.target.value) || 1))))} data-testid="runtime-profile-trials" style={{ width: 66 }} />
            </Field>
            <Check label="measure trace overhead" checked={profileTrace} onChange={setProfileTrace} />
            <Check label="per-operation timing" checked={profilePerOp} onChange={setProfilePerOp} />
          </div>
          <div className="rt-controls" style={{ marginTop: 6 }}>
            <button type="button" className="btn primary sm" onClick={profileRunFromStart} disabled={!!busy} data-testid="runtime-profile-run">{busy === "profile-all" ? "profiling…" : "Profile (start + run)"}</button>
            <button type="button" className="btn sm" onClick={profileStart} disabled={!!busy} data-testid="runtime-profile-start">Arm only</button>
            <button type="button" className="btn sm" onClick={profileStep} disabled={!!busy} data-testid="runtime-profile-step">Step boundary</button>
            <button type="button" className="btn sm" onClick={profilePause} disabled={!!busy} data-testid="runtime-profile-pause">Pause</button>
            <button type="button" className="btn sm" onClick={profileResume} disabled={!!busy} data-testid="runtime-profile-resume">Resume</button>
            <button type="button" className="btn sm" onClick={profileStop} disabled={!!busy} data-testid="runtime-profile-stop">Stop</button>
            <button type="button" className="btn sm ghost" onClick={profileReset} disabled={!!busy} data-testid="runtime-profile-reset">Clear profile</button>
          </div>
          {profile && (
            <div className="small" style={{ marginTop: 6 }}>
              profile <b>{profile.id}</b> · config: greedy, max_new {profile.config?.max_new_tokens}, warmup {profile.config?.warmup}, trials {profile.config?.trials} · prompt tokens {profile.config?.prompt_token_count}
              {" · "}measured work <b>{msf(profile.timing_exclusions?.measured_work_ms)}</b> · excluded pause <b>{msf(profile.timing_exclusions?.paused_ms)}</b> ({profile.timing_exclusions?.pause_intervals ?? 0} interval(s)) · excluded inter-call gap <b>{msf(profile.timing_exclusions?.idle_gap_ms)}</b> · wall elapsed {msf(profile.timing_exclusions?.wall_elapsed_ms ?? (profile.result?.timing_exclusions?.wall_elapsed_ms))}
              <div className="faint">timings exclude user pause and gaps between calls; each operation is timed locally on CPU. <Info term="time_to_first_token" /> <Info term="inter_token_latency" /></div>
            </div>
          )}
          {profResult && (
            <div style={{ marginTop: 8 }}>
              <div className="label">Repeated trial spread (measured wall-clock ms, per-operation local timing)</div>
              <SpreadTable spread={profResult.spread} />
              <div className="small faint" style={{ marginTop: 4 }}>
                raw per-trial values and spreads; no hardcoded speed claims — every number was measured on this CPU with {profResult.thread_settings?.torch_intra_op_threads} threads.
              </div>
              <div style={{ overflowX: "auto", marginTop: 6 }}>
                <table className="t small">
                  <thead>
                    <tr><th>trial</th><th>stop</th><th style={{ textAlign: "right" }}>warmup ms</th><th style={{ textAlign: "right" }}>prefill ms</th><th style={{ textAlign: "right" }}>TTFT ms</th><th style={{ textAlign: "right" }}>sample first ms</th><th style={{ textAlign: "right" }}>tokens</th><th style={{ textAlign: "right" }}>cache slots / bytes</th><th>generated text</th></tr>
                  </thead>
                  <tbody>
                    {(profResult.trials || []).map((t: AnyRec) => (
                      <tr key={t.index}>
                        <td className="num">{t.index}</td><td>{t.stop_reason}</td>
                        <td className="num" style={{ textAlign: "right" }}>{(t.warmup_ms || []).map((x: number) => numf(x, 3)).join(", ") || "—"}</td>
                        <td className="num" style={{ textAlign: "right" }}>{numf(t.prefill_ms, 4)}</td>
                        <td className="num" style={{ textAlign: "right" }}><b>{numf(t.ttft_ms, 4)}</b></td>
                        <td className="num" style={{ textAlign: "right" }}>{numf(t.sample_first_ms, 4)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{t.token_count}</td>
                        <td className="num" style={{ textAlign: "right" }}>{t.cache_slots ?? "—"} / {bytesf(t.cache_bytes)}</td>
                        <td className="mono rt-mono">{t.generated_text || ""}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {profResult.trials?.[0]?.tokens?.length > 0 && (
                <details style={{ marginTop: 6 }}>
                  <summary className="small">per-token measurements (decode forward, sampler, ITL)</summary>
                  <div style={{ overflowX: "auto" }}>
                    <table className="t small">
                      <thead><tr><th>trial</th><th>#</th><th>phase</th><th>token</th><th style={{ textAlign: "right" }}>forward ms</th><th style={{ textAlign: "right" }}>sample ms</th><th style={{ textAlign: "right" }}>ITL ms</th></tr></thead>
                      <tbody>
                        {(profResult.trials || []).flatMap((t: AnyRec) => (t.tokens || []).map((tk: AnyRec) => (
                          <tr key={`${t.index}-${tk.token_index}`}>
                            <td>{t.index}</td><td>{tk.token_index}</td><td>{tk.phase}</td>
                            <td className="mono">#{tk.token_id} “{(tk.text || "").replace(/\n/g, "⏎")}”</td>
                            <td className="num" style={{ textAlign: "right" }}>{numf(tk.decode_forward_ms ?? tk.prefill_ms, 4)}</td>
                            <td className="num" style={{ textAlign: "right" }}>{numf(tk.sample_ms, 4)}</td>
                            <td className="num" style={{ textAlign: "right" }}>{numf(tk.inter_token_latency_ms ?? tk.ttft_ms, 4)}</td>
                          </tr>
                        )))}
                      </tbody>
                    </table>
                  </div>
                </details>
              )}
              <div className="rt-grid2" style={{ marginTop: 8 }}>
                <div><TraceOverhead trace={profResult.trace_overhead} /></div>
                <div className="small">
                  <b>Thread settings</b><br />
                  intra-op {profResult.thread_settings?.torch_intra_op_threads} · inter-op {profResult.thread_settings?.torch_interop_threads} · LAB_THREADS={String(profResult.thread_settings?.LAB_THREADS_env)} · {profResult.thread_settings?.cpu_count} CPUs · torch {profResult.thread_settings?.torch_version}
                  <div className="faint" style={{ marginTop: 4 }}>{profResult.repeated_trial_spread?.note}</div>
                </div>
              </div>
              <div style={{ marginTop: 10 }}><PerOpTable perOp={profResult.per_op} /></div>
              <div style={{ marginTop: 10 }}><StorageTable storage={profResult.storage} /></div>
              <details className="small" style={{ marginTop: 6 }}>
                <summary>labels, unobservable values and formulas</summary>
                <div className="rt-kv-list">
                  {(profResult.unobservable || []).map((u: string, i: number) => <div key={i}>• {u}</div>)}
                  {Object.entries(profResult.labels || {}).map(([k, v]: any) => <div key={k}><b>{k}</b>: {v}</div>)}
                </div>
              </details>
            </div>
          )}
        </section>

        {/* -------------------------------------------------------- attention */}
        <section className="rt-panel" data-testid="runtime-attention-panel">
          <div className="label-row" style={{ justifyContent: "space-between" }}>
            <span className="label">2 · Attention: reference dense vs tiled online softmax vs verified optimized backend <Info term="online_softmax" /></span>
            <span className="small faint">{attn ? <>verified <b>{String(attn.verified)}</b> · {attn.config?.context} tokens · {attn.config?.dtype}</> : "not run"}</span>
          </div>
          <div className="rt-controls">
            <Field label="batch (1–4)"><input className="input num" type="number" min={1} max={4} value={attnBatch} onChange={(e) => setAttnBatch(Math.max(1, Math.min(4, Math.round(Number(e.target.value) || 1))))} data-testid="runtime-attn-batch" style={{ width: 64 }} /></Field>
            <Field label="heads (1–8)"><input className="input num" type="number" min={1} max={8} value={attnHeads} onChange={(e) => setAttnHeads(Math.max(1, Math.min(8, Math.round(Number(e.target.value) || 1))))} data-testid="runtime-attn-heads" style={{ width: 64 }} /></Field>
            <Field label="context (1–256)"><input className="input num" type="number" min={1} max={256} value={attnContext} onChange={(e) => setAttnContext(Math.max(1, Math.min(256, Math.round(Number(e.target.value) || 1))))} data-testid="runtime-attn-context" style={{ width: 72 }} /></Field>
            <Field label="width (hidden = heads × head_dim)"><input className="input num" type="number" min={8} max={512} step={1} value={attnWidth} onChange={(e) => setAttnWidth(Math.max(8, Math.min(512, Math.round(Number(e.target.value) || 8))))} data-testid="runtime-attn-width" style={{ width: 80 }} /></Field>
            <Field label="dtype">
              <select className="input" value={attnDtype} onChange={(e) => setAttnDtype(e.target.value)} data-testid="runtime-attn-dtype">
                <option value="float32">float32</option><option value="float64">float64</option>
                <option value="bfloat16">bfloat16</option><option value="float16">float16</option>
              </select>
            </Field>
            <Field label="mask">
              <select className="input" value={attnMask} onChange={(e) => setAttnMask(e.target.value)} data-testid="runtime-attn-mask">
                <option value="none">none</option><option value="causal">causal</option>
                <option value="key_visible">key_visible</option><option value="causal_key_visible">causal + key_visible</option>
              </select>
            </Field>
            <Field label="key_visible rows">
              <select className="input" value={attnKeyPattern} onChange={(e) => setAttnKeyPattern(e.target.value)} data-testid="runtime-attn-keypattern" disabled={!attnMask.includes("key_visible")}>
                <option value="all">all keys visible</option><option value="hide_every_3rd">hide every 3rd key</option>
              </select>
            </Field>
            <Field label="tile_size (uneven final block allowed)"><input className="input num" type="number" min={1} max={64} value={attnTile} onChange={(e) => setAttnTile(Math.max(1, Math.min(64, Math.round(Number(e.target.value) || 1))))} data-testid="runtime-attn-tile" style={{ width: 72 }} /></Field>
            <Field label="block_sizes (optional, sums to context)"><input className="input" value={attnBlocks} onChange={(e) => setAttnBlocks(e.target.value)} data-testid="runtime-attn-blocks" style={{ width: 110 }} /></Field>
            <Field label="fully masked query rows"><input className="input" value={attnMaskedRows} onChange={(e) => setAttnMaskedRows(e.target.value)} data-testid="runtime-attn-masked" style={{ width: 90 }} /></Field>
          </div>
          <div className="rt-controls" style={{ marginTop: 6 }}>
            <button type="button" className="btn primary sm" onClick={runAttention} disabled={!!busy} data-testid="runtime-attn-run">{busy === "attention" ? "comparing…" : "Compare attention paths"}</button>
            <span className="small faint">reference dense = softmax after masking in the requested dtype; tiled = online softmax over the listed key blocks; optimized = F.scaled_dot_product_attention verified against dense.</span>
          </div>
          {attn && (
            <div style={{ marginTop: 8 }}>
              <div className="rt-banners" data-testid="runtime-attn-status">
                <Pill tone={attn.parity_tiled_vs_dense?.allclose ? "ok" : "warn"} testid="runtime-attn-parity-pill">
                  tiled↔dense max |Δ| {numf(attn.parity_tiled_vs_dense?.max_abs_diff, 6)} · allclose {String(attn.parity_tiled_vs_dense?.allclose)}
                </Pill>
                <Pill tone={attn.masked_rows_zero_output ? "ok" : "warn"}>fully masked rows zero {String(attn.masked_rows_zero_output)} ({attn.mask?.fully_masked_row_count} rows)</Pill>
                <Pill tone={attn.optimized?.verified ? "ok" : "warn"}>optimized {attn.optimized?.verified ? "verified" : `unavailable: ${attn.optimized?.reason || "unknown"}`}</Pill>
                <Pill>{attn.blocks?.length} block(s): {(attn.blocks || []).map((b: AnyRec) => b.block_size).join(", ")}</Pill>
                <Pill>tolerance {attn.config?.dtype}: atol {attn.dtype_tolerance?.atol} / rtol {attn.dtype_tolerance?.rtol}</Pill>
              </div>
              <div style={{ overflowX: "auto", marginTop: 6 }}>
                <table className="t small" data-testid="runtime-attn-timings">
                  <thead><tr><th>backend</th><th>status</th><th style={{ textAlign: "right" }}>median ms (min–max)</th><th style={{ textAlign: "right" }}>max |Δ| vs dense</th><th>allclose / finite</th><th>masked rows all zero</th><th>note</th></tr></thead>
                  <tbody>
                    <tr>
                      <td><b>reference dense</b></td><td><Pill tone="ok">authoritative</Pill></td>
                      <td className="num" style={{ textAlign: "right" }}><SpreadPill s={attn.dense?.timing} /></td>
                      <td className="num" style={{ textAlign: "right" }}>0</td><td>—</td>
                      <td>{String(attn.masked_rows_detail?.dense?.masked_rows_all_zero)}</td><td>softmax(masked scores) with NaN→0 for all-masked rows</td>
                    </tr>
                    <tr>
                      <td><b>tiled online softmax</b></td><td><Pill tone={attn.tiled?.verified ? "ok" : "warn"}>{attn.tiled?.verified ? "parity verified" : "parity check failed"}</Pill></td>
                      <td className="num" style={{ textAlign: "right" }}><SpreadPill s={attn.tiled?.timing} /></td>
                      <td className="num" style={{ textAlign: "right" }}>{numf(attn.parity_tiled_vs_dense?.max_abs_diff, 6)}</td>
                      <td>{String(attn.parity_tiled_vs_dense?.allclose)} / {String(attn.parity_tiled_vs_dense?.all_finite)}</td>
                      <td>{String(attn.masked_rows_detail?.tiled?.masked_rows_all_zero)}</td>
                      <td>accumulator {attn.tiled?.accumulator_dtype || "—"} · running m/l/alpha shown below</td>
                    </tr>
                    <tr>
                      <td><b>optimized backend</b></td><td><Pill tone={attn.optimized?.verified ? "ok" : "warn"}>{attn.optimized?.verified ? "verified" : `not exposed (${attn.optimized?.reason || "unavailable"})`}</Pill></td>
                      <td className="num" style={{ textAlign: "right" }}>{attn.optimized?.verified ? <SpreadPill s={attn.optimized?.timing} /> : "—"}</td>
                      <td className="num" style={{ textAlign: "right" }}>{numf(attn.optimized?.parity_vs_dense?.max_abs_diff, 6)}</td>
                      <td>{attn.optimized?.available ? `${String(attn.optimized?.parity_vs_dense?.allclose)} / ${String(attn.optimized?.parity_vs_dense?.all_finite)}` : "—"}</td>
                      <td>{attn.optimized?.available ? String(attn.optimized?.masked_rows?.masked_rows_all_zero) : "—"}</td>
                      <td>{attn.optimized?.backend || "torch SDPA"}{attn.optimized?.error ? ` · ${attn.optimized.error}` : ""}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
              <div className="small" style={{ marginTop: 4 }}>
                mask: {attn.mask?.mask_mode} · allowed {attn.mask?.allowed_entries}/{attn.mask?.total_entries} entries · fully masked rows [{attn.mask?.fully_masked_rows?.map((r: AnyRec) => `b${r.batch}q${r.query}`).join(", ") || "none"}] · storage logical dense peak {bytesf(attn.storage?.estimated?.dense_peak_bytes)} / tiled {bytesf(attn.storage?.estimated?.tiled_peak_bytes)} · measured tensors {Object.entries(attn.storage?.measured_tensors || {}).map(([k, v]: any) => `${k} ${bytesf(v)}`).join(", ")}
              </div>
              <div style={{ marginTop: 10 }}>
                <AttentionTraceTable rows={attn.trace_rows || []} selected={attnSelectedRow} onSelect={setAttnSelectedRow} blocks={attn.blocks || []} />
              </div>
            </div>
          )}
        </section>

        {/* ------------------------------------------------------------- cost */}
        <section className="rt-panel" data-testid="runtime-cost-panel">
          <div className="label-row" style={{ justifyContent: "space-between" }}>
            <span className="label">3 · Interactive cost chart for batch, width, context and dtype</span>
            <span className="small faint">{cost ? <>sweep {cost.sweep} · {cost.point_count} point(s) · threads {cost.thread_settings?.torch_intra_op_threads}</> : "not measured"}</span>
          </div>
          <div className="rt-controls">
            <Seg
              label="Sweep"
              value={sweep}
              onChange={(v) => changeSweep(v as any)}
              options={[{ v: "batch", l: "batch" }, { v: "width", l: "width" }, { v: "context", l: "context" }, { v: "dtype", l: "dtype" }]}
            />
            <Field label="values (comma-separated, unique)"><input className="input" value={costValues} onChange={(e) => setCostValues(e.target.value)} data-testid="runtime-cost-values" style={{ width: 210 }} /></Field>
            <Field label="batch"><input className="input num" type="number" min={1} max={8} value={costBatch} onChange={(e) => setCostBatch(Math.max(1, Math.min(8, Math.round(Number(e.target.value) || 1))))} style={{ width: 62 }} /></Field>
            <Field label="heads"><input className="input num" type="number" min={1} max={8} value={costHeads} onChange={(e) => setCostHeads(Math.max(1, Math.min(8, Math.round(Number(e.target.value) || 1))))} style={{ width: 62 }} /></Field>
            <Field label="width"><input className="input num" type="number" min={8} max={512} value={costWidth} onChange={(e) => setCostWidth(Math.max(8, Math.min(512, Math.round(Number(e.target.value) || 8))))} style={{ width: 72 }} /></Field>
            <Field label="context"><input className="input num" type="number" min={1} max={256} value={costContext} onChange={(e) => setCostContext(Math.max(1, Math.min(256, Math.round(Number(e.target.value) || 1))))} style={{ width: 72 }} /></Field>
            <Field label="dtype">
              <select className="input" value={costDtype} onChange={(e) => setCostDtype(e.target.value)} data-testid="runtime-cost-dtype">
                <option value="float32">float32</option><option value="float64">float64</option>
                <option value="bfloat16">bfloat16</option><option value="float16">float16</option>
              </select>
            </Field>
            <Field label="tile_size"><input className="input num" type="number" min={1} max={64} value={costTile} onChange={(e) => setCostTile(Math.max(1, Math.min(64, Math.round(Number(e.target.value) || 1))))} style={{ width: 66 }} /></Field>
            <Field label="repeats (1–5)"><input className="input num" type="number" min={1} max={5} value={costRepeats} onChange={(e) => setCostRepeats(Math.max(1, Math.min(5, Math.round(Number(e.target.value) || 1))))} data-testid="runtime-cost-repeats" style={{ width: 66 }} /></Field>
            <button type="button" className="btn primary sm" onClick={runCost} disabled={!!busy} data-testid="runtime-cost-run">{busy === "cost" ? "measuring…" : "Measure sweep"}</button>
          </div>
          <div className="small faint" style={{ marginTop: 4 }}>
            Every point runs real Q/K/V generation, reference dense attention, tiled online softmax and (when verified) the optimized backend on this
            workspace model's CPU threads. Times are measured wall-clock medians; logical/estimated bytes are shape×dtype formulas, measured tensor bytes are live storages.
          </div>
          {cost && (
            <div style={{ marginTop: 8 }}>
              <div className="rt-controls" style={{ marginBottom: 4 }}>
                <Seg
                  label="Chart metric"
                  value={costMetric}
                  onChange={(v) => setCostMetric(v as any)}
                  options={[{ v: "time", l: "measured time (ms)" }, { v: "logical", l: "logical peak bytes" }, { v: "estimated", l: "estimated peak bytes" }]}
                />
                <span className="small faint">click any point to inspect it below</span>
              </div>
              <CostChart cost={cost} metric={costMetric} selected={costSelected} onSelect={setCostSelected} />
              {selectedCostPoint && (
                <div className="rt-banner small" data-testid="runtime-cost-selected">
                  selected {cost.sweep} = <b>{String(selectedCostPoint.axis_value)}</b> · config batch {selectedCostPoint.config?.batch}, width {selectedCostPoint.config?.width}, context {selectedCostPoint.config?.context}, dtype {selectedCostPoint.config?.dtype} ·{" "}
                  dense <SpreadPill s={selectedCostPoint.dense?.timing} /> · tiled <SpreadPill s={selectedCostPoint.tiled?.timing} /> · optimized{" "}
                  {selectedCostPoint.optimized?.verified ? <SpreadPill s={selectedCostPoint.optimized?.timing} /> : `not verified (${selectedCostPoint.optimized?.reason || "unavailable"})`} · parity max |Δ| {numf(selectedCostPoint.parity_tiled_vs_dense?.max_abs_diff, 6)} · logical peaks dense {bytesf(selectedCostPoint.storage?.logical?.dense_peak_logical_bytes)} / tiled {bytesf(selectedCostPoint.storage?.logical?.tiled_peak_logical_bytes)}
                </div>
              )}
              <div style={{ overflowX: "auto", marginTop: 6 }}>
                <table className="t small" data-testid="runtime-cost-table">
                  <thead>
                    <tr>
                      <th>{cost.sweep}</th><th>config (b × width × context · dtype)</th><th>status</th>
                      <th style={{ textAlign: "right" }}>dense median ms (min–max)</th>
                      <th style={{ textAlign: "right" }}>tiled median ms (min–max)</th>
                      <th style={{ textAlign: "right" }}>optimized median ms</th>
                      <th style={{ textAlign: "right" }}>tiled parity max |Δ|</th>
                      <th>allclose / verified</th>
                      <th style={{ textAlign: "right" }}>logical dense / tiled peak</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(cost.points || []).map((p: AnyRec, i: number) => (
                      <tr key={`${p.axis_value}-${i}`} className={costSelected === i ? "rt-row-sel" : undefined} onClick={() => setCostSelected(i)} style={{ cursor: "pointer" }} data-testid={`runtime-cost-row-${i}`}>
                        <td><b>{String(p.axis_value)}</b></td>
                        <td className="mono rt-mono">{p.config?.batch}×{p.config?.width}×{p.config?.context} · {p.config?.dtype}</td>
                        <td>{p.available ? <Pill tone={p.verified ? "ok" : "warn"}>{p.verified ? "verified" : (p.reason || "parity issue")}</Pill> : <Pill tone="warn">{p.reason || "unavailable"}</Pill>}</td>
                        <td className="num" style={{ textAlign: "right" }}>{p.available ? <SpreadPill s={p.dense?.timing} /> : "—"}</td>
                        <td className="num" style={{ textAlign: "right" }}>{p.available ? <SpreadPill s={p.tiled?.timing} /> : "—"}</td>
                        <td className="num" style={{ textAlign: "right" }}>{p.optimized?.verified ? <SpreadPill s={p.optimized?.timing} /> : <span className="faint">{p.available ? (p.optimized?.reason || "unavailable") : "—"}</span>}</td>
                        <td className="num" style={{ textAlign: "right" }}>{numf(p.parity_tiled_vs_dense?.max_abs_diff, 6)}</td>
                        <td>{String(p.parity_tiled_vs_dense?.allclose)} / {String(p.verified)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{bytesf(p.storage?.logical?.dense_peak_logical_bytes)} / {bytesf(p.storage?.logical?.tiled_peak_logical_bytes)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>
                dtype verification: {(cost.availability?.dtypes ? Object.entries(cost.availability.dtypes) : []).map(([k, v]: any) => `${k}:${v.verified ? "verified" : v.reason}`).join(" · ")} · optimized backend {cost.availability?.optimized_backend?.backend} ({cost.availability?.optimized_backend?.present ? "present" : "absent"}) · results bound to model_revision {cost.model_revision}. <Info term="mixed_precision" />
              </div>
            </div>
          )}
        </section>

        {/* -------------------------------------------------------- precision */}
        <section className="rt-panel" data-testid="runtime-precision-panel">
          <div className="label-row" style={{ justifyContent: "space-between" }}>
            <span className="label">4 · Mixed precision, loss scaling and overflow handling · verified paths only <Info term="mixed_precision" /></span>
            <span className="small faint">{verifiedPaths.length} verified / {paths.length} path(s)</span>
          </div>
          <div className="small faint" style={{ marginBottom: 6 }}>
            Each path is verified with a real forward/backward on cloned slices of active model weights (fp32 master weights for low-precision compute);
            controls for mixed precision, <Info term="loss_scaling" /> and <Info term="overflow_handling" /> are enabled only for verified paths.
            The active workspace model is never modified.
          </div>
          <div style={{ overflowX: "auto" }}>
            <table className="t small" data-testid="runtime-precision-paths">
              <thead><tr><th>path</th><th>label</th><th>dtype</th><th>mixed</th><th>verified</th><th>loss scaling</th><th>overflow handling</th><th>parity max |Δ| (tol)</th><th>reason</th></tr></thead>
              <tbody>
                {paths.map((p: AnyRec) => (
                  <tr key={p.id} data-testid={`runtime-path-${p.id}`}>
                    <td className="mono">{p.id}</td><td>{p.label}</td><td>{p.dtype}</td><td>{String(p.mixed_precision)}</td>
                    <td><Pill tone={p.verified ? "ok" : "warn"}>{p.verified ? "verified" : "unverified"}</Pill></td>
                    <td>{p.loss_scaling_verified ? <Pill tone="ok">verified</Pill> : <Pill tone="warn">not offered</Pill>}</td>
                    <td>{p.overflow_handling_verified ? <Pill tone="ok">verified</Pill> : <Pill tone="warn">not offered</Pill>}</td>
                    <td className="num">{numf(p.checks?.logits_parity_vs_fp32?.max_abs_diff, 6)} ({p.tolerance?.atol}/{p.tolerance?.rtol})</td>
                    <td className="small">{p.reason}{p.error ? ` · ${p.error}` : ""}</td>
                  </tr>
                ))}
                {paths.length === 0 && <tr><td colSpan={9} className="faint">Load a model to verify precision paths.</td></tr>}
              </tbody>
            </table>
          </div>
          <div className="rt-controls" style={{ marginTop: 8 }}>
            <Field label="Verified path">
              <select className="input" value={precPathId} onChange={(e) => setPrecPathId(e.target.value)} data-testid="runtime-precision-path">
                {paths.map((p: AnyRec) => (
                  <option key={p.id} value={p.id} disabled={!p.verified}>{p.id} · {p.dtype}{p.verified ? "" : ` (unverified: ${p.reason})`}</option>
                ))}
              </select>
            </Field>
            <Field label="loss scale (1–65536)">
              <input className="input num" type="number" min={1} max={65536} step={1} value={precScale} disabled={!selectedPath?.loss_scaling_verified} onChange={(e) => setPrecScale(Math.max(1, Math.min(65536, Number(e.target.value) || 1)))} data-testid="runtime-precision-scale" style={{ width: 90 }} />
            </Field>
            {selectedPath?.loss_scaling_verified ? (
              <Check label="auto grow/backoff" checked={precAuto} onChange={setPrecAuto} />
            ) : (
              <span className="small faint">auto scaling not offered (path unverified)</span>
            )}
            <Field label="steps (1–4)"><input className="input num" type="number" min={1} max={4} value={precSteps} onChange={(e) => { const n = Math.max(1, Math.min(4, Math.round(Number(e.target.value) || 1))); setPrecSteps(n); if (precInjectStep !== "" && Number(precInjectStep) >= n) setPrecInjectStep(""); }} data-testid="runtime-precision-steps" style={{ width: 64 }} /></Field>
            <Field label="lr (1e-6–0.5)"><input className="input num" type="number" min={0.000001} max={0.5} step={0.001} value={precLr} onChange={(e) => setPrecLr(Number(e.target.value) || 0.01)} data-testid="runtime-precision-lr" style={{ width: 82 }} /></Field>
            <Field label="optimizer">
              <select className="input" value={precOptimizer} onChange={(e) => setPrecOptimizer(e.target.value)} data-testid="runtime-precision-optimizer">
                <option value="adamw">adamw</option><option value="sgd">sgd</option>
              </select>
            </Field>
            {selectedPath?.overflow_handling_verified ? (
              <>
                <Field label="diagnostic non-finite step">
                  <select className="input" value={precInjectStep} onChange={(e) => setPrecInjectStep(e.target.value)} data-testid="runtime-precision-inject-step">
                    <option value="">none (real gradients)</option>
                    {Array.from({ length: precSteps }, (_, i) => <option key={i} value={String(i)}>inject on step {i}</option>)}
                  </select>
                </Field>
                <Field label="inject kind">
                  <select className="input" value={precInjectKind} onChange={(e) => setPrecInjectKind(e.target.value)} disabled={precInjectStep === ""} data-testid="runtime-precision-inject-kind">
                    <option value="nan">NaN</option><option value="inf">Inf</option>
                  </select>
                </Field>
              </>
            ) : (
              <span className="small faint">overflow handling controls not offered (path unverified)</span>
            )}
            <button type="button" className="btn primary sm" onClick={runPrecision} disabled={!!busy || !selectedPath?.verified} data-testid="runtime-precision-run">{busy === "precision" ? "running…" : "Run precision experiment"}</button>
          </div>
          {!selectedPath?.loss_scaling_verified && (
            <div className="small warn" style={{ marginTop: 4 }}>Loss scaling and auto scale controls are disabled until the selected path is verified for loss scaling.</div>
          )}
          {prec && (
            <div style={{ marginTop: 8 }} data-testid="runtime-precision-result">
              <div className="rt-banners" data-testid="runtime-precision-summary">
                <Pill tone="ok">path {prec.summary?.path_id} · {prec.summary?.method} · verified</Pill>
                <Pill>optimizer steps {prec.summary?.optimizer_steps_executed} / {prec.summary?.steps}</Pill>
                <Pill tone={prec.summary?.skipped_steps ? "warn" : "ok"}>skipped {prec.summary?.skipped_steps} · overflows {prec.summary?.overflow_events}</Pill>
                <Pill>final loss scale {numf(prec.summary?.final_loss_scale, 6)}</Pill>
                <Pill>probe params measured {bytesf(prec.summary?.probe_parameter_bytes_measured)}</Pill>
                <Pill>optimizer state measured {bytesf(prec.summary?.optimizer_measured_state_bytes)}</Pill>
                <Pill tone={prec.summary?.params_changed ? "ok" : "warn"}>params changed {String(prec.summary?.params_changed)}</Pill>
                <Pill>digest {digest(prec.summary?.initial_param_digest, 10)} → {digest(prec.summary?.final_param_digest, 10)}</Pill>
              </div>
              <div style={{ overflowX: "auto", marginTop: 6 }}>
                <table className="t small" data-testid="runtime-precision-steps-table">
                  <thead>
                    <tr>
                      <th>step</th><th style={{ textAlign: "right" }}>loss</th><th style={{ textAlign: "right" }}>scale before → after</th>
                      <th style={{ textAlign: "right" }}>scaled / unscaled nonfinite grads</th><th>overflow</th><th>action</th>
                      <th>param changed</th><th>diagnostic</th><th style={{ textAlign: "right" }}>grad norm (finite parts)</th>
                      <th style={{ textAlign: "right" }}>fwd+bwd ms</th><th style={{ textAlign: "right" }}>opt state bytes</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(prec.steps || []).map((s: AnyRec) => (
                      <tr key={s.step}>
                        <td>{s.step}</td><td className="num" style={{ textAlign: "right" }}>{numf(s.loss, 6)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{numf(s.loss_scale_before, 6)} → {numf(s.loss_scale_after, 6)} ({s.scale_action})</td>
                        <td className="num" style={{ textAlign: "right" }}>{s.scaled_grad_nonfinite_count} / {s.unscaled_grad_nonfinite_count}</td>
                        <td>{s.overflow_detected ? <Pill tone="warn">detected</Pill> : <Pill tone="ok">none</Pill>}</td>
                        <td>{s.action}</td><td>{String(s.param_changed)}</td>
                        <td>{s.injected_nonfinite_diagnostic ? `injected ${s.injected_kind} (diagnostic)` : "—"}</td>
                        <td className="num" style={{ textAlign: "right" }}>{numf(s.grad_norm_unscaled_finite_parts, 5)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{numf(s.forward_backward_ms, 4)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{bytesf(s.optimizer_state_measured_bytes)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>
                probe sources {prec.probe?.source_tensors?.join(", ")} · shapes {JSON.stringify(prec.probe?.w1_shape)} / {JSON.stringify(prec.probe?.w2_shape)} · {prec.probe?.note || ""}.
                Overflow skips the optimizer step (parameter digests unchanged on skipped steps), backs off loss scale, and real updates run only on cloned probe parameters. See <Info term="loss_scaling" /> and <Info term="overflow_handling" />.
                <details><summary>formulas, labels and unobservable values</summary><div className="rt-kv-list">{Object.entries(prec.formulas || {}).map(([k, v]: any) => <div key={k}><b>{k}</b>: {v}</div>)}<div><b>unobservable</b>: {(prec.summary?.unobservable || []).join("; ")}</div></div></details>
              </div>
            </div>
          )}
        </section>

        <ParallelWorkbench data={data} onData={setData} />

        <div className="rt-banner small faint">
          <b>How to read these numbers:</b> authoritative math runs in Python/PyTorch on this workspace model; timings are measured wall-clock values
          that exclude user pause/idle gaps; logical bytes count elements×bytes, estimated bytes use explicit shape formulas and are not allocator
          measurements. Displayed profile/chart/attention/precision results are bound to model_revision {data?.model_revision ?? "—"} and are
          released when the workspace model, weights or tokenizer change. Generating text is not affected while this workbench is idle.
        </div>
      </div>
    </Card>
  );
}
