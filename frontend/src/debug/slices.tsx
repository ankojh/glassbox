import React, { useEffect, useMemo, useRef, useState } from "react";
import { useLab } from "../store";
import * as ctl from "./controller";
import type {
  SliceCell,
  SliceReductionOp,
  SliceSearchResult,
  SliceView,
  TensorSliceResponse,
} from "../control";
import type { SliceAxisDraft, SliceInspectorState, TensorPin } from "../store";
import { fmtBytes } from "./widgets";
import { TensorCharts } from "./charts";
import { EditPanel } from "./edit";

const CELL_W = 118;
const ROW_H = 24;
const HEAD_W = 98;
const HEAD_H = 24;
const OVERSCAN_ROWS = 5;
const OVERSCAN_COLS = 2;
const REDUCTION_OPS: (SliceReductionOp | "")[] = ["", "sum", "mean", "min", "max", "norm", "var", "std"];

function clampPrecision(v: number): number {
  if (!Number.isFinite(v)) return 6;
  return Math.max(1, Math.min(12, Math.round(v)));
}

function formatValue(v: number | string, precision: number, scientific: boolean): string {
  if (typeof v === "string") {
    if (v === "-inf") return "-∞";
    if (v === "inf") return "∞";
    return v;
  }
  if (!Number.isFinite(v)) return String(v);
  const p = clampPrecision(precision);
  if (scientific) return v.toExponential(Math.max(0, p - 1));
  if (Object.is(v, -0)) return "-0";
  return v.toPrecision(p);
}

function fmtStat(v: number | null | undefined, digits = 6): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return v.toExponential(Math.max(1, digits - 1));
  return String(Number(v.toPrecision(digits)));
}

function decodeFlat(flat: number, shape: number[]): number[] {
  if (!shape.length) return [];
  const out = new Array(shape.length).fill(0);
  let rem = Math.max(0, flat);
  for (let i = shape.length - 1; i >= 0; i--) {
    const d = Math.max(1, shape[i]);
    out[i] = rem % d;
    rem = Math.floor(rem / d);
  }
  return out;
}

function flatFromCoord(coord: number[], shape: number[]): number {
  let flat = 0;
  for (let i = 0; i < shape.length; i++) flat = flat * Math.max(1, shape[i]) + (coord[i] ?? 0);
  return flat;
}

function matrixDims(shape: number[]): { rows: number; cols: number } {
  if (!shape.length) return { rows: 1, cols: 1 };
  if (shape.length === 1) return { rows: shape[0], cols: 1 };
  let rows = 1;
  for (let i = 0; i < shape.length - 1; i++) rows *= shape[i];
  return { rows, cols: shape[shape.length - 1] };
}

function coordLabel(coord: number[], axes: string[]): string {
  if (!axes.length) return "scalar";
  return axes.map((a, i) => `${a}=${coord[i] ?? "?"}`).join(", ");
}

function sameCoord(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function sliceToDraftPatch(slice: SliceInspectorState, patch: Partial<SliceInspectorState>): SliceInspectorState {
  return { ...slice, ...patch };
}

export function TensorPanel() {
  const debug = useLab((s) => s.debug);
  const setDebug = useLab((s) => s.setDebug);
  const snap = debug.snapshot;
  const slice = debug.slice;
  const descResp = slice.descriptor;
  const desc = descResp?.descriptor ?? null;
  const isTensor = !!desc && desc.kind === "tensor" && desc.available;
  const view = slice.view;
  const selectedEvent = debug.selectedEventIndex;
  const liveReady = !!snap && !!debug.capability && !debug.ownershipLost;
  const busy = slice.descriptorLoading || slice.pageLoading;
  const patchSlice = (patch: Partial<SliceInspectorState>) =>
    setDebug((s) => ({ slice: sliceToDraftPatch(s.slice, patch) }));

  const updateAxisDraft = (axis: string, patch: Partial<SliceAxisDraft>) => {
    setDebug((s) => {
      const prev = s.slice.axisDrafts[axis] ?? { mode: "all", index: "", start: "", stop: "", stride: "" };
      return { slice: { ...s.slice, axisDrafts: { ...s.slice.axisDrafts, [axis]: { ...prev, ...patch } } } };
    });
  };

  const moveAxis = (axis: string, delta: number) => {
    setDebug((s) => {
      const order = s.slice.order.slice();
      const i = order.indexOf(axis);
      const j = i + delta;
      if (i < 0 || j < 0 || j >= order.length) return {};
      [order[i], order[j]] = [order[j], order[i]];
      return { slice: { ...s.slice, order } };
    });
  };

  const updateReduction = (idx: number, patch: Partial<{ op: SliceReductionOp | ""; axes: string }>) => {
    setDebug((s) => {
      const reductions = s.slice.reductions.map((r, i) => (i === idx ? { ...r, ...patch } : r));
      return { slice: { ...s.slice, reductions } };
    });
  };

  const addReduction = () => {
    setDebug((s) => ({
      slice: { ...s.slice, reductions: [...s.slice.reductions, { op: "mean" as SliceReductionOp, axes: "" }].slice(0, 8) },
    }));
  };

  const removeReduction = (idx: number) => {
    setDebug((s) => ({ slice: { ...s.slice, reductions: s.slice.reductions.filter((_, i) => i !== idx) } }));
  };

  const stats = desc?.stats ?? null;
  const budgets = desc?.budgets ?? null;

  return (
    <section className="card dbg-card dbg-slice-card" aria-label="Tensor descriptor and paged slices" data-slice-panel>
      <div className="card-head">
        <h3>
          Tensor inspector
          <span className="pill ghost" title="Read-only versioned descriptor and paged numerical slices">
            {desc ? `${desc.kind} · v${desc.descriptor_version}` : "descriptor + slices · v1"}
          </span>
          {desc && (
            <span className="pill accent" title="Control revision/cursor this descriptor is bound to">
              rev {desc.revision} · {desc.cursor}
            </span>
          )}
        </h3>
        <div className="row dbg-slice-actions">
          <button
            type="button"
            className="btn sm"
            id="dbg-slice-inspect-selected"
            disabled={!liveReady || selectedEvent == null || slice.descriptorLoading || !!debug.viewKey}
            onClick={() => ctl.inspectSelectedEvent()}
            title="Load descriptor and first page for the selected history event using isolated read-only recapture"
          >
            Inspect selected {selectedEvent != null ? `#${selectedEvent}` : ""}
          </button>
          <button
            type="button"
            className="btn sm ghost"
            disabled={!desc && !slice.descriptorLoading && !slice.page && slice.pins.length === 0 && !slice.notice}
            onClick={() => ctl.resetSliceInspector()}
            title="Clear the tensor inspector (pins are cleared too)"
          >
            Reset inspector
          </button>
        </div>
      </div>

      <p className="faint dbg-slice-lede">
        Every tensor read is recomputed on an isolated replay clone from the nearest checkpoint and verified against the
        recorded event fingerprint before bytes are kept. Inspection never changes live session state, cursor, history or
        RNG. Values are replay-derived; reductions, formatting, JSON pages and CSV are labelled derived copies.
      </p>

      {slice.notice && (
        <div className="dbg-slice-notice" role="status" data-slice-notice>
          {slice.notice}
        </div>
      )}

      {slice.descriptorError && (
        <div className="dbg-error-box" role="alert">
          <strong>Descriptor unavailable</strong>
          <span>{slice.descriptorError}</span>
          <span className="faint">
            Descriptor requests require the owner capability, current control revision and acknowledged cursor; stale
            requests are refused without mutating the control.
          </span>
        </div>
      )}

      {slice.descriptorLoading && <div className="faint dbg-slice-loading">Isolated read-only recapture in progress…</div>}

      {!slice.descriptorLoading && !descResp && !slice.descriptorError && (
        <p className="faint">
          Select a recorded event row in the history index above and choose <strong>Inspect tensor</strong>. The
          descriptor request recaptures only that event; selecting an event does not seek.
        </p>
      )}

      {descResp && desc && !isTensor && (
        <div className="dbg-slice-meta-box">
          <div className="dbg-subhead">
            <span>Execution metadata event</span>
            <span className="faint">metadata-only · no tensor values retained</span>
          </div>
          <div className="dbg-hist-kv">
            <span>event <b>#{desc.event.index}</b> {desc.event.operation}</span>
            <span>phase <b>{desc.event.phase ?? "—"}/{desc.event.stage ?? "—"}</b></span>
            <span>dtype <b>{desc.event.dtype}</b> axes <b>{desc.event.axes.join(", ") || "—"}</b></span>
            <span>fingerprint <b>{String(desc.event.fingerprint).slice(0, 20)}…</b></span>
          </div>
          <p className="faint">
            This recorded event carries execution metadata only. Slicing it is refused with <code>not_a_tensor</code>;
            pick a model operation event such as <code>embed</code>, <code>q</code>, <code>mask_apply</code>,{" "}
            <code>scores</code> or <code>logits</code>.
          </p>
        </div>
      )}

      {descResp && desc && isTensor && (
        <>
          <div className="dbg-slice-binding" data-slice-binding>
            <div className="row dbg-slice-pills">
              <span className="pill accent">event #{desc.event.index} · {desc.event.operation}</span>
              <span className="pill">{desc.event.phase ?? "?"}/{desc.event.stage ?? "?"}</span>
              <span className="pill">L{desc.event.source_layer} · slot {desc.event.slot} · occ {desc.event.occurrence}</span>
              <span className="pill mono">{desc.tensor.dtype} [{desc.tensor.shape.join("×") || "scalar"}]</span>
              <span className="pill mono">{desc.tensor.units}</span>
              <span className="pill ok" title={desc.value.origin_label ?? ""}>replay-derived · detached snapshot</span>
              <span className={`pill ${desc.value.cache_hit ? "ok" : "accent"}`}>
                {desc.value.cache_hit ? "LRU cache hit" : "fresh isolated recapture"}
              </span>
              <span className="pill ghost">rev {desc.revision} · cursor {desc.cursor}</span>
              <span className="pill ghost">session rev {desc.session_revision} · compute rev {desc.compute_revision}</span>
            </div>
            <div className="dbg-hist-kv dbg-slice-detail">
              <span>axes <b>{desc.tensor.axes.join(", ") || "scalar"}</b></span>
              <span>strides <b>[{desc.tensor.strides.join(", ") || "—"}]</b> (elements) · byte strides <b>[{desc.tensor.byte_strides.join(", ") || "—"}]</b></span>
              <span>layout <b>{desc.tensor.layout.kind}/{desc.tensor.layout.memory_format}</b> · contiguous <b>{String(desc.tensor.layout.is_contiguous)}</b></span>
              <span>bytes <b>{fmtBytes(desc.tensor.bytes)}</b> · {desc.tensor.numel} element(s) · {desc.tensor.itemsize} B/elem</span>
              <span>snapshot <b>{desc.value.snapshot_id}</b> · {fmtBytes(desc.value.snapshot_bytes ?? 0)} · requires_grad <b>{String(desc.value.requires_grad)}</b></span>
              <span>capture <b>{desc.value.capture?.mode}</b> from {desc.value.capture?.checkpoint_id} @ event #{desc.value.capture?.checkpoint_event} · replayed {desc.value.capture?.replayed_steps} op(s) · matched {desc.value.capture?.matched_events} · {desc.value.capture?.elapsed_ms} ms</span>
              <span>address <b className="mono">{String(desc.event.address ?? "—").slice(0, 48)}</b></span>
              <span>event fingerprint <b className="mono">{desc.event.fingerprint}</b></span>
            </div>
            <div className="row dbg-slice-flag-row">
              <span className={`pill ${desc.flags.nonfinite_present ? "danger" : "ok"}`}>
                nonfinite {desc.flags.nonfinite ?? 0} (nan {desc.flags.nan ?? 0} · +inf {desc.flags.posinf ?? 0} · -inf {desc.flags.neginf ?? 0})
              </span>
              <span className={`pill ${desc.flags.masked ? "warn" : "ghost"}`} title={desc.definitions.masked}>
                masked {desc.flags.masked_count ?? 0} · {desc.flags.masked_semantics}
              </span>
              <span className="pill ghost" title={desc.sample_policy?.notes ?? ""}>
                sample policy: {desc.sample_policy?.mode} · sampled {String(desc.sample_policy?.sampled)}
              </span>
              {budgets && (
                <span className="pill ghost">
                  budgets: ≤{budgets.max_slice_elements} cells/page · ≤{fmtBytes(budgets.max_response_bytes)} · ≤{budgets.max_recapture_ms} ms · cache ≤{fmtBytes(budgets.cache_bytes)}
                </span>
              )}
            </div>
          </div>

          {stats && (
            <div className="dbg-slice-stats" data-slice-stats>
              <div className="dbg-subhead">
                <span>Exact statistics</span>
                <span className="faint">{desc.sample_policy?.scope} · finite {stats.finite}/{stats.numel} · no sampling</span>
              </div>
              <div className="dbg-slice-stat-grid">
                <Stat label="min" value={stats.min} exact={stats.exact.min} />
                <Stat label="max" value={stats.max} exact={stats.exact.max} />
                <Stat label="absmax" value={stats.absmax} exact={stats.exact.absmax} />
                <Stat label="mean" value={stats.mean} exact={stats.exact.mean} />
                <Stat label="variance (pop.)" value={stats.moments.variance} exact={stats.exact.moments.variance} />
                <Stat label="std (pop.)" value={stats.moments.std} exact={stats.exact.moments.std} />
                <Stat label="L2 norm" value={stats.norms.l2} exact={stats.exact.norms.l2} />
                <Stat label="L1 norm" value={stats.norms.l1} exact={stats.exact.norms.l1} />
                <Stat label="L∞ norm" value={stats.norms.linf} exact={stats.exact.norms.linf} />
                <Stat label="RMS" value={stats.norms.rms} exact={stats.exact.norms.rms} />
                <Stat label="skewness" value={stats.moments.skewness} exact={stats.exact.moments.skewness} />
                <Stat label="kurtosis" value={stats.moments.kurtosis} exact={stats.exact.moments.kurtosis} />
                <div className="dbg-slice-stat">
                  <span className="faint">zeros</span>
                  <strong className="mono">{stats.zeros.count}{stats.zeros.fraction != null ? ` (${(stats.zeros.fraction * 100).toFixed(2)}%)` : ""}</strong>
                  <small className="faint">{stats.zeros.all_zero ? "constant zero tensor" : "finite entries == 0"}</small>
                </div>
                <div className="dbg-slice-stat dbg-slice-quantiles" title={desc.definitions.quantiles}>
                  <span className="faint">quantiles (linear, finite)</span>
                  <div className="dbg-slice-qline">
                    {stats.quantiles.probs.map((p, i) => (
                      <span key={p} className="mono" title={`exact ${stats.exact.quantiles[i] ?? "—"}`}>
                        p{Math.round(p * 100)}={fmtStat(stats.quantiles.values[i], 5)}
                      </span>
                    ))}
                  </div>
                </div>
              </div>
              <details className="dbg-details dbg-slice-defs">
                <summary>Moments, norms, quantiles and descriptor definitions</summary>
                <div className="dbg-details-body">
                  <pre className="dbg-json">{JSON.stringify({
                    moments: stats.moments,
                    quantiles: stats.quantiles,
                    norms: stats.norms,
                    zeros: stats.zeros,
                    sample_policy: desc.sample_policy,
                    value: desc.value,
                    definitions: desc.definitions,
                  }, null, 2)}</pre>
                </div>
              </details>
            </div>
          )}

          <div className="dbg-slice-controls">
            <div className="dbg-subhead">
              <span>Axis selectors by name</span>
              <span className="faint">index · range · stride · transpose · reductions (float64)</span>
            </div>
            <div className="dbg-slice-axis-list">
              {desc.tensor.axes.map((axis, i) => {
                const dim = desc.tensor.shape[i];
                const draft = slice.axisDrafts[axis] ?? { mode: "all", index: "", start: "", stop: "", stride: "" };
                return (
                  <div className="dbg-slice-axis-row" key={axis} data-axis-row={axis}>
                    <span className="mono dbg-slice-axis-name">{axis}</span>
                    <span className="faint">size {dim}</span>
                    <select
                      className="input dbg-select"
                      aria-label={`${axis} selector mode`}
                      value={draft.mode}
                      onChange={(e) => updateAxisDraft(axis, { mode: e.target.value as SliceAxisDraft["mode"] })}
                    >
                      <option value="all">all</option>
                      <option value="index">index</option>
                      <option value="range">range / stride</option>
                    </select>
                    {draft.mode === "index" && (
                      <input
                        className="input dbg-num-input"
                        aria-label={`${axis} index`}
                        placeholder={`0..${Math.max(0, dim - 1)}`}
                        value={draft.index}
                        onChange={(e) => updateAxisDraft(axis, { index: e.target.value })}
                      />
                    )}
                    {draft.mode === "range" && (
                      <>
                        <input
                          className="input dbg-num-input"
                          aria-label={`${axis} start`}
                          placeholder="start 0"
                          value={draft.start}
                          onChange={(e) => updateAxisDraft(axis, { start: e.target.value })}
                        />
                        <input
                          className="input dbg-num-input"
                          aria-label={`${axis} stop`}
                          placeholder={`stop ${dim}`}
                          value={draft.stop}
                          onChange={(e) => updateAxisDraft(axis, { stop: e.target.value })}
                        />
                        <input
                          className="input dbg-num-input"
                          aria-label={`${axis} stride`}
                          placeholder="stride 1"
                          value={draft.stride}
                          onChange={(e) => updateAxisDraft(axis, { stride: e.target.value })}
                        />
                      </>
                    )}
                  </div>
                );
              })}
            </div>

            <div className="dbg-slice-order-row">
              <span className="faint">output axis order (transpose):</span>
              {slice.order.map((ax, i) => (
                <span className={`pill mono ${slice.axisDrafts[ax]?.mode === "index" ? "ghost" : ""}`} key={ax}>
                  {i + 1}. {ax}
                  <button
                    type="button"
                    className="dbg-slice-mini"
                    aria-label={`move ${ax} earlier`}
                    disabled={i === 0}
                    onClick={() => moveAxis(ax, -1)}
                  >
                    ↑
                  </button>
                  <button
                    type="button"
                    className="dbg-slice-mini"
                    aria-label={`move ${ax} later`}
                    disabled={i === slice.order.length - 1}
                    onClick={() => moveAxis(ax, 1)}
                  >
                    ↓
                  </button>
                </span>
              ))}
              <span className="faint">indexed axes are removed; remaining order becomes the transpose permutation.</span>
            </div>

            <div className="dbg-slice-reductions">
              <div className="row">
                <span className="faint">reductions:</span>
                <button type="button" className="btn sm" onClick={addReduction} disabled={slice.reductions.length >= 8}>
                  Add reduction
                </button>
                {slice.reductions.length === 0 && <span className="faint">none (selection stays a lazy view)</span>}
              </div>
              {slice.reductions.map((row, idx) => (
                <div className="dbg-slice-axis-row" key={idx}>
                  <select
                    className="input dbg-select"
                    aria-label={`Reduction ${idx + 1} operation`}
                    value={row.op}
                    onChange={(e) => updateReduction(idx, { op: e.target.value as SliceReductionOp | "" })}
                  >
                    {REDUCTION_OPS.map((op) => (
                      <option key={op || "none"} value={op}>{op || "(choose op)"}</option>
                    ))}
                  </select>
                  <input
                    className="input"
                    aria-label={`Reduction ${idx + 1} axes`}
                    placeholder="axes comma-separated; blank = all remaining"
                    value={row.axes}
                    onChange={(e) => updateReduction(idx, { axes: e.target.value })}
                  />
                  <button type="button" className="btn sm ghost" onClick={() => removeReduction(idx)}>
                    Remove
                  </button>
                </div>
              ))}
            </div>

            <div className="row dbg-slice-apply-row">
              <button
                type="button"
                className="btn sm primary"
                id="dbg-slice-apply"
                disabled={!!slice.pageLoading || !liveReady}
                onClick={() => void ctl.applySliceSelection()}
                title="Request a paged slice with this validated selection; server budgets are checked before recapture/materialization"
              >
                {slice.pageLoading ? "Slicing…" : "Apply slice selection"}
              </button>
              <span className="faint">
                Server rejects oversized element/byte/step/time requests before recapture. Page cells are serialized
                copies of the selected view/reduction.
              </span>
            </div>
            {slice.pageError && (
              <div className="dbg-error-box" role="alert" data-slice-error>
                <strong>Slice refused</strong>
                <span>{slice.pageError}</span>
              </div>
            )}
          </div>

          {view && (
            <div className="dbg-slice-view" data-slice-view>
              <div className="dbg-subhead">
                <span>
                  Output: [{view.shape.join("×") || "scalar"}] · axes [{view.axes.join(", ") || "scalar"}] ·{" "}
                  <span className={`pill ${view.is_copy ? "warn" : "accent"}`} data-slice-view-kind>
                    {view.kind}
                  </span>
                </span>
                <span className="faint">
                  {view.numel} cell(s) · {fmtBytes(view.bytes)} · strides [{view.strides.join(", ") || "—"}] · {view.is_contiguous ? "contiguous" : "non-contiguous"}
                </span>
              </div>
              <p className="faint dbg-slice-view-note">{view.note}</p>
              {view.reductions.length > 0 && (
                <div className="dbg-slice-reduction-list">
                  {view.reductions.map((r, i) => (
                    <span className="pill warn" key={i} title={r.definition}>
                      derived {r.op}({r.axes.join(",") || "scalar"})
                    </span>
                  ))}
                </div>
              )}

              {view.numel === 0 ? (
                <div className="dbg-slice-empty">Empty view · 0 cells to display (shape [{view.shape.join("×")}]).</div>
              ) : (
                <TensorGrid view={view} slice={slice} descriptorOp={desc.event.operation} pins={slice.pins} />
              )}

              <div className="dbg-slice-tools">
                <div className="row dbg-slice-tool-group">
                  <input
                    className="input"
                    aria-label="Search tensor cells"
                    placeholder="find coord (0,12) or value / nan / -inf / masked"
                    value={slice.searchQuery}
                    onChange={(e) => patchSlice({ searchQuery: e.target.value })}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        void ctl.runTensorSearch();
                      }
                    }}
                  />
                  <select
                    className="input dbg-select"
                    aria-label="Search mode"
                    value={slice.searchMode}
                    onChange={(e) => patchSlice({ searchMode: e.target.value as SliceInspectorState["searchMode"] })}
                  >
                    <option value="auto">auto</option>
                    <option value="coordinate">coordinate</option>
                    <option value="value">value</option>
                  </select>
                  <button
                    type="button"
                    className="btn sm"
                    id="dbg-slice-search"
                    disabled={slice.searchLoading || !slice.appliedSelection}
                    onClick={() => void ctl.runTensorSearch()}
                  >
                    {slice.searchLoading ? "Searching…" : "Find"}
                  </button>
                </div>
                {slice.searchError && <div className="dbg-error-box">{slice.searchError}</div>}
                {slice.searchResult && (
                  <div className="dbg-slice-search-result" data-slice-search-result>
                    <span className="faint">
                      {slice.searchResult.mode} search for <code>{slice.searchResult.query}</code>:{" "}
                      <strong>{slice.searchResult.total_matches}</strong> match(es)
                      {slice.searchResult.truncated ? ` · showing first ${slice.searchResult.returned}` : ""}
                      {slice.searchResult.tolerance != null ? ` · tolerance ${slice.searchResult.tolerance}` : ""}
                    </span>
                    <div className="row dbg-slice-match-list">
                      {slice.searchResult.matches.slice(0, 12).map((m) => (
                        <button
                          type="button"
                          key={m.flat_index}
                          className="btn sm"
                          onClick={() => ctl.jumpToSearchMatch(m)}
                          title={`click to select and scroll to [${m.coord.join(", ")}] · exact ${m.exact}`}
                        >
                          <span className="mono">[{m.coord.join(",")}]</span> {formatValue(m.value, slice.precision, slice.scientific)}
                        </button>
                      ))}
                      {slice.searchResult.matches.length === 0 && <span className="faint">No matching cells.</span>}
                    </div>
                  </div>
                )}
              </div>

              <div className="row dbg-slice-tool-group dbg-slice-format-row">
                <label className="dbg-inline-label">
                  <span className="faint">precision</span>
                  <input
                    type="number"
                    className="input dbg-num-input"
                    aria-label="Display precision (significant digits)"
                    min={1}
                    max={12}
                    step={1}
                    value={slice.precision}
                    onChange={(e) => patchSlice({ precision: clampPrecision(Number(e.target.value)) })}
                  />
                </label>
                <label className="dbg-inline-label">
                  <input
                    type="checkbox"
                    checked={slice.scientific}
                    onChange={(e) => patchSlice({ scientific: e.target.checked })}
                  />
                  <span>scientific notation</span>
                </label>
                <span className="faint">formatting only; exact values stay unrounded on cell titles/copy/CSV.</span>
                <span className="spacer" />
                <button
                  type="button"
                  className="btn sm"
                  id="dbg-slice-csv"
                  disabled={!slice.appliedSelection || slice.pageLoading}
                  onClick={() => void ctl.exportSliceCsv()}
                  title={`Download bounded CSV (at most ${budgets?.max_slice_elements ?? 0} cells) bound to this revision/event`}
                >
                  Export bounded CSV
                </button>
              </div>

              <TensorCharts />

              <EditPanel />

              <div className="dbg-slice-selected" data-slice-selected-cell>
                <div className="dbg-subhead">
                  <span>Selected cell</span>
                  <span className="faint">display is formatted derived text; exact value is replay-derived unrounded</span>
                </div>
                {slice.selectedCell ? (
                  <>
                    <div className="dbg-hist-kv">
                      <span>coord <b className="mono">[{slice.selectedCell.coord.join(", ")}]</b> ({coordLabel(slice.selectedCell.coord, view.axes)})</span>
                      <span>flat index <b>{slice.selectedCell.flat_index}</b> of {view.numel}</span>
                      <span>formatted <b className="mono">{formatValue(slice.selectedCell.value, slice.precision, slice.scientific)}</b></span>
                      <span>flags masked <b>{String(slice.selectedCell.masked)}</b> · nonfinite <b>{String(slice.selectedCell.nonfinite)}</b></span>
                    </div>
                    <div className="dbg-slice-exact-line">
                      <span className="faint">exact (unrounded)</span>
                      <code data-selected-exact>{slice.selectedCell.exact}</code>
                    </div>
                    <div className="row dbg-slice-tool-group">
                      <button type="button" className="btn sm" onClick={() => void ctl.copySelectedCell("exact")}>
                        Copy exact
                      </button>
                      <button type="button" className="btn sm" onClick={() => void ctl.copySelectedCell("value")}>
                        Copy value
                      </button>
                      <button type="button" className="btn sm" onClick={() => void ctl.copySelectedCell("coord")}>
                        Copy coordinate
                      </button>
                      <button
                        type="button"
                        className="btn sm primary"
                        id="dbg-slice-pin"
                        onClick={() => ctl.pinSelectedCell()}
                        title="Pin this exact cell with event fingerprint, axes, coordinate and revision binding"
                      >
                        Pin cell
                      </button>
                    </div>
                  </>
                ) : (
                  <span className="faint">Click any grid cell or search match to read its exact unrounded value.</span>
                )}
              </div>

              <div className="dbg-slice-pins" data-slice-pins>
                <div className="dbg-subhead">
                  <span>Pinned cells ({slice.pins.length})</span>
                  {slice.pins.length > 0 && (
                    <button type="button" className="btn sm ghost" onClick={() => ctl.clearTensorPins()}>
                      Clear pins
                    </button>
                  )}
                </div>
                {slice.pins.length === 0 && (
                  <span className="faint">No pinned cells yet. Select a cell and click Pin cell.</span>
                )}
                <div className="dbg-slice-pin-list">
                  {slice.pins.map((p) => (
                    <PinRow
                      key={p.id}
                      pin={p}
                      currentControlId={snap?.control_id ?? null}
                      currentRunId={snap?.run_id ?? null}
                      currentRevision={snap?.revision ?? null}
                    />
                  ))}
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}

function Stat({ label, value, exact }: { label: string; value: number | null | undefined; exact?: string | null }) {
  return (
    <div className="dbg-slice-stat" title={exact ? `exact ${exact}` : undefined}>
      <span className="faint">{label}</span>
      <strong className="mono">{fmtStat(value)}</strong>
      {exact && <small className="faint mono dbg-ellipsis">{exact}</small>}
    </div>
  );
}

function PinRow({
  pin,
  currentControlId,
  currentRunId,
  currentRevision,
}: {
  pin: TensorPin;
  currentControlId: string | null;
  currentRunId: string | null;
  currentRevision: number | null;
}) {
  const staleControl = currentControlId != null && pin.controlId !== currentControlId;
  const staleRun = !staleControl && currentRunId != null && pin.runId !== currentRunId;
  const oldRevision = !staleControl && !staleRun && currentRevision != null && pin.revision !== currentRevision;
  return (
    <div className={`dbg-slice-pin ${staleControl || staleRun ? "stale" : ""}`} data-slice-pin>
      <span className="pill ghost mono">{pin.operation}</span>
      <span className="mono">
        {pin.axes.map((a, i) => `${a}=${pin.coord[i] ?? "?"}`).join(", ") || "scalar"} = <strong>{pin.exact}</strong>
      </span>
      <span className="faint">
        event #{pin.eventIndex} · run {pin.runId} · branch {pin.branch} · rev {pin.revision} · seq {pin.sequence} · fp {pin.eventFingerprint.slice(0, 12)}… · masked {String(pin.masked)} · nonfinite {String(pin.nonfinite)}
      </span>
      {staleControl && <span className="pill danger">other control</span>}
      {staleRun && <span className="pill danger">other run</span>}
      {oldRevision && <span className="pill warn">older rev</span>}
      <button type="button" className="btn sm ghost" onClick={() => ctl.removeTensorPin(pin.id)}>
        Remove
      </button>
    </div>
  );
}

function TensorGrid({
  view,
  slice,
  descriptorOp,
  pins,
}: {
  view: SliceView;
  slice: SliceInspectorState;
  descriptorOp: string;
  pins: TensorPin[];
}) {
  const shape = view.shape;
  const rank = shape.length;
  const { rows, cols } = useMemo(() => matrixDims(shape), [shape.join("×")]);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const cellsRef = useRef<Map<number, SliceCell>>(new Map());
  const loadedRef = useRef<Set<string>>(new Set());
  const abortRef = useRef<AbortController | null>(null);
  const timerRef = useRef<number | null>(null);
  const [dataTick, setDataTick] = useState(0);
  const [gridError, setGridError] = useState<string | null>(null);
  const [viewport, setViewport] = useState({ top: 0, left: 0, width: 720, height: 420 });
  const viewKey = `${slice.eventFingerprint ?? ""}:${JSON.stringify(slice.appliedSelection ?? {})}:${shape.join("x")}:${slice.pageFetchedAt ?? 0}`;
  const desc = slice.descriptor?.descriptor;
  const maxCells = Math.max(1, Math.min(4096, desc?.budgets.max_slice_elements ?? 4096));

  // Reset the cell cache when the applied selection/view changes and seed the first page.
  useEffect(() => {
    cellsRef.current = new Map();
    loadedRef.current = new Set();
    abortRef.current?.abort();
    abortRef.current = null;
    setGridError(null);
    const page = slice.page;
    if (page) {
      for (const cell of page.cells) cellsRef.current.set(cell.flat_index, cell);
      if (page.offset === 0 && page.returned >= view.numel) loadedRef.current.add("seed-all");
    }
    if (scrollRef.current) {
      scrollRef.current.scrollTop = 0;
      scrollRef.current.scrollLeft = 0;
    }
    setViewport({ top: 0, left: 0, width: scrollRef.current?.clientWidth ?? 720, height: scrollRef.current?.clientHeight ?? 420 });
    setDataTick((t) => t + 1);
    return () => {
      if (timerRef.current != null) {
        window.clearTimeout(timerRef.current);
        timerRef.current = null;
      }
      abortRef.current?.abort();
    };
  }, [viewKey]);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const measure = () =>
      setViewport((v) => ({ ...v, width: el.clientWidth, height: el.clientHeight }));
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const onScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    setViewport({
      top: el.scrollTop,
      left: el.scrollLeft,
      width: el.clientWidth,
      height: el.clientHeight,
    });
  };

  // Jump to search matches (or explicit focus requests) by scrolling the virtual canvas.
  useEffect(() => {
    const req = slice.focusRequest;
    const el = scrollRef.current;
    if (!req || !el || req.coord.length !== rank) return;
    const flat = flatFromCoord(req.coord, shape);
    const row = rank <= 1 ? flat : Math.floor(flat / Math.max(1, cols));
    const col = rank <= 1 ? 0 : flat % Math.max(1, cols);
    el.scrollLeft = Math.max(0, col * CELL_W + HEAD_W - el.clientWidth / 2 + CELL_W / 2);
    el.scrollTop = Math.max(0, row * ROW_H + HEAD_H - el.clientHeight / 2 + ROW_H / 2);
    setViewport({ top: el.scrollTop, left: el.scrollLeft, width: el.clientWidth, height: el.clientHeight });
  }, [slice.focusRequest?.seq]);

  // Visible range derived from scroll position (true row+column virtualization).
  const r0 = Math.max(0, Math.floor(viewport.top / ROW_H) - OVERSCAN_ROWS);
  const r1 = Math.min(rows, Math.ceil((viewport.top + viewport.height) / ROW_H) + OVERSCAN_ROWS);
  const c0 = Math.max(0, Math.floor(viewport.left / CELL_W) - OVERSCAN_COLS);
  const c1 = Math.min(cols, Math.ceil((viewport.left + viewport.width) / CELL_W) + OVERSCAN_COLS);

  useEffect(() => {
    if (view.numel === 0 || rows === 0 || cols === 0) return;
    if (loadedRef.current.has("seed-all")) return;
    if (r1 <= r0 || c1 <= c0) return;
    const needed: { key: string; offset: number; limit: number }[] = [];
    if (cols <= maxCells) {
      const rowsPerPage = Math.max(1, Math.floor(maxCells / Math.max(1, cols)));
      const p0 = Math.floor(r0 / rowsPerPage);
      const p1 = Math.floor((Math.max(r0, r1 - 1)) / rowsPerPage);
      for (let p = p0; p <= p1; p++) {
        const startRow = p * rowsPerPage;
        const offset = startRow * cols;
        const limit = Math.min(maxCells, rowsPerPage * cols, view.numel - offset);
        if (limit > 0) needed.push({ key: `${offset}:${limit}`, offset, limit });
      }
    } else {
      const cChunk = maxCells;
      const firstChunk = Math.floor(c0 / cChunk) * cChunk;
      for (let r = r0; r < r1; r++) {
        for (let cs = firstChunk; cs < c1; cs += cChunk) {
          const offset = r * cols + cs;
          const limit = Math.min(cChunk, cols - cs, view.numel - offset);
          if (limit > 0) needed.push({ key: `${offset}:${limit}`, offset, limit });
        }
      }
    }
    const missing = needed.filter((p) => !loadedRef.current.has(p.key));
    if (!missing.length) return;
    if (timerRef.current != null) window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => {
      timerRef.current = null;
      abortRef.current?.abort();
      const ac = new AbortController();
      abortRef.current = ac;
      const run = async () => {
        try {
          for (const p of missing) {
            if (ac.signal.aborted) return;
            const res = await ctl.fetchSliceWindow(p.offset, p.limit, ac.signal);
            if (ac.signal.aborted) return;
            if (!res.ok) {
              if (res.aborted || res.stale) {
                if (res.stale) return;
                continue;
              }
              setGridError(res.error ?? "slice window failed");
              return;
            }
            for (const cell of res.response.page.cells) cellsRef.current.set(cell.flat_index, cell);
            loadedRef.current.add(p.key);
          }
          setGridError(null);
          setDataTick((t) => t + 1);
        } catch (e: any) {
          if (!ac.signal.aborted) setGridError(String(e?.message || e));
        }
      };
      void run();
    }, 35);
    return () => {
      if (timerRef.current != null) {
        window.clearTimeout(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [viewKey, r0, r1, c0, c1, dataTick, maxCells]);

  useEffect(() => () => abortRef.current?.abort(), []);

  const canvasW = HEAD_W + Math.max(1, cols) * CELL_W;
  const canvasH = HEAD_H + Math.max(1, rows) * ROW_H;
  const visibleCells = cellsRef.current;
  const pinMatched = (cell: SliceCell): boolean =>
    pins.some(
      (p) =>
        p.eventIndex === desc?.event.index &&
        p.eventFingerprint === desc?.event.fingerprint &&
        p.axes.join(",") === view.axes.join(",") &&
        sameCoord(p.coord, cell.coord),
    );
  const selected = slice.selectedCell;
  const cellPrecision = slice.precision;
  const cellScientific = slice.scientific;
  const rowHeadLabel = (row: number): string => {
    if (rank === 0) return "scalar";
    if (rank === 1) return `${view.axes[0] ?? "i"}=${row}`;
    const leading = decodeFlat(row, shape.slice(0, -1));
    return `[${leading.join(",")}]`;
  };
  const colHeadLabel = (col: number): string => {
    if (rank <= 1) return col === 0 ? "value" : "";
    return `${view.axes[rank - 1] ?? "i"}=${col}`;
  };

  return (
    <div className="dbg-slice-grid-wrap" data-slice-grid>
      <div className="dbg-slice-grid-caption faint">
        Virtualized coordinate grid · {rows} row(s) × {cols} col(s) · rendering {Math.max(0, r1 - r0)}×{Math.max(0, c1 - c0)} visible cells of {view.numel} ·{" "}
        {descriptorOp ? `event tensor ${shape.join("×") || "scalar"}` : ""} · scroll to page cells from the server (bounded ≤{maxCells}/page)
      </div>
      {gridError && (
        <div className="dbg-error-box" role="alert">
          <strong>Grid slice window unavailable</strong>
          <span>{gridError}</span>
        </div>
      )}
      <div
        className="dbg-slice-grid-shell"
        ref={scrollRef}
        onScroll={onScroll}
        role="grid"
        aria-label="Virtualized tensor coordinate grid"
        tabIndex={0}
      >
        <div className="dbg-slice-grid-canvas" style={{ width: canvasW, height: canvasH }}>
          <div
            className="dbg-slice-corner"
            style={{ left: 0, top: 0, width: HEAD_W, height: HEAD_H }}
            title={`grid ${rows}×${cols} · axes ${view.axes.join(", ") || "scalar"}`}
          >
            {rank === 0 ? "scalar" : rank === 1 ? view.axes[0] : "coord"}
          </div>
          {Array.from({ length: Math.max(0, c1 - c0) }, (_, idx) => c0 + idx).map((col) => (
            <div
              key={`ch-${col}`}
              className="dbg-slice-head dbg-slice-col-head"
              style={{ left: HEAD_W + col * CELL_W, top: 0, width: CELL_W - 2, height: HEAD_H }}
              title={colHeadLabel(col)}
            >
              {colHeadLabel(col)}
            </div>
          ))}
          {Array.from({ length: Math.max(0, r1 - r0) }, (_, idx) => r0 + idx).map((row) => (
            <div
              key={`rh-${row}`}
              className="dbg-slice-head dbg-slice-row-head"
              style={{ left: 0, top: HEAD_H + row * ROW_H, width: HEAD_W - 2, height: ROW_H - 2 }}
              title={
                rank <= 1
                  ? `row ${row}`
                  : `leading coord [${decodeFlat(row, shape.slice(0, -1)).join(", ")}]`
              }
            >
              {rowHeadLabel(row)}
            </div>
          ))}
          {Array.from({ length: Math.max(0, r1 - r0) }, (_, ri) => r0 + ri).flatMap((row) =>
            Array.from({ length: Math.max(0, c1 - c0) }, (_, ci) => c0 + ci).map((col) => {
              const flat = rank === 0 ? 0 : rank === 1 ? row : row * cols + col;
              const coord = decodeFlat(flat, shape);
              const cell = visibleCells.get(flat) ?? null;
              const isSelected = !!selected && selected.flat_index === flat && sameCoord(selected.coord, coord);
              const pinned = cell ? pinMatched(cell) : false;
              const classes = [
                "dbg-slice-cell",
                cell ? (cell.masked ? "masked" : "") : "placeholder",
                cell && cell.nonfinite && !cell.masked ? "nonfinite" : "",
                isSelected ? "sel" : "",
                pinned ? "pinned" : "",
              ].filter(Boolean).join(" ");
              const title = cell
                ? `coord [${coord.join(", ")}] (${coordLabel(coord, view.axes)})\nexact ${cell.exact}\nvalue ${formatValue(cell.value, cellPrecision, cellScientific)}\nmasked ${cell.masked} · nonfinite ${cell.nonfinite} · replay-derived${pinned ? " · pinned" : ""}`
                : `coord [${coord.join(", ")}] · loading cell from bounded page…`;
              return (
                <div
                  key={`c-${flat}`}
                  style={{
                    position: "absolute",
                    left: HEAD_W + col * CELL_W,
                    top: HEAD_H + row * ROW_H,
                    width: CELL_W - 2,
                    height: ROW_H - 2,
                  }}
                >
                  {cell ? (
                    <button
                      type="button"
                      role="gridcell"
                      aria-selected={isSelected}
                      className={`${classes} w-full`}
                      style={{ width: "100%", height: "100%" }}
                      onClick={() => ctl.selectSliceCell(cell)}
                      data-flat-index={flat}
                      data-coord={coord.join(",")}
                      data-exact={cell.exact}
                      title={title}
                    >
                      {formatValue(cell.value, cellPrecision, cellScientific)}
                    </button>
                  ) : (
                    <div className={classes} style={{ width: "100%", height: "100%" }} title={title} aria-busy="true">
                      …
                    </div>
                  )}
                </div>
              );
            }),
          )}
        </div>
      </div>
      {slice.lastCsv && (
        <div className="faint dbg-slice-csv-meta" data-slice-csv-meta>
          Last CSV: {slice.lastCsv.count}/{slice.lastCsv.total} cells{slice.lastCsv.truncated ? " (bounded/truncated)" : ""}.
        </div>
      )}
    </div>
  );
}
