import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import { useLab } from "../store";
import * as ctl from "./controller";
import type {
  EditAction,
  EditComparison,
  EditComparisonCell,
  EditComparisonEvent,
  EditPreviewResponse,
  EditResultPayload,
  EditWorkspaceSummary,
  SliceChartData,
  SliceChartPoint,
  SliceChartScaleInfo,
} from "../control";
import { ChartSvg } from "./charts";

const ACTIONS: { id: EditAction; label: string; help: string }[] = [
  { id: "scalar", label: "Scalar", help: "Set one selected element to a finite typed scalar." },
  { id: "slice", label: "Slice", help: "Replace a selected slice with a JSON array matching its shape." },
  { id: "multiply", label: "Multiply", help: "Multiply every selected finite value by a finite factor." },
  { id: "clamp", label: "Clamp", help: "Clamp selected values to an optional [min, max] range." },
  { id: "zero", label: "Zero", help: "Set every selected value to zero." },
  { id: "noise", label: "Noise (seed)", help: "Add deterministic Gaussian noise using a local seeded generator." },
  { id: "paste", label: "Paste", help: "Parse pasted JSON/CSV/whitespace numbers, validate shape, and assign." },
  { id: "restore", label: "Restore", help: "Restore selected positions to the original pre-edit boundary values." },
];

const HOOKABLE = new Set([
  "embed", "resid_pre", "q", "k", "v", "scores", "pattern", "z",
  "attn_out", "resid_mid", "act", "mlp_out", "resid_post", "final",
]);

function fmtNum(v: any, digits = 6): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "string") return v;
  if (typeof v !== "number" || !Number.isFinite(v)) return String(v);
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return v.toExponential(Math.max(1, digits - 1));
  return String(Number(v.toPrecision(digits)));
}

function actionParamsSummary(e: any): string {
  const p = e?.params ?? {};
  const a = e?.action as string;
  if (a === "scalar") return `value=${p.value}`;
  if (a === "multiply") return `factor=${p.factor}`;
  if (a === "clamp") return `min=${p.min ?? "—"} max=${p.max ?? "—"}`;
  if (a === "noise") return `seed=${p.seed} std=${p.std} ${p.distribution ?? "normal"}`;
  if (a === "slice") return `values=${JSON.stringify(p.values).slice(0, 60)}`;
  if (a === "paste") return `text=${JSON.stringify(String(p.text ?? "").slice(0, 60))}`;
  return "";
}

function linearScale(): SliceChartScaleInfo {
  return {
    requested: "linear",
    effective: "linear",
    valid: true,
    fallback: false,
    fallback_reason: null,
    available: { linear: true, log: false, symlog: false },
    constant: false,
    symlog_c: 1,
    nonpositive_count: 0,
    clipped_inputs: 0,
    domain: { min: 0, max: 1 },
  };
}

function syntheticChart(
  cells: EditComparisonCell[],
  ev: EditComparisonEvent,
  mode: "after" | "delta",
): { chart: SliceChartData; points: SliceChartPoint[]; range: { min: number; max: number } } {
  const pts: SliceChartPoint[] = cells.map((c) => {
    const v = mode === "delta" ? c.delta : c.after;
    const exact = mode === "delta" ? (c.delta_exact ?? "—") : c.after_exact;
    return {
      flat_index: c.flat_index,
      coord: c.coord,
      value: v == null ? exact : v,
      exact,
      plot_value: typeof v === "number" && Number.isFinite(v) ? v : null,
      masked: c.masked,
      nonfinite: !!c.nonfinite,
    };
  });
  const vals = pts.map((p) => p.value).filter((v): v is number => typeof v === "number" && Number.isFinite(v));
  let min = vals.length ? Math.min(...vals) : 0;
  let max = vals.length ? Math.max(...vals) : 0;
  if (mode === "delta") {
    min = Math.min(0, min);
    max = Math.max(0, max);
  } else if (pts.some((p) => p.coord.length > 0)) {
    // Do not force a zero baseline for positive activation plots; show raw signed range.
    if (min === max) { min -= 1; max += 1; }
  }
  if (min === max) { min -= 1; max += 1; }
  const scale = linearScale();
  scale.domain = { min, max };
  const maxAbs = Math.max(...vals.map((v) => Math.abs(v)), 0);
  const chart: SliceChartData = {
    schema: "glassbox.v2.chart",
    version: 1,
    kind: "signed_bars",
    shape: ev.shape,
    axes: ev.axes,
    dtype: ev.dtype ?? "float32",
    operation: ev.operation,
    units: mode === "delta" ? "signed_delta (after - before)" : "counterfactual_after",
    raw: true,
    aggregated: false,
    sampled: false,
    labels: {
      values: mode === "delta" ? "derived signed difference after - before (float64)" : "isolated child replay-derived exact values",
      chart: "explicit parent-child comparison view over bounded cells",
    },
    scale,
    totals: {
      total_entries: ev.comparison?.total ?? cells.length,
      included_finite: vals.length,
      excluded: { total: 0, nan: 0, posinf: 0, neginf: 0, out_of_range: 0 },
      masked: { count: 0, semantics: "neg_inf_mask_entries", included_in_finite: false, subset_of_nonfinite: false },
      empty: cells.length === 0,
      plotted_finite: vals.length,
      rendered_entries: cells.length,
      rendered_points: cells.length,
    },
    domains: {
      data: { min: vals.length ? Math.min(...vals) : null, max: vals.length ? Math.max(...vals) : null },
      plot_data: { min: vals.length ? Math.min(...vals) : null, max: vals.length ? Math.max(...vals) : null },
      axis: { min, max },
      plot_axis: { min, max },
      baseline: { value: 0, plot: 0, plottable: min <= 0 && max >= 0, in_axis: min <= 0 && max >= 0 },
      constant: vals.length > 0 && maxAbs === 0,
      degenerate: vals.length > 0 && Math.min(...vals) === Math.max(...vals),
    },
    window: {
      offset: 0,
      limit: cells.length,
      returned: cells.length,
      selected_total: ev.comparison?.total ?? cells.length,
      matched_total: ev.comparison?.total ?? cells.length,
      total_points: ev.comparison?.total ?? cells.length,
      next_offset: null,
      has_more: false,
      complete: !ev.comparison?.truncated,
      truncated: !!ev.comparison?.truncated,
    },
    ranking: {
      order: "index",
      top_n: 0,
      ranked_over_total_finite: ev.comparison?.total ?? cells.length,
      selected_total: cells.length,
      truncated_by_top_n: false,
      ranked_order: null,
    },
    points: pts,
  };
  return { chart, points: pts, range: { min, max } };
}

export function EditPanel() {
  const debug = useLab((s) => s.debug);
  const edit = debug.edit;
  const draft = edit.draft;
  const slice = debug.slice;
  const descResp = slice.descriptor;
  const desc = descResp?.descriptor;
  const snap = debug.snapshot;
  const isTensor = !!desc && desc.kind === "tensor" && desc.available;
  const ws: EditWorkspaceSummary | null = edit.workspace;
  const comparison: EditComparison | null = (ws?.comparison ?? edit.comparison ?? null) as EditComparison | null;
  const preview: EditPreviewResponse | null = edit.preview;
  const [cmpIdx, setCmpIdx] = useState<number | null>(null);
  const [chartMode, setChartMode] = useState<"after" | "delta">("after");
  const clipId = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const svgRef = useRef<SVGSVGElement | null>(null);
  const selectionKey = `${slice.selectedCell?.coord.join(",") ?? ""}:${JSON.stringify(slice.appliedSelection ?? null)}:${desc?.event.index ?? ""}:${desc?.event.fingerprint ?? ""}`;

  // Debounced preview whenever the target tensor/selection/draft changes.
  useEffect(() => {
    if (!isTensor || !snap || debug.ownershipLost) return;
    ctl.scheduleEditPreview(380);
  }, [selectionKey, draft.action, draft.timing, draft.scope, draft.value, draft.factor, draft.min, draft.max, draft.seed, draft.std, draft.paste, isTensor, snap?.control_id, snap?.cursor]);

  const cmpEvents = comparison?.events ?? [];
  useEffect(() => {
    if (!cmpEvents.length) {
      setCmpIdx(null);
      return;
    }
    if (cmpIdx != null && cmpEvents.some((e) => e.event_index === cmpIdx)) return;
    const changedComputed = cmpEvents.find((e) => e.computed && e.changed);
    const computed = changedComputed ?? cmpEvents.find((e) => e.computed);
    setCmpIdx((computed ?? cmpEvents[0]).event_index);
  }, [comparison, cmpEvents, cmpIdx]);

  const selectedCmp = cmpEvents.find((e) => e.event_index === cmpIdx) ?? null;
  const chartBundle = useMemo(() => {
    if (!selectedCmp || !selectedCmp.computed || !selectedCmp.cells?.length) return null;
    return syntheticChart(selectedCmp.cells, selectedCmp, chartMode);
  }, [selectedCmp, chartMode]);

  const baselineSeries = useMemo(() => {
    if (!selectedCmp || chartMode !== "after" || !selectedCmp.cells?.length) return null;
    const pts: SliceChartPoint[] = selectedCmp.cells.map((c) => ({
      flat_index: c.flat_index,
      coord: c.coord,
      value: c.before == null ? c.before_exact : c.before,
      exact: c.before_exact,
      plot_value: c.before,
      masked: c.masked,
      nonfinite: c.nonfinite_before,
    }));
    return {
      id: `edit-before-${selectedCmp.event_index}`,
      pinnedAt: 0,
      controlId: String(comparison?.parent?.control_id ?? snap?.control_id ?? ""),
      runId: String(comparison?.parent?.run_id ?? snap?.run_id ?? ""),
      branch: Number(comparison?.parent?.branch ?? 0),
      sequence: String(snap?.sequence ?? ""),
      revision: Number(comparison?.parent?.session_revision ?? snap?.revision ?? 0),
      cursor: String(snap?.cursor ?? ""),
      eventIndex: selectedCmp.event_index,
      eventFingerprint: String(selectedCmp.parent_fingerprint ?? ""),
      operation: selectedCmp.operation,
      axes: selectedCmp.axes.slice(),
      shape: selectedCmp.shape.slice(),
      dtype: selectedCmp.dtype ?? "float32",
      units: "parent_before",
      selection: null,
      kind: "signed_bars",
      scale: linearScale(),
      domains: { data: { min: null, max: null }, plot_data: { min: null, max: null }, axis: { min: null, max: null }, plot_axis: { min: null, max: null }, baseline: { value: 0, plot: 0, plottable: true, in_axis: true }, constant: false, degenerate: false },
      points: pts,
      returnedPoints: pts.length,
      totalPoints: selectedCmp.comparison?.total ?? pts.length,
      truncated: !!selectedCmp.comparison?.truncated,
      sourceLabel: `explicit parent-child comparison · parent run ${comparison?.parent?.run_id ?? "?"} event #${selectedCmp.event_index} before · child run ${comparison?.child?.run_id ?? "?"} after — distinct from same-control slice baseline`,
    };
  }, [selectedCmp, chartMode, comparison, snap]);

  const liveReady = !!snap && !!debug.capability && !debug.ownershipLost;
  const activeEdits = ws?.edits ?? [];
  const canUndo = (ws?.undo_count ?? 0) > 0;
  const canRedo = (ws?.redo_count ?? 0) > 0;
  const hasComparison = !!comparison && cmpEvents.length > 0;
  const supportedTimings = desc ? (HOOKABLE.has(desc.event.operation) ? ["after", "before"] : ["after"]) : ["after"];

  return (
    <div className="dbg-edit-panel" data-edit-panel>
      <div className="dbg-subhead">
        <span>Counterfactual edit · isolated child run</span>
        <span className="faint">
          Applies typed finite edits at a real Python forward boundary on an isolated clone. Parent control/session/cache/RNG are never mutated.
        </span>
      </div>

      {!isTensor && <div className="faint">Inspect a tensor event to bind an editable boundary.</div>}
      {isTensor && desc && (
        <>
          <div className="row dbg-edit-binding">
            <span className="pill accent">event #{desc.event.index} · {desc.event.operation}</span>
            <span className="pill">{desc.event.phase ?? "?"}/{desc.event.stage ?? "?"}</span>
            <span className="pill">L{desc.event.source_layer} · slot {desc.event.slot} · occ {desc.event.occurrence}</span>
            <span className="pill mono">{desc.tensor.dtype} [{desc.tensor.shape.join("×") || "scalar"}]</span>
            <span className="pill ghost">parent rev {snap?.revision ?? "—"} · cursor {snap?.cursor ?? "—"}</span>
            <span className="pill ghost">parent {snap?.run_id ?? "—"} · b{snap?.branch ?? "—"}</span>
            {ws?.parent?.stale_parent_revision && <span className="pill warn">parent advanced since child capture; explicit comparison is bound to recorded parent events</span>}
          </div>
          <p className="faint dbg-edit-help">
            Edit target: <b>{desc.event.operation}</b> boundary ({supportedTimings.includes(draft.timing) ? "timing available" : `timing ${draft.timing} unavailable; use after`}).
            Selection follows the tensor inspector; for <b>scalar</b>, click a grid cell to select its exact coordinates. The boundary value is edited before downstream Python operations consume it.
          </p>

          <div className="dbg-edit-grid">
            <label className="dbg-inline-label">
              <span className="faint">Action</span>
              <select className="input dbg-select" aria-label="Edit action" value={draft.action} onChange={(e) => ctl.updateEditAction(e.target.value as EditAction)}>
                {ACTIONS.map((a) => <option key={a.id} value={a.id}>{a.label}</option>)}
              </select>
            </label>
            <label className="dbg-inline-label">
              <span className="faint">Timing</span>
              <select className="input dbg-select" aria-label="Edit hook timing" value={draft.timing} onChange={(e) => ctl.updateEditDraft({ timing: e.target.value as any })}>
                <option value="after">after operation</option>
                <option value="before">before hook (hookable ops)</option>
              </select>
            </label>
            <label className="dbg-inline-label">
              <span className="faint">Scope</span>
              <select className="input dbg-select" aria-label="Edit scope" value={draft.scope} onChange={(e) => ctl.updateEditDraft({ scope: e.target.value as any })}>
                <option value="one_shot">one-shot (this event only)</option>
                <option value="persistent">persistent (this boundary onward)</option>
              </select>
            </label>
            <span className="faint dbg-edit-action-help">{ACTIONS.find((a) => a.id === draft.action)?.help}</span>
          </div>

          <div className="row dbg-edit-params">
            {draft.action === "scalar" && (
              <label className="dbg-inline-label"><span className="faint">finite scalar value</span>
                <input className="input mono" aria-label="Scalar value" value={draft.value} onChange={(e) => ctl.updateEditDraft({ value: e.target.value })} />
              </label>
            )}
            {draft.action === "multiply" && (
              <label className="dbg-inline-label"><span className="faint">factor</span>
                <input className="input mono" aria-label="Multiply factor" value={draft.factor} onChange={(e) => ctl.updateEditDraft({ factor: e.target.value })} />
              </label>
            )}
            {draft.action === "clamp" && (
              <>
                <label className="dbg-inline-label"><span className="faint">min (optional)</span>
                  <input className="input mono" aria-label="Clamp min" value={draft.min} onChange={(e) => ctl.updateEditDraft({ min: e.target.value })} />
                </label>
                <label className="dbg-inline-label"><span className="faint">max (optional)</span>
                  <input className="input mono" aria-label="Clamp max" value={draft.max} onChange={(e) => ctl.updateEditDraft({ max: e.target.value })} />
                </label>
              </>
            )}
            {draft.action === "noise" && (
              <>
                <label className="dbg-inline-label"><span className="faint">seed (integer)</span>
                  <input className="input mono" aria-label="Noise seed" value={draft.seed} onChange={(e) => ctl.updateEditDraft({ seed: e.target.value })} />
                </label>
                <label className="dbg-inline-label"><span className="faint">std</span>
                  <input className="input mono" aria-label="Noise std" value={draft.std} onChange={(e) => ctl.updateEditDraft({ std: e.target.value })} />
                </label>
              </>
            )}
            {(draft.action === "paste" || draft.action === "slice") && (
              <label className="dbg-edit-textarea-label">
                <span className="faint">{draft.action === "paste" ? "paste JSON array / CSV / whitespace numbers" : "slice values as JSON array matching shape"}</span>
                <textarea className="input mono" aria-label="Paste or slice values" rows={3} value={draft.paste} onChange={(e) => ctl.updateEditDraft({ paste: e.target.value })} />
              </label>
            )}
            {(draft.action === "zero" || draft.action === "restore") && <span className="faint">No parameters; selection is validated before any mutation.</span>}
          </div>

          <div className="row dbg-edit-selection">
            <span className="faint">Selection:</span>
            {draft.action === "scalar" && slice.selectedCell ? (
              <span className="pill mono">cell [{slice.selectedCell.coord.join(", ")}] exact {slice.selectedCell.exact}</span>
            ) : slice.view ? (
              <span className="pill mono">{slice.view.kind} [{slice.view.shape.join("×") || "scalar"}] axes {slice.view.axes.join(", ") || "scalar"} · {slice.view.numel} cell(s)</span>
            ) : (
              <span className="pill warn">no applied tensor selection; apply a slice selection or pick a scalar cell</span>
            )}
            {slice.selectedCell && draft.action !== "scalar" && (
              <span className="faint">selected cell [{slice.selectedCell.coord.join(", ")}] is available for scalar edits</span>
            )}
          </div>

          <div className="row dbg-edit-actions">
            <button type="button" className="btn sm" onClick={() => void ctl.fetchEditPreview()} disabled={!liveReady || edit.previewLoading}>
              {edit.previewLoading ? "Previewing…" : "Preview"}
            </button>
            <button
              type="button"
              id="dbg-edit-apply"
              className="btn sm primary"
              disabled={!liveReady || edit.busy || (!preview && !edit.previewError)}
              onClick={() => void ctl.applyCounterfactualEdit(draft.autoRun)}
              title="Explicitly commit the edit to an isolated child run and recompute from the earliest dependency; parent untouched"
            >
              {edit.busy ? "Working…" : "Apply edit"}
            </button>
            <label className="dbg-inline-label" title="Run the child replay to compare immediately; disable to step manually">
              <input type="checkbox" checked={draft.autoRun} onChange={(e) => ctl.updateEditDraft({ autoRun: e.target.checked })} />
              <span>run to compare on Apply</span>
            </label>
            <button type="button" className="btn sm" id="dbg-edit-undo" disabled={!liveReady || edit.busy || !canUndo} onClick={() => void ctl.undoCounterfactualEdit()}>
              Undo{ws ? ` (${ws.undo_count})` : ""}
            </button>
            <button type="button" className="btn sm" id="dbg-edit-redo" disabled={!liveReady || edit.busy || !canRedo} onClick={() => void ctl.redoCounterfactualEdit()}>
              Redo{ws ? ` (${ws.redo_count})` : ""}
            </button>
            <button type="button" className="btn sm ghost" id="dbg-edit-reset" disabled={!liveReady || edit.busy || activeEdits.length === 0} onClick={() => void ctl.resetCounterfactualEdits()}>
              Reset
            </button>
          </div>

          {edit.error && (
            <div className="dbg-error-box" role="alert" data-edit-error>
              <strong>Edit rejected</strong>
              <span>{edit.error}</span>
              <span className="faint">Atomic: no workspace edit, child state, parent session, cache or RNG changed.</span>
            </div>
          )}
          {edit.notice && <div className="dbg-slice-notice" role="status" data-edit-notice>{edit.notice}</div>}

          {edit.previewError && (
            <div className="dbg-error-box" role="alert" data-edit-preview-error>
              <strong>Preview validation</strong>
              <span>{edit.previewError}</span>
            </div>
          )}
          {preview && (
            <div className="dbg-edit-preview" data-edit-preview>
              <div className="dbg-subhead">
                <span>Debounced preview · read-only · explicit commit required</span>
                <span className="pill accent">rev {preview.revision} · {preview.cursor}</span>
              </div>
              <div className="row dbg-edit-pills">
                <span className="pill ok">valid {preview.action}</span>
                <span className="pill">{preview.timing} · {preview.scope}</span>
                <span className="pill mono">dtype {preview.dtype.dtype} ({preview.dtype.kind}) · finite only · range [{fmtNum(preview.dtype.min)}, {fmtNum(preview.dtype.max)}]</span>
                <span className="pill">selection [{preview.selected_shape.join("×") || "scalar"}] · {preview.selected_count} cell(s)</span>
                <span className="pill ghost">order #{preview.order}</span>
                {preview.duplicate_of && <span className="pill warn">duplicate of {preview.duplicate_of} · Apply will not compound</span>}
              </div>
              <div className="dbg-hist-kv">
                <span>affected coordinates <b className="mono">{preview.affected_coordinates.slice(0, 8).map((c) => `[${c.join(",")}]`).join(" ") || "—"}{preview.affected_truncated ? ` … +${preview.selected_count - preview.affected_coordinates.length}` : ""}</b></span>
                <span>governing boundary <b>#{preview.governing_input.event_index} {preview.governing_input.operation}</b> · parents <b className="mono">{preview.governing_input.input_parents.slice(0, 3).map((x) => x.slice(0, 28)).join(", ") || "entry boundary"}</b></span>
                <button
                  type="button"
                  className="btn sm ghost"
                  onClick={() => {
                    ctl.selectEvent(preview.governing_input.event_index);
                    void ctl.inspectTensorEvent(preview.governing_input.event_index);
                  }}
                  title="Link to the governing boundary input event"
                >
                  Inspect governing #{preview.governing_input.event_index}
                </button>
                <span className="faint">{preview.governing_input.note}</span>
              </div>
              {preview.conflicts.length > 0 && (
                <div className="row dbg-edit-conflicts">
                  <span className="faint">order / conflicts:</span>
                  {preview.conflicts.map((c: any) => (
                    <span className={`pill ${c.duplicate ? "warn" : c.overlap ? "accent" : "ghost"}`} key={String(c.id)}>
                      {c.id} · #{c.order} {c.action} · {c.relation}
                    </span>
                  ))}
                </div>
              )}
              {preview.target_preview.cells.length > 0 && (
                <div className="dbg-edit-table-scroll">
                  <table className="dbg-chart-table dbg-edit-table">
                    <thead><tr><th>target coord</th><th>before (parent)</th><th>after (preview)</th><th>signed delta</th><th>changed</th></tr></thead>
                    <tbody>
                      {preview.target_preview.cells.slice(0, 12).map((c) => (
                        <tr key={c.flat_index} className={c.changed ? "match" : ""}>
                          <td className="mono">[{c.coord.join(", ")}]</td>
                          <td className="mono" title={c.before_exact}>{fmtNum(c.before)}</td>
                          <td className="mono" title={c.after_exact}>{fmtNum(c.after)}</td>
                          <td className="mono" title={c.delta_exact ?? ""}>{fmtNum(c.delta)}</td>
                          <td>{c.changed ? "yes" : "no"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {activeEdits.length > 0 && (
            <div className="dbg-edit-stack" data-edit-stack>
              <div className="dbg-subhead">
                <span>Active edit stack ({activeEdits.length}) · ordered copy-on-write transforms from parent boundary tensors</span>
                <span className="faint">undo {ws?.undo_count ?? 0} · redo {ws?.redo_count ?? 0}</span>
              </div>
              {activeEdits.map((e: any) => (
                <div className="dbg-edit-stack-row" key={e.id}>
                  <span className="pill accent">#{e.order} {e.id}</span>
                  <span className="pill">{e.action}</span>
                  <span className="pill ghost">{e.timing} · {e.scope}</span>
                  <span className="faint">event #{e.target?.event_index} {e.target?.operation} · {actionParamsSummary(e)}</span>
                </div>
              ))}
            </div>
          )}

          {ws && ws.active && (
            <div className="dbg-edit-child" data-edit-child>
              <div className="dbg-subhead">
                <span>Isolated child replay ({ws.child?.status ?? "pending"})</span>
                <span className="faint">
                  source {String(ws.child?.source_checkpoint ?? "?")} @ event {String(ws.child?.source_checkpoint_event ?? "?")} · computed through #{String(ws.child?.computed_through_event ?? "—")} · unchanged before edit {String(ws.child?.unchanged_before_edit ?? "—")} · diverged events {String(ws.child?.diverged_events ?? "—")}
                </span>
              </div>
              <div className="row dbg-edit-child-actions">
                <button type="button" className="btn sm" id="dbg-edit-step-child" disabled={!liveReady || edit.busy} onClick={() => void ctl.stepCounterfactualChild()}>
                  Step child
                </button>
                <button type="button" className="btn sm" id="dbg-edit-run-child" disabled={!liveReady || edit.busy} onClick={() => void ctl.runCounterfactualChild(512)}>
                  Run to compare
                </button>
                <span className="faint">
                  Parent {ws.parent?.run_id ?? "?"} b{ws.parent?.branch ?? "?"} untouched · child {ws.child?.run_id ?? "?"} b{ws.child?.branch ?? "?"} · {String(ws.child?.rng_policy ?? "isolated RNG")}
                </span>
              </div>
              {comparison && (
                <>
                  <div className="row dbg-edit-pills">
                    <span className="pill accent" data-edit-parent-child>explicit parent-child comparison</span>
                    <span className="pill ok">parent untouched</span>
                    <span className="pill">unchanged before edit {comparison.child?.unchanged_before_edit ?? "—"}</span>
                    <span className="pill">first diverged #{comparison.child?.first_diverged_event ?? "—"}</span>
                    <span className="pill">child through #{comparison.child?.computed_through_event ?? "—"}</span>
                    <span className="pill ghost">distinct from same-control slice baseline / stale data</span>
                  </div>
                  <div className="row dbg-edit-cmp-tabs">
                    {cmpEvents.map((ev) => (
                      <button
                        type="button"
                        key={ev.event_index}
                        className={`btn sm ${ev.event_index === cmpIdx ? "primary" : "ghost"}`}
                        onClick={() => setCmpIdx(ev.event_index)}
                        title={ev.pending ? "Child replay has not reached this boundary yet" : `parent ${ev.parent_fingerprint ?? "—"} / child ${ev.child_fingerprint ?? "—"}`}
                      >
                        #{ev.event_index} {ev.operation} · {ev.computed ? (ev.changed ? `Δ ${ev.comparison?.changed_count ?? "?"}` : "unchanged") : "pending"}
                      </button>
                    ))}
                  </div>
                  {selectedCmp && (
                    <div className="dbg-edit-comparison" data-edit-comparison data-edit-event={selectedCmp.event_index}>
                      <div className="dbg-hist-kv">
                        <span>event <b>#{selectedCmp.event_index} {selectedCmp.operation}</b> · axes <b>{selectedCmp.axes.join(", ") || "scalar"}</b> · shape <b>[{selectedCmp.shape.join("×") || "scalar"}]</b></span>
                        <span>parent fingerprint <b className="mono">{String(selectedCmp.parent_fingerprint ?? "—").slice(0, 26)}</b> · child <b className="mono">{String(selectedCmp.child_fingerprint ?? "—").slice(0, 26)}</b></span>
                        <span>parent metrics max <b>{fmtNum(selectedCmp.parent_metrics?.max)}</b> · child max <b>{fmtNum(selectedCmp.child_metrics?.max)}</b></span>
                        {selectedCmp.comparison && (
                          <span>changed <b>{selectedCmp.comparison.changed_count}/{selectedCmp.comparison.total}</b> · max |Δ| <b>{fmtNum(selectedCmp.comparison.max_abs_delta)}</b> · L2 Δ <b>{fmtNum(selectedCmp.comparison.l2_delta)}</b> · mean Δ <b>{fmtNum(selectedCmp.comparison.mean_delta)}</b></span>
                        )}
                      </div>
                      {!selectedCmp.computed && <div className="faint">Pending: child replay has not reached this event yet. Use Step child or Run to compare.</div>}
                      {selectedCmp.computed && selectedCmp.cells && selectedCmp.cells.length > 0 && (
                        <>
                          <div className="row dbg-edit-chart-controls">
                            <button type="button" className={`btn sm ${chartMode === "after" ? "primary" : "ghost"}`} onClick={() => setChartMode("after")}>After (baseline before)</button>
                            <button type="button" className={`btn sm ${chartMode === "delta" ? "primary" : "ghost"}`} onClick={() => setChartMode("delta")}>Signed Δ (after − before)</button>
                            <span className="pill ghost">pinned before / after / signed Δ for event #{selectedCmp.event_index}</span>
                            <span className="faint">Bounded cell view · labels: before = parent replay, after = isolated child, Δ = after − before in float64</span>
                          </div>
                          {chartBundle && selectedCmp.comparison?.comparable && (
                            <ChartSvg
                              chart={chartBundle.chart}
                              scale={chartBundle.chart.scale}
                              activeRange={chartBundle.range}
                              activeRangePlot={{ pMin: chartBundle.range.min, pMax: chartBundle.range.max }}
                              activeIndex={-1}
                              selectedCell={null}
                              matchedBinIndex={null}
                              drag={null}
                              clipId={clipId}
                              brush={null}
                              selectedBin={null}
                              baselineSeries={baselineSeries as any}
                              svgRef={svgRef}
                              onBgPointerDown={() => {}}
                              onBgPointerMove={() => {}}
                              onBgPointerUp={() => {}}
                              onSelectPoint={() => {}}
                              onDrillBin={() => {}}
                              bins={[]}
                              heatCells={[]}
                              points={chartBundle.points}
                              precision={6}
                              scientific={false}
                            />
                          )}
                          <div className="dbg-edit-table-scroll">
                            <table className="dbg-chart-table dbg-edit-table" data-edit-compare-table>
                              <thead>
                                <tr><th>coord</th><th>before (parent)</th><th>after (child)</th><th>signed Δ</th><th>changed</th></tr>
                              </thead>
                              <tbody>
                                {selectedCmp.cells.slice(0, 120).map((c) => (
                                  <tr key={c.flat_index} className={c.changed ? "match" : ""}>
                                    <td className="mono">[{c.coord.join(", ")}]</td>
                                    <td className="mono" title={`exact ${c.before_exact}`}>{fmtNum(c.before)}</td>
                                    <td className="mono" title={`exact ${c.after_exact}`}>{fmtNum(c.after)}</td>
                                    <td className="mono" title={`exact ${c.delta_exact ?? "unavailable"}`}>{fmtNum(c.delta)}</td>
                                    <td>{c.changed ? "yes" : "no"}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                          {selectedCmp.comparison?.truncated && (
                            <div className="faint">Showing bounded {selectedCmp.comparison.returned_cells}/{selectedCmp.comparison.total} cells; full counts and signed summaries remain exact over every element.</div>
                          )}
                        </>
                      )}
                    </div>
                  )}
                  {(comparison.metadata_events?.length ?? 0) > 0 && (
                    <div className="dbg-edit-meta-events">
                      <div className="dbg-subhead"><span>Recorded downstream metadata comparison</span><span className="faint">isolated RNG state cloned from checkpoint; edit noise uses a local seeded generator</span></div>
                      {comparison.metadata_events!.map((me) => (
                        <div key={me.event_index} className="dbg-edit-meta-row">
                          <span className="pill">#{me.event_index} {me.operation}</span>
                          <span className={`pill ${me.changed ? "warn" : "ghost"}`}>{me.changed ? "changed" : "unchanged"}</span>
                          <span className="faint mono">parent {JSON.stringify(me.parent ?? null).slice(0, 160)}</span>
                          <span className="faint mono">child {JSON.stringify(me.child ?? null).slice(0, 160)}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}
