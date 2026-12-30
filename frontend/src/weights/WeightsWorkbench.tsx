import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card, Check, Seg } from "../components/ui";
import { Histogram, LineChart } from "../components/charts";
import { controlApi } from "../control";
import { refreshStatus } from "../debug/controller";

type Mode = "v1" | "control";
type AnyObj = Record<string, any>;

let weightsCmdSeq = 0;
function newCmd(prefix: string): string {
  weightsCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${weightsCmdSeq.toString(36)}`.slice(0, 100);
}

function errText(e: any): string {
  const body = e?.data;
  const err = body?.error;
  if (err && typeof err === "object") {
    const details = err.details || {};
    const reason = details.reason ? ` (${details.reason})` : "";
    return `${err.code || "error"}: ${err.message || body?.detail || e?.message || "request failed"}${reason}`;
  }
  return String(body?.detail || e?.message || e || "request failed");
}

function isAbortError(e: any): boolean {
  return e?.name === "AbortError" || /aborted|cancelled/i.test(String(e?.message || ""));
}

function isTransientControlRace(e: any): boolean {
  const err = e?.data?.error || {};
  const status = Number(e?.status ?? err.status ?? 0);
  return status === 409 || err.code === "stale" || err.code === "busy";
}

function strictInt(raw: string): number | null {
  const s = raw.trim();
  if (!/^-?\d+$/.test(s)) return null;
  const n = Number(s);
  return Number.isSafeInteger(n) ? n : null;
}

function strictNum(raw: string): number | null {
  const s = raw.trim();
  if (!s) return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function fmtCell(v: any, digits = 6): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "string") return v;
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v !== "number") return String(v);
  if (Number.isNaN(v)) return "NaN";
  if (!Number.isFinite(v)) return v > 0 ? "∞" : "−∞";
  if (Object.is(v, -0)) return "-0";
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return v.toExponential(Math.max(1, digits - 1));
  return String(Number(v.toPrecision(digits)));
}

function fmtBytes(n: any): string {
  const v = Number(n);
  if (!Number.isFinite(v)) return "—";
  if (v < 1024) return `${v} B`;
  if (v < 1024 * 1024) return `${(v / 1024).toFixed(2)} KB`;
  if (v < 1024 * 1024 * 1024) return `${(v / (1024 * 1024)).toFixed(2)} MB`;
  return `${(v / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function pct(v: any, digits = 2): string {
  const n = Number(v);
  if (!Number.isFinite(n)) return "—";
  return `${(n * 100).toFixed(digits)}%`;
}

function shortName(n: string): string {
  return String(n).replace(/^model\.(layers\.\d+\.)?/, "").replace(/\.weight$/, "");
}

function StatPill({ label, children, title }: { label: string; children: React.ReactNode; title?: string }) {
  return (
    <span className="pill" title={title || label}>
      <span className="faint">{label} </span>
      <b className="num">{children}</b>
    </span>
  );
}

function NumField({ label, value, onChange, testId, width = 72, step = 1 }: {
  label: string; value: string; onChange: (v: string) => void; testId: string; width?: number; step?: number;
}) {
  return (
    <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
      <span className="faint">{label}</span>
      <input
        type="number"
        step={step}
        className="input num"
        style={{ width, padding: "3px 5px", height: 26 }}
        data-testid={testId}
        aria-label={label}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      />
    </label>
  );
}

const OPS = ["quantize", "low_rank", "prune", "noise", "shuffle", "scale", "blocks", "rows", "cells", "reset", "reset_all"] as const;
type PatchOp = (typeof OPS)[number];

function renderDetails(d: AnyObj) {
  if (!d) return null;
  if (d.op === "quantize") {
    return (
      <div className="col" style={{ gap: 6 }}>
        <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="weights-quant-diag">
          <StatPill label="bit width">{String(d.bits)}</StatPill>
          <StatPill label="group axis">{String(d.group_axis)}</StatPill>
          <StatPill label="group axes">[{String((d.group_axes || []).join(", "))}]</StatPill>
          <StatPill label="reduce axes">[{String((d.reduce_axes || []).join(", "))}]</StatPill>
          <StatPill label="rounding">{String(d.rounding)}</StatPill>
          <StatPill label="symmetric">{String(!!d.symmetric)}</StatPill>
          <StatPill label="q range">[{String(d.qmin)}, {String(d.qmax)}]</StatPill>
          <StatPill label="groups">{String(d.group_count)}</StatPill>
          <StatPill label="clipping low/high/total">{`${d.clipping?.low ?? 0}/${d.clipping?.high ?? 0}/${d.clipping?.total ?? 0}`}</StatPill>
          <StatPill label="zero-pt clamped groups">{String(d.zero_point_clipping?.groups_clamped ?? 0)}</StatPill>
          <StatPill label="constant groups">{String(d.constant_groups ?? 0)}</StatPill>
          <StatPill label="constant max err">{fmtCell(d.constant_group_max_error, 6)}</StatPill>
        </div>
        <div className="small">
          <span className="label">scales</span>{" "}
          <span className="mono">
            count {String(d.scales_summary?.count ?? "—")} · min {fmtCell(d.scales_summary?.min, 6)} · max {fmtCell(d.scales_summary?.max, 6)} · mean {fmtCell(d.scales_summary?.mean, 6)}
            {(d.scales || []).length > 0 && <> · first [{((d.scales || []).slice(0, 8).map((v: any) => fmtCell(v, 4))).join(", ")}]</>}
          </span>
        </div>
        <div className="small">
          <span className="label">zero points</span>{" "}
          <span className="mono">
            count {String(d.zero_points_summary?.count ?? "—")} · min {fmtCell(d.zero_points_summary?.min, 4)} · max {fmtCell(d.zero_points_summary?.max, 4)} · unique {String(d.zero_points_summary?.unique_count ?? "—")}
            {(d.zero_points || []).length > 0 && <> · first [{((d.zero_points || []).slice(0, 8).map((v: any) => fmtCell(v, 3))).join(", ")}]</>}
          </span>
        </div>
        <div className="small">
          <span className="label">negative extremes</span>{" "}
          <span className="mono">
            min {fmtCell(d.negative_extremes?.min, 6)} · max {fmtCell(d.negative_extremes?.max, 6)} · quantized [{String(d.negative_extremes?.min_quantized)}..{String(d.negative_extremes?.max_quantized)}] · low clippings {String(d.negative_extremes?.low_clipped_count ?? 0)}
          </span>
        </div>
        <div className="small">
          <span className="label">reconstruction error</span>{" "}
          <span className="mono">max {fmtCell(d.reconstruction_error?.max_abs, 6)} · mean {fmtCell(d.reconstruction_error?.mean_abs, 6)} · rel L2 {fmtCell(d.reconstruction_error?.rel_l2, 6)}</span>
        </div>
        <div className="small faint">
          {(d.simulated_memory?.labels?.simulated) || "simulated packed storage estimate; materialized edit stays float32"}
        </div>
      </div>
    );
  }
  if (d.op === "low_rank") {
    return (
      <div className="col" style={{ gap: 4 }} data-testid="weights-lowrank-diag">
        <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
          <StatPill label="rank">{`${d.rank} / ${d.full_rank}`}</StatPill>
          <StatPill label="energy captured">{fmtCell(d.energy_captured, 8)}</StatPill>
          <StatPill label="approximation">{String(!!d.approximation)}</StatPill>
          <StatPill label="exact full rank">{String(!!d.exact_full_rank)}</StatPill>
          <StatPill label="recon max |Δ|">{fmtCell(d.reconstruction_error?.max_abs, 6)}</StatPill>
          <StatPill label="recon rel L2">{fmtCell(d.reconstruction_error?.rel_l2, 6)}</StatPill>
        </div>
        <span className="small faint">{String(d.label || "")}</span>
      </div>
    );
  }
  if (d.op === "prune") {
    return (
      <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="weights-prune-diag">
        <StatPill label="fraction">{fmtCell(d.fraction, 4)}</StatPill>
        <StatPill label="threshold">{fmtCell(d.threshold, 6)}</StatPill>
        <StatPill label="zeroed nonzeros">{String(d.zeroed_nonzero_count)}</StatPill>
        <StatPill label="sparsity before/after">{`${pct(d.sparsity_before)} → ${pct(d.sparsity_after)}`}</StatPill>
      </div>
    );
  }
  return (
    <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
      {Object.entries(d)
        .filter(([k, v]) => k !== "simulated_memory" && k !== "reconstruction_error" && k !== "label" && (typeof v === "string" || typeof v === "number" || typeof v === "boolean"))
        .slice(0, 12)
        .map(([k, v]) => <StatPill key={k} label={k}>{fmtCell(v, 5)}</StatPill>)}
      {d.region && <StatPill label="region">{`r ${d.region.r0}:${d.region.r1} · c ${d.region.c0}:${d.region.c1}`}</StatPill>}
    </div>
  );
}

function PatchResultView({ patch }: { patch: AnyObj }) {
  if (!patch) return null;
  const mem = patch.memory || {};
  const diags = patch.diagnostics || [];
  return (
    <div className="col" style={{ gap: 8 }}>
      <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
        <span className="pill accent">{String(patch.op)}</span>
        <StatPill label="targets">{String((patch.expanded_targets || patch.targets || []).length)}</StatPill>
        <StatPill label="changed values">{String(patch.changed_values ?? 0)}</StatPill>
        <StatPill label="recon max |Δ|">{fmtCell(patch.reconstruction_error?.max_abs, 6)}</StatPill>
        <StatPill label="recon rel L2">{fmtCell(patch.reconstruction_error?.rel_l2, 6)}</StatPill>
        <StatPill label="actual edited bytes">{fmtBytes(mem.actual_edited_bytes)}</StatPill>
        <StatPill label="original bf16 bytes">{fmtBytes(mem.original_storage_bytes)}</StatPill>
        {mem.simulated_applicable ? (
          <StatPill label="simulated bytes">{fmtBytes(mem.simulated_bytes)}</StatPill>
        ) : (
          <span className="pill">simulated memory n/a</span>
        )}
      </div>
      <span className="small faint">
        actual = materialized float32 edits in Model.W; {mem.simulated_applicable ? `simulated = ${fmtBytes(mem.simulated_bytes)} packed/factor estimate (not allocated, no native low-bit kernel)` : "originals stay immutable in bf16"}
      </span>
      {diags.map((dg: AnyObj, i: number) => (
        <div key={`${dg.name}-${i}`} className="col" style={{ gap: 4, borderTop: "1px solid var(--border)", paddingTop: 6 }}>
          <div className="row small" style={{ gap: 6, flexWrap: "wrap" }}>
            <span className="mono">{String(dg.name)}</span>
            <span className="faint">{(dg.names || []).length > 1 ? `aliases: ${(dg.names || []).join(", ")}` : ""}</span>
            <StatPill label="shape">{(dg.shape || []).join("×")}</StatPill>
            <StatPill label="changed">{String(dg.changed_values)}</StatPill>
            <StatPill label="recon max |Δ|">{fmtCell(dg.reconstruction_error?.max_abs, 6)}</StatPill>
          </div>
          {renderDetails(dg.details)}
        </div>
      ))}
    </div>
  );
}

function EffectView({ effect }: { effect: AnyObj }) {
  if (!effect) return null;
  if (!effect.measured) {
    return <span className="small faint">Model effect not measured ({String(effect.reason || "include_model disabled")}).</span>;
  }
  const c = effect.comparison || {};
  const r = effect.restore || null;
  const rc = r?.comparison || null;
  return (
    <div className="col" style={{ gap: 6 }} data-testid="weights-effect">
      <div className="small">
        <span className="label">held-out probe</span>{" "}
        <span className="mono">“{String(effect.probe?.text || "")}” · {String(effect.probe?.token_count ?? 0)} tokens · logits at last token</span>
      </div>
      <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
        <span className="pill">before top-1: {String(c.b?.top1_text ?? "—")} {fmtCell(c.b?.top1_prob, 4)}</span>
        <span className="pill accent">after top-1: {String(c.a?.top1_text ?? "—")} {fmtCell(c.a?.top1_prob, 4)}</span>
        <StatPill label="max |Δlogit|">{fmtCell(c.max_abs_diff, 6)}</StatPill>
        <StatPill label="mean |Δlogit|">{fmtCell(c.mean_abs_diff, 6)}</StatPill>
        <StatPill label="rel L2">{fmtCell(c.rel_l2_diff, 6)}</StatPill>
        <StatPill label="top-1 match">{String(!!c.top1_match)}</StatPill>
        <StatPill label="exact equal">{String(!!c.exact_equal)}</StatPill>
      </div>
      {r && (
        <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="weights-restore-row">
          <span className={`pill ${r.restored_exact ? "ok" : "warn"}`} data-testid="weights-restore-pill">
            restore held-out logits: {r.restored_exact ? "exact match" : "differs"}
          </span>
          <StatPill label="restored max |Δlogit|">{fmtCell(rc?.max_abs_diff, 6)}</StatPill>
          <StatPill label="restored exact equal">{String(!!rc?.exact_equal)}</StatPill>
        </div>
      )}
      <span className="small faint">
        {String(effect.labels?.measurement || "authoritative Python forward on held-out probe")}
      </span>
    </div>
  );
}

export function WeightsWorkbench({ mode, compact = false }: { mode: Mode; compact?: boolean }) {
  const labState = useLab((s) => s.state);
  const labInfo = useLab((s) => s.info);
  const labRev = useLab((s) => s.rev);
  const snap = useLab((s) => s.debug.snapshot);
  const cap = useLab((s) => s.debug.capability);
  const ownershipLost = useLab((s) => s.debug.ownershipLost);
  const pendingMap = useLab((s) => s.debug.pending);
  const pendingBusy = useMemo(() => Object.values(pendingMap || {}).some((p: any) => p && p.status === "inflight"), [pendingMap]);

  const editorFocus = useLab((s) => s.editorFocus);
  const clearEditorFocus = useLab((s) => s.clearEditorFocus);
  const rootRef = useRef<HTMLDivElement>(null);
  const [selectedName, setSelectedName] = useState("model.layers.0.mlp.down_proj.weight");
  useEffect(() => {
    const fallback = String(labInfo?.arch?.sample_tensor || "");
    if (fallback && selectedName === "model.layers.0.mlp.down_proj.weight" && fallback !== selectedName) {
      setSelectedName(fallback);
    }
  }, [labInfo?.arch?.sample_tensor]);
  const [rowText, setRowText] = useState("0");
  const [colText, setColText] = useState("0");
  const [refreshNonce, setRefreshNonce] = useState(0);
  const [inspectData, setInspectData] = useState<AnyObj | null>(null);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [inspectBase, setInspectBase] = useState<{ sessionRev: number; revision: number | null; cursor: string | null } | null>(null);
  const [loading, setLoading] = useState(false);
  const reqSeq = useRef(0);

  const [op, setOp] = useState<PatchOp>("quantize");
  const [scope, setScope] = useState<"this" | "same" | "all">("this");
  const [bits, setBits] = useState("4");
  const [groupAxis, setGroupAxis] = useState<"row" | "col" | "tensor">("row");
  const [symmetric, setSymmetric] = useState(false);
  const [factor, setFactor] = useState("0.5");
  const [value, setValue] = useState("0.1");
  const [rank, setRank] = useState("4");
  const [fraction, setFraction] = useState("0.5");
  const [std, setStd] = useState("0.5");
  const [seed, setSeed] = useState("1");
  const [cellsText, setCellsText] = useState("0,0,0.5");
  const [rowsText, setRowsText] = useState("0");
  const [editMode, setEditMode] = useState<"scale" | "zero" | "set" | "add">("scale");
  const [regionEnabled, setRegionEnabled] = useState(false);
  const [r0, setR0] = useState("0"), [r1, setR1] = useState("8"), [c0, setC0] = useState("0"), [c1, setC1] = useState("8");
  const [includeModel, setIncludeModel] = useState(true);
  const [probeText, setProbeText] = useState("The capital of France is Paris.");

  const [previewData, setPreviewData] = useState<AnyObj | null>(null);
  const [previewBase, setPreviewBase] = useState<{ sessionRev: number; revision: number | null; cursor: string | null; patchKey: string } | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const previewAbort = useRef<AbortController | null>(null);
  const previewSeq = useRef(0);
  const [applying, setApplying] = useState(false);
  const [applyError, setApplyError] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<AnyObj | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const controlReady = mode !== "control" || (!!snap && !!cap && !ownershipLost);
  const controlEditable = controlReady && !!snap && (snap.state === "ready" || snap.state === "paused") && !snap.closed;
  const steppingHeld = mode === "control" && (pendingBusy || snap?.state === "running" || snap?.state === "pause_requested");
  const preDrawUnsafe = mode === "control" && !!snap?.weights?.edit_safety?.stale_pre_edit_logits;
  const preDrawMessage = preDrawUnsafe
    ? String(snap?.weights?.edit_safety?.message || "Retained logits were computed with pre-edit weights. Finish draw/append to the next forward boundary or restart so logits are recomputed before editing weights.")
    : null;
  const sessionRevLive = Number(labState?.revision ?? 0);
  const controlKey = snap ? `${snap.control_id}:${snap.revision}:${snap.cursor}:${snap.state}` : "";
  const epoch = mode === "control" ? `${labRev}:${controlKey}` : `${labRev}:${sessionRevLive}`;

  useEffect(() => {
    if (!editorFocus || editorFocus.kind !== "weights" || mode !== "control") return;
    const root = rootRef.current;
    if (root && typeof root.scrollIntoView === "function") root.scrollIntoView({ block: "center" });
    if (editorFocus.tensor) setSelectedName(String(editorFocus.tensor));
    if (editorFocus.row != null && Number.isFinite(Number(editorFocus.row))) setRowText(String(Math.max(0, Math.trunc(Number(editorFocus.row)))));
    if (editorFocus.col != null && Number.isFinite(Number(editorFocus.col))) setColText(String(Math.max(0, Math.trunc(Number(editorFocus.col)))));
    clearEditorFocus(editorFocus.nonce);
  }, [editorFocus, mode, clearEditorFocus]);

  const rowNum = strictInt(rowText);
  const colNum = strictInt(colText);
  const rowSafe = rowNum != null && rowNum >= 0 ? String(rowNum) : "0";
  const colSafe = colNum != null && colNum >= 0 ? String(colNum) : "0";

  // Authoritative inspect/preview/inventory; held while control steps run.
  useEffect(() => {
    if (mode === "control" && !snap) {
      setInspectData(null);
      setInspectError("No live control yet: start a control in Debug to inspect weights or preview/apply reversible patches.");
      setLoading(false);
      return;
    }
    if (mode === "control" && !controlReady) {
      setInspectData(null);
      setInspectError("Control capability unavailable.");
      setLoading(false);
      return;
    }
    if (mode === "control" && steppingHeld) {
      setLoading(false);
      return;
    }
    if (applying) {
      setLoading(false);
      return;
    }
    let cancelled = false;
    let ctrl: AbortController | null = null;
    const seq = ++reqSeq.current;
    setLoading(true);
    setInspectError(null);
    const timer = window.setTimeout(async () => {
      ctrl = new AbortController();
      try {
        const params: AnyObj = { name: selectedName, row: Number(rowSafe), col: Number(colSafe) };
        let body: AnyObj;
        if (mode === "v1") {
          body = await api.post<AnyObj>("/weights/inspect", params, { signal: ctrl.signal });
        } else {
          body = await controlApi.weightsPreview({
            control_id: snap!.control_id,
            owner_capability: cap!,
            command_id: newCmd("weights-inspect"),
            expected_revision: snap!.revision,
            cursor: snap!.cursor,
            op: "inspect",
            params,
          }, { signal: ctrl.signal });
        }
        if (cancelled || ctrl.signal.aborted || seq !== reqSeq.current) return;
        if (mode === "control") {
          if (body.control_id && body.control_id !== snap!.control_id) return;
          if (body.revision != null && Number(body.revision) !== Number(snap!.revision)) return;
          if (body.cursor != null && String(body.cursor) !== String(snap!.cursor)) return;
        } else {
          const cur = Number(useLab.getState().state?.revision ?? NaN);
          if (Number.isFinite(cur) && Number(body.bind?.session_revision ?? body.session_revision) !== cur) return;
        }
        setInspectData(body);
        setInspectBase({
          sessionRev: Number(body.bind?.session_revision ?? body.session_revision ?? 0),
          revision: body.revision != null ? Number(body.revision) : null,
          cursor: body.cursor != null ? String(body.cursor) : null,
        });
      } catch (e: any) {
        if (cancelled || ctrl.signal.aborted || isAbortError(e) || seq !== reqSeq.current) return;
        if (mode === "control" && isTransientControlRace(e)) return;
        setInspectError(errText(e));
      } finally {
        if (!cancelled && seq === reqSeq.current) setLoading(false);
      }
    }, mode === "v1" ? 100 : 60);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      ctrl?.abort();
    };
  }, [mode, epoch, selectedName, rowSafe, colSafe, refreshNonce, controlReady, steppingHeld, applying, cap, snap?.control_id, snap?.revision, snap?.cursor, snap?.state]);

  const inventory: AnyObj[] = inspectData?.inventory || [];
  const summary = inspectData?.summary || null;
  const aliasSummary = inspectData?.alias_summary || null;
  const selected = inspectData?.selected || null;
  const cell = inspectData?.cell?.cell || null;
  const workspace = inspectData?.workspace || (mode === "control" ? snap?.weights : null) || null;
  const bind = inspectData?.bind || {};

  const staleInspect =
    !!inspectData &&
    (mode === "v1"
      ? Number(bind.session_revision ?? inspectBase?.sessionRev ?? -1) !== sessionRevLive
      : !!snap && (Number(inspectBase?.revision ?? -1) !== Number(snap.revision) || String(inspectBase?.cursor ?? "") !== String(snap.cursor)));

  const buildPatch = useCallback((): { op: string; params: AnyObj } | { error: string } => {
    if (!selectedName) return { error: "select a tensor first" };
    const names = (() => {
      if (op === "reset_all") return null;
      if (scope === "this") return [selectedName];
      if (!inventory.length) return [selectedName];
      if (scope === "all") return inventory.map((t) => t.name);
      const m = selectedName.match(/^model\.layers\.\d+\.(.+)$/);
      const same = m ? inventory.filter((t) => /^model\.layers\.\d+\./.test(t.name) && t.name.endsWith("." + m[1])).map((t) => t.name) : [selectedName];
      return same.length ? same : [selectedName];
    })();
    const p: AnyObj = {};
    if (names) p.names = names;
    if (op === "cells") {
      const cells: number[][] = [];
      for (const chunk of cellsText.split(/[;\n]+/).map((s) => s.trim()).filter(Boolean)) {
        const parts = chunk.split(/[,\s]+/).filter(Boolean).map(strictNum);
        if (parts.length !== 3 || parts.some((x) => x == null)) return { error: "cells must be r,c,v triples separated by ';' or newlines" };
        cells.push(parts as number[]);
      }
      if (!cells.length) return { error: "cells requires at least one r,c,v triple" };
      p.cells = cells;
    } else if (op === "rows") {
      const rows = rowsText.split(/[,\s]+/).filter(Boolean).map(strictInt);
      if (!rows.length || rows.some((x) => x == null || x < 0)) return { error: "rows must be comma-separated non-negative integers" };
      p.rows = rows;
      p.mode = editMode;
      if (editMode === "scale") {
        const f = strictNum(factor); if (f == null) return { error: "factor must be finite" };
        p.factor = f;
      } else if (editMode === "set" || editMode === "add") {
        const v = strictNum(value); if (v == null) return { error: "value must be finite" };
        p.value = v;
      }
    } else if (op === "blocks") {
      const ri0 = strictInt(r0), ri1 = strictInt(r1), ci0 = strictInt(c0), ci1 = strictInt(c1);
      if ([ri0, ri1, ci0, ci1].some((x) => x == null)) return { error: "blocks requires integer r0, r1, c0, c1" };
      p.r0 = ri0; p.r1 = ri1; p.c0 = ci0; p.c1 = ci1;
      p.mode = editMode;
      if (editMode === "scale") {
        const f = strictNum(factor); if (f == null) return { error: "factor must be finite" };
        p.factor = f;
      } else if (editMode === "set" || editMode === "add") {
        const v = strictNum(value); if (v == null) return { error: "value must be finite" };
        p.value = v;
      }
    } else if (op === "scale") {
      const f = strictNum(factor); if (f == null) return { error: "factor must be finite" };
      p.factor = f;
    } else if (op === "shuffle") {
      const s = strictInt(seed); if (s == null) return { error: "seed must be an integer" };
      p.seed = s;
    } else if (op === "noise") {
      const s = strictInt(seed); const st = strictNum(std);
      if (s == null) return { error: "seed must be an integer" };
      if (st == null || st < 0) return { error: "std must be a finite number >= 0" };
      p.seed = s; p.std = st;
    } else if (op === "prune") {
      const f = strictNum(fraction); if (f == null || f < 0 || f >= 1) return { error: "fraction must be in [0, 1)" };
      p.fraction = f;
    } else if (op === "low_rank") {
      const r = strictInt(rank); if (r == null || r < 1) return { error: "rank must be a positive integer" };
      p.rank = r;
    } else if (op === "quantize") {
      const b = strictInt(bits); if (b == null || b < 2 || b > 16) return { error: "bits must be an integer in 2..16" };
      p.bits = b; p.group_axis = groupAxis; p.symmetric = symmetric; p.rounding = "nearest_even";
    }
    if (regionEnabled && ["scale", "shuffle", "noise", "prune", "quantize", "low_rank"].includes(op)) {
      const ri0 = strictInt(r0), ri1 = strictInt(r1), ci0 = strictInt(c0), ci1 = strictInt(c1);
      if ([ri0, ri1, ci0, ci1].some((x) => x == null)) return { error: "region requires integer r0, r1, c0, c1" };
      p.r0 = ri0; p.r1 = ri1; p.c0 = ci0; p.c1 = ci1;
    }
    p.include_model = includeModel;
    p.probe_text = probeText;
    return { op, params: p };
  }, [selectedName, scope, inventory, op, cellsText, rowsText, editMode, factor, value, r0, r1, c0, c1, seed, std, fraction, rank, bits, groupAxis, symmetric, regionEnabled, includeModel, probeText]);

  const previewOperation = useCallback(async () => {
    if (mode === "control" && (!controlReady || steppingHeld)) {
      setPreviewError("Pause/ready a live control before previewing weights patches.");
      return;
    }
    if (applying) return;
    const built = buildPatch();
    if ("error" in built) {
      setPreviewError(built.error);
      return;
    }
    previewAbort.current?.abort();
    const ctrl = new AbortController();
    previewAbort.current = ctrl;
    const seq = ++previewSeq.current;
    setPreviewLoading(true);
    setPreviewData(null);
    setPreviewBase(null);
    setPreviewError(null);
    setApplyError(null);
    try {
      let body: AnyObj;
      if (mode === "v1") {
        body = await api.post<AnyObj>("/weights/workspace/preview", {
          op: "preview", params: { op: built.op, ...built.params },
          expected_session_revision: useLab.getState().state?.revision,
        }, { signal: ctrl.signal });
      } else {
        body = await controlApi.weightsPreview({
          control_id: snap!.control_id, owner_capability: cap!,
          command_id: newCmd("weights-preview"), expected_revision: snap!.revision, cursor: snap!.cursor,
          op: "preview", params: { op: built.op, ...built.params },
        }, { signal: ctrl.signal });
      }
      if (ctrl.signal.aborted || seq !== previewSeq.current) return;
      if (mode === "control") {
        if (body.control_id && body.control_id !== snap!.control_id) return;
        if (body.revision != null && Number(body.revision) !== Number(snap!.revision)) return;
        if (body.cursor != null && String(body.cursor) !== String(snap!.cursor)) return;
      }
      setPreviewData(body);
      setPreviewBase({
        sessionRev: Number(useLab.getState().state?.revision ?? NaN),
        revision: snap?.revision ?? null,
        cursor: snap?.cursor ?? null,
        patchKey: JSON.stringify({ op: built.op, params: built.params }),
      });
      setNotice(`Previewed ${built.op} on isolated lightweight clone · live weights/cache untouched · explicit Apply required.`);
    } catch (e: any) {
      if (ctrl.signal.aborted || isAbortError(e) || seq !== previewSeq.current) return;
      if (mode === "control" && isTransientControlRace(e)) return;
      setPreviewError(errText(e));
    } finally {
      if (seq === previewSeq.current) setPreviewLoading(false);
    }
  }, [mode, controlReady, steppingHeld, applying, buildPatch, snap, cap]);

  const stalePreview =
    !!previewData &&
    !!previewBase &&
    (mode === "v1"
      ? Number(previewBase.sessionRev) !== sessionRevLive || JSON.stringify(buildPatch()) !== previewBase.patchKey
      : !snap || Number(previewBase.revision) !== Number(snap.revision) || String(previewBase.cursor) !== String(snap.cursor) || JSON.stringify(buildPatch()) !== previewBase.patchKey);

  const applyOperation = useCallback(async () => {
    if (previewLoading) { setApplyError("Wait for the current preview to finish before applying."); return; }
    if (!previewData || stalePreview || !previewBase) { setApplyError("Preview again from the current revision before applying."); return; }
    if (mode === "control" && !controlEditable) { setApplyError("Pause/ready a live control before applying weights patches."); return; }
    const built = buildPatch();
    if ("error" in built) { setApplyError(built.error); return; }
    setApplying(true);
    setApplyError(null);
    setNotice(null);
    try {
      if (mode === "v1") {
        const body = await api.post<AnyObj>("/weights/workspace/command", {
          command_id: newCmd("weights-apply"), op: "apply",
          params: { op: built.op, ...built.params },
          expected_session_revision: useLab.getState().state?.revision,
        });
        if (body.state) useLab.getState().setState(body.state);
        setLastResult(body);
        setPreviewData(null); setPreviewBase(null);
        setNotice(`Applied ${built.op} to live weights · model v${body.model_version} · cache event ${body.cache_invalidation?.event?.seq ?? "—"} · workspace rev ${body.workspace_revision ?? "—"} · command ${body.command?.id ?? "?"} (replayed ${String(!!body.command?.replayed)}).`);
        setRefreshNonce((n) => n + 1);
      } else {
        const body = await controlApi.weightsApply({
          control_id: snap!.control_id, owner_capability: cap!,
          command_id: newCmd("weights-apply"), expected_revision: snap!.revision, cursor: snap!.cursor,
          op: "apply", params: { op: built.op, ...built.params },
        });
        const wr = body.weights_result || null;
        setLastResult({ ...(wr || {}), snapshot_revision: body.revision, snapshot_cursor: body.cursor, session_revision: body.session_revision, model_version: (body as any).model_version, cache_version: (body as any).cache_version });
        setPreviewData(null); setPreviewBase(null);
        setNotice(`Applied ${built.op} to live control weights · bytes Δ ${fmtBytes(wr?.cache_invalidation?.exact_bytes?.delta)} · event ${wr?.event_index ?? "?"} · checkpoint ${wr?.checkpoint_id ?? "?"} · replay truthful ${String(!!wr?.replay?.truthful)}.`);
        await refreshStatus({ quiet: true, reason: "weights live edit applied" });
        setRefreshNonce((n) => n + 1);
      }
    } catch (e: any) {
      if (mode === "control" && isTransientControlRace(e)) {
        setApplyError(errText(e));
        try { await refreshStatus({ quiet: true, reason: "weights apply race" }); } catch {}
        return;
      }
      setApplyError(errText(e));
    } finally {
      setApplying(false);
    }
  }, [previewLoading, previewData, stalePreview, previewBase, mode, controlEditable, buildPatch, snap, cap]);

  const undoRedo = useCallback(async (which: "undo" | "redo") => {
    if (mode === "control" && !controlEditable) { setApplyError("Pause/ready a live control before undo/redo."); return; }
    setApplying(true); setApplyError(null); setNotice(null);
    try {
      if (mode === "v1") {
        const body = await api.post<AnyObj>("/weights/workspace/command", {
          command_id: newCmd(`weights-${which}`), op: which,
          params: { include_model: includeModel, probe_text: probeText },
          expected_session_revision: useLab.getState().state?.revision,
        });
        if (body.state) useLab.getState().setState(body.state);
        setLastResult(body); setPreviewData(null); setPreviewBase(null);
        setNotice(`${which === "undo" ? "Undid" : "Redid"} last patch · restored held-out logits exact: ${String(!!body.restored?.restored_exact_to_baseline_logits)} · workspace rev ${body.workspace_revision ?? "—"}.`);
        setRefreshNonce((n) => n + 1);
      } else {
        const body = await controlApi.weightsApply({
          control_id: snap!.control_id, owner_capability: cap!,
          command_id: newCmd(`weights-${which}`), expected_revision: snap!.revision, cursor: snap!.cursor,
          op: which, params: { include_model: includeModel, probe_text: probeText },
        });
        const wr = body.weights_result || null;
        setLastResult({ ...(wr || {}), snapshot_revision: body.revision, snapshot_cursor: body.cursor, session_revision: body.session_revision, model_version: (body as any).model_version, cache_version: (body as any).cache_version });
        setPreviewData(null); setPreviewBase(null);
        setNotice(`${which === "undo" ? "Undid" : "Redid"} patch on live control · event ${wr?.event_index ?? "?"} · checkpoint ${wr?.checkpoint_id ?? "?"}.`);
        await refreshStatus({ quiet: true, reason: `weights ${which} applied` });
        setRefreshNonce((n) => n + 1);
      }
    } catch (e: any) {
      if (mode === "control" && isTransientControlRace(e)) {
        setApplyError(errText(e));
        try { await refreshStatus({ quiet: true, reason: `weights ${which} race` }); } catch {}
        return;
      }
      setApplyError(errText(e));
    } finally {
      setApplying(false);
    }
  }, [mode, controlEditable, includeModel, probeText, snap, cap]);

  const undoCount = Number(workspace?.undo_count ?? 0);
  const redoCount = Number(workspace?.redo_count ?? 0);
  const lastPatch = lastResult?.patch || lastResult?.weights_result?.patch || null;
  const lastEffect = lastResult?.effect || lastResult?.weights_result?.effect || null;
  const lastInvalidation = lastResult?.cache_invalidation || lastResult?.weights_result?.cache_invalidation || null;
  const lastShow = lastResult?.weights_result && !lastResult?.patch ? lastResult.weights_result : lastResult;
  const lastPatchData = lastShow?.patch || lastPatch;
  const lastEffectData = lastShow?.effect || lastEffect;
  const lastInvalidationData = lastShow?.cache_invalidation || lastInvalidation;
  const lastRestored = lastShow?.restored || lastResult?.restored || null;

  return (
    <div ref={rootRef} className="col" style={{ gap: 14 }} data-testid="weights-workbench" data-weights-mode={mode} data-editor-anchor="weights">
      <Card
        title={compact ? "Weights audit · inventory, aliases, reversible patches & precision" : "Weights audit · parameter inventory, aliases, reversible patches, precision diagnostics & measured model effects"}
        hint={inspectData ? `bind session r${bind.session_revision ?? "—"} · model v${bind.model_version ?? "—"} · cache v${bind.cache_version ?? "—"} · ws rev ${workspace?.revision ?? 0}` : mode === "control" ? "control-bound live weights" : "your live weights"}
        actions={
          <span className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <button type="button" className="btn sm" data-testid="weights-refresh-btn" onClick={() => setRefreshNonce((n) => n + 1)}>Refresh</button>
            <span className="pill" data-testid="weights-mode-pill">{mode === "control" ? "Debug run" : "live session"}</span>
            <span className="pill">model math in Python</span>
          </span>
        }
      >
        {inspectError && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="weights-inspect-error">
            <strong>Weights inspect unavailable</strong><span>{inspectError}</span>
          </div>
        )}
        {loading && !inspectData && <span className="faint">Loading parameter inventory and alias topology in Python…</span>}
        {inspectData && (
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="weights-bind-row">
            <span className="pill">session rev {String(bind.session_revision ?? "—")}</span>
            <span className="pill">compute rev {String(bind.compute_revision ?? "—")}</span>
            <span className="pill">model v{String(bind.model_version ?? "—")}</span>
            <span className="pill">cache v{String(bind.cache_version ?? "—")}</span>
            <span className="pill">workspace rev {String(workspace?.revision ?? 0)}</span>
            {(staleInspect || steppingHeld) && <span className="pill warn" data-testid="weights-stale-inspect">stale — refresh from current revision</span>}
            {mode === "control" && <span className={`pill ${controlEditable ? "ok" : "warn"}`}>control {String(snap?.state ?? "—")} · safe {String(!!snap?.weights?.boundary?.safe)}</span>}
          </div>
        )}
        <div className="small faint" style={{ marginTop: 6 }}>
          Originals stay immutable in bf16; live compute tensors are float32 in Python. Preview and diagnostics run on isolated lightweight clones; applying mutates live weights atomically, records a cache invalidate event with exact bytes, and in control mode records a weights_edit event + checkpoint.
        </div>
      </Card>

      {notice && (
        <div className="dbg-alert dbg-alert-info" role="status">
          <span>{notice}</span>
          <button type="button" className="btn sm ghost" onClick={() => setNotice(null)}>Dismiss</button>
        </div>
      )}

      {summary && (
        <Card title="Parameter inventory & alias topology" hint="true tied storage vs equal values with distinct storage">
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="weights-summary-row">
            <StatPill label="tensors">{String(summary.tensor_count)}</StatPill>
            <StatPill label="parameters">{Number(summary.parameter_count ?? 0).toLocaleString()}</StatPill>
            <StatPill label="trainable tensors">{String(summary.trainable_tensors)}</StatPill>
            <StatPill label="compute dtype">{String(summary.compute_dtype)}</StatPill>
            <StatPill label="storage dtype">{String(summary.storage_dtype)}</StatPill>
            <StatPill label="compute bytes">{fmtBytes(summary.compute_bytes)}</StatPill>
            <StatPill label="original storage bytes">{fmtBytes(summary.original_storage_bytes)}</StatPill>
            <StatPill label="modified">{String(summary.modified_count)}</StatPill>
            <span className={`pill ${aliasSummary?.tied_embeddings?.alias_kind === "true_tied_storage" ? "ok" : aliasSummary?.tied_embeddings?.alias_kind === "equal_values_distinct_storage" ? "warn" : ""}`} data-testid="weights-alias-pill">
              embedding/head alias: {String(aliasSummary?.tied_embeddings?.alias_kind ?? "—")}
            </span>
          </div>
          <div className="small" style={{ marginTop: 6 }}>
            <b>{String(aliasSummary?.tied_embeddings?.a || "embed")}</b> ↔ <b>{String(aliasSummary?.tied_embeddings?.b || "lm_head")}</b> · config tie {String(!!aliasSummary?.tied_embeddings?.config_tie_word_embeddings)} · shared storage {String(!!aliasSummary?.tied_embeddings?.storage_shared)} · equal values {String(!!aliasSummary?.tied_embeddings?.equal_values)} · lm_head tensor present {String(!!aliasSummary?.tied_embeddings?.lm_head_tensor_present)}
          </div>
          <div className="small faint">{String(aliasSummary?.tied_embeddings?.edit_behavior || "")}</div>
          {(aliasSummary?.storage_alias_groups || []).length > 0 && (
            <div className="small">shared-storage groups: {(aliasSummary?.storage_alias_groups || []).map((g: string[]) => g.join(" = ")).join(" · ")}</div>
          )}
          <div className="scroll-x" style={{ maxHeight: 260, overflowY: "auto", marginTop: 8 }}>
            <table className="t small" data-testid="weights-inventory-table">
              <thead><tr><th>tensor</th><th>shape</th><th>axes</th><th>storage → compute</th><th>trainable</th><th>alias</th><th>status</th></tr></thead>
              <tbody>
                {inventory.map((t: AnyObj) => (
                  <tr key={t.name} className={`click ${t.name === selectedName ? "sel" : ""}`} data-testid={`weights-tensor-row-${t.name}`}
                    onClick={() => { setSelectedName(t.name); setRowText("0"); setColText("0"); }}>
                    <td className="mono">{String(t.name)}</td>
                    <td className="num">{(t.shape || []).join("×")}</td>
                    <td className="small">{(t.layout?.axes || []).join(", ")}</td>
                    <td className="small">{String(t.storage_dtype)} → {String(t.compute_dtype)}</td>
                    <td>{t.trainable ? "yes" : "no"}</td>
                    <td><span className={`pill ${t.alias?.kind === "true_tied_storage" ? "ok" : t.alias?.kind === "equal_values_distinct_storage" ? "warn" : ""}`}>{String(t.alias?.kind ?? "none")}</span></td>
                    <td>{t.modified && <span className="pill warn">modified</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {selected && (
        <Card
          title={<span className="mono">{selected.name}</span>}
          hint="stats, diffs, singular spectrum with approximation labels & per-cell use sites"
        >
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            <span className="pill">shape {(selected.stats?.shape || []).join("×")}</span>
            <span className="pill">layout axes [{(selected.meta?.layout?.axes || []).join(", ")}]</span>
            <span className="pill">strides [{((selected.meta?.layout?.strides || []).join(", "))}]</span>
            <span className="pill">contiguous {String(!!selected.meta?.layout?.contiguous)}</span>
            <span className="pill">{String(selected.meta?.storage_dtype)} → {String(selected.meta?.compute_dtype)}</span>
            <span className={`pill ${selected.meta?.trainable ? "ok" : ""}`}>trainable {String(!!selected.meta?.trainable)}</span>
            <StatPill label="mean">{fmtCell(selected.stats?.mean, 5)}</StatPill>
            <StatPill label="std">{fmtCell(selected.stats?.std, 5)}</StatPill>
            <StatPill label="min / max">{`${fmtCell(selected.stats?.min, 4)} / ${fmtCell(selected.stats?.max, 4)}`}</StatPill>
            <StatPill label="zeros">{pct(selected.stats?.frac_zero)}</StatPill>
            <StatPill label="changed values">{String(selected.stats?.changed ?? 0)}</StatPill>
            <StatPill label="rel diff">{fmtCell(selected.stats?.rel_diff, 5)}</StatPill>
            {selected.stats?.modified && <span className="pill warn">modified vs immutable original</span>}
          </div>
          {selected.stats?.hist?.length > 0 && (
            <div style={{ marginTop: 8 }}>
              <span className="label">Value distribution ({selected.stats.hist_label})</span>
              <Histogram counts={selected.stats.hist} lo={selected.stats.hist_lo} hi={selected.stats.hist_hi} />
            </div>
          )}
          {(selected.stats?.diff?.top_changed_cells || []).length > 0 && (
            <div className="small" style={{ marginTop: 4 }}>
              largest diffs vs original: {(selected.stats.diff.top_changed_cells || []).map((c: AnyObj) => `[${c.row},${c.col}] Δ${fmtCell(c.abs_diff, 4)}`).join(" · ")}
            </div>
          )}
          <div style={{ marginTop: 10 }}>
            {selected.svd?.available ? (
              <div className="col" style={{ gap: 4 }}>
                <span className="label">Singular spectrum · rank {String(selected.svd.rank)} · rank90 {String(selected.svd.rank90)} · rank99 {String(selected.svd.rank99)}</span>
                <LineChart height={150} log series={[{ name: "singular value", values: selected.svd.sv || [] }]} xLabels={(selected.svd.sv || []).map((_: any, i: number) => String(i))} />
                <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                  {(selected.svd.approximations || []).map((a: AnyObj) => (
                    <span key={a.label} className={`pill ${a.approximation ? "warn" : "ok"}`} title={String(a.label)}>
                      {String(a.label)} · rank {String(a.rank)} · energy {fmtCell(a.energy_captured, 6)} · rel err {fmtCell(a.reconstruction_error_rel_frobenius, 6)}
                    </span>
                  ))}
                </div>
                <span className="small faint">{String(selected.svd.labels?.approximation || "")}</span>
              </div>
            ) : (
              <span className="small faint">{String(selected.svd?.label || "singular spectrum unavailable")}</span>
            )}
          </div>
          <div style={{ marginTop: 10 }}>
            <span className="label">Per-cell trace & use sites</span>
            <div className="row" style={{ gap: 8, flexWrap: "wrap", marginTop: 4, alignItems: "center" }}>
              <NumField label="row" value={rowText} onChange={setRowText} testId="weights-row-input" width={70} />
              <NumField label="col" value={colText} onChange={setColText} testId="weights-col-input" width={70} />
              {cell && (
                <>
                  <span className="pill" data-testid="weights-cell-value">value {fmtCell(cell.value, 8)}</span>
                  <span className="pill">original {fmtCell(cell.original, 8)}</span>
                  <span className={`pill ${cell.modified ? "warn" : ""}`}>Δ {fmtCell(cell.delta, 8)}</span>
                </>
              )}
            </div>
            {cell && (
              <div className="scroll-x" style={{ maxHeight: 220, overflowY: "auto", marginTop: 6 }}>
                <table className="t small" data-testid="weights-use-sites-table">
                  <thead><tr><th>operation</th><th>hook</th><th>layer / slots</th><th>coordinates</th><th>role</th></tr></thead>
                  <tbody>
                    {(cell.use_sites || []).map((s: AnyObj, i: number) => (
                      <tr key={`${s.operation}-${i}`}>
                        <td><span className="pill accent">{String(s.operation)}</span></td>
                        <td>{String(s.hook ?? "—")}</td>
                        <td className="num">{s.layer != null ? `L${s.layer}` : "—"} · {Array.isArray(s.slots) ? `[${s.slots.join(",")}]` : (s.slot != null ? String(s.slot) : "—")}</td>
                        <td className="small mono">
                          {s.token_id != null && <>token {String(s.token_id)}{s.token_text ? ` (${String(s.token_text)})` : ""} </>}
                          {s.head != null && <>head {String(s.head)} </>}
                          {s.kv_head != null && <>kv_head {String(s.kv_head)} shared q[{String((s.shared_query_heads || []).join(","))}] </>}
                          {s.neuron != null && <>neuron {String(s.neuron)} </>}
                          {s.hidden_dim != null && <>hidden {String(s.hidden_dim)} </>}
                          {s.hidden_in != null && <>hidden_in {String(s.hidden_in)} </>}
                          {s.hidden_out != null && <>hidden_out {String(s.hidden_out)} </>}
                          {s.dim != null && <>dim {String(s.dim)}</>}
                        </td>
                        <td className="small">{String(s.role || "")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <span className="small faint">{String(inspectData?.cell?.labels?.derived || "")}</span>
          </div>
        </Card>
      )}

      <Card
        title="Reversible branch patch & numerical precision"
        hint="cells · rows · blocks · scale · shuffle · seeded noise · pruning · low-rank · quantization"
      >
        <div className="row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          <label className="small">operation{" "}
            <select className="input" data-testid="weights-op-select" aria-label="Patch operation" value={op} onChange={(e) => setOp(e.target.value as PatchOp)}>
              {OPS.map((o) => <option key={o} value={o}>{o}</option>)}
            </select>
          </label>
          <span className="label">apply to</span>
          <Seg value={scope} onChange={setScope} label="Scope" options={[
            { v: "this", l: "this tensor" },
            { v: "same", l: "same matrix in all layers" },
            { v: "all", l: "every tensor" },
          ]} />
        </div>
        <div className="row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center", marginTop: 6 }}>
          {op === "quantize" && (
            <>
              <NumField label="bits" value={bits} onChange={setBits} testId="weights-bits-input" width={60} />
              <label className="small">group axis{" "}
                <select className="input" data-testid="weights-group-axis-select" aria-label="Group axis" value={groupAxis} onChange={(e) => setGroupAxis(e.target.value as any)}>
                  <option value="row">row (each row a group)</option>
                  <option value="col">col (each column a group)</option>
                  <option value="tensor">tensor (one group)</option>
                </select>
              </label>
              <span className="pill">rounding nearest_even</span>
              <Check label="symmetric" checked={symmetric} onChange={setSymmetric} />
            </>
          )}
          {op === "low_rank" && <NumField label="rank" value={rank} onChange={setRank} testId="weights-rank-input" width={70} />}
          {op === "prune" && <NumField label="fraction" value={fraction} onChange={setFraction} testId="weights-fraction-input" width={70} step={0.05} />}
          {(op === "noise" || op === "shuffle") && <NumField label="seed" value={seed} onChange={setSeed} testId="weights-seed-input" width={70} />}
          {op === "noise" && <NumField label="std" value={std} onChange={setStd} testId="weights-std-input" width={70} step={0.1} />}
          {op === "scale" && <NumField label="factor" value={factor} onChange={setFactor} testId="weights-factor-input" width={70} step={0.1} />}
          {(op === "blocks" || op === "rows") && (
            <label className="small">mode{" "}
              <select className="input" data-testid="weights-mode-select" aria-label="Edit mode" value={editMode} onChange={(e) => setEditMode(e.target.value as any)}>
                <option value="scale">scale</option>
                <option value="zero">zero</option>
                <option value="set">set</option>
                <option value="add">add</option>
              </select>
            </label>
          )}
          {(op === "blocks" || op === "rows") && editMode === "scale" && (
            <NumField label="factor" value={factor} onChange={setFactor} testId="weights-mode-factor-input" width={70} step={0.1} />
          )}
          {(op === "blocks" || op === "rows") && editMode !== "scale" && editMode !== "zero" && (
            <NumField label="value" value={value} onChange={setValue} testId="weights-mode-value-input" width={70} step={0.1} />
          )}
          {op === "cells" && (
            <label className="small">cells (r,c,v; …)
              <input className="input" data-testid="weights-cells-input" aria-label="Cells" style={{ width: 220 }} value={cellsText} onChange={(e) => setCellsText(e.target.value)} />
            </label>
          )}
          {op === "rows" && (
            <label className="small">rows (comma separated)
              <input className="input" data-testid="weights-rows-input" aria-label="Rows" style={{ width: 140 }} value={rowsText} onChange={(e) => setRowsText(e.target.value)} />
            </label>
          )}
        </div>
        {(op === "blocks" || regionEnabled) && (
          <div className="row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center", marginTop: 6 }}>
            <span className="label">region</span>
            <NumField label="r0" value={r0} onChange={setR0} testId="weights-r0-input" width={58} />
            <NumField label="r1" value={r1} onChange={setR1} testId="weights-r1-input" width={58} />
            <NumField label="c0" value={c0} onChange={setC0} testId="weights-c0-input" width={58} />
            <NumField label="c1" value={c1} onChange={setC1} testId="weights-c1-input" width={58} />
          </div>
        )}
        {["scale", "shuffle", "noise", "prune", "quantize", "low_rank"].includes(op) && (
          <div style={{ marginTop: 4 }}>
            <Check label="limit to region (r0:r1 × c0:c1)" checked={regionEnabled} onChange={setRegionEnabled} />
          </div>
        )}
        <div className="row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center", marginTop: 6 }}>
          <Check label="measure held-out model effect" checked={includeModel} onChange={setIncludeModel} />
          <label className="small">probe text{" "}
            <input className="input" data-testid="weights-probe-input" aria-label="Probe text" style={{ width: 260 }} value={probeText} onChange={(e) => setProbeText(e.target.value)} />
          </label>
        </div>
        <div className="row" style={{ gap: 8, flexWrap: "wrap", marginTop: 8 }}>
          <button type="button" className="btn primary" data-testid="weights-preview-btn" disabled={previewLoading || applying || (mode === "control" && (!controlReady || steppingHeld))} onClick={() => void previewOperation()}>
            {previewLoading ? "Previewing…" : "Preview patch (isolated)"}
          </button>
          <button type="button" className="btn primary" data-testid="weights-apply-btn" disabled={!previewData || stalePreview || applying || previewLoading || preDrawUnsafe || (mode === "control" && !controlEditable)} onClick={() => void applyOperation()}>
            Apply patch (live)
          </button>
          <button type="button" className="btn" data-testid="weights-undo-btn" disabled={applying || preDrawUnsafe || undoCount <= 0 || (mode === "control" && !controlEditable)} onClick={() => void undoRedo("undo")}>
            Undo ({undoCount})
          </button>
          <button type="button" className="btn" data-testid="weights-redo-btn" disabled={applying || preDrawUnsafe || redoCount <= 0 || (mode === "control" && !controlEditable)} onClick={() => void undoRedo("redo")}>
            Redo ({redoCount})
          </button>
          <span className="small faint">Originals immutable · originals bf16 kept separate from float32 compute copies</span>
        </div>
        {preDrawMessage && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="weights-pre-draw-guard">
            <strong>Weights edit blocked at pre-draw stage</strong>
            <span>{preDrawMessage}</span>
            <span>Step through draw/append to the next forward boundary (pending_input) or cancel/restart so logits are recomputed under the edited weights.</span>
          </div>
        )}
        {previewError && <div className="dbg-alert dbg-alert-error" role="alert" data-testid="weights-preview-error"><strong>Preview failed</strong><span>{previewError}</span></div>}
        {applyError && <div className="dbg-alert dbg-alert-error" role="alert" data-testid="weights-apply-error"><strong>Apply/undo failed</strong><span>{applyError}</span></div>}
        {stalePreview && previewData && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="weights-stale-preview">
            <strong>Stale preview</strong><span>Revision, cursor or patch parameters changed since this preview; preview again before applying.</span>
          </div>
        )}
      </Card>

      {previewData && (
        <Card title="Preview result · precision diagnostics & measured effect" hint={previewData.explicit_commit_required ? "read-only preview · explicit Apply required" : ""} >
          <div data-testid="weights-preview-card">
            <div className="row" style={{ gap: 6, flexWrap: "wrap", marginBottom: 6 }}>
              <span className="pill accent">preview {String(previewData.op || previewData.patch?.op || "")}</span>
              <span className="pill">read-only {String(!!previewData.read_only_preview)}</span>
              <span className="pill">parent untouched {String(!!previewData.parent_untouched)}</span>
              <span className="pill">session rev {String(previewData.session_revision ?? previewData.bind?.session_revision ?? "—")}</span>
              <span className="pill">model v{String(previewData.bind?.model_version ?? previewData.model_version ?? "—")}</span>
            </div>
            <PatchResultView patch={previewData.patch} />
            <div style={{ borderTop: "1px solid var(--border)", marginTop: 8, paddingTop: 8 }}>
              <EffectView effect={previewData.effect} />
            </div>
          </div>
        </Card>
      )}

      {lastShow && (
        <Card title={`Last action · ${String(lastShow.action || "result")} ${String(lastShow.op || "")}`} hint="measured on authoritative Python state">
          <div data-testid="weights-last-apply">
            <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className={`pill ${lastShow.changed ? "ok" : ""}`}>changed {String(!!lastShow.changed)}</span>
              <span className="pill">modified tensors {String(lastShow.bind?.modified_count ?? "—")}</span>
              <span className="pill">session rev {String(lastShow.bind?.session_revision_before ?? "—")} → {String(lastShow.bind?.session_revision_after ?? "—")}</span>
              <span className="pill">model v{String(lastShow.bind?.model_version_before ?? "—")} → {String(lastShow.bind?.model_version_after ?? "—")}</span>
              <span className="pill">compute rev {String(lastShow.bind?.compute_revision_before ?? "—")} → {String(lastShow.bind?.compute_revision_after ?? "—")}</span>
              {lastShow.restored && (
                <span className={`pill ${lastShow.restored.restored_exact_to_baseline_logits ? "ok" : "warn"}`} data-testid="weights-restored-pill">
                  restored exact baseline logits {String(!!lastShow.restored.restored_exact_to_baseline_logits)}
                </span>
              )}
            </div>
            {lastInvalidationData && (
              <div className="small" style={{ marginTop: 6 }} data-testid="weights-cache-invalidation">
                cache invalidation: {String(lastInvalidationData.event?.op)} · reason {String(lastInvalidationData.event?.reason)} · reset {String(!!lastInvalidationData.cache_reset)} · slots {String(lastInvalidationData.before?.slots)} → {String(lastInvalidationData.after?.slots)} · bytes {fmtBytes(lastInvalidationData.before?.bytes)} → {fmtBytes(lastInvalidationData.after?.bytes)} · log seq {String(lastInvalidationData.event?.seq ?? "—")} · cache v{String(lastInvalidationData.before?.cache_version)} → {String(lastInvalidationData.after?.cache_version)}
              </div>
            )}
            {lastPatchData && (
              <div style={{ marginTop: 8 }}>
                <PatchResultView patch={lastPatchData} />
              </div>
            )}
            {lastEffectData && (
              <div style={{ marginTop: 8 }}>
                <EffectView effect={lastEffectData} />
              </div>
            )}
            {lastResult?.weights_result?.event_index != null && (
              <div className="small" style={{ marginTop: 6 }}>
                control event #{String(lastResult.weights_result.event_index)} · checkpoint {String(lastResult.weights_result.checkpoint_id)} · replay truthful {String(!!lastResult.weights_result.replay?.truthful)}
              </div>
            )}
            {lastResult?.weights_result ? null : lastResult?.event_index != null && (
              <div className="small" style={{ marginTop: 6 }}>
                control event #{String(lastResult.event_index)} · checkpoint {String(lastResult.checkpoint_id ?? "—")}
              </div>
            )}
            {lastResult?.command && (
              <div className="small faint" style={{ marginTop: 4 }}>
                command {String(lastResult.command.id)} · replayed {String(!!lastResult.command.replayed)}
              </div>
            )}
          </div>
        </Card>
      )}

      {workspace && (
        <Card title="Branch patches log" hint={`branch-scoped · undo ${undoCount} · redo ${redoCount}`}>
          <div className="scroll-x" style={{ maxHeight: 220, overflowY: "auto" }}>
            <table className="t small" data-testid="weights-workspace-log">
              <thead><tr><th>seq</th><th>action</th><th>op</th><th>targets</th><th>changed</th><th>recon max |Δ|</th><th>actual / simulated</th><th>model v</th></tr></thead>
              <tbody>
                {(workspace.entries || []).length === 0 ? (
                  <tr><td colSpan={8} className="faint">No patches applied on this branch yet.</td></tr>
                ) : (workspace.entries || []).slice().reverse().map((e: AnyObj) => (
                  <tr key={`${e.seq}-${e.action}`}>
                    <td className="num">{String(e.seq)}</td>
                    <td><span className={`pill ${e.action === "apply" ? "accent" : "warn"}`}>{String(e.action)}</span></td>
                    <td>{String(e.op)}</td>
                    <td className="mono small">{String((e.targets || []).slice(0, 2).join(", ") || "—")}{(e.targets || []).length > 2 ? ` +${e.targets.length - 2}` : ""}</td>
                    <td>{String(!!e.changed)}</td>
                    <td className="num">{fmtCell(e.reconstruction_error?.max_abs, 6)}</td>
                    <td className="num">{fmtBytes(e.memory?.actual_edited_bytes)} / {e.memory?.simulated_applicable ? fmtBytes(e.memory?.simulated_bytes) : "n/a"}</td>
                    <td className="num">{String(e.model_version_before ?? "—")} → {String(e.model_version_after ?? "—")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <span className="small faint">{String(workspace.labels?.undo || "")}</span>
        </Card>
      )}
    </div>
  );
}
