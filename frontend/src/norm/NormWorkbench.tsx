import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card, Explain } from "../components/ui";
import { LineChart } from "../components/charts";
import { controlApi } from "../control";
import { refreshStatus } from "../debug/controller";

type Mode = "v1" | "control";
type AnyObj = Record<string, any>;

let normCmdSeq = 0;
function newCmd(prefix: string): string {
  normCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${normCmdSeq.toString(36)}`.slice(0, 100);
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

function deltaText(v: any, digits = 6): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return fmtCell(v, digits);
  return `${v > 0 ? "+" : ""}${fmtCell(v, digits)}`;
}

function AngleLine({ angle }: { angle: AnyObj | null | undefined }) {
  if (!angle) return <span className="faint">angle —</span>;
  if (angle.defined && typeof angle.angle_deg === "number") {
    return (
      <span className="small">
        angle <b className="num">{fmtCell(angle.angle_deg, 4)}°</b>{" "}
        <span className="faint">(cos {fmtCell(angle.cosine, 5)}, dot {fmtCell(angle.dot, 5)})</span>
      </span>
    );
  }
  return (
    <span className="small">
      <span className="pill warn">angle undefined</span>{" "}
      <span className="faint">{angle.reason || "zero norm"} · {angle.note || "guard active"}</span>
    </span>
  );
}

function StatCell({ label, value, sub }: { label: string; value: React.ReactNode; sub?: React.ReactNode }) {
  return (
    <div style={{ minWidth: 138, padding: "4px 8px", border: "1px solid var(--border)", borderRadius: 6 }}>
      <div className="faint small">{label}</div>
      <div className="num"><b>{value}</b></div>
      {sub && <div className="faint small">{sub}</div>}
    </div>
  );
}

export function NormWorkbench({ mode, compact = false }: { mode: Mode; compact?: boolean }) {
  const state = useLab((s) => s.state);
  const info = useLab((s) => s.info);
  const labRev = useLab((s) => s.rev);
  const snap = useLab((s) => s.debug.snapshot);
  const cap = useLab((s) => s.debug.capability);
  const ownershipLost = useLab((s) => s.debug.ownershipLost);

  const initial = useMemo(() => {
    const st = useLab.getState();
    const n = st.state?.tokens?.length ?? 0;
    const sp = st.selPos;
    const token = sp != null && sp >= 0 && sp < n ? sp : Math.max(0, n - 1);
    const order = st.state?.knobs?.layer_order;
    return { token, slot: 0, coord: 0, order: Array.isArray(order) ? order : null };
  }, []);

  const layerOrder = useMemo(() => {
    const k = state?.knobs?.layer_order;
    if (Array.isArray(k) && k.length) return k as number[];
    if (Array.isArray(initial.order) && initial.order.length) return initial.order as number[];
    return null;
  }, [state?.knobs?.layer_order, initial.order]);
  const slotCount = layerOrder ? layerOrder.length : Number(info?.arch?.n_layers ?? 0);
  const layerForSlot = (slot: number) => (layerOrder && layerOrder[slot] !== undefined ? Number(layerOrder[slot]) : slot);

  const [tokenInput, setTokenInput] = useState(String(initial.token));
  const tokenTouched = useRef(false);
  const [slotInput, setSlotInput] = useState(String(initial.slot));
  const [coordInput, setCoordInput] = useState(String(initial.coord));
  const [path, setPath] = useState<"pre" | "mid" | "post" | "final">("pre");
  const [epsInput, setEpsInput] = useState("");
  const [eventInput, setEventInput] = useState("");

  const [inspectData, setInspectData] = useState<AnyObj | null>(null);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [workspace, setWorkspace] = useState<AnyObj | null>(null);
  const [stepIdx, setStepIdx] = useState(0);
  const [coordPage, setCoordPage] = useState(0);
  const [coordQuery, setCoordQuery] = useState("");

  const [editKind, setEditKind] = useState<"gain" | "epsilon" | "branch_multiplier" | "bypass">("gain");
  const [gainMode, setGainMode] = useState<"factor" | "value">("factor");
  const [gainInput, setGainInput] = useState("1.1");
  const [gainAll, setGainAll] = useState(false);
  const [epsValue, setEpsValue] = useState("1e-5");
  const [epsScope, setEpsScope] = useState<"path" | "global">("path");
  const [branchName, setBranchName] = useState<"attn" | "mlp">("attn");
  const [branchFactor, setBranchFactor] = useState("0.5");

  const [preview, setPreview] = useState<AnyObj | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<AnyObj | null>(null);

  const controlReady = mode !== "control" || (!!snap && !!cap && !ownershipLost);
  const controlPausedReady =
    controlReady && !!snap && (snap.state === "ready" || snap.state === "paused") && !snap.closed;

  const activeWorkspace = workspace ?? (mode === "control" ? snap?.norm ?? null : null) ?? inspectData?.workspace ?? null;
  const workspaceRev = Number(activeWorkspace?.revision ?? 0);
  const liveSessionRev = Number(state?.revision ?? 0);
  const sessionRev =
    mode === "v1"
      ? liveSessionRev
      : Number(snap?.session_revision ?? inspectData?.bind?.session_revision ?? liveSessionRev);
  const snapKey =
    mode === "control" && snap
      ? `${snap.control_id}:${snap.revision}:${snap.cursor}:${snap.state}:${snap.session_revision ?? ""}`
      : "";
  const workRev =
    mode === "control"
      ? `${snapKey}:${workspaceRev}`
      : `${labRev}:${Number(state?.revision ?? 0)}:${workspaceRev}`;

  const inspectBind = inspectData?.bind || {};
  const inspectWorkspaceRev = Number(inspectData?.workspace_revision ?? inspectData?.workspace?.revision ?? 0);
  const staleInspect =
    !!inspectData &&
    (mode === "v1"
      ? Number(inspectBind.session_revision) !== liveSessionRev || inspectWorkspaceRev !== workspaceRev
      : Number(inspectData.revision ?? snap?.revision ?? -1) !== Number(snap?.revision ?? -1) ||
        (inspectData.cursor != null && snap?.cursor != null && String(inspectData.cursor) !== String(snap.cursor)) ||
        inspectWorkspaceRev !== workspaceRev);

  const recordedMode = mode === "control" && eventInput.trim() !== "";
  const selectionKey = `${path}:${tokenInput.trim()}:${slotInput.trim()}:${coordInput.trim()}:${epsInput.trim()}:${eventInput.trim()}`;
  const resetSig = useRef("");
  useEffect(() => {
    if (resetSig.current !== selectionKey) {
      resetSig.current = selectionKey;
      setStepIdx(0);
      setCoordPage(0);
      setPreview(null);
      setPreviewError(null);
    }
  }, [selectionKey]);

  const buildSelection = useCallback((): { sel?: AnyObj; error?: string } => {
    if (mode === "control" && eventInput.trim()) {
      const ev = strictInt(eventInput);
      if (ev == null || ev < 0) return { error: "recorded event index must be a non-negative integer" };
      const coord = strictInt(coordInput);
      if (coord == null || coord < 0) return { error: "hidden coord must be a non-negative integer" };
      const sel: AnyObj = { event_index: ev, coord };
      if (epsInput.trim()) {
        const eps = strictNum(epsInput);
        if (eps == null || eps <= 0) return { error: "explicit epsilon must be a finite number > 0" };
        sel.epsilon = eps;
      }
      return { sel };
    }
    const coord = strictInt(coordInput);
    if (coord == null || coord < 0) return { error: "hidden coord must be a non-negative integer" };
    const slot = path === "final" ? -1 : strictInt(slotInput);
    if (path !== "final" && (slot == null || slot < 0)) return { error: "slot must be a non-negative integer" };
    const sel: AnyObj = { coord, path, slot };
    const token = strictInt(tokenInput);
    if (mode !== "control" || tokenTouched.current) {
      if (token == null || token < 0) return { error: "token index must be a non-negative integer" };
      sel.token = token;
    }
    if (epsInput.trim()) {
      const eps = strictNum(epsInput);
      if (eps == null || eps <= 0) return { error: "explicit epsilon must be a finite number > 0" };
      sel.epsilon = eps;
    }
    return { sel };
  }, [mode, eventInput, tokenInput, coordInput, slotInput, path, epsInput]);

  const inspectParams = useMemo(() => buildSelection(), [buildSelection]);

  useEffect(() => {
    if (mode === "control" && !tokenTouched.current && !recordedMode && inspectData?.selection?.token != null) {
      const t = String(inspectData.selection.token);
      if (t !== tokenInput) setTokenInput(t);
    }
  }, [mode, recordedMode, inspectData?.selection?.token, tokenInput]);

  useEffect(() => {
    if (mode === "control" && !snap) {
      setInspectData(null);
      setInspectError("No live control yet: start a control in Debug to inspect norm and residual paths.");
      return;
    }
    if (mode === "control" && !controlPausedReady) {
      setInspectData(null);
      setInspectError(
        !controlReady
          ? "Control capability unavailable."
          : `Control is ${snap?.state}; pause to inspect norm and residual paths.`,
      );
      return;
    }
    if (inspectParams.error || !inspectParams.sel) {
      setInspectData(null);
      setInspectError(inspectParams.error || "invalid selection");
      return;
    }
    let cancelled = false;
    setLoading(true);
    setInspectError(null);
    const timer = window.setTimeout(async () => {
      try {
        let body: AnyObj;
        if (mode === "v1") {
          body = await api.post<AnyObj>("/norms/inspect", inspectParams.sel);
        } else {
          body = await controlApi.normPreview({
            control_id: snap!.control_id,
            owner_capability: cap!,
            command_id: newCmd("norm-inspect"),
            expected_revision: snap!.revision,
            cursor: snap!.cursor,
            op: "inspect",
            params: inspectParams.sel,
          });
        }
        if (cancelled) return;
        setInspectData(body);
        if (body.workspace) setWorkspace(body.workspace);
      } catch (e: any) {
        if (cancelled) return;
        setInspectData(null);
        setInspectError(errText(e));
      } finally {
        if (!cancelled) setLoading(false);
      }
    }, mode === "v1" ? 140 : 0);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [mode, workRev, inspectParams, controlPausedReady, controlReady, cap, snap?.control_id, snap?.revision, snap?.cursor, snap?.state]);

  const buildEditSpec = useCallback((): { spec?: AnyObj; error?: string } => {
    const selected = buildSelection();
    if (selected.error || !selected.sel) return { error: selected.error || "invalid selection" };
    const token = Number(selected.sel.token);
    const coord = Number(selected.sel.coord);
    if (editKind === "gain") {
      const row = strictInt(slotInput);
      if (path !== "final" && (row == null || row < 0)) return { error: "slot must be a non-negative integer" };
      const val = strictNum(gainInput);
      if (val == null) return { error: "gain factor/value must be a finite number" };
      const spec: AnyObj = { kind: "gain", path, hidden: gainAll ? null : coord };
      if (path !== "final") spec.slot = row;
      if (gainMode === "factor") spec.factor = val;
      else spec.value = val;
      if (gainAll) spec.hidden = null;
      return { spec };
    }
    if (editKind === "epsilon") {
      const val = strictNum(epsValue);
      if (val == null || val <= 0) return { error: "epsilon must be a finite number > 0" };
      if (epsScope === "global") return { spec: { kind: "epsilon", value: val, global: true } };
      const row = strictInt(slotInput);
      if (path !== "final" && (row == null || row < 0)) return { error: "slot must be a non-negative integer" };
      const spec: AnyObj = { kind: "epsilon", value: val, path };
      if (path !== "final") spec.slot = row;
      return { spec };
    }
    const row = strictInt(slotInput);
    if (row == null || row < 0) return { error: "branch edits require a non-negative integer slot" };
    if (editKind === "branch_multiplier") {
      const val = strictNum(branchFactor);
      if (val == null) return { error: "branch factor must be a finite number" };
      return { spec: { kind: "branch_multiplier", branch: branchName, slot: row, factor: val } };
    }
    return { spec: { kind: "bypass", branch: branchName, slot: row, bypass: true } };
  }, [buildSelection, editKind, slotInput, path, gainInput, gainMode, gainAll, epsValue, epsScope, branchName, branchFactor]);

  const editKey = useMemo(
    () => JSON.stringify({ editKind, gainMode, gainInput, gainAll, epsValue, epsScope, branchName, branchFactor, tokenInput, slotInput, coordInput, path, epsInput }),
    [editKind, gainMode, gainInput, gainAll, epsValue, epsScope, branchName, branchFactor, tokenInput, slotInput, coordInput, path, epsInput],
  );
  useEffect(() => {
    setPreview(null);
    setPreviewError(null);
  }, [editKey, recordedMode]);

  const previewEdit = async () => {
    if (recordedMode) {
      setPreviewError("Clear recorded event # before previewing edits.");
      return;
    }
    if (mode === "control" && !controlPausedReady) {
      setPreviewError("Pause the control before previewing norm edits.");
      return;
    }
    const built = buildEditSpec();
    if (built.error || !built.spec) {
      setPreviewError(built.error || "invalid edit");
      return;
    }
    const sel = buildSelection();
    if (sel.error || !sel.sel) {
      setPreviewError(sel.error || "invalid selection");
      return;
    }
    setPreviewLoading(true);
    setPreviewError(null);
    setError(null);
    setNotice(null);
    try {
      let body: AnyObj;
      if (mode === "v1") {
        body = await api.post<AnyObj>("/norms/workspace/preview", {
          op: "preview",
          params: { edit: built.spec, inspect: sel.sel },
          workspace_id: activeWorkspace?.workspace_id,
          expected_revision: workspaceRev,
          expected_session_revision: sessionRev,
        });
      } else {
        body = await controlApi.normPreview({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd("norm-preview"),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op: "preview_edit",
          params: { edit: built.spec, inspect: sel.sel },
        });
      }
      setPreview(body);
      if (body.workspace) setWorkspace(body.workspace);
    } catch (e: any) {
      setPreview(null);
      setPreviewError(errText(e));
    } finally {
      setPreviewLoading(false);
    }
  };

  const runCommand = async (op: "edit" | "undo" | "reset", params: AnyObj = {}) => {
    if (busy) return;
    if (recordedMode && op === "edit") {
      setError("Clear recorded event # before applying edits.");
      return;
    }
    if (mode === "control" && !controlPausedReady) {
      setError("Pause the control before running norm workspace commands.");
      return;
    }
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      if (mode === "v1") {
        const body = await api.post<AnyObj>("/norms/workspace/command", {
          command_id: newCmd(`norm-${op}`),
          op,
          params,
          workspace_id: activeWorkspace?.workspace_id,
          expected_revision: workspaceRev,
          expected_session_revision: sessionRev,
        });
        if (body.state) useLab.getState().setState(body.state);
        if (body.workspace) setWorkspace(body.workspace);
        setLastResult(body);
        setNotice(
          `${op} applied to your live session · workspace revision ${body.workspace_revision ?? body.workspace?.revision ?? "?"} · session rev ${body.session_revision ?? "?"}`,
        );
        if (op === "edit") setPreview(null);
      } else {
        const body = await controlApi.normApply({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd(`norm-${op}`),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op,
          params,
        });
        if (body.norm_result) setLastResult(body.norm_result);
        if (op === "edit") setPreview(null);
        // Refresh the control snapshot (new cursor) before exposing the new workspace revision,
        // so the follow-up inspect uses the acknowledged cursor and never races a stale one.
        await refreshStatus({ quiet: true, reason: "norm workspace apply" });
        if (body.norm) setWorkspace(body.norm);
        setNotice(
          `${op} committed to isolated norm candidate workspace · workspace rev ${body.norm?.revision ?? "?"} · parent control/session untouched`,
        );
      }
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  };

  const applyEdit = async () => {
    const built = buildEditSpec();
    if (built.error || !built.spec) {
      setError(built.error || "invalid edit");
      return;
    }
    const sel = buildSelection();
    if (sel.error || !sel.sel) {
      setError(sel.error || "invalid selection");
      return;
    }
    await runCommand("edit", { edit: built.spec, inspect: sel.sel });
  };

  if (mode === "control" && !snap) {
    return (
      <Card title="Normalization & residual sums · v2 debugger">
        <p className="faint">
          Start a manual control in the Debug tab to inspect norm and residual paths and preview isolated gain, epsilon,
          branch-multiplier and bypass edits against that paused run.
        </p>
      </Card>
    );
  }

  const arch = inspectData?.architecture || {};
  const selInfo = inspectData?.selection || {};
  const bind = inspectData?.bind || {};
  const selectedPath = inspectData?.selected_path || null;
  const arith = selectedPath?.arithmetic || null;
  const residual = selectedPath?.residual_terms || null;
  const derivation = selectedPath?.derivation || null;
  const steps: AnyObj[] = derivation?.steps || [];
  const safeStep = steps.length ? Math.max(0, Math.min(steps.length - 1, stepIdx)) : 0;
  const step = steps.length ? steps[safeStep] : null;
  const accumulation = derivation?.accumulation || null;
  const perCoord: AnyObj[] = selectedPath?.per_coordinate || [];
  const coordTotal = Number(selectedPath?.per_coordinate_total ?? perCoord.length);
  const queryNorm = coordQuery.trim().toLowerCase();
  const filteredCoords = queryNorm
    ? perCoord.filter((row) => String(row.hidden).includes(queryNorm))
    : perCoord;
  const pageSize = 16;
  const maxCoordPage = Math.max(0, Math.ceil(filteredCoords.length / pageSize) - 1);
  const safeCoordPage = Math.max(0, Math.min(maxCoordPage, coordPage));
  const coordRows = filteredCoords.slice(safeCoordPage * pageSize, safeCoordPage * pageSize + pageSize);
  const isLayerNorm = arch?.kind === "layernorm";
  const chart = inspectData?.chart || null;
  const chartSeries = chart?.series
    ? Object.entries(chart.series as Record<string, any[]>).map(([name, values]) => ({
        name,
        values: (values || []).map((v) => (typeof v === "number" && Number.isFinite(v) ? v : null)),
      }))
    : [];
  const ratios: AnyObj[] = inspectData?.slot_ratios || inspectData?.ratios_by_slot || [];
  const projections: AnyObj[] = selectedPath?.next_projection?.projections || [];
  const primaryProjection = selectedPath?.next_projection?.primary || projections[0] || null;
  const entries: AnyObj[] = activeWorkspace?.entries || [];
  const virtualGains = activeWorkspace?.virtual_edits?.gain_weights || null;
  const hasWorkspaceEdits = entries.length > 0 || Number(activeWorkspace?.undo_count ?? 0) > 0;

  return (
    <div className="col" style={{ gap: 16 }} data-testid="norm-workbench" data-norm-mode={mode}>
      <Card
        title="Normalization & residual paths"
        hint={
          inspectData
            ? `session rev ${bind.session_revision ?? "?"} · compute rev ${bind.compute_revision ?? "?"} · workspace rev ${workspaceRev}${mode === "control" ? " · isolated" : ""}`
            : mode === "control"
              ? "control-bound"
              : "your live session"
        }
        actions={
          <span className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            <label className="small">
              token{" "}
              <input
                className="input"
                style={{ width: 56 }}
                data-testid="norm-token-input"
                aria-label="Token index"
                value={tokenInput}
                onChange={(e) => {
                  tokenTouched.current = true;
                  setTokenInput(e.target.value);
                }}
              />
            </label>
            <label className="small">
              slot{" "}
              <input
                className="input"
                style={{ width: 56 }}
                data-testid="norm-slot-input"
                aria-label="Slot index"
                value={slotInput}
                onChange={(e) => setSlotInput(e.target.value)}
                title={`slot 0..${Math.max(0, slotCount - 1)}; preserves repeated layers and occurrence order`}
              />
            </label>
            <label className="small">
              hidden{" "}
              <input
                className="input"
                style={{ width: 56 }}
                data-testid="norm-coord-input"
                aria-label="Hidden coordinate"
                value={coordInput}
                onChange={(e) => setCoordInput(e.target.value)}
              />
            </label>
            <label className="small">
              ε explicit{" "}
              <input
                className="input"
                style={{ width: 84 }}
                data-testid="norm-epsilon-input"
                aria-label="Explicit epsilon"
                placeholder="model knob"
                value={epsInput}
                onChange={(e) => setEpsInput(e.target.value)}
                title="Blank uses the model knob; explicit epsilon is validated > 0 and finite"
              />
            </label>
            {mode === "control" && (
              <label className="small">
                event #{" "}
                <input
                  className="input"
                  style={{ width: 64 }}
                  data-testid="norm-event-input"
                  aria-label="Recorded event index"
                  placeholder="live"
                  value={eventInput}
                  onChange={(e) => setEventInput(e.target.value)}
                  title="Optional recorded control event index: recaptured on an isolated replay clone from the nearest checkpoint (token/path/slot inferred; read-only)"
                />
              </label>
            )}
            {recordedMode && (
              <button
                type="button"
                className="btn sm ghost"
                data-testid="norm-event-clear"
                onClick={() => setEventInput("")}
              >
                clear event
              </button>
            )}
          </span>
        }
      >
        {inspectError && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="norm-inspect-error">
            <strong>Inspect rejected</strong>
            <span>{inspectError}</span>
          </div>
        )}
        {loading && !inspectData && <span className="faint">Inspecting norm and residual paths…</span>}
        <div className="row" style={{ gap: 6, flexWrap: "wrap" }} role="group" aria-label="Residual path">
          {(["pre", "mid", "post", "final"] as const).map((p) => (
            <button
              key={p}
              type="button"
              className={`btn sm ${path === p ? "primary" : ""}`}
              data-testid={`norm-path-${p}`}
              aria-pressed={!recordedMode && path === p}
              onClick={() => {
                if (recordedMode) setEventInput("");
                setPath(p);
              }}
              title={
                p === "pre"
                  ? "resid_pre consumed by input_layernorm"
                  : p === "mid"
                    ? "resid_mid = resid_pre + attn_out consumed by post_attention_layernorm"
                    : p === "post"
                      ? "resid_post = resid_mid + mlp_out; consumer is next slot input norm or final norm"
                      : "final norm output consumed by unembedding"
              }
            >
              {p}
              {inspectData?.paths?.[p]?.norm_enabled === false ? " (bypassed)" : ""}
            </button>
          ))}
          <span className="faint small">
            slot {selInfo.slot ?? "—"} → layer L{selInfo.layer ?? "—"} · occurrence {selInfo.occurrence ?? "—"} · token{" "}
            #{selInfo.token ?? "—"} [{selInfo.token ?? "—"}, {selInfo.coord ?? "—"}]
          </span>
        </div>
        {inspectData && (
          <>
            <div className="row" style={{ gap: 6, flexWrap: "wrap", fontSize: 12 }}>
              <span className="pill">session rev {bind.session_revision}</span>
              <span className="pill">compute rev {bind.compute_revision}</span>
              <span className="pill">model v{bind.model_version}</span>
              <span className="pill">seq {bind.sequence}</span>
              <span className="pill">branch {String(bind.branch)}</span>
              <span className="pill">norm {arch.kind}</span>
              <span className={`pill ${isLayerNorm ? "ok" : ""}`}>
                {isLayerNorm ? "LayerNorm: mean subtraction + bias" : "RMSNorm: no mean/bias"}
              </span>
              {mode === "control" && (
                <span className="pill accent">
                  control {snap?.control_id} · rev {snap?.revision} · {snap?.cursor}
                </span>
              )}
              {workspaceRev > 0 && <span className="pill warn">workspace rev {workspaceRev}</span>}
              {staleInspect && (
                <span className="pill danger" data-testid="norm-stale" title="Displayed values are from an earlier revision; a refresh is pending">
                  stale · refreshing
                </span>
              )}
              <span className="faint">bound to revision above; any edit/refresh invalidates older values</span>
            </div>
            {staleInspect && (
              <div className="dbg-alert dbg-alert-info" role="status">
                <span>
                  Displayed norm values belong to session rev {inspectBind.session_revision ?? "?"} / workspace rev{" "}
                  {inspectWorkspaceRev}; current session rev {mode === "v1" ? liveSessionRev : snap?.session_revision ?? "?"}{" "}
                  / workspace rev {workspaceRev}. They are marked stale until the bound refresh finishes.
                </span>
              </div>
            )}
            <div className="small">
              <b>Path:</b> {selectedPath.norm_op} · {selectedPath.norm_owner} · gain{" "}
              <span className="mono">{selectedPath.gain_key}</span> · ε {fmtCell(selectedPath.epsilon?.effective, 7)} (
              {selectedPath.epsilon?.source}) · norm enabled{" "}
              {selectedPath.norm_enabled ? <span className="pill ok">yes</span> : <span className="pill warn">no / disabled</span>}
              {selectedPath.consumer && (
                <span className="faint">
                  {" "}
                  · consumer {selectedPath.consumer.path} slot {selectedPath.consumer.slot} L{selectedPath.consumer.layer}
                </span>
              )}
              {selectedPath.consumer_input_matches === false && (
                <span className="pill warn" style={{ marginLeft: 6 }}>
                  consumer reads next resid_pre (hook differs)
                </span>
              )}
            </div>
            {inspectData.recorded && (
              <div className="small" style={{ border: "1px solid var(--border)", borderRadius: 6, padding: 6 }}>
                <span className="pill accent">recorded event #{inspectData.recorded.event_index}</span>{" "}
                <span className="pill">{inspectData.recorded.operation}</span>{" "}
                <span className="faint">
                  norm event #{inspectData.recorded.norm_event_index} ({inspectData.recorded.norm_operation}) · pass length{" "}
                  {inspectData.recorded.pass_length} · checkpoint #{inspectData.recorded.source_checkpoint_event} ·{" "}
                  {inspectData.recorded.labels?.recorded}
                </span>
                {inspectData.recorded.address && (
                  <div className="faint mono">address {inspectData.recorded.address} · fingerprint {String(inspectData.recorded.fingerprint || "").slice(0, 20)}…</div>
                )}
              </div>
            )}
            {arch.layer_norm_supported ? (
              <div className="small">
                <b>LayerNorm extension:</b>{" "}
                <span className="pill ok">supported</span> mean subtraction and bias are active for this model.
              </div>
            ) : (
              <div className="small faint">
                <b>RMSNorm model:</b> mean subtraction and bias are omitted; only x² reduction, epsilon, inverse root,
                gain and normalized output are exposed.
              </div>
            )}
          </>
        )}
        {!compact && (
          <Explain title="What this view computes">
            <p>
              Every number comes from a Python forward pass over the real model boundaries. The selected scalar derivation
              is labelled <b>derivation</b>; the actual normalized output is captured from the forward pass and compared
              against dtype tolerance. Residual/branch terms, signed sums, angles and norm changes use the captured
              float32 vectors. Angles with a zero-norm vector are explicitly undefined, never NaN. Gain, epsilon, branch
              multiplier and bypass edits are previewed on an isolated candidate state; nothing changes until Apply.
            </p>
          </Explain>
        )}
        {(inspectData?.warnings?.length ?? 0) > 0 && (
          <div className="col" style={{ gap: 3 }}>
            {(inspectData?.warnings ?? []).map((w: string, i: number) => (
              <div key={i} className="dbg-alert dbg-alert-info" role="status">
                <span>{w}</span>
              </div>
            ))}
          </div>
        )}
      </Card>

      {inspectData && arith && (
        <>
          <Card
            title="Residual and branch terms"
            hint={`path ${selectedPath.path} · token #${selInfo.token} · signed sum, angle and norm change`}
          >
            <div className="grid2" style={{ gap: 12 }}>
              <div className="col" style={{ gap: 6 }}>
                <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
                  <StatCell
                    label="residual norm"
                    value={fmtCell(residual?.residual?.summary?.l2_norm, 6)}
                    sub={residual?.residual?.name}
                  />
                  {residual?.branch ? (
                    <StatCell
                      label="branch norm"
                      value={fmtCell(residual.branch.summary?.l2_norm, 6)}
                      sub={residual.branch.name}
                    />
                  ) : (
                    <StatCell label="branch" value="—" sub="no additive branch on this path" />
                  )}
                  <StatCell
                    label="signed sum norm"
                    value={fmtCell(residual?.signed_sum?.derived_summary?.l2_norm ?? residual?.norm_change?.after_norm, 6)}
                    sub={residual?.signed_sum ? "derived residual + branch" : "normalized output norm"}
                  />
                  <StatCell
                    label="norm change"
                    value={deltaText(residual?.norm_change?.delta, 6)}
                    sub={
                      residual?.norm_change?.ratio_defined
                        ? `ratio ${fmtCell(residual.norm_change.ratio, 5)} · before ${fmtCell(residual.norm_change.before_norm, 4)}`
                        : "ratio undefined (zero residual) · baseline 0"
                    }
                  />
                </div>
                <div className="small">
                  <AngleLine angle={residual?.angle} />
                </div>
                {residual?.signed_sum && (
                  <div className="small">
                    <b>Signed sum check:</b> derived‖{fmtCell(residual.signed_sum.derived_summary?.l2_norm, 6)}‖ vs
                    actual{" "}
                    <span className="mono">{residual.signed_sum.actual_name}</span>‖
                    {fmtCell(residual.signed_sum.actual_summary?.l2_norm, 6)}‖ · rounding max|Δ|{" "}
                    <span className="num">{fmtCell(residual.signed_sum.derived_minus_actual?.max_abs_delta, 8)}</span>{" "}
                    <span className="faint">(derived sum − actual captured tensor)</span>
                  </div>
                )}
                <div className="faint small">
                  {residual?.labels?.captured} · {residual?.labels?.derived}
                </div>
              </div>
              <div className="col" style={{ gap: 6 }}>
                <div className="small">
                  <b>Residual terms summary</b>
                </div>
                <div className="scroll-x"><table className="t small" aria-label="Residual and branch term summaries" data-testid="norm-residual-table">
                  <thead>
                    <tr>
                      <th>term</th>
                      <th style={{ textAlign: "right" }}>L2</th>
                      <th style={{ textAlign: "right" }}>RMS</th>
                      <th style={{ textAlign: "right" }}>max |v|</th>
                      <th>finite</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>{residual?.residual?.name}</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(residual?.residual?.summary?.l2_norm, 6)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(residual?.residual?.summary?.rms, 6)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(residual?.residual?.summary?.max_abs, 6)}</td>
                      <td>{residual?.residual?.summary?.all_finite ? "yes" : "no"}</td>
                    </tr>
                    {residual?.branch && (
                      <tr>
                        <td>{residual.branch.name}</td>
                        <td className="num" style={{ textAlign: "right" }}>{fmtCell(residual.branch.summary?.l2_norm, 6)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{fmtCell(residual.branch.summary?.rms, 6)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{fmtCell(residual.branch.summary?.max_abs, 6)}</td>
                        <td>{residual.branch.summary?.all_finite ? "yes" : "no"}</td>
                      </tr>
                    )}
                    {residual?.signed_sum?.derived_summary && (
                      <tr>
                        <td>signed sum (derived)</td>
                        <td className="num" style={{ textAlign: "right" }}>{fmtCell(residual.signed_sum.derived_summary.l2_norm, 6)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{fmtCell(residual.signed_sum.derived_summary.rms, 6)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{fmtCell(residual.signed_sum.derived_summary.max_abs, 6)}</td>
                        <td>{residual.signed_sum.derived_summary.all_finite ? "yes" : "no"}</td>
                      </tr>
                    )}
                    {residual?.signed_sum?.actual_summary && (
                      <tr>
                        <td>actual {residual.signed_sum.actual_name}</td>
                        <td className="num" style={{ textAlign: "right" }}>{fmtCell(residual.signed_sum.actual_summary.l2_norm, 6)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{fmtCell(residual.signed_sum.actual_summary.rms, 6)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{fmtCell(residual.signed_sum.actual_summary.max_abs, 6)}</td>
                        <td>{residual.signed_sum.actual_summary.all_finite ? "yes" : "no"}</td>
                      </tr>
                    )}
                  </tbody>
                </table></div>
              </div>
            </div>
          </Card>

          <Card
            title="Norm arithmetic and scalar reconstruction"
            hint={`selected scalar [${selInfo.token}, ${selInfo.coord}] · explicit ε ${fmtCell(arith.epsilon, 7)} (${arith.epsilon_source})`}
            actions={
              <span className="row" style={{ gap: 6 }}>
                <span className={`pill ${arith.match_actual ? "ok" : "warn"}`}>
                  {arith.match_actual ? "matches captured output" : "differs from captured output"}
                </span>
                {arith.norm_disabled && <span className="pill warn">norm disabled / bypassed</span>}
              </span>
            }
          >
            <div className="row" style={{ gap: 8, flexWrap: "wrap" }} data-testid="norm-reconstruct">
              <StatCell label="x_i" value={fmtCell(arith.x, 8)} sub={`coord [${selInfo.token}, ${selInfo.coord}]`} />
              {isLayerNorm && <StatCell label="mean μ" value={fmtCell(arith.mean, 8)} sub="LayerNorm mean subtraction" />}
              {isLayerNorm && <StatCell label="centered x−μ" value={fmtCell(arith.centered_x, 8)} />}
              <StatCell label="square" value={fmtCell(arith.square, 8)} sub={isLayerNorm ? "(x−μ)²" : "x²"} />
              <StatCell label="reduction count N" value={String(arith.reduction_count)} sub="hidden size" />
              <StatCell label="sum of squares" value={fmtCell(arith.sum_squares, 8)} sub={`float64 ${fmtCell(arith.sum_squares_float64, 8)}`} />
              <StatCell label="mean square" value={fmtCell(arith.mean_square, 8)} sub={`float64 ${fmtCell(arith.mean_square_float64, 8)}`} />
              <StatCell label="epsilon ε" value={fmtCell(arith.epsilon, 8)} sub={arith.epsilon_source} />
              <StatCell label="inverse root" value={fmtCell(arith.inverse_root, 8)} sub={`float64 ${fmtCell(arith.inverse_root_float64, 8)}`} />
              <StatCell label="gain w_i" value={fmtCell(arith.gain, 8)} sub="captured gain vector coordinate" />
              {isLayerNorm && <StatCell label="bias" value={fmtCell(arith.bias, 8)} sub={arith.bias_available ? "LayerNorm bias" : "no bias weight"} />}
              <StatCell label="normalized (derived)" value={fmtCell(arith.normalized, 9)} sub={arith.normalized_exact || undefined} />
              <StatCell label="actual normalized" value={fmtCell(arith.actual_normalized, 9)} sub={arith.actual_exact || undefined} />
              <StatCell
                label="delta derived − actual"
                value={deltaText(arith.delta_reconstruction_actual, 9)}
                sub={`tolerance rtol ${fmtCell(arith.tolerance?.rtol, 3)} · atol ${fmtCell(arith.tolerance?.atol, 3)} (${arith.tolerance?.dtype})`}
              />
            </div>
            <div className="small" style={{ marginTop: 6 }}>
              <b>Reconstruction formula:</b>{" "}
              <span className="mono">
                {isLayerNorm
                  ? `y = (x − μ) · rsqrt(mean_square + ε) · gain${arith.bias_available ? " + bias" : ""}`
                  : "y = x · rsqrt(mean_square + ε) · gain"}
              </span>{" "}
              · actual output captured from the Python forward pass · <span className="faint">{arith.labels?.derived}</span>
            </div>
            {arith.norm_disabled && (
              <div className="small" style={{ marginTop: 4 }}>
                <span className="pill warn">disabled normalization</span>{" "}
                <span className="faint">
                  {arith.labels?.disabled} — reconstruction uses the identity normalized output and still matches the
                  captured bypassed value.
                </span>
              </div>
            )}
            <details style={{ marginTop: 8 }}>
              <summary className="small">Per-coordinate squares and normalized outputs ({coordTotal})</summary>
              <div className="row" style={{ gap: 6, marginTop: 6 }}>
                <input
                  className="input"
                  style={{ width: 130 }}
                  placeholder="filter hidden index"
                  aria-label="Filter per-coordinate rows"
                  value={coordQuery}
                  onChange={(e) => {
                    setCoordQuery(e.target.value);
                    setCoordPage(0);
                  }}
                />
                <span className="faint small">
                  rows {coordRows.length ? safeCoordPage * pageSize + 1 : 0}–
                  {safeCoordPage * pageSize + coordRows.length} of {filteredCoords.length} matches / {coordTotal} total
                </span>
                <button
                  type="button"
                  className="btn sm"
                  disabled={safeCoordPage <= 0}
                  onClick={() => setCoordPage(Math.max(0, safeCoordPage - 1))}
                >
                  ← prev
                </button>
                <button
                  type="button"
                  className="btn sm"
                  disabled={safeCoordPage >= maxCoordPage}
                  onClick={() => setCoordPage(Math.min(maxCoordPage, safeCoordPage + 1))}
                >
                  next →
                </button>
              </div>
              <div className="scroll-x"><table className="t small" aria-label="Per-coordinate squares and normalized outputs" data-testid="norm-coord-table">
                <thead>
                  <tr>
                    <th>hidden</th>
                    <th style={{ textAlign: "right" }}>input</th>
                    {isLayerNorm && <th style={{ textAlign: "right" }}>centered</th>}
                    <th style={{ textAlign: "right" }}>square</th>
                    <th style={{ textAlign: "right" }}>gain</th>
                    {isLayerNorm && <th style={{ textAlign: "right" }}>bias</th>}
                    <th style={{ textAlign: "right" }}>normalized</th>
                    <th style={{ textAlign: "right" }}>actual</th>
                    <th style={{ textAlign: "right" }}>Δ</th>
                  </tr>
                </thead>
                <tbody>
                  {coordRows.map((row) => (
                    <tr key={row.hidden} className={Number(row.hidden) === Number(selInfo.coord) ? "sel" : ""}>
                      <td className="num">{row.hidden}</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(row.input, 6)}</td>
                      {isLayerNorm && <td className="num" style={{ textAlign: "right" }}>{fmtCell(row.centered, 6)}</td>}
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(row.square, 6)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(row.gain, 6)}</td>
                      {isLayerNorm && <td className="num" style={{ textAlign: "right" }}>{fmtCell(row.bias, 6)}</td>}
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(row.normalized, 7)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(row.actual, 7)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{deltaText(row.delta, 8)}</td>
                    </tr>
                  ))}
                </tbody>
              </table></div>
              {selectedPath.per_coordinate_truncated && (
                <div className="faint small">per-coordinate list truncated to {perCoord.length} rows</div>
              )}
            </details>
          </Card>

          <Card
            title="Step arithmetic within the recorded operation"
            hint="labelled derivation · step through squares, reduction, epsilon, inverse root and output"
            actions={
              <span className="row" style={{ gap: 4 }}>
                <span className="pill">step {steps.length ? safeStep + 1 : 0}/{steps.length}</span>
                <button
                  type="button"
                  className="btn sm"
                  data-testid="norm-step-prev"
                  disabled={safeStep <= 0}
                  onClick={() => setStepIdx(Math.max(0, safeStep - 1))}
                >
                  ← prev
                </button>
                <button
                  type="button"
                  className="btn sm primary"
                  data-testid="norm-step-next"
                  disabled={safeStep >= steps.length - 1}
                  onClick={() => setStepIdx(Math.min(steps.length - 1, safeStep + 1))}
                >
                  next →
                </button>
                <button type="button" className="btn sm ghost" onClick={() => setStepIdx(0)} disabled={safeStep === 0}>
                  reset
                </button>
              </span>
            }
          >
            {step ? (
              <div className="col" style={{ gap: 6 }} data-testid="norm-derivation-step" data-step-index={safeStep}>
                <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                  <span className="pill accent">{step.kind || "derivation"}</span>
                  <span className="pill">source {step.source}</span>
                  <span className="pill">{step.precision}</span>
                  <b>{step.label}</b>
                </div>
                <div className="mono small">{step.expression}</div>
                <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
                  <StatCell label="value" value={fmtCell(step.value, 10)} sub={step.exact || undefined} />
                  <StatCell label="float64 reference" value={fmtCell(step.float64, 10)} />
                  {step.match !== undefined && (
                    <StatCell
                      label="comparison"
                      value={step.match ? "within tolerance" : "outside tolerance"}
                      sub={`${step.tolerance?.formula || ""}`}
                    />
                  )}
                </div>
                {step.note && <div className="faint small">{step.note}</div>}
                <div className="small faint">{derivation?.labels?.labelled}: {derivation?.labels?.actual}</div>
              </div>
            ) : (
              <span className="faint">No derivation steps (finite arithmetic unavailable).</span>
            )}
            {accumulation && (
              <div className="col" style={{ gap: 6, marginTop: 10 }}>
                <b className="small">Precision and accumulation differences</b>
                <div className="scroll-x"><table className="t small" aria-label="Precision and accumulation differences" data-testid="norm-accumulation-table">
                  <thead>
                    <tr>
                      <th>reduction</th>
                      <th style={{ textAlign: "right" }}>value</th>
                      <th>notes</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>sequential {accumulation.sequential_dtype?.dtype}</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(accumulation.sequential_dtype?.value, 10)}</td>
                      <td className="faint">{accumulation.labels?.sequential_dtype}</td>
                    </tr>
                    <tr>
                      <td>torch dtype reduction</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(accumulation.dtype_reduction?.value, 10)}</td>
                      <td className="faint">{accumulation.labels?.dtype_reduction}</td>
                    </tr>
                    <tr>
                      <td>float64 reference</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(accumulation.float64_reference?.value, 10)}</td>
                      <td className="faint">{accumulation.labels?.float64_reference}</td>
                    </tr>
                    {Object.entries(accumulation.differences || {}).map(([k, v]: any) => (
                      <tr key={k}>
                        <td className="mono">{k}</td>
                        <td className="num" style={{ textAlign: "right" }}>
                          {v?.available ? fmtCell(v.value, 10) : "unavailable"}
                        </td>
                        <td className="faint">
                          {v?.available ? `|diff| ${fmtCell(v.abs, 10)}` : v?.reason || "nonfinite"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table></div>
                <details>
                  <summary className="small">
                    Chunked accumulation ({accumulation.chunks?.length ?? 0} chunks × {accumulation.chunk_size ?? "?"})
                  </summary>
                  <div className="scroll-x"><table className="t small" aria-label="Chunked accumulation">
                    <thead>
                      <tr>
                        <th>coords</th>
                        <th style={{ textAlign: "right" }}>partial dtype sum</th>
                        <th style={{ textAlign: "right" }}>partial float64 sum</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(accumulation.chunks || []).slice(0, 40).map((c: AnyObj) => (
                        <tr key={`${c.start}-${c.stop}`}>
                          <td className="mono">
                            [{c.start}, {c.stop}) · n={c.count}
                          </td>
                          <td className="num" style={{ textAlign: "right" }}>{fmtCell(c.partial_sum_dtype, 9)}</td>
                          <td className="num" style={{ textAlign: "right" }}>{fmtCell(c.partial_sum_float64, 9)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table></div>
                </details>
                <div className="faint small">
                  tolerance: {fmtCell(derivation?.precision?.tolerance?.formula, 6)} · dtype eps{" "}
                  {fmtCell(derivation?.precision?.tolerance?.dtype_eps, 4)} · reduction count{" "}
                  {derivation?.precision?.tolerance?.reduction_count}
                </div>
                <div className="small">
                  <span className="pill accent">derivation</span> {derivation?.labels?.derivation}
                </div>
              </div>
            )}
          </Card>

          <Card
            title="Next projection link and slot ratios"
            hint="each normalized contribution linked to the next real projection; ratios charted per slot"
          >
            <div className="grid2" style={{ gap: 12 }}>
              <div className="col" style={{ gap: 6 }}>
                <b className="small">Next projection contributions</b>
                {projections.length === 0 && <span className="faint">No projection link available.</span>}
                {projections.map((proj: AnyObj, i: number) => (
                  <div key={`${proj.operation}-${i}`} className="small" style={{ border: "1px solid var(--border)", borderRadius: 6, padding: 8 }}>
                    <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                      <span className="pill accent">{proj.operation}</span>
                      <span className="mono faint">{proj.weight_name}</span>
                      <span className="pill">row {proj.selected_projection_row}</span>
                      {proj.recorded_event?.event_index != null && (
                        <span className="pill">recorded event #{proj.recorded_event.event_index}</span>
                      )}
                    </div>
                    <div className="mono small">{proj.formula}</div>
                    <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
                      <StatCell label="y_i" value={fmtCell(proj.selected_input_value, 8)} />
                      <StatCell label="weight at" value={fmtCell(proj.weight_at, 8)} />
                      <StatCell label="contribution" value={fmtCell(proj.contribution, 8)} />
                      <StatCell label="projection output" value={fmtCell(proj.output_value, 8)} />
                      <StatCell
                        label="share of output"
                        value={proj.share_defined ? fmtCell(proj.share_of_output, 6) : "undefined (zero output)"}
                      />
                      {proj.actual_comparison && (
                        <StatCell
                          label="actual − derived"
                          value={deltaText(proj.actual_comparison.derived_minus_actual, 8)}
                          sub={proj.actual_comparison.source}
                        />
                      )}
                    </div>
                    {proj.actual_comparison && (
                      <div className="faint small">
                        actual captured {proj.operation}[{selInfo.token}, {proj.selected_projection_row}] ={" "}
                        {fmtCell(proj.actual_comparison.actual, 8)} · derived {fmtCell(proj.output_value, 8)}
                      </div>
                    )}
                    {proj.recorded_event?.address && (
                      <div className="faint small mono">
                        event address {proj.recorded_event.address} · fingerprint {String(proj.recorded_event.fingerprint || "").slice(0, 20)}…
                      </div>
                    )}
                  </div>
                ))}
                <div className="faint small">{selectedPath.labels?.derived}</div>
              </div>
              <div className="col" style={{ gap: 6 }}>
                <b className="small">Ratios and angles per slot (selected token)</b>
                {chartSeries.length > 0 ? (
                  <div data-testid="norm-ratios-chart">
                    <LineChart series={chartSeries} xLabels={chart?.x || []} height={180} markers yFormat={(v) => fmtCell(v, 3)} />
                  </div>
                ) : (
                  <span className="faint">No ratio chart data.</span>
                )}
                <div className="scroll-x" style={{ maxHeight: 220, overflowY: "auto" }}>
                  <table className="t small" aria-label="Ratios and angles per slot" data-testid="norm-ratios-table">
                    <thead>
                      <tr>
                        <th>slot</th>
                        <th>layer</th>
                        <th>occ</th>
                        <th style={{ textAlign: "right" }}>attn ratio</th>
                        <th style={{ textAlign: "right" }}>mlp ratio</th>
                        <th style={{ textAlign: "right" }}>attn angle°</th>
                        <th style={{ textAlign: "right" }}>mlp angle°</th>
                        <th style={{ textAlign: "right" }}>mid/pre</th>
                        <th style={{ textAlign: "right" }}>post/pre</th>
                      </tr>
                    </thead>
                    <tbody>
                      {ratios.map((r: AnyObj) => (
                        <tr
                          key={`${r.slot}-${r.layer}-${r.occurrence}`}
                          className={Number(r.slot) === Number(selInfo.slot) ? "sel" : ""}
                          onClick={() => setSlotInput(String(r.slot))}
                          style={{ cursor: "pointer" }}
                          title="Click to select this slot"
                        >
                          <td className="num">{r.slot}</td>
                          <td className="num">L{r.layer}</td>
                          <td className="num">{r.occurrence}</td>
                          <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.ratios?.attn_branch_vs_resid_pre, 4)}</td>
                          <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.ratios?.mlp_branch_vs_resid_mid, 4)}</td>
                          <td className="num" style={{ textAlign: "right" }}>
                            {r.angles?.attn?.defined ? fmtCell(r.angles.attn.angle_deg, 3) : "undefined"}
                          </td>
                          <td className="num" style={{ textAlign: "right" }}>
                            {r.angles?.mlp?.defined ? fmtCell(r.angles.mlp.angle_deg, 3) : "undefined"}
                          </td>
                          <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.ratios?.resid_mid_vs_resid_pre, 4)}</td>
                          <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.ratios?.resid_post_vs_resid_pre, 4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="faint small">{chart?.labels?.note || ratios[0]?.labels?.derived}</div>
              </div>
            </div>
          </Card>

          <Card
            title="Edit gain, epsilon, branch multiplier or bypass on a branch"
            hint={
              mode === "control"
                ? "isolated virtual workspace · parent control/session/model untouched"
                : "your live session · you can undo or reset every edit"
            }
            actions={
              <span className="row" style={{ gap: 6 }}>
                <span className="pill">workspace rev {workspaceRev}</span>
                <button
                  type="button"
                  className="btn sm"
                  data-testid="norm-undo"
                  disabled={busy || !(activeWorkspace?.undo_count > 0)}
                  onClick={() => void runCommand("undo")}
                >
                  Undo
                </button>
                <button
                  type="button"
                  className="btn sm"
                  data-testid="norm-reset"
                  disabled={busy || !hasWorkspaceEdits}
                  onClick={() => void runCommand("reset")}
                >
                  Reset
                </button>
              </span>
            }
          >
            {notice && (
              <div className="dbg-alert dbg-alert-info" role="status" data-testid="norm-notice">
                <span>{notice}</span>
              </div>
            )}
            {error && (
              <div className="dbg-alert dbg-alert-error" role="alert" data-testid="norm-error">
                <strong>Error</strong>
                <span>{error}</span>
              </div>
            )}
            <div className="row" style={{ gap: 8, flexWrap: "wrap", alignItems: "end" }}>
              <label className="field">
                <span className="label">Edit kind</span>
                <select
                  className="input"
                  aria-label="Norm edit kind"
                  data-testid="norm-edit-kind"
                  value={editKind}
                  onChange={(e) => {
                    setEditKind(e.target.value as any);
                    setPreview(null);
                    setPreviewError(null);
                  }}
                >
                  <option value="gain">Gain (norm weight)</option>
                  <option value="epsilon">Epsilon</option>
                  <option value="branch_multiplier">Branch multiplier</option>
                  <option value="bypass">Bypass branch</option>
                </select>
              </label>
              {editKind === "gain" && (
                <>
                  <label className="field">
                    <span className="label">Set or multiply</span>
                    <select
                      className="input"
                      aria-label="Gain edit mode"
                      data-testid="norm-gain-mode"
                      value={gainMode}
                      onChange={(e) => setGainMode(e.target.value as any)}
                    >
                      <option value="factor">multiply by factor</option>
                      <option value="value">set new value</option>
                    </select>
                  </label>
                  <label className="field">
                    <span className="label">{gainMode === "factor" ? "factor" : "new gain value"}</span>
                    <input
                      className="input"
                      style={{ width: 100 }}
                      aria-label="Gain value or factor"
                      data-testid="norm-gain-input"
                      value={gainInput}
                      onChange={(e) => setGainInput(e.target.value)}
                    />
                  </label>
                  <label className="row small" style={{ gap: 4, alignItems: "center", paddingBottom: 6 }}>
                    <input
                      type="checkbox"
                      aria-label="All hidden coordinates"
                      data-testid="norm-gain-all"
                      checked={gainAll}
                      onChange={(e) => setGainAll(e.target.checked)}
                    />
                    all hidden coordinates (blank = selected coord {coordInput || "?"})
                  </label>
                </>
              )}
              {editKind === "epsilon" && (
                <>
                  <label className="field">
                    <span className="label">epsilon ε</span>
                    <input
                      className="input"
                      style={{ width: 100 }}
                      aria-label="Epsilon edit value"
                      data-testid="norm-eps-value"
                      value={epsValue}
                      onChange={(e) => setEpsValue(e.target.value)}
                    />
                  </label>
                  <label className="field">
                    <span className="label">scope</span>
                    <select
                      className="input"
                      aria-label="Epsilon edit scope"
                      data-testid="norm-eps-scope"
                      value={epsScope}
                      onChange={(e) => setEpsScope(e.target.value as any)}
                    >
                      <option value="path">selected path/slot only</option>
                      <option value="global">all norms (model knob)</option>
                    </select>
                  </label>
                </>
              )}
              {(editKind === "branch_multiplier" || editKind === "bypass") && (
                <>
                  <label className="field">
                    <span className="label">branch</span>
                    <select
                      className="input"
                      aria-label="Branch to edit"
                      data-testid="norm-branch-select"
                      value={branchName}
                      onChange={(e) => setBranchName(e.target.value as any)}
                    >
                      <option value="attn">attention branch (attn_out)</option>
                      <option value="mlp">MLP branch (mlp_out)</option>
                    </select>
                  </label>
                  {editKind === "branch_multiplier" && (
                    <label className="field">
                      <span className="label">multiplier</span>
                      <input
                        className="input"
                        style={{ width: 90 }}
                        aria-label="Branch multiplier"
                        data-testid="norm-branch-factor"
                        value={branchFactor}
                        onChange={(e) => setBranchFactor(e.target.value)}
                      />
                    </label>
                  )}
                  <span className="small faint" style={{ paddingBottom: 6 }}>
                    slot {slotInput || "?"} · layer L{layerForSlot(strictInt(slotInput) ?? 0)}
                  </span>
                </>
              )}
            </div>
            <div className="small faint" style={{ marginTop: 4 }}>
              Gain targets <span className="mono">{path}</span> slot {path === "final" ? "final" : slotInput || "?"} hidden{" "}
              {gainAll ? "all" : coordInput || "?"}; epsilon path scope applies only this path/slot override, global changes
              the model-wide rms_eps knob; branch edits target the selected slot (repeated slots stay distinct).
            </div>
            {recordedMode && (
              <div className="dbg-alert dbg-alert-info" role="status">
                <span>
                  Recorded-event inspection is read-only and uses an isolated replay clone from the nearest checkpoint.
                  Clear event # to preview or apply edits against the live isolated workspace.
                </span>
              </div>
            )}
            <div className="row" style={{ gap: 8, marginTop: 8 }}>
              <button
                type="button"
                className="btn primary"
                data-testid="norm-preview"
                disabled={previewLoading || busy || recordedMode || (mode === "control" && !controlPausedReady)}
                onClick={() => void previewEdit()}
              >
                {previewLoading ? "Previewing…" : "Preview edit (read-only)"}
              </button>
              <button
                type="button"
                className="btn"
                data-testid="norm-apply"
                disabled={busy || recordedMode || (mode === "control" && !controlPausedReady)}
                onClick={() => void applyEdit()}
              >
                {busy ? "Applying…" : mode === "control" ? "Apply to isolated workspace" : "Apply to my session"}
              </button>
              {preview && (
                <span className="faint small">
                  preview bound to session rev {preview.bind?.session_revision ?? sessionRev} · workspace rev{" "}
                  {preview.workspace?.revision ?? workspaceRev} · explicit commit required
                </span>
              )}
            </div>
            {previewError && (
              <div className="dbg-alert dbg-alert-error" role="alert" data-testid="norm-preview-error">
                <strong>Preview rejected</strong>
                <span>{previewError}</span>
              </div>
            )}
            {preview && (
              <div className="col" style={{ gap: 8, marginTop: 8 }} data-testid="norm-preview-result">
                <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                  <span className="pill accent">{preview.edit?.label || preview.edit?.kind}</span>
                  <span className="pill">{preview.action || "preview_edit"}</span>
                  {preview.parent_untouched && <span className="pill ok">parent untouched</span>}
                  {preview.isolated && <span className="pill accent">isolated workspace</span>}
                  {preview.would_mutate?.weights && <span className="pill warn">gain weight candidate</span>}
                  {(preview.would_mutate?.knobs || preview.would_mutate?.epsilon_path_override) && (
                    <span className="pill warn">epsilon candidate</span>
                  )}
                  {preview.would_mutate?.branch_override && <span className="pill warn">branch candidate</span>}
                  {preview.warnings?.map((w: string) => (
                    <span key={w} className="pill danger">
                      {w}
                    </span>
                  ))}
                </div>
                <div className="faint small">{preview.edit?.description}</div>
                {preview.committed && (
                  <div className="small">
                    <span className="pill ok">committed</span>{" "}
                    <span className="faint">
                      scope {preview.committed.scope} · virtual override {String(preview.committed.virtual_override)} ·
                      live branch mutated {String(preview.committed.live_branch_mutated ?? false)}
                    </span>
                  </div>
                )}
                <div className="grid2" style={{ gap: 12 }}>
                  <div className="col" style={{ gap: 4 }}>
                    <b className="small">Before → after selected scalar and norm output</b>
                    <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
                      <StatCell
                        label="scalar before"
                        value={fmtCell(preview.focus?.before?.arithmetic?.normalized, 9)}
                        sub={`actual ${fmtCell(preview.focus?.before?.arithmetic?.actual_normalized, 9)}`}
                      />
                      <StatCell
                        label="scalar after"
                        value={fmtCell(preview.focus?.after?.arithmetic?.normalized, 9)}
                        sub={`actual ${fmtCell(preview.focus?.after?.arithmetic?.actual_normalized, 9)}`}
                      />
                      <StatCell label="Δ scalar" value={deltaText(preview.focus?.delta?.normalized_scalar, 9)} />
                      <StatCell
                        label="Δ normalized L2"
                        value={fmtCell(preview.focus?.delta?.normalized_vector?.l2_delta, 7)}
                        sub={`changed ${preview.focus?.delta?.normalized_vector?.changed_count ?? "—"} coords`}
                      />
                      <StatCell
                        label="Δ input L2"
                        value={fmtCell(preview.focus?.delta?.input_vector?.l2_delta, 7)}
                        sub={`changed ${preview.focus?.delta?.input_vector?.changed_count ?? "—"} coords`}
                      />
                    </div>
                    <div className="small">
                      <AngleLine angle={preview.focus?.after?.residual_terms?.angle} />
                    </div>
                    <div className="small faint">
                      before residual L2 {fmtCell(preview.focus?.before?.residual_terms?.residual?.summary?.l2_norm, 6)} ·
                      after residual L2 {fmtCell(preview.focus?.after?.residual_terms?.residual?.summary?.l2_norm, 6)} · before
                      branch L2 {fmtCell(preview.focus?.before?.residual_terms?.branch?.summary?.l2_norm, 6)} · after branch L2{" "}
                      {fmtCell(preview.focus?.after?.residual_terms?.branch?.summary?.l2_norm, 6)}
                    </div>
                  </div>
                  <div className="col" style={{ gap: 4 }}>
                    <b className="small">Next projection and target rank</b>
                    {preview.next_projection?.delta ? (
                      <div className="small">
                        operation <span className="pill">{preview.next_projection.delta.operation}</span> · row{" "}
                        {preview.next_projection.delta.selected_projection_row} · Δ contribution{" "}
                        <b className="num">{deltaText(preview.next_projection.delta.contribution, 8)}</b> · Δ output{" "}
                        <b className="num">{deltaText(preview.next_projection.delta.output_value, 8)}</b>
                      </div>
                    ) : (
                      <span className="faint small">projection delta unavailable</span>
                    )}
                    {preview.target_rank?.before?.available ? (
                      <div className="small">
                        target #{preview.target_rank.target?.token_id} rank{" "}
                        <b className="num">{preview.target_rank.before.rank}</b> →{" "}
                        <b className="num">{preview.target_rank.after?.rank ?? "—"}</b> (Δrank{" "}
                        {preview.target_rank.delta_rank == null
                          ? "—"
                          : `${preview.target_rank.delta_rank > 0 ? "+" : ""}${preview.target_rank.delta_rank}`}
                        ) · logit {fmtCell(preview.target_rank.before?.logit, 5)} →{" "}
                        {fmtCell(preview.target_rank.after?.logit, 5)} · p{" "}
                        {fmtCell(preview.target_rank.before?.probability, 5)} →{" "}
                        {fmtCell(preview.target_rank.after?.probability, 5)}
                        <span className="faint"> · {preview.target_rank.labels?.rank}</span>
                      </div>
                    ) : (
                      <span className="faint small">{preview.target_rank?.before?.reason || "rank unavailable"}</span>
                    )}
                    <div className="faint small">{preview.labels?.preview}</div>
                  </div>
                </div>
              </div>
            )}
            {lastResult && (
              <div className="small" style={{ marginTop: 8, borderTop: "1px solid var(--border)", paddingTop: 6 }}>
                <b>Last workspace result</b> · action {lastResult.action || lastResult.op || "edit"}{" "}
                {lastResult.committed && (
                  <>
                    <span className="pill ok">committed {String(lastResult.committed.scope)}</span>{" "}
                    {lastResult.committed.virtual_override && <span className="pill accent">isolated virtual override</span>}{" "}
                  </>
                )}
                {lastResult.reverted && <span className="pill">reverted {String(lastResult.reverted.kind)}</span>}{" "}
                {lastResult.changed !== undefined && (
                  <span className="pill">{lastResult.changed ? "changed" : "no-op"}</span>
                )}{" "}
                <span className="faint">
                  session rev {lastResult.bind?.session_revision ?? lastResult.session_revision ?? "?"} · workspace rev{" "}
                  {lastResult.workspace?.revision ?? lastResult.workspace_revision ?? "?"}
                </span>
              </div>
            )}
            <div className="small" style={{ marginTop: 6 }}>
              <b>Workspace edits</b>{" "}
              <span className="faint">
                {mode === "control"
                  ? "isolated virtual candidate overrides (control, session, model and interventions stay untouched)"
                  : "your live session: edits to weights, settings and branches, all of which can be undone"}
              </span>
              {entries.length === 0 && !virtualGains && <div className="faint">No edits applied yet.</div>}
              {entries.length > 0 && (
                <ul style={{ margin: "4px 0 0 16px", padding: 0 }}>
                  {entries.map((e: AnyObj) => (
                    <li key={e.id} className="small">
                      <span className="pill">{e.kind}</span> {e.label || e.edit?.label || ""}
                      {e.gain_key && <span className="faint mono"> · {e.gain_key}</span>}
                      {e.eps_key && <span className="faint mono"> · {e.eps_key}</span>}
                      {e.branch_key && <span className="faint mono"> · {e.branch_key}</span>}
                      {e.intervention_id != null && <span className="faint"> · intervention #{e.intervention_id}</span>}
                    </li>
                  ))}
                </ul>
              )}
              {virtualGains && Object.keys(virtualGains).length > 0 && (
                <div className="faint small" style={{ marginTop: 4 }}>
                  virtual gain overrides: {Object.keys(virtualGains).join(", ")}
                </div>
              )}
              <div className="faint small" style={{ marginTop: 4 }}>
                {activeWorkspace?.labels?.isolation || activeWorkspace?.labels?.scope || "workspace labels available after first apply"}
              </div>
            </div>
          </Card>
        </>
      )}
    </div>
  );
}
