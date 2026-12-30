import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card } from "../components/ui";
import { controlApi } from "../control";
import { refreshStatus } from "../debug/controller";

type Mode = "v1" | "control";
type AnyObj = Record<string, any>;

let qkvCmdSeq = 0;
function newCmd(prefix: string): string {
  qkvCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${qkvCmdSeq.toString(36)}`.slice(0, 100);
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

function errInfo(e: any): { code: string; status: number; reason: string } {
  const err = e?.data?.error || {};
  return {
    code: String(err.code || ""),
    status: Number(e?.status ?? err.status ?? 0),
    reason: String(err.details?.reason || ""),
  };
}

function isAbortError(e: any): boolean {
  return e?.name === "AbortError" || /aborted|cancelled/i.test(String(e?.message || ""));
}

function isTransientControlRace(e: any): boolean {
  const info = errInfo(e);
  return info.status === 409 || info.code === "stale" || info.code === "busy";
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
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return v.toExponential(Math.max(1, digits - 1));
  return String(Number(v.toPrecision(digits)));
}

function StatPill({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <span className="pill" title={label}>
      <span className="faint">{label} </span>
      <b className="num">{children}</b>
    </span>
  );
}

export function QkvWorkbench({ mode, compact = false }: { mode: Mode; compact?: boolean }) {
  const labState = useLab((s) => s.state);
  const labInfo = useLab((s) => s.info);
  const labRev = useLab((s) => s.rev);
  const snap = useLab((s) => s.debug.snapshot);
  const cap = useLab((s) => s.debug.capability);
  const ownershipLost = useLab((s) => s.debug.ownershipLost);
  const pendingMap = useLab((s) => s.debug.pending);
  const pendingBusy = useMemo(
    () => Object.values(pendingMap || {}).some((p: any) => p && p.status === "inflight"),
    [pendingMap],
  );

  const [projection, setProjection] = useState("q_proj");
  const [tokenInput, setTokenInput] = useState("");
  const [slotInput, setSlotInput] = useState("0");
  const [headInput, setHeadInput] = useState("0");
  const [dimInput, setDimInput] = useState("0");
  const [inCoordInput, setInCoordInput] = useState("0");
  const [valueSource, setValueSource] = useState<"auto" | "computed" | "cache">("auto");
  const [eventInput, setEventInput] = useState("");
  const [termOffset, setTermOffset] = useState(0);
  const [termLimit] = useState(12);
  const [vectorOffset, setVectorOffset] = useState(0);
  const [vectorLimit] = useState(16);
  const [refreshNonce, setRefreshNonce] = useState(0);

  const [inspectData, setInspectData] = useState<AnyObj | null>(null);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [workspace, setWorkspace] = useState<AnyObj | null>(null);
  const reqSeqRef = useRef(0);

  const [editKind, setEditKind] = useState<"projected" | "product_input">("projected");
  const [editStage, setEditStage] = useState<"projection" | "pre_pos" | "post_pos">("post_pos");
  const [editProjection, setEditProjection] = useState("k_proj");
  const [editMode, setEditMode] = useState<"set" | "delta" | "multiply">("delta");
  const [editValue, setEditValue] = useState("0.25");
  const [editCoord, setEditCoord] = useState("0");
  const [preview, setPreview] = useState<AnyObj | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const gateSupported = (labInfo?.arch?.supports_gate !== false) && (labInfo?.model?.capabilities?.gate?.supported !== false);
  const ropeSupported = (labInfo?.arch?.supports_rope !== false) && (labInfo?.model?.capabilities?.rope?.supported !== false);
  const gateReason = String(labInfo?.arch?.gate_disabled_reason || labInfo?.model?.capabilities?.gate?.detail || "GPT-2 plain MLP has no gate projection; gate controls are disabled.");
  const ropeReason = String(labInfo?.arch?.rope_disabled_reason || labInfo?.model?.capabilities?.rope?.detail || "learned absolute positions; RoPE controls are disabled.");
  const controlReady = mode !== "control" || (!!snap && !!cap && !ownershipLost);
  const controlPausedReady = controlReady && !!snap && (snap.state === "ready" || snap.state === "paused") && !snap.closed;
  const activeWorkspace = workspace ?? (mode === "control" ? snap?.qkv ?? null : null) ?? inspectData?.workspace ?? null;
  const workspaceRev = Number(activeWorkspace?.revision ?? 0);
  const liveSessionRev = Number(labState?.revision ?? 0);
  const sessionRev =
    mode === "v1"
      ? liveSessionRev
      : Number(snap?.session_revision ?? inspectData?.bind?.session_revision ?? liveSessionRev);
  const snapKey = mode === "control" && snap
    ? `${snap.control_id}:${snap.revision}:${snap.cursor}:${snap.state}:${snap.session_revision ?? ""}`
    : "";
  const workRev = mode === "control" ? `${snapKey}:${workspaceRev}` : `${labRev}:${Number(labState?.revision ?? 0)}:${workspaceRev}`;
  const bind = inspectData?.bind || {};
  const inspectWorkspaceRev = Number(inspectData?.workspace_revision ?? inspectData?.workspace?.revision ?? 0);
  const staleInspect =
    !!inspectData &&
    (mode === "v1"
      ? Number(bind.session_revision) !== liveSessionRev || inspectWorkspaceRev !== workspaceRev
      : Number(inspectData.revision ?? snap?.revision ?? -1) !== Number(snap?.revision ?? -1) ||
        (inspectData.cursor != null && snap?.cursor != null && String(inspectData.cursor) !== String(snap.cursor)) ||
        inspectWorkspaceRev !== workspaceRev);

  // Build selection; invalid inputs are reported rather than sent.
  const buildSelection = useCallback((): { sel?: AnyObj; error?: string } => {
    const slot = strictInt(slotInput);
    if (slot == null || slot < 0) return { error: "slot must be a non-negative integer" };
    if (!tokenInput.trim()) {
      // omit token: backend defaults to last context token
    } else {
      const t = strictInt(tokenInput);
      if (t == null || t < 0) return { error: "token must be a non-negative integer" };
    }
    const head = strictInt(headInput);
    if (head == null || head < 0) return { error: "head must be a non-negative integer" };
    const dim = strictInt(dimInput);
    if (dim == null || dim < 0) return { error: "dim must be a non-negative integer" };
    const sel: AnyObj = {
      projection, slot, head, dim, value_source: valueSource,
      term_offset: termOffset, term_limit: termLimit, vector_offset: vectorOffset, vector_limit: vectorLimit,
    };
    if (tokenInput.trim()) sel.token = strictInt(tokenInput);
    if (inCoordInput.trim()) {
      const ic = strictInt(inCoordInput);
      if (ic == null || ic < 0) return { error: "in_coord must be a non-negative integer" };
      sel.in_coord = ic;
    }
    if (mode === "control" && eventInput.trim()) {
      const ev = strictInt(eventInput);
      if (ev == null || ev < 0) return { error: "event index must be a non-negative integer" };
      return { sel: { event_index: ev, token: sel.token, slot, head, dim, projection, value_source: valueSource, term_offset: termOffset, term_limit: termLimit, vector_offset: vectorOffset, vector_limit: vectorLimit } };
    }
    return { sel };
  }, [projection, slotInput, tokenInput, headInput, dimInput, inCoordInput, valueSource, eventInput, mode, termOffset, termLimit, vectorOffset, vectorLimit]);

  const selection = useMemo(() => buildSelection(), [buildSelection]);
  const selKey = JSON.stringify(selection.sel || selection.error || null);

  // Reset paging/preview when selection changes.
  const lastSelKey = useRef("");
  useEffect(() => {
    if (lastSelKey.current !== selKey) {
      lastSelKey.current = selKey;
      setTermOffset(0);
      setVectorOffset(0);
      setPreview(null);
      setPreviewError(null);
    }
  }, [selKey]);

  // Inspect selected projection/head with debounce, abort and fresh-binding guard.
  // Control auto-refresh waits for pending step/run commands to acknowledge,
  // skips stale response bindings, and debounces rapid stepping.
  useEffect(() => {
    if (mode === "control" && !snap) {
      setInspectData(null);
      setInspectError("No live control yet: start a control in Debug to inspect Q/K/V projections.");
      setLoading(false);
      return;
    }
    if (mode === "control" && !controlPausedReady) {
      setLoading(false);
      setInspectData((prev) => (prev ? prev : null));
      setInspectError(
        !controlReady
          ? "Control capability unavailable."
          : pendingBusy
            ? null
            : `Control is ${snap?.state}; pause to inspect matrix products and heads.`,
      );
      return;
    }
    if (selection.error || !selection.sel) {
      setInspectData(null);
      setInspectError(selection.error || "invalid selection");
      setLoading(false);
      return;
    }
    if (mode === "control" && pendingBusy) {
      // Keep bound data visible (stale pill) while a command is in flight.
      setLoading(false);
      return;
    }
    if (busy) {
      // Workspace apply/undo/reset bumps the cursor; wait for the command and
      // acknowledge the new snapshot before scheduling a fresh inspect.
      setLoading(false);
      return;
    }
    let cancelled = false;
    let ctrl: AbortController | null = null;
    const seq = ++reqSeqRef.current;
    setLoading(true);
    setInspectError(null);
    const timer = window.setTimeout(async () => {
      ctrl = new AbortController();
      try {
        let body: AnyObj;
        if (mode === "v1") {
          body = await api.post<AnyObj>("/qkv/inspect", selection.sel, { signal: ctrl.signal });
        } else {
          body = await controlApi.qkvPreview({
            control_id: snap!.control_id,
            owner_capability: cap!,
            command_id: newCmd("qkv-inspect"),
            expected_revision: snap!.revision,
            cursor: snap!.cursor,
            op: "inspect",
            params: selection.sel,
          }, { signal: ctrl.signal });
        }
        if (cancelled || ctrl.signal.aborted || seq !== reqSeqRef.current) return;
        // Fresh binding guard: ignore a response that belongs to an older revision/cursor.
        if (mode === "control" && body.revision != null && snap && Number(body.revision) !== Number(snap.revision)) return;
        if (mode === "v1" && body.session_revision != null && Number(body.session_revision) !== Number(useLab.getState().state?.revision ?? body.session_revision)) return;
        setInspectData(body);
        if (body.workspace) setWorkspace(body.workspace);
        if (body.selection?.token != null && !tokenInput.trim()) {
          setTokenInput(String(body.selection.token));
        }
      } catch (e: any) {
        if (cancelled || ctrl.signal.aborted || isAbortError(e) || seq !== reqSeqRef.current) return;
        if (mode === "control" && isTransientControlRace(e)) return;
        setInspectError(errText(e));
      } finally {
        if (!cancelled && seq === reqSeqRef.current) setLoading(false);
      }
    }, mode === "v1" ? 150 : 260);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      ctrl?.abort();
    };
  }, [mode, selKey, workRev, controlPausedReady, controlReady, pendingBusy, busy, cap, snap?.control_id, snap?.revision, snap?.cursor, snap?.state, refreshNonce]);

  const activeSel = inspectData?.selection || {};
  const matmul = inspectData?.matmul || null;
  const headMap = inspectData?.head_mapping || null;
  const inputBlock = matmul?.input || null;
  const weightBlock = matmul?.weight || null;
  const termsBlock = matmul?.terms || null;
  const outputBlock = matmul?.output || null;
  const terms: AnyObj[] = termsBlock?.items || [];
  const totalTerms = Number(termsBlock?.total ?? 0);
  const hasNextTerms = termOffset + terms.length < totalTerms;
  const trace: AnyObj[] = matmul?.trace || [];
  const selectedHead = headMap?.selected || null;
  const cacheTable = headMap?.cache || null;
  const groups: AnyObj[] = headMap?.groups || [];
  const headsRows: AnyObj[] = headMap?.heads || [];

  // Preview edit with explicit selection binding.
  const previewEdit = async () => {
    if (mode === "control" && !controlPausedReady) {
      setPreviewError("Pause the control before previewing edits.");
      return;
    }
    if (selection.error || !selection.sel) {
      setPreviewError(selection.error || "invalid selection");
      return;
    }
    const val = strictNum(editValue);
    if (val == null) {
      setPreviewError("edit value must be a finite number");
      return;
    }
    const edit: AnyObj = {
      kind: editKind,
      projection: editProjection,
      token: strictInt(tokenInput) ?? activeSel.token ?? 0,
      slot: strictInt(slotInput) ?? 0,
      mode: editMode,
      value: val,
    };
    if (editKind === "product_input") {
      const c = strictInt(editCoord);
      if (c == null || c < 0) {
        setPreviewError("input coord must be a non-negative integer");
        return;
      }
      edit.coord = c;
    } else {
      if (editStage !== "projection" && !["q_proj", "k_proj", "v_proj"].includes(editProjection)) {
        setPreviewError("pre_pos/post_pos stages require q_proj, k_proj or v_proj");
        return;
      }
      edit.stage = editStage;
      edit.head = strictInt(headInput) ?? 0;
      edit.dim = strictInt(dimInput) ?? 0;
    }
    const insp: AnyObj = { ...selection.sel };
    delete insp.event_index;
    // Make the inspected cell point at the edit target coordinate when applicable.
    if (editKind === "product_input") insp.projection = editProjection;
    else if (editStage !== "projection") {
      insp.projection = editProjection;
      insp.head = strictInt(headInput) ?? 0;
      insp.dim = strictInt(dimInput) ?? 0;
    } else {
      insp.projection = editProjection;
    }
    setPreviewLoading(true);
    setPreviewError(null);
    setError(null);
    setNotice(null);
    try {
      let body: AnyObj;
      if (mode === "v1") {
        body = await api.post<AnyObj>("/qkv/workspace/preview", {
          op: "preview_edit",
          params: { edit, inspect: insp },
          workspace_id: activeWorkspace?.workspace_id,
          expected_revision: workspaceRev,
          expected_session_revision: sessionRev,
        });
      } else {
        body = await controlApi.qkvPreview({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd("qkv-preview"),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op: "preview_edit",
          params: { edit, inspect: insp },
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

  const runCommand = async (op: "edit" | "undo" | "reset") => {
    if (busy) return;
    if (mode === "control" && !controlPausedReady) {
      setError("Pause the control before running QKV workspace commands.");
      return;
    }
    let params: AnyObj = {};
    if (op === "edit") {
      if (!preview?.edit) {
        setError("Preview an edit before applying it to the isolated workspace.");
        return;
      }
      const edit = { ...preview.edit };
      delete edit.id;
      params = { edit, inspect: preview.focus?.edit ? undefined : selection.sel };
      const insp: AnyObj = { ...selection.sel };
      delete insp.event_index;
      if (edit.kind === "projected" && edit.stage !== "projection") {
        insp.projection = edit.projection;
        insp.head = edit.head;
        insp.dim = edit.dim;
      } else {
        insp.projection = edit.projection;
      }
      params = { edit, inspect: insp };
    }
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      if (mode === "v1") {
        const body = await api.post<AnyObj>("/qkv/workspace/command", {
          command_id: newCmd(`qkv-${op}`),
          op,
          params,
          workspace_id: activeWorkspace?.workspace_id,
          expected_revision: workspaceRev,
          expected_session_revision: sessionRev,
        });
        if (body.state) useLab.getState().setState(body.state);
        if (body.workspace) setWorkspace(body.workspace);
        setNotice(`${op} saved in a separate copy · revision ${body.workspace_revision ?? body.workspace?.revision ?? "?"} · live session untouched`);
        if (op === "edit") setPreview(null);
      } else {
        const body = await controlApi.qkvApply({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd(`qkv-${op}`),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op,
          params,
        });
        if (op === "edit") setPreview(null);
        // Refresh control snapshot (new cursor) before exposing the new workspace revision.
        await refreshStatus({ quiet: true, reason: "qkv workspace apply" });
        if (body.qkv) setWorkspace(body.qkv);
        setNotice(`${op} committed to isolated QKV workspace · rev ${body.qkv?.revision ?? "?"} · parent control/session untouched`);
      }
      setRefreshNonce((n) => n + 1);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  };

  const applyEdit = async () => {
    if (!preview?.edit) {
      setError("Preview first to validate the edit target and prediction.");
      return;
    }
    await runCommand("edit");
  };

  if (mode === "control" && !snap) {
    return (
      <Card title="Matrix products & grouped heads · v2 debugger">
        <p className="faint">
          Start a manual control in Debug to inspect Q/K/V projections, shared KV groups and isolated activation edits.
        </p>
      </Card>
    );
  }

  const sb = preview?.score_boundary || null;
  const entries: AnyObj[] = activeWorkspace?.entries || [];

  return (
    <div className="col" style={{ gap: 14 }} data-testid="qkv-workbench" data-qkv-mode={mode}>
      <Card
        title={compact ? "Matrix products & grouped heads" : "Matrix products & grouped heads · reusable inspector"}
        hint={inspectData ? `bind rev ${bind.session_revision ?? "?"} · cache v${bind.cache_version ?? "?"} · ws rev ${workspaceRev}` : mode === "control" ? "control-bound isolated" : "separate copy · your session stays as it is"}
        actions={
          <span className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            <label className="small">
              map{" "}
              <select className="input" data-testid="qkv-projection-select" aria-label="Linear map" value={projection} onChange={(e) => setProjection(e.target.value)}>
                <option value="q_proj">Q projection</option>
                <option value="k_proj">K projection</option>
                <option value="v_proj">V projection</option>
                <option value="o_proj">O projection</option>
                <option value="gate_proj">MLP gate</option>
                <option value="up_proj">MLP up</option>
                <option value="down_proj">MLP down</option>
                <option value="logits">Unembed logits</option>
              </select>
            </label>
            <label className="small">
              token{" "}
              <input className="input" style={{ width: 54 }} data-testid="qkv-token-input" aria-label="Token index" placeholder="last" value={tokenInput} onChange={(e) => setTokenInput(e.target.value)} />
            </label>
            <label className="small">
              slot{" "}
              <input className="input" style={{ width: 48 }} data-testid="qkv-slot-input" aria-label="Slot" value={slotInput} onChange={(e) => setSlotInput(e.target.value)} />
            </label>
            <label className="small">
              query head{" "}
              <input className="input" style={{ width: 48 }} data-testid="qkv-head-input" aria-label="Query head" value={headInput} onChange={(e) => setHeadInput(e.target.value)} />
            </label>
            <label className="small">
              dim{" "}
              <input className="input" style={{ width: 48 }} data-testid="qkv-dim-input" aria-label="Head dimension" value={dimInput} onChange={(e) => setDimInput(e.target.value)} />
            </label>
            <label className="small">
              in coord{" "}
              <input className="input" style={{ width: 52 }} data-testid="qkv-in-coord-input" aria-label="Input coordinate" value={inCoordInput} onChange={(e) => setInCoordInput(e.target.value)} />
            </label>
            <label className="small">
              source{" "}
              <select className="input" data-testid="qkv-value-source" aria-label="KV value source" value={valueSource} onChange={(e) => setValueSource(e.target.value as any)}>
                <option value="auto">auto</option>
                <option value="computed">replay computed</option>
                <option value="cache">live cache</option>
              </select>
            </label>
            {mode === "control" && (
              <label className="small">
                event #{" "}
                <input className="input" style={{ width: 60 }} data-testid="qkv-event-input" aria-label="Recorded event index" placeholder="live" value={eventInput} onChange={(e) => setEventInput(e.target.value)} title="Optional recorded control event index for isolated replay recapture" />
              </label>
            )}
            <button type="button" className="btn sm" data-testid="qkv-refresh-btn" onClick={() => setRefreshNonce((n) => n + 1)}>Refresh</button>
          </span>
        }
      >
        {inspectError && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="qkv-inspect-error">
            <strong>Inspect rejected</strong>
            <span>{inspectError}</span>
          </div>
        )}
        {staleInspect && (
          <div className="dbg-alert dbg-alert-warn" role="status" data-testid="qkv-stale">
            Displayed values belong to an earlier revision/cursor; refreshing at the settled revision.
          </div>
        )}
        {loading && !inspectData && <span className="faint">Inspecting matrix products and shared head groups…</span>}
        {inspectData && (
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="qkv-bind-row">
            <StatPill label="session rev">{bind.session_revision ?? "—"}</StatPill>
            <StatPill label="compute rev">{bind.compute_revision ?? "—"}</StatPill>
            <StatPill label="cache v">{bind.cache_version ?? "—"}</StatPill>
            <span className="pill mono" title={bind.sequence}>{String(bind.sequence || "").slice(0, 18)}</span>
            <span className="pill">{headMap?.mapping_kind ?? "—"}</span>
            {activeWorkspace?.active && <span className="pill accent">isolated edits {entries.length}</span>}
            {inspectData.selection?.source === "recorded_event" && <span className="pill warn">recorded event #{inspectData.recorded?.event_index}</span>}
            {staleInspect && <span className="pill warn">stale · refreshing</span>}
          </div>
        )}
      </Card>

      {matmul && (
        <Card
          title={`${matmul.label} · ${matmul.operation}`}
          hint={`token ${matmul.selected_token} · out ${matmul.selected_output_coord} · stored W ${weightBlock?.stored_shape?.join("×")}`}
          actions={
            <span className="row" style={{ gap: 6 }}>
              <button type="button" className="btn sm" disabled={termOffset === 0} onClick={() => setTermOffset(Math.max(0, termOffset - termLimit))}>prev terms</button>
              <button type="button" className="btn sm" disabled={!hasNextTerms} data-testid="qkv-terms-next" onClick={() => setTermOffset(termOffset + termLimit)}>next terms</button>
              <button type="button" className="btn sm" disabled={vectorOffset === 0} onClick={() => setVectorOffset(Math.max(0, vectorOffset - vectorLimit))}>prev vector</button>
              <button type="button" className="btn sm" disabled={vectorOffset + vectorLimit >= Number(inputBlock?.values_total ?? 0)} onClick={() => setVectorOffset(vectorOffset + vectorLimit)}>next vector</button>
            </span>
          }
        >
          <div className="small" style={{ marginBottom: 6 }}>
            <code>{matmul.formula}</code>{" "}
            <span className="faint">· {matmul.labels?.authoritative}</span>
          </div>
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="qkv-matmul-summary">
            <StatPill label="actual">
              <span data-testid="qkv-matmul-actual">{fmtCell(outputBlock?.actual, 8)}</span>
            </StatPill>
            <StatPill label="derived f64">{fmtCell(outputBlock?.derived_scaled_float64, 8)}</StatPill>
            <StatPill label="f32 reduction">{fmtCell(outputBlock?.derived_float32_reduction_scaled, 8)}</StatPill>
            <StatPill label="residual">{fmtCell(outputBlock?.residual_rounding, 4)}</StatPill>
            <span className={`pill ${outputBlock?.match_actual ? "ok" : "warn"}`} title={JSON.stringify(outputBlock?.tolerance || {})}>
              {outputBlock?.match_actual ? "matches actual within tolerance" : "actual differs from product derivation"}
            </span>
            {outputBlock?.scale !== 1 && <span className="pill">scale {outputBlock?.scale}</span>}
            {inputBlock?.edited_candidate && <span className="pill accent">edited input candidate</span>}
          </div>
          <div className="row" style={{ gap: 12, alignItems: "flex-start", flexWrap: "wrap", marginTop: 8 }}>
            <div style={{ minWidth: "min(240px, 100%)", flex: 1 }}>
              <div className="label">X · {inputBlock?.source_operation} · shape {inputBlock?.shape?.join("×")}</div>
              <div className="faint small">{inputBlock?.note}</div>
              <div className="faint small mono">
                ‖x‖ {fmtCell(inputBlock?.x_summary?.l2_norm, 4)} · max|v| {fmtCell(inputBlock?.x_summary?.max_abs, 4)} · X[t,{inputBlock?.selected_input_coord}] {fmtCell(inputBlock?.selected_input_value, 8)}
              </div>
              <div className="row" style={{ gap: 4, flexWrap: "wrap", marginTop: 4 }}>
                {(inputBlock?.values || []).map((row: AnyObj) => (
                  <span key={row.index} className="pill mono small" title={`X[token, ${row.index}]`}>{row.index}:{fmtCell(row.value, 5)}</span>
                ))}
              </div>
            </div>
            <div style={{ minWidth: "min(260px, 100%)", flex: 1 }}>
              <div className="label">stored W & transpose</div>
              <div className="mono small">{weightBlock?.key}</div>
              <div className="faint small">
                stored {weightBlock?.stored_shape?.join("×")} strides [{weightBlock?.stored_strides?.join(",")}] · transpose W.T {weightBlock?.transpose_shape?.join("×")} strides [{weightBlock?.transpose_strides?.join(",")}]
                {weightBlock?.tied && <span className="pill" style={{ marginLeft: 4 }}>tied storage</span>}
              </div>
              <div className="faint small">
                bias: {weightBlock?.bias?.present ? <b className="mono">{weightBlock?.bias?.key} = {fmtCell(weightBlock?.bias?.value, 8)}</b> : "absent (none applied)"}
              </div>
              <div className="faint small">{weightBlock?.weight_scope}</div>
              <div className="row" style={{ gap: 4, flexWrap: "wrap", marginTop: 4 }}>
                {(weightBlock?.row_values || []).map((row: AnyObj) => (
                  <span key={row.index} className="pill mono small" title={`W[out ${weightBlock?.selected_output_row}, in ${row.index}]`}>{row.index}:{fmtCell(row.value, 5)}</span>
                ))}
              </div>
            </div>
          </div>
          <div className="label" style={{ marginTop: 8 }}>
            sorted signed contributions · rank {(termsBlock?.offset ?? 0) + 1}–{(termsBlock?.offset ?? 0) + terms.length} of {totalTerms}
          </div>
          <div className="scroll-x">
            <table className="table small" data-testid="qkv-terms-table">
              <thead>
                <tr>
                  <th>rank</th><th>kind</th><th>input i</th><th>x</th><th>stored W[out,i]</th><th>contribution</th><th>cumulative sum</th>
                </tr>
              </thead>
              <tbody>
                {terms.map((it) => (
                  <tr key={`${it.rank}`} data-testid="qkv-term-row">
                    <td className="num">{it.rank}</td>
                    <td>{it.kind}</td>
                    <td className="num">{it.input_index ?? "—"}</td>
                    <td className="num">{fmtCell(it.x, 6)}</td>
                    <td className="num">{fmtCell(it.weight, 6)}</td>
                    <td className="num" style={{ color: Number(it.contribution) < 0 ? "var(--danger, #b00)" : undefined }}>{fmtCell(it.contribution, 8)}</td>
                    <td className="num">{fmtCell(it.cumulative_sum, 8)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="faint small">
            omitted {termsBlock?.omitted_count ?? 0} terms · omitted sum {fmtCell(termsBlock?.omitted_contribution_sum, 6)} · full sum {fmtCell(termsBlock?.full_sum_float64, 8)} · {termsBlock?.lazy?.policy}
          </div>
          <div className="label" style={{ marginTop: 8 }}>layout trace · reshape / permute / stride / concatenation</div>
          <div className="col" style={{ gap: 4 }}>
            {trace.map((tr, i) => (
              <div key={`${tr.operation}-${i}`} className="small" style={{ borderLeft: "2px solid var(--border)", paddingLeft: 8 }} data-testid="qkv-trace-row">
                <b className="mono">{tr.operation}</b>{" "}
                <span className="pill">{tr.kind}</span>{" "}
                {tr.available === false ? <span className="pill warn">not active/unavailable</span> : (
                  <span className="faint mono">
                    {tr.input_shape ? `[${tr.input_shape.join("×")}] → ` : ""}[{tr.shape?.join("×")}] str [{tr.strides?.join(",")}]
                  </span>
                )}{" "}
                {tr.contiguous === false && <span className="pill">non-contiguous</span>}
                <div className="faint small">{tr.mapping || tr.note}</div>
              </div>
            ))}
          </div>
          <div className="faint small" style={{ marginTop: 6 }}>{matmul.labels?.derived}</div>
        </Card>
      )}

      {headMap && (
        <Card
          title="Shared KV groups · query head map"
          hint={`${headMap.architecture?.n_heads} query heads → ${headMap.architecture?.n_kv_heads} KV head(s) · group size ${headMap.architecture?.group_size} · ${headMap.mapping_kind}`}
        >
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="qkv-head-map">
            <span className="pill">{headMap.mapping_kind}</span>
            <span className="pill mono">query head → KV head: [{headMap.architecture?.head_mapping?.join(", ")}]</span>
            <span className="pill">selected Q{headMap.selection?.head} → KV{headMap.selection?.kv_head}</span>
            <span className="pill">token {headMap.selection?.token} · dim {headMap.selection?.dim}</span>
            <span className="pill">{headMap.positional?.enabled ? "RoPE on (pre/post)" : "positional rotation off"}</span>
          </div>
          <div className="small faint" style={{ marginTop: 4 }}>{headMap.lazy_expansion?.description}</div>
          <div className="row" style={{ gap: 8, flexWrap: "wrap", marginTop: 8 }}>
            {groups.map((g) => (
              <div key={g.kv_head} className="small" style={{ border: "1px solid var(--border)", borderRadius: 6, padding: "6px 8px", minWidth: "min(190px, 100%)" }} data-testid="qkv-group">
                <div><b>KV head {g.kv_head}</b> ← query heads [{g.query_heads?.join(", ")}]</div>
                <div className="faint">K rows [{g.k_proj_weight_rows?.join(":")}] · V rows [{g.v_proj_weight_rows?.join(":")}]</div>
                <div className="faint">cached K {fmtCell(g.cached_dim_value?.k, 5)} · V {fmtCell(g.cached_dim_value?.v, 5)}</div>
              </div>
            ))}
          </div>
          <div className="label" style={{ marginTop: 8 }}>selected head values at dim {selectedHead?.dim} (pre → post positional → actual/effective)</div>
          <div className="row" style={{ gap: 8, flexWrap: "wrap" }} data-testid="qkv-selected-head">
            {(["q", "k", "v"] as const).map((which) => {
              const x = selectedHead?.[which] || {};
              const sourceLabel = which === "q" ? "not cached" : `${x.display_source || "computed_replay"} · ${x.cache_source?.kind || "computed"}`;
              return (
                <div key={which} className="small" style={{ border: "1px solid var(--border)", borderRadius: 6, padding: "6px 8px", minWidth: "min(210px, 100%)" }}>
                  <div><b>{which.toUpperCase()}</b>{" "}
                    {which === "q" ? `head ${selectedHead?.query_head}` : `KV head ${selectedHead?.kv_head}`}{" "}
                    <span className={`pill ${(x.cache_source?.cached && x.display_source === x.cache_source?.kind) ? "ok" : ""}`}>{sourceLabel}</span>
                  </div>
                  <div className="mono small">
                    pre <b>{fmtCell(x.pre_value, 6)}</b> · post <b>{fmtCell(x.post_value, 6)}</b> · hook <b>{fmtCell(x.actual_value, 6)}</b>
                    {which !== "q" && <> · effective <b data-testid={`qkv-${which}-effective`}>{fmtCell(x.display_value, 6)}</b></>}
                  </div>
                  {which !== "q" && (
                    <div className="faint small">
                      cache value {fmtCell(x.cache_value, 6)} · matches recomputed {x.matches_recomputed == null ? "—" : x.matches_recomputed ? "yes" : "no"}
                      {x.cache_source?.stale ? " · stale" : ""}{x.cache_source?.pending ? " · pending" : ""}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
          <div className="label" style={{ marginTop: 8 }}>all query heads at token {headMap.selection?.token}, dim {headMap.selection?.dim}</div>
          <div className="scroll-x">
            <table className="table small">
              <thead>
                <tr><th>query head</th><th>KV group</th><th>Q pre</th><th>Q post</th><th>K pre</th><th>K post</th><th>V pre/post</th><th>effective K</th><th>K source</th><th>effective V</th><th>V source</th></tr>
              </thead>
              <tbody>
                {headsRows.map((r) => (
                  <tr key={r.query_head}>
                    <td className="num">{r.query_head}</td>
                    <td className="num">{r.kv_head}</td>
                    <td className="num">{fmtCell(r.q_pre, 5)}</td>
                    <td className="num">{fmtCell(r.q_post, 5)}</td>
                    <td className="num">{fmtCell(r.k_pre, 5)}</td>
                    <td className="num">{fmtCell(r.k_post, 5)}</td>
                    <td className="num">{fmtCell(r.v_pre, 5)}</td>
                    <td className="num">{fmtCell(r.effective_k, 5)}</td>
                    <td>{r.k_source}</td>
                    <td className="num">{fmtCell(r.effective_v, 5)}</td>
                    <td>{r.v_source}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="row" style={{ gap: 4, flexWrap: "wrap", marginTop: 6 }} data-testid="qkv-cache-source">
            {(cacheTable?.tokens || []).map((r: AnyObj) => (
              <span key={r.token_index} className={`pill ${r.cache_kind === "cache" ? "ok" : r.stale || r.ghost ? "warn" : ""}`} title={JSON.stringify(r)}>
                token #{r.token_index} uid {r.uid}: {r.cache_kind}{r.cache_index != null ? ` @${r.cache_index}` : ""}
              </span>
            ))}
          </div>
          <div className="faint small" style={{ marginTop: 4 }}>
            cache v{cacheTable?.cache_version} · policy {cacheTable?.policy} · pending [{cacheTable?.pending_indices?.join(", ")}] · {headMap.labels?.head_mapping}
          </div>
        </Card>
      )}

      {matmul && (
        <Card
          title="Target one product input or projected coordinate"
          hint="isolated virtual candidate · preview before apply · parent untouched"
        >
          <div className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <label className="small">
              target{" "}
              <select className="input" data-testid="qkv-edit-kind" aria-label="Edit target kind" value={editKind} onChange={(e) => setEditKind(e.target.value as any)}>
                <option value="projected">projected coordinate</option>
                <option value="product_input">product input coordinate</option>
              </select>
            </label>
            <label className="small">
              map{" "}
              <select className="input" data-testid="qkv-edit-projection" aria-label="Edit projection" value={editProjection} onChange={(e) => setEditProjection(e.target.value)}>
                {["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "logits"].map((p) => (
                  <option key={p} value={p} disabled={p === "gate_proj" && !gateSupported}>{p}{p === "gate_proj" && !gateSupported ? " (disabled: plain MLP, no gate)" : ""}</option>
                ))}
              </select>
            </label>
            {editKind === "projected" && (
              <label className="small">
                stage{" "}
                <select className="input" data-testid="qkv-edit-stage" aria-label="Edit stage" value={editStage} onChange={(e) => setEditStage(e.target.value as any)}>
                  <option value="projection">projection output</option>
                  <option value="pre_pos" disabled={!ropeSupported}>pre-positional (pre-RoPE){!ropeSupported ? " (disabled)" : ""}</option>
                  <option value="post_pos" disabled={!ropeSupported}>post-positional (post-hook){!ropeSupported ? " (disabled)" : ""}</option>
                </select>
              </label>
            )}
            <label className="small">
              mode{" "}
              <select className="input" data-testid="qkv-edit-mode" aria-label="Edit mode" value={editMode} onChange={(e) => setEditMode(e.target.value as any)}>
                <option value="delta">delta (add)</option>
                <option value="set">set</option>
                <option value="multiply">multiply</option>
              </select>
            </label>
            <label className="small">
              value{" "}
              <input className="input" style={{ width: 80 }} data-testid="qkv-edit-value" aria-label="Edit value" value={editValue} onChange={(e) => setEditValue(e.target.value)} />
            </label>
            {editKind === "product_input" && (
              <label className="small">
                input coord{" "}
                <input className="input" style={{ width: 56 }} data-testid="qkv-edit-coord" aria-label="Edit input coordinate" value={editCoord} onChange={(e) => setEditCoord(e.target.value)} />
              </label>
            )}
            <button type="button" className="btn sm primary" data-testid="qkv-preview-btn" disabled={previewLoading || staleInspect} onClick={previewEdit}>
              {previewLoading ? "Previewing…" : "Preview edit"}
            </button>
            <button type="button" className="btn sm" data-testid="qkv-apply-btn" disabled={busy || !preview?.edit || staleInspect} onClick={applyEdit}>Apply isolated</button>
            <button type="button" className="btn sm" data-testid="qkv-undo-btn" disabled={busy || !entries.length} onClick={() => void runCommand("undo")}>Undo</button>
            <button type="button" className="btn sm" data-testid="qkv-reset-btn" disabled={busy || !entries.length} onClick={() => void runCommand("reset")}>Reset</button>
          </div>
          <div className="faint small" style={{ marginTop: 4 }}>
            Selected target uses token {tokenInput || activeSel.token}, slot {slotInput}, query head {headInput}, dim {dimInput} (K/V coordinates map to their shared KV head). Applying edits changes only this isolated workspace, never the live session/control/model.
          </div>
          {!gateSupported && (
            <div className="dbg-alert dbg-alert-warn" role="status" data-testid="qkv-gate-disabled-reason" style={{ marginTop: 4 }}>
              <strong>Gate controls disabled</strong><span>{gateReason}</span>
            </div>
          )}
          {!ropeSupported && (
            <div className="dbg-alert dbg-alert-info" role="status" data-testid="qkv-rope-disabled-reason" style={{ marginTop: 4 }}>
              <strong>Pre/post positional stages disabled</strong><span>{ropeReason}</span>
            </div>
          )}
          {previewError && <div className="dbg-alert dbg-alert-error" role="alert" data-testid="qkv-preview-error"><strong>Preview rejected</strong><span>{previewError}</span></div>}
          {error && <div className="dbg-alert dbg-alert-error" role="alert"><strong>Command rejected</strong><span>{error}</span></div>}
          {notice && <div className="dbg-alert" role="status" data-testid="qkv-notice">{notice}</div>}
          {preview && (
            <div className="col" style={{ gap: 6, marginTop: 8 }} data-testid="qkv-preview-result">
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                <span className="pill accent">{preview.edit?.label || preview.edit?.kind}</span>
                <StatPill label="before">{fmtCell(preview.focus?.target_value_before, 8)}</StatPill>
                <StatPill label="after">{fmtCell(preview.focus?.target_value_after, 8)}</StatPill>
                <StatPill label="delta">{fmtCell(preview.focus?.target_delta, 8)}</StatPill>
                <span className="pill">before actual {fmtCell(preview.matmul?.before?.output?.actual, 8)} → after actual {fmtCell(preview.matmul?.after?.output?.actual, 8)}</span>
              </div>
              <div className="small">
                <b>score boundary</b>{" "}
                {sb?.available ? (
                  <span data-testid="qkv-score-boundary">
                    predicted heads [{sb.predicted_query_heads?.join(", ")}] · changed heads [{sb.changed_query_heads?.join(", ")}] ·{" "}
                    <span className={`pill ${sb.matches_prediction ? "ok" : "warn"}`}>{sb.matches_prediction ? "matches predicted group" : "differs from prediction"}</span>
                    {sb.per_head?.map((h: AnyObj) => (
                      <span key={h.head} className="pill" style={{ marginLeft: 4 }}>h{h.head} (kv {h.kv_head}) Δ {fmtCell(h.max_abs_delta, 4)} · {h.changed_count} changed</span>
                    ))}
                  </span>
                ) : (
                  <span className="faint">unavailable ({sb?.reason || "no scores capture"})</span>
                )}
              </div>
              <div className="faint small">
                target before {JSON.stringify(preview.focus?.target_before)} · target after {JSON.stringify(preview.focus?.target_after)}
              </div>
              <div className="faint small">{preview.labels?.preview}</div>
            </div>
          )}
          {entries.length > 0 && (
            <div className="small" style={{ marginTop: 6 }}>
              <b>isolated workspace edits:</b>{" "}
              {entries.map((e) => <span key={e.id} className="pill" style={{ marginRight: 4 }}>{e.label}</span>)}
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
