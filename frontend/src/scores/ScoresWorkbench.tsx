import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card } from "../components/ui";
import { controlApi } from "../control";
import { refreshStatus } from "../debug/controller";

type Mode = "v1" | "control";
type AnyObj = Record<string, any>;
type EditKind = "logit" | "temperature" | "visibility" | "causal" | "block" | "force" | "pattern";

const STAGE_IDS = [
  "dot", "scaled", "biased", "temperature", "logits",
  "blocked", "masked", "shifted_exp", "softmax", "pattern",
];

let scoresCmdSeq = 0;
function newCmd(prefix: string): string {
  scoresCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${scoresCmdSeq.toString(36)}`.slice(0, 100);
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

function CellValue({ v }: { v: any }) {
  if (v === null || v === undefined) return <span className="pill mono" style={{ borderStyle: "dashed" }}>missing (null)</span>;
  if (v === "-inf") return <span className="pill mono" style={{ background: "#333", color: "#fff" }}>−∞ masked</span>;
  if (v === "inf") return <span className="pill mono">+∞</span>;
  return <span className="mono">{fmtCell(v, 8)}</span>;
}

function StatPill({ label, children, title }: { label: string; children: React.ReactNode; title?: string }) {
  return (
    <span className="pill" title={title || label}>
      <span className="faint">{label} </span>
      <b className="num">{children}</b>
    </span>
  );
}

const MASK_BG = "repeating-linear-gradient(45deg, #2b2b2b 0, #2b2b2b 2px, #6f6f6f 2px, #6f6f6f 4px)";
const MISSING_BG = "repeating-linear-gradient(0deg, #e3e3e3 0, #e3e3e3 4px, #f7f7f7 4px, #f7f7f7 8px)";

function heatBackground(v: any, stage: string, maxAbs: number): string {
  if (v === null || v === undefined) return MISSING_BG;
  if (v === "-inf" || v === "inf") return v === "-inf" ? MASK_BG : "#555";
  const x = Number(v);
  if (!Number.isFinite(x)) return MISSING_BG;
  if (stage === "softmax" || stage === "pattern" || stage === "shifted_exp") {
    const t = Math.max(0, Math.min(1, x / Math.max(maxAbs, 1e-12)));
    return `rgba(45, 85, 200, ${Math.round((0.05 + 0.82 * t) * 100) / 100})`;
  }
  const t = Math.max(-1, Math.min(1, x / Math.max(maxAbs, 1e-12)));
  if (t >= 0) return `rgba(237, 132, 44, ${Math.round((0.05 + 0.82 * t) * 100) / 100})`;
  return `rgba(56, 132, 214, ${Math.round((0.05 + 0.82 * -t) * 100) / 100})`;
}

function normVal(v: any): number {
  if (v === "-inf") return -Infinity;
  if (v === "inf") return Infinity;
  if (v === null || v === undefined) return NaN;
  const n = Number(v);
  return Number.isFinite(n) ? n : NaN;
}

function parseSelection(data: AnyObj | null): { token: number | null; key: number | null } {
  const sel = data?.selection;
  if (!sel) return { token: null, key: null };
  return {
    token: typeof sel.token === "number" ? sel.token : null,
    key: typeof sel.key === "number" ? sel.key : null,
  };
}

export function ScoresWorkbench({ mode, compact = false }: { mode: Mode; compact?: boolean }) {
  const labState = useLab((s) => s.state);
  const labRev = useLab((s) => s.rev);
  const snap = useLab((s) => s.debug.snapshot);
  const cap = useLab((s) => s.debug.capability);
  const ownershipLost = useLab((s) => s.debug.ownershipLost);
  const pendingMap = useLab((s) => s.debug.pending);
  const pendingBusy = useMemo(
    () => Object.values(pendingMap || {}).some((p: any) => p && p.status === "inflight"),
    [pendingMap],
  );

  const initial = useMemo(() => {
    const st = useLab.getState();
    const n = st.state?.tokens?.length ?? 0;
    const sp = st.selPos;
    const token = sp != null && sp >= 0 && sp < n ? sp : Math.max(0, n - 1);
    return { token, key: 0 };
  }, []);

  const [slotInput, setSlotInput] = useState("0");
  const [headInput, setHeadInput] = useState("0");
  const [tokenInput, setTokenInput] = useState(String(initial.token));
  const tokenTouched = useRef(false);
  const [keyInput, setKeyInput] = useState(String(initial.key));
  const keyTouched = useRef(false);
  const [stageIdx, setStageIdx] = useState(0);
  const [refreshNonce, setRefreshNonce] = useState(0);

  const [inspectData, setInspectData] = useState<AnyObj | null>(null);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [workspace, setWorkspace] = useState<AnyObj | null>(null);
  const reqSeqRef = useRef(0);

  const [editKind, setEditKind] = useState<EditKind>("logit");
  const [editSlot, setEditSlot] = useState("0");
  const [editHead, setEditHead] = useState("0");
  const [editToken, setEditToken] = useState(String(initial.token));
  const [editKey, setEditKey] = useState(String(initial.key));
  const [editMode, setEditMode] = useState<"set" | "add" | "scale">("set");
  const [editValue, setEditValue] = useState("");
  const [editVisible, setEditVisible] = useState<"true" | "false">("false");
  const [editCausal, setEditCausal] = useState<"true" | "false">("true");
  const [editClear, setEditClear] = useState(false);

  const [preview, setPreview] = useState<AnyObj | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const previewSeqRef = useRef(0);
  const previewAbortRef = useRef<AbortController | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const controlReady = mode !== "control" || (!!snap && !!cap && !ownershipLost);
  const controlPausedReady =
    controlReady && !!snap && (snap.state === "ready" || snap.state === "paused") && !snap.closed;
  const steppingHeld =
    mode === "control" && !!snap && (pendingBusy || snap.state === "running" || snap.state === "pause_requested");

  const activeWorkspace = workspace ?? (mode === "control" ? snap?.scores ?? null : null) ?? inspectData?.workspace ?? null;
  const workspaceRev = Number(activeWorkspace?.revision ?? 0);
  const liveSessionRev = Number(labState?.revision ?? 0);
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
      : `${labRev}:${Number(labState?.revision ?? 0)}:${Number(labState?.cache?.slots ?? 0)}:${workspaceRev}`;

  const bind = inspectData?.bind || {};
  const inspectWorkspaceRev = Number(inspectData?.workspace_revision ?? inspectData?.workspace?.revision ?? 0);
  const staleInspect =
    !!inspectData &&
    (mode === "v1"
      ? Number(bind.session_revision ?? inspectData.session_revision) !== liveSessionRev || inspectWorkspaceRev !== workspaceRev
      : Number(inspectData.revision ?? snap?.revision ?? -1) !== Number(snap?.revision ?? -1) ||
        (inspectData.cursor != null && snap?.cursor != null && String(inspectData.cursor) !== String(snap.cursor)) ||
        inspectWorkspaceRev !== workspaceRev) ||
    steppingHeld ||
    busy;

  const buildSelection = useCallback((): { sel?: AnyObj; error?: string } => {
    const slot = strictInt(slotInput);
    if (slot == null || slot < 0) return { error: "slot must be a non-negative integer" };
    const head = strictInt(headInput);
    if (head == null || head < 0) return { error: "head must be a non-negative integer" };
    const token = strictInt(tokenInput);
    if (token == null || token < 0) return { error: "token row must be a non-negative integer" };
    const key = strictInt(keyInput);
    if (key == null || key < 0) return { error: "key column must be a non-negative integer" };
    const T = labState?.tokens?.length ?? 0;
    const sel: AnyObj = {
      slot, head, token, key,
      heat_rows: 32, heat_cols: 64,
      heat_start: Math.max(0, token - 16),
      heat_col_start: T > 64 ? Math.max(0, key - 32) : 0,
      top_k: 10,
    };
    return { sel };
  }, [slotInput, headInput, tokenInput, keyInput, labState?.tokens?.length]);

  const selection = useMemo(() => buildSelection(), [buildSelection]);
  const selKey = JSON.stringify(selection.sel || selection.error || null);

  // Clear candidate preview when selection changes.
  const lastSelKey = useRef("");
  useEffect(() => {
    if (lastSelKey.current && lastSelKey.current !== selKey) {
      setPreview(null);
      setPreviewError(null);
    }
    lastSelKey.current = selKey;
  }, [selKey]);

  // Clear a candidate preview when the bound revision/workspace moves.
  const lastWorkRev = useRef("");
  useEffect(() => {
    if (lastWorkRev.current && lastWorkRev.current !== workRev) {
      setPreview(null);
      setPreviewError(null);
    }
    lastWorkRev.current = workRev;
  }, [workRev]);

  // Sync omitted token input with authoritative default token.
  useEffect(() => {
    if (mode === "control" && !tokenTouched.current && inspectData?.selection?.token != null && tokenInput === String(initial.token)) {
      const t = String(inspectData.selection.token);
      if (t !== tokenInput) setTokenInput(t);
    }
  }, [mode, inspectData?.selection?.token, tokenInput, initial.token]);

  // Authoritative inspect with abort, fresh-binding guard, and polling held while stepping.
  useEffect(() => {
    if (mode === "control" && !snap) {
      setInspectData(null);
      setInspectError("No live control yet: start a control in Debug to inspect attention scores, masks and softmax.");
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
      // Explicitly hold all polling while a step/run command is in flight or the pass is running.
      setLoading(false);
      return;
    }
    if (mode === "control" && !controlPausedReady) {
      setInspectData(null);
      setInspectError(
        snap?.closed
          ? "Control is closed; start a new control to inspect attention scores."
          : `Control is ${snap?.state}; pause to inspect attention scores, masks and softmax.`,
      );
      setLoading(false);
      return;
    }
    if (selection.error || !selection.sel) {
      setInspectData(null);
      setInspectError(selection.error || "invalid selection");
      setLoading(false);
      return;
    }
    if (busy) {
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
          body = await api.post<AnyObj>("/scores/inspect", selection.sel, { signal: ctrl.signal });
        } else {
          body = await controlApi.scoresPreview({
            control_id: snap!.control_id,
            owner_capability: cap!,
            command_id: newCmd("scores-inspect"),
            expected_revision: snap!.revision,
            cursor: snap!.cursor,
            op: "inspect",
            params: selection.sel,
          }, { signal: ctrl.signal });
        }
        if (cancelled || ctrl.signal.aborted || seq !== reqSeqRef.current) return;
        if (mode === "control") {
          if (body.control_id && body.control_id !== snap!.control_id) return;
          if (body.revision != null && Number(body.revision) !== Number(snap!.revision)) return;
          if (body.cursor != null && String(body.cursor) !== String(snap!.cursor)) return;
        } else {
          const curRev = Number(useLab.getState().state?.revision ?? NaN);
          if (body.session_revision != null && Number.isFinite(curRev) && Number(body.session_revision) !== curRev) return;
        }
        setInspectData(body);
        if (body.workspace) setWorkspace(body.workspace);
      } catch (e: any) {
        if (cancelled || ctrl.signal.aborted || isAbortError(e) || seq !== reqSeqRef.current) return;
        if (mode === "control" && isTransientControlRace(e)) return;
        setInspectError(errText(e));
      } finally {
        if (!cancelled && seq === reqSeqRef.current) setLoading(false);
      }
    }, mode === "v1" ? 120 : 70);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      ctrl?.abort();
    };
  }, [
    mode, workRev, selKey, selection.error, controlReady, controlPausedReady, steppingHeld, busy,
    cap, snap?.control_id, snap?.revision, snap?.cursor, snap?.state, refreshNonce,
  ]);

  const data = preview ?? inspectData;
  const selInfo = data?.selection || {};
  const rowInfo = data?.row || null;
  const cellInfo = data?.cell || null;
  const heat = inspectData?.heatmap || preview?.heatmap || null;
  const entries: AnyObj[] = activeWorkspace?.entries || [];
  const warnings: string[] = data?.warnings || [];
  const stages: AnyObj[] = data?.stages || [];
  const safeStageIdx = Math.max(0, Math.min(stageIdx, Math.max(0, stages.length - 1)));
  const currentStage: AnyObj | null = stages[safeStageIdx] || null;
  const stageId: string = currentStage?.id || STAGE_IDS[safeStageIdx] || "dot";
  const heatStage = heat?.stages?.[stageId] || null;
  const heatRows: number[] = heat?.row_indices || [];
  const heatCols: number[] = heat?.col_indices || [];

  const selectCell = useCallback((row: number, col: number) => {
    setTokenInput(String(row));
    setKeyInput(String(col));
    setEditToken(String(row));
    setEditKey(String(col));
    tokenTouched.current = true;
    keyTouched.current = true;
  }, []);

  const previewEdit = useCallback(async (override?: { edit?: AnyObj }) => {
    if (mode === "control" && !controlPausedReady) {
      setPreviewError("Pause the control before previewing score edits.");
      return;
    }
    if (mode === "control" && steppingHeld) {
      setPreviewError("Stepping in progress: polling and previews are held until the pass settles.");
      return;
    }
    if (busy) return;
    if (selection.error || !selection.sel) {
      setPreviewError(selection.error || "invalid selection");
      return;
    }
    let edit: AnyObj;
    if (override?.edit) {
      edit = override.edit;
    } else {
      const slot = strictInt(editSlot);
      const head = strictInt(editHead);
      const rowTok = strictInt(editToken);
      const keyTok = strictInt(editKey);
      const clear = editClear;
      if (editKind !== "causal" && editKind !== "visibility") {
        if (slot == null || slot < 0) { setPreviewError("edit slot must be a non-negative integer"); return; }
        if (head == null || head < 0) { setPreviewError("edit head must be a non-negative integer"); return; }
      }
      if (editKind === "visibility") {
        if (clear) {
          // Still need a target token for clearing a visibility override.
          if (keyTok == null || keyTok < 0) { setPreviewError("visibility token must be a non-negative integer"); return; }
        } else if (keyTok == null || keyTok < 0) {
          setPreviewError("visibility token must be a non-negative integer");
          return;
        }
      } else if (editKind === "causal") {
        // no target needed
      } else if (editKind === "temperature") {
        if (rowTok == null || rowTok < 0) { setPreviewError("temperature row token must be a non-negative integer"); return; }
      } else {
        if (rowTok == null || rowTok < 0) { setPreviewError("edit row token must be a non-negative integer"); return; }
        if (keyTok == null || keyTok < 0) { setPreviewError("edit key must be a non-negative integer"); return; }
      }
      if (editKind === "visibility") {
        edit = { kind: "visibility", token: keyTok, visible: editVisible === "true", clear };
      } else if (editKind === "causal") {
        edit = clear ? { kind: "causal", clear: true } : { kind: "causal", value: editCausal === "true" };
      } else if (editKind === "temperature") {
        if (clear) {
          edit = { kind: "temperature", slot, head, token: rowTok, clear: true };
        } else {
          const val = strictNum(editValue);
          if (val == null || val <= 0) { setPreviewError("temperature must be a finite number > 0"); return; }
          edit = { kind: "temperature", slot, head, token: rowTok, value: val };
        }
      } else if (editKind === "logit") {
        if (clear) {
          edit = { kind: "logit", slot, head, token: rowTok, key: keyTok, clear: true };
        } else {
          const val = strictNum(editValue);
          if (val == null) { setPreviewError("logit value must be a finite number"); return; }
          edit = { kind: "logit", slot, head, token: rowTok, key: keyTok, mode: editMode, value: val };
        }
      } else if (editKind === "block" || editKind === "force") {
        if (clear) {
          edit = { kind: editKind, slot, head, token: rowTok, key: keyTok, clear: true };
        } else {
          edit = { kind: editKind, slot, head, token: rowTok, key: keyTok };
        }
      } else {
        if (clear) {
          edit = { kind: "pattern", slot, head, token: rowTok, key: keyTok, clear: true };
        } else {
          const val = strictNum(editValue);
          if (val == null) { setPreviewError("post-hook pattern value must be a finite number"); return; }
          edit = { kind: "pattern", slot, head, token: rowTok, key: keyTok, mode: editMode, value: val };
        }
      }
    }
    setPreviewLoading(true);
    setPreviewError(null);
    setError(null);
    previewAbortRef.current?.abort();
    const ctrl = new AbortController();
    previewAbortRef.current = ctrl;
    const seq = ++previewSeqRef.current;
    try {
      let body: AnyObj;
      const insp: AnyObj = { ...selection.sel };
      if (mode === "v1") {
        body = await api.post<AnyObj>("/scores/workspace/preview", {
          op: "preview_edit",
          params: { edit, inspect: insp },
          workspace_id: activeWorkspace?.workspace_id,
          expected_revision: workspaceRev,
          expected_session_revision: sessionRev,
        }, { signal: ctrl.signal });
      } else {
        body = await controlApi.scoresPreview({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd("scores-preview"),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op: "preview_edit",
          params: { edit, inspect: insp },
        }, { signal: ctrl.signal });
      }
      if (seq !== previewSeqRef.current) return;
      if (mode === "control") {
        if (body.control_id && body.control_id !== snap!.control_id) return;
        if (body.revision != null && Number(body.revision) !== Number(snap!.revision)) return;
        if (body.cursor != null && String(body.cursor) !== String(snap!.cursor)) return;
      } else {
        const curRev = Number(useLab.getState().state?.revision ?? NaN);
        if (body.session_revision != null && Number.isFinite(curRev) && Number(body.session_revision) !== curRev) return;
      }
      setPreview(body);
      setPreviewError(null);
      if (body.workspace) setWorkspace(body.workspace);
    } catch (e: any) {
      if (isAbortError(e) || seq !== previewSeqRef.current) return;
      setPreviewError(errText(e));
    } finally {
      if (seq === previewSeqRef.current) setPreviewLoading(false);
    }
  }, [
    mode, controlPausedReady, steppingHeld, busy, selection, editKind, editSlot, editHead, editToken, editKey,
    editClear, editMode, editValue, editVisible, editCausal, activeWorkspace?.workspace_id,
    workspaceRev, sessionRev, snap?.control_id, snap?.revision, snap?.cursor, cap,
  ]);

  const runCommand = async (op: "edit" | "undo" | "reset") => {
    if (busy) return;
    if (mode === "control" && !controlPausedReady) {
      setError("Pause the control before running score workspace commands.");
      return;
    }
    if (mode === "control" && steppingHeld) {
      setError("Stepping in progress: workspace commands are held until the pass settles.");
      return;
    }
    let params: AnyObj = {};
    if (op === "edit") {
      if (!preview?.edit) {
        setError("Preview an edit before applying it to the isolated workspace.");
        return;
      }
      const insp: AnyObj = { ...(selection.sel || preview.selection || {}) };
      delete insp.heat_rows;
      delete insp.heat_start;
      delete insp.heat_cols;
      delete insp.heat_col_start;
      params = { edit: preview.edit, inspect: insp };
    }
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      if (mode === "v1") {
        const body = await api.post<AnyObj>("/scores/workspace/command", {
          command_id: newCmd(`scores-${op}`),
          op,
          params,
          workspace_id: activeWorkspace?.workspace_id,
          expected_revision: workspaceRev,
          expected_session_revision: sessionRev,
        });
        if (body.state) useLab.getState().setState(body.state);
        if (body.workspace) setWorkspace(body.workspace);
        setPreview(null);
        setPreviewError(null);
        setNotice(`${op} committed to isolated v1 scores workspace · rev ${body.workspace_revision ?? body.workspace?.revision ?? "?"} · live session/cache untouched`);
      } else {
        const body = await controlApi.scoresApply({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd(`scores-${op}`),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op,
          params,
        });
        setPreview(null);
        setPreviewError(null);
        await refreshStatus({ quiet: true, reason: "scores workspace apply" });
        setWorkspace(body.scores_result?.workspace ?? body.scores ?? null);
        setNotice(`${op} committed to isolated scores workspace · rev ${body.scores_result?.workspace_revision ?? body.scores_result?.workspace?.revision ?? body.scores?.revision ?? "?"} · parent control/session/cache untouched`);
      }
      setRefreshNonce((n) => n + 1);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  };

  // ------------------------------------------------------------- rendering
  if (mode === "control" && !snap) {
    return (
      <Card title="Attention scores · masks · softmax · v2 workbench" info="attention">
        <p className="faint">
          Start a manual control in Debug to dissect dot terms, scale, temperature, masks, row max, shifted exponentials,
          denominator, softmax and post-hook mass, and edit allowed logits / temperature / visibility / force-block rules
          in an isolated workspace.
        </p>
      </Card>
    );
  }

  const stageTitle = currentStage?.label || stageId;
  const stageFormula = currentStage?.formula || "";
  const stageDescription = currentStage?.description || "";
  const stageValues: any[] = currentStage?.values || [];
  const stageMasked: boolean[] = currentStage?.masked || [];
  const stageMissing: boolean[] = currentStage?.missing || [];
  const rowCells: AnyObj[] = rowInfo?.cells || [];
  const tokenCount = rowCells.length || stageValues.length || (heat?.cols ?? 0);

  // Heat window max magnitude for colouring (visual scaling only).
  let heatMaxAbs = 1e-12;
  if (Array.isArray(heatStage)) {
    for (const row of heatStage) {
      if (!Array.isArray(row)) continue;
      for (const v of row) {
        const n = normVal(v);
        if (Number.isFinite(n)) heatMaxAbs = Math.max(heatMaxAbs, Math.abs(n));
      }
    }
  }

  // Ranked bars for the selected row at the current stage (visual ordering/scaling only; values from backend stages).
  const ranked: { key: number; value: any; num: number; masked: boolean; missing: boolean }[] = [];
  for (let j = 0; j < stageValues.length; j++) {
    const v = stageValues[j];
    const rc = rowCells[j];
    ranked.push({
      key: j,
      value: v,
      num: normVal(v),
      masked: !!(stageMasked[j] ?? rc?.masked),
      missing: !!stageMissing[j],
    });
  }
  ranked.sort((a, b) => {
    const an = Number.isFinite(a.num) ? a.num : -Infinity;
    const bn = Number.isFinite(b.num) ? b.num : -Infinity;
    if (bn !== an) return bn - an;
    return a.key - b.key;
  });
  const selectedKeyNum = strictInt(keyInput);
  let rankedShown = ranked.slice(0, 14);
  if (selectedKeyNum != null && !rankedShown.some((r) => r.key === selectedKeyNum)) {
    const extra = ranked.find((r) => r.key === selectedKeyNum);
    if (extra) rankedShown = [extra, ...rankedShown];
  }
  const rankedMax = rankedShown.reduce((m, r) => (Number.isFinite(r.num) ? Math.max(m, Math.abs(r.num)) : m), 1e-12);

  const zeroRow = data?.zero_row_policy || null;
  const validation = data?.validation || null;
  const maskReasonCell = cellInfo?.mask?.reasons || [];
  const dotTerms = cellInfo?.dot_terms || null;
  const cellVals = cellInfo?.values || {};
  const modelPolicy = data?.model_policy || null;
  const patternOps = data?.interventions?.pattern_operations || [];
  const heatMasked = heat?.masked || null;
  const heatCodes = heat?.mask_codes || null;

  return (
    <div className="col" style={{ gap: 14 }} data-testid="scores-workbench" data-scores-mode={mode}>
      <Card
        title={compact ? "Attention scores · masks · softmax" : "Attention scores · masks · softmax · interactive workbench"}
        info="attention"
        hint={inspectData ? `bind rev ${bind.session_revision ?? "?"} · cache v${bind.cache_version ?? "?"} · ws rev ${workspaceRev}` : mode === "control" ? "control-bound isolated" : "v1 isolated"}
        actions={
          <span className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            <label className="small">
              slot{" "}
              <input className="input" style={{ width: 44 }} data-testid="scores-slot-input" aria-label="Layer slot" value={slotInput}
                onChange={(e) => { setSlotInput(e.target.value); setEditSlot(e.target.value); }} />
            </label>
            <label className="small">
              head{" "}
              <input className="input" style={{ width: 44 }} data-testid="scores-head-input" aria-label="Query head" value={headInput}
                onChange={(e) => { setHeadInput(e.target.value); setEditHead(e.target.value); }} />
            </label>
            <label className="small">
              query row{" "}
              <input className="input" style={{ width: 52 }} data-testid="scores-token-input" aria-label="Query token row" value={tokenInput}
                onChange={(e) => { tokenTouched.current = true; setTokenInput(e.target.value); setEditToken(e.target.value); }} />
            </label>
            <label className="small">
              key col{" "}
              <input className="input" style={{ width: 52 }} data-testid="scores-key-input" aria-label="Key token column" value={keyInput}
                onChange={(e) => { keyTouched.current = true; setKeyInput(e.target.value); setEditKey(e.target.value); }} />
            </label>
            <button type="button" className="btn sm" data-testid="scores-refresh-btn" onClick={() => setRefreshNonce((n) => n + 1)}>Refresh</button>
          </span>
        }
      >
        {inspectError && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="scores-inspect-error">
            <strong>Inspect rejected</strong>
            <span>{inspectError}</span>
          </div>
        )}
        {steppingHeld && (
          <div className="dbg-alert dbg-alert-info" role="status" data-testid="scores-stepping-held">
            <strong>Stepping</strong>
            <span>Polling is held while the control steps/runs; values stay bound to the settled revision and no stale inspect is sent.</span>
          </div>
        )}
        {staleInspect && inspectData && (
          <div className="dbg-alert dbg-alert-warn" role="status" data-testid="scores-stale">
            Displayed values belong to an earlier revision/cursor or workspace revision; a bound refresh is pending.
          </div>
        )}
        {loading && !inspectData && <span className="faint">Capturing authoritative attention scores, masks and softmax…</span>}
        {inspectData && (
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="scores-bind-row">
            <StatPill label="session rev">{bind.session_revision ?? "—"}</StatPill>
            <StatPill label="compute rev">{bind.compute_revision ?? "—"}</StatPill>
            <StatPill label="model v">{bind.model_version ?? "—"}</StatPill>
            <StatPill label="cache v">{bind.cache_version ?? "—"}</StatPill>
            <span className="pill mono" title={bind.sequence}>{String(bind.sequence || "").slice(0, 18)}</span>
            <span className="pill">{modelPolicy?.head_mapping?.kind || "head map —"}</span>
            {validation && (
              <span className={`pill ${validation.matches ? "ok" : "danger"}`} data-testid="scores-validation-pill">
                Python stages {validation.matches ? "match capture" : "MISMATCH"}
              </span>
            )}
            {activeWorkspace?.active && <span className="pill accent">isolated edits {entries.length}</span>}
            {mode === "control" && <span className="pill accent">control rev {snap?.revision} · {snap?.cursor}</span>}
            {staleInspect && <span className="pill warn">stale · refreshing</span>}
            {preview && <span className="pill warn" data-testid="scores-preview-candidate">candidate preview (not committed)</span>}
          </div>
        )}
        {inspectError && !inspectData && <div className="faint small">No values bound.</div>}
      </Card>

      {data && rowInfo && cellInfo && (
        <>
          <Card
            title="Step through score → mask → softmax"
            info="attention"
            hint={`${selInfo.layer != null ? `L${selInfo.layer}` : "layer ?"} · slot ${selInfo.slot} · head ${selInfo.head} → kv ${selInfo.kv_head} · query #${selInfo.token} → key #${selInfo.key}`}
            actions={
              <span className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                <button type="button" className="btn sm" data-testid="scores-stage-prev" disabled={safeStageIdx <= 0} onClick={() => setStageIdx((i) => Math.max(0, i - 1))}>← Prev</button>
                <span className="pill" data-testid="scores-stage-counter">{safeStageIdx + 1} / {stages.length || STAGE_IDS.length}</span>
                <button type="button" className="btn sm" data-testid="scores-stage-next" disabled={safeStageIdx >= stages.length - 1} onClick={() => setStageIdx((i) => Math.min(stages.length - 1, i + 1))}>Next →</button>
              </span>
            }
          >
            <div className="row" style={{ gap: 5, flexWrap: "wrap", marginBottom: 8 }}>
              {stages.map((st: AnyObj, i: number) => (
                <button
                  key={st.id}
                  type="button"
                  className={`btn sm ${i === safeStageIdx ? "primary" : "ghost"}`}
                  data-testid={`scores-stage-${st.id}`}
                  title={st.formula}
                  onClick={() => setStageIdx(i)}
                >
                  {st.label || st.id}
                </button>
              ))}
            </div>
            <div className="col" style={{ gap: 4 }} data-testid="scores-stage-info">
              <b data-testid="scores-stage-title">{stageTitle}</b>
              <span className="small mono">{stageFormula}</span>
              <span className="small faint">{stageDescription}</span>
            </div>
            <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 8 }}>
              <StatPill label="row max">{fmtCell(rowInfo.row_max, 8)}</StatPill>
              <StatPill label="row max key">{rowInfo.row_max_key ?? "—"}</StatPill>
              <StatPill label="denominator">{fmtCell(rowInfo.denominator, 8)}</StatPill>
              <StatPill label="softmax total">{fmtCell(rowInfo.softmax_total, 8)}</StatPill>
              <StatPill label="post-hook mass total" >{fmtCell(rowInfo.post_hook_total_mass, 8)}</StatPill>
              <span className={`pill ${rowInfo.zero_row ? "warn" : "ok"}`} data-testid="scores-zero-row-pill">
                {rowInfo.zero_row ? "zero row (no allowed keys)" : "finite row"}
              </span>
              <span className={`pill ${rowInfo.mass_is_normalized ? "ok" : "warn"}`} data-testid="scores-mass-normalized-pill">
                post-hook mass {rowInfo.mass_is_normalized ? "normalized (Σ=1)" : "NOT normalized (explicit intervention)"}
              </span>
              <StatPill label="entropy (post-hook bits)">{fmtCell(rowInfo.entropy?.bits, 6)}</StatPill>
              <StatPill label="entropy (pre-hook bits)">{fmtCell(rowInfo.entropy?.pre_hook_bits, 6)}</StatPill>
              <span className="pill" data-testid="scores-prob-total">
                probability totals · pre-hook {fmtCell(rowInfo.softmax_total, 6)} · post-hook {fmtCell(rowInfo.post_hook_total_mass, 6)}
              </span>
            </div>
            <div className="grid2" style={{ gap: 14, marginTop: 10 }}>
              <div className="col" style={{ gap: 6 }}>
                <div className="label-row">
                  <span className="label">Stage heatmap · {stageTitle}</span>
                  <span className="faint small">rows = query tokens · cols = keys · selected head {selInfo.head}</span>
                </div>
                {heat && Array.isArray(heatStage) ? (
                  <>
                    <div className="scroll-x" style={{ overflow: "auto", maxHeight: 420 }}>
                      <div style={{ display: "inline-grid", gridTemplateColumns: `46px repeat(${heatCols.length}, 16px)`, gap: 1, alignItems: "center" }} data-testid="scores-heatmap">
                        <div />
                        {heatCols.map((c) => (
                          <button
                            key={`c${c}`}
                            type="button"
                            title={`key #${c} ${rowCells[c]?.token_text ?? ""} · click to select column`}
                            onClick={() => { setKeyInput(String(c)); setEditKey(String(c)); keyTouched.current = true; }}
                            style={{ border: "none", background: "transparent", color: c === selInfo.key ? "var(--accent)" : "var(--text-3)", fontSize: 8, padding: 0, cursor: "pointer", fontWeight: c === selInfo.key ? 700 : 400 }}
                          >
                            {c}
                          </button>
                        ))}
                        {heatRows.map((r, ri) => (
                          <React.Fragment key={`r${r}`}>
                            <button
                              type="button"
                              title={`query #${r} ${rowCells[r]?.token_text ?? ""} · click to select row`}
                              onClick={() => { setTokenInput(String(r)); setEditToken(String(r)); tokenTouched.current = true; }}
                              style={{ border: "none", background: "transparent", color: r === selInfo.token ? "var(--accent)" : "var(--text-3)", fontSize: 8.5, padding: 0, cursor: "pointer", textAlign: "right", fontWeight: r === selInfo.token ? 700 : 400 }}
                            >
                              {r}
                            </button>
                            {heatCols.map((c, ci) => {
                              const v = heatStage[ri]?.[ci];
                              const isSel = r === selInfo.token && c === selInfo.key;
                              const maskedCell = !!heatMasked?.[ri]?.[ci];
                              const code = heatCodes?.[ri]?.[ci] || "ok";
                              const missing = v === null || v === undefined;
                              const bg = heatBackground(v, stageId, heatMaxAbs);
                              return (
                                <button
                                  key={`c${c}`}
                                  type="button"
                                  title={`query #${r} → key #${c} (${stageId})\nvalue ${v === null || v === undefined ? "missing (null)" : v === "-inf" ? "−inf masked" : fmtCell(v, 6)}\nmask: ${code}${maskedCell ? " · −inf" : ""}\nclick to select row/col`}
                                  onClick={() => selectCell(r, c)}
                                  data-testid={isSel ? "scores-heatmap-selected-cell" : `scores-heat-cell-${r}-${c}`}
                                  style={{
                                    width: 16, height: 14, padding: 0,
                                    border: isSel ? "2px solid var(--text)" : maskedCell ? "1px solid #222" : "1px solid rgba(0,0,0,0.08)",
                                    borderRadius: 2, background: bg, cursor: "pointer",
                                    boxShadow: isSel ? "0 0 0 1px var(--accent)" : undefined,
                                    color: maskedCell ? "#fff" : missing ? "#666" : "transparent",
                                    fontSize: 8, lineHeight: "12px",
                                  }}
                                >
                                  {maskedCell ? "∞" : missing ? "?" : ""}
                                </button>
                              );
                            })}
                          </React.Fragment>
                        ))}
                      </div>
                    </div>
                    <div className="faint small">
                      window rows {heat.row_start}..{Number(heat.row_start) + Number(heat.row_count) - 1} · cols {heat.col_start}..{Number(heat.col_start) + Number(heat.col_count) - 1} ({heat.rows}×{heat.cols} total).
                      Click a cell or header to select that row/column. {heat.labels?.grid}
                    </div>
                    <div className="row" style={{ gap: 6, flexWrap: "wrap", fontSize: 11 }}>
                      <span className="pill"><span style={{ display: "inline-block", width: 12, height: 10, background: "rgba(237,132,44,0.8)", marginRight: 4 }} /> positive / high</span>
                      <span className="pill"><span style={{ display: "inline-block", width: 12, height: 10, background: "rgba(56,132,214,0.8)", marginRight: 4 }} /> negative / low</span>
                      <span className="pill"><span style={{ display: "inline-block", width: 12, height: 10, background: MASK_BG, marginRight: 4 }} /> masked −inf (explicit)</span>
                      <span className="pill"><span style={{ display: "inline-block", width: 12, height: 10, background: MISSING_BG, border: "1px dashed #888", marginRight: 4 }} /> missing data (null · ?)</span>
                    </div>
                  </>
                ) : (
                  <span className="faint">Heatmap unavailable.</span>
                )}
              </div>

              <div className="col" style={{ gap: 6 }}>
                <div className="label-row">
                  <span className="label">Ranked bars · selected row at this stage</span>
                  <span className="faint small">values from Python stage · bar length visual</span>
                </div>
                <div className="col" style={{ gap: 4 }} data-testid="scores-ranked">
                  {rankedShown.map((r) => {
                    const rc = rowCells[r.key] || {};
                    const isSel = r.key === selInfo.key;
                    const widthPct = Number.isFinite(r.num) ? Math.max(1, Math.round((Math.abs(r.num) / rankedMax) * 100)) : 0;
                    const isMasked = r.value === "-inf" || r.masked || rc.masked;
                    const isMissing = r.missing || r.value === null || r.value === undefined;
                    return (
                      <button
                        key={r.key}
                        type="button"
                        className="btn sm"
                        data-testid={`scores-ranked-key-${r.key}`}
                        onClick={() => { setKeyInput(String(r.key)); setEditKey(String(r.key)); keyTouched.current = true; }}
                        title={`key #${r.key} · ${rc.token_text ?? ""} · rank #${rc.rank ?? "—"} · post-hook mass ${fmtCell(rc.post_hook_mass, 6)} · softmax ${fmtCell(rc.softmax, 6)}`}
                        style={{
                          display: "grid", gridTemplateColumns: "54px 1fr 104px", gap: 6, alignItems: "center",
                          textAlign: "left", padding: "4px 6px",
                          borderColor: isSel ? "var(--accent)" : undefined,
                          background: isSel ? "var(--accent-soft)" : undefined,
                        }}
                      >
                        <span className="small num">#{r.key} {String(rc.token_text ?? "").slice(0, 8)}</span>
                        <span style={{ display: "block", height: 10, background: "var(--surface-2)", borderRadius: 2, overflow: "hidden" }}>
                          <span style={{ display: "block", height: "100%", width: `${widthPct}%`, background: isMasked ? "#555" : isMissing ? "#aaa" : "var(--accent)", opacity: isMasked || isMissing ? 0.55 : 0.85 }} />
                        </span>
                        <span className="small mono" style={{ textAlign: "right" }}>
                          {isMissing ? "missing" : isMasked && r.value === "-inf" ? "−inf masked" : fmtCell(r.value, 5)}
                        </span>
                      </button>
                    );
                  })}
                  {rankedShown.length === 0 && <span className="faint">No keys captured for this row.</span>}
                </div>
                {rowInfo.competing_keys?.length > 0 && (
                  <div className="small faint" data-testid="scores-competing">
                    <b>Competing keys (post-hook mass):</b>{" "}
                    {(rowInfo.competing_keys as AnyObj[]).slice(0, 6).map((c: AnyObj) => (
                      <span key={c.key} className="pill" style={{ marginRight: 3 }}>
                        rank {c.rank} · k#{c.key} {String(c.token_text ?? "").slice(0, 8)} · mass {fmtCell(c.post_hook_mass, 4)} · softmax {fmtCell(c.softmax, 4)} · share {fmtCell(c.share_of_total, 3)}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </Card>

          <div className="grid2" style={{ gap: 14 }}>
            <Card
              title="Selected cell · dot terms, masks & exact reasons"
              info="attention"
              hint={`query #${selInfo.token} → key #${selInfo.key} · head ${selInfo.head} (kv ${selInfo.kv_head}) · ${cellInfo.mask?.allowed ? "allowed" : "masked"}`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="scores-cell-values">
                <span className="pill"><span className="faint">dot </span><b className="num">{fmtCell(cellVals.dot, 8)}</b></span>
                <span className="pill"><span className="faint">scaled </span><b className="num">{fmtCell(cellVals.scaled, 8)}</b></span>
                <span className="pill"><span className="faint">bias </span><b className="num">0 (absent)</b></span>
                <span className="pill"><span className="faint">temp ÷ </span><b className="num">{fmtCell(cellVals.effective_temperature, 6)}</b></span>
                <span className="pill"><span className="faint">logit </span><b className="num">{fmtCell(cellVals.logit, 8)}</b></span>
                <span className="pill"><span className="faint">shifted exp </span><b className="num">{fmtCell(cellVals.shifted_exp, 8)}</b></span>
                <span className="pill"><span className="faint">denominator </span><b className="num">{fmtCell(cellVals.denominator, 8)}</b></span>
                <span className="pill" data-testid="scores-cell-softmax"><span className="faint">softmax </span><b className="num">{fmtCell(cellVals.softmax, 8)}</b></span>
                <span className="pill" data-testid="scores-cell-masked"><span className="faint">masked score </span><b className="num"><CellValue v={cellVals.masked_value} /></b></span>
                <span className="pill" data-testid="scores-cell-mass"><span className="faint">post-hook mass </span><b className="num">{fmtCell(cellVals.post_hook_mass, 8)}</b></span>
                <span className={`pill ${cellInfo.mask?.allowed ? "ok" : "warn"}`} data-testid="scores-cell-allowed">
                  {cellInfo.mask?.allowed ? "allowed" : "masked"}
                </span>
                {cellInfo.mask?.self_exception && <span className="pill ok" data-testid="scores-self-exception">self exception</span>}
                {cellInfo.missing && <span className="pill warn">missing data</span>}
              </div>
              <div className="col" style={{ gap: 5, marginTop: 8 }} data-testid="scores-mask-reasons">
                <b className="small">Exact mask reasons for this cell</b>
                {maskReasonCell.length === 0 ? (
                  <span className="small faint">No blocking mask reasons: this key is visible and allowed at the selected row (model mask allow + no block rule).</span>
                ) : (
                  maskReasonCell.map((r: AnyObj, i: number) => (
                    <span key={i} className={`pill ${r.blocking ? "warn" : "ok"}`} data-testid={r.blocking ? "scores-mask-reason" : "scores-mask-note"}>
                      <b>{r.code}</b> · {r.stage} · {r.blocking ? "blocking" : "allows"} · {r.source} — {r.label}
                    </span>
                  ))
                )}
                <div className="small faint">
                  Model mask captured allow: {String(cellInfo.mask?.captured_neg_mask === false)} · blocked at scores hook: {String(cellInfo.mask?.blocked_at_scores_hook)} · model allow: {String(cellInfo.mask?.model_allow)}.
                  Masked cells are explicit −inf; missing data would be null/{`<missing>`} and is never shown as −inf.
                </div>
              </div>
              {dotTerms && (
                <div className="col" style={{ gap: 5, marginTop: 8 }} data-testid="scores-dot-terms">
                  <b className="small">Dot terms (selected query · key over d_head = {dotTerms.dims?.length ?? 0})</b>
                  <div className="small mono">
                    Σ q[d]·k[d] = {fmtCell(dotTerms.sum, 10)} · scale = attn_scale {fmtCell(dotTerms.attn_scale, 5)} / √d_head {fmtCell(dotTerms.sqrt_d_head, 5)} = {fmtCell(dotTerms.scale, 8)} · scaled = {fmtCell(dotTerms.scaled, 10)} · matches captured dot {String(dotTerms.sum_matches_captured_dot)}
                  </div>
                  <div className="faint small">{dotTerms.formula}</div>
                  <details className="explain">
                    <summary>per-dimension q, k and signed products ({dotTerms.dims?.length ?? 0} terms)</summary>
                    <div className="scroll-x" style={{ maxHeight: 190, overflow: "auto" }}>
                      <table className="table small" data-testid="scores-dot-terms-table">
                        <thead><tr><th>d</th><th>q[d]</th><th>k[d]</th><th>q·k</th></tr></thead>
                        <tbody>
                          {(dotTerms.dims || []).map((d: number) => (
                            <tr key={d}>
                              <td className="num">{d}</td>
                              <td className="num">{fmtCell(dotTerms.q?.[d], 7)}</td>
                              <td className="num">{fmtCell(dotTerms.k?.[d], 7)}</td>
                              <td className="num">{fmtCell(dotTerms.products?.[d], 7)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </details>
                </div>
              )}
            </Card>

            <Card
              title="Edit scores, temperature, visibility & force/block rules"
              info="attention"
              hint={`stage-correct isolated workspace · rev ${workspaceRev} · ${entries.length} virtual edit(s)`}
            >
              <div className="row" style={{ gap: 7, flexWrap: "wrap", alignItems: "flex-end" }} data-testid="scores-edit-controls">
                <label className="small">
                  edit{" "}
                  <select className="input" data-testid="scores-edit-kind" aria-label="Score edit kind" value={editKind} onChange={(e) => setEditKind(e.target.value as EditKind)}>
                    <option value="logit">logit (allowed cells, before masks)</option>
                    <option value="temperature">temperature (before masks)</option>
                    <option value="visibility">visibility (model key_visible mask)</option>
                    <option value="causal">causal mask (model mask policy)</option>
                    <option value="block">block rule (scores hook → −inf)</option>
                    <option value="force">force pattern (pattern hook one-hot)</option>
                    <option value="pattern">post-hook pattern mass (explicit non-normalized)</option>
                  </select>
                </label>
                {(editKind === "logit" || editKind === "temperature" || editKind === "block" || editKind === "force" || editKind === "pattern") && (
                  <>
                    <label className="small">
                      slot{" "}
                      <input className="input" style={{ width: 40 }} data-testid="scores-edit-slot" aria-label="Edit slot" value={editSlot} onChange={(e) => setEditSlot(e.target.value)} />
                    </label>
                    <label className="small">
                      head{" "}
                      <input className="input" style={{ width: 40 }} data-testid="scores-edit-head" aria-label="Edit head" value={editHead} onChange={(e) => setEditHead(e.target.value)} />
                    </label>
                  </>
                )}
                {editKind !== "causal" && (
                  <label className="small">
                    {editKind === "visibility" ? "key token" : "row token"}{" "}
                    <input
                      className="input"
                      style={{ width: 48 }}
                      data-testid="scores-edit-token"
                      aria-label={editKind === "visibility" ? "Visibility key token" : "Edit row token"}
                      value={editKind === "visibility" ? editKey : editToken}
                      onChange={(e) => { if (editKind === "visibility") setEditKey(e.target.value); else setEditToken(e.target.value); }}
                    />
                  </label>
                )}
                {(editKind === "logit" || editKind === "block" || editKind === "force" || editKind === "pattern") && (
                  <label className="small">
                    key col{" "}
                    <input className="input" style={{ width: 48 }} data-testid="scores-edit-key" aria-label="Edit key column" value={editKey} onChange={(e) => setEditKey(e.target.value)} />
                  </label>
                )}
                {(editKind === "logit" || editKind === "pattern") && (
                  <label className="small">
                    mode{" "}
                    <select className="input" data-testid="scores-edit-mode" aria-label="Edit mode" value={editMode} onChange={(e) => setEditMode(e.target.value as any)}>
                      <option value="set">set</option>
                      <option value="add">add</option>
                      <option value="scale">scale</option>
                    </select>
                  </label>
                )}
                {(editKind === "logit" || editKind === "temperature" || editKind === "pattern") && (
                  <label className="small">
                    value{" "}
                    <input className="input" style={{ width: 86 }} data-testid="scores-edit-value" aria-label="Edit value" placeholder={editKind === "logit" ? "e.g. ln 3 ≈ 1.0986" : "number"} value={editValue} onChange={(e) => setEditValue(e.target.value)} />
                  </label>
                )}
                {editKind === "visibility" && (
                  <label className="small">
                    visible{" "}
                    <select className="input" data-testid="scores-edit-visible" aria-label="Key visible" value={editVisible} onChange={(e) => setEditVisible(e.target.value as any)}>
                      <option value="true">true (visible)</option>
                      <option value="false">false (hidden/padding)</option>
                    </select>
                  </label>
                )}
                {editKind === "causal" && (
                  <label className="small">
                    causal mask{" "}
                    <select className="input" data-testid="scores-edit-causal" aria-label="Causal mask" value={editCausal} onChange={(e) => setEditCausal(e.target.value as any)}>
                      <option value="true">true (future masked)</option>
                      <option value="false">false (noncausal: future visible)</option>
                    </select>
                  </label>
                )}
                <label className="small" title="Remove the matching isolated rule">
                  <input type="checkbox" data-testid="scores-edit-clear" checked={editClear} onChange={(e) => setEditClear(e.target.checked)} /> clear rule
                </label>
                <button type="button" className="btn sm primary" data-testid="scores-preview-btn" disabled={previewLoading || busy || staleInspect || (mode === "control" && !controlPausedReady)} onClick={() => void previewEdit()}>
                  {previewLoading ? "Previewing…" : "Preview edit"}
                </button>
                <button type="button" className="btn sm" data-testid="scores-apply-btn" disabled={busy || !preview?.edit || staleInspect || (mode === "control" && !controlPausedReady)} onClick={() => void runCommand("edit")}>Apply isolated</button>
                <button type="button" className="btn sm" data-testid="scores-undo-btn" disabled={busy || !entries.length} onClick={() => void runCommand("undo")}>Undo</button>
                <button type="button" className="btn sm" data-testid="scores-reset-btn" disabled={busy || !entries.length} onClick={() => void runCommand("reset")}>Reset</button>
              </div>
              <div className="small" style={{ marginTop: 6 }}>
                Edits run at their authoritative stage: <b>logits / temperature / block</b> at the scores hook before model masks, <b>visibility / causal</b> in the model mask (<i>self exception</i> keeps the diagonal visible for false visibility; a block rule masks even the diagonal), <b>force</b> at the pattern hook as a post-softmax one-hot (backward keys only), and <b>pattern</b> as an explicit post-hook mass edit that can make the row total ≠ 1.
              </div>
              <div className="faint small" style={{ marginTop: 4 }}>
                Candidate captures recompute a full fresh forward and never read live cache values; live session/model/cache/interventions stay untouched.
              </div>
              {previewError && <div className="dbg-alert dbg-alert-error" role="alert" data-testid="scores-preview-error"><strong>Preview rejected</strong><span>{previewError}</span></div>}
              {error && <div className="dbg-alert dbg-alert-error" role="alert" data-testid="scores-command-error"><strong>Command rejected</strong><span>{error}</span></div>}
              {notice && <div className="dbg-alert" role="status" data-testid="scores-notice">{notice}</div>}
              {preview && (
                <div className="col" style={{ gap: 6, marginTop: 8 }} data-testid="scores-preview-result">
                  <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                    <span className="pill accent">{preview.edit?.label || preview.change?.label}</span>
                    <span className="pill">stage: {preview.change?.stage || preview.edit?.stage}</span>
                    <StatPill label="logit">{fmtCell(preview.diff?.logit?.before, 6)} → {fmtCell(preview.diff?.logit?.after, 6)}</StatPill>
                    <StatPill label="softmax">{fmtCell(preview.diff?.softmax?.before, 6)} → {fmtCell(preview.diff?.softmax?.after, 6)}</StatPill>
                    <StatPill label="post-hook mass">{fmtCell(preview.diff?.post_hook_mass?.before, 6)} → {fmtCell(preview.diff?.post_hook_mass?.after, 6)}</StatPill>
                    <StatPill label="row total">{fmtCell(preview.diff?.post_hook_total?.before, 6)} → {fmtCell(preview.diff?.post_hook_total?.after, 6)}</StatPill>
                    <StatPill label="entropy bits">{fmtCell(preview.diff?.entropy_bits?.before, 4)} → {fmtCell(preview.diff?.entropy_bits?.after, 4)}</StatPill>
                    <span className={`pill ${preview.diff?.validation_matches_after ? "ok" : "danger"}`}>
                      derived stages {preview.diff?.validation_matches_after ? "match capture" : "MISMATCH"}
                    </span>
                  </div>
                  <div className="small">
                    mask {String(preview.diff?.allowed?.before)} → {String(preview.diff?.allowed?.after)} ·
                    reasons {(preview.diff?.masking?.after || []).join(", ") || "none"} ·
                    row zero {String(preview.diff?.zero_row?.before)} → {String(preview.diff?.zero_row?.after)} ·
                    normalized {String(preview.diff?.mass_is_normalized?.before)} → {String(preview.diff?.mass_is_normalized?.after)}
                  </div>
                  <div className="small faint">{preview.change?.description || preview.edit?.description}</div>
                </div>
              )}
              {entries.length > 0 && (
                <div className="small" style={{ marginTop: 6 }}>
                  <b>isolated workspace edits:</b>{" "}
                  {entries.map((e: AnyObj) => <span key={e.id} className="pill" style={{ marginRight: 4 }} title={e.edit?.description}>{e.label}</span>)}
                </div>
              )}
            </Card>
          </div>

          <div className="grid2" style={{ gap: 14 }}>
            <Card title="Zero-row policy & post-hook interventions" info="softmax" hint={zeroRow ? `${zeroRow.zero_denominator_rows} row(s) with denominator 0 in this capture` : ""}>
              {zeroRow && (
                <div className="col" style={{ gap: 5 }} data-testid="scores-zero-row-policy">
                  <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                    <span className={`pill ${zeroRow.selected_row_zero ? "warn" : "ok"}`} data-testid="scores-zero-row-note">
                      selected row zero denominator: {String(zeroRow.selected_row_zero)}
                    </span>
                    <StatPill label="rows with denominator 0">{zeroRow.zero_denominator_rows}</StatPill>
                    <StatPill label="selected pre-hook total">{fmtCell(zeroRow.selected_row_softmax_total, 6)}</StatPill>
                    <StatPill label="selected post-hook total">{fmtCell(zeroRow.selected_row_post_hook_total, 6)}</StatPill>
                    <span className="pill">forced on zero row: {String(zeroRow.forced_on_zero_row)}</span>
                  </div>
                  <div className="small">{zeroRow.explanation}</div>
                  <div className="small mono">{zeroRow.policy}</div>
                </div>
              )}
              <div className="col" style={{ gap: 5, marginTop: 8 }} data-testid="scores-hook-info">
                <b className="small">Post-hook mass & non-normalized interventions</b>
                <div className="small">
                  Pre-hook softmax total: <b className="num">{fmtCell(rowInfo.softmax_total, 8)}</b> · post-hook pattern total: <b className="num">{fmtCell(rowInfo.post_hook_total_mass, 8)}</b> ·
                  mass normalized: <b>{String(rowInfo.mass_is_normalized)}</b>.
                  {rowInfo.mass_is_normalized ? " Forced one-hot patterns are normalized; explicit pattern edits can be non-normalized." : " Explicit non-normalized intervention active: z consumes this mass directly without renormalization."}
                </div>
                <div className="small">
                  Forced row: {rowInfo.forced_by ? `${rowInfo.forced_by.type} → key #${rowInfo.forced_by.key} (rows applied ${JSON.stringify(rowInfo.forced_by.rows_applied)})` : "none"}
                </div>
                <div className="small">
                  Pattern operations: {patternOps.length === 0 ? "none" : patternOps.map((op: AnyObj, i: number) => (
                    <span key={i} className="pill" style={{ marginRight: 3 }}>{op.type} · {op.source} {op.mode ? `${op.mode} ${op.value}` : `→ key ${op.key}`}{op.non_normalized_intervention ? " · non-normalized" : ""}</span>
                  ))}
                </div>
                {rowInfo.entropy && (
                  <div className="small faint">
                    Entropy: post-hook {fmtCell(rowInfo.entropy.post_hook_bits, 5)} bits ({fmtCell(rowInfo.entropy.nats, 5)} nats), {rowInfo.entropy.effective_keys} effective keys,
                    pre-hook {fmtCell(rowInfo.entropy.pre_hook_bits, 5)} bits; defined {String(rowInfo.entropy.defined)}; post-hook entropy normalized by total {String(rowInfo.entropy.post_hook_normalized_for_entropy)}.
                  </div>
                )}
              </div>
            </Card>

            <Card title="Model policy, interventions & capture validation" info="attention" hint={validation ? `validated at ${Object.keys(validation.stages || {}).length} boundaries` : ""}>
              {modelPolicy && (
                <div className="col" style={{ gap: 5 }} data-testid="scores-model-policy">
                  <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                    <span className={`pill ${modelPolicy.causal ? "" : "warn"}`}>causal: {String(modelPolicy.causal)}</span>
                    <span className="pill">live causal: {String(modelPolicy.live_causal)}</span>
                    <span className="pill">causal overridden: {String(modelPolicy.causal_overridden)}</span>
                    <span className="pill">attn_scale: {fmtCell(modelPolicy.attn_scale, 5)}</span>
                    <span className="pill">scale ÷ √d_head: {fmtCell(modelPolicy.scale_denominator_sqrt_d_head, 5)}</span>
                    <span className="pill">score bias present: {String(modelPolicy.score_bias?.present)} (value {modelPolicy.score_bias?.value})</span>
                    <span className="pill">config attention_bias: {String(modelPolicy.attention_bias_config)}</span>
                  </div>
                  <div className="small faint">
                    {modelPolicy.score_bias?.note} Head mapping {modelPolicy.head_mapping?.kind}: query head {modelPolicy.head_mapping?.query_head} reads shared KV head {modelPolicy.head_mapping?.kv_head} (group {JSON.stringify(modelPolicy.head_mapping?.group_query_heads)}).
                  </div>
                </div>
              )}
              {validation && (
                <div className="col" style={{ gap: 4, marginTop: 8 }} data-testid="scores-validation">
                  {Object.entries(validation.stages || {}).map(([k, v]: any) => (
                    <div key={k} className="small" data-testid={`scores-validation-${k}`}>
                      <span className={`pill ${v?.match ? "ok" : "danger"}`}>{k}: {v?.match ? "match" : "MISMATCH"}</span>{" "}
                      {v?.max_abs_error != null && <span className="mono">max |Δ| {fmtCell(v.max_abs_error, 4)}</span>}{" "}
                      {v?.mask_mismatches != null && <span className="mono">mask mismatches {v.mask_mismatches}</span>}
                      {v?.note && <span className="faint"> · {v.note}</span>}
                    </div>
                  ))}
                  <div className="faint small">tolerance atol {validation.tolerance?.atol} · rtol {validation.tolerance?.rtol}. {validation.labels?.authoritative}</div>
                </div>
              )}
              {data?.interventions && (
                <div className="col" style={{ gap: 4, marginTop: 8 }} data-testid="scores-interventions">
                  <b className="small">Interventions</b>
                  <div className="small">
                    live matching: {(data.interventions.live_matching || []).length === 0 ? "none" : (data.interventions.live_matching as AnyObj[]).map((iv: AnyObj, i: number) => (
                      <span key={i} className="pill" style={{ marginRight: 3 }}>{iv.type} · live {iv.layer != null ? `L${iv.layer}` : ""} {iv.temp != null ? `÷${iv.temp}` : ""}{iv.key != null ? ` key #${iv.key}` : ""}{iv.keys ? ` keys ${JSON.stringify(iv.keys)}` : ""}</span>
                    ))}
                  </div>
                  <div className="small">
                    isolated rules: {(data.interventions.workspace_rules || []).length === 0 ? "none" : (data.interventions.workspace_rules as AnyObj[]).map((r: AnyObj, i: number) => (
                      <span key={i} className={`pill ${r.active ? "accent" : "warn"}`} style={{ marginRight: 3 }}>{r.label}{r.active ? "" : " (inactive)"}</span>
                    ))}
                  </div>
                  <div className="small faint">
                    {(data.interventions.temperature_effects || []).length > 0 && `temperature: ${(data.interventions.temperature_effects as AnyObj[]).map((e: AnyObj) => `${e.type} ${e.source} ÷${e.temp} rows ${JSON.stringify(e.rows)}`).join("; ")}`}
                  </div>
                </div>
              )}
            </Card>
          </div>

          {warnings.length > 0 && (
            <div className="col" style={{ gap: 5 }}>
              {warnings.map((w, i) => (
                <div key={i} className="dbg-alert dbg-alert-info" role="status" data-testid="scores-warning">
                  <span>{w}</span>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}
