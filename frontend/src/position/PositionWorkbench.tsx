import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card } from "../components/ui";
import { controlApi } from "../control";
import { refreshStatus } from "../debug/controller";

type Mode = "v1" | "control";
type AnyObj = Record<string, any>;
type EditKind = "position" | "pos_offset" | "rope_scale" | "rope_theta" | "use_rope";

let posCmdSeq = 0;
function newCmd(prefix: string): string {
  posCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${posCmdSeq.toString(36)}`.slice(0, 100);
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

function fmtAngleRad(v: any): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return fmtCell(v, 6);
  return `${fmtCell(v, 8)} rad (${fmtCell((v * 180) / Math.PI, 6)}°)`;
}

function wrapPi(a: number): number {
  return ((a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
}

function StatPill({ label, children, title }: { label: string; children: React.ReactNode; title?: string }) {
  return (
    <span className="pill" title={title || label}>
      <span className="faint">{label} </span>
      <b className="num">{children}</b>
    </span>
  );
}

function heatColor(v: number, alpha = 0.88): string {
  const x = Math.max(-1, Math.min(1, Number.isFinite(v) ? v : 0));
  if (x >= 0) return `rgba(237, 132, 44, ${Math.round((0.06 + 0.82 * x) * 100) / 100})`;
  return `rgba(56, 132, 214, ${Math.round((0.06 + 0.82 * -x) * 100) / 100})`;
}

function angleColor(deg: number): string {
  const h = ((deg % 360) + 360) % 360;
  return `hsl(${h.toFixed(1)}, 72%, 52%)`;
}

function arrowLine(x0: number, y0: number, x1: number, y1: number, color: string, width = 2, dash?: string) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len;
  const uy = dy / len;
  const hx = x1 - ux * 8;
  const hy = y1 - uy * 8;
  const px = -uy * 3.5;
  const py = ux * 3.5;
  return (
    <g>
      <line x1={x0} y1={y0} x2={hx} y2={hy} stroke={color} strokeWidth={width} strokeDasharray={dash} strokeLinecap="round" />
      <polygon points={`${x1},${y1} ${hx + px},${hy + py} ${hx - px},${hy - py}`} fill={color} />
    </g>
  );
}

export function PositionWorkbench({ mode, compact = false }: { mode: Mode; compact?: boolean }) {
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
    return { token };
  }, []);

  const [projection, setProjection] = useState<"q_proj" | "k_proj">("q_proj");
  const [tokenInput, setTokenInput] = useState(String(initial.token));
  const tokenTouched = useRef(false);
  const [slotInput, setSlotInput] = useState("0");
  const [headInput, setHeadInput] = useState("0");
  const [freqInput, setFreqInput] = useState("0");
  const [dotTokenInput, setDotTokenInput] = useState("");
  const [compareOn, setCompareOn] = useState(false);
  const [heatMetric, setHeatMetric] = useState<"cos" | "sin" | "angle_deg">("cos");
  const [refreshNonce, setRefreshNonce] = useState(0);

  const [inspectData, setInspectData] = useState<AnyObj | null>(null);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [workspace, setWorkspace] = useState<AnyObj | null>(null);
  const reqSeqRef = useRef(0);

  const [editKind, setEditKind] = useState<EditKind>("position");
  const [positionValue, setPositionValue] = useState(String(initial.token));
  const [clearPosition, setClearPosition] = useState(false);
  const [offsetInput, setOffsetInput] = useState("");
  const [scaleInput, setScaleInput] = useState("");
  const [thetaInput, setThetaInput] = useState("");
  const [enabledInput, setEnabledInput] = useState<"true" | "false">("true");
  const [preview, setPreview] = useState<AnyObj | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const previewSeqRef = useRef(0);
  const previewAbortRef = useRef<AbortController | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [dragging, setDragging] = useState(false);
  const draggingRef = useRef(false);
  const dragSvgRef = useRef<SVGSVGElement | null>(null);
  const [dragRequest, setDragRequest] = useState<{ pos: number; seq: number } | null>(null);
  const dragSeqRef = useRef(0);
  const lastDragPosRef = useRef<number | null>(null);
  const dragStartRef = useRef<{ angle: number; pos: number; lastPos: number } | null>(null);

  const controlReady = mode !== "control" || (!!snap && !!cap && !ownershipLost);
  const controlPausedReady =
    controlReady && !!snap && (snap.state === "ready" || snap.state === "paused") && !snap.closed;
  const steppingHeld =
    mode === "control" && !!snap && (pendingBusy || snap.state === "running" || snap.state === "pause_requested");

  // Prefer the mutation snapshot's workspace when supplied by apply/undo/reset.
  const activeWorkspace = workspace ?? (mode === "control" ? snap?.position ?? null : null) ?? inspectData?.workspace ?? null;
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
    const freq = strictInt(freqInput);
    if (freq == null || freq < 0) return { error: "frequency index must be a non-negative integer" };
    const sel: AnyObj = { projection, slot, head, frequency_index: freq, heat_rows: 40, heat_start: 0 };
    if (tokenInput.trim()) {
      const tok = strictInt(tokenInput);
      if (tok == null || tok < 0) return { error: "token index must be a non-negative integer" };
      sel.token = tok;
    }
    if (dotTokenInput.trim()) {
      const dt = strictInt(dotTokenInput);
      if (dt == null || dt < 0) return { error: "dot partner token must be a non-negative integer" };
      sel.dot_token = dt;
    }
    if (compareOn) sel.compare = true;
    return { sel };
  }, [projection, slotInput, headInput, freqInput, tokenInput, dotTokenInput, compareOn]);

  const selection = useMemo(() => buildSelection(), [buildSelection]);
  const selKey = JSON.stringify(selection.sel || selection.error || null);

  // Keep omitted token inputs in sync with the authoritative default token.
  useEffect(() => {
    if (mode === "control" && !tokenTouched.current && !tokenInput.trim() && inspectData?.selection?.token != null) {
      const t = String(inspectData.selection.token);
      if (t !== tokenInput) setTokenInput(t);
    }
  }, [mode, inspectData?.selection?.token, tokenInput]);

  // Reset candidate preview when selection changes.
  const lastSelKey = useRef("");
  useEffect(() => {
    if (lastSelKey.current !== selKey) {
      lastSelKey.current = selKey;
      setPreview(null);
      setPreviewError(null);
    }
  }, [selKey]);

  // Clear a candidate preview when the bound revision/workspace moves (stepping, apply, undo).
  const lastWorkRev = useRef("");
  useEffect(() => {
    if (lastWorkRev.current && lastWorkRev.current !== workRev) {
      setPreview(null);
      setPreviewError(null);
    }
    lastWorkRev.current = workRev;
  }, [workRev]);

  // Sync editable value defaults from authoritative committed inspection results.
  const defaultsSetRef = useRef(false);
  const syncedInspectRef = useRef<AnyObj | null>(null);
  useEffect(() => {
    if (!inspectData) return;
    if (inspectData === syncedInspectRef.current) return;
    if (preview || previewLoading || dragging) return;
    const sel = inspectData.selection;
    if (!sel) return;
    syncedInspectRef.current = inspectData;
    if (!defaultsSetRef.current) {
      defaultsSetRef.current = true;
      if (inspectData.position?.offset?.effective != null) setOffsetInput(String(inspectData.position.offset.effective));
      if (inspectData.frequency?.scaling?.effective != null) setScaleInput(String(inspectData.frequency.scaling.effective));
      if (inspectData.frequency?.base?.effective != null) setThetaInput(String(inspectData.frequency.base.effective));
      if (inspectData.frequency?.enabled?.effective != null) setEnabledInput(inspectData.frequency.enabled.effective ? "true" : "false");
    }
    const ae = typeof document !== "undefined" ? document.activeElement : null;
    const isEditing = !!ae && typeof (ae as HTMLElement).getAttribute === "function" && (ae as HTMLElement).getAttribute("data-testid") === "position-position-value-input";
    if (!isEditing && inspectData.position?.position_id != null) {
      setPositionValue(String(inspectData.position.position_id));
      setClearPosition(false);
    }
  }, [inspectData, preview, previewLoading, dragging]);

  // Authoritative inspect with abort, fresh-binding guard, and polling held while stepping.
  useEffect(() => {
    if (mode === "control" && !snap) {
      setInspectData(null);
      setInspectError("No live control yet: start a control in Debug to inspect positions and rotary pairs.");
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
          ? "Control is closed; start a new control to inspect positions and rotary pairs."
          : `Control is ${snap?.state}; pause to inspect positions and rotary pairs.`,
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
          body = await api.post<AnyObj>("/positions/inspect", selection.sel, { signal: ctrl.signal });
        } else {
          body = await controlApi.positionPreview({
            control_id: snap!.control_id,
            owner_capability: cap!,
            command_id: newCmd("pos-inspect"),
            expected_revision: snap!.revision,
            cursor: snap!.cursor,
            op: "inspect",
            params: selection.sel,
          }, { signal: ctrl.signal });
        }
        if (cancelled || ctrl.signal.aborted || seq !== reqSeqRef.current) return;
        // Fresh-binding guards: discard responses tied to an older revision/cursor.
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
        if (body.selection?.token != null && !tokenTouched.current && !tokenInput.trim()) {
          setTokenInput(String(body.selection.token));
        }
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

  // Candidate display: committed inspection or backend-derived preview candidate.
  const isPreview = !!preview;
  const data = preview ?? inspectData;
  const selInfo = data?.selection || {};
  const posInfo = data?.position || null;
  const freq = data?.frequency || null;
  const pairing = data?.pairing || null;
  const partial = data?.partial_rotary || null;
  const rotation = data?.rotation || null;
  const dot = data?.dot_contribution || null;
  const regen = data?.cache_regeneration || null;
  const policy = data?.model_policy || null;
  const heat = inspectData?.heatmap || null;
  const shift = inspectData?.shift_comparison || null;
  const entries: AnyObj[] = activeWorkspace?.entries || [];
  const warnings: string[] = data?.warnings || [];

  const previewEdit = useCallback(async (override?: { kind?: EditKind; value?: any; token?: number; clear?: boolean }) => {
    if (mode === "control" && !controlPausedReady) {
      setPreviewError("Pause the control before previewing position/RoPE edits.");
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
    const kind = override?.kind ?? editKind;
    let edit: AnyObj;
    if (kind === "position") {
      const tok = override?.token ?? (strictInt(tokenInput) ?? Number(selInfo.token ?? inspectData?.selection?.token ?? 0));
      if (!Number.isInteger(tok) || tok < 0) {
        setPreviewError("token must be a non-negative integer");
        return;
      }
      const clear = override?.clear ?? clearPosition;
      if (clear) {
        edit = { kind: "position", token: tok, clear: true };
      } else {
        const rawVal = override?.value !== undefined ? override.value : strictNum(positionValue);
        if (rawVal == null || typeof rawVal !== "number" || !Number.isFinite(rawVal)) {
          setPreviewError("position override must be a finite number");
          return;
        }
        edit = { kind: "position", token: tok, value: rawVal };
      }
    } else if (kind === "pos_offset") {
      const v = strictInt(offsetInput);
      if (v == null) {
        setPreviewError("absolute offset must be an integer");
        return;
      }
      edit = { kind: "pos_offset", value: v };
    } else if (kind === "rope_scale") {
      const v = strictNum(scaleInput);
      if (v == null || v <= 0) {
        setPreviewError("frequency scaling rope_scale must be a finite number > 0");
        return;
      }
      edit = { kind: "rope_scale", value: v };
    } else if (kind === "rope_theta") {
      const v = strictNum(thetaInput);
      if (v == null || v <= 0) {
        setPreviewError("RoPE base theta must be a finite number > 0");
        return;
      }
      edit = { kind: "rope_theta", value: v };
    } else {
      edit = { kind: "use_rope", value: enabledInput === "true" };
    }
    const insp: AnyObj = { ...selection.sel };
    delete insp.compare;
    setPreviewLoading(true);
    setPreviewError(null);
    setError(null);
    previewAbortRef.current?.abort();
    const ctrl = new AbortController();
    previewAbortRef.current = ctrl;
    const seq = ++previewSeqRef.current;
    try {
      let body: AnyObj;
      if (mode === "v1") {
        body = await api.post<AnyObj>("/positions/workspace/preview", {
          op: "preview_edit",
          params: { edit, inspect: insp },
          workspace_id: activeWorkspace?.workspace_id,
          expected_revision: workspaceRev,
          expected_session_revision: sessionRev,
        }, { signal: ctrl.signal });
      } else {
        body = await controlApi.positionPreview({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd("pos-preview"),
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
      if (body.edit?.kind === "position") {
        if (body.edit.clear) {
          setClearPosition(true);
        } else if (body.edit.value != null) {
          setClearPosition(false);
          setPositionValue(String(body.edit.value));
        }
      }
      if (body.workspace) setWorkspace(body.workspace);
    } catch (e: any) {
      if (isAbortError(e) || seq !== previewSeqRef.current) return;
      setPreviewError(errText(e));
    } finally {
      if (seq === previewSeqRef.current) setPreviewLoading(false);
    }
  }, [
    mode, controlPausedReady, steppingHeld, busy, selection, editKind, tokenInput, clearPosition,
    positionValue, offsetInput, scaleInput, thetaInput, enabledInput, selInfo.token, inspectData?.selection?.token,
    activeWorkspace?.workspace_id, workspaceRev, sessionRev, snap?.control_id, snap?.revision, snap?.cursor, cap,
  ]);
  const previewEditRef = useRef(previewEdit);
  previewEditRef.current = previewEdit;

  // Debounced preview request while dragging the unit-circle handle.
  useEffect(() => {
    if (!dragRequest) return;
    const timer = window.setTimeout(() => {
      void previewEditRef.current({ kind: "position", value: dragRequest.pos });
    }, 110);
    return () => window.clearTimeout(timer);
  }, [dragRequest]);

  const runCommand = async (op: "edit" | "undo" | "reset") => {
    if (busy) return;
    if (mode === "control" && !controlPausedReady) {
      setError("Pause the control before running position workspace commands.");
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
      delete insp.compare;
      delete insp.heat_rows;
      delete insp.heat_start;
      params = { edit: preview.edit, inspect: insp };
    }
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      if (mode === "v1") {
        const body = await api.post<AnyObj>("/positions/workspace/command", {
          command_id: newCmd(`pos-${op}`),
          op,
          params,
          workspace_id: activeWorkspace?.workspace_id,
          expected_revision: workspaceRev,
          expected_session_revision: sessionRev,
        });
        if (body.state) useLab.getState().setState(body.state);
        if (body.workspace) setWorkspace(body.workspace);
        if (op === "edit" && preview?.edit?.kind === "position") {
          if (preview.edit.clear) setClearPosition(false);
          else if (preview.edit.value != null) setPositionValue(String(preview.edit.value));
        }
        setPreview(null);
        setPreviewError(null);
        setNotice(`${op} committed to isolated v1 position workspace · rev ${body.workspace_revision ?? body.workspace?.revision ?? "?"} · live session/cache untouched`);
      } else {
        const body = await controlApi.positionApply({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd(`pos-${op}`),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op,
          params,
        });
        if (op === "edit" && preview?.edit?.kind === "position") {
          if (preview.edit.clear) setClearPosition(false);
          else if (preview.edit.value != null) setPositionValue(String(preview.edit.value));
        }
        setPreview(null);
        setPreviewError(null);
        await refreshStatus({ quiet: true, reason: "position workspace apply" });
        if (body.position) setWorkspace(body.position);
        setNotice(`${op} committed to isolated position workspace · rev ${body.position?.revision ?? body.position_result?.workspace_revision ?? "?"} · parent control/session/cache untouched`);
      }
      setRefreshNonce((n) => n + 1);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  };

  // ------------------------------------------------------------- circle drag
  const normPair = (p: any): [number, number] | null => {
    if (!Array.isArray(p) || p.length < 2) return null;
    const x = Number(p[0]);
    const y = Number(p[1]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    return [x, y];
  };
  const pointerToSvg = (evt: React.PointerEvent<SVGSVGElement>) => {
    const svg = dragSvgRef.current;
    if (!svg) return null;
    const r = svg.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return null;
    return { x: ((evt.clientX - r.left) / r.width) * 260, y: ((evt.clientY - r.top) / r.height) * 260 };
  };
  const canDrag =
    !!data && !!rotation && !!freq && freq?.enabled?.effective === true &&
    (mode !== "control" || (controlPausedReady && !steppingHeld && !busy));
  const beginDrag = (evt: React.PointerEvent<SVGSVGElement>) => {
    if (!canDrag) return;
    const pt = pointerToSvg(evt);
    if (!pt || !rotation || !freq) return;
    const pre = normPair(rotation.pre_pair);
    if (!pre) return;
    const curPos = Number(posInfo?.position_id ?? 0);
    const freqEff = Number(freq.inv_freq_effective);
    if (!Number.isFinite(freqEff) || freqEff === 0) return;
    const mat = rotation.matrix || [];
    const rotSign = Math.sign(Number(mat?.[1]?.[0] ?? 1) - Number(mat?.[0]?.[1] ?? -1)) || 1;
    const thetaCur = Number(freq.angle_rad ?? 0);
    const preAngle = Math.atan2(pre[1], pre[0]);
    const postAngle = preAngle + rotSign * thetaCur;
    const angle = Math.atan2(130 - pt.y, pt.x - 130);
    evt.currentTarget.setPointerCapture?.(evt.pointerId);
    // Keep the drag reference anchored to the start state so preview updates
    // that return a new pre/post orientation cannot make the handle drift.
    dragStartRef.current = { angle: postAngle, pos: curPos, lastPos: curPos } as any;
    (dragStartRef.current as any).freqEff = freqEff;
    (dragStartRef.current as any).rotSign = rotSign;
    (dragStartRef.current as any).basePos = curPos;
    lastDragPosRef.current = curPos;
    draggingRef.current = true;
    setDragging(true);
    dragSeqRef.current += 1;
    applyDragAngle(angle);
  };
  const applyDragAngle = (angle: number) => {
    const st = dragStartRef.current as any;
    if (!st || !rotation || !freq || !posInfo) return;
    const rotSign = Number(st.rotSign ?? 1);
    const freqEff = Number(st.freqEff ?? freq.inv_freq_effective);
    if (!Number.isFinite(freqEff) || freqEff === 0) return;
    const deltaTheta = rotSign * wrapPi(angle - Number(st.angle ?? 0));
    const basePos = Number(st.basePos ?? posInfo.position_id ?? 0);
    const newPos = Math.round((basePos + deltaTheta / freqEff) * 1000) / 1000;
    lastDragPosRef.current = newPos;
    setPositionValue(String(newPos));
    setClearPosition(false);
    setEditKind("position");
    dragSeqRef.current += 1;
    setDragRequest({ pos: newPos, seq: dragSeqRef.current });
  };
  const moveDrag = (evt: React.PointerEvent<SVGSVGElement>) => {
    if (!draggingRef.current) return;
    const pt = pointerToSvg(evt);
    if (!pt) return;
    const angle = Math.atan2(130 - pt.y, pt.x - 130);
    applyDragAngle(angle);
  };
  const endDrag = (evt?: React.PointerEvent<SVGSVGElement>) => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    try {
      evt?.currentTarget.releasePointerCapture?.(evt.pointerId);
    } catch {}
    setDragging(false);
    const pos = lastDragPosRef.current;
    setDragRequest(null);
    if (pos != null) {
      void previewEditRef.current({ kind: "position", value: pos });
    }
  };

  // ----------------------------------------------------------- visual values
  const preNorm = rotation ? Math.hypot(Number(rotation.pre_pair?.[0] ?? 0), Number(rotation.pre_pair?.[1] ?? 0)) : 0;
  const postNorm = rotation ? Math.hypot(Number(rotation.actual_post_pair?.[0] ?? 0), Number(rotation.actual_post_pair?.[1] ?? 0)) : 0;
  const safePreNorm = preNorm > 1e-12 ? preNorm : 1;
  const safePostNorm = postNorm > 1e-12 ? postNorm : 1;
  const preVec = normPair(rotation?.pre_pair) || [0, 0];
  const postVec = normPair(rotation?.actual_post_pair) || [0, 0];
  const derivedVec = normPair(rotation?.derived_post_pair) || [0, 0];
  const cx = 130;
  const cy = 130;
  const R = 88;
  const preEnd = { x: cx + (preVec[0] / safePreNorm) * R, y: cy - (preVec[1] / safePreNorm) * R };
  const postEnd = { x: cx + (postVec[0] / safePostNorm) * R, y: cy - (postVec[1] / safePostNorm) * R };
  const derivedEnd = { x: cx + (derivedVec[0] / safePostNorm) * R, y: cy - (derivedVec[1] / safePostNorm) * R };
  const maxNorm = Math.max(preNorm, postNorm, 1e-9);
  const magR = 62;
  const magPreEnd = { x: cx + (preVec[0] / maxNorm) * magR, y: cy - (preVec[1] / maxNorm) * magR };
  const magPostEnd = { x: cx + (postVec[0] / maxNorm) * magR, y: cy - (postVec[1] / maxNorm) * magR };

  // ------------------------------------------------------------- rendering
  if (mode === "control" && !snap) {
    return (
      <Card title="Positions & rotary pairs · v2 workbench" info="rope">
        <p className="faint">
          Start a manual control in Debug to inspect exact RoPE rotation, drag the unit circle, and edit positions or RoPE knobs in an isolated workspace.
        </p>
      </Card>
    );
  }

  if (inspectData?.mode === "learned_position_table") {
    const ldata = inspectData;
    const lpos = ldata.position || {};
    const lt = ldata.table_lookup || {};
    const lemb = ldata.embeddings;
    const ltok = ldata.tokens || [];
    const lwarn: string[] = ldata.warnings || [];
    const lrope = ldata.rope || {};
    const lpolicy = ldata.model_policy || {};
    return (
      <div className="col" style={{ gap: 14 }} data-testid="position-workbench" data-position-mode={mode} data-position-scheme="learned_absolute_table">
        <Card
          title={compact ? "Positions & learned position table" : "Positions & learned position table · GPT-2 workbench"}
          hint={inspectData ? `bind rev ${bind.session_revision ?? "?"} · cache v${bind.cache_version ?? "?"} · ws rev ${workspaceRev}` : mode === "control" ? "control-bound isolated" : "v1 isolated"}
          actions={
            <span className="row" style={{ gap: 6, flexWrap: "wrap" }}>
              <label className="small">
                token{" "}
                <input className="input" style={{ width: 52 }} data-testid="position-token-input" aria-label="Token index" value={tokenInput} onChange={(e) => { tokenTouched.current = true; setTokenInput(e.target.value); }} />
              </label>
              <button type="button" className="btn sm" data-testid="position-refresh-btn" onClick={() => setRefreshNonce((n) => n + 1)}>Refresh</button>
            </span>
          }
        >
          {inspectError && (
            <div className="dbg-alert dbg-alert-error" role="alert" data-testid="position-inspect-error">
              <strong>Inspect rejected</strong><span>{inspectError}</span>
            </div>
          )}
          {steppingHeld && (
            <div className="dbg-alert dbg-alert-info" role="status" data-testid="position-stepping-held">
              <strong>Stepping</strong><span>Polling is held while the control steps/runs; values stay bound to the settled revision.</span>
            </div>
          )}
          {staleInspect && inspectData && (
            <div className="dbg-alert dbg-alert-warn" role="status" data-testid="position-stale">
              Displayed values belong to an earlier revision/cursor or workspace revision; a bound refresh is pending.
            </div>
          )}
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="position-bind-row">
            <StatPill label="session rev">{bind.session_revision ?? "—"}</StatPill>
            <StatPill label="compute rev">{bind.compute_revision ?? "—"}</StatPill>
            <StatPill label="model v">{bind.model_version ?? "—"}</StatPill>
            <StatPill label="cache v">{bind.cache_version ?? "—"}</StatPill>
            <span className="pill mono" title={bind.sequence}>{String(bind.sequence || "").slice(0, 18)}</span>
            <span className="pill accent">learned absolute table</span>
            <span className="pill">{String(lpos.table_key || "")} · {String(lpos.table_rows ?? "—")} rows</span>
            {mode === "control" && <span className="pill accent">control rev {snap?.revision} · {snap?.cursor}</span>}
            {staleInspect && <span className="pill warn">stale · refreshing</span>}
          </div>
          {lwarn.length > 0 && lwarn.map((w, i) => (
            <div key={i} className="dbg-alert dbg-alert-info" role="status" data-testid="position-warning" style={{ marginTop: 6 }}><span>{w}</span></div>
          ))}
        </Card>

        <div className="grid2" style={{ gap: 14 }}>
          <Card title="Position-table lookup (wpe)" hint={lt.key ? `${lt.key} · shape [${(lt.shape || []).join(" × ")}]` : ""}>
            <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="position-table-lookup">
              <StatPill label="selected token">{lpos.position_id == null ? "—" : String(lpos.position_id)}</StatPill>
              <StatPill label="position id">{String(lpos.position_id ?? "—")}</StatPill>
              <StatPill label="source">{String(lpos.position_source ?? "—")}</StatPill>
              <StatPill label="table row">{String(lpos.position_id ?? "—")} / {String(lpos.table_rows ?? "—")}</StatPill>
              <span className={`pill ${lpos.in_range === false ? "danger" : "ok"}`}>in range {String(lpos.in_range)}</span>
            </div>
            {(lt.rows || []).map((r: AnyObj) => (
              <div key={String(r.position)} style={{ marginTop: 10 }} data-testid={`position-table-row-${r.position}`}>
                <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                  <span className="pill accent">wpe[{String(r.position)}]</span>
                  <StatPill label="l2 norm">{fmtCell(r.summary?.l2_norm, 8)}</StatPill>
                  <StatPill label="max abs">{fmtCell(r.summary?.max_abs, 8)}</StatPill>
                  <StatPill label="rms">{fmtCell(r.summary?.rms, 8)}</StatPill>
                </div>
                <div className="scroll-x"><table className="table small" style={{ marginTop: 4 }}>
                  <thead><tr><th>dim</th><th>stored wpe value</th></tr></thead>
                  <tbody>
                    {(r.values || []).slice(0, 8).map((v: AnyObj) => (
                      <tr key={v.index}><td className="num">{v.index}</td><td className="num">{fmtCell(v.value, 10)}</td></tr>
                    ))}
                  </tbody>
                </table></div>
                <div className="faint small">shown {(r.values || []).length} of {r.values_total ?? "—"} coordinates · authoritative stored row from Python model weights</div>
              </div>
            ))}
          </Card>

          <Card title="Token + learned position embedding" hint={lemb ? `token #${lemb.token_index} id ${lemb.token_id} at position ${lemb.position}` : "select a token"}>
            {lemb ? (
              <>
                <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="position-embedding-combination">
                  <span className="pill mono">{String(lemb.formula)}</span>
                  <StatPill label="token row l2">{fmtCell(lemb.token_row_summary?.l2_norm, 8)}</StatPill>
                  <StatPill label="position row l2">{fmtCell(lemb.position_row_summary?.l2_norm, 8)}</StatPill>
                  <StatPill label="combined l2">{fmtCell(lemb.combined_summary?.l2_norm, 8)}</StatPill>
                </div>
                <div className="scroll-x"><table className="table small" style={{ marginTop: 6 }}>
                  <thead><tr><th>dim</th><th>wte[token]</th><th>wpe[position]</th><th>sum</th></tr></thead>
                  <tbody>
                    {(lemb.combined_values || []).slice(0, 8).map((v: AnyObj) => (
                      <tr key={v.index}>
                        <td className="num">{v.index}</td>
                        <td className="num">{fmtCell(lemb.token_values?.[v.index]?.value, 8)}</td>
                        <td className="num">{fmtCell(lemb.position_values?.[v.index]?.value, 8)}</td>
                        <td className="num">{fmtCell(v.value, 10)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table></div>
                <div className="faint small">{lemb.labels?.combined} · token key {String(lemb.token_key)} · position key {String(lemb.position_key)}</div>
              </>
            ) : <span className="faint">No context token selected; table lookup still works with explicit positions.</span>}
          </Card>
        </div>

        <Card title="Token positions & finite context" hint={`${ltok.length} token(s) · ${String(lpos.table_rows ?? "—")} position rows`}>
          <div className="scroll-x">
            <table className="table small" data-testid="position-token-table">
              <thead><tr><th>index</th><th>token</th><th>id</th><th>position</th><th>source</th><th>table row</th></tr></thead>
              <tbody>
                {ltok.map((t: AnyObj) => (
                  <tr key={t.index}>
                    <td className="num">{t.index}</td>
                    <td>{String(t.text ?? t.piece ?? "")}</td>
                    <td className="num">{t.token_id}</td>
                    <td className="num">{t.position}</td>
                    <td>{String(t.position_source || "")}</td>
                    <td className="num">{t.table_row}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card title="RoPE controls disabled" hint="learned absolute position embeddings">
          <div className="dbg-alert dbg-alert-warn" role="status" data-testid="position-rope-disabled-reason">
            <strong>RoPE disabled</strong>
            <span>{String(lrope.detail || lpolicy.rope_disabled_reason || "GPT-2 uses learned absolute position embeddings; RoPE controls are disabled.")}</span>
          </div>
          <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 6 }}>
            <span className="pill warn">rope_theta disabled</span>
            <span className="pill warn">rope_scale disabled</span>
            <span className="pill warn">use_rope disabled</span>
            <span className="pill">scheme {String(ldata.position_scheme || "learned_absolute_table")}</span>
            <span className="pill">supported knobs: {(lpolicy.supported_knobs || []).join(", ") || "none"}</span>
          </div>
          <div className="faint small" style={{ marginTop: 4 }}>
            {lpolicy.labels?.pairing || "GPT-2 adds wpe[position] before block 0 instead of rotating q/k."} Positions are integers in [0, n_positions); out-of-range lookups are rejected.
          </div>
        </Card>
      </div>
    );
  }

  const fmtPos = (v: any) => fmtCell(v, 8);
  const heatGrid = heat && Array.isArray(heat.cos) ? heat : null;
  const heatRows = heatGrid ? Number(heatGrid.rows) : 0;
  const heatCols = heatGrid ? Number(heatGrid.cols) : 0;
  const heatSelectedRow = heatGrid?.selected_row ?? null;
  const heatSelectedCol = heatGrid?.selected_column ?? null;
  const selectedHeatMetric = heatMetric;
  const cellValue = (r: number, c: number) => {
    if (!heatGrid) return 0;
    if (selectedHeatMetric === "cos") return Number(heatGrid.cos?.[r]?.[c] ?? 0);
    if (selectedHeatMetric === "sin") return Number(heatGrid.sin?.[r]?.[c] ?? 0);
    return Number(heatGrid.angles_deg?.[r]?.[c] ?? 0);
  };

  return (
    <div className="col" style={{ gap: 14 }} data-testid="position-workbench" data-position-mode={mode}>
      <Card
        title={compact ? "Positions & rotary pairs" : "Positions & rotary pairs · exact rotary workbench"}
        info="rope"
        hint={inspectData ? `bind rev ${bind.session_revision ?? "?"} · cache v${bind.cache_version ?? "?"} · ws rev ${workspaceRev}` : mode === "control" ? "control-bound isolated" : "v1 isolated"}
        actions={
          <span className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            <label className="small">
              pair map{" "}
              <select className="input" data-testid="position-projection-select" aria-label="Rotary projection" value={projection} onChange={(e) => setProjection(e.target.value as any)}>
                <option value="q_proj">Query q_proj</option>
                <option value="k_proj">Key k_proj</option>
              </select>
            </label>
            <label className="small">
              token{" "}
              <input className="input" style={{ width: 52 }} data-testid="position-token-input" aria-label="Token index" value={tokenInput} onChange={(e) => { tokenTouched.current = true; setTokenInput(e.target.value); }} />
            </label>
            <label className="small">
              slot{" "}
              <input className="input" style={{ width: 44 }} data-testid="position-slot-input" aria-label="Slot" value={slotInput} onChange={(e) => setSlotInput(e.target.value)} />
            </label>
            <label className="small">
              query head{" "}
              <input className="input" style={{ width: 44 }} data-testid="position-head-input" aria-label="Query head" value={headInput} onChange={(e) => setHeadInput(e.target.value)} />
            </label>
            <label className="small">
              freq index{" "}
              <input className="input" style={{ width: 48 }} data-testid="position-freq-input" aria-label="Frequency index" value={freqInput} onChange={(e) => setFreqInput(e.target.value)} />
            </label>
            <label className="small">
              dot partner{" "}
              <input className="input" style={{ width: 52 }} data-testid="position-dot-token-input" aria-label="Dot partner token" placeholder="same" value={dotTokenInput} onChange={(e) => setDotTokenInput(e.target.value)} />
            </label>
            <label className="small" title="Compare a common shift of every token with a relative displacement of one token">
              <input type="checkbox" data-testid="position-compare-toggle" checked={compareOn} onChange={(e) => setCompareOn(e.target.checked)} /> compare shift
            </label>
            <button type="button" className="btn sm" data-testid="position-refresh-btn" onClick={() => setRefreshNonce((n) => n + 1)}>Refresh</button>
          </span>
        }
      >
        {inspectError && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="position-inspect-error">
            <strong>Inspect rejected</strong>
            <span>{inspectError}</span>
          </div>
        )}
        {steppingHeld && (
          <div className="dbg-alert dbg-alert-info" role="status" data-testid="position-stepping-held">
            <strong>Stepping</strong>
            <span>Polling is held while the control steps/runs; values stay bound to the settled revision.</span>
          </div>
        )}
        {staleInspect && inspectData && (
          <div className="dbg-alert dbg-alert-warn" role="status" data-testid="position-stale">
            Displayed values belong to an earlier revision/cursor or workspace revision; a bound refresh is pending.
          </div>
        )}
        {loading && !inspectData && <span className="faint">Capturing authoritative rotary pairs…</span>}
        {inspectData && (
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="position-bind-row">
            <StatPill label="session rev">{bind.session_revision ?? "—"}</StatPill>
            <StatPill label="compute rev">{bind.compute_revision ?? "—"}</StatPill>
            <StatPill label="model v">{bind.model_version ?? "—"}</StatPill>
            <StatPill label="cache v">{bind.cache_version ?? "—"}</StatPill>
            <span className="pill mono" title={bind.sequence}>{String(bind.sequence || "").slice(0, 18)}</span>
            <span className="pill">{policy?.convention || "pairing —"}</span>
            {activeWorkspace?.active && <span className="pill accent">isolated edits {entries.length}</span>}
            {mode === "control" && <span className="pill accent">control rev {snap?.revision} · {snap?.cursor}</span>}
            {staleInspect && <span className="pill warn">stale · refreshing</span>}
            {isPreview && <span className="pill warn" data-testid="position-preview-candidate">candidate preview (not committed)</span>}
          </div>
        )}
        {inspectError && !inspectData && <div className="faint small">No values bound.</div>}
      </Card>

      {data && posInfo && freq && rotation && (
        <>
          <div className="grid2" style={{ gap: 14 }}>
            <Card
              title="Exact rotation for one pair"
              info="rope_frequency"
              hint={`${selInfo.projection_label === "key" ? "key" : "query"} head ${selInfo.head} · pair ${selInfo.pair_index} · dims [${(selInfo.dims || []).join(", ")}]`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="position-values">
                <StatPill label="position">{fmtPos(posInfo.position_id)}</StatPill>
                <StatPill label="source">{posInfo.position_source}</StatPill>
                <StatPill label="live pos">{fmtPos(posInfo.live_position)}</StatPill>
                <StatPill label="offset (live→eff)">{posInfo.offset?.live} → {posInfo.offset?.effective}</StatPill>
                <StatPill label="freq">{freq.index}</StatPill>
                <StatPill label="pair">{freq.pair_index}</StatPill>
                <StatPill label="exponent">{fmtCell(freq.exponent, 4)}</StatPill>
                <StatPill label="inv_freq">{fmtCell(freq.inv_freq, 8)}</StatPill>
                <StatPill label="inv_freq eff">{fmtCell(freq.inv_freq_effective, 8)}</StatPill>
                <StatPill label="base θ live→eff">{fmtCell(freq.base?.live, 6)} → {fmtCell(freq.base?.effective, 6)}</StatPill>
                <StatPill label="scaling live→eff">{fmtCell(freq.scaling?.live, 5)} → {fmtCell(freq.scaling?.effective, 5)}</StatPill>
                <span className={`pill ${freq.enabled?.effective ? "ok" : "warn"}`} data-testid="position-enabled-pill">
                  RoPE {freq.enabled?.effective ? "enabled" : "disabled"}
                </span>
                <StatPill label="angle">{fmtAngleRad(freq.angle_rad)}</StatPill>
                <StatPill label="wrapped">{fmtAngleRad(freq.angle_wrapped_rad)}</StatPill>
                <StatPill label="turns">{fmtCell(freq.turns, 8)}</StatPill>
                <StatPill label="cos">{fmtCell(freq.cos, 10)}</StatPill>
                <StatPill label="sin">{fmtCell(freq.sin, 10)}</StatPill>
                <StatPill label="wavelength">{fmtCell(freq.wavelength_tokens, 6)} tok</StatPill>
                <span className="pill" title="captured position_setup cos compared against derived cos">
                  captured cos {fmtCell(freq.captured?.cos_value, 8)} · {freq.captured?.matches_derived_cos === true ? "matches" : freq.captured?.cos_value == null ? "unavailable (RoPE disabled)" : "mismatch"}
                </span>
                <span className={`pill ${rotation.matches_actual ? "ok" : "danger"}`} data-testid="position-matches-pill">
                  derived rotation {rotation.matches_actual ? "matches captured" : "MISMATCH"}
                </span>
                <span className={`pill ${rotation.norm_preserved ? "ok" : "warn"}`} data-testid="position-norm-pill">
                  norm {rotation.norm_preserved ? "preserved" : "changed"}
                </span>
                {rotation.zero_angle && <span className="pill ok">zero angle · identity</span>}
                {rotation.is_identity && !rotation.zero_angle && <span className="pill">identity rotation</span>}
              </div>
              <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 6 }}>
                <span className="pill">matrix [[{fmtCell(pairing?.matrix?.[0]?.[0], 6)}, {fmtCell(pairing?.matrix?.[0]?.[1], 6)}], [{fmtCell(pairing?.matrix?.[1]?.[0], 6)}, {fmtCell(pairing?.matrix?.[1]?.[1], 6)}]]</span>
                <span className="pill">{pairing?.convention}</span>
                <span className="pill">pair dims [{pairing?.pair_dims?.join(", ")}]</span>
                <span className="pill">{pairing?.orientation}</span>
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>
                {pairing?.label} · {pairing?.orientation_label}. Pairing probed/verified from Model.apply_rope: {pairing?.verified ? "yes" : "no"}.
              </div>
              <div className="row" style={{ gap: 12, flexWrap: "wrap", marginTop: 8 }}>
                <div style={{ minWidth: "min(190px, 100%)" }}>
                  <div className="label">pre → post rotation (pair)</div>
                  <div className="scroll-x"><table className="table small" data-testid="position-rotation-table">
                    <thead><tr><th>dim</th><th>pre</th><th>post</th><th>derived</th><th>delta</th></tr></thead>
                    <tbody>
                      {(rotation.rotated_components || []).map((row: AnyObj) => (
                        <tr key={row.dim}>
                          <td className="num">{row.dim}</td>
                          <td className="num">{fmtCell(row.pre, 9)}</td>
                          <td className="num">{fmtCell(row.post, 9)}</td>
                          <td className="num">{fmtCell(row.derived, 9)}</td>
                          <td className="num">{fmtCell(row.delta, 9)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table></div>
                  <div className="faint small" data-testid="position-norm-values">
                    pair norms {fmtCell(rotation.pair_pre_norm, 8)} → {fmtCell(rotation.pair_post_norm, 8)} (Δ {fmtCell(rotation.pair_norm_delta, 4)})<br />
                    full vector norms {fmtCell(rotation.pre_norm, 8)} → {fmtCell(rotation.post_norm, 8)} (Δ {fmtCell(rotation.full_norm_delta, 4)})<br />
                    max abs error vs captured {fmtCell(rotation.max_abs_error, 4)} · tolerance {JSON.stringify(rotation.tolerance)}
                  </div>
                </div>
                <div style={{ minWidth: "min(220px, 100%)", flex: 1 }}>
                  <div className="label">before / after vectors (full d_head)</div>
                  <div className="small mono" style={{ wordBreak: "break-word" }}>
                    pre[{selInfo.dims?.[0]},{selInfo.dims?.[1]}] = [{fmtCell(rotation.pre_pair?.[0], 9)}, {fmtCell(rotation.pre_pair?.[1], 9)}]; post = [{fmtCell(rotation.actual_post_pair?.[0], 9)}, {fmtCell(rotation.actual_post_pair?.[1], 9)}]; hook = [{fmtCell(rotation.actual_hook_pair?.[0], 9)}, {fmtCell(rotation.actual_hook_pair?.[1], 9)}]
                  </div>
                  <div className="faint small">
                    operations: pre {rotation.vector_operations?.pre} → rope {rotation.vector_operations?.rope_post} → hook {rotation.vector_operations?.actual_hook}
                  </div>
                  <details className="explain" style={{ marginTop: 4 }}>
                    <summary>full before/after vector components ({rotation.before_vector?.length ?? 0})</summary>
                    <div className="small mono" style={{ maxHeight: 130, overflow: "auto" }}>
                      {Array.from({ length: Number(rotation.before_vector?.length ?? 0) }, (_, i) => (
                        <span key={i} className="pill mono small" style={{ marginRight: 3, marginBottom: 2 }}>d{i}: {fmtCell(rotation.before_vector?.[i], 4)} → {fmtCell(rotation.after_vector?.[i], 4)}</span>
                      ))}
                    </div>
                  </details>
                </div>
              </div>
            </Card>

            <Card
              title="Unit circle & before/after vectors"
              info="rope"
              hint={dragging ? "dragging position override…" : "drag the handle to set the selected token's position override"}
            >
              <div className="row" style={{ gap: 14, alignItems: "flex-start", flexWrap: "wrap" }}>
                <div className="col" style={{ gap: 4 }}>
                  <div className="label">unit circle (normalized pair) · draggable</div>
                  <svg
                    ref={dragSvgRef}
                    width={260}
                    height={260}
                    viewBox="0 0 260 260"
                    data-testid="position-unit-circle"
                    role="img"
                    aria-label="Draggable unit circle showing pre and post pair vectors"
                    style={{ touchAction: "none", cursor: canDrag ? (dragging ? "grabbing" : "grab") : "not-allowed", background: "var(--surface-2)", borderRadius: 8, border: "1px solid var(--border)" }}
                    onPointerDown={beginDrag}
                    onPointerMove={moveDrag}
                    onPointerUp={endDrag}
                    onPointerCancel={endDrag}
                  >
                    <line x1={20} y1={cy} x2={240} y2={cy} stroke="var(--border)" strokeWidth={1} />
                    <line x1={cx} y1={20} x2={cx} y2={240} stroke="var(--border)" strokeWidth={1} />
                    <circle cx={cx} cy={cy} r={R} fill="none" stroke="var(--border)" strokeWidth={1.5} />
                    <circle cx={cx} cy={cy} r={2} fill="var(--text-3)" />
                    <text x={cx + 4} y={cy - R - 4} fontSize={9} fill="var(--text-3)">d{selInfo.dims?.[0]}</text>
                    <text x={cx + R + 4} y={cy - 4} fontSize={9} fill="var(--text-3)">d{selInfo.dims?.[1]}</text>
                    {arrowLine(cx, cy, preEnd.x, preEnd.y, "#2f6fd6", 2.4)}
                    <circle cx={preEnd.x} cy={preEnd.y} r={4} fill="#2f6fd6" data-testid="position-pre-vec-dot" />
                    {arrowLine(cx, cy, derivedEnd.x, derivedEnd.y, "#1c9c74", 1.5, "4 3")}
                    {arrowLine(cx, cy, postEnd.x, postEnd.y, "#e07a1f", 2.6)}
                    <circle cx={postEnd.x} cy={postEnd.y} r={6} fill="#e07a1f" stroke="#fff" strokeWidth={1.5} data-testid="position-post-vec-dot" />
                    <circle
                      cx={postEnd.x}
                      cy={postEnd.y}
                      r={11}
                      fill="transparent"
                      stroke={canDrag ? "#e07a1f" : "var(--border)"}
                      strokeWidth={1.2}
                      strokeDasharray={canDrag ? undefined : "2 2"}
                      data-testid="position-circle-handle"
                    />
                    {posInfo.override_present && (
                      <circle cx={cx} cy={cy} r={R + 5} fill="none" stroke="#e07a1f" strokeWidth={1} strokeDasharray="3 4" opacity={0.6} />
                    )}
                  </svg>
                  <div className="row" style={{ gap: 6, flexWrap: "wrap", fontSize: 11 }}>
                    <span className="pill" style={{ borderColor: "#2f6fd6" }}>pre (blue)</span>
                    <span className="pill" style={{ borderColor: "#e07a1f" }}>post actual (orange)</span>
                    <span className="pill" style={{ borderColor: "#1c9c74" }}>derived post (dashed)</span>
                  </div>
                  <div className="faint small">
                    {freq.enabled?.effective
                      ? "Drag rotates with position; the backend preview updates after each move."
                      : "RoPE is disabled: rotation is identity and dragging is disabled until enabled."}
                  </div>
                </div>
                <div className="col" style={{ gap: 4 }}>
                  <div className="label">pair plane (true magnitudes)</div>
                  <svg width={190} height={190} viewBox="0 0 260 260" data-testid="position-magnitude-plane" role="img" aria-label="Before and after pair vectors with true magnitudes" style={{ background: "var(--surface-2)", borderRadius: 8, border: "1px solid var(--border)" }}>
                    <line x1={20} y1={cy} x2={240} y2={cy} stroke="var(--border)" strokeWidth={1} />
                    <line x1={cx} y1={20} x2={cx} y2={240} stroke="var(--border)" strokeWidth={1} />
                    <circle cx={cx} cy={cy} r={magR} fill="none" stroke="var(--border)" strokeWidth={1} strokeDasharray="3 3" />
                    {arrowLine(cx, cy, magPreEnd.x, magPreEnd.y, "#2f6fd6", 2.4)}
                    {arrowLine(cx, cy, magPostEnd.x, magPostEnd.y, "#e07a1f", 2.4)}
                    <circle cx={magPreEnd.x} cy={magPreEnd.y} r={4} fill="#2f6fd6" />
                    <circle cx={magPostEnd.x} cy={magPostEnd.y} r={4} fill="#e07a1f" />
                  </svg>
                  <div className="faint small mono">
                    ‖pre pair‖ {fmtCell(rotation.pair_pre_norm, 8)}<br />
                    ‖post pair‖ {fmtCell(rotation.pair_post_norm, 8)}<br />
                    norm Δ {fmtCell(rotation.pair_norm_delta, 4)}
                  </div>
                </div>
              </div>
              <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 6 }}>
                <span className="pill">
                  draft position input{" "}
                  <input
                    className="input"
                    style={{ width: 82, padding: "2px 4px" }}
                    data-testid="position-position-value-input"
                    aria-label="Position override value"
                    value={positionValue}
                    disabled={clearPosition}
                    onChange={(e) => { setPositionValue(e.target.value); setEditKind("position"); }}
                  />
                </span>
                <label className="small">
                  <input type="checkbox" data-testid="position-clear-override-checkbox" checked={clearPosition} onChange={(e) => { setClearPosition(e.target.checked); setEditKind("position"); }} /> clear override
                </label>
                <span className="faint small">Drag sets a draft position override and previews it through the backend; Apply commits it to the isolated workspace.</span>
              </div>
            </Card>
          </div>

          <div className="grid2" style={{ gap: 14 }}>
            <Card title="Position × frequency heatmap" info="rope_frequency" hint={`derived · ${heatRows} positions × ${heatCols} pairs · ${heatGrid?.enabled ? "RoPE applied" : "RoPE disabled (identity)"}`}>
              {heatGrid ? (
                <>
                  <div className="row" style={{ gap: 6, flexWrap: "wrap", marginBottom: 6 }}>
                    {(["cos", "sin", "angle_deg"] as const).map((m) => (
                      <button key={m} type="button" className={`btn sm ${heatMetric === m ? "primary" : "ghost"}`} data-testid={`position-heat-metric-${m}`} onClick={() => setHeatMetric(m)}>
                        {m === "angle_deg" ? "angle°" : m}
                      </button>
                    ))}
                    <span className="pill">rows positions {heatGrid.position_start}..{(Number(heatGrid.position_start) + heatRows - 1)}</span>
                    <span className="pill">cols freq pairs {heatCols}</span>
                    <span className="pill">selected freq {selInfo.frequency_index} / pair {selInfo.pair_index}</span>
                  </div>
                  <div className="scroll-x" style={{ overflow: "auto", maxHeight: 430 }}>
                    <div style={{ display: "inline-grid", gridTemplateColumns: `42px repeat(${heatCols}, 15px)`, gap: 1, alignItems: "center" }} data-testid="position-heatmap">
                      <div />
                      {heatGrid.frequency_indices?.map((fi: number, c: number) => (
                        <button
                          key={`f${c}`}
                          type="button"
                          title={`frequency index ${fi} · pair ${c} · wavelength ${fmtCell(heatGrid.wavelengths?.[c], 3)} tokens`}
                          onClick={() => setFreqInput(String(fi))}
                          style={{ border: "none", background: "transparent", color: c === heatSelectedCol ? "var(--accent)" : "var(--text-3)", fontSize: 8, padding: 0, cursor: "pointer", fontWeight: c === heatSelectedCol ? 700 : 400 }}
                        >
                          {fi}
                        </button>
                      ))}
                      {Array.from({ length: heatRows }, (_, r) => (
                        <React.Fragment key={`r${r}`}>
                          <span style={{ fontSize: 8.5, color: r === heatSelectedRow ? "var(--accent)" : "var(--text-3)", textAlign: "right", paddingRight: 3, fontWeight: r === heatSelectedRow ? 700 : 400 }}>
                            {heatGrid.positions?.[r]}
                          </span>
                          {Array.from({ length: heatCols }, (_, c) => {
                            const val = cellValue(r, c);
                            const isSel = r === heatSelectedRow && c === heatSelectedCol;
                            const bg = selectedHeatMetric === "angle_deg" ? angleColor(val) : heatColor(val);
                            const ang = heatGrid.angles_deg?.[r]?.[c];
                            const cosv = heatGrid.cos?.[r]?.[c];
                            const sinv = heatGrid.sin?.[r]?.[c];
                            return (
                              <button
                                key={`c${c}`}
                                type="button"
                                title={`position ${heatGrid.positions?.[r]} · freq ${heatGrid.frequency_indices?.[c]} (pair ${c})\nangle ${fmtCell(ang, 5)}° · cos ${fmtCell(cosv, 6)} · sin ${fmtCell(sinv, 6)} · wavelength ${fmtCell(heatGrid.wavelengths?.[c], 3)} tok`}
                                onClick={() => setFreqInput(String(heatGrid.frequency_indices?.[c] ?? c))}
                                data-testid={isSel ? "position-heatmap-selected-cell" : undefined}
                                style={{
                                  width: 15, height: 13, padding: 0, border: isSel ? "2px solid var(--text)" : "1px solid rgba(0,0,0,0.08)",
                                  borderRadius: 2, background: bg, cursor: "pointer",
                                  boxShadow: isSel ? "0 0 0 1px var(--accent)" : undefined,
                                }}
                              />
                            );
                          })}
                        </React.Fragment>
                      ))}
                    </div>
                  </div>
                  <div className="faint small" style={{ marginTop: 4 }}>
                    {heatGrid.labels?.grid}. {heatGrid.labels?.angle}. Click a column header or cell to select that frequency index; cell color is {selectedHeatMetric === "angle_deg" ? "angle hue" : "diverging blue (−1) → orange (+1)"}.
                  </div>
                </>
              ) : (
                <span className="faint">Heatmap unavailable.</span>
              )}
            </Card>

            <Card title="Dot contribution, head map & cache source" info="rope" hint={dot ? `${selInfo.projection_label} head ${selInfo.head} → kv ${selInfo.kv_head} · pair [${selInfo.dims?.join(", ")}]` : ""}>
              {dot ? (
                <div className="col" style={{ gap: 6 }}>
                  <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="position-dot-summary">
                    <StatPill label="Q token">{dot.query_token}</StatPill>
                    <StatPill label="K token">{dot.key_token}</StatPill>
                    <StatPill label="pair dot">{fmtCell(dot.pair_dot, 9)}</StatPill>
                    <StatPill label="pre-rot dot ref">{fmtCell(dot.pair_dot_pre_rotation, 9)}</StatPill>
                    <StatPill label="total dot">{fmtCell(dot.total_dot, 9)}</StatPill>
                    <StatPill label="pair share">{fmtCell(dot.pair_share_of_total_dot, 6)}</StatPill>
                    <StatPill label="pair score">{fmtCell(dot.scaled?.pair_score, 9)}</StatPill>
                    <StatPill label="total score">{fmtCell(dot.scaled?.total_score, 9)}</StatPill>
                    <StatPill label="rel pos">{fmtCell(dot.relative_position, 6)}</StatPill>
                    <StatPill label="rel angle">{fmtAngleRad(dot.relative_angle_rad)}</StatPill>
                  </div>
                  <div className="small mono">
                    Q pair [{fmtCell(dot.query_pair_post?.[0], 8)}, {fmtCell(dot.query_pair_post?.[1], 8)}] · K pair [{fmtCell(dot.key_pair_post?.[0], 8)}, {fmtCell(dot.key_pair_post?.[1], 8)}]
                  </div>
                  <div className="small">
                    <b>head map:</b> {data.head_mapping?.mapping_kind} · selected query head {selInfo.head} → kv head {selInfo.kv_head} · group query heads [{selInfo.group_query_heads?.join(", ")}] · pre/post positional QK values captured from authoritative forward.
                  </div>
                  <div className="small">
                    <b>partner key cache source:</b>{" "}
                    <span className={`pill ${dot.key_cache_source?.cached ? "ok" : "warn"}`}>{dot.key_cache_source?.kind}</span>{" "}
                    <span className="pill">cached {String(dot.key_cache_source?.cached)}</span>
                    <span className="pill">matches candidate recompute {String(dot.key_cache_source?.matches_recomputed)}</span>
                    <span className="pill">live cache disabled for candidate values</span>
                    <span className="faint"> · {dot.key_cache_source?.source_label}</span>
                  </div>
                  <div className="faint small">{dot.labels?.actual} {dot.labels?.cache}</div>
                </div>
              ) : (
                <span className="faint">Dot contribution unavailable.</span>
              )}
            </Card>
          </div>

          <div className="grid2" style={{ gap: 14 }}>
            <Card title="Edit positions & RoPE (isolated workspace)" info="rope" hint={`workspace rev ${workspaceRev} · ${entries.length} virtual edit(s)`}>
              <div className="row" style={{ gap: 7, flexWrap: "wrap", alignItems: "flex-end" }} data-testid="position-edit-controls">
                <label className="small">
                  edit{" "}
                  <select className="input" data-testid="position-edit-kind" aria-label="Position edit kind" value={editKind} onChange={(e) => setEditKind(e.target.value as EditKind)}>
                    <option value="position">position override (selected token)</option>
                    <option value="pos_offset">absolute pos_offset</option>
                    <option value="rope_scale">frequency scaling rope_scale</option>
                    <option value="rope_theta">RoPE base theta</option>
                    <option value="use_rope">RoPE enabled state</option>
                  </select>
                </label>
                {editKind === "position" && (
                  <>
                    <label className="small">
                      value{" "}
                      <input className="input" style={{ width: 84 }} data-testid="position-edit-value" aria-label="Position value" value={positionValue} disabled={clearPosition} onChange={(e) => setPositionValue(e.target.value)} />
                    </label>
                    <label className="small">
                      <input type="checkbox" data-testid="position-edit-clear" checked={clearPosition} onChange={(e) => setClearPosition(e.target.checked)} /> clear
                    </label>
                  </>
                )}
                {editKind === "pos_offset" && (
                  <label className="small">
                    offset{" "}
                    <input className="input" style={{ width: 70 }} data-testid="position-edit-offset" aria-label="Position offset" value={offsetInput} onChange={(e) => setOffsetInput(e.target.value)} />
                  </label>
                )}
                {editKind === "rope_scale" && (
                  <label className="small">
                    rope_scale{" "}
                    <input className="input" style={{ width: 82 }} data-testid="position-edit-scale" aria-label="Frequency scaling" value={scaleInput} onChange={(e) => setScaleInput(e.target.value)} />
                  </label>
                )}
                {editKind === "rope_theta" && (
                  <label className="small">
                    base θ{" "}
                    <input className="input" style={{ width: 90 }} data-testid="position-edit-theta" aria-label="RoPE base theta" value={thetaInput} onChange={(e) => setThetaInput(e.target.value)} />
                  </label>
                )}
                {editKind === "use_rope" && (
                  <label className="small">
                    enabled{" "}
                    <select className="input" data-testid="position-edit-enabled" aria-label="RoPE enabled" value={enabledInput} onChange={(e) => setEnabledInput(e.target.value as any)}>
                      <option value="true">enabled</option>
                      <option value="false">disabled (identity)</option>
                    </select>
                  </label>
                )}
                <button type="button" className="btn sm primary" data-testid="position-preview-btn" disabled={previewLoading || busy || staleInspect || (mode === "control" && !controlPausedReady)} onClick={() => void previewEdit()}>
                  {previewLoading ? "Previewing…" : "Preview edit"}
                </button>
                <button type="button" className="btn sm" data-testid="position-apply-btn" disabled={busy || !preview?.edit || staleInspect || (mode === "control" && !controlPausedReady)} onClick={() => void runCommand("edit")}>Apply isolated</button>
                <button type="button" className="btn sm" data-testid="position-undo-btn" disabled={busy || !entries.length} onClick={() => void runCommand("undo")}>Undo</button>
                <button type="button" className="btn sm" data-testid="position-reset-btn" disabled={busy || !entries.length} onClick={() => void runCommand("reset")}>Reset</button>
              </div>
              <div className="faint small" style={{ marginTop: 5 }}>
                Position edits target token #{selInfo.token} (uid {posInfo.uid}). Virtual edits never mutate the live session/model/cache; candidate captures recompute fresh and never mix stale keys.
              </div>
              {previewError && <div className="dbg-alert dbg-alert-error" role="alert" data-testid="position-preview-error"><strong>Preview rejected</strong><span>{previewError}</span></div>}
              {error && <div className="dbg-alert dbg-alert-error" role="alert" data-testid="position-command-error"><strong>Command rejected</strong><span>{error}</span></div>}
              {notice && <div className="dbg-alert" role="status" data-testid="position-notice">{notice}</div>}
              {preview && (
                <div className="col" style={{ gap: 6, marginTop: 8 }} data-testid="position-preview-result">
                  <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                    <span className="pill accent">{preview.edit?.label || preview.change?.label}</span>
                    <StatPill label="position">{fmtCell(preview.diff?.position?.before, 8)} → {fmtCell(preview.diff?.position?.after, 8)}</StatPill>
                    <StatPill label="angle Δ">{fmtCell(preview.diff?.angle_rad?.delta, 8)}</StatPill>
                    <StatPill label="pair dot">{fmtCell(preview.diff?.pair_dot?.before, 8)} → {fmtCell(preview.diff?.pair_dot?.after, 8)}</StatPill>
                    <StatPill label="pair dot Δ">{fmtCell(preview.diff?.pair_dot?.delta, 8)}</StatPill>
                    <span className={`pill ${preview.diff?.matches_actual_after ? "ok" : "danger"}`}>derived rotation {preview.diff?.matches_actual_after ? "matches capture" : "mismatch"}</span>
                    <span className={`pill ${preview.diff?.norm_preserved_after ? "ok" : "warn"}`}>norm preserved {String(preview.diff?.norm_preserved_after)}</span>
                    {preview.rotation?.is_identity && <span className="pill ok">identity rotation</span>}
                  </div>
                  <div className="small">
                    <b>cache regeneration:</b>{" "}
                    <span className={`pill ${preview.cache_regeneration?.requires_regeneration ? "warn" : "ok"}`}>
                      {preview.cache_regeneration?.requires_regeneration ? `${preview.cache_regeneration.regenerate_count} key(s) require regeneration` : "no cached keys require regeneration"}
                    </span>{" "}
                    config changed {String(preview.cache_regeneration?.config_changed)} · position changes {preview.cache_regeneration?.position_change_count} · {preview.cache_regeneration?.policy}
                  </div>
                  <div className="faint small">
                    before position source {preview.before?.position?.position_source} · before angle {fmtCell(preview.before?.frequency?.angle_rad, 8)} → after {fmtCell(preview.after?.frequency?.angle_rad, 8)} · before identity {String(preview.before?.rotation?.is_identity)} → after {String(preview.after?.rotation?.is_identity)}
                  </div>
                  <div className="faint small">{preview.labels?.revision_binding}</div>
                </div>
              )}
              {entries.length > 0 && (
                <div className="small" style={{ marginTop: 6 }}>
                  <b>isolated workspace edits:</b>{" "}
                  {entries.map((e) => <span key={e.id} className="pill" style={{ marginRight: 4 }}>{e.label}</span>)}
                </div>
              )}
            </Card>

            <Card title="Cached keys & stale-key prevention" info="rope" hint={regen ? `${regen.regenerate_count} regenerate · ${regen.unchanged_valid_entries ?? 0} unchanged · live cache v${bind.cache_version ?? "?"}` : ""}>
              {regen ? (
                <div className="col" style={{ gap: 6 }} data-testid="position-cache-regen">
                  <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                    <span className={`pill ${regen.requires_regeneration ? "warn" : "ok"}`} data-testid="position-regen-pill">
                      {regen.requires_regeneration ? "regeneration required" : "no regeneration required"}
                    </span>
                    <StatPill label="regen count">{regen.regenerate_count}</StatPill>
                    <StatPill label="evict">{regen.evict_count}</StatPill>
                    <StatPill label="valid entries">{regen.valid_cache_entries}</StatPill>
                    <StatPill label="stale live entries">{regen.stale_entries_live}</StatPill>
                    <StatPill label="uncached tokens">{regen.uncached_token_count}</StatPill>
                    <StatPill label="config changed">{String(regen.config_changed)}</StatPill>
                    <StatPill label="position changes">{regen.position_change_count}</StatPill>
                    <span className="pill accent">candidate never reads live cache</span>
                  </div>
                  <div className="small">{regen.policy}</div>
                  <div className="faint small">{regen.labels?.cache_source} {regen.labels?.default}</div>
                  {regen.selected_key && (
                    <div className="small" data-testid="position-selected-key-cache">
                      <b>selected partner key:</b> token {regen.selected_key.token_index} · kv head {regen.selected_key.kv_head} · kind {regen.selected_key.kind} · cached {String(regen.selected_key.cached)} · live matches candidate {String(regen.selected_key.live_cache_matches_candidate)} · requires regeneration {String(regen.selected_key.requires_regeneration)} · {regen.selected_key.note}
                      <span className="faint"> · cached pair {JSON.stringify(regen.selected_key.cache_pair_values)} · candidate uses live cache {String(regen.selected_key.candidate_uses_live_cache)}</span>
                    </div>
                  )}
                  {regen.knob_changes && Object.keys(regen.knob_changes).length > 0 && (
                    <div className="small">
                      <b>knob changes:</b>{" "}
                      {Object.entries(regen.knob_changes).map(([k, v]: any) => (
                        <span key={k} className="pill" style={{ marginRight: 4 }}>{k}: {String(v.live)} → {String(v.workspace)}</span>
                      ))}
                    </div>
                  )}
                  {regen.position_changes?.length > 0 && (
                    <div className="small">
                      <b>position changes:</b>{" "}
                      {regen.position_changes.slice(0, 12).map((pc: AnyObj) => (
                        <span key={pc.token_index} className="pill" style={{ marginRight: 4 }}>#{pc.token_index} {fmtCell(pc.live_position, 4)} → {fmtCell(pc.candidate_position, 4)}</span>
                      ))}
                    </div>
                  )}
                  {regen.to_regenerate?.length > 0 && (
                    <div className="scroll-x" style={{ maxHeight: 190, overflow: "auto" }}>
                      <table className="table small" data-testid="position-regen-table">
                        <thead><tr><th>cache idx</th><th>token</th><th>uid</th><th>cached pos</th><th>candidate pos</th><th>reasons</th></tr></thead>
                        <tbody>
                          {regen.to_regenerate.slice(0, 80).map((e: AnyObj) => (
                            <tr key={e.cache_index} data-testid="position-regen-row">
                              <td className="num">{e.cache_index}</td>
                              <td className="num">{e.token_index ?? "—"}</td>
                              <td className="num">{e.uid}</td>
                              <td className="num">{fmtCell(e.cached_position, 5)}</td>
                              <td className="num">{fmtCell(e.candidate_position, 5)}</td>
                              <td className="mono">{e.reasons?.join(", ")}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                  {regen.to_regenerate?.length === 0 && regen.entries?.length > 0 && (
                    <div className="faint small">All {regen.entries.length} live cache entries match the candidate positions and RoPE knobs; {regen.unchanged_valid_entries} valid entries need no regeneration.</div>
                  )}
                </div>
              ) : (
                <span className="faint">Cache regeneration unavailable.</span>
              )}
            </Card>
          </div>

          {compareOn && (
            <Card title="Common shift vs relative displacement" info="rope" hint={shift ? `common +${shift.common_shift_tokens} tokens · relative +${shift.relative_displacement_tokens} token(s)` : "capturing shifted candidates…"}>
              {shift ? (
                <div className="col" style={{ gap: 6 }} data-testid="position-shift-comparison">
                  <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                    <span className={`pill ${shift.checks?.shared_offset_invariant ? "ok" : "warn"}`} data-testid="position-shift-invariant">
                      shared offset invariant: {String(shift.checks?.shared_offset_invariant)}
                    </span>
                    <span className={`pill ${shift.checks?.relative_displacement_changes_dot ? "ok" : shift.checks?.relative_displacement_changes_dot === false ? "warn" : ""}`} data-testid="position-relative-changes">
                      relative displacement changes dot: {String(shift.checks?.relative_displacement_changes_dot)}
                    </span>
                    <span className={`pill ${shift.checks?.norms_preserved ? "ok" : "warn"}`}>norms preserved: {String(shift.checks?.norms_preserved)}</span>
                    <span className="pill">common angles changed: {String(shift.checks?.angles_change_under_common_shift)}</span>
                    <span className="pill">relative angle preserved: {String(shift.checks?.relative_angle_preserved_under_common_shift)}</span>
                    <span className="pill">tolerance {JSON.stringify(shift.tolerance)}</span>
                  </div>
                  <div className="scroll-x"><table className="table small">
                    <thead><tr><th>case</th><th>query pos</th><th>key pos</th><th>relative pos</th><th>query angle</th><th>relative angle</th><th>pair dot</th><th>Δ pair dot</th><th>q norm → k norm</th></tr></thead>
                    <tbody>
                      <tr>
                        <td>baseline</td>
                        <td className="num">{fmtCell(shift.baseline?.query_position, 6)}</td>
                        <td className="num">{fmtCell(shift.baseline?.key_position, 6)}</td>
                        <td className="num">{fmtCell(shift.baseline?.relative_position, 6)}</td>
                        <td className="num">{fmtCell(shift.baseline?.query_angle_rad, 8)}</td>
                        <td className="num">{fmtCell(shift.baseline?.relative_angle_rad, 8)}</td>
                        <td className="num">{fmtCell(shift.baseline?.pair_dot, 9)}</td>
                        <td className="num">0</td>
                        <td className="num">{fmtCell(shift.baseline?.q_pair_norm, 6)} → {fmtCell(shift.baseline?.k_pair_norm, 6)}</td>
                      </tr>
                      <tr>
                        <td>common shift +{shift.common_shift_tokens}</td>
                        <td className="num">{fmtCell(shift.common_shift?.query_position, 6)}</td>
                        <td className="num">{fmtCell(shift.common_shift?.key_position, 6)}</td>
                        <td className="num">{fmtCell(shift.common_shift?.relative_position, 6)}</td>
                        <td className="num">{fmtCell(shift.common_shift?.query_angle_rad, 8)}</td>
                        <td className="num">{fmtCell(shift.common_shift?.relative_angle_rad, 8)}</td>
                        <td className="num">{fmtCell(shift.common_shift?.pair_dot, 9)}</td>
                        <td className="num">{fmtCell(shift.common_shift?.delta_pair_dot, 9)}</td>
                        <td className="num">{fmtCell(shift.common_shift?.q_pair_norm, 6)} → {fmtCell(shift.common_shift?.k_pair_norm, 6)}</td>
                      </tr>
                      <tr>
                        <td>relative displacement +{shift.relative_displacement_tokens}</td>
                        <td className="num">{fmtCell(shift.relative_displacement?.query_position, 6)}</td>
                        <td className="num">{fmtCell(shift.relative_displacement?.key_position, 6)}</td>
                        <td className="num">{fmtCell(shift.relative_displacement?.relative_position, 6)}</td>
                        <td className="num">{fmtCell(shift.relative_displacement?.query_angle_rad, 8)}</td>
                        <td className="num">{fmtCell(shift.relative_displacement?.relative_angle_rad, 8)}</td>
                        <td className="num">{fmtCell(shift.relative_displacement?.pair_dot, 9)}</td>
                        <td className="num">{fmtCell(shift.relative_displacement?.delta_pair_dot, 9)}</td>
                        <td className="num">{fmtCell(shift.relative_displacement?.q_pair_norm, 6)} → {fmtCell(shift.relative_displacement?.k_pair_norm, 6)}</td>
                      </tr>
                    </tbody>
                  </table></div>
                  <div className="faint small">{shift.common_shift?.explanation} {shift.relative_displacement?.explanation} {shift.labels?.source}</div>
                  {shift.warnings?.length > 0 && shift.warnings.map((w: string, i: number) => <div key={i} className="dbg-alert dbg-alert-info" role="status">{w}</div>)}
                </div>
              ) : (
                <span className="faint">Enable compare shift to run isolated shifted captures.</span>
              )}
            </Card>
          )}

          <Card title="Pairing layout, partial rotary & model policy" info="rope" hint={policy ? `${policy.rotary_dim}/${policy.d_head} dims rotated · ${policy.pair_count} pairs` : ""}>
            <div className="grid2" style={{ gap: 12 }}>
              <div className="col" style={{ gap: 4 }}>
                <div className="small">
                  <b>Pairing convention:</b> {policy?.convention_label} <span className="pill">{policy?.convention}</span>{" "}
                  <span className={`pill ${policy?.pairing_verified ? "ok" : "danger"}`}>probed/verified {String(policy?.pairing_verified)}</span>
                </div>
                <div className="small">
                  <b>Orientation:</b> {policy?.orientation_label}
                </div>
                <div className="small">
                  <b>Partial rotary:</b>{" "}
                  <span className={`pill ${partial?.partial ? "warn" : "ok"}`}>{partial?.rotary_dim ?? "—"} of {partial?.d_head ?? "—"} dims rotated</span>{" "}
                  <span className="pill">partial {String(partial?.partial)}</span>{" "}
                  <span className="pill">pair dims [{partial?.rotated_dims?.length ? `${partial.rotated_dims[0]}..${partial.rotated_dims[partial.rotated_dims.length - 1]}` : "—"}]</span>{" "}
                  <span className="pill">pass-through dims {partial?.pass_through_dims?.length ? JSON.stringify(partial.pass_through_dims) : "none"}</span>
                  <span className="faint"> · {partial?.note}</span>
                </div>
                <div className="small">
                  <b>Actual pair layout ({policy?.pair_count} pairs):</b>{" "}
                  {(policy?.pairs || []).slice(0, 8).map((p: AnyObj) => (
                    <span key={p.pair_index} className="pill mono small" style={{ marginRight: 3, marginBottom: 2 }}>freq {p.frequency_index}: d{p.dims?.[0]}↔d{p.dims?.[1]} ({p.x0_to_d1 > 0 ? "+" : "−"}/{p.x1_to_d0 > 0 ? "+" : "−"})</span>
                  ))}
                  {(policy?.pairs?.length ?? 0) > 8 && <span className="faint">… {(policy?.pairs?.length ?? 0) - 8} more</span>}
                </div>
                <div className="small">
                  <b>Requested config policy:</b> {JSON.stringify(policy?.requested_policy)}
                </div>
              </div>
              <div className="col" style={{ gap: 4 }}>
                <div className="small">
                  <b>Supported knobs:</b> {(policy?.supported_knobs || []).join(", ") || "none"} · missing: {(policy?.missing_knobs || []).join(", ") || "none"}
                </div>
                <div className="small">
                  <b>Unsupported model policies:</b>{" "}
                  {(policy?.unsupported_policies?.length ?? 0) === 0 ? (
                    <span className="pill ok">none — actual probed layout fully supported</span>
                  ) : (
                    (policy?.unsupported_policies || []).map((u: AnyObj, i: number) => (
                      <div key={i} className="dbg-alert dbg-alert-warn" role="status" style={{ marginTop: 4 }}>
                        <span className="pill warn">{u.code}</span> <span className="small">{u.detail}</span>
                      </div>
                    ))
                  )}
                </div>
                <div className="faint small">{policy?.labels?.pairing} {policy?.labels?.policies} {policy?.labels?.partial}</div>
              </div>
            </div>
          </Card>

          {warnings.length > 0 && (
            <div className="col" style={{ gap: 5 }}>
              {warnings.map((w, i) => (
                <div key={i} className="dbg-alert dbg-alert-info" role="status" data-testid="position-warning">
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
