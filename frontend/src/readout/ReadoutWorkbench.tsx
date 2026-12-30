import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card } from "../components/ui";
import { controlApi } from "../control";
import { refreshStatus } from "../debug/controller";

type Mode = "v1" | "control";
type AnyObj = Record<string, any>;
type EditKind = "hidden" | "output_coeff" | "logit_bias";
type HiddenAnchor = "final" | "raw_final" | "resid_post" | "resid_mid" | "resid_pre" | "embed";
type EditMode = "set" | "add" | "rescale" | "clamp" | "zero" | "patch";

let readoutCmdSeq = 0;
function newCmd(prefix: string): string {
  readoutCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${readoutCmdSeq.toString(36)}`.slice(0, 100);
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

function parseIntList(raw: string, allowEmpty = false): number[] | null {
  const parts = raw.split(",").map((x) => x.trim()).filter((x) => x.length > 0);
  if (!parts.length) return allowEmpty ? [] : null;
  const out: number[] = [];
  for (const p of parts) {
    if (!/^-?\d+$/.test(p)) return null;
    const n = Number(p);
    if (!Number.isSafeInteger(n) || n < 0) return null;
    if (!out.includes(n)) out.push(n);
  }
  return out;
}

function parseNumList(raw: string): number[] | null {
  const parts = raw.split(",").map((x) => x.trim()).filter((x) => x.length > 0);
  if (!parts.length) return null;
  const out: number[] = [];
  for (const p of parts) {
    const n = Number(p);
    if (!Number.isFinite(n)) return null;
    out.push(n);
  }
  return out;
}

function fmtCell(v: any, digits = 6): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "string") return v === "-inf" ? "−∞" : v === "inf" ? "+∞" : v;
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v !== "number") return String(v);
  if (Number.isNaN(v)) return "NaN";
  if (!Number.isFinite(v)) return v > 0 ? "∞" : "−∞";
  if (Object.is(v, -0)) return "-0";
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return v.toExponential(Math.max(1, digits - 1));
  return String(Number(v.toPrecision(digits)));
}

function pctVal(v: any): string {
  const n = Number(v);
  if (!Number.isFinite(n)) return fmtCell(v, 4);
  if (n === 0) return "0%";
  if (Math.abs(n) < 1e-4) return `${(n * 100).toExponential(2)}%`;
  return `${(n * 100).toFixed(Math.abs(n) < 0.01 ? 3 : 2)}%`;
}

function StatPill({ label, children, title }: { label: string; children: React.ReactNode; title?: string }) {
  return (
    <span className="pill" title={title || label}>
      <span className="faint">{label} </span>
      <b className="num">{children}</b>
    </span>
  );
}

function TokLabel({ row }: { row: AnyObj | null | undefined }) {
  if (!row) return <span className="faint">—</span>;
  return (
    <span>
      <span className="chip-tok" title={`token id ${row.id} · piece ${row.piece ?? "—"}`}>{fmtCell(row.text ?? row.label, 30)}</span>
      <span className="faint small"> #{row.id}</span>
      {row.label_duplicate && (
        <span className="pill warn" title={`decoded label collides with ${row.label_duplicate_count} token IDs (sample: ${(row.label_duplicate_ids_sample || []).join(", ")}); token ID is identity`}>
          dup label ×{row.label_duplicate_count}
        </span>
      )}
    </span>
  );
}

function KindPill({ kind }: { kind: string }) {
  return <span className={`pill ${kind === "final" ? "ok" : "warn"}`}>{kind === "final" ? "final output" : "intermediate probe"}</span>;
}

function lensBg(prob: any, maxProb: number): React.CSSProperties {
  const n = Number(prob);
  if (!Number.isFinite(n)) return {};
  const t = Math.max(0, Math.min(1, n / Math.max(maxProb, 1e-9)));
  return {
    background: `rgba(45, 85, 200, ${Math.round((0.05 + 0.72 * Math.sqrt(t)) * 100) / 100})`,
    color: t > 0.55 ? "#fff" : undefined,
  };
}

export function ReadoutWorkbench({ mode, compact = false }: { mode: Mode; compact?: boolean }) {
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

  const [tokenInput, setTokenInput] = useState(String(initial.token));
  const tokenTouched = useRef(false);
  const [slotInput, setSlotInput] = useState("0");
  const [sublayer, setSublayer] = useState<"pre" | "mid" | "post">("post");
  const [coordInput, setCoordInput] = useState("0");
  const [pinsInput, setPinsInput] = useState("");
  const [focusInput, setFocusInput] = useState("");
  const [topKInput, setTopKInput] = useState("8");
  const [tokenStartInput, setTokenStartInput] = useState("");
  const [tokenLimitInput, setTokenLimitInput] = useState("10");
  const [lensOffsetInput, setLensOffsetInput] = useState("0");
  const [lensLimitInput, setLensLimitInput] = useState("8");
  const [depthOffsetInput, setDepthOffsetInput] = useState("0");
  const [depthLimitInput, setDepthLimitInput] = useState("48");
  const [hiddenLimitInput, setHiddenLimitInput] = useState("16");
  const [termLimitInput, setTermLimitInput] = useState("12");
  const [vectorLimitInput, setVectorLimitInput] = useState("12");
  const [refreshNonce, setRefreshNonce] = useState(0);

  const [inspectData, setInspectData] = useState<AnyObj | null>(null);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [workspace, setWorkspace] = useState<AnyObj | null>(null);
  const reqSeqRef = useRef(0);

  // Edit form
  const [editKind, setEditKind] = useState<EditKind>("hidden");
  const [editAnchor, setEditAnchor] = useState<HiddenAnchor>("final");
  const [editSlot, setEditSlot] = useState("0");
  const [editRow, setEditRow] = useState(String(initial.token));
  const [editCoords, setEditCoords] = useState("0");
  const [editVocab, setEditVocab] = useState("0");
  const [editMode, setEditMode] = useState<EditMode>("set");
  const [editValue, setEditValue] = useState("1");
  const [editMin, setEditMin] = useState("-1");
  const [editMax, setEditMax] = useState("1");
  const [editPatchValues, setEditPatchValues] = useState("");
  const [preview, setPreview] = useState<AnyObj | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const previewSeqRef = useRef(0);
  const previewAbortRef = useRef<AbortController | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Keep token selection synced with the lab selection only when the user has not typed a row.
  useEffect(() => {
    if (tokenTouched.current) return;
    const n = labState?.tokens?.length ?? 0;
    if (!n) return;
    const sp = useLab.getState().selPos;
    const token = sp != null && sp >= 0 && sp < n ? sp : Math.max(0, n - 1);
    setTokenInput(String(token));
  }, [labState?.revision, labState?.tokens?.length]);

  const controlReady = mode !== "control" || (!!snap && !!cap && !ownershipLost);
  const controlPausedReady =
    controlReady && !!snap && (snap.state === "ready" || snap.state === "paused") && !snap.closed;
  const steppingHeld =
    mode === "control" && !!snap && (pendingBusy || snap.state === "running" || snap.state === "pause_requested");

  const activeWorkspace = workspace ?? (mode === "control" ? snap?.readout ?? null : null) ?? inspectData?.workspace ?? null;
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
    const token = strictInt(tokenInput);
    if (token == null || token < 0) return { error: "token row must be a non-negative integer" };
    const slot = strictInt(slotInput);
    if (slot == null || slot < 0) return { error: "layer slot must be a non-negative integer" };
    const coord = strictInt(coordInput);
    if (coord == null || coord < 0) return { error: "hidden coord must be a non-negative integer" };
    const topK = strictInt(topKInput);
    if (topK == null || topK < 1) return { error: "top_k must be a positive integer" };
    const tokenLimit = strictInt(tokenLimitInput);
    if (tokenLimit == null || tokenLimit < 1) return { error: "token_limit must be a positive integer" };
    const lensOffset = strictInt(lensOffsetInput);
    if (lensOffset == null || lensOffset < 0) return { error: "lens_offset must be a non-negative integer" };
    const lensLimit = strictInt(lensLimitInput);
    if (lensLimit == null || lensLimit < 1) return { error: "lens_limit must be a positive integer" };
    const depthOffset = strictInt(depthOffsetInput);
    if (depthOffset == null || depthOffset < 0) return { error: "depth_offset must be a non-negative integer" };
    const depthLimit = strictInt(depthLimitInput);
    if (depthLimit == null || depthLimit < 1) return { error: "depth_limit must be a positive integer" };
    const hiddenLimit = strictInt(hiddenLimitInput);
    if (hiddenLimit == null || hiddenLimit < 1) return { error: "hidden_limit must be a positive integer" };
    const termLimit = strictInt(termLimitInput);
    if (termLimit == null || termLimit < 1) return { error: "term_limit must be a positive integer" };
    const vectorLimit = strictInt(vectorLimitInput);
    if (vectorLimit == null || vectorLimit < 1) return { error: "vector_limit must be a positive integer" };
    const pins = parseIntList(pinsInput, true);
    if (!pins) return { error: "pinned token IDs must be comma-separated non-negative integers" };
    const sel: AnyObj = {
      token, slot, sublayer, coord, pins, top_k: topK,
      token_limit: tokenLimit, lens_offset: lensOffset, lens_limit: lensLimit,
      depth_offset: depthOffset, depth_limit: depthLimit, hidden_limit: hiddenLimit,
      term_limit: termLimit, vector_limit: vectorLimit,
    };
    const tokenStart = tokenStartInput.trim() ? strictInt(tokenStartInput) : null;
    if (tokenStartInput.trim() && (tokenStart == null || tokenStart < 0)) return { error: "token_start must be a non-negative integer" };
    if (tokenStart != null) sel.token_start = tokenStart;
    if (focusInput.trim()) {
      const focus = strictInt(focusInput);
      if (focus == null || focus < 0) return { error: "focus token ID must be a non-negative integer" };
      sel.focus_token_id = focus;
    }
    return { sel };
  }, [
    tokenInput, slotInput, sublayer, coordInput, pinsInput, focusInput, topKInput,
    tokenStartInput, tokenLimitInput, lensOffsetInput, lensLimitInput, depthOffsetInput,
    depthLimitInput, hiddenLimitInput, termLimitInput, vectorLimitInput,
  ]);

  const selection = useMemo(() => buildSelection(), [buildSelection]);
  const selKey = JSON.stringify(selection.sel || selection.error || null);

  const lastSelKey = useRef("");
  useEffect(() => {
    if (lastSelKey.current && lastSelKey.current !== selKey) {
      setPreview(null);
      setPreviewError(null);
    }
    lastSelKey.current = selKey;
  }, [selKey]);

  const lastWorkRev = useRef("");
  useEffect(() => {
    if (lastWorkRev.current && lastWorkRev.current !== workRev) {
      setPreview(null);
      setPreviewError(null);
    }
    lastWorkRev.current = workRev;
  }, [workRev]);

  // Authoritative inspect with abort, fresh-binding guard and no stale polling.
  useEffect(() => {
    if (mode === "control" && !snap) {
      setInspectData(null);
      setInspectError("No live control yet: start a control in Debug to inspect the readout.");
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
    if (mode === "control" && !controlPausedReady) {
      setInspectData(null);
      setInspectError(
        snap?.closed
          ? "Control is closed; start a new control to inspect the readout."
          : `Control is ${snap?.state}; pause to inspect the readout and isolated edits.`,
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
          body = await api.post<AnyObj>("/readout/inspect", selection.sel, { signal: ctrl.signal });
        } else {
          body = await controlApi.readoutPreview({
            control_id: snap!.control_id,
            owner_capability: cap!,
            command_id: newCmd("readout-inspect"),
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
        if (body.ok === false) return;
        setInspectData(body);
        if (body.workspace) setWorkspace(body.workspace);
      } catch (e: any) {
        if (cancelled || ctrl.signal.aborted || isAbortError(e) || seq !== reqSeqRef.current) return;
        if (mode === "control" && isTransientControlRace(e)) return;
        setInspectError(errText(e));
      } finally {
        if (!cancelled && seq === reqSeqRef.current) setLoading(false);
      }
    }, mode === "v1" ? 100 : 60);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      ctrl?.abort();
    };
  }, [
    mode, workRev, selKey, selection.error, controlReady, controlPausedReady, steppingHeld, busy,
    cap, snap?.control_id, snap?.revision, snap?.cursor, snap?.state, refreshNonce,
  ]);

  const data = inspectData;
  const sel = data?.selection || {};
  const logits = data?.logits || null;
  const full = logits?.full_vocabulary || null;
  const teacher = logits?.teacher_forced || null;
  const hidden = data?.hidden || null;
  const unembedding = data?.unembedding || null;
  const lens = data?.lens || null;
  const depthProfile = data?.depth_profile || null;
  const direct = data?.direct_contributions || null;
  const validation = data?.validation || null;
  const entries: AnyObj[] = activeWorkspace?.entries || [];
  const warnings: string[] = data?.warnings || [];

  const pickToken = (t: number) => {
    tokenTouched.current = true;
    setTokenInput(String(t));
  };
  const addPin = (id: number) => {
    const cur = parseIntList(pinsInput, true) || [];
    if (!cur.includes(id)) setPinsInput([...cur, id].join(","));
  };
  const removePin = (id: number) => {
    const cur = parseIntList(pinsInput, true) || [];
    setPinsInput(cur.filter((x) => x !== id).join(","));
  };

  const buildEdit = useCallback((): { edit?: AnyObj; error?: string } => {
    const coordsRaw = editCoords.trim();
    let coords: number[] | null = null;
    if (editKind !== "logit_bias") {
      coords = parseIntList(coordsRaw || "0");
      if (!coords || !coords.length) return { error: "coords must be comma-separated non-negative integers" };
    }
    const coordList: number[] = coords || [];
    if (editKind === "hidden") {
      const row = strictInt(editRow);
      if (row == null || row < 0) return { error: "hidden edit row must be a non-negative integer" };
      const edit: AnyObj = { kind: "hidden", anchor: editAnchor, row, coords, mode: editMode };
      if (editAnchor === "resid_pre" || editAnchor === "resid_mid" || editAnchor === "resid_post") {
        const slot = strictInt(editSlot);
        if (slot == null || slot < 0) return { error: "hidden edit slot must be a non-negative integer" };
        edit.slot = slot;
      }
      if (editMode === "set" || editMode === "add") {
        const v = strictNum(editValue);
        if (v == null) return { error: "value must be a finite number" };
        edit.value = v;
      } else if (editMode === "rescale") {
        const f = strictNum(editValue);
        if (f == null) return { error: "factor must be a finite number" };
        edit.factor = f;
      } else if (editMode === "clamp") {
        const lo = strictNum(editMin);
        const hi = strictNum(editMax);
        if (lo == null && hi == null) return { error: "clamp requires min and/or max" };
        if (lo != null) edit.min = lo;
        if (hi != null) edit.max = hi;
      } else if (editMode === "patch") {
        const vals = parseNumList(editPatchValues);
        if (!vals) return { error: "patch values must be comma-separated finite numbers" };
        if (vals.length !== coordList.length) return { error: `patch values count ${vals.length} must equal coords count ${coordList.length}` };
        edit.values = vals;
      }
      return { edit };
    }
    const vid = strictInt(editVocab);
    if (vid == null || vid < 0) return { error: `${editKind === "output_coeff" ? "output coefficient" : "bias"} vocab id must be a non-negative integer` };
    const edit: AnyObj = { kind: editKind, vocab_id: vid, mode: editMode };
    if (editKind === "logit_bias" && editMode === "patch") return { error: "patch mode is unavailable for logit bias edits" };
    if (editKind === "output_coeff") edit.coords = coordList;
    if (editMode === "set" || editMode === "add") {
      const v = strictNum(editValue);
      if (v == null) return { error: "value must be a finite number" };
      edit.value = v;
    } else if (editMode === "rescale") {
      const f = strictNum(editValue);
      if (f == null) return { error: "factor must be a finite number" };
      edit.factor = f;
    } else if (editMode === "clamp") {
      const lo = strictNum(editMin);
      const hi = strictNum(editMax);
      if (lo == null && hi == null) return { error: "clamp requires min and/or max" };
      if (lo != null) edit.min = lo;
      if (hi != null) edit.max = hi;
    } else if (editMode === "patch") {
      const vals = parseNumList(editPatchValues);
      if (!vals) return { error: "patch values must be comma-separated finite numbers" };
      if (vals.length !== (coords || []).length) return { error: `patch values count ${vals.length} must equal coords count ${(coords || []).length}` };
      edit.values = vals;
    }
    return { edit };
  }, [editKind, editAnchor, editRow, editSlot, editCoords, editVocab, editMode, editValue, editMin, editMax, editPatchValues]);

  const previewEdit = useCallback(async (override?: { edit?: AnyObj }) => {
    if (mode === "control" && !controlPausedReady) {
      setPreviewError("Pause the control before previewing readout edits.");
      return;
    }
    if (mode === "control" && steppingHeld) {
      setPreviewError("Stepping in progress: previews are held until the pass settles.");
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
      const built = buildEdit();
      if (built.error || !built.edit) {
        setPreviewError(built.error || "invalid edit");
        return;
      }
      edit = built.edit;
    }
    setPreviewLoading(true);
    setPreviewError(null);
    setError(null);
    setNotice(null);
    previewAbortRef.current?.abort();
    const ctrl = new AbortController();
    previewAbortRef.current = ctrl;
    const seq = ++previewSeqRef.current;
    try {
      const insp: AnyObj = { ...selection.sel };
      let body: AnyObj;
      if (mode === "v1") {
        body = await api.post<AnyObj>("/readout/workspace/preview", {
          op: "preview_edit",
          params: { edit, inspect: insp },
          workspace_id: activeWorkspace?.workspace_id,
          expected_revision: workspaceRev,
          expected_session_revision: sessionRev,
        }, { signal: ctrl.signal });
      } else {
        body = await controlApi.readoutPreview({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd("readout-preview"),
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
    mode, controlPausedReady, steppingHeld, busy, selection, buildEdit,
    activeWorkspace?.workspace_id, workspaceRev, sessionRev, snap?.control_id, snap?.revision, snap?.cursor, cap,
  ]);

  const runCommand = async (op: "edit" | "undo" | "reset") => {
    if (busy) return;
    if (mode === "control" && !controlPausedReady) {
      setError("Pause the control before running readout workspace commands.");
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
      const edit = { ...preview.edit };
      delete edit.id;
      params = { edit, inspect: selection.sel };
    }
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      if (mode === "v1") {
        const body = await api.post<AnyObj>("/readout/workspace/command", {
          command_id: newCmd(`readout-${op}`),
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
        setNotice(`${op} saved in a separate copy · revision ${body.workspace_revision ?? body.workspace?.revision ?? "?"} · live session/cache untouched`);
      } else {
        const body = await controlApi.readoutApply({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd(`readout-${op}`),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op,
          params,
        });
        setPreview(null);
        setPreviewError(null);
        await refreshStatus({ quiet: true, reason: "readout workspace apply" });
        setWorkspace(body.readout_result?.workspace ?? body.readout ?? null);
        setNotice(`${op} committed to isolated readout workspace · rev ${body.readout_result?.workspace_revision ?? body.readout_result?.workspace?.revision ?? body.readout?.revision ?? "?"} · parent control/session/cache untouched`);
      }
      setRefreshNonce((n) => n + 1);
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  };

  const jumpToFocusDepth = () => {
    const idx = Number(sel.focus_depth_index ?? 0);
    const lLim = Number(sel.lens_limit ?? 8) || 8;
    const dLim = Number(sel.depth_limit ?? 48) || 48;
    setLensOffsetInput(String(Math.max(0, idx - Math.floor(lLim / 2))));
    setDepthOffsetInput(String(Math.max(0, idx - Math.floor(dLim / 2))));
  };

  const openLensPage = (dir: -1 | 1) => {
    const total = Number(lens?.depth_rows_total ?? 0);
    const lim = Number(lens?.limit ?? 8) || 8;
    const next = Math.max(0, Math.min(Math.max(0, total - lim), Number(lens?.offset ?? 0) + dir * lim));
    setLensOffsetInput(String(next));
  };
  const openDepthPage = (dir: -1 | 1) => {
    const total = Number(depthProfile?.total ?? 0);
    const lim = Number(depthProfile?.limit ?? 48) || 48;
    const next = Math.max(0, Math.min(Math.max(0, total - lim), Number(depthProfile?.offset ?? 0) + dir * lim));
    setDepthOffsetInput(String(next));
  };

  if (mode === "control" && !snap) {
    return (
      <Card title="Readout · hidden → final norm → output matrix → bias → scale → softmax · v2 workbench" info="logits">
        <p className="faint">
          Start a manual control in Debug to inspect the full readout chain, competing predictions across depth,
          and isolated hidden/output-coefficient/logit-bias edits.
        </p>
      </Card>
    );
  }

  const directTargets: AnyObj[] = direct?.targets || [];
  const directFocus = directTargets.find((t: AnyObj) => Number(t.token_id) === Number(direct?.focus_token_id)) || directTargets[0] || null;
  const previewPred = preview?.prediction || null;
  const previewBefore = preview?.before || null;
  const previewAfter = preview?.after || null;
  const previewCmp = preview?.measured_effect?.logits || null;
  const previewDiff = preview?.measured_effect?.diff || null;

  return (
    <div className="col" style={{ gap: 14 }} data-testid="readout-workbench" data-readout-mode={mode}>
      <Card
        title={compact ? "Readout · predictions across depth & isolated edits" : "Readout trace · hidden rows, full-vocab predictions, lenses & isolated edits"}
        info="logits"
        hint={data ? `bind rev ${bind.session_revision ?? "?"} · cache v${bind.cache_version ?? "?"} · ws rev ${workspaceRev}` : mode === "control" ? "control-bound isolated" : "separate copy · your session stays as it is"}
        actions={
          <span className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <label className="small">
              token{" "}
              <input className="input" style={{ width: 46 }} data-testid="readout-token-input" aria-label="Token row" value={tokenInput} onChange={(e) => { tokenTouched.current = true; setTokenInput(e.target.value); }} />
            </label>
            <label className="small">
              slot{" "}
              <input className="input" style={{ width: 42 }} data-testid="readout-slot-input" aria-label="Layer slot" value={slotInput} onChange={(e) => setSlotInput(e.target.value)} />
            </label>
            <label className="small">
              sublayer{" "}
              <select className="input" data-testid="readout-sublayer-select" aria-label="Layer sublayer" value={sublayer} onChange={(e) => setSublayer(e.target.value as "pre" | "mid" | "post")}>
                <option value="pre">resid_pre</option>
                <option value="mid">resid_mid (after attention)</option>
                <option value="post">resid_post (after MLP)</option>
              </select>
            </label>
            <label className="small">
              coord{" "}
              <input className="input" style={{ width: 44 }} data-testid="readout-coord-input" aria-label="Hidden coordinate" value={coordInput} onChange={(e) => setCoordInput(e.target.value)} />
            </label>
            <label className="small">
              pin IDs{" "}
              <input className="input" style={{ width: 96 }} data-testid="readout-pins-input" aria-label="Pinned competing token IDs" placeholder="e.g. 12, 45" value={pinsInput} onChange={(e) => setPinsInput(e.target.value)} />
            </label>
            <label className="small">
              focus ID{" "}
              <input className="input" style={{ width: 54 }} data-testid="readout-focus-input" aria-label="Focus token ID" placeholder="auto" value={focusInput} onChange={(e) => setFocusInput(e.target.value)} />
            </label>
            <label className="small">
              top_k{" "}
              <input className="input" style={{ width: 36 }} data-testid="readout-topk-input" aria-label="Top predictions count" value={topKInput} onChange={(e) => setTopKInput(e.target.value)} />
            </label>
            <label className="small">
              token start{" "}
              <input className="input" style={{ width: 40 }} data-testid="readout-token-start-input" aria-label="Lens token start" placeholder="auto" value={tokenStartInput} onChange={(e) => setTokenStartInput(e.target.value)} />
            </label>
            <label className="small">
              token limit{" "}
              <input className="input" style={{ width: 38 }} data-testid="readout-token-limit-input" aria-label="Lens token limit" value={tokenLimitInput} onChange={(e) => setTokenLimitInput(e.target.value)} />
            </label>
            <label className="small">
              lens offset{" "}
              <input className="input" style={{ width: 40 }} data-testid="readout-lens-offset-input" aria-label="Lens row offset" value={lensOffsetInput} onChange={(e) => setLensOffsetInput(e.target.value)} />
            </label>
            <label className="small">
              lens limit{" "}
              <input className="input" style={{ width: 36 }} data-testid="readout-lens-limit-input" aria-label="Lens row limit" value={lensLimitInput} onChange={(e) => setLensLimitInput(e.target.value)} />
            </label>
            <label className="small">
              depth offset{" "}
              <input className="input" style={{ width: 40 }} data-testid="readout-depth-offset-input" aria-label="Depth profile offset" value={depthOffsetInput} onChange={(e) => setDepthOffsetInput(e.target.value)} />
            </label>
            <label className="small">
              depth limit{" "}
              <input className="input" style={{ width: 40 }} data-testid="readout-depth-limit-input" aria-label="Depth profile limit" value={depthLimitInput} onChange={(e) => setDepthLimitInput(e.target.value)} />
            </label>
            <label className="small">
              hidden page{" "}
              <input className="input" style={{ width: 36 }} data-testid="readout-hidden-limit-input" aria-label="Hidden coordinate page limit" value={hiddenLimitInput} onChange={(e) => setHiddenLimitInput(e.target.value)} />
            </label>
            <label className="small">
              term page{" "}
              <input className="input" style={{ width: 36 }} data-testid="readout-term-limit-input" aria-label="Matmul term page limit" value={termLimitInput} onChange={(e) => setTermLimitInput(e.target.value)} />
            </label>
            <label className="small">
              coeff page{" "}
              <input className="input" style={{ width: 36 }} data-testid="readout-vector-limit-input" aria-label="Weight vector page limit" value={vectorLimitInput} onChange={(e) => setVectorLimitInput(e.target.value)} />
            </label>
            <button type="button" className="btn sm" data-testid="readout-refresh-btn" onClick={() => setRefreshNonce((n) => n + 1)}>Refresh</button>
          </span>
        }
      >
        {inspectError && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="readout-inspect-error">
            <strong>Inspect rejected</strong>
            <span>{inspectError}</span>
          </div>
        )}
        {steppingHeld && (
          <div className="dbg-alert dbg-alert-info" role="status" data-testid="readout-stepping-held">
            <strong>Stepping</strong>
            <span>Polling and previews are held while the control steps/runs; values stay bound to the settled revision.</span>
          </div>
        )}
        {staleInspect && data && (
          <div className="dbg-alert dbg-alert-warn" role="status" data-testid="readout-stale">
            Displayed values belong to an earlier revision/cursor or workspace revision; refresh to bind to the settled state.
          </div>
        )}
        {loading && !data && <span className="faint">Capturing authoritative readout, full-vocabulary probabilities, depth lenses and isolated workspace…</span>}
        {data && (
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="readout-bind-row">
            <StatPill label="session rev">{bind.session_revision ?? "—"}</StatPill>
            <StatPill label="compute rev">{bind.compute_revision ?? "—"}</StatPill>
            <StatPill label="model v">{bind.model_version ?? "—"}</StatPill>
            <StatPill label="cache v">{bind.cache_version ?? "—"}</StatPill>
            <span className="pill mono" title={bind.sequence}>{String(bind.sequence || "").slice(0, 18)}</span>
            <span className={`pill ${unembedding?.output_matrix?.tied_model ? "warn" : "ok"}`} data-testid="readout-tied-pill">
              output matrix {unembedding?.output_matrix?.tied_model ? "tied to embeddings" : "independent lm_head"}
            </span>
            <span className="pill" data-testid="readout-bias-pill">
              bias {unembedding?.bias?.present ? fmtCell(unembedding?.bias?.value_at_focus, 4) : "absent"}
            </span>
            <span className="pill" data-testid="readout-scale-pill">unembed_scale {fmtCell(unembedding?.scale?.unembed_scale, 5)}</span>
            {validation && (
              <span className={`pill ${validation.matches ? "ok" : "danger"}`} data-testid="readout-validation-pill">
                Python checks {validation.matches ? "match model" : "MISMATCH"}
              </span>
            )}
            {validation?.final_hook_changed && <span className="pill warn">final hook changed hidden</span>}
            {activeWorkspace?.active && <span className="pill accent">isolated rules {entries.length}</span>}
            {mode === "control" && <span className="pill accent">control rev {snap?.revision} · {snap?.cursor}</span>}
            {staleInspect && <span className="pill warn">stale · refresh</span>}
            {preview && <span className="pill warn" data-testid="readout-preview-candidate">candidate preview (not committed)</span>}
          </div>
        )}
        {warnings.map((w, i) => (
          <div key={i} className="dbg-alert dbg-alert-warn" role="status"><span>{w}</span></div>
        ))}
      </Card>

      {data && logits && full && teacher && hidden && unembedding && lens && depthProfile && direct && (
        <>
          <div className="grid2" style={{ gap: 14 }}>
            <Card
              title="Prediction · full-vocabulary softmax, margin, entropy & teacher-forced surprise"
              info="softmax"
              hint={`token row ${sel.token} of ${sel.context_len} · predicts position ${logits.next_position?.predicts_token_position ?? "— (final position)"}`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="readout-prediction-summary">
                <StatPill label="token row">{sel.token}</StatPill>
                <span className="pill">predicts next position <b className="num">{logits.next_position?.predicts_token_position ?? "none (final position)"}</b></span>
                <StatPill label="full-vocab mass">{fmtCell(full.full_vocab_mass, 12)}</StatPill>
                <span className={`pill ${full.mass_matches_one ? "ok" : "danger"}`} data-testid="readout-mass-pill">
                  mass − 1 = {fmtCell(full.mass_abs_error_from_one, 3)}
                </span>
                <StatPill label="logsumexp">{fmtCell(full.stable_logsumexp, 8)}</StatPill>
                <StatPill label="entropy">{fmtCell(full.entropy?.bits, 4)} bits</StatPill>
                <StatPill label="margin top1−top2 logit">{fmtCell(full.margin?.top1_minus_top2_logit, 5)}</StatPill>
                <StatPill label="margin prob">{fmtCell(full.margin?.top1_minus_top2_prob, 5)}</StatPill>
                <span className={`pill ${full.top_tie?.is_tied ? "warn" : ""}`} data-testid="readout-tie-pill">
                  top tie: {full.top_tie?.is_tied ? `${full.top_tie?.tie_count} tied at rank 1` : "no"}
                </span>
              </div>
              <div className="small" style={{ marginTop: 6 }} data-testid="readout-teacher-block">
                <b>Teacher-forced target & surprise</b>{" "}
                {teacher.available ? (
                  <>
                    target is the next context token at row {teacher.target_index}: <TokLabel row={teacher.target} /> · prob {pctVal(teacher.target_prob)} · rank {teacher.target_rank} · surprise{" "}
                    <b className="num">{fmtCell(teacher.surprise_bits, 5)} bits</b> ({fmtCell(teacher.surprise_nats, 5)} nats) · formula: {teacher.formula}
                  </>
                ) : (
                  <span className="pill warn" data-testid="readout-no-target">
                    no teacher-forced target: {teacher.message}
                  </span>
                )}
              </div>
              <div className="small faint" style={{ marginTop: 3 }}>
                {logits.position === sel.context_len - 1 ? "Final context position: the model predicts a token beyond the context, so no next target exists inside the context." : "Prediction at row t maps to the next context position t+1; surprise is shown only because that target token exists."}
              </div>

              <div className="row" style={{ gap: 10, marginTop: 8 }}>
                <label className="small">
                  pin competing token id{" "}
                  <input className="input" style={{ width: 64 }} data-testid="readout-pin-add-input" aria-label="Pin token id" placeholder="id" onKeyDown={(e) => {
                    if (e.key !== "Enter") return;
                    const id = strictInt((e.target as HTMLInputElement).value);
                    if (id != null && id >= 0) { addPin(id); (e.target as HTMLInputElement).value = ""; }
                  }} />
                </label>
                <span className="small faint">or click Pin in the predictions table; pins trace across every depth row.</span>
              </div>
              {sel.pins?.length > 0 && (
                <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 4 }} data-testid="readout-pins-list">
                  <span className="label small">Pinned IDs:</span>
                  {sel.pins.map((id: number) => (
                    <span key={id} className="pill mono">
                      #{id}{" "}
                      <button type="button" className="btn ghost sm" aria-label={`Remove pin ${id}`} onClick={() => removePin(id)}>✕</button>
                    </span>
                  ))}
                </div>
              )}

              <div className="scroll-x" style={{ maxHeight: 230, overflow: "auto", marginTop: 6 }}>
                <table className="t small" data-testid="readout-top-table">
                  <thead><tr><th>order</th><th>token</th><th style={{ textAlign: "right" }}>logit</th><th style={{ textAlign: "right" }}>prob</th><th style={{ textAlign: "right" }}>rank</th><th>tie</th><th>actions</th></tr></thead>
                  <tbody>
                    {(logits.top?.items || []).map((r: AnyObj) => (
                      <tr key={r.id} className={Number(r.id) === Number(sel.focus_token_id) ? "sel" : ""}>
                        <td className="num">{r.order}</td>
                        <td><TokLabel row={r} /></td>
                        <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.logit, 6)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{pctVal(r.prob)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{r.rank}</td>
                        <td>{r.tied ? `tie ×${r.tie_count}` : "—"}</td>
                        <td>
                          <button type="button" className="btn ghost sm" onClick={() => addPin(Number(r.id))}>Pin</button>
                          <button type="button" className="btn ghost sm" onClick={() => { setFocusInput(String(r.id)); setEditVocab(String(r.id)); }}>Focus</button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="small faint" data-testid="readout-omitted-mass">
                Showing top {logits.top?.count} of {full.vocab_size} vocabulary entries · shown mass {fmtCell(logits.top?.shown_mass, 8)} · omitted mass{" "}
                <b className="num">{fmtCell(logits.top?.omitted_mass, 8)}</b> over {logits.top?.omitted_count} omitted entries (mass identity: shown + omitted = full-vocab mass {fmtCell(logits.top?.full_vocab_mass, 12)})
              </div>
              {(logits.pins || []).length > 0 && (
                <div className="scroll-x" style={{ maxHeight: 150, overflow: "auto", marginTop: 4 }}>
                  <table className="t small" data-testid="readout-pinned-table">
                    <thead><tr><th>pinned token</th><th style={{ textAlign: "right" }}>logit</th><th style={{ textAlign: "right" }}>prob</th><th style={{ textAlign: "right" }}>rank</th><th>tie</th><th>label identity</th></tr></thead>
                    <tbody>
                      {(logits.pins || []).map((r: AnyObj) => (
                        <tr key={r.id} className={Number(r.id) === Number(sel.focus_token_id) ? "sel" : ""}>
                          <td><TokLabel row={r} /></td>
                          <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.logit, 6)}</td>
                          <td className="num" style={{ textAlign: "right" }}>{pctVal(r.prob)}</td>
                          <td className="num" style={{ textAlign: "right" }}>{r.rank}</td>
                          <td>{r.tied ? `tie ×${r.tie_count}` : "—"}</td>
                          <td className="small">{r.label_duplicate ? `same label as IDs ${r.label_duplicate_ids_sample.join(", ")}` : "unique label"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              <div className="small faint" style={{ marginTop: 4 }}>
                Stable computation: {full.derivation}. Top tie rule: {full.top_tie?.definition}. Margin: {full.margin?.definition}.
              </div>
            </Card>

            <Card
              title="Hidden rows · raw vs final-normalized"
              info="residual_stream"
              hint={`${hidden.selected_depth?.label} · token #${sel.token} · coord ${sel.coord}`}
            >
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="readout-hidden-summary">
                <KindPill kind={hidden.selected_depth?.kind} />
                <span className="pill">raw op <b className="mono">{hidden.selected_depth?.op}</b> slot {hidden.selected_depth?.slot}</span>
                <StatPill label="raw l2">{fmtCell(hidden.selected_depth?.raw_summary?.l2_norm, 5)}</StatPill>
                <StatPill label="raw rms">{fmtCell(hidden.selected_depth?.raw_summary?.rms, 5)}</StatPill>
                <StatPill label="probe l2">{fmtCell(hidden.selected_depth?.final_normalized_probe_summary?.l2_norm, 5)}</StatPill>
                <StatPill label="raw[{sel.coord}]">{fmtCell(hidden.selected_depth?.raw_value, 7)}</StatPill>
                <StatPill label="norm-probe[{sel.coord}]">{fmtCell(hidden.selected_depth?.final_normalized_probe_value, 7)}</StatPill>
              </div>
              <div className="small" style={{ marginTop: 4 }} data-testid="readout-hidden-probe-definition">
                <b>Selected row ({hidden.selected_depth?.kind === "probe" ? "intermediate probe" : "final"})</b>: raw is {hidden.selected_depth?.raw_source}. Final-normalized values here are <b>probes</b>: {hidden.selected_depth?.final_normalized_source}.
                {hidden.selected_depth?.is_final_raw_row && hidden.selected_depth?.probe_vs_captured_final_norm_max_abs != null && (
                  <> Derived probe vs captured final_norm at this row max |err| = <b className="num">{fmtCell(hidden.selected_depth.probe_vs_captured_final_norm_max_abs, 3)}</b>.</>
                )}
              </div>
              <div className="small" style={{ marginTop: 6, padding: "6px 8px", border: "1px solid var(--border)", borderRadius: 6 }} data-testid="readout-final-hidden">
                <b>Final actual hidden (used by logits)</b> <KindPill kind="final" /> raw from <span className="mono">{hidden.final?.raw_op} slot {hidden.final?.raw_slot}</span> · raw l2 {fmtCell(hidden.final?.raw_summary?.l2_norm, 5)} · raw[{sel.coord}] {fmtCell(hidden.final?.raw_value, 7)} · normalized l2 {fmtCell(hidden.final?.normalized_summary?.l2_norm, 5)} · normalized[{sel.coord}] <b className="num">{fmtCell(hidden.final?.normalized_value, 7)}</b> · source: {hidden.final?.normalized_source}.
                {hidden.final?.final_hook_changed && <> final hook changed hidden by max |Δ| {fmtCell(hidden.final?.final_hook_delta_max_abs, 4)}.</>}
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>
                Normalization: {hidden.normalization?.kind} · enabled {String(hidden.normalization?.enabled)} · eps {fmtCell(hidden.normalization?.eps, 4)} · gain {hidden.normalization?.gain_key} · bias {hidden.normalization?.bias_key || "absent"} · {hidden.normalization?.formula}
              </div>
              <div className="scroll-x" style={{ maxHeight: 200, overflow: "auto", marginTop: 6 }}>
                <table className="t small" data-testid="readout-hidden-values">
                  <thead>
                    <tr><th>coord</th><th style={{ textAlign: "right" }}>selected raw</th><th style={{ textAlign: "right" }}>selected final-norm probe</th><th style={{ textAlign: "right" }}>final raw</th><th style={{ textAlign: "right" }}>final normalized</th></tr>
                  </thead>
                  <tbody>
                    {(hidden.values?.rows || []).map((r: AnyObj) => (
                      <tr key={r.coord} className={`click ${Number(r.coord) === Number(sel.coord) ? "sel" : ""}`} onClick={() => setCoordInput(String(r.coord))}>
                        <td className="num">{r.coord}</td>
                        <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.raw_value, 7)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.final_normalized_probe_value, 7)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.final_raw_value, 7)}</td>
                        <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.final_normalized_value, 7)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="small faint">
                showing {hidden.values?.count} of {hidden.values?.total} hidden coords · omitted {hidden.values?.omitted_count} coords · page is bounded server-side.
              </div>
            </Card>
          </div>

          <Card
            title="Unembedding · tied/independent output matrix, bias, scale & target dot products"
            info="logits"
            hint={`focus token #${unembedding.focus_token_id} "${String(unembedding.focus_token?.text ?? "")}" · reusable QkvEngine._matmul_block`}
          >
            <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="readout-unembed-summary">
              <span className={`pill ${unembedding.output_matrix?.tied_model ? "warn" : "ok"}`}>
                {unembedding.output_matrix?.tied_model ? "tied output rows share embed_tokens storage" : "independent lm_head output matrix"}
              </span>
              <span className="pill">original key <b className="mono">{unembedding.output_matrix?.original_weight_key}</b></span>
              <span className="pill">effective key <b className="mono">{unembedding.output_matrix?.effective_weight_key}</b></span>
              {unembedding.output_matrix?.isolated_readout_copy && (
                <span className="pill accent">
                  isolated output copy · shares embedding storage: {String(unembedding.output_matrix?.shares_embedding_storage_in_candidate)}
                  {unembedding.output_matrix?.tied_isolated_copy ? " · tied model edit isolated from embedding rows" : ""}
                </span>
              )}
              <span className="pill">bias {unembedding.bias?.present ? `${unembedding.bias?.key} = ${fmtCell(unembedding.bias?.value_at_focus, 6)}` : "absent (not synthesized)"}</span>
              {unembedding.bias?.synthesized_candidate && <span className="pill warn">candidate-synthesized bias vector</span>}
              <span className="pill">unembed_scale <b className="num">{fmtCell(unembedding.scale?.unembed_scale, 6)}</b></span>
              <span className="pill">shape {unembedding.output_matrix?.shape?.join(" × ")}</span>
            </div>
            <div className="small faint" style={{ marginTop: 4 }}>
              Model order: {unembedding.scale?.order_note} · bias: {unembedding.bias?.order_note}. {unembedding.output_matrix?.note}
            </div>
            <div className="grid2" style={{ gap: 12, marginTop: 6 }}>
              <div className="col">
                <span className="label">Target dot products at token row {sel.token} (derived vs captured model logit)</span>
                <div className="scroll-x" style={{ maxHeight: 250, overflow: "auto" }}>
                  <table className="t small" data-testid="readout-dot-table">
                    <thead>
                      <tr><th>token</th><th style={{ textAlign: "right" }}>dot</th><th style={{ textAlign: "right" }}>bias</th><th style={{ textAlign: "right" }}>derived</th><th style={{ textAlign: "right" }}>captured</th><th style={{ textAlign: "right" }}>residual</th><th>match</th></tr>
                    </thead>
                    <tbody>
                      {(unembedding.target_dot_products || []).map((r: AnyObj) => (
                        <tr key={r.id} className={`click ${Number(r.id) === Number(unembedding.focus_token_id) ? "sel" : ""}`} onClick={() => setFocusInput(String(r.id))}>
                          <td><TokLabel row={r} /></td>
                          <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.dot_product_float64, 7)}</td>
                          <td className="num" style={{ textAlign: "right" }}>{r.bias_present ? fmtCell(r.bias_value, 5) : "absent"}</td>
                          <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.derived_logit, 7)}</td>
                          <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.captured_logit, 7)}</td>
                          <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.residual_rounding, 3)}</td>
                          <td><span className={`pill ${r.matches ? "ok" : "danger"}`}>{r.matches ? "match" : "MISMATCH"}</span></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
              <div className="col">
                <span className="label">Reused matmul detail · terms sorted by |contribution|</span>
                {(() => {
                  const mm = unembedding.target_dot_product;
                  if (!mm) return <span className="faint">Unavailable.</span>;
                  return (
                    <div className="small" data-testid="readout-matmul-block">
                      <div>
                        <b>{mm.formula}</b> · weight <span className="mono">{mm.weight?.key}</span> · stored [{mm.weight?.stored_shape?.join("×")}] · out row {mm.selected_output_coord} · cell W[{mm.selected_output_coord},{mm.input?.selected_input_coord}] = {fmtCell(mm.weight?.selected_cell_value, 7)} ·{" "}
                        <span className={`pill ${mm.output?.match_actual ? "ok" : "danger"}`}>{mm.output?.match_actual ? "matmul matches capture" : "MISMATCH"}</span>
                      </div>
                      <div className="faint">
                        actual captured <b className="num">{fmtCell(mm.output?.actual, 8)}</b> · derived f64 {fmtCell(mm.output?.derived_scaled_float64, 8)} · residual {fmtCell(mm.output?.residual_rounding, 4)} · scale {fmtCell(mm.output?.scale, 5)} · bias {mm.weight?.bias?.present ? `${fmtCell(mm.weight?.bias?.value, 6)} (once)` : "absent"}
                      </div>
                      <div className="faint">terms page: shown {mm.terms?.items?.length ?? 0} of {mm.terms?.total ?? 0} · omitted {mm.terms?.omitted_count ?? 0} terms · omitted contribution sum {fmtCell(mm.terms?.omitted_contribution_sum, 6)} · {String(mm.terms?.lazy?.materialized_all_terms === false ? "bounded page" : "complete")}</div>
                      <div className="scroll-x" style={{ maxHeight: 170, overflow: "auto", marginTop: 3 }}>
                        <table className="t small">
                          <thead><tr><th>rank</th><th>kind</th><th>input i</th><th style={{ textAlign: "right" }}>X</th><th style={{ textAlign: "right" }}>W</th><th style={{ textAlign: "right" }}>contribution</th><th style={{ textAlign: "right" }}>cumulative</th></tr></thead>
                          <tbody>
                            {(mm.terms?.items || []).map((it: AnyObj) => (
                              <tr key={`${it.rank}-${it.kind}-${it.input_index ?? "bias"}`}>
                                <td className="num">{it.rank}</td><td>{it.kind}</td><td className="num">{it.input_index ?? "—"}</td>
                                <td className="num" style={{ textAlign: "right" }}>{fmtCell(it.x, 5)}</td>
                                <td className="num" style={{ textAlign: "right" }}>{fmtCell(it.weight, 5)}</td>
                                <td className="num" style={{ textAlign: "right" }}>{fmtCell(it.contribution, 7)}</td>
                                <td className="num" style={{ textAlign: "right" }}>{fmtCell(it.cumulative_sum, 7)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  );
                })()}
              </div>
            </div>
          </Card>

          <Card
            title="Layer & sublayer logit lenses · probes vs final output, competing predictions across depth"
            info="logit_lens"
            hint={`depth rows ${lens.rows_shown}/${lens.depth_rows_total} (offset ${lens.offset}) · tokens ${lens.token_start}–${lens.token_end_exclusive - 1}`}
            actions={
              <span className="row" style={{ gap: 4, flexWrap: "wrap" }}>
                <button type="button" className="btn sm" data-testid="readout-lens-prev" onClick={() => openLensPage(-1)} disabled={Number(lens.offset) <= 0}>‹ lens page</button>
                <button type="button" className="btn sm" data-testid="readout-lens-next" onClick={() => openLensPage(1)} disabled={Number(lens.offset) + Number(lens.limit) >= Number(lens.depth_rows_total)}>lens page ›</button>
                <button type="button" className="btn sm primary" data-testid="readout-jump-focus" onClick={jumpToFocusDepth}>jump to selected depth</button>
              </span>
            }
          >
            <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className="pill warn">probe: {lens.kind_legend?.probe}</span>
              <span className="pill ok">final: {lens.kind_legend?.final}</span>
              <span className="pill">focus depth index {sel.focus_depth_index} · {lens.rows?.find((r: AnyObj) => Number(r.depth_index) === Number(sel.focus_depth_index))?.label ?? "—"}</span>
            </div>
            <div className="small faint" style={{ marginTop: 4 }}>
              Columns are context token positions; logits at row t predict row t+1. Cell text shows that depth's top-1 guess and probability (shaded by probability); focus pin probability is shown beneath when pinned. Intermediate depth rows are projections using the final norm and effective output matrix (probes), not actual model outputs.
            </div>
            <div className="scroll-x" style={{ maxHeight: 300, overflow: "auto", marginTop: 6 }} data-testid="readout-lens-grid">
              <table className="t small">
                <thead>
                  <tr>
                    <th style={{ position: "sticky", left: 0, background: "var(--surface)", zIndex: 1 }}>depth row</th>
                    {(lens.tokens || []).map((t: AnyObj) => (
                      <th key={t.index} title={`token #${t.index} id ${t.id}`} style={{ color: Number(t.index) === Number(sel.token) ? "var(--accent)" : undefined }}>
                        #{t.index} {fmtCell(t.text, 8)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {(lens.rows || []).map((row: AnyObj) => {
                    let maxProb = 0;
                    for (const c of row.cells || []) maxProb = Math.max(maxProb, Number(c.top?.prob) || 0);
                    return (
                      <tr key={row.depth_index} data-depth-index={row.depth_index} data-kind={row.kind}>
                        <th style={{ position: "sticky", left: 0, background: "var(--surface)", zIndex: 1, textAlign: "left", whiteSpace: "nowrap" }}>
                          <span className="num">{row.depth_index}</span> {row.label}{" "}
                          <span className={`pill ${row.kind === "final" ? "ok" : "warn"}`}>{row.kind === "final" ? "final" : "probe"}</span>
                        </th>
                        {(row.cells || []).map((c: AnyObj) => (
                          <td
                            key={c.token_index}
                            className={`click ${Number(c.token_index) === Number(sel.token) ? "selcol" : ""}`}
                            style={{ minWidth: 76, ...lensBg(c.top?.prob, maxProb) }}
                            title={`${row.label} (${row.kind}) · token #${c.token_index}\ntop: ${c.top?.text} (#${c.top?.id}) p=${fmtCell(c.top?.prob, 6)} logit=${fmtCell(c.top?.logit, 5)}\nentropy ${fmtCell(c.entropy_bits, 4)} bits · margin ${fmtCell(c.margin_logit, 4)} · omitted mass ${fmtCell(c.omitted_mass_after_top1, 4)}\n${row.normalized_by}`}
                            onClick={() => {
                              pickToken(Number(c.token_index));
                              if (row.kind === "probe" && row.sublayer !== "embed" && row.slot >= 0) {
                                setSlotInput(String(row.slot));
                                setSublayer(String(row.sublayer) as "pre" | "mid" | "post");
                              }
                            }}
                          >
                            <div>{fmtCell(c.top?.text, 10)} <span className="faint">{pctVal(c.top?.prob)}</span></div>
                            {c.pinned_focus && (
                              <div className="small" title={`focus pin #${c.pinned_focus.id}: logit ${fmtCell(c.pinned_focus.logit, 5)}, rank ${c.pinned_focus.rank}`}>
                                focus #{c.pinned_focus.id}: {pctVal(c.pinned_focus.prob)} <span className="faint">r{c.pinned_focus.rank}</span>
                              </div>
                            )}
                            {c.teacher_target && (
                              <div className="small faint">target {pctVal(c.teacher_target.prob)} · r{c.teacher_target.rank}</div>
                            )}
                          </td>
                        ))}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <div className="small faint" data-testid="readout-lens-bounds">
              Showing depth rows {lens.offset}–{Number(lens.offset) + Number(lens.rows_shown) - 1} of {lens.depth_rows_total} · omitted rows {lens.omitted_rows} · token window {lens.token_start}–{lens.token_end_exclusive - 1} of {sel.context_len}. Row labels mark probe vs final; click a cell to select that token (and layer/sublayer for probe rows).
            </div>

            <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 10, alignItems: "center" }}>
              <span className="label">Selected-token predictions across depth</span>
              <button type="button" className="btn sm" data-testid="readout-depth-prev" onClick={() => openDepthPage(-1)} disabled={Number(depthProfile.offset) <= 0}>‹ depth page</button>
              <button type="button" className="btn sm" data-testid="readout-depth-next" onClick={() => openDepthPage(1)} disabled={Number(depthProfile.offset) + Number(depthProfile.limit) >= Number(depthProfile.total)}>depth page ›</button>
              <span className="small faint">row {depthProfile.token_index} "{fmtCell(depthProfile.token?.text, 20)}" · showing {depthProfile.rows_shown} of {depthProfile.total} · omitted {depthProfile.omitted_rows}</span>
            </div>
            <div className="scroll-x" style={{ maxHeight: 300, overflow: "auto", marginTop: 4 }} data-testid="readout-depth-profile">
              <table className="t small">
                <thead>
                  <tr>
                    <th>depth</th><th>kind</th><th>top prediction</th>
                    {sel.pins?.map((id: number) => <th key={id}>pin #{id}</th>)}
                    <th>target (row {Number(depthProfile.token_index) + 1 < Number(sel.context_len) ? Number(depthProfile.token_index) + 1 : "none"})</th>
                    <th style={{ textAlign: "right" }}>entropy bits</th>
                    <th style={{ textAlign: "right" }}>margin</th>
                    <th style={{ textAlign: "right" }}>omitted mass top1</th>
                  </tr>
                </thead>
                <tbody>
                  {(depthProfile.rows || []).map((r: AnyObj) => (
                    <tr key={r.depth_index} className={Number(r.depth_index) === Number(sel.focus_depth_index) ? "sel" : ""}>
                      <td><span className="num">{r.depth_index}</span> {r.label}</td>
                      <td><KindPill kind={r.kind} /></td>
                      <td title={r.normalized_by}><TokLabel row={r.top} /> <span className="faint">{r.top?.prob != null ? pctVal(r.top.prob) : ""}</span> <span className="faint small">L{fmtCell(r.top?.logit, 4)}</span></td>
                      {(sel.pins || []).map((id: number) => {
                        const pr = (r.pinned || []).find((p: AnyObj) => Number(p.id) === Number(id));
                        return (
                          <td key={id} className="num">
                            {pr ? <>{pctVal(pr.prob)} <span className="faint">r{pr.rank} · L{fmtCell(pr.logit, 4)}</span></> : "—"}
                          </td>
                        );
                      })}
                      <td className="num">
                        {r.teacher_target ? (
                          <>{pctVal(r.teacher_target.prob)} <span className="faint">r{r.teacher_target.rank} · surprise {fmtCell(r.teacher_target.surprise_bits, 4)} b</span></>
                        ) : <span className="pill warn">final position · no target</span>}
                      </td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.entropy?.bits, 4)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.margin?.top1_minus_top2_logit, 4)}</td>
                      <td className="num" style={{ textAlign: "right" }}>{fmtCell(r.omitted_mass_after_top1, 5)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="small faint" data-testid="readout-depth-bounds">
              {depthProfile.labels?.probe}. {depthProfile.labels?.final}.
            </div>
          </Card>

          <Card
            title="Direct contributions under a named normalization convention"
            info="dla"
            hint={`${direct.normalization_convention_name} · target ${direct.focus_token_id}`}
            actions={
              <span className="row" style={{ gap: 4, flexWrap: "wrap" }}>
                {directTargets.slice(0, 8).map((t: AnyObj) => (
                  <button key={t.token_id} type="button" className={`btn sm ${Number(t.token_id) === Number(direct.focus_token_id) ? "primary" : ""}`} onClick={() => setFocusInput(String(t.token_id))}>
                    #{t.token_id} {fmtCell(t.token?.text, 8)}
                  </button>
                ))}
                {direct.targets_omitted > 0 && <span className="pill warn">+{direct.targets_omitted} targets omitted</span>}
              </span>
            }
          >
            <div className="small" style={{ marginTop: 2 }} data-testid="readout-direct-convention">
              <span className="pill accent">convention {direct.convention?.name}</span>{" "}
              {direct.convention?.formula}
            </div>
            <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 5 }}>
              <span className="pill">norm {direct.convention?.norm_kind} · enabled {String(direct.convention?.norm_enabled)} · centered {String(direct.convention?.centered_components)}</span>
              <span className="pill">final residual source <b className="mono">{direct.convention?.final_residual_source}</b></span>
              <span className="pill">inv scale <b className="num">{fmtCell(direct.convention?.inv_scale, 6)}</b></span>
              <span className="pill">unembed_scale <b className="num">{fmtCell(direct.convention?.unembed_scale, 5)}</b></span>
              <span className={`pill ${direct.convention?.linearization_matches_captured_final_norm?.matches ? "ok" : "danger"}`}>
                linearization vs captured final_norm max |err| {fmtCell(direct.convention?.linearization_matches_captured_final_norm?.max_abs_error, 3)}
              </span>
            </div>
            {directFocus && (
              <>
                <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 6 }} data-testid="readout-direct-summary">
                  <StatPill label="target">#{directFocus.token_id} {fmtCell(directFocus.token?.text, 16)}</StatPill>
                  <StatPill label="captured final logit">{fmtCell(directFocus.logit_final, 7)}</StatPill>
                  <StatPill label="components sum">{fmtCell(directFocus.component_sum, 7)}</StatPill>
                  <StatPill label="constants">{fmtCell(directFocus.constants_total, 7)}</StatPill>
                  <StatPill label="remainder">{fmtCell(directFocus.remainder, 4)}</StatPill>
                  <span className={`pill ${directFocus.reconciles ? "ok" : "danger"}`}>reconciles {directFocus.reconciles ? "yes" : "NO"}</span>
                  <span className={`pill ${directFocus.no_remainder_within_tol ? "ok" : "warn"}`}>
                    {directFocus.no_remainder_within_tol ? "components+constants explain logit within tol" : "remainder collects residual edits/interventions"}
                  </span>
                </div>
                <div className="grid2" style={{ gap: 12, marginTop: 4 }}>
                  <div className="col">
                    <span className="label">Grouped direct contributions</span>
                    <div className="scroll-x"><table className="t small" data-testid="readout-direct-grouped">
                      <thead><tr><th>group</th><th style={{ textAlign: "right" }}>value</th></tr></thead>
                      <tbody>
                        {Object.entries(directFocus.grouped || {}).map(([k, v]) => (
                          <tr key={k}><td>{k}</td><td className="num" style={{ textAlign: "right" }}>{fmtCell(v, 7)}</td></tr>
                        ))}
                        <tr><td>logit_final</td><td className="num" style={{ textAlign: "right" }}>{fmtCell(directFocus.logit_final, 7)}</td></tr>
                        <tr><td>reconstructed</td><td className="num" style={{ textAlign: "right" }}>{fmtCell(directFocus.reconstructed, 7)}</td></tr>
                        <tr><td>reconciliation |err|</td><td className="num" style={{ textAlign: "right" }}>{fmtCell(directFocus.reconciliation_abs_error, 3)}</td></tr>
                      </tbody>
                    </table></div>
                    <div className="small faint">top positive: {(directFocus.top_positive || []).map((c: AnyObj) => `${c.label} ${fmtCell(c.value, 5)}`).join(", ") || "none"}</div>
                    <div className="small faint">top negative: {(directFocus.top_negative || []).map((c: AnyObj) => `${c.label} ${fmtCell(c.value, 5)}`).join(", ") || "none"}</div>
                  </div>
                  <div className="col">
                    <span className="label">Per-component direct contributions{focusComponentNote(directFocus)}</span>
                    {directFocus.components_included && directFocus.components ? (
                      <div className="scroll-x" style={{ maxHeight: 250, overflow: "auto" }}>
                        <table className="t small" data-testid="readout-direct-components">
                          <thead><tr><th>component</th><th>kind</th><th style={{ textAlign: "right" }}>layer/slot</th><th style={{ textAlign: "right" }}>value</th><th style={{ textAlign: "right" }}>|value|</th></tr></thead>
                          <tbody>
                            {(directFocus.components || []).map((c: AnyObj, i: number) => (
                              <tr key={`${c.kind}-${c.slot}-${i}`}>
                                <td>{c.label}</td><td>{c.kind}</td>
                                <td className="num" style={{ textAlign: "right" }}>{c.layer >= 0 ? `L${c.layer}.s${c.slot}` : "—"}</td>
                                <td className="num" style={{ textAlign: "right" }}>{fmtCell(c.value, 6)}</td>
                                <td className="num" style={{ textAlign: "right" }}>{fmtCell(c.abs_value, 6)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <span className="faint small">Detailed component list is included for the focus target only; switch focus above or inspect grouped/top values. {directFocus.component_count} components total.</span>
                    )}
                  </div>
                </div>
              </>
            )}
          </Card>

          <Card
            title="Isolated workspace edits · hidden values, output coefficients, logit bias in actual order"
            info="logits"
            hint={`stage order: hidden → final norm → output matrix → bias add → unembed_scale → softmax · ws rev ${workspaceRev}`}
          >
            <div className="small faint" data-testid="readout-stage-order">
              Actual order: hidden edit at its forward boundary → final normalization (where applicable) → output matrix dot product (output-coefficient edit) → logit bias added once → multiply by unembed_scale → full-vocabulary softmax. Preview is isolated and read-only; Apply commits to this isolated workspace only.
            </div>
            <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 6, alignItems: "center" }} data-testid="readout-workspace-state">
              <span className={`pill ${activeWorkspace?.active ? "accent" : ""}`}>workspace {activeWorkspace?.workspace_id || "—"} · rev {workspaceRev} · {activeWorkspace?.active ? `${entries.length} rule(s)` : "no active rules"}</span>
              <span className="pill">undo count {activeWorkspace?.undo_count ?? 0}</span>
              <button type="button" className="btn sm" data-testid="readout-undo-btn" disabled={busy || !entries.length} onClick={() => runCommand("undo")}>Undo last</button>
              <button type="button" className="btn sm" data-testid="readout-reset-btn" disabled={busy || !entries.length} onClick={() => runCommand("reset")}>Reset workspace</button>
            </div>
            {entries.length > 0 && (
              <div className="scroll-x" style={{ maxHeight: 120, overflow: "auto", marginTop: 4 }}>
                <table className="t small" data-testid="readout-entries-table">
                  <thead><tr><th>id</th><th>kind</th><th>stage</th><th>field</th><th>mode</th><th>label</th></tr></thead>
                  <tbody>
                    {entries.map((en: AnyObj) => (
                      <tr key={en.id}>
                        <td className="mono">{en.id}</td><td>{en.kind}</td><td className="mono small">{en.stage}</td>
                        <td className="mono small">{en.field}</td><td>{en.edit?.mode}</td><td>{en.label}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 8, alignItems: "center" }} data-testid="readout-edit-form">
              <label className="small">
                edit kind{" "}
                <select className="input" data-testid="readout-edit-kind" aria-label="Readout edit kind" value={editKind} onChange={(e) => {
                  const k = e.target.value as EditKind;
                  setEditKind(k);
                  if (k === "logit_bias" && editMode === "patch") setEditMode("add");
                }}>
                  <option value="hidden">hidden values</option>
                  <option value="output_coeff">output coefficients</option>
                  <option value="logit_bias">logit bias</option>
                </select>
              </label>
              {editKind === "hidden" && (
                <>
                  <label className="small">
                    anchor{" "}
                    <select className="input" data-testid="readout-edit-anchor" aria-label="Hidden edit anchor" value={editAnchor} onChange={(e) => setEditAnchor(e.target.value as HiddenAnchor)}>
                      <option value="final">final normalized hidden (after final hook, before unembed)</option>
                      <option value="raw_final">raw final residual (before final norm)</option>
                      <option value="resid_post">resid_post hidden (slot)</option>
                      <option value="resid_mid">resid_mid hidden (slot)</option>
                      <option value="resid_pre">resid_pre hidden (slot)</option>
                      <option value="embed">embed hidden</option>
                    </select>
                  </label>
                  {(editAnchor === "resid_post" || editAnchor === "resid_mid" || editAnchor === "resid_pre") && (
                    <label className="small">slot <input className="input" style={{ width: 42 }} data-testid="readout-edit-slot-input" aria-label="Hidden edit slot" value={editSlot} onChange={(e) => setEditSlot(e.target.value)} /></label>
                  )}
                  <label className="small">row <input className="input" style={{ width: 46 }} data-testid="readout-edit-row-input" aria-label="Hidden edit token row" value={editRow} onChange={(e) => setEditRow(e.target.value)} /></label>
                  <label className="small">coords <input className="input" style={{ width: 86 }} data-testid="readout-edit-coords-input" aria-label="Hidden edit coordinates" value={editCoords} onChange={(e) => setEditCoords(e.target.value)} /></label>
                </>
              )}
              {editKind !== "hidden" && (
                <>
                  <label className="small">{editKind === "output_coeff" ? "output vocab id" : "bias vocab id"} <input className="input" style={{ width: 64 }} data-testid="readout-edit-vocab-input" aria-label="Vocab id" value={editVocab} onChange={(e) => setEditVocab(e.target.value)} /></label>
                  {editKind === "output_coeff" && (
                    <label className="small">coords <input className="input" style={{ width: 86 }} data-testid="readout-edit-coords-input" aria-label="Output coefficient coordinates" value={editCoords} onChange={(e) => setEditCoords(e.target.value)} /></label>
                  )}
                </>
              )}
              <label className="small">
                mode{" "}
                <select className="input" data-testid="readout-edit-mode" aria-label="Readout edit mode" value={editMode} onChange={(e) => setEditMode(e.target.value as EditMode)}>
                  <option value="set">set</option>
                  <option value="add">add (delta)</option>
                  <option value="rescale">rescale (multiply)</option>
                  <option value="clamp">clamp</option>
                  <option value="zero">zero</option>
                  {(editKind === "hidden" || editKind === "output_coeff") && <option value="patch">patch (values)</option>}
                </select>
              </label>
              {(editMode === "set" || editMode === "add") && (
                <label className="small">{editMode === "add" ? "delta" : "value"} <input className="input" style={{ width: 70 }} data-testid="readout-edit-value-input" aria-label="Edit value" value={editValue} onChange={(e) => setEditValue(e.target.value)} /></label>
              )}
              {editMode === "rescale" && (
                <label className="small">factor <input className="input" style={{ width: 70 }} data-testid="readout-edit-value-input" aria-label="Edit factor" value={editValue} onChange={(e) => setEditValue(e.target.value)} /></label>
              )}
              {editMode === "clamp" && (
                <>
                  <label className="small">min <input className="input" style={{ width: 60 }} data-testid="readout-edit-min-input" aria-label="Clamp min" value={editMin} onChange={(e) => setEditMin(e.target.value)} /></label>
                  <label className="small">max <input className="input" style={{ width: 60 }} data-testid="readout-edit-max-input" aria-label="Clamp max" value={editMax} onChange={(e) => setEditMax(e.target.value)} /></label>
                </>
              )}
              {editMode === "patch" && (
                <label className="small">values <input className="input" style={{ width: 120 }} data-testid="readout-edit-patch-input" aria-label="Patch values" value={editPatchValues} onChange={(e) => setEditPatchValues(e.target.value)} /></label>
              )}
              <button type="button" className="btn sm primary" data-testid="readout-preview-btn" disabled={previewLoading || busy || staleInspect || (mode === "control" && !controlPausedReady)} onClick={() => void previewEdit()}>
                {previewLoading ? "Previewing…" : "Preview isolated edit"}
              </button>
              <button type="button" className="btn sm" data-testid="readout-apply-btn" disabled={busy || !preview?.edit || (mode === "control" && !controlPausedReady)} onClick={() => runCommand("edit")}>
                Apply preview to workspace
              </button>
            </div>
            <div className="small faint" style={{ marginTop: 3 }}>
              Edit modes act at the selected stage in model order. Hidden raw/intermediate anchors propagate through downstream normalization/layers; final-normalized hidden, output coefficients and logit bias have closed-form stage predictions compared against the measured after-capture.
            </div>
            {previewError && (
              <div className="dbg-alert dbg-alert-error" role="alert" data-testid="readout-preview-error">
                <strong>Preview rejected</strong><span>{previewError}</span>
              </div>
            )}
            {notice && (
              <div className="dbg-alert dbg-alert-info" role="status" data-testid="readout-notice"><span>{notice}</span></div>
            )}
            {error && (
              <div className="dbg-alert dbg-alert-error" role="alert" data-testid="readout-error">
                <strong>Workspace command failed</strong><span>{error}</span>
              </div>
            )}
            {preview && (
              <div className="col" style={{ gap: 8, marginTop: 10 }} data-testid="readout-preview-result">
                <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                  <span className="pill warn">candidate preview (not committed)</span>
                  <span className="pill">edit {preview.edit?.kind} · mode {preview.edit?.mode} · stage <span className="mono">{preview.edit?.stage}</span></span>
                  <span className="pill">field <span className="mono">{preview.edit?.field}</span></span>
                  <span className="pill">workspace rev {preview.workspace_revision ?? workspaceRev} (unchanged until Apply)</span>
                </div>
                <div className="small" data-testid="readout-preview-order">
                  <b>Stage order with this edit</b>: {(preview.pipeline_stages || []).map((st: AnyObj, i: number) => (
                    <span key={st.stage} className={`pill ${st.edited ? "accent" : ""}`} style={{ marginLeft: 4 }} title={String(st.detail || st.note || "")}>
                      {i + 1}. {st.stage}{st.edited ? " ✎" : ""}{st.stage === "prediction_check" ? (st.predicted ? (st.matches_measured ? " ✓" : " ✗") : "") : ""}
                    </span>
                  ))}
                </div>
                <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                  {previewPred?.available ? (
                    <>
                      <span className="pill">prediction formula: {previewPred.formula}</span>
                      <span className="pill">order: {previewPred.order_note}</span>
                      <StatPill label="predicted Δlogit focus">{fmtCell(previewPred.predicted_delta_logit_focus, 6)}</StatPill>
                      <StatPill label="measured Δlogit focus">{fmtCell(previewPred.measured_delta_logit_focus, 6)}</StatPill>
                      <StatPill label="predicted prob focus">{pctVal(previewPred.predicted_prob_focus)}</StatPill>
                      <StatPill label="measured prob focus">{pctVal(previewPred.measured_prob_focus)}</StatPill>
                      <StatPill label="predicted rank focus">{previewPred.predicted_rank_focus}</StatPill>
                      <StatPill label="measured rank focus">{previewPred.measured_rank_focus}</StatPill>
                      <span className={`pill ${previewPred.matches_measured ? "ok" : "danger"}`} data-testid="readout-prediction-pill">
                        {previewPred.matches_measured ? "closed-form prediction matches measured" : "prediction MISMATCH"} · full-row max |err| {fmtCell(previewPred.full_row_max_abs_prediction_error, 3)}
                      </span>
                      {previewPred.edited_vocab_stats && (
                        <span className="pill">
                          edited vocab #{previewPred.edited_vocab_stats.vocab_id}: logit pred {fmtCell(previewPred.edited_vocab_stats.predicted_logit, 5)} / meas {fmtCell(previewPred.edited_vocab_stats.measured_logit, 5)} · prob {pctVal(previewPred.edited_vocab_stats.predicted_prob)} / {pctVal(previewPred.edited_vocab_stats.measured_prob)}
                        </span>
                      )}
                    </>
                  ) : (
                    <span className="pill warn" data-testid="readout-prediction-unavailable">
                      closed-form prediction unavailable ({previewPred?.reason || "earlier stage"}): {previewPred?.note}
                    </span>
                  )}
                </div>
                {previewCmp && (
                  <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                    <StatPill label="max |Δlogit|">{fmtCell(previewCmp.max_abs_logit_delta, 6)}</StatPill>
                    <StatPill label="mean |Δlogit|">{fmtCell(previewCmp.mean_abs_logit_delta, 6)}</StatPill>
                    <StatPill label="KL before→after">{fmtCell(previewCmp.kl_before_to_after, 6)}</StatPill>
                    <span className="pill">argmax before <TokLabel row={previewCmp.argmax_before} /></span>
                    <span className="pill">argmax after <TokLabel row={previewCmp.argmax_after} /></span>
                    {previewCmp.argmax_changed && <span className="pill warn">argmax changed</span>}
                    <span className="pill">mass matches one before/after: {String(previewCmp.before_mass_matches_one)} / {String(previewCmp.after_mass_matches_one)}</span>
                    {previewDiff?.teacher_forced?.available_before && (
                      <span className="pill">teacher-forced surprise {fmtCell(previewDiff.teacher_forced.before_surprise_nats, 5)} → {fmtCell(previewDiff.teacher_forced.after_surprise_nats, 5)} nats</span>
                    )}
                  </div>
                )}
                {previewBefore && previewAfter && (
                  <div className="scroll-x" style={{ maxHeight: 220, overflow: "auto" }}>
                    <table className="t small" data-testid="readout-preview-diff-table">
                      <thead><tr><th>candidate</th><th style={{ textAlign: "right" }}>before logit</th><th style={{ textAlign: "right" }}>after logit</th><th style={{ textAlign: "right" }}>Δlogit</th><th style={{ textAlign: "right" }}>before prob</th><th style={{ textAlign: "right" }}>after prob</th><th style={{ textAlign: "right" }}>Δprob</th><th>rank before → after</th></tr></thead>
                      <tbody>
                        {(previewCmp?.candidate_deltas || []).map((c: AnyObj) => (
                          <tr key={c.id}>
                            <td><TokLabel row={c} /></td>
                            <td className="num" style={{ textAlign: "right" }}>{fmtCell(c.before_logit, 6)}</td>
                            <td className="num" style={{ textAlign: "right" }}>{fmtCell(c.after_logit, 6)}</td>
                            <td className="num" style={{ textAlign: "right" }}>{fmtCell(c.delta_logit, 6)}</td>
                            <td className="num" style={{ textAlign: "right" }}>{pctVal(c.before_prob)}</td>
                            <td className="num" style={{ textAlign: "right" }}>{pctVal(c.after_prob)}</td>
                            <td className="num" style={{ textAlign: "right" }}>{fmtCell(c.delta_prob, 6)}</td>
                            <td className="num">{c.before_rank} → {c.after_rank}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                <div className="small faint">
                  Hidden values before → after: selected raw {fmtCell(previewBefore?.hidden?.raw_value, 6)} → {fmtCell(previewAfter?.hidden?.raw_value, 6)} · final-norm probe {fmtCell(previewBefore?.hidden?.final_normalized_probe_value, 6)} → {fmtCell(previewAfter?.hidden?.final_normalized_probe_value, 6)} · final normalized {fmtCell(previewBefore?.hidden?.final_normalized_value, 6)} → {fmtCell(previewAfter?.hidden?.final_normalized_value, 6)}. Both captures are authoritative Python forwards; parent session/weights/cache untouched.
                </div>
              </div>
            )}
          </Card>
        </>
      )}
    </div>
  );
}

function focusComponentNote(directFocus: AnyObj): string {
  const tid = directFocus?.token_id;
  return tid != null ? ` · target #${tid}${directFocus.components_included ? " (full component list)" : " (summary only)"}` : "";
}
