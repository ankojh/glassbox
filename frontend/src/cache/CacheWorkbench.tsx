import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card } from "../components/ui";
import { controlApi } from "../control";
import { refreshStatus } from "../debug/controller";

type Mode = "v1" | "control";
type AnyObj = Record<string, any>;

let cacheCmdSeq = 0;
function newCmd(prefix: string): string {
  cacheCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${cacheCmdSeq.toString(36)}`.slice(0, 100);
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
  return `${(v / (1024 * 1024)).toFixed(2)} MB`;
}

function showWs(s: string): string {
  if (!s) return "∅";
  return s.replace(/ /g, "·").replace(/\n/g, "↵").replace(/\t/g, "⇥");
}

function StatPill({ label, children, title }: { label: string; children: React.ReactNode; title?: string }) {
  return (
    <span className="pill" title={title || label}>
      <span className="faint">{label} </span>
      <b className="num">{children}</b>
    </span>
  );
}

function NumField({
  label, value, onChange, testId, width = 80, step = 1,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  testId: string;
  width?: number;
  step?: number;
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

const OP_OPTIONS = [
  "evict", "mask", "unmask", "copy", "implant", "noise", "scale", "window",
  "stale", "return_to_fresh", "rebuild", "clear", "reorder", "append",
] as const;
type OpName = (typeof OP_OPTIONS)[number];

const SLOT_OPS = new Set(["evict", "mask", "unmask", "noise", "scale"]);

export function CacheWorkbench({ mode, compact = false }: { mode: Mode; compact?: boolean }) {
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

  const [layerSlot, setLayerSlot] = useState("0");
  const [kvHead, setKvHead] = useState("0");
  const [queryHead, setQueryHead] = useState("0");
  const [queryToken, setQueryToken] = useState("");
  const [selectedSlot, setSelectedSlot] = useState<number | null>(null);
  const [checked, setChecked] = useState<Set<number>>(new Set());
  const [refreshNonce, setRefreshNonce] = useState(0);

  const [inspectData, setInspectData] = useState<AnyObj | null>(null);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const reqSeq = useRef(0);

  const [op, setOp] = useState<OpName>("evict");
  const [copySrc, setCopySrc] = useState("0");
  const [copyDst, setCopyDst] = useState("1");
  const [implantText, setImplantText] = useState("The secret password is PURPLE ELEPHANT.");
  const [implantPos, setImplantPos] = useState("0");
  const [noiseStd, setNoiseStd] = useState("0.5");
  const [noiseSeed, setNoiseSeed] = useState("1");
  const [noiseWhich, setNoiseWhich] = useState<"both" | "k" | "v">("both");
  const [scaleFactor, setScaleFactor] = useState("0.5");
  const [windowSize, setWindowSize] = useState("2");
  const [reorderText, setReorderText] = useState("");
  const [previewData, setPreviewData] = useState<AnyObj | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewBase, setPreviewBase] = useState<{ revision: number | null; cursor: string | null; sessionRevision: number | null; op: string | null } | null>(null);
  const previewAbort = useRef<AbortController | null>(null);
  const previewSeq = useRef(0);
  const editorFocus = useLab((s) => s.editorFocus);
  const clearEditorFocus = useLab((s) => s.clearEditorFocus);
  const rootRef = useRef<HTMLDivElement>(null);
  const [applying, setApplying] = useState(false);
  const [applyError, setApplyError] = useState<string | null>(null);
  const [lastApply, setLastApply] = useState<AnyObj | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [midKind, setMidKind] = useState<"replace" | "delete" | "hide" | "set_pos">("replace");
  const [midIndex, setMidIndex] = useState("2");
  const [midId, setMidId] = useState("");
  const [midPos, setMidPos] = useState("10");
  const [midPolicy, setMidPolicy] = useState<"truncate" | "keep">("truncate");
  const [midRebuild, setMidRebuild] = useState(true);
  const [midPreview, setMidPreview] = useState<AnyObj | null>(null);
  const [midError, setMidError] = useState<string | null>(null);
  const [midLoading, setMidLoading] = useState(false);

  const controlReady = mode !== "control" || (!!snap && !!cap && !ownershipLost);
  const controlPausedReady =
    controlReady && !!snap && (snap.state === "ready" || snap.state === "paused") && !snap.closed;
  const steppingHeld =
    mode === "control" && !!snap && (pendingBusy || snap.state === "running" || snap.state === "pause_requested");

  const sessionRevLive = Number(labState?.revision ?? 0);
  const controlRev = snap?.revision ?? null;
  const controlCursor = snap?.cursor ?? null;
  const snapKey =
    mode === "control" && snap
      ? `${snap.control_id}:${snap.revision}:${snap.cursor}:${snap.state}:${snap.session_revision ?? ""}`
      : "";
  useEffect(() => {
    if (!editorFocus || editorFocus.kind !== "cache" || mode !== "control") return;
    const root = rootRef.current;
    if (root && typeof root.scrollIntoView === "function") root.scrollIntoView({ block: "center" });
    if (editorFocus.layerSlot != null && Number.isFinite(Number(editorFocus.layerSlot))) setLayerSlot(String(editorFocus.layerSlot));
    if (editorFocus.kvHead != null && Number.isFinite(Number(editorFocus.kvHead))) setKvHead(String(editorFocus.kvHead));
    if (editorFocus.slot != null && Number.isFinite(Number(editorFocus.slot))) setSelectedSlot(Number(editorFocus.slot));
    clearEditorFocus(editorFocus.nonce);
  }, [editorFocus, mode, clearEditorFocus]);

  const workRev =
    mode === "control"
      ? `${snapKey}:${Number(inspectData?.cache_version ?? 0)}`
      : `${labRev}:${sessionRevLive}:${Number(labState?.cache?.slots ?? 0)}:${Number(inspectData?.cache_version ?? 0)}`;

  const bind = inspectData?.bind || {};
  const sessionRev =
    mode === "v1" ? Number(inspectData?.session_revision ?? bind.session_revision ?? sessionRevLive) : Number(snap?.session_revision ?? inspectData?.session_revision ?? bind.session_revision ?? 0);
  const staleInspect =
    !!inspectData &&
    (mode === "v1"
      ? Number(bind.session_revision ?? inspectData.session_revision) !== sessionRevLive
      : Number(inspectData.revision ?? snap?.revision ?? -1) !== Number(snap?.revision ?? -1) ||
        (inspectData.cursor != null && snap?.cursor != null && String(inspectData.cursor) !== String(snap.cursor))) ||
    steppingHeld ||
    applying;
  const stalePreview =
    !!previewData &&
    !!previewBase &&
    (mode === "v1"
      ? Number(previewBase.sessionRevision ?? -1) !== sessionRevLive
      : Number(previewBase.revision ?? -1) !== Number(controlRev ?? -2) ||
        String(previewBase.cursor ?? "") !== String(controlCursor ?? "__"));

  // Authoritative inspection; polling held while control steps/runs.
  useEffect(() => {
    if (mode === "control" && !snap) {
      setInspectData(null);
      setInspectError("No live control yet: start a control in Debug to inspect the KV cache timeline, attention links and rebuilds.");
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
          ? "Control is closed; start a new control to inspect the KV cache."
          : `Control is ${snap?.state}; pause to inspect the KV cache.`,
      );
      setLoading(false);
      return;
    }
    if (applying) {
      setLoading(false);
      return;
    }
    const ls = strictInt(layerSlot);
    const kh = strictInt(kvHead);
    const qh = strictInt(queryHead);
    if (ls == null || ls < 0 || kh == null || kh < 0 || qh == null || qh < 0) {
      setLoading(false);
      return;
    }
    const params: AnyObj = { layer_slot: ls, kv_head: kh, query_head: qh, include_model: true };
    if (queryToken.trim()) {
      const qt = strictInt(queryToken);
      if (qt != null && qt >= 0) params.query_token = qt;
    }
    if (selectedSlot != null) params.slot = selectedSlot;
    let cancelled = false;
    let ctrl: AbortController | null = null;
    const seq = ++reqSeq.current;
    setLoading(true);
    setInspectError(null);
    const timer = window.setTimeout(async () => {
      ctrl = new AbortController();
      try {
        let body: AnyObj;
        if (mode === "v1") {
          body = await api.post<AnyObj>("/cache/inspect", params, { signal: ctrl.signal });
        } else {
          body = await controlApi.cachePreview({
            control_id: snap!.control_id,
            owner_capability: cap!,
            command_id: newCmd("cache-inspect"),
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
          const bRev = Number(body.session_revision ?? body.bind?.session_revision);
          if (Number.isFinite(cur) && Number.isFinite(bRev) && bRev !== cur) return;
        }
        setInspectData(body);
      } catch (e: any) {
        if (cancelled || ctrl.signal.aborted || isAbortError(e) || seq !== reqSeq.current) return;
        if (mode === "control" && isTransientControlRace(e)) return;
        setInspectError(errText(e));
      } finally {
        if (!cancelled && seq === reqSeq.current) setLoading(false);
      }
    }, mode === "v1" ? 120 : 70);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      ctrl?.abort();
    };
  }, [
    mode, workRev, layerSlot, kvHead, queryHead, queryToken, selectedSlot, refreshNonce,
    controlReady, controlPausedReady, steppingHeld, applying,
    cap, snap?.control_id, snap?.revision, snap?.cursor, snap?.state,
  ]);

  const slots: AnyObj[] = inspectData?.timeline || [];
  const staleMode = inspectData?.stale_mode || null;
  const warnings: AnyObj[] = inspectData?.warnings || [];
  const evaluation = inspectData?.evaluation || null;
  const storage = inspectData?.storage || null;
  const pending = inspectData?.pending || null;
  const attention = inspectData?.attention || null;
  const selectedCell = inspectData?.selected_cell || null;
  const events: AnyObj[] = inspectData?.events || [];

  const boundary = (inspectData?.cache_live?.boundary ?? snap?.cache?.boundary ?? null) as AnyObj | null;
  const safeBoundary = mode === "v1" ? true : !!boundary?.safe;
  const previewOnlyOp = op === "append";

  const buildOpParams = useCallback((forcedOp?: string): { opName: string; params: AnyObj } | { error: string } => {
    const opName = forcedOp || op;
    const params: AnyObj = {};
    if (SLOT_OPS.has(opName)) {
      if (!checked.size) return { error: `${opName} requires selecting at least one slot in the timeline below` };
      params.slots = Array.from(checked).sort((a, b) => a - b);
    }
    if (opName === "copy") {
      const s = strictInt(copySrc);
      const d = strictInt(copyDst);
      if (s == null || s < 0 || d == null || d < 0) return { error: "copy requires non-negative integer src and dst slot indices" };
      params.src = s;
      params.dst = d;
    } else if (opName === "implant") {
      if (!implantText) return { error: "implant requires text" };
      params.text = implantText;
      const ps = strictNum(implantPos);
      if (ps == null) return { error: "implant pos_start must be finite" };
      params.pos_start = ps;
    } else if (opName === "noise") {
      const std = strictNum(noiseStd);
      const seed = strictInt(noiseSeed);
      if (std == null || std < 0) return { error: "noise std must be a finite number >= 0" };
      if (seed == null) return { error: "noise seed must be an integer" };
      params.std = std;
      params.seed = seed;
      params.which = noiseWhich;
    } else if (opName === "scale") {
      const f = strictNum(scaleFactor);
      if (f == null) return { error: "scale factor must be finite" };
      params.factor = f;
    } else if (opName === "window") {
      const size = strictInt(windowSize);
      if (size == null || size < 0) return { error: "window size must be an integer >= 0" };
      params.size = size;
    } else if (opName === "reorder") {
      const order = reorderText.split(/[,\s]+/).filter(Boolean).map((x) => strictInt(x));
      if (!order.length || order.some((x) => x == null || x < 0)) return { error: "reorder requires a comma-separated permutation, e.g. 1,0" };
      params.order = order;
    } else if (opName === "stale") {
      params.enabled = true;
    }
    return { opName, params };
  }, [op, checked, copySrc, copyDst, implantText, implantPos, noiseStd, noiseSeed, noiseWhich, scaleFactor, windowSize, reorderText]);

  const previewOperation = useCallback(async (forcedOp?: string) => {
    if (mode === "control" && !controlPausedReady) {
      setPreviewError("Pause/ready a control before previewing cache edits.");
      return;
    }
    if (mode === "control" && steppingHeld) {
      setPreviewError("Stepping in progress: previews are held until the control settles.");
      return;
    }
    if (applying) return;
    const built = buildOpParams(forcedOp);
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
        body = await api.post<AnyObj>("/cache/workspace/preview", {
          op: "preview",
          params: { op: built.opName, ...built.params },
          expected_session_revision: useLab.getState().state?.revision,
        }, { signal: ctrl.signal });
      } else {
        body = await controlApi.cachePreview({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd("cache-preview"),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op: "preview",
          params: { op: built.opName, ...built.params },
        }, { signal: ctrl.signal });
      }
      if (ctrl.signal.aborted || seq !== previewSeq.current) return;
      setPreviewData(body);
      setPreviewBase({
        revision: snap?.revision ?? null,
        cursor: snap?.cursor ?? null,
        sessionRevision: Number(useLab.getState().state?.revision ?? NaN),
        op: built.opName,
      });
      setNotice(`Previewed ${built.opName} on isolated clones · live parent untouched · explicit Apply required.`);
    } catch (e: any) {
      if (ctrl.signal.aborted || isAbortError(e) || seq !== previewSeq.current) return;
      if (mode === "control" && isTransientControlRace(e)) return;
      setPreviewError(errText(e));
    } finally {
      if (seq === previewSeq.current) setPreviewLoading(false);
    }
  }, [mode, controlPausedReady, steppingHeld, applying, buildOpParams, snap, cap]);

  const applyOperation = useCallback(async () => {
    if (previewLoading) {
      setApplyError("Wait for the current preview to finish before applying.");
      return;
    }
    if (!previewData || stalePreview) {
      setApplyError("Preview again from the current revision before applying.");
      return;
    }
    if (mode === "control") {
      if (!controlPausedReady) {
        setApplyError("Pause/ready a control before applying cache edits.");
        return;
      }
      if (!safeBoundary) {
        setApplyError(String(boundary?.message || "Not at a safe live cache boundary."));
        return;
      }
    }
    const built = buildOpParams();
    if ("error" in built) {
      setApplyError(built.error);
      return;
    }
    if (previewOnlyOp) {
      setApplyError(`${op} is preview-only here; use Step/Run for real forward appends.`);
      return;
    }
    setApplying(true);
    setApplyError(null);
    setNotice(null);
    try {
      if (mode === "v1") {
        const body = await api.post<AnyObj>("/cache/workspace/command", {
          command_id: newCmd("cache-apply"),
          op: "apply",
          params: { op: built.opName, ...built.params },
          expected_session_revision: useLab.getState().state?.revision,
        });
        if (body.state) useLab.getState().setState(body.state);
        setLastApply(body);
        setPreviewData(null);
        setPreviewBase(null);
        setMidPreview(null);
        setNotice(`Applied ${built.opName} to live v1 cache · bytes delta ${fmtCell(body?.cost?.bytes_delta)} · command ${body?.command?.id ?? "?"} (replayed ${String(!!body?.command?.replayed)}) · history event ${body?.events?.[body.events.length - 1]?.seq ?? "—"}.`);
        setRefreshNonce((n) => n + 1);
      } else {
        const body = await controlApi.cacheApply({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd("cache-apply"),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op: built.opName,
          params: built.params,
        });
        const cr = body.cache_result || null;
        setLastApply({ ...cr, snapshot_revision: body.revision, snapshot_cursor: body.cursor, session_revision: body.session_revision, cache_version: (body as any).cache_version });
        setPreviewData(null);
        setPreviewBase(null);
        setMidPreview(null);
        setNotice(`Applied ${built.opName} to live paused control · bytes delta ${fmtCell(cr?.cost?.bytes_delta)} · edit event ${cr?.event_index ?? "?"} · checkpoint ${cr?.checkpoint_id ?? "?"} · logits/manual queue preserved · replay truthful ${String(!!cr?.replay?.truthful)}.`);
        await refreshStatus({ quiet: true, reason: "cache live edit applied" });
        setRefreshNonce((n) => n + 1);
      }
    } catch (e: any) {
      if (mode === "control" && isTransientControlRace(e)) {
        setApplyError(errText(e));
        try { await refreshStatus({ quiet: true, reason: "cache apply race" }); } catch {}
        return;
      }
      setApplyError(errText(e));
    } finally {
      setApplying(false);
    }
  }, [previewLoading, previewData, stalePreview, mode, controlPausedReady, safeBoundary, boundary, buildOpParams, previewOnlyOp, op, snap, cap]);

  const previewMiddleEdit = useCallback(async () => {
    if (mode === "control" && !controlPausedReady) {
      setMidError("Pause/ready a control before previewing context edits.");
      return;
    }
    if (mode === "control" && steppingHeld) {
      setMidError("Stepping in progress: previews are held.");
      return;
    }
    const idx = strictInt(midIndex);
    if (idx == null || idx < 0) {
      setMidError("token index must be a non-negative integer");
      return;
    }
    const edit: AnyObj = { kind: midKind, index: idx };
    if (midKind === "replace") {
      const tid = strictInt(midId);
      if (tid == null || tid < 0) {
        setMidError("replace requires a non-negative integer token ID");
        return;
      }
      edit.id = tid;
    } else if (midKind === "set_pos") {
      const p = strictNum(midPos);
      if (p == null) {
        setMidError("set_pos requires a finite position");
        return;
      }
      edit.pos = p;
    }
    setMidError(null);
    setMidLoading(true);
    try {
      const params: AnyObj = { edit, policy: midPolicy, rebuild: midRebuild, layer_slot: strictInt(layerSlot) ?? 0, kv_head: strictInt(kvHead) ?? 0, query_head: strictInt(queryHead) ?? 0 };
      let body: AnyObj;
      if (mode === "v1") {
        body = await api.post<AnyObj>("/cache/workspace/preview", { op: "context_edit", params, expected_session_revision: useLab.getState().state?.revision });
      } else {
        body = await controlApi.cachePreview({
          control_id: snap!.control_id,
          owner_capability: cap!,
          command_id: newCmd("cache-mid-preview"),
          expected_revision: snap!.revision,
          cursor: snap!.cursor,
          op: "context_edit",
          params,
        });
      }
      setMidPreview(body);
    } catch (e: any) {
      if (mode === "control" && isTransientControlRace(e)) return;
      setMidError(errText(e));
    } finally {
      setMidLoading(false);
    }
  }, [mode, controlPausedReady, steppingHeld, midIndex, midKind, midId, midPos, midPolicy, midRebuild, layerSlot, kvHead, queryHead, snap, cap]);

  if (mode === "control" && !snap) {
    return (
      <Card title="KV cache audit · timeline, attention links & rebuilds" info="kv_cache">
        <p className="faint">
          Start a manual control in Debug, then pause at a safe boundary (pending_input or sample) to inspect cached vs fresh output,
          link attention columns to storage, preview/apply cache edits with history checkpoints, and return to fresh after deliberate stale mode.
        </p>
      </Card>
    );
  }

  const outputChange = evaluation?.output_change || null;
  const cost = evaluation?.cost || null;
  const cachedRow = outputChange?.a || null;
  const freshRow = outputChange?.b || null;
  const previewEffect = previewData?.effect || null;
  const previewCost = previewData?.cost || null;
  const midEditInfo = midPreview?.context_edit || null;

  const staleBanner = (staleMode?.active || warnings.length > 0) && inspectData;
  const setSlotSelected = (slot: number) => {
    setSelectedSlot(slot);
  };
  const toggleChecked = (slot: number, on: boolean) => {
    setChecked((prev) => {
      const next = new Set(prev);
      if (on) next.add(slot);
      else next.delete(slot);
      return next;
    });
  };

  return (
    <div ref={rootRef} className="col" style={{ gap: 14 }} data-testid="cache-workbench" data-cache-mode={mode} data-editor-anchor="cache">
      <Card
        title={compact ? "KV cache · timeline, staged vs committed, attention storage links & rebuilds" : "KV cache audit · read/write timeline, stored cells, attention links, stale warnings & rebuilds"}
        info="kv_cache"
        hint={inspectData ? `bind rev ${bind.session_revision ?? "?"} · cache v${bind.cache_version ?? "?"} · seq ${bind.cache_seq ?? "?"}` : mode === "control" ? "control-bound live cache" : "v1 live cache"}
        actions={
          <span className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
            <button type="button" className="btn sm" data-testid="cache-refresh-btn" onClick={() => setRefreshNonce((n) => n + 1)}>Refresh</button>
            <span className="pill" data-testid="cache-mode-pill">mode {mode === "control" ? "control" : "v1"}</span>
            <span className="pill">model math in Python</span>
          </span>
        }
      >
        {mode === "control" && steppingHeld && (
          <div className="dbg-alert dbg-alert-info" role="status" data-testid="cache-stepping-held">
            <span>Polling/previews are held while the control steps or runs; values stay bound to the settled revision.</span>
          </div>
        )}
        {inspectError && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="cache-inspect-error">
            <strong>Cache inspect unavailable</strong><span>{inspectError}</span>
          </div>
        )}
        {loading && !inspectData && <span className="faint">Computing fresh full reference, cached decode path, attention links and exact byte accounting in Python…</span>}
        {inspectData && (
          <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="cache-bind-row">
            <span className="pill">session rev {String(bind.session_revision)}</span>
            <span className="pill">cache v{String(bind.cache_version)} · seq {String(bind.cache_seq)}</span>
            <span className="pill">slots {String(storage?.slots ?? 0)} · {fmtBytes(storage?.committed_bytes)}</span>
            <span className="pill">hits {String(bind.hits)} / misses {String(bind.misses)}</span>
            <span className={`pill ${String(bind.policy) === "truncate" ? "ok" : "warn"}`}>policy {String(bind.policy)}</span>
            {mode === "control" && (
              <span className={`pill ${safeBoundary ? "ok" : "warn"}`} data-testid="cache-boundary-pill">
                safe cache boundary: {String(safeBoundary)} · stage {String(boundary?.next_stage ?? snap?.run?.next_stage ?? "—")}
              </span>
            )}
            {(staleInspect || stalePreview) && <span className="pill warn" data-testid="cache-stale-pill">stale — refresh/preview again from current revision</span>}
          </div>
        )}
        {staleBanner && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="cache-stale-warning">
            <div className="col" style={{ gap: 4 }}>
              <strong>{staleMode?.active ? "Persistent deliberate-stale warning" : "Cache warnings"}</strong>
              <span>
                {staleMode?.active
                  ? `Policy ${String(staleMode.policy)} · stale slots [${(staleMode.stale_slots || []).join(", ")}] · deliberate [${(staleMode.deliberate_stale_slots || []).join(", ")}] · ghost [${(staleMode.ghost_slots || []).join(", ")}]. Cached values no longer match current context; return to fresh rebuilds from context.`
                  : warnings.map((w: AnyObj) => w.message).join(" ")}
              </span>
              {warnings.filter((w: AnyObj) => w.code !== "deliberate_stale_or_stale_entries").map((w: AnyObj) => (
                <span key={w.code}>{String(w.message)}</span>
              ))}
              <div className="row">
                <button
                  type="button"
                  className="btn sm primary"
                  data-testid="cache-return-fresh-preview-btn"
                  disabled={(mode === "control" && (!controlPausedReady || steppingHeld || applying)) || previewLoading}
                  onClick={() => { setOp("return_to_fresh"); void previewOperation("return_to_fresh"); }}
                >
                  Preview return-to-fresh rebuild
                </button>
              </div>
            </div>
          </div>
        )}
        {inspectData && (
          <div className="small faint" style={{ marginTop: 6 }} data-testid="cache-labels">
            {String(inspectData.labels?.authoritative || "")}. {String(inspectData.labels?.staged_vs_committed || "")}. Committed bytes are exact tensor bytes; staged PendingPass writes are listed separately and never counted.
          </div>
        )}
      </Card>

      {inspectData && (
        <Card title="Costs vs model output effects (reported separately)" info="decode" hint="cached decode uses the real PendingPass on an isolated clone; fresh is a full forward over current context">
          <div className="grid2">
            <div className="col" style={{ gap: 6 }} data-testid="cache-cost-block">
              <span className="label">Cost (derived metadata; timings informational)</span>
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                {cost && (
                  <>
                    <StatPill label="cached processed">{String(cost.cached_path?.tokens_processed ?? "—")}</StatPill>
                    <StatPill label="cached reused">{String(cost.cached_path?.tokens_reused_from_cache ?? "—")}</StatPill>
                    <StatPill label="hits/misses delta">{String(cost.cached_path?.hits_delta ?? "—")}/{String(cost.cached_path?.misses_delta ?? "—")}</StatPill>
                    <StatPill label="cached ms">{fmtCell(cost.cached_path?.ms_forward, 4)}</StatPill>
                    <StatPill label="full recompute ms">{fmtCell(cost.full_recompute?.ms_forward, 4)}</StatPill>
                    <StatPill label="tokens saved">{String(cost.saved?.tokens_not_recomputed ?? "—")}</StatPill>
                    <StatPill label="bytes read">{fmtBytes(cost.cached_path?.bytes_read)}</StatPill>
                    <StatPill label="bytes written">{fmtBytes(cost.cached_path?.bytes_written)}</StatPill>
                  </>
                )}
                {storage && (
                  <>
                    <StatPill label="committed bytes" title="exact KVCache.nbytes()">{fmtBytes(storage.committed_bytes)}</StatPill>
                    <StatPill label="per slot">{fmtBytes(storage.per_slot_bytes)}</StatPill>
                    <StatPill label="per KV head">{fmtBytes(storage.per_head_bytes)}</StatPill>
                    <StatPill label="shared query heads/KV head">{String(storage.shared_query_heads_per_kv_head)}</StatPill>
                    <StatPill label="MHA bytes">{fmtBytes(storage.theoretical_mha_bytes)}</StatPill>
                    <StatPill label="GQA saved">{fmtBytes(storage.gqa_saved_bytes)}</StatPill>
                    <StatPill label="exact tensor check">{String(!!storage.exact_check?.tensor_bytes_equal_nbytes && !!storage.exact_check?.sum_slot_heads_equals_total)}</StatPill>
                  </>
                )}
              </div>
            </div>
            <div className="col" style={{ gap: 6 }} data-testid="cache-output-block">
              <span className="label">Model output effect (authoritative Python logits)</span>
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                {outputChange?.available ? (
                  <>
                    <span className={`pill ${outputChange.parity_matches ? "ok" : "danger"}`} data-testid="cache-parity-pill">
                      cached vs fresh parity: {outputChange.parity_matches ? "match" : "DIFF"}
                    </span>
                    <StatPill label="max |Δlogit|">{fmtCell(outputChange.max_abs_diff, 6)}</StatPill>
                    <StatPill label="rel L2">{fmtCell(outputChange.rel_l2_diff, 6)}</StatPill>
                    <StatPill label="top-1 match">{String(!!outputChange.top1_match)}</StatPill>
                    <span className="pill" data-testid="cache-cached-top">
                      cached: {String(cachedRow?.top1_text ?? "—")} ({fmtCell(cachedRow?.top1_prob, 4)})
                    </span>
                    <span className="pill" data-testid="cache-fresh-top">
                      fresh full recompute: {String(freshRow?.top1_text ?? "—")} ({fmtCell(freshRow?.top1_prob, 4)})
                    </span>
                  </>
                ) : (
                  <span className="pill warn">comparison unavailable: {String(outputChange?.reason || evaluation?.reason || "—")}</span>
                )}
              </div>
              <span className="small faint">
                Fresh full recompute processes {String(cost?.full_recompute?.tokens_processed ?? "—")} token(s); cached decode reads committed cache slots and recomputes only pending tokens. Tolerances: max |Δlogit| ≤ {fmtCell(outputChange?.tolerance ?? 1e-4, 4)}. {String(inspectData.labels?.fresh || "")}
              </span>
            </div>
          </div>
        </Card>
      )}

      {inspectData && attention && (
        <Card
          title="Attention columns → KV storage"
          info="cache_slot"
          hint={attention.available ? `mode ${attention.mode} · layer slot ${attention.layer_slot} (L${attention.source_layer}) · query head ${attention.query_head} → KV head ${attention.kv_head}` : "attention link unavailable"}
          actions={
            <span className="row" style={{ gap: 6, flexWrap: "wrap" }}>
              <NumField label="layer slot" value={layerSlot} onChange={setLayerSlot} testId="cache-layer-slot-input" width={62} />
              <NumField label="kv head" value={kvHead} onChange={setKvHead} testId="cache-kv-head-input" width={54} />
              <NumField label="query head" value={queryHead} onChange={setQueryHead} testId="cache-query-head-input" width={54} />
              <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                <span className="faint">query token</span>
                <input
                  className="input num"
                  style={{ width: 76, padding: "3px 5px", height: 26 }}
                  placeholder="auto"
                  aria-label="query token"
                  data-testid="cache-query-token-input"
                  value={queryToken}
                  onChange={(e) => setQueryToken(e.target.value)}
                />
              </label>
            </span>
          }
        >
          {!attention.available ? (
            <span className="faint" data-testid="cache-attention-unavailable">Attention columns unavailable: {String(attention.reason || "unknown")}</span>
          ) : (
            <>
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="cache-attention-meta">
                <span className="pill accent">{String(attention.mode)}</span>
                <span className="pill">query token #{String(attention.query_token)} · row in pending {String(attention.query_row_in_pending ?? "—")}</span>
                <span className="pill">storage columns {String(attention.storage_columns)} · pending columns {String(attention.pending_columns)}</span>
                <span className="pill">Σ weight {fmtCell(attention.sum_weight, 6)}</span>
                {attention.recompute_slot_excluded != null && <span className="pill warn">recompute slot excluded {String(attention.recompute_slot_excluded)}</span>}
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>{String(attention.label || "")}</div>
              <div className="scroll-x" style={{ maxHeight: 260, overflowY: "auto", marginTop: 6 }}>
                <table className="t small" data-testid="cache-attention-table">
                  <thead>
                    <tr>
                      <th>col</th><th>storage slot</th><th>kind</th><th>token / uid</th><th>abs pos</th><th>visible</th><th>weight (q head)</th><th>shared-group max</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(attention.columns || []).map((col: AnyObj) => (
                      <tr key={`${col.column}-${col.storage_slot ?? "p"}`} className="click" onClick={() => { if (col.storage_slot != null) setSlotSelected(col.storage_slot); }}>
                        <td className="num">{String(col.column)}</td>
                        <td>
                          {col.storage_slot != null ? (
                            <button
                              type="button"
                              className={`btn sm ${selectedSlot === col.storage_slot ? "primary" : ""}`}
                              data-testid={`cache-attn-slot-${col.storage_slot}`}
                              style={{ padding: "1px 6px", height: 22 }}
                              onClick={(e) => { e.stopPropagation(); setSlotSelected(col.storage_slot); }}
                            >
                              slot {String(col.storage_slot)}
                            </button>
                          ) : (
                            <span className="pill warn">pending</span>
                          )}
                        </td>
                        <td><span className={`pill ${col.kind === "committed" ? "ok" : "warn"}`}>{String(col.kind)}</span></td>
                        <td><span className="chip-tok">{showWs(String(col.text ?? ""))}</span> <span className="faint">uid {String(col.uid)} · src {String(col.source_uid)}</span></td>
                        <td className="num">{fmtCell(col.pos, 4)}</td>
                        <td>{col.visible ? <span className="pill ok">visible</span> : <span className="pill warn">masked{col.mask_reason ? `: ${col.mask_reason}` : ""}</span>}</td>
                        <td className="num" data-testid={`cache-attn-weight-${col.column}`}>{fmtCell(col.weight, 6)}</td>
                        <td className="num">{fmtCell(col.shared_group_max_weight, 6)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="small faint" style={{ marginTop: 4 }}>
                Click a storage slot button to bind the stored K/V cell below. Only committed slots occupy storage; pending columns have no committed slot yet.
              </div>
            </>
          )}
        </Card>
      )}

      {inspectData && storage && (
        <Card
          title="KV read/write timeline & storage index by slot · KV head · source UID · absolute position"
          info="cache_slot"
          hint="committed slots are exact stored tensors; pending/staged rows are explicitly uncommitted"
          actions={
            <span className="row" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className="pill">exact bytes {fmtBytes(storage.committed_bytes)}</span>
              <span className="pill">masked bytes {fmtBytes(storage.masked_bytes_still_allocated)} · ghost bytes {fmtBytes(storage.ghost_bytes_still_allocated)}</span>
              <span className="pill">staged bytes {fmtBytes(storage.staged_bytes)}</span>
              <span className="pill">projected after commit {fmtBytes(storage.pending_projected_bytes)}</span>
            </span>
          }
        >
          <div className="row" style={{ gap: 6, flexWrap: "wrap", marginBottom: 6 }} data-testid="cache-staged-summary">
            <StatPill label="committed slots">{String(storage.slots)}</StatPill>
            <StatPill label="K bytes">{fmtBytes(storage.k_bytes)}</StatPill>
            <StatPill label="V bytes">{fmtBytes(storage.v_bytes)}</StatPill>
            <StatPill label="pending tokens">{String(pending?.plan?.pending_count ?? 0)}</StatPill>
            <StatPill label="recompute slot">{String(pending?.plan?.recompute_slot ?? "none")}</StatPill>
            <StatPill label="projected slots">{String(pending?.projected_slots_after_commit ?? "—")}</StatPill>
            {pending?.staged && (
              <>
                <span className={`pill ${pending.staged.active ? "warn" : ""}`}>
                  pending pass {String(pending.staged.pass_status)} · layers staged {String(pending.staged.layers_written_count)}/{String(pending.staged.total_layer_slots)} · staged {fmtBytes(pending.staged.staged_bytes)}
                </span>
              </>
            )}
          </div>

          {slots.length === 0 ? (
            <span className="faint" data-testid="cache-empty">No committed cache slots yet. Pending tokens, staged PendingPass writes and previews still explain the next read/write.</span>
          ) : (
            <div className="scroll-x" style={{ maxHeight: 360, overflowY: "auto" }}>
              <table className="t small" data-testid="cache-timeline-table">
                <thead>
                  <tr>
                    <th>
                      <input
                        type="checkbox"
                        aria-label="Select all cache slots"
                        checked={checked.size === slots.length && slots.length > 0}
                        onChange={(e) => setChecked(e.target.checked ? new Set(slots.map((s: AnyObj) => Number(s.slot))) : new Set())}
                      />
                    </th>
                    <th>slot</th><th>token</th><th>uid / source uid</th><th>abs pos</th><th>ctx idx</th><th>state</th><th>visible</th>
                    <th>dependency revision</th><th>bytes</th><th>KV heads (shared Q heads · bytes · norms · fresh delta)</th><th>fresh slot delta</th>
                  </tr>
                </thead>
                <tbody>
                  {slots.map((s: AnyObj) => (
                    <tr
                      key={s.slot}
                      className={`click ${selectedSlot === s.slot ? "sel" : ""}`}
                      data-testid={`cache-slot-row-${s.slot}`}
                      onClick={() => setSlotSelected(Number(s.slot))}
                    >
                      <td>
                        <input
                          type="checkbox"
                          aria-label={`Select slot ${s.slot}`}
                          data-testid={`cache-slot-check-${s.slot}`}
                          checked={checked.has(Number(s.slot))}
                          onClick={(e) => e.stopPropagation()}
                          onChange={(e) => toggleChecked(Number(s.slot), e.target.checked)}
                        />
                      </td>
                      <td className="num">{String(s.slot)}</td>
                      <td><span className="chip-tok">{showWs(String(s.text ?? ""))}</span> <span className="faint">#{String(s.id)}</span></td>
                      <td className="mono small">{String(s.uid)} / {String(s.source_uid)}</td>
                      <td className="num">{fmtCell(s.pos, 4)}{!s.position_matches && s.context_index != null ? <span className="pill warn" title={`current pos ${s.current_pos}`}>≠ current</span> : null}</td>
                      <td className="num">{s.context_index ?? "—"}</td>
                      <td>
                        <span className={`pill ${s.state === "clean" ? "ok" : "warn"}`}>{String(s.state)}</span>
                        {s.implanted && <span className="pill ghost">implanted</span>} {s.copied_from_slot != null && <span className="pill accent">copied from {String(s.copied_from_slot)}</span>} {s.hidden && <span className="pill">hidden</span>}
                      </td>
                      <td>{s.visible ? <span className="pill ok">yes</span> : <span className="pill warn">no</span>}<span className="faint small"> {(s.visibility?.reasons || []).join(", ")}</span></td>
                      <td>
                        <span className={`pill ${s.dependency?.matches_current_compute ? "ok" : "warn"}`} title={JSON.stringify(s.dependency)}>
                          {String(s.dependency?.label ?? "—")} → {String(s.dependency?.current_label ?? "—")}
                        </span>
                        {(s.dependency?.mismatch_causes || []).length > 0 && <span className="faint small"> {(s.dependency.mismatch_causes || []).join(", ")}</span>}
                      </td>
                      <td className="num">{fmtBytes(s.bytes)}</td>
                      <td>
                        <div className="row" style={{ gap: 4, flexWrap: "wrap" }}>
                          {(s.kv_heads || []).map((h: AnyObj) => (
                            <span
                              key={h.kv_head}
                              className="pill"
                              title={`KV head ${h.kv_head} shared by Q heads [${(h.shared_query_heads || []).join(",")}] · head bytes ${h.bytes} · fresh KΔ ${fmtCell(h.fresh_k_delta, 4)} · fresh VΔ ${fmtCell(h.fresh_v_delta, 4)} · K norm ${fmtCell(h.k_norm_mean, 4)} · V norm ${fmtCell(h.v_norm_mean, 4)}`}
                            >
                              h{h.kv_head}·q[{(h.shared_query_heads || []).join(",")}]·{fmtBytes(h.bytes)}·K {fmtCell(h.k_norm_mean, 2)}/V {fmtCell(h.v_norm_mean, 2)}·Δ {fmtCell(h.fresh_delta_max, 3) ?? "—"}
                            </span>
                          ))}
                        </div>
                      </td>
                      <td className="num">{fmtCell(s.fresh_delta_max, 4) ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {(pending?.tokens?.length || 0) > 0 && (
            <div style={{ marginTop: 8 }}>
              <span className="label">Pending context tokens (not committed; expected bytes only)</span>
              <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 4 }} data-testid="cache-pending-tokens">
                {(pending.tokens || []).map((t: AnyObj) => (
                  <span key={`${t.context_index}-${t.uid}`} className="pill warn" title={JSON.stringify(t)}>
                    pending #{t.context_index} {showWs(String(t.text))} · uid {t.uid} · pos {fmtCell(t.pos, 3)} · {fmtBytes(t.bytes_if_committed)}
                  </span>
                ))}
              </div>
            </div>
          )}

          {pending?.staged && pending.staged.active && (
            <div style={{ marginTop: 8 }} data-testid="cache-staged-writes">
              <span className="label">Staged PendingPass writes (uncommitted; disappear on abort/invalidate)</span>
              <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 4 }}>
                {(pending.staged.layers_written || []).slice(0, 12).map((l: AnyObj) => (
                  <span key={l.layer_slot} className="pill warn" title={JSON.stringify(l)}>
                    layer slot {l.layer_slot} (L{l.source_layer}) · K {l.k_ready ? "staged" : "—"} {fmtBytes(l.bytes_k)} · V {l.v_ready ? "staged" : "—"} {fmtBytes(l.bytes_v)}
                  </span>
                ))}
                {(pending.staged.layers_written || []).length > 12 && <span className="faint">… {(pending.staged.layers_written || []).length - 12} more</span>}
              </div>
              {(pending.staged.layers_written || [])[0] && (
                <div className="small faint" style={{ marginTop: 4 }}>
                  Pending K/V norms for first staged layer slot {String(pending.staged.layers_written[0].layer_slot)}: K {JSON.stringify(pending.staged.layers_written[0].k_norms)} · V {JSON.stringify(pending.staged.layers_written[0].v_norms)} (uncommitted; committed bytes stay {fmtBytes(pending.committed_bytes)}).
                </div>
              )}
            </div>
          )}

          <div style={{ marginTop: 10 }}>
            <span className="label">Cache read/write event log (newest last · append / reuse / invalidate / evict / rebuild / edits)</span>
            <div className="scroll-x" style={{ maxHeight: 220, overflowY: "auto", marginTop: 4 }} data-testid="cache-events-list">
              {events.length === 0 ? (
                <span className="faint">No cache events recorded yet.</span>
              ) : (
                <table className="t small">
                  <thead><tr><th>seq</th><th>op</th><th>summary</th><th>version</th><th>bytes</th><th>hits/misses</th><th>revision</th></tr></thead>
                  <tbody>
                    {events.slice(-80).map((ev: AnyObj) => {
                      const bits: string[] = [];
                      if (ev.reason) bits.push(String(ev.reason));
                      if (ev.slots_added) bits.push(`+${ev.slots_added}`);
                      if (Array.isArray(ev.slots)) bits.push(`slots [${ev.slots.join(",")}]`);
                      if (Array.isArray(ev.slots) && ev.op === "append") bits.push(`tokens [${ev.slots.map((j: number) => (slots[j] ? showWs(String(slots[j].text)) : "?")).join(" ")}]`);
                      if (Array.isArray(ev.removed)) bits.push(`removed [${ev.removed.map((r: AnyObj) => r.uid ?? r.slot ?? "?").join(",")}]`);
                      if (ev.slots_before != null && ev.slots_after != null) bits.push(`slots ${ev.slots_before}→${ev.slots_after}`);
                      if (ev.hits_delta != null || ev.misses_delta != null) bits.push(`Δ hits/misses ${ev.hits_delta ?? 0}/${ev.misses_delta ?? 0}`);
                      if (ev.reason === "context_truncate" && ev.kept_prefix != null) bits.push(`kept prefix ${ev.kept_prefix}`);
                      if (ev.factor != null) bits.push(`factor ${fmtCell(ev.factor, 4)}`);
                      if (ev.std != null) bits.push(`std ${fmtCell(ev.std, 4)} seed ${ev.seed}`);
                      if (ev.size != null) bits.push(`size ${ev.size}`);
                      if (ev.src != null && ev.dst != null) bits.push(`slot ${ev.src} → ${ev.dst}`);
                      return (
                        <tr key={`${ev.seq}-${ev.op}`} data-testid={`cache-event-${ev.seq}`}>
                          <td className="num">{String(ev.seq)}</td>
                          <td><span className={`pill ${ev.op === "invalidate" || ev.op === "evict" || ev.op === "window" || ev.op === "stale_mode" ? "warn" : ev.op === "rebuild" || ev.op === "append" ? "ok" : ""}`}>{String(ev.op)}</span></td>
                          <td>{bits.join(" · ") || "—"}</td>
                          <td className="num">{String(ev.version ?? "—")}</td>
                          <td className="num">{ev.bytes_after != null ? fmtBytes(ev.bytes_after) : ev.bytes_added != null ? `+${fmtBytes(ev.bytes_added)}` : "—"}</td>
                          <td className="num">{ev.total_hits != null ? `${ev.total_hits}/${ev.total_misses}` : "—"}</td>
                          <td className="num">{String(ev.revision ?? "—")}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        </Card>
      )}

      {inspectData && selectedSlot != null && selectedCell && (
        <Card
          title={`Stored cell detail · slot ${selectedSlot} · layer slot ${layerSlot} · KV head ${kvHead}`}
          info="cache_slot"
          hint={selectedCell.error ? "cell unavailable" : `${String(selectedCell.state)} · visible committed K/V vs fresh recomputation`}
        >
          {selectedCell.error ? (
            <span className="faint">{String(selectedCell.error)}</span>
          ) : (
            <div className="col" style={{ gap: 6 }} data-testid="cache-cell-detail">
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                <span className="pill">source layer L{String(selectedCell.source_layer)} (slot {String(selectedCell.layer_slot)})</span>
                <span className="pill">Q heads sharing KV head {String(selectedCell.kv_head)}: shared group [{((slots.find((s: AnyObj) => Number(s.slot) === Number(selectedSlot))?.kv_heads || []).find((h: AnyObj) => Number(h.kv_head) === Number(kvHead))?.shared_query_heads || []).join(",")}]</span>
                <span className="pill">bytes {fmtBytes(selectedCell.bytes)}</span>
                <span className="pill">uid {String(selectedCell.uid)} / src {String(selectedCell.source_uid)} · pos {fmtCell(selectedCell.pos, 4)}</span>
                <span className="pill">dep {String(selectedCell.dependency?.label ?? "—")}</span>
              </div>
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                <StatPill label="stored K norm">{fmtCell(selectedCell.k_norm, 6)}</StatPill>
                <StatPill label="stored V norm">{fmtCell(selectedCell.v_norm, 6)}</StatPill>
                <StatPill label="fresh available">{String(!!selectedCell.fresh_available)}</StatPill>
                <StatPill label="fresh K norm">{fmtCell(selectedCell.fresh_k_norm, 6)}</StatPill>
                <StatPill label="fresh V norm">{fmtCell(selectedCell.fresh_v_norm, 6)}</StatPill>
                <span className={`pill ${selectedCell.fresh_available && selectedCell.k_err <= 1e-4 && selectedCell.v_err <= 1e-4 ? "ok" : "warn"}`}>
                  fresh KΔ {fmtCell(selectedCell.k_err, 6)} · VΔ {fmtCell(selectedCell.v_err, 6)}
                </span>
              </div>
              <div className="grid2">
                <details>
                  <summary className="small">Committed K vector ({Array.isArray(selectedCell.k) ? selectedCell.k.length : 0} dims) &amp; fresh K</summary>
                  <div className="mono small" style={{ wordBreak: "break-all" }}>[{(selectedCell.k || []).map((v: any) => fmtCell(v, 5)).join(", ")}]</div>
                  {selectedCell.fresh_k && <div className="mono small" style={{ wordBreak: "break-all" }}>fresh: [{(selectedCell.fresh_k || []).map((v: any) => fmtCell(v, 5)).join(", ")}]</div>}
                </details>
                <details>
                  <summary className="small">Committed V vector ({Array.isArray(selectedCell.v) ? selectedCell.v.length : 0} dims) &amp; fresh V</summary>
                  <div className="mono small" style={{ wordBreak: "break-all" }}>[{(selectedCell.v || []).map((v: any) => fmtCell(v, 5)).join(", ")}]</div>
                  {selectedCell.fresh_v && <div className="mono small" style={{ wordBreak: "break-all" }}>fresh: [{(selectedCell.fresh_v || []).map((v: any) => fmtCell(v, 5)).join(", ")}]</div>}
                </details>
              </div>
            </div>
          )}
        </Card>
      )}

      <Card
        title="Controllable cache edits & rebuilds"
        info="cache_policy"
        hint="Preview runs on isolated clones; Apply is an explicit live mutation (v1 mutation guard / control owner+cursor+revision+idempotent command)"
        actions={
          <span className="row" style={{ gap: 6, flexWrap: "wrap" }}>
            <span className="pill">selected slots [{Array.from(checked).sort((a, b) => a - b).join(", ")}]</span>
            <span className="pill">explicit preview → apply</span>
          </span>
        }
      >
        <div className="row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center" }}>
          <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <span className="faint">operation</span>
            <select
              className="input"
              style={{ height: 28, padding: "2px 6px" }}
              data-testid="cache-op-select"
              aria-label="cache operation"
              value={op}
              onChange={(e) => { setOp(e.target.value as OpName); setPreviewData(null); setPreviewError(null); setApplyError(null); }}
            >
              {OP_OPTIONS.map((o) => (
                <option key={o} value={o}>{o === "return_to_fresh" ? "return_to_fresh (rebuild clean)" : o === "stale" ? "stale (deliberate stale mode)" : o}</option>
              ))}
            </select>
          </label>
          {op === "copy" && (
            <>
              <NumField label="src slot" value={copySrc} onChange={setCopySrc} testId="cache-copy-src-input" width={60} />
              <NumField label="dst slot" value={copyDst} onChange={setCopyDst} testId="cache-copy-dst-input" width={60} />
            </>
          )}
          {op === "implant" && (
            <>
              <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                <span className="faint">text</span>
                <input
                  className="input"
                  style={{ width: 240, padding: "3px 5px", height: 26 }}
                  data-testid="cache-implant-text-input"
                  aria-label="implant text"
                  value={implantText}
                  onChange={(e) => setImplantText(e.target.value)}
                />
              </label>
              <NumField label="pos_start" value={implantPos} onChange={setImplantPos} testId="cache-implant-pos-input" width={60} />
            </>
          )}
          {op === "noise" && (
            <>
              <NumField label="std" value={noiseStd} onChange={setNoiseStd} testId="cache-noise-std-input" width={64} step={0.1} />
              <NumField label="seed" value={noiseSeed} onChange={setNoiseSeed} testId="cache-noise-seed-input" width={64} />
              <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                <span className="faint">K/V</span>
                <select
                  className="input"
                  style={{ height: 26, padding: "2px 5px" }}
                  data-testid="cache-noise-which-select"
                  aria-label="noise tensors"
                  value={noiseWhich}
                  onChange={(e) => setNoiseWhich(e.target.value as any)}
                >
                  <option value="both">both</option>
                  <option value="k">keys</option>
                  <option value="v">values</option>
                </select>
              </label>
            </>
          )}
          {op === "scale" && <NumField label="factor" value={scaleFactor} onChange={setScaleFactor} testId="cache-scale-factor-input" width={74} step={0.1} />}
          {op === "window" && <NumField label="window size" value={windowSize} onChange={setWindowSize} testId="cache-window-size-input" width={60} />}
          {op === "reorder" && (
            <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              <span className="faint">order</span>
              <input
                className="input"
                style={{ width: 120, padding: "3px 5px", height: 26 }}
                placeholder="e.g. 1,0,2"
                data-testid="cache-reorder-input"
                aria-label="reorder permutation"
                value={reorderText}
                onChange={(e) => setReorderText(e.target.value)}
              />
            </label>
          )}
          <button
            type="button"
            className="btn sm"
            data-testid="cache-preview-btn"
            disabled={(mode === "control" && (!controlPausedReady || steppingHeld)) || applying || previewLoading}
            onClick={() => void previewOperation()}
          >
            {previewLoading ? "Previewing…" : `Preview ${op}`}
          </button>
          <button
            type="button"
            className="btn sm primary"
            data-testid="cache-apply-btn"
            disabled={
              applying || previewLoading || !previewData || stalePreview || previewOnlyOp ||
              (mode === "control" && (!controlPausedReady || steppingHeld || !safeBoundary))
            }
            title={
              !previewData ? "Preview the operation first from the current revision"
                : stalePreview ? "Preview is stale; preview again"
                  : previewOnlyOp ? "Preview-only here; use Step/Run for real forward appends"
                    : mode === "control" && !safeBoundary ? String(boundary?.message || "Not at a safe cache boundary")
                      : "Apply the previewed operation to the live cache atomically"
            }
            onClick={() => void applyOperation()}
          >
            {applying ? "Applying…" : "Apply previewed edit to live cache"}
          </button>
          <span className="small faint">
            {op === "stale"
              ? "Marks committed slots stale and switches policy to keep; persistent warning remains until return_to_fresh."
              : op === "return_to_fresh"
                ? "Switches policy to truncate and rebuilds the cache from the current context through the real forward pass."
                : op === "window"
                  ? "Keeps only the latest N absolute-position slots; evicts older slots (recomputed on next pass)."
                  : op === "append"
                    ? "Preview only for appends: use Step/Run in the control or v1 Process pending tokens to commit real writes."
                    : "Selected slots come from the timeline checkboxes above."}
          </span>
        </div>

        {previewError && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="cache-preview-error">
            <strong>Preview rejected</strong><span>{previewError}</span>
          </div>
        )}
        {applyError && (
          <div className="dbg-alert dbg-alert-error" role="alert" data-testid="cache-apply-error">
            <strong>Live apply rejected</strong><span>{applyError}</span>
          </div>
        )}
        {notice && (
          <div className="dbg-alert dbg-alert-info" role="status" data-testid="cache-notice"><span>{notice}</span></div>
        )}

        {previewData && (
          <div className="col" style={{ gap: 6, marginTop: 8, borderTop: "1px solid var(--border)", paddingTop: 8 }} data-testid="cache-preview-result">
            <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className="pill accent">isolated preview · {String(previewData.op)}</span>
              <span className="pill">parent untouched {String(!!previewData.parent_untouched)}</span>
              <span className="pill">explicit commit required {String(!!previewData.explicit_commit_required)}</span>
              {stalePreview && <span className="pill warn" data-testid="cache-preview-stale-pill">stale candidate — preview again</span>}
              {previewData.warnings?.length > 0 && <span className="pill warn">warnings after: {previewData.warnings.length}</span>}
            </div>
            <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="cache-preview-cost">
              <span className="pill">bytes {fmtBytes(previewCost?.bytes_before)} → {fmtBytes(previewCost?.bytes_after)} (Δ {fmtCell(previewCost?.bytes_delta)})</span>
              <span className="pill">slots {String(previewCost?.slots_before)} → {String(previewCost?.slots_after)}</span>
              <span className="pill">projected slots after commit {String(previewCost?.projected_after_commit_slots ?? "—")} · {fmtBytes(previewCost?.projected_after_commit_bytes)}</span>
              <span className="pill">staged bytes after {fmtBytes(previewCost?.staged_bytes_after ?? 0)}</span>
            </div>
            {previewEffect?.cached_vs_fresh_after && (
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }} data-testid="cache-preview-effect">
                <span className="pill">before cached vs fresh: {String(previewEffect.cached_vs_fresh_before?.parity_matches ? "match" : "DIFF")} · maxΔ {fmtCell(previewEffect.cached_vs_fresh_before?.max_abs_diff, 6)}</span>
                <span className={`pill ${previewEffect.cached_vs_fresh_after?.parity_matches ? "ok" : "warn"}`}>after cached vs fresh: {String(previewEffect.cached_vs_fresh_after?.parity_matches ? "match" : "DIFF")} · maxΔ {fmtCell(previewEffect.cached_vs_fresh_after?.max_abs_diff, 6)}</span>
                <span className="pill">before top {String(previewEffect.before_cached_top?.top1_text ?? "—")} → after top {String(previewEffect.after_cached_top?.top1_text ?? "—")}</span>
                <span className={`pill ${previewEffect.top_prediction_changed ? "warn" : ""}`}>top prediction changed: {String(!!previewEffect.top_prediction_changed)}</span>
              </div>
            )}
            {previewData.after?.stale_mode && (
              <div className="small faint">
                After state: policy {String(previewData.after.stale_mode.policy)} · stale slots [{(previewData.after.stale_mode.stale_slots || []).join(", ")}] · ghost [{(previewData.after.stale_mode.ghost_slots || []).join(", ")}] · edited [{(previewData.after.stale_mode.edited_slots || []).join(", ")}] · masked [{(previewData.after.stale_mode.masked_slots || []).join(", ")}].
              </div>
            )}
          </div>
        )}

        {lastApply && (
          <div className="col" style={{ gap: 4, marginTop: 8, borderTop: "1px solid var(--border)", paddingTop: 8 }} data-testid="cache-last-apply">
            <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className="pill accent">last applied live edit</span>
              <span className="pill">op {String(lastApply.op ?? lastApply.mutation?.op ?? "—")}</span>
              {lastApply.event_index != null && <span className="pill">edit event {String(lastApply.event_index)}</span>}
              {lastApply.checkpoint_id && <span className="pill">checkpoint {String(lastApply.checkpoint_id)} (event {String(lastApply.checkpoint_event_index)})</span>}
              {lastApply.replay && <span className={`pill ${lastApply.replay.truthful ? "ok" : "warn"}`}>replay truthful {String(!!lastApply.replay.truthful)}</span>}
              {lastApply.command && <span className="pill">command {String(lastApply.command.id)} · replayed {String(!!lastApply.command.replayed)}</span>}
              <span className="pill">bytes {fmtBytes(lastApply.cost?.bytes_before)} → {fmtBytes(lastApply.cost?.bytes_after)} (Δ {fmtCell(lastApply.cost?.bytes_delta)})</span>
              <span className="pill">slots {String(lastApply.cost?.slots_before)} → {String(lastApply.cost?.slots_after)}</span>
            </div>
            <div className="small faint">
              {lastApply.replay?.note ? String(lastApply.replay.note) : "Applied through the v1 mutation guard with an idempotent command id."}
            </div>
          </div>
        )}

        <div style={{ marginTop: 12, borderTop: "1px solid var(--border)", paddingTop: 10 }} data-testid="cache-middle-edit">
          <div className="row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <span className="label">Simulate editing a middle token → verify unaffected prefix &amp; rebuilt suffix (isolated preview)</span>
            <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              <span className="faint">edit</span>
              <select
                className="input"
                style={{ height: 26, padding: "2px 5px" }}
                data-testid="cache-mid-kind-select"
                aria-label="middle edit kind"
                value={midKind}
                onChange={(e) => setMidKind(e.target.value as any)}
              >
                <option value="replace">replace token ID</option>
                <option value="delete">delete token</option>
                <option value="hide">hide key</option>
                <option value="set_pos">set position</option>
              </select>
            </label>
            <NumField label="index" value={midIndex} onChange={setMidIndex} testId="cache-mid-index-input" width={56} />
            {midKind === "replace" && <NumField label="new token id" value={midId} onChange={setMidId} testId="cache-mid-id-input" width={80} />}
            {midKind === "set_pos" && <NumField label="pos" value={midPos} onChange={setMidPos} testId="cache-mid-pos-input" width={64} />}
            <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              <span className="faint">policy</span>
              <select
                className="input"
                style={{ height: 26, padding: "2px 5px" }}
                data-testid="cache-mid-policy-select"
                aria-label="middle edit cache policy"
                value={midPolicy}
                onChange={(e) => setMidPolicy(e.target.value as any)}
              >
                <option value="truncate">truncate (fresh prefix)</option>
                <option value="keep">keep (deliberate stale)</option>
              </select>
            </label>
            <label className="small" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              <input type="checkbox" data-testid="cache-mid-rebuild-check" checked={midRebuild} onChange={(e) => setMidRebuild(e.target.checked)} />
              <span className="faint">rebuild suffix</span>
            </label>
            <button
              type="button"
              className="btn sm"
              data-testid="cache-mid-preview-btn"
              disabled={midLoading || (mode === "control" && (!controlPausedReady || steppingHeld))}
              onClick={() => void previewMiddleEdit()}
            >
              {midLoading ? "Previewing…" : "Preview middle-token edit"}
            </button>
          </div>
          {midError && (
            <div className="dbg-alert dbg-alert-error" role="alert" data-testid="cache-mid-error">
              <strong>Middle-token preview rejected</strong><span>{midError}</span>
            </div>
          )}
          {midPreview && midEditInfo && (
            <div className="col" style={{ gap: 6, marginTop: 6 }} data-testid="cache-mid-result">
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                <span className="pill accent">isolated preview · {String(midEditInfo.kind)}</span>
                <span className={`pill ${midEditInfo.prefix_verified ? "ok" : "danger"}`} data-testid="cache-mid-prefix-pill">
                  prefix verified: {String(!!midEditInfo.prefix_verified)} · {String(midEditInfo.prefix_slots_retained)} slot(s) byte-identical
                </span>
                <span className="pill">boundary index {String(midEditInfo.boundary_index)}</span>
                <span className="pill">invalidated slots {String((midEditInfo.invalidated_slots || []).length)}</span>
                <span className="pill">rebuilt suffix {String((midEditInfo.rebuilt_suffix || []).length)} slot(s)</span>
                <span className="pill">policy {String(midEditInfo.policy)} · rebuild {String(!!midEditInfo.rebuild)}</span>
                <span className="pill">bytes Δ {fmtCell(midPreview.cost?.bytes_delta)} · slots {String(midPreview.cost?.slots_before)} → {String(midPreview.cost?.slots_after)}</span>
              </div>
              <div className="small faint">
                Prefix slots [{ (midEditInfo.prefix || []).map((p: AnyObj) => `#${p.context_index} uid ${p.uid} ${p.k_v_equal ? "identical" : "CHANGED"}`).join(" · ") || "none" }]. Invalidated before edit: [{(midEditInfo.invalidated_slots || []).map((r: AnyObj) => `slot ${r.slot_before} uid ${r.uid}`).join(" · ") || "none"}]. Rebuilt suffix:
                {" "}{(midEditInfo.rebuilt_suffix || []).map((r: AnyObj) => `slot ${r.slot} #${r.context_index} ${showWs(String(r.text ?? ""))} (${String(r.dependency?.label ?? "—")}, freshΔ ${fmtCell(r.fresh_delta_max, 3)})`).join(" · ") || "none"}.
              </div>
              <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                <span className="pill">cached-vs-fresh before: {String(midPreview.output_change?.cached_before?.parity_matches ? "match" : "DIFF")} maxΔ {fmtCell(midPreview.output_change?.cached_before?.max_abs_diff, 6)}</span>
                <span className={`pill ${midPreview.output_change?.cached_after?.parity_matches ? "ok" : "warn"}`}>cached-vs-fresh after rebuild: {String(midPreview.output_change?.cached_after?.parity_matches ? "match" : "DIFF")} maxΔ {fmtCell(midPreview.output_change?.cached_after?.max_abs_diff, 6)}</span>
                <span className="pill">event ops added [{(midEditInfo.event_ops_added || []).join(", ") || "none"}]</span>
              </div>
            </div>
          )}
          <div className="small faint" style={{ marginTop: 6 }}>
            This preview edits an isolated clone, reconciles its KV cache according to the chosen policy, optionally rebuilds the pending suffix through the real forward pass, verifies exact K/V byte identity of the unaffected prefix, and leaves live session/control/cache untouched.
          </div>
        </div>
      </Card>
    </div>
  );
}
