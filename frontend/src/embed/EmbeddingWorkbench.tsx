import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { useLab } from "../store";
import { Card, Explain } from "../components/ui";
import { Info } from "../components/Info";
import { VecStrip } from "../components/charts";
import { fmt, vis } from "../lib/color";
import { tokDisplay } from "../panels/ContextPanel";
import { controlApi } from "../control";
import { refreshStatus } from "../debug/controller";

type Mode = "v1" | "control";
type AnyObj = Record<string, any>;

let embCmdSeq = 0;
function newCmd(prefix: string): string {
  embCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${embCmdSeq.toString(36)}`.slice(0, 100);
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

// Background refresh races with a live Debug control stepping: 409 stale/busy is
// transient and retried only after the control settles (never in a tight loop).
function isTransientControlRace(e: any): boolean {
  const info = errInfo(e);
  return info.status === 409 || info.code === "stale" || info.code === "busy";
}

// Selected occurrence UID disappeared because the control context was replaced.
function isGoneOccurrence(e: any): boolean {
  const info = errInfo(e);
  return info.code === "invalid_occurrence" && (
    info.reason === "unknown_uid" || info.reason === "index_out_of_range" ||
    info.reason === "token_mismatch" || info.reason === "index_uid_mismatch"
  );
}

function numOrNull(raw: string): number | null {
  const s = raw.trim();
  if (!s) return null;
  if (!/^-?\d+$/.test(s)) return null;
  const n = Number(s);
  return Number.isSafeInteger(n) ? n : null;
}

function Ribbon({ ribbon, height = 26 }: { ribbon: AnyObj | null | undefined; height?: number }) {
  const vals: AnyObj[] = ribbon?.values || [];
  if (!vals.length) return <span className="faint">no ribbon values</span>;
  const maxAbs = Math.max(...vals.map((b) => Number(b.abs_max) || 0), 1e-9);
  return (
    <div className="row" style={{ gap: 0, flexWrap: "nowrap", height, borderRadius: 4, overflow: "hidden", border: "1px solid var(--border)" }}
      title={`coordinate ribbon · ${ribbon?.blocks} blocks across ${ribbon?.numel} values`}>
      {vals.map((b) => {
        const mean = Number(b.mean) || 0;
        const absMax = Number(b.abs_max) || 0;
        const strength = Math.min(1, absMax / maxAbs);
        const hue = mean >= 0 ? 28 : 214;
        const sat = 35 + 55 * strength;
        const light = 92 - 52 * strength * (0.35 + 0.65 * Math.min(1, Math.abs(mean) / (absMax || 1)));
        return (
          <span key={b.block} style={{ flex: 1, height: "100%", background: `hsl(${hue} ${sat}% ${light}%)` }}
            title={`coords ${b.start}–${b.end - 1}: mean ${fmt(mean, 4)} · ±${fmt(absMax, 4)}`} />
        );
      })}
    </div>
  );
}

function StatLine({ stats }: { stats: AnyObj | null | undefined }) {
  if (!stats) return <span className="faint">—</span>;
  return (
    <span className="faint mono small">
      ‖v‖ <b>{fmt(stats.l2_norm, 4)}</b> · rms {fmt(stats.rms, 4)} · max|v| {fmt(stats.max_abs, 4)}
      {stats.zero_norm ? <span className="pill warn" style={{ marginLeft: 6 }}>zero norm</span> : null}
      {stats.all_finite === false ? <span className="pill danger" style={{ marginLeft: 6 }}>non-finite</span> : null}
    </span>
  );
}

function CosineLine({ dc, labelA, labelB }: { dc: AnyObj | null | undefined; labelA: string; labelB: string }) {
  if (!dc) return null;
  return (
    <div className="small">
      <span className="chip-tok">{labelA}</span> · <span className="chip-tok">{labelB}</span>{" "}
      dot <b className="num">{fmt(dc.dot_product, 5)}</b>{" "}
      · cosine{" "}
      {dc.cosine_defined && dc.cosine != null
        ? <b className="num">{fmt(dc.cosine, 6)}</b>
        : <span className="pill warn" title={dc.note}>undefined (zero norm)</span>}
      {!dc.cosine_defined && dc.zero_norm ? (
        <span className="faint"> zero-norm {[dc.zero_norm.a ? "first" : null, dc.zero_norm.b ? "second" : null].filter(Boolean).join(" & ")}</span>
      ) : null}
    </div>
  );
}

function OccurrencePicker({ occurrences, selectedUid, onPick, lookupId }: {
  occurrences: AnyObj[];
  selectedUid: number | null;
  onPick: (uid: number) => void;
  lookupId: number | null;
}) {
  const matching = occurrences.filter((o) => Number(o.token_id) === Number(lookupId));
  if (!matching.length) {
    return <span className="faint">token #{lookupId} does not occur in the current context; stored row is inspectable, effective input is unavailable</span>;
  }
  return (
    <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
      {matching.map((o) => {
        const sel = selectedUid != null ? Number(o.uid) === Number(selectedUid) : false;
        return (
          <button key={o.uid} type="button" className={`btn sm ${sel ? "primary" : ""}`}
            onClick={() => onPick(Number(o.uid))}
            title={`context index ${o.index} · uid ${o.uid} · pos ${o.position} · source ${o.source_identity}${o.encoding_source ? ` · encoding ${o.encoding_source}` : ""}`}>
            <span className="mono">#{o.index}</span>{" "}
            <span>{tokDisplay(o.text)}</span>{" "}
            <span className="faint">uid {o.uid}</span>
            {o.duplicate_token_id_count > 1 && <span className="pill" style={{ marginLeft: 4 }}>×{o.duplicate_token_id_count}</span>}
            {o.duplicate_source_identity && <span className="pill warn" style={{ marginLeft: 4 }} title="same source span/text maps to multiple tokens; identities stay distinct by index + UID">dup source</span>}
          </button>
        );
      })}
    </div>
  );
}

export function EmbeddingWorkbench({ mode, compact = false }: { mode: Mode; compact?: boolean }) {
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

  const initialId = useMemo(() => {
    const st = useLab.getState();
    if (mode === "control") {
      const ids = st.debug.snapshot?.run?.prompt?.encoding?.ids;
      if (Array.isArray(ids) && ids.length) return String(ids[ids.length - 1]);
    }
    const sp = st.selPos;
    const sel = sp != null ? st.state?.tokens?.[sp] : undefined;
    const first = st.state?.tokens?.[0];
    return String(sel?.id ?? first?.id ?? 3);
  }, [mode]);
  const initialUid = useMemo(() => {
    // Control workspaces bind occurrences by UID and auto-select the first
    // occurrence of the looked-up token; carrying a stale v1 selection over
    // into Debug only caused avoidable 404s when the context advanced.
    if (mode === "control") return null;
    const st = useLab.getState();
    const sp = st.selPos;
    const sel = sp != null ? st.state?.tokens?.[sp] : undefined;
    return sel ? Number(sel.uid) : null;
  }, [mode]);

  const [tokenInput, setTokenInput] = useState(initialId);
  const [lookupId, setLookupId] = useState<number | null>(numOrNull(initialId));
  const [selectedUid, setSelectedUid] = useState<number | null>(initialUid);
  const selectedUidRevRef = useRef<number | null>(null);
  const [compareInput, setCompareInput] = useState("");
  const [compareId, setCompareId] = useState<number | null>(null);
  const [inspectData, setInspectData] = useState<AnyObj | null>(null);
  const [inspectError, setInspectError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [refreshNonce, setRefreshNonce] = useState(0);

  const [neighborSource, setNeighborSource] = useState<"effective" | "stored" | "scaled">("effective");
  const [neighborQuery, setNeighborQuery] = useState("");
  const [neighborOffset, setNeighborOffset] = useState(0);
  const [neighborK, setNeighborK] = useState("12");
  const [neighbors, setNeighbors] = useState<AnyObj | null>(null);
  const [neighborsError, setNeighborsError] = useState<string | null>(null);
  const [neighborsLoading, setNeighborsLoading] = useState(false);

  const [valuesSource, setValuesSource] = useState<"stored" | "scaled" | "effective">("effective");
  const [valuesQ, setValuesQ] = useState("");
  const [valuesOffset, setValuesOffset] = useState(0);
  const [valuesData, setValuesData] = useState<AnyObj | null>(null);
  const [valuesError, setValuesError] = useState<string | null>(null);
  const [valuesLoading, setValuesLoading] = useState(false);

  const [scope, setScope] = useState<"occurrence" | "row">("occurrence");
  const [editMode, setEditMode] = useState<"interpolate" | "arithmetic" | "swap" | "noise" | "scale">("interpolate");
  const [otherInput, setOtherInput] = useState("");
  const [alphaInput, setAlphaInput] = useState("0.5");
  const [stdInput, setStdInput] = useState("0.1");
  const [seedInput, setSeedInput] = useState("1");
  const [factorInput, setFactorInput] = useState("0.5");
  const [terms, setTerms] = useState<{ token_id: string; coef: string }[]>([{ token_id: "", coef: "1" }]);
  const [targetInput, setTargetInput] = useState("");
  const [preview, setPreview] = useState<AnyObj | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<AnyObj | null>(null);
  const [workspace, setWorkspace] = useState<AnyObj | null>(null);

  const controlReady = mode !== "control" || (!!snap && !!cap && !ownershipLost);
  const controlPausedReady = controlReady && !!snap && (snap.state === "ready" || snap.state === "paused") && !snap.closed;
  const snapKey = mode === "control" && snap
    ? `${snap.control_id}:${snap.revision}:${snap.cursor}:${snap.state}:${snap.session_revision ?? ""}:${(snap as AnyObj).embedding?.revision ?? 0}`
    : "";
  const workRev = mode === "control" ? snapKey : `${labRev}:${labState?.revision ?? 0}`;

  const selectedOcc = inspectData?.selected_occurrence || null;
  const occurrences: AnyObj[] = inspectData?.occurrences || [];
  const activeWorkspace = workspace ?? inspectData?.workspace ?? null;
  const workspaceRev = Number(activeWorkspace?.revision ?? 0);
  const inspectBind = inspectData?.bind || inspectData?.binding || {};
  const sessionRev = Number(inspectBind.session_revision ?? inspectData?.session_revision ?? labState?.revision ?? 0);
  const liveSessionRev = Number(labState?.revision ?? 0);
  const inspectWorkspaceRev = Number(inspectData?.workspace_revision ?? inspectData?.workspace?.revision ?? 0);
  const staleInspect = !!inspectData && (
    mode === "v1"
      ? Number(inspectBind.session_revision ?? inspectData?.session_revision) !== liveSessionRev || inspectWorkspaceRev !== workspaceRev
      : (inspectData?.revision != null && snap?.revision != null && Number(inspectData.revision) !== Number(snap.revision)) ||
        (inspectData?.cursor != null && snap?.cursor != null && String(inspectData.cursor) !== String(snap.cursor)) ||
        inspectWorkspaceRev !== workspaceRev
  );

  // A UID is only stable within one control session context; when a step
  // commits a new context/session revision drop an explicitly selected UID so
  // the next settled inspect auto-selects from the current occurrences.
  useEffect(() => {
    if (mode !== "control" || selectedUid == null || !snap) return;
    const rev = selectedUidRevRef.current;
    if (rev != null && Number.isFinite(rev) && Number(snap.session_revision) !== rev) {
      selectedUidRevRef.current = null;
      setSelectedUid(null);
    }
  }, [mode, selectedUid, snap?.session_revision]);

  // Inspect selected row/occurrence. Control auto-refresh waits for pending
  // step/run commands to acknowledge and debounces rapid stepping; stale
  // occurrence identities fall back once and transient 409 races are ignored
  // (the next settled snapshot or the explicit Refresh button refreshes).
  useEffect(() => {
    if (lookupId == null) {
      setInspectData(null);
      setLoading(false);
      return;
    }
    if (mode === "control" && !controlPausedReady) {
      setLoading(false);
      setInspectData(null);
      setInspectError(!snap ? "No live control yet: start a control in Debug to inspect embeddings here." : !controlPausedReady ? `Control is ${snap?.state}; pause to inspect embeddings.` : "Control capability unavailable.");
      return;
    }
    if (mode === "control" && pendingBusy) {
      // Keep showing the bound data as stale while a command is being acknowledged.
      setLoading(false);
      return;
    }
    let cancelled = false;
    let ctrl: AbortController | null = null;
    setLoading(true);
    setInspectError(null);
    const timer = window.setTimeout(async () => {
      ctrl = new AbortController();
      const requestedUid = selectedUid;
      try {
        const params: AnyObj = { token_id: lookupId };
        if (selectedUid != null) params.uid = selectedUid;
        if (compareId != null) params.compare_token_id = compareId;
        let body: AnyObj;
        if (mode === "v1") {
          body = await api.post<AnyObj>("/embeddings/inspect", params, { signal: ctrl.signal });
        } else {
          body = await controlApi.embeddingPreview({
            control_id: snap!.control_id,
            owner_capability: cap!,
            command_id: newCmd("emb-inspect"),
            expected_revision: snap!.revision,
            cursor: snap!.cursor,
            op: "inspect",
            params,
          }, { signal: ctrl.signal });
        }
        if (cancelled) return;
        setInspectData(body);
        if (body.workspace) setWorkspace(body.workspace);
        const occ = body.selected_occurrence;
        if (requestedUid != null && (!occ || Number(occ.uid) !== Number(requestedUid))) {
          selectedUidRevRef.current = null;
          setSelectedUid(occ ? Number(occ.uid) : null);
        }
      } catch (e: any) {
        if (cancelled || ctrl.signal.aborted || isAbortError(e)) return;
        if (isGoneOccurrence(e) && requestedUid != null) {
          // The bound occurrence no longer exists in the current context: drop
          // the stale UID once; the state change triggers a single fallback.
          if (mode === "control") selectedUidRevRef.current = null;
          setSelectedUid(null);
          setInspectError(null);
          return;
        }
        if (mode === "control" && isTransientControlRace(e)) return;
        setInspectData(null);
        setInspectError(errText(e));
      } finally {
        if (!cancelled) setLoading(false);
      }
    }, mode === "v1" ? 160 : 260);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      ctrl?.abort();
    };
  }, [mode, lookupId, selectedUid, compareId, workRev, controlPausedReady, pendingBusy, cap, snap?.control_id, snap?.revision, snap?.cursor, snap?.state, refreshNonce]);

  // Fetch paged/searchable full values for the selected source vector. Only
  // bound fresh inspect data is eligible; the response snapshot owns the
  // expected revision/cursor so a racing step yields one ignored 409 at most.
  useEffect(() => {
    if (!inspectData || lookupId == null) {
      setValuesData(null);
      setValuesLoading(false);
      return;
    }
    if (valuesSource === "effective" && !selectedOcc) {
      setValuesData(null);
      setValuesError(null);
      setValuesLoading(false);
      return;
    }
    if (mode === "control" && !controlPausedReady) {
      setValuesLoading(false);
      return;
    }
    if (staleInspect || (mode === "control" && pendingBusy)) {
      setValuesLoading(false);
      return;
    }
    let cancelled = false;
    let ctrl: AbortController | null = null;
    setValuesLoading(true);
    setValuesError(null);
    const timer = window.setTimeout(async () => {
      ctrl = new AbortController();
      try {
        const params: AnyObj = {
          token_id: lookupId, source: valuesSource, q: valuesQ, offset: valuesOffset, limit: 12,
        };
        if (valuesSource === "effective" && selectedOcc) params.uid = selectedOcc.uid;
        let body: AnyObj;
        if (mode === "v1") {
          body = await api.post<AnyObj>("/embeddings/values", params, { signal: ctrl.signal });
        } else {
          body = await controlApi.embeddingPreview({
            control_id: snap!.control_id, owner_capability: cap!, command_id: newCmd("emb-values"),
            expected_revision: Number(inspectData.revision ?? snap!.revision),
            cursor: String(inspectData.cursor ?? snap!.cursor),
            op: "values", params,
          }, { signal: ctrl.signal });
        }
        if (!cancelled) setValuesData(body);
      } catch (e: any) {
        if (cancelled || ctrl.signal.aborted || isAbortError(e)) return;
        if (mode === "control" && isTransientControlRace(e)) return;
        if (isGoneOccurrence(e)) return;
        setValuesData(null);
        setValuesError(errText(e));
      } finally {
        if (!cancelled) setValuesLoading(false);
      }
    }, mode === "v1" ? 140 : 220);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      ctrl?.abort();
    };
  }, [mode, inspectData, lookupId, selectedOcc?.uid, valuesSource, valuesQ, valuesOffset, workRev, controlPausedReady, pendingBusy, staleInspect, refreshNonce]);

  const runNeighbors = useCallback(async (override?: { offset?: number; q?: string }) => {
    if (lookupId == null) return;
    if (mode === "control" && !controlPausedReady) return;
    if (neighborSource === "effective" && !selectedOcc) {
      setNeighbors(null);
      setNeighborsError("No effective vector: token has no occurrence in the current context; choose stored/scaled or look up a token that occurs.");
      return;
    }
    setNeighborsLoading(true);
    setNeighborsError(null);
    try {
      const off = override?.offset ?? neighborOffset;
      const q = override?.q ?? neighborQuery;
      const k = Math.max(1, Math.min(64, Number(neighborK) || 12));
      const params: AnyObj = {
        token_id: lookupId, source: neighborSource, q, offset: off, limit: k, k,
      };
      if (neighborSource === "effective" && selectedOcc) params.uid = selectedOcc.uid;
      let body: AnyObj;
      if (mode === "v1") {
        body = await api.post<AnyObj>("/embeddings/neighbors", params);
      } else {
        body = await controlApi.embeddingPreview({
          control_id: snap!.control_id, owner_capability: cap!, command_id: newCmd("emb-neighbors"),
          expected_revision: snap!.revision, cursor: snap!.cursor, op: "neighbors", params,
        });
      }
      setNeighbors(body);
    } catch (e: any) {
      setNeighbors(null);
      setNeighborsError(errText(e));
    } finally {
      setNeighborsLoading(false);
    }
  }, [mode, lookupId, neighborSource, neighborQuery, neighborOffset, neighborK, selectedOcc?.uid, controlPausedReady, snap?.control_id, snap?.revision, snap?.cursor, cap]);

  const formSignature = useMemo(() => JSON.stringify({
    lookupId, selectedUid, scope, editMode, otherInput, alphaInput, stdInput, seedInput, factorInput, terms, targetInput,
  }), [lookupId, selectedUid, scope, editMode, otherInput, alphaInput, stdInput, seedInput, factorInput, terms, targetInput]);
  const lastSig = useRef(formSignature);
  useEffect(() => {
    if (lastSig.current !== formSignature) {
      lastSig.current = formSignature;
      setPreview(null);
      setPreviewError(null);
    }
  }, [formSignature]);

  const buildSpec = useCallback((): { spec?: AnyObj; error?: string } => {
    if (lookupId == null) return { error: "Enter a valid integer token id first." };
    const spec: AnyObj = { scope, mode: editMode };
    if (scope === "occurrence") {
      if (!selectedOcc) return { error: "Select a context occurrence for an occurrence edit (or switch scope to the shared row)." };
      spec.uid = Number(selectedOcc.uid);
      spec.index = Number(selectedOcc.index);
      spec.token_id = Number(selectedOcc.token_id);
    } else {
      spec.token_id = lookupId;
    }
    if (editMode === "interpolate" || editMode === "swap") {
      const other = numOrNull(otherInput);
      if (other == null) return { error: "Enter an integer token id for the other row." };
      spec.other_token_id = other;
      if (editMode === "interpolate") {
        const a = Number(alphaInput);
        if (!Number.isFinite(a)) return { error: "alpha must be a finite number." };
        spec.alpha = a;
      }
    } else if (editMode === "arithmetic") {
      const parsed: { token_id: number; coef: number }[] = [];
      for (const t of terms) {
        if (!t.token_id.trim() && !t.coef.trim()) continue;
        const tid = numOrNull(t.token_id);
        const coef = Number(t.coef);
        if (tid == null) return { error: `Term token id must be an integer (got ${JSON.stringify(t.token_id)}).` };
        if (!Number.isFinite(coef)) return { error: "Term coefficient must be a finite number." };
        parsed.push({ token_id: tid, coef });
      }
      if (!parsed.length) return { error: "Arithmetic needs at least one term." };
      spec.terms = parsed;
    } else if (editMode === "noise") {
      const std = Number(stdInput);
      const seed = numOrNull(seedInput);
      if (!Number.isFinite(std) || std < 0) return { error: "std must be a finite number >= 0." };
      if (seed == null) return { error: "seed must be an integer." };
      spec.std = std;
      spec.seed = seed;
    } else if (editMode === "scale") {
      const f = Number(factorInput);
      if (!Number.isFinite(f)) return { error: "factor must be a finite number." };
      spec.factor = f;
    }
    if (targetInput.trim()) {
      const tid = numOrNull(targetInput);
      if (tid == null) return { error: "target token id must be a blank or integer id." };
      spec.target_token_id = tid;
    }
    return { spec };
  }, [lookupId, selectedOcc, scope, editMode, otherInput, alphaInput, stdInput, seedInput, factorInput, terms, targetInput]);

  const previewEdit = async () => {
    const built = buildSpec();
    if (built.error || !built.spec) {
      setPreviewError(built.error || "invalid edit");
      return;
    }
    if (mode === "control" && !controlPausedReady) {
      setPreviewError("Pause the control before previewing edits.");
      return;
    }
    setPreviewLoading(true);
    setPreviewError(null);
    setError(null);
    setNotice(null);
    try {
      let body: AnyObj;
      if (mode === "v1") {
        body = await api.post<AnyObj>("/embeddings/workspace/preview", {
          op: "edit", params: built.spec,
          workspace_id: activeWorkspace?.workspace_id,
          expected_revision: workspaceRev,
          expected_session_revision: sessionRev,
        });
      } else {
        body = await controlApi.embeddingPreview({
          control_id: snap!.control_id, owner_capability: cap!, command_id: newCmd("emb-preview"),
          expected_revision: snap!.revision, cursor: snap!.cursor, op: "edit", params: built.spec,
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
    if (mode === "control" && !controlPausedReady) {
      setError("Pause the control before running embedding workspace commands.");
      return;
    }
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      if (mode === "v1") {
        const body = await api.post<AnyObj>("/embeddings/workspace/command", {
          command_id: newCmd(`emb-${op}`), op, params,
          workspace_id: activeWorkspace?.workspace_id,
          expected_revision: workspaceRev,
          expected_session_revision: sessionRev,
        });
        if (body.state) useLab.getState().setState(body.state);
        if (body.workspace) setWorkspace(body.workspace);
        setLastResult(body);
        setNotice(`${op} committed · workspace rev ${body.workspace_revision ?? body.workspace?.revision ?? "?"} · session rev ${body.session_revision ?? "?"}`);
        if (op === "edit") setPreview(null);
      } else {
        const body = await controlApi.embeddingApply({
          control_id: snap!.control_id, owner_capability: cap!, command_id: newCmd(`emb-${op}`),
          expected_revision: snap!.revision, cursor: snap!.cursor, op, params,
        });
        if (body.embedding) setWorkspace(body.embedding);
        if (body.embedding_result) setLastResult(body.embedding_result);
        setNotice(`${op} committed to isolated candidate workspace · workspace rev ${body.embedding?.revision ?? "?"} · parent control/session untouched`);
        if (op === "edit") setPreview(null);
        await refreshStatus({ quiet: true, reason: "embedding workspace apply" });
      }
    } catch (e: any) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  };

  const applyEdit = async () => {
    const built = buildSpec();
    if (built.error || !built.spec) {
      setError(built.error || "invalid edit");
      return;
    }
    await runCommand("edit", built.spec);
  };

  const submitLookup = () => {
    const id = numOrNull(tokenInput);
    if (id == null) {
      setInspectError("Token id must be an integer (negative ids are rejected as out of vocabulary by the server).");
      setInspectData(null);
      setLookupId(null);
      return;
    }
    selectedUidRevRef.current = null;
    setLookupId(id);
    setSelectedUid(null);
    setNeighbors(null);
    setNeighborOffset(0);
    setValuesOffset(0);
    setPreview(null);
  };

  const submitCompare = () => {
    if (!compareInput.trim()) {
      setCompareId(null);
      return;
    }
    const id = numOrNull(compareInput);
    if (id == null) {
      setInspectError("Compare token id must be an integer.");
      return;
    }
    setCompareId(id);
  };

  const lookup = inspectData?.lookup;
  const bind = inspectData?.bind || {};
  const entries: AnyObj[] = activeWorkspace?.entries || [];
  const focus = preview?.focus;

  if (mode === "control" && !snap) {
    return (
      <Card title="Embeddings · v2 debugger" info="embedding">
        <p className="faint">Start a manual control in the Debug tab to inspect embedding rows and isolated occurrence/row edits against that paused run.</p>
      </Card>
    );
  }

  return (
    <div className="col" style={{ gap: 16 }}>
      <Card
        title={<>Trace a token into its embedding row <Info term="embedding" /></>}
        hint={inspectData ? `session rev ${bind.session_revision ?? "?"} · compute rev ${bind.compute_revision ?? "?"} · workspace rev ${workspaceRev}${mode === "control" ? " · isolated" : ""}` : mode === "control" ? "control-bound" : "live v1 branch"}
        actions={
          <span className="row" style={{ gap: 6 }}>
            <input className="input" style={{ width: 96 }} value={tokenInput} onChange={(e) => setTokenInput(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && submitLookup()} aria-label="Token ID lookup"
              placeholder="token id" />
            <button type="button" className="btn sm primary" onClick={submitLookup} disabled={loading}>Look up ID</button>
            <button type="button" className="btn sm" onClick={() => { setInspectError(null); setRefreshNonce((n) => n + 1); }}
              title="Refresh embedding inspection and values at the current control/session revision">Refresh</button>
          </span>
        }
      >
        {inspectError && <div className="dbg-alert dbg-alert-error" role="alert"><strong>Lookup rejected</strong><span>{inspectError}</span></div>}
        {loading && !inspectData && <span className="faint">Inspecting…</span>}
        {inspectData && lookup && (
          <>
            <div className="row" style={{ gap: 6, flexWrap: "wrap", fontSize: 12 }}>
              <span className="pill">session rev {bind.session_revision}</span>
              <span className="pill">compute rev {bind.compute_revision}</span>
              <span className="pill">model v{bind.model_version}</span>
              <span className="pill">seq {bind.sequence}</span>
              <span className="pill">branch {String(bind.branch)}</span>
              <span className="pill">embed_scale {fmt(lookup.embedding_scale?.value, 4)}</span>
              {mode === "control" && <span className="pill accent">control {snap?.control_id} · rev {snap?.revision} · {snap?.cursor}</span>}
              {staleInspect && (
                <span className="pill danger" title="Displayed values belong to an earlier control/session revision; a bounded refresh runs after pending commands settle">
                  stale · refreshing
                </span>
              )}
              {workRev && <span className="faint">bound to revision above; any edit/refresh invalidates older displayed values</span>}
            </div>
            {staleInspect && (
              <div className="dbg-alert dbg-alert-info" role="status">
                <span>
                  Displayed embedding values belong to an earlier bound revision (session/workspace or control cursor); they stay
                  marked stale until the debounced refresh at the settled revision finishes. Use Refresh to retry manually.
                </span>
              </div>
            )}
            <div className="small">
              <b>1 · ID lookup</b>{" "}
              <span className="chip-tok">#{lookup.token.id}</span>{" "}
              <span className="chip-tok">{tokDisplay(lookup.token.text)}</span>{" "}
              piece <span className="mono">{lookup.token.piece}</span>
              {lookup.token.special && <span className="pill" style={{ marginLeft: 4 }}>special</span>}
              <span className="faint"> · tokenizer vocab {inspectData.vocab?.tokenizer_vocab_size} · model vocab {inspectData.vocab?.model_vocab_size} · d={inspectData.vocab?.embedding_dimension}</span>
            </div>
            <div className="small">
              <b>Occurrences</b>{" "}
              <span className="faint">duplicate IDs keep distinct context index + UID identities; select one occurrence:</span>
              <div style={{ marginTop: 4 }}>
                <OccurrencePicker occurrences={occurrences} selectedUid={selectedOcc ? Number(selectedOcc.uid) : selectedUid}
                  lookupId={lookupId} onPick={(uid) => {
                    selectedUidRevRef.current = mode === "control" ? Number(snap?.session_revision ?? NaN) : null;
                    setSelectedUid(uid);
                    setNeighborOffset(0);
                    setPreview(null);
                  }} />
              </div>
            </div>
            <div className="grid2" style={{ gap: 12 }}>
              <div className="col" style={{ gap: 6 }}>
                <div className="small">
                  <b>2 · Actual stored row</b>{" "}
                  <span className="chip-tok">{lookup.stored_row.tensor}</span>{" "}
                  {lookup.stored_row.modified_from_original && <span className="pill warn">modified row</span>}{" "}
                  {lookup.stored_row.workspace_override && <span className="pill accent">isolated candidate</span>}{" "}
                  {!lookup.stored_row.live_model_matches && <span className="pill warn">live model row differs</span>}
                  <div className="faint">{lookup.stored_row.source}</div>
                  <StatLine stats={lookup.stored_row.summary} />
                  <Ribbon ribbon={lookup.stored_row.ribbon} />
                  <VecStrip values={lookup.stored_row.values} height={18} label={`${lookup.stored_row.values?.length ?? 0} stored values`} />
                </div>
                <div className="small">
                  <b>3 · Tied storage</b>{" "}
                  <span className={`pill ${lookup.tied_storage?.shares_storage ? "accent" : ""}`}>
                    {lookup.tied_storage?.shares_storage ? "tied · shares unembedding storage" : "untied"}
                  </span>{" "}
                  <span className="chip-tok">{lookup.tied_storage?.unembedding_tensor}</span> <Info term="tied_embeddings" />
                  <div className="faint">{lookup.tied_storage?.role} — {lookup.tied_storage?.note}</div>
                </div>
                <div className="small">
                  <b>4 · Optional embedding scale</b>{" "}
                  <span className="chip-tok">knob embed_scale = {fmt(lookup.embedding_scale?.value, 6)}</span>{" "}
                  <span className="faint">stored row × scale before soft-token/noise</span>
                  <StatLine stats={lookup.embedding_scale?.summary} />
                  <Ribbon ribbon={lookup.embedding_scale?.ribbon} />
                  {mode === "v1" && (
                    <div className="row" style={{ gap: 4, marginTop: 4 }}>
                      <input className="input" style={{ width: 86 }} defaultValue={String(lookup.embedding_scale?.value ?? 1)}
                        aria-label="Embedding scale knob" id="emb-scale-input" />
                      <button type="button" className="btn sm" onClick={async () => {
                        const el = document.getElementById("emb-scale-input") as HTMLInputElement | null;
                        const v = Number(el?.value);
                        if (!Number.isFinite(v)) { setError("embed_scale must be finite"); return; }
                        try {
                          const res = await useLab.getState().act("/knobs", { embed_scale: v });
                          if (res?.state) useLab.getState().setState(res.state);
                          setNotice(`embed_scale set to ${v}; session recomputed at rev ${res?.revision ?? "?"}`);
                        } catch (e: any) {
                          setError(errText(e));
                        }
                      }}>Set scale</button>
                    </div>
                  )}
                </div>
              </div>
              <div className="col" style={{ gap: 6 }}>
                <div className="small">
                  <b>5 · Soft-token replacement</b> <Info term="soft_token" />
                  <div className="faint">
                    {selectedOcc ? (
                      selectedOcc.applied?.soft_token_replacement?.length ? (
                        <ul style={{ margin: "4px 0 0 16px", padding: 0 }}>
                          {selectedOcc.applied.soft_token_replacement.map((s: AnyObj, i: number) => (
                            <li key={i}><span className="pill">{s.origin}</span> {s.type} · {s.mode} {s.token_id != null ? `#${s.token_id}` : ""} {s.alpha != null ? `α=${s.alpha}` : ""} {s.label ? `· ${s.label}` : ""}</li>
                          ))}
                        </ul>
                      ) : <span className="faint">none active at this occurrence</span>
                    ) : <span className="faint">select an occurrence to see occurrence-scoped replacements</span>}
                  </div>
                </div>
                <div className="small">
                  <b>6 · Noise</b> <Info term="noise" />
                  <div className="faint">
                    {selectedOcc ? (
                      selectedOcc.applied?.noise?.length ? (
                        <ul style={{ margin: "4px 0 0 16px", padding: 0 }}>
                          {selectedOcc.applied.noise.map((s: AnyObj, i: number) => (
                            <li key={i}><span className="pill warn">sampled/seeded</span> {s.type} {s.mode} {s.label || ""} {s.sampling_note ? `· ${s.sampling_note}` : ""}</li>
                          ))}
                        </ul>
                      ) : <span className="faint">none active at this occurrence</span>
                    ) : <span className="faint">no occurrence selected</span>}
                  </div>
                </div>
                <div className="small">
                  <b>7 · Effective vector & first-block input</b> <Info term="vector" />
                  {selectedOcc ? (
                    <>
                      <div>
                        <span className="chip-tok">#{selectedOcc.index} · uid {selectedOcc.uid}</span>{" "}
                        <span className="pill">{selectedOcc.source_identity}</span>{" "}
                        <span className="faint">pos {selectedOcc.position}{selectedOcc.custom_pos ? " (custom)" : ""}</span>
                        {selectedOcc.duplicate_token_id_count > 1 && <span className="pill warn" style={{ marginLeft: 4 }}>duplicate ID ×{selectedOcc.duplicate_token_id_count}</span>}
                      </div>
                      <div className="faint">{selectedOcc.effective?.source}</div>
                      <StatLine stats={selectedOcc.effective?.summary} />
                      <Ribbon ribbon={selectedOcc.effective?.ribbon} />
                      <VecStrip values={selectedOcc.effective?.values || []} height={18} label={`${selectedOcc.effective?.values?.length ?? 0} effective values`} />
                      <CosineLine dc={selectedOcc.effective?.cosine_vs_scaled} labelA="scaled row" labelB="effective" />
                      <div className="faint">
                        first-block input = effective embed output (position metadata: {selectedOcc.first_block_input?.position_is_metadata ? "yes" : "no"};
                        additive position vector: {selectedOcc.first_block_input?.additive_position_vector == null ? "none" : "present"}).
                        {" "}{inspectData.lookup?.position_embedding?.note} <Info term="rope" />
                      </div>
                    </>
                  ) : <span className="faint">This token has no occurrence in the context (stored row only).</span>}
                </div>
              </div>
            </div>
            <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className="small"><b>Compare another token row</b></span>
              <input className="input" style={{ width: 110 }} placeholder="token id" value={compareInput}
                onChange={(e) => setCompareInput(e.target.value)} onKeyDown={(e) => e.key === "Enter" && submitCompare()} aria-label="Compare token id" />
              <button type="button" className="btn sm" onClick={submitCompare}>Compare</button>
              {compareId != null && <button type="button" className="btn sm ghost" onClick={() => { setCompareInput(""); setCompareId(null); }}>Clear</button>}
              {inspectData.compare && (
                <span className="small">
                  vs <span className="chip-tok">#{inspectData.compare.token.id} {tokDisplay(inspectData.compare.token.text)}</span>{" "}
                  <CosineLine dc={inspectData.compare} labelA="effective" labelB="stored row" /> <Info term="cosine_similarity" />
                </span>
              )}
            </div>
            <div className="grid2" style={{ gap: 12 }}>
              <div className="col" style={{ gap: 4 }}>
                <div className="row" style={{ gap: 4 }}>
                  <b className="small">Searchable full values</b>
                  <select className="input" style={{ width: 110 }} value={valuesSource} onChange={(e) => { setValuesSource(e.target.value as any); setValuesOffset(0); }}>
                    <option value="effective">effective</option>
                    <option value="scaled">scaled row</option>
                    <option value="stored">stored row</option>
                  </select>
                  <input className="input" style={{ width: 120 }} placeholder="index or value" value={valuesQ}
                    onChange={(e) => { setValuesQ(e.target.value); setValuesOffset(0); }} aria-label="Search vector values" />
                </div>
                {valuesError && <span className="small" style={{ color: "var(--danger)" }}>{valuesError}</span>}
                {valuesLoading && <span className="faint small">loading values…</span>}
                {!valuesLoading && !valuesError && valuesSource === "effective" && !selectedOcc && (
                  <span className="faint small">No effective vector: this token has no occurrence in the current context; choose stored/scaled or look up a token that occurs.</span>
                )}
                {valuesData && (
                  <>
                    <div className="faint small">
                      {valuesData.source_label} · matched {valuesData.total_matched}/{valuesData.total_values} · rows {valuesData.rows.length ? valuesData.offset + 1 : 0}–{valuesData.offset + valuesData.rows.length}
                    </div>
                    <div className="scroll-x"><table className="t small" aria-label="Vector values">
                      <thead><tr><th>coord</th><th style={{ textAlign: "right" }}>value</th></tr></thead>
                      <tbody>
                        {valuesData.rows.map((r: AnyObj) => (
                          <tr key={r.index}><td className="num">{r.index}</td><td className="num" style={{ textAlign: "right" }}>{r.value}</td></tr>
                        ))}
                      </tbody>
                    </table></div>
                    <div className="row" style={{ gap: 4 }}>
                      <button type="button" className="btn sm" disabled={valuesData.offset <= 0} onClick={() => setValuesOffset(Math.max(0, valuesOffset - 12))}>← prev</button>
                      <button type="button" className="btn sm" disabled={valuesData.offset + 12 >= valuesData.total_matched} onClick={() => setValuesOffset(valuesOffset + 12)}>next →</button>
                    </div>
                  </>
                )}
              </div>
              <div className="col" style={{ gap: 4 }}>
                <div className="row" style={{ gap: 4 }}>
                  <b className="small">Nearest neighbours</b> <Info term="cosine_similarity" />
                  <select className="input" style={{ width: 104 }} value={neighborSource} onChange={(e) => { setNeighborSource(e.target.value as any); setNeighbors(null); setNeighborOffset(0); }}>
                    <option value="effective">effective</option>
                    <option value="stored">stored row</option>
                    <option value="scaled">scaled row</option>
                  </select>
                  <input className="input" style={{ width: 110 }} placeholder="search text/#id" value={neighborQuery}
                    onChange={(e) => setNeighborQuery(e.target.value)} onKeyDown={(e) => e.key === "Enter" && runNeighbors({ offset: 0 })} aria-label="Search neighbours" />
                  <input className="input" style={{ width: 54 }} value={neighborK} onChange={(e) => setNeighborK(e.target.value)} aria-label="Neighbour count" />
                  <button type="button" className="btn sm primary" disabled={neighborsLoading} onClick={() => { setNeighborOffset(0); void runNeighbors({ offset: 0 }); }}>
                    {neighborsLoading ? "Computing…" : "Find neighbours"}
                  </button>
                </div>
                {neighborsError && <span className="small" style={{ color: "var(--danger)" }}>{neighborsError}</span>}
                {neighbors && (
                  <>
                    <div className="faint small">
                      {neighbors.source_label} · query norm {fmt(neighbors.query_norm, 4)} ·{" "}
                      {neighbors.cosine_defined
                        ? `computed ${neighbors.computed_rows}/${neighbors.vocab_size} rows in ${neighbors.chunks} chunk(s) of ${neighbors.chunk_rows} · ${neighbors.memory_note}`
                        : (neighbors.message || neighbors.reason)}
                      {neighbors.zero_norm_rows > 0 ? ` · skipped ${neighbors.zero_norm_rows} zero-norm rows` : ""}
                      {neighbors.search_q ? ` · search “${neighbors.search_q}” matched ${neighbors.matched_total}` : ""}
                    </div>
                    {neighbors.rows.length > 0 && (
                      <div className="scroll-x"><table className="t small" aria-label="Nearest neighbour tokens">
                        <thead><tr><th>token</th><th style={{ textAlign: "right" }}>cosine</th><th style={{ textAlign: "right" }}>dot</th></tr></thead>
                        <tbody>
                          {neighbors.rows.map((n: AnyObj) => (
                            <tr key={n.id}>
                              <td><span className="chip-tok">{tokDisplay(n.text)}</span> <span className="faint">#{n.id}</span></td>
                              <td className="num" style={{ textAlign: "right" }}>{fmt(n.cosine, 5)}</td>
                              <td className="num" style={{ textAlign: "right" }}>{fmt(n.dot, 4)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table></div>
                    )}
                    <div className="row" style={{ gap: 4 }}>
                      <button type="button" className="btn sm" disabled={neighborOffset <= 0} onClick={() => { const off = Math.max(0, neighborOffset - (Number(neighborK) || 12)); setNeighborOffset(off); void runNeighbors({ offset: off }); }}>← prev</button>
                      <button type="button" className="btn sm" disabled={neighborOffset + (Number(neighborK) || 12) >= (neighbors.matched_total ?? neighbors.vocab_size ?? 0)} onClick={() => { const off = neighborOffset + (Number(neighborK) || 12); setNeighborOffset(off); void runNeighbors({ offset: off }); }}>next →</button>
                    </div>
                  </>
                )}
              </div>
            </div>
            {!compact && (
              <Explain title="Embedding pipeline labels">
                <p>Stored row is the current weight-table row; embedding scale is an optional knob; soft-token replacement and noise are occurrence-scoped hooks; the effective vector is the exact embed-hook output from the Python forward pass. Derived dots/cosines use float64 reductions; seeded noise is sampled/deterministic. In this rotary model positions stay metadata for RoPE and add no position vector to the first-block input.</p>
              </Explain>
            )}
          </>
        )}
      </Card>

      <Card
        title={<>Edit one occurrence or all uses of a row <Info term="vector_arithmetic" /></>}
        hint={mode === "control" ? "isolated virtual workspace · parent control & weights stay untouched" : "v1 branch workspace · explicit Apply mutates reversibly (interventions / shared row)"}
        actions={
          <span className="row" style={{ gap: 6 }}>
            <span className="pill">workspace rev {workspaceRev}</span>
            <button type="button" className="btn sm" disabled={busy || !(activeWorkspace?.undo_count > 0)} onClick={() => void runCommand("undo")}>Undo</button>
            <button type="button" className="btn sm" disabled={busy || !(activeWorkspace?.active)} onClick={() => void runCommand("reset")}>Reset</button>
          </span>
        }
      >
        {notice && <div className="dbg-alert dbg-alert-info" role="status"><span>{notice}</span></div>}
        {error && <div className="dbg-alert dbg-alert-error" role="alert"><strong>Error</strong><span>{error}</span></div>}
        <div className="row" style={{ gap: 8, flexWrap: "wrap", alignItems: "end" }}>
          <label className="field">
            <span className="label">Scope</span>
            <select className="input" aria-label="Edit scope" value={scope} onChange={(e) => { setScope(e.target.value as any); setPreview(null); }}>
              <option value="occurrence">This occurrence only (uid {selectedOcc?.uid ?? "—"})</option>
              <option value="row">All uses of row #{lookupId ?? "?"} (shared weight{lookup?.tied_storage?.shares_storage ? " + unembedding" : ""})</option>
            </select>
          </label>
          <label className="field">
            <span className="label">Operation</span>
            <select className="input" aria-label="Edit mode" value={editMode} onChange={(e) => { setEditMode(e.target.value as any); setPreview(null); }}>
              <option value="interpolate">Interpolate towards row</option>
              <option value="arithmetic">Vector arithmetic (+Σ coef·row)</option>
              <option value="swap">Swap rows / replace</option>
              <option value="noise">Seeded perturbation</option>
              <option value="scale">Scale</option>
            </select>
          </label>
          {(editMode === "interpolate" || editMode === "swap") && (
            <label className="field">
              <span className="label">{editMode === "swap" ? "Other token id" : "Towards token id"}</span>
              <input className="input" style={{ width: 96 }} value={otherInput} onChange={(e) => setOtherInput(e.target.value)} aria-label="Other token id" placeholder="token id" />
            </label>
          )}
          {editMode === "interpolate" && (
            <label className="field">
              <span className="label">α (0 = keep, 1 = other)</span>
              <input className="input" style={{ width: 90 }} value={alphaInput} onChange={(e) => setAlphaInput(e.target.value)} aria-label="Interpolation alpha" />
            </label>
          )}
          {editMode === "noise" && (
            <>
              <label className="field">
                <span className="label">relative σ</span>
                <input className="input" style={{ width: 80 }} value={stdInput} onChange={(e) => setStdInput(e.target.value)} aria-label="Noise std" />
              </label>
              <label className="field">
                <span className="label">seed</span>
                <input className="input" style={{ width: 90 }} value={seedInput} onChange={(e) => setSeedInput(e.target.value)} aria-label="Noise seed" />
              </label>
            </>
          )}
          {editMode === "scale" && (
            <label className="field">
              <span className="label">factor</span>
              <input className="input" style={{ width: 80 }} value={factorInput} onChange={(e) => setFactorInput(e.target.value)} aria-label="Scale factor" />
            </label>
          )}
          <label className="field">
            <span className="label">target token id for rank (blank = base argmax)</span>
            <input className="input" style={{ width: 120 }} value={targetInput} onChange={(e) => setTargetInput(e.target.value)} aria-label="Target token id" placeholder="optional" />
          </label>
        </div>
        {editMode === "arithmetic" && (
          <div className="col" style={{ gap: 4 }}>
            <span className="small">Terms: new vector = current + Σ coef × stored row(token id)</span>
            {terms.map((t, i) => (
              <div key={i} className="row" style={{ gap: 4 }}>
                <input className="input" style={{ width: 100 }} placeholder="token id" value={t.token_id}
                  onChange={(e) => setTerms(terms.map((x, j) => j === i ? { ...x, token_id: e.target.value } : x))} aria-label={`Term ${i + 1} token id`} />
                <input className="input" style={{ width: 80 }} placeholder="coef" value={t.coef}
                  onChange={(e) => setTerms(terms.map((x, j) => j === i ? { ...x, coef: e.target.value } : x))} aria-label={`Term ${i + 1} coefficient`} />
                {terms.length > 1 && <button type="button" className="btn sm ghost" onClick={() => setTerms(terms.filter((_, j) => j !== i))}>remove</button>}
              </div>
            ))}
            {terms.length < 4 && (
              <div><button type="button" className="btn sm" onClick={() => setTerms([...terms, { token_id: "", coef: "1" }])}>Add term</button></div>
            )}
          </div>
        )}
        <div className="row" style={{ gap: 8 }}>
          <button type="button" className="btn primary" disabled={previewLoading || busy || !lookupId || (mode === "control" && !controlPausedReady)} onClick={() => void previewEdit()}>
            {previewLoading ? "Previewing…" : "Preview (read-only)"}
          </button>
          <button type="button" className="btn" disabled={busy || !lookupId || (mode === "control" && !controlPausedReady)} onClick={() => void applyEdit()}>
            {busy ? "Applying…" : mode === "control" ? "Apply to isolated workspace" : "Apply to v1 branch"}
          </button>
          {preview && (
            <span className="faint small">
              preview bound to session rev {preview.bind?.session_revision ?? sessionRev} · workspace rev {preview.workspace_revision ?? workspaceRev} · explicit commit required
            </span>
          )}
        </div>
        {previewError && <div className="dbg-alert dbg-alert-error" role="alert"><strong>Preview rejected</strong><span>{previewError}</span></div>}
        {preview && focus && (
          <div className="col" style={{ gap: 8 }}>
            <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
              <span className="pill accent">{preview.edit?.label || preview.edit?.mode}</span>
              <span className="pill">{preview.scope} scope</span>
              {preview.parent_untouched && <span className="pill ok">parent untouched</span>}
              {preview.would_mutate?.weights ? <span className="pill warn">shared row weight edit</span> : <span className="pill">occurrence edit (weights untouched)</span>}
              {preview.would_mutate?.unembedding_when_tied && <span className="pill warn">tied unembedding changes</span>}
              {preview.warnings?.map((w: string) => <span key={w} className="pill danger">{w}</span>)}
            </div>
            <div className="small faint">{preview.would_mutate?.description}</div>
            <div className="grid2" style={{ gap: 12 }}>
              <div className="col" style={{ gap: 4 }}>
                <b className="small">Before → after {focus.kind === "occurrence" ? `effective vector at occurrence #${focus.index} (uid ${focus.uid})` : `stored row #${focus.token_id}`}</b>
                <div className="small"><b>before</b> <StatLine stats={focus.before?.summary} /></div>
                <div className="small"><b>after</b>{" "}
                  {preview.parent_untouched && preview.scope === "row" ? "(derived candidate) " : ""}
                  <StatLine stats={focus.after?.summary} />
                </div>
                <Ribbon ribbon={focus.after?.ribbon} />
                <VecStrip values={focus.after?.values || []} height={16} label="after values" />
                <div className="small mono">
                  Δ‖v‖ <b>{fmt(focus.delta?.l2_delta, 5)}</b> · max|Δ| {fmt(focus.delta?.max_abs_delta, 5)} · changed {String(focus.delta?.changed)}
                </div>
                <CosineLine dc={focus.cosine} labelA="before" labelB="after" />
                {focus.derived_noise && <div className="faint small">{focus.derived_noise.labels?.sampled}</div>}
                {focus.kind === "occurrence" && (
                  <div className="faint small">
                    stored row untouched: {String(preview.tied_effects?.stored_row_unchanged)} · sibling occurrences unchanged: {String(preview.tied_effects?.siblings_unchanged)} · changes at positions [{preview.first_block_input?.changed_positions?.join(", ") || "none"}]
                  </div>
                )}
                {focus.kind === "row" && (
                  <div className="faint small">
                    affected occurrences at [{focus.workspace_occurrences?.affected_occurrences?.join(", ") || "none"}] · {preview.tied_effects?.note}
                  </div>
                )}
              </div>
              <div className="col" style={{ gap: 4 }}>
                <b className="small">First-block input comparison</b>
                <div className="faint small">
                  {preview.first_block_input?.changed_position_count} position(s) changed · {preview.first_block_input?.unchanged_position_count} unchanged · positions are metadata (additive vector: {preview.first_block_input?.additive_position_vector == null ? "none" : "present"})
                </div>
                {preview.first_block_input?.positions?.length > 0 && (
                  <div className="scroll-x"><table className="t small" aria-label="First-block input comparison">
                    <thead><tr><th>#</th><th>token</th><th>changed</th><th style={{ textAlign: "right" }}>Δ L2</th></tr></thead>
                    <tbody>
                      {preview.first_block_input.positions.map((p: AnyObj) => (
                        <tr key={p.index}>
                          <td className="num">{p.index}<span className="faint"> uid {p.uid}</span></td>
                          <td className="mono">#{p.token_id}</td>
                          <td>{p.changed ? <span className="pill warn">changed</span> : <span className="pill">fixed</span>}</td>
                          <td className="num" style={{ textAlign: "right" }}>{fmt(p.delta?.l2_delta, 5)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table></div>
                )}
                <b className="small" style={{ marginTop: 4 }}>Target rank (next-token logits)</b>
                {preview.target_rank?.target ? (
                  <>
                    <div className="faint small">
                      target <span className="chip-tok">#{preview.target_rank.target.id} {tokDisplay(preview.target_rank.target.text)}</span>{" "}
                      ({preview.target_rank.target.source}) · {preview.target_rank.semantics}
                    </div>
                    <div className="scroll-x"><table className="t small" aria-label="Target rank before and after">
                      <thead><tr><th /><th style={{ textAlign: "right" }}>rank</th><th style={{ textAlign: "right" }}>logit</th><th style={{ textAlign: "right" }}>prob</th></tr></thead>
                      <tbody>
                        <tr>
                          <td>before</td>
                          <td className="num" style={{ textAlign: "right" }}>{preview.target_rank.before?.rank ?? "—"}</td>
                          <td className="num" style={{ textAlign: "right" }}>{fmt(preview.target_rank.before?.logit, 4)}</td>
                          <td className="num" style={{ textAlign: "right" }}>{fmt(preview.target_rank.before?.probability, 5)}</td>
                        </tr>
                        <tr>
                          <td>after</td>
                          <td className="num" style={{ textAlign: "right" }}>{preview.target_rank.after?.rank ?? "—"}</td>
                          <td className="num" style={{ textAlign: "right" }}>{fmt(preview.target_rank.after?.logit, 4)}</td>
                          <td className="num" style={{ textAlign: "right" }}>{fmt(preview.target_rank.after?.probability, 5)}</td>
                        </tr>
                      </tbody>
                    </table></div>
                    <div className="small mono">
                      Δrank <b>{preview.target_rank.delta_rank == null ? "—" : (preview.target_rank.delta_rank > 0 ? "+" : "") + preview.target_rank.delta_rank}</b>{" "}
                      ({preview.target_rank.delta_rank != null && preview.target_rank.delta_rank < 0 ? "moved up" : preview.target_rank.delta_rank != null && preview.target_rank.delta_rank > 0 ? "moved down" : "unchanged"})
                    </div>
                  </>
                ) : <span className="faint small">{preview.target_rank?.before?.reason || "rank unavailable"}</span>}
                {preview.tied_effects && (
                  <div className="small" style={{ marginTop: 4 }}>
                    <b>Tied / shared effects:</b>{" "}
                    <span className={`pill ${preview.tied_effects.tied ? "accent" : ""}`}>{preview.tied_effects.tied ? "tied storage" : "untied"}</span>{" "}
                    {preview.tied_effects.changed ? <span className="pill warn">unembedding row changed</span> : <span className="pill">unembedding fixed</span>}
                    {preview.tied_effects.by_token && Object.entries(preview.tied_effects.by_token).map(([tid, v]: any) => (
                      <span key={tid} className="faint" style={{ marginLeft: 6 }}>
                        #{tid}: input Δ {fmt(v.input_delta?.l2_delta, 4)} · unembed Δ {fmt(v.unembedding_delta?.l2_delta, 4)}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
        {lastResult && (
          <div className="small" style={{ borderTop: "1px solid var(--border)", paddingTop: 8 }}>
            <b>Last workspace result</b> · action {lastResult.action || "edit"}{" "}
            {lastResult.committed?.scope ? <span className="pill">{lastResult.committed.scope} committed</span> : null}
            {lastResult.committed?.virtual_override ? <span className="pill accent" style={{ marginLeft: 4 }}>isolated virtual override</span> : null}
            {lastResult.reverted ? <span className="pill" style={{ marginLeft: 4 }}>reverted {String(lastResult.reverted.kind)}</span> : null}
            {lastResult.changed === true ? <span className="pill" style={{ marginLeft: 4 }}>changed</span> : null}
            {lastResult.changed === false ? <span className="pill" style={{ marginLeft: 4 }}>no-op</span> : null}
            {lastResult.bind?.session_revision != null && <span className="faint"> · session rev {lastResult.bind.session_revision} · workspace rev {lastResult.workspace?.revision ?? "?"}</span>}
          </div>
        )}
        <div className="small">
          <b>Workspace edits</b>{" "}
          <span className="faint">
            {mode === "control"
              ? "isolated virtual overrides (live control, session weights and interventions never change)"
              : "v1 branch: occurrence interventions by UID and reversible shared-row weight edits"}
          </span>
          {entries.length === 0 ? <div className="faint">No edits applied yet.</div> : (
            <ul style={{ margin: "4px 0 0 16px", padding: 0 }}>
              {entries.map((e: AnyObj) => (
                <li key={e.id} className="small">
                  <span className="pill">{e.scope}</span> {e.mode} · {e.label || ""}
                  {e.kind === "intervention" && <span className="faint"> · intervention #{e.intervention_id} {e.intervention_active === false ? "(removed externally)" : ""}</span>}
                  {e.rows_changed && <span className="faint"> · rows {e.rows_changed.join(",")}</span>}
                </li>
              ))}
            </ul>
          )}
        </div>
      </Card>
    </div>
  );
}
