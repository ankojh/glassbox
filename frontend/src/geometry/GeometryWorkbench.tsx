import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useLab } from "../store";
import { Card } from "../components/ui";
import { controlApi } from "../control";
import * as ctl from "../debug/controller";
import { debugWorkspaceMounted, refreshStatus } from "../debug/controller";
import { Geometry3D } from "../three/Geometry3D";
import {
  geometry3dApi,
  geometry3dErrText,
  isAbort,
  isTransientRace,
  type Geometry3DRequest,
  type GeometryPointRef,
  type GeometrySpec,
} from "./api";
import "./geometry.css";

type AnyObj = Record<string, any>;

let geomCmdSeq = 0;
function newCmd(prefix: string): string {
  geomCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${geomCmdSeq.toString(36)}`.slice(0, 100);
}

function fmt(v: any, digits = 6): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "string") return v;
  if (typeof v !== "number") return String(v);
  if (!Number.isFinite(v)) return v > 0 ? "∞" : v < 0 ? "−∞" : "NaN";
  if (Object.is(v, -0)) return "0";
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return `${v > 0 ? "" : "−"}${Math.abs(v).toExponential(Math.max(1, digits - 1))}`;
  const s = String(Number(v.toPrecision(digits)));
  return v < 0 ? `−${s.replace("-", "")}` : s;
}

function fmtExact(v: any, exact?: string | null): string {
  if (typeof exact === "string" && exact) return exact;
  return fmt(v, 8);
}

function shortText(t: any, n = 18): string {
  const s = String(t ?? "").replace(/\n/g, "\\n").replace(/\t/g, "\\t");
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

function parseNum(raw: string, fallback: number, min?: number, max?: number, integer = true): number {
  const s = raw.trim();
  if (!s) return fallback;
  const n = Number(s);
  if (!Number.isFinite(n)) return fallback;
  let v = integer ? Math.trunc(n) : n;
  if (min !== undefined) v = Math.max(min, v);
  if (max !== undefined) v = Math.min(max, v);
  return v;
}

function pointRef(p: AnyObj): GeometryPointRef {
  if (p.kind === "vocab") return { kind: "vocab", token_id: Number(p.token_id) };
  if (p.kind === "embed") return { kind: "embed", uid: Number(p.token_uid) };
  return { kind: "resid_post", uid: Number(p.token_uid), slot: Number(p.slot) };
}

function refText(p: AnyObj): string {
  if (p.kind === "vocab") return `vocab #${p.token_id}`;
  if (p.kind === "embed") return `embed uid ${p.token_uid} idx ${p.token_index}`;
  return `resid slot ${p.slot} (${p.slot_id}) uid ${p.token_uid} idx ${p.token_index}`;
}

function BasisPanel({ data, basisNotice }: { data: AnyObj | null; basisNotice: AnyObj | null }) {
  const basis = data?.basis;
  const pd = data?.projection_diagnostics;
  if (!basis) {
    return (
      <div className="geom-panel" data-testid="geom-basis-panel">
        <div className="geom-panel-title">Basis & projection diagnostics</div>
        <span className="faint small">{basisNotice?.text ?? "No geometry data yet."}</span>
      </div>
    );
  }
  const ev = basis.explained_variance || {};
  const cent = basis.centering || {};
  const pe = pd?.projection_error || {};
  const sample = basis.fitted_sample || {};
  return (
    <div className="geom-panel" data-testid="geom-basis-panel" data-basis-id={basis.basis_id} data-frozen={basis.frozen ? "1" : "0"} data-compatible={basis.compatible ? "1" : "0"}>
      <div className="geom-panel-title">
        Basis & projection diagnostics
        <span className={`pill ${basis.frozen ? "ok" : "ghost"}`}>{basis.frozen ? "frozen (explicit)" : "ephemeral auto-fit"}</span>
        <span className={`pill ${basis.compatible ? "ok" : "danger"}`}>{basis.compatible ? "aligned space" : "INCOMPATIBLE SPACE"}</span>
      </div>
      {basisNotice?.text && <div className="small geom-notice" data-testid="geom-basis-notice">{basisNotice.text}</div>}
      <div className="small mono geom-wrap">
        id <b>{basis.basis_id}</b> · kind <b>{basis.kind}</b> · d_model {basis.d_model}
        {basis.kind === "raw" && Array.isArray(basis.raw_dims) ? ` · raw dims [${basis.raw_dims.join(", ")}] (${(basis.raw_dim_names || []).join(" / ")})` : ""}
        {basis.kind === "random" ? ` · seed ${basis.seed}` : ""}
        {" · "}model v{basis.space?.model_version ?? "?"}
      </div>
      <div className="small">
        <b>Fitted sample:</b>{" "}
        <span data-testid="geom-basis-sample">{sample.description ?? "—"}</span>
        {sample.total_included != null ? <span className="faint"> · {sample.total_included} vector(s)</span> : null}
        {sample.excluded_nonfinite ? <span className="pill warn">nonfinite excluded {sample.excluded_nonfinite}</span> : null}
        {sample.excluded_uncomputed ? <span className="pill">uncomputed excluded {sample.excluded_uncomputed}</span> : null}
        {basis.fit_binding?.revision != null ? <span className="faint"> · fit at rev {basis.fit_binding.revision} cursor {String(basis.fit_binding.cursor ?? "")}</span> : null}
      </div>
      <div className="small">
        <b>Centering:</b>{" "}
        {cent.applied
          ? <span>applied (centered PCA) · mean norm {fmt(cent.mean_norm, 5)} · {cent.note ?? ""}</span>
          : <span>not applied · mean norm {fmt(cent.mean_norm, 5)} · {cent.note ?? "raw/random projection is uncentered"}</span>}
      </div>
      <div className="small">
        <b>Explained variance:</b>{" "}
        {ev.applicable
          ? (
            <>
              eigenvalues [{Array.isArray(ev.eigenvalues) ? ev.eigenvalues.map((x: number) => fmt(x, 4)).join(", ") : "—"}] ·
              ratios [{Array.isArray(ev.ratios) ? ev.ratios.map((x: number) => fmt(x, 4)).join(", ") : "—"}] ·
              cumulative top-3 {ev.cumulative_3 == null ? "—" : fmt(ev.cumulative_3, 4)} · rank {ev.effective_rank ?? "—"}
              {ev.zero_variance ? <span className="pill warn">zero variance (coincident vectors)</span> : null}
            </>
          )
          : <span>not applicable — {ev.reason ?? "not an eigenbasis"}</span>}
      </div>
      <div className="small">
        <b>Projection error (full d-space):</b>{" "}
        count {pe.count ?? 0} · mean {fmt(pe.mean_norm, 5)} · max {fmt(pe.max_norm, 5)} · rms {fmt(pe.rms_norm, 5)} · mean relative {fmt(pe.mean_relative, 5)} · exact zero-error points {pe.zero_error_count ?? 0}/{pe.count ?? 0}
        <div className="faint">{pd?.projection_error?.formula}</div>
      </div>
      <details className="geom-details">
        <summary>Coordinate loadings (top raw hidden dimensions per projected axis)</summary>
        <div className="scroll-x"><table className="t geom-table">
          <thead><tr><th>axis</th><th>top loadings (hidden dim → loading)</th></tr></thead>
          <tbody>
            {(basis.loadings_top || []).map((ax: AnyObj) => (
              <tr key={ax.axis}>
                <td className="mono">{ax.name ?? `axis_${ax.axis}`}</td>
                <td className="mono small">
                  {(ax.entries || []).map((e: AnyObj) => `d${e.dim}: ${fmt(e.loading, 4)}`).join(" · ")}
                </td>
              </tr>
            ))}
          </tbody>
        </table></div>
        <p className="faint small">
          Loadings are mechanical coordinates of the raw hidden dimensions d0..d{basis.d_model - 1} along each projected axis; no semantic labels are invented for axes.
        </p>
      </details>
    </div>
  );
}

export function GeometryWorkbench({
  mode = "experiments",
  compact = false,
  height = 400,
}: {
  mode?: "experiments" | "debug";
  compact?: boolean;
  height?: number;
}) {
  const debug = useLab((s) => s.debug);
  const theme = useLab((s) => s.theme);
  const setTab = useLab((s) => s.setTab);
  const labSessionRevision = useLab((s) => s.state?.revision);
  const snap = debug.snapshot;
  const cap = debug.capability;
  const ownershipLost = debug.ownershipLost;
  const ready = !!snap && !!cap && !ownershipLost && !snap.closed;
  const snapKey = snap ? `${snap.control_id}:${snap.revision}:${snap.cursor}:${snap.session_revision ?? ""}:${snap.state}` : "";
  const base = useMemo(() => (snap && cap ? {
    control_id: snap.control_id,
    owner_capability: cap,
    expected_revision: snap.revision,
    cursor: snap.cursor,
  } : null), [snap?.control_id, snap?.revision, snap?.cursor, cap]);
  const steppingHeld = !!snap && (snap.state === "running" || snap.state === "pause_requested");
  const pausedReady = ready && !!snap && (snap.state === "ready" || snap.state === "paused" || snap.state === "complete");

  // Keep the debug control lease fresh while this view is used outside Debug.
  useEffect(() => {
    if (!pausedReady || debugWorkspaceMounted()) return;
    const t = window.setInterval(() => {
      const d = useLab.getState().debug;
      if (d.snapshot && d.capability && !d.ownershipLost && Object.keys(d.pending || {}).length === 0) {
        void refreshStatus({ quiet: true, reason: "Geometry view open" });
      }
    }, 4500);
    return () => window.clearInterval(t);
  }, [pausedReady]);

  // ---- view / basis controls ----
  const [projection, setProjection] = useState<"pca" | "raw" | "random">("pca");
  const [rawX, setRawX] = useState("0");
  const [rawY, setRawY] = useState("1");
  const [rawZ, setRawZ] = useState("2");
  const [seedDraft, setSeedDraft] = useState("0");
  const [fitSample, setFitSample] = useState<"displayed" | "vocab" | "context">("displayed");
  const [vocabStartDraft, setVocabStartDraft] = useState("0");
  const [vocabCountDraft, setVocabCountDraft] = useState("320");
  const [includeVocab, setIncludeVocab] = useState(true);
  const [includeContext, setIncludeContext] = useState(true);
  const [tokenStartDraft, setTokenStartDraft] = useState("");
  const [tokenCountDraft, setTokenCountDraft] = useState("");
  const [pinnedIds, setPinnedIds] = useState<number[]>([]);
  const [basisId, setBasisId] = useState<string | null>(null);
  const [basisNotice, setBasisNotice] = useState<{ text: string; tone?: "ok" | "warn" | "danger" } | null>(null);
  const [basisBusy, setBasisBusy] = useState(false);
  const [basisError, setBasisError] = useState<string | null>(null);

  const rawDims = useMemo(() => [parseNum(rawX, 0, 0), parseNum(rawY, 1, 0), parseNum(rawZ, 2, 0)], [rawX, rawY, rawZ]);
  const seed = useMemo(() => parseNum(seedDraft, 0, 0, 2_147_483_647), [seedDraft]);
  const vocabStart = useMemo(() => parseNum(vocabStartDraft, 0, 0, 10_000_000), [vocabStartDraft]);
  const vocabCount = useMemo(() => parseNum(vocabCountDraft, 320, 1, 2000), [vocabCountDraft]);
  const tokenStart = useMemo(() => {
    const s = tokenStartDraft.trim();
    if (!/^\d+$/.test(s)) return null;
    return Number(s);
  }, [tokenStartDraft]);
  const tokenCount = useMemo(() => {
    const s = tokenCountDraft.trim();
    if (!/^\d+$/.test(s) || Number(s) < 1) return null;
    return Number(s);
  }, [tokenCountDraft]);

  // ---- selection / lasso / path compare ----
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [primaryId, setPrimaryId] = useState<string | null>(null);
  const [lassoMode, setLassoMode] = useState(false);
  const [lassoIds, setLassoIds] = useState<string[] | null>(null);
  const [pathA, setPathA] = useState("");
  const [pathB, setPathB] = useState("");
  const [refreshNonce, setRefreshNonce] = useState(0);

  // ---- view data ----
  const [data, setData] = useState<AnyObj | null>(null);
  const [viewLoading, setViewLoading] = useState(false);
  const [viewError, setViewError] = useState<string | null>(null);
  const requestSeq = useRef(0);
  const lastLoadedKeyRef = useRef("");
  const prevControlRef = useRef<string | null>(null);

  const spec = useMemo<GeometrySpec>(() => ({
    projection,
    raw_dims: projection === "raw" ? rawDims : undefined,
    seed,
    vocab_start: vocabStart,
    vocab_count: vocabCount,
    ...(pinnedIds.length ? { vocab_ids: pinnedIds } : {}),
    include_vocab: includeVocab,
    include_context: includeContext,
    fit_sample: fitSample,
    ...(basisId ? { basis_id: basisId } : {}),
    ...(tokenStart != null ? { token_start: tokenStart } : {}),
    ...(tokenCount != null ? { token_count: tokenCount } : {}),
    ...(lassoIds ? { lasso_ids: lassoIds } : {}),
  }), [projection, rawDims, seed, vocabStart, vocabCount, pinnedIds, includeVocab, includeContext, fitSample, basisId, tokenStart, tokenCount, lassoIds]);
  const specKey = JSON.stringify(spec);

  // Reset per-control inspection state when the control changes.
  useEffect(() => {
    const cid = snap?.control_id ?? null;
    if (prevControlRef.current === cid) return;
    prevControlRef.current = cid;
    setBasisId(null);
    setBasisNotice(null);
    setBasisError(null);
    setPinnedIds([]);
    setLassoIds(null);
    setLassoMode(false);
    setSelectedIds([]);
    setPrimaryId(null);
    setPathA("");
    setPathB("");
    setData(null);
    setViewError(null);
    setSearchResult(null);
    setSearchError(null);
    setExactData(null);
    setExactError(null);
    setNeighborsData(null);
    setNeighborsError(null);
    setDistanceData(null);
    setDistanceError(null);
    setEditPreview(null);
    setEditPreviewError(null);
    setEditError(null);
    setEditNotice(null);
  }, [snap?.control_id]);

  useEffect(() => {
    if (!base) {
      setData(null);
      setViewError(null);
      setViewLoading(false);
      return;
    }
    if (steppingHeld) {
      setViewLoading(false);
      return;
    }
    const ac = new AbortController();
    let cancelled = false;
    const seq = ++requestSeq.current;
    const reqKey = `${snapKey}|${specKey}`;
    setViewLoading(true);
    setViewError(null);
    const timer = window.setTimeout(() => {
      const req: Geometry3DRequest = { ...base, ...(spec as any) };
      geometry3dApi.view(req, { signal: ac.signal })
        .then((d) => {
          if (cancelled || ac.signal.aborted || seq !== requestSeq.current) return;
          const live = useLab.getState().debug.snapshot;
          if (!live || live.control_id !== d.control_id) return;
          if (Number(live.revision) !== Number(d.revision) || String(live.cursor) !== String(d.cursor)) return;
          if (Number(live.session_revision ?? d.session_revision) !== Number(d.session_revision) && live.session_revision != null) return;
          if ((d as any).ok === false) return;
          lastLoadedKeyRef.current = reqKey;
          setData(d);
        })
        .catch((e: any) => {
          if (cancelled || ac.signal.aborted || isAbort(e) || seq !== requestSeq.current) return;
          const err = e?.data?.error || {};
          const reason = err.details?.reason || "";
          if (Number(e?.status) === 409 && reason === "stale_basis") {
            setBasisId(null);
            setBasisNotice({ text: "Frozen basis was reset or replaced on the control; requesting an ephemeral view.", tone: "warn" });
            setRefreshNonce((v) => v + 1);
            return;
          }
          if (isTransientRace(e)) return;
          setViewError(geometry3dErrText(e));
        })
        .finally(() => {
          if (!cancelled && !ac.signal.aborted && seq === requestSeq.current) setViewLoading(false);
        });
    }, 110);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      ac.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [snapKey, specKey, steppingHeld, refreshNonce]);

  const graphStale = !!data && !!snap && (
    data.control_id !== snap.control_id ||
    Number(data.revision) !== Number(snap.revision) ||
    String(data.cursor) !== String(snap.cursor) ||
    (snap.session_revision != null && Number(data.session_revision) !== Number(snap.session_revision))
  );
  const loadedKeyNow = `${snapKey}|${specKey}`;
  const current = !!data && !graphStale && !steppingHeld && lastLoadedKeyRef.current === loadedKeyNow;
  const busy = viewLoading || !current;
  const points: AnyObj[] = data?.points || [];
  const pointMap = useMemo(() => new Map<string, AnyObj>(points.map((p) => [String(p.id), p])), [points]);
  const primary: AnyObj | null = primaryId ? pointMap.get(primaryId) ?? null : null;
  const selectedPoints = useMemo(() => selectedIds.map((id) => pointMap.get(id)).filter(Boolean) as AnyObj[], [selectedIds, pointMap]);

  // Reconcile selection with displayed point ids (stable ids survive revision/plan changes).
  useEffect(() => {
    const ids = new Set(points.map((p) => String(p.id)));
    setSelectedIds((prev) => {
      const next = prev.filter((id) => ids.has(id));
      return next.length === prev.length && next.every((x, i) => x === prev[i]) ? prev : next;
    });
    setPrimaryId((prev) => {
      if (prev && ids.has(prev)) return prev;
      return null;
    });
  }, [pointMap, points.length]);

  // Keep path selectors valid when trajectories change.
  useEffect(() => {
    const trajs: AnyObj[] = data?.trajectories || [];
    const uids = trajs.map((t) => String(t.token_uid));
    if (!uids.length) return;
    setPathA((prev) => (prev && uids.includes(prev) ? prev : uids[0]));
    setPathB((prev) => (prev && uids.includes(prev) ? prev : (uids[1] ?? uids[0])));
  }, [data?.trajectories]);

  const pickPoint = useCallback((id: string, additive: boolean) => {
    if (!id) return;
    setSelectedIds((prev) => {
      if (!additive) { setPrimaryId(id); return [id]; }
      if (prev.includes(id)) {
        const next = prev.filter((x) => x !== id);
        setPrimaryId((p) => (p === id ? (next[next.length - 1] ?? null) : p));
        return next;
      }
      setPrimaryId(id);
      return [...prev, id];
    });
  }, []);
  const clearSelection = useCallback(() => {
    setSelectedIds([]);
    setPrimaryId(null);
  }, []);
  const handleLasso = useCallback((ids: string[]) => {
    setLassoMode(false);
    setSelectedIds(ids);
    setPrimaryId(ids[0] ?? null);
    setLassoIds(ids);
    setDistanceData(null);
  }, []);

  // ---- derive refs/basis flags ----
  const frozenBasis = !!data?.basis?.frozen && !!data?.basis?.compatible;
  const editsActive = !!data?.edit_state?.active;
  const basisIdForEdit = basisId || (data?.basis_frozen ? data?.basis_id : null);

  // ---- explicit basis fit / reset ----
  const fitBasis = useCallback(async () => {
    if (!base || steppingHeld || basisBusy) return;
    setBasisBusy(true);
    setBasisError(null);
    setBasisNotice(null);
    try {
      const req = {
        ...base,
        action: "fit" as const,
        projection,
        ...(projection === "raw" ? { raw_dims: rawDims } : {}),
        seed,
        fit_sample: fitSample,
        vocab_start: vocabStart,
        vocab_count: vocabCount,
        ...(pinnedIds.length ? { vocab_ids: pinnedIds } : {}),
        include_vocab: includeVocab,
        include_context: includeContext,
        ...(tokenStart != null ? { token_start: tokenStart } : {}),
        ...(tokenCount != null ? { token_count: tokenCount } : {}),
      };
      const res = await geometry3dApi.basis(req);
      const newId = String(res.basis_id);
      setBasisId(newId);
      setBasisNotice({ text: `Frozen basis ${newId} created (${res.basis?.kind}) from ${res.basis?.fitted_sample?.description ?? "explicit sample"}; reused for later before/after views.`, tone: "ok" });
      setRefreshNonce((v) => v + 1);
    } catch (e: any) {
      setBasisError(geometry3dErrText(e));
    } finally {
      setBasisBusy(false);
    }
  }, [base, steppingHeld, basisBusy, projection, rawDims, seed, fitSample, vocabStart, vocabCount, pinnedIds, includeVocab, includeContext, tokenStart, tokenCount]);

  const resetBasis = useCallback(async () => {
    if (!base || steppingHeld || basisBusy) return;
    setBasisBusy(true);
    setBasisError(null);
    setBasisNotice(null);
    try {
      const res = await geometry3dApi.basis({ ...base, action: "reset", projection });
      setBasisId(null);
      setBasisNotice({ text: res.cleared ? "Frozen basis cleared explicitly; next view auto-fits an ephemeral basis." : "No frozen basis was set; next view uses an ephemeral auto-fit.", tone: "ok" });
      setRefreshNonce((v) => v + 1);
      setEditPreview(null);
    } catch (e: any) {
      setBasisError(geometry3dErrText(e));
    } finally {
      setBasisBusy(false);
    }
  }, [base, steppingHeld, basisBusy, projection]);

  // ---- vocabulary search + pin ----
  const [searchQuery, setSearchQuery] = useState("");
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchResult, setSearchResult] = useState<AnyObj | null>(null);
  const [searchError, setSearchError] = useState<string | null>(null);
  const searchSeq = useRef(0);
  const runSearch = useCallback(async () => {
    if (!base || steppingHeld || !searchQuery.trim()) return;
    setSearchLoading(true);
    setSearchError(null);
    const seq = ++searchSeq.current;
    try {
      const res = await geometry3dApi.search({ ...base, query: searchQuery.trim(), limit: 16 });
      if (seq !== searchSeq.current) return;
      const live = useLab.getState().debug.snapshot;
      if (!live || live.control_id !== res.control_id || Number(live.revision) !== Number(res.revision) || String(live.cursor) !== String(res.cursor)) return;
      setSearchResult(res);
    } catch (e: any) {
      if (seq !== searchSeq.current) return;
      setSearchError(geometry3dErrText(e));
    } finally {
      if (seq === searchSeq.current) setSearchLoading(false);
    }
  }, [base, steppingHeld, searchQuery]);

  const pinToken = useCallback((tid: number) => {
    setPinnedIds((prev) => (prev.includes(tid) ? prev : [...prev, tid].slice(0, 64)));
    setBasisNotice((prev) => prev ?? { text: `Pinned vocabulary token #${tid} into the bounded cloud request.`, tone: "ok" });
  }, []);

  // ---- lasso / selection clear ----
  const clearLasso = useCallback(() => {
    setLassoIds(null);
    setLassoMode(false);
  }, []);

  // ---- exact hidden vector drilldown ----
  const [exactLoading, setExactLoading] = useState(false);
  const [exactData, setExactData] = useState<AnyObj | null>(null);
  const [exactError, setExactError] = useState<string | null>(null);
  const [exactOffset, setExactOffset] = useState(0);
  const exactSeq = useRef(0);
  const exactKey = `${primaryId ?? ""}|${snap?.revision ?? ""}|${snap?.cursor ?? ""}|${data?.basis_id ?? ""}`;
  useEffect(() => {
    setExactData(null);
    setExactError(null);
    setExactOffset(0);
    setExactLoading(false);
    setNeighborsData(null);
    setNeighborsError(null);
    setDistanceData(null);
    setDistanceError(null);
    setEditPreview(null);
    setEditPreviewError(null);
    setEditError(null);
  }, [exactKey]);

  const loadExactHidden = useCallback(async (offset = 0) => {
    if (!base || !snap || !primary || steppingHeld) return;
    const hv = primary.hidden_vector || {};
    if (hv.kind !== "event_tensor") return;
    setExactLoading(true);
    setExactError(null);
    const seq = ++exactSeq.current;
    try {
      const req = {
        control_id: base.control_id,
        owner_capability: base.owner_capability,
        expected_revision: base.expected_revision,
        cursor: base.cursor,
        event_index: Number(hv.event_index),
        selection: { axes: hv.selection_hint?.axes || [{ axis: "batch", index: 0 }, { axis: "token", index: Number(hv.token_row_index ?? 0) }] },
        offset: Math.max(0, offset),
        limit: 64,
      };
      const res = await controlApi.tensorSlice(req as any);
      if (seq !== exactSeq.current) return;
      const live = useLab.getState().debug.snapshot;
      if (!live || live.control_id !== base.control_id || Number(live.revision) !== Number(base.expected_revision) || String(live.cursor) !== String(base.cursor)) return;
      if (Number(res.revision) !== Number(base.expected_revision) || String(res.cursor) !== String(base.cursor)) return;
      if (res.descriptor?.event?.fingerprint && hv.fingerprint && res.descriptor.event.fingerprint !== hv.fingerprint) {
        setExactError("Exact hidden-vector event fingerprint does not match the bound point; refresh the geometry view.");
        return;
      }
      setExactData(res);
      setExactOffset(Math.max(0, offset));
    } catch (e: any) {
      if (seq !== exactSeq.current) return;
      setExactError(String(e?.data?.error?.message || e?.data?.detail || e?.message || e));
    } finally {
      if (seq === exactSeq.current) setExactLoading(false);
    }
  }, [base, snap, primary, steppingHeld]);

  const openDebugTensor = useCallback(() => {
    if (!primary || primary.hidden_vector?.kind !== "event_tensor") return;
    const evIdx = Number(primary.hidden_vector.event_index);
    setTab("debug");
    ctl.selectEvent(evIdx);
    void ctl.inspectTensorEvent(evIdx);
  }, [primary, setTab]);

  // ---- original-space neighbors ----
  const [neighborSpace, setNeighborSpace] = useState<"vocab" | "context">("vocab");
  const [neighborK, setNeighborK] = useState("8");
  const [neighborsLoading, setNeighborsLoading] = useState(false);
  const [neighborsData, setNeighborsData] = useState<AnyObj | null>(null);
  const [neighborsError, setNeighborsError] = useState<string | null>(null);
  const neighborsSeq = useRef(0);
  const runNeighbors = useCallback(async () => {
    if (!base || !primary || steppingHeld || neighborsLoading) return;
    setNeighborsLoading(true);
    setNeighborsError(null);
    const seq = ++neighborsSeq.current;
    try {
      const k = parseNum(neighborK, 8, 1, 64);
      const res = await geometry3dApi.neighbors({ ...base, point: pointRef(primary), k, space: neighborSpace });
      if (seq !== neighborsSeq.current) return;
      const live = useLab.getState().debug.snapshot;
      if (!live || live.control_id !== base.control_id || Number(live.revision) !== Number(base.expected_revision) || String(live.cursor) !== String(base.cursor)) return;
      setNeighborsData(res);
    } catch (e: any) {
      if (seq !== neighborsSeq.current) return;
      setNeighborsError(geometry3dErrText(e));
    } finally {
      if (seq === neighborsSeq.current) setNeighborsLoading(false);
    }
  }, [base, primary, steppingHeld, neighborsLoading, neighborK, neighborSpace]);

  // ---- original vs projected distance ----
  const [distanceLoading, setDistanceLoading] = useState(false);
  const [distanceData, setDistanceData] = useState<AnyObj | null>(null);
  const [distanceError, setDistanceError] = useState<string | null>(null);
  const distanceSeq = useRef(0);
  const distancePair = useMemo(() => {
    if (selectedPoints.length < 2) return null;
    const primaryPt = primary && selectedPoints.some((p) => p.id === primary.id) ? primary : selectedPoints[0];
    const other = selectedPoints.find((p) => p.id !== primaryPt.id);
    return other ? [primaryPt, other] as [AnyObj, AnyObj] : null;
  }, [selectedPoints, primary]);
  useEffect(() => {
    setDistanceData(null);
    setDistanceError(null);
  }, [distancePair?.[0]?.id, distancePair?.[1]?.id, snapKey, basisId, data?.basis_id]);
  const runDistance = useCallback(async () => {
    if (!base || !distancePair || steppingHeld || distanceLoading) return;
    setDistanceLoading(true);
    setDistanceError(null);
    const seq = ++distanceSeq.current;
    try {
      const res = await geometry3dApi.distance({
        ...base,
        a: pointRef(distancePair[0]),
        b: pointRef(distancePair[1]),
        basis_id: basisIdForEdit || undefined,
      });
      if (seq !== distanceSeq.current) return;
      const live = useLab.getState().debug.snapshot;
      if (!live || live.control_id !== base.control_id || Number(live.revision) !== Number(base.expected_revision) || String(live.cursor) !== String(base.cursor)) return;
      setDistanceData(res);
    } catch (e: any) {
      if (seq !== distanceSeq.current) return;
      setDistanceError(geometry3dErrText(e));
    } finally {
      if (seq === distanceSeq.current) setDistanceLoading(false);
    }
  }, [base, distancePair, steppingHeld, distanceLoading, basisIdForEdit]);

  // ---- inverse-projection edit (constrained approximation) ----
  const [deltaX, setDeltaX] = useState("0");
  const [deltaY, setDeltaY] = useState("0");
  const [deltaZ, setDeltaZ] = useState("0");
  const [editPreviewLoading, setEditPreviewLoading] = useState(false);
  const [editPreview, setEditPreview] = useState<AnyObj | null>(null);
  const [editPreviewError, setEditPreviewError] = useState<string | null>(null);
  const [editBusy, setEditBusy] = useState(false);
  const [editError, setEditError] = useState<string | null>(null);
  const [editNotice, setEditNotice] = useState<string | null>(null);
  const editPreviewSeq = useRef(0);
  const editDelta = useMemo(() => [parseNum(deltaX, 0, undefined, undefined, false), parseNum(deltaY, 0, undefined, undefined, false), parseNum(deltaZ, 0, undefined, undefined, false)], [deltaX, deltaY, deltaZ]);
  const editTargetKey = `${primary?.id ?? ""}|${editDelta.join(",")}|${basisIdForEdit ?? ""}|${snapKey}`;
  useEffect(() => {
    setEditPreview(null);
    setEditPreviewError(null);
    setEditNotice(null);
    setEditError(null);
  }, [editTargetKey]);
  const previewKeyOf = (res: AnyObj) => `${primary?.id ?? ""}|${editDelta.join(",")}|${basisIdForEdit ?? ""}|${snapKey}`;

  const runEditPreview = useCallback(async () => {
    if (!base || !primary || primary.kind === "vocab" || steppingHeld || editPreviewLoading) return;
    if (!basisIdForEdit) {
      setEditPreviewError("Fit & freeze a compatible basis before previewing an inverse-projection edit.");
      return;
    }
    setEditPreviewLoading(true);
    setEditPreviewError(null);
    const seq = ++editPreviewSeq.current;
    const keyAtRequest = editTargetKey;
    try {
      const res = await geometry3dApi.editPreview({
        ...base,
        target: pointRef(primary),
        delta_projected: editDelta,
        basis_id: basisIdForEdit,
      });
      if (seq !== editPreviewSeq.current) return;
      const live = useLab.getState().debug.snapshot;
      if (!live || live.control_id !== base.control_id || Number(live.revision) !== Number(base.expected_revision) || String(live.cursor) !== String(base.cursor)) return;
      setEditPreview({ ...res, _key: keyAtRequest });
    } catch (e: any) {
      if (seq !== editPreviewSeq.current) return;
      setEditPreviewError(geometry3dErrText(e));
    } finally {
      if (seq === editPreviewSeq.current) setEditPreviewLoading(false);
    }
  }, [base, primary, steppingHeld, editPreviewLoading, basisIdForEdit, editTargetKey, editDelta]);

  const applyGeometryEdit = useCallback(async (op: "apply_edit" | "undo" | "reset") => {
    if (!base || steppingHeld || editBusy) return;
    if (op === "apply_edit") {
      if (!primary || primary.kind === "vocab" || !basisIdForEdit) return;
      if (!editPreview || editPreview._key !== editTargetKey) {
        setEditError("Preview the constrained inverse-projection edit first; the preview must match the current point, delta and frozen basis.");
        return;
      }
    }
    setEditBusy(true);
    setEditError(null);
    setEditNotice(null);
    try {
      const params = op === "apply_edit" ? {
        target: pointRef(primary!),
        delta_projected: editDelta,
        basis_id: basisIdForEdit,
      } : {};
      const res = await geometry3dApi.editApply({
        control_id: base.control_id,
        owner_capability: base.owner_capability,
        command_id: newCmd(`geom-${op}`),
        expected_revision: base.expected_revision,
        cursor: base.cursor,
        op,
        params,
      });
      await refreshStatus({ quiet: true, reason: `geometry edit ${op}` });
      const gr = res?.geometry_result || {};
      const wsRev = gr.workspace_revision ?? gr.workspace?.revision ?? "?";
      setEditPreview(null);
      if (op === "apply_edit") {
        setEditNotice(`Applied isolated inverse-projection rule ${gr.rule_id ?? "?"} (constrained approximation) in geometry workspace rev ${wsRev}; control re-bound to cursor ${res?.cursor ?? "?"}. Displayed points now show an explicit isolated intervention forecast while recorded baseline stays separate.`);
      } else {
        setEditNotice(`Geometry workspace ${op} applied (${op === "reset" ? "all isolated rules cleared" : "last rule reverted"}; workspace rev ${wsRev}); parent session/cache untouched.`);
      }
    } catch (e: any) {
      setEditError(geometry3dErrText(e));
    } finally {
      setEditBusy(false);
    }
  }, [base, steppingHeld, editBusy, primary, basisIdForEdit, editPreview, editTargetKey, editDelta]);

  // ---- path compare helpers ----
  const trajectories: AnyObj[] = data?.trajectories || [];
  const trajA = useMemo(() => trajectories.find((t) => String(t.token_uid) === pathA) || null, [trajectories, pathA]);
  const trajB = useMemo(() => trajectories.find((t) => String(t.token_uid) === pathB) || null, [trajectories, pathB]);
  const pathRows = useMemo(() => {
    if (!trajA || !trajB) return [];
    const n = Math.max(trajA.points?.length || 0, trajB.points?.length || 0);
    const out: AnyObj[] = [];
    for (let i = 0; i < n; i++) {
      const a = trajA.points?.[i] || null;
      const b = trajB.points?.[i] || null;
      const segA = (trajA.segments || []).find((s: AnyObj) => s.to === a?.point_id) || null;
      const segB = (trajB.segments || []).find((s: AnyObj) => s.to === b?.point_id) || null;
      const title = a || b;
      out.push({ i, title, a, b, segA, segB });
    }
    return out;
  }, [trajA, trajB]);

  const editState = data?.edit_state || null;
  const provenance = String(data?.provenance ?? "");
  const forecastMode = provenance === "intervention_forecast";
  const compositionIncompatible = data?.compatible === false;
  const dataAttrs = {
    "data-testid": "geom-workbench",
    "data-graph-rev": data?.revision ?? snap?.revision ?? "",
    "data-graph-cursor": data?.cursor ?? snap?.cursor ?? "",
    "data-current": current ? "1" : "0",
    "data-loading": viewLoading ? "1" : "0",
    "data-stale": graphStale ? "1" : "0",
    "data-basis-id": data?.basis_id ?? basisId ?? "",
    "data-basis-frozen": data?.basis_frozen ? "1" : "0",
    "data-provenance": provenance,
    "data-compatible": compositionIncompatible ? "0" : "1",
    "data-points-count": data?.stats?.points ?? 0,
    "data-context-count": data?.stats?.context_points ?? 0,
    "data-missing-count": data?.stats?.missing_context_points ?? 0,
    "data-child-active": editState?.child_active ? "1" : "0",
    "data-forecast-active": editState?.forecast_active ? "1" : "0",
    "data-lasso-count": data?.lasso?.count ?? 0,
  };

  if (!ready) {
    return (
      <Card title="Embedding geometry & residual paths · fixed 3D basis" hint="manual · paused control required" info="embedding">
        <p className="small">
          Explore vocabulary embedding rows and context residual paths (embed → slot 0 → slot 1 → …) in a fixed 3D basis:
          named raw hidden dimensions, centered PCA or a seeded random projection, with fitted-sample details, centering,
          explained variance, coordinate loadings, projection error, frozen before/after bases, original-space distances,
          lasso summaries, vocabulary search, exact hidden-vector drilldown, token path comparison and an explicitly
          constrained inverse-projection edit. It needs a live manual Debug control so every point is bound to a
          revision, paused cursor and authoritative graph plan.
        </p>
        <div className="row">
          <button type="button" className="btn primary" onClick={() => setTab("debug")} data-testid="geom-open-debug">
            Open Debug workspace
          </button>
          <span className="faint">Start a control, then Step or Run to an embed/resid_post boundary and pause. Nothing runs automatically here.</span>
        </div>
      </Card>
    );
  }

  return (
    <section className={`card geom-workbench${compact ? " compact" : ""}`} aria-label="Embedding geometry workbench" {...dataAttrs}>
      <div className="card-head geom-head">
        <h3>
          Embedding geometry & residual paths
          <span className="pill accent">rev {data?.revision ?? snap?.revision ?? "?"}</span>
          <span className="pill mono">{data?.cursor ?? snap?.cursor ?? "—"}</span>
          {data?.paused ? <span className="pill warn">paused cursor</span> : null}
          {data && (
            <span className={`pill ${forecastMode ? "warn" : "ok"}`} data-testid="geom-provenance-pill" data-provenance={provenance}>
              {forecastMode ? "INTERVENTION FORECAST · isolated (not recorded)" : "recorded pass replay · bounded"}
            </span>
          )}
          {data && (
            <span className={`pill ${data.basis_frozen ? "ok" : "ghost"}`} data-testid="geom-basis-pill">
              {data.basis_frozen ? "frozen basis" : "ephemeral auto-fit basis"}
            </span>
          )}
          {editState?.child_active ? <span className="pill warn">isolated geometry edits</span> : <span className="pill ghost">parent view</span>}
          {graphStale ? <span className="pill warn">stale · refreshing</span> : null}
        </h3>
        <div className="row geom-head-actions">
          <button type="button" className="btn sm ghost" onClick={() => setTab("debug")} data-testid="geom-go-debug">
            Debug workspace
          </button>
          <button
            type="button" className="btn sm"
            onClick={() => {
              setViewError(null);
              setRefreshNonce((v) => v + 1);
            }}
            data-testid="geom-refresh"
            title="Re-request the geometry bound to the current revision/cursor (never advances the control)"
          >
            Refresh view
          </button>
        </div>
      </div>

      <div className="row geom-banner">
        <span className="pill" title="Authoritative Session.viewport_scope() graph plan and bound revision">
          {data?.architecture?.slot_count ?? 0} execution slots · d_model {data?.architecture?.d_model ?? "?"} · model v{data?.scope?.model_version ?? "?"}{data?.scope?.graph_active ? " · graph active" : ""}
        </span>
        <span className="pill">recorded through event #{data?.recorded_through_event ?? "—"} of {data?.event_total ?? "—"}</span>
        {data && (
          <span className="pill" data-testid="geom-counts" data-points={data.stats.points} data-context={data.stats.context_points} data-missing={data.stats.missing_context_points} data-vocab={data.stats.vocab_points}>
            {data.stats.points} points · {data.stats.vocab_points} vocab · {data.stats.context_points} context · {data.stats.missing_context_points} explicit missing
          </span>
        )}
        <span className={`pill ${pausedReady ? "ok" : "warn"}`}>{snap?.state ?? "?"}</span>
        {data?.replay && (
          <span
            className="pill"
            data-testid="geom-replay-info"
            data-boundary={data.capture_boundary_event ?? ""}
            data-provenance={provenance}
            title={data.replay?.labels?.bounded}
          >
            bounded replay through event #{data.capture_boundary_event ?? "—"} {data.replay?.latest_needed_operation ?? "—"} slot {data.replay?.latest_needed_slot ?? "—"} · cp {data.recorded_replay?.from_checkpoint ?? "?"}@{data.recorded_replay?.from_checkpoint_event ?? "?"} · no later ops
          </span>
        )}
        <span className="faint small">
          Every value is computed in Python: vocabulary points are authoritative embedding-table rows; context hidden vectors come from a bounded recorded-pass replay
          from the nearest checkpoint through the latest already-recorded boundary (or an explicit isolated intervention forecast when workspace rules are active).
          No later operations execute; missing points stay explicit; selecting/lasso/neighbors/edits never advance the control.
        </span>
      </div>

      {steppingHeld && (
        <div className="dbg-alert dbg-alert-warn" role="status" data-testid="geom-held">
          <strong>Control is {snap?.state}</strong>
          <span>The geometry view is held until the control settles at a paused boundary; no request is sent while stepping.</span>
        </div>
      )}
      {!steppingHeld && viewLoading && (
        <div className="faint small geom-loading" data-testid="geom-loading">Replaying bounded recorded boundary and computing geometry in isolated Python…</div>
      )}
      {viewError && (
        <div className="dbg-alert dbg-alert-error" role="alert" data-testid="geom-error">
          <strong>Geometry request</strong>
          <span>{viewError}</span>
        </div>
      )}
      {(data?.warnings?.length ?? 0) > 0 && (
        <div className="geom-warnings" data-testid="geom-warnings">
          {(data?.warnings || []).map((w: string, i: number) => <div key={i} className="small geom-warning-line">• {w}</div>)}
        </div>
      )}

      <div className="geom-controls">
        <div className="geom-control-group">
          <span className="geom-group-title">Projection & explicit basis freeze</span>
          <div className="row geom-inline">
            <span className="faint">projection</span>
            {(["raw", "pca", "random"] as const).map((p) => (
              <button key={p} type="button" className={`btn sm${projection === p ? " primary" : ""}`} onClick={() => setProjection(p)} aria-pressed={projection === p} data-testid={`geom-proj-${p}`}>
                {p === "raw" ? "named raw dims" : p === "pca" ? "centered PCA" : "seeded random"}
              </button>
            ))}
          </div>
          {projection === "raw" && (
            <div className="row geom-inline">
              <span className="faint">raw dims x / y / z (hidden dim indices)</span>
              {[
                { v: rawX, set: setRawX, l: "x", tid: "geom-raw-x" },
                { v: rawY, set: setRawY, l: "y", tid: "geom-raw-y" },
                { v: rawZ, set: setRawZ, l: "z", tid: "geom-raw-z" },
              ].map((it) => (
                <label key={it.l} className="geom-num-label">
                  <span className="faint">{it.l}</span>
                  <input className="input mono geom-num" type="number" min={0} step={1} value={it.v} onChange={(e) => it.set(e.target.value)} data-testid={it.tid} aria-label={`raw dim ${it.l}`} />
                </label>
              ))}
            </div>
          )}
          {projection === "random" && (
            <label className="geom-field">
              <span className="faint">seed (seeded orthonormal random projection)</span>
              <input className="input mono geom-num" type="number" min={0} step={1} value={seedDraft} onChange={(e) => setSeedDraft(e.target.value)} data-testid="geom-seed" />
            </label>
          )}
          <label className="geom-field">
            <span className="faint">fit sample for explicit basis fit</span>
            <select className="input dbg-select" value={fitSample} onChange={(e) => setFitSample(e.target.value as any)} data-testid="geom-fit-sample">
              <option value="displayed">displayed (vocab + context vectors)</option>
              <option value="vocab">vocabulary embedding rows</option>
              <option value="context">recorded context hidden vectors</option>
            </select>
          </label>
          <div className="row geom-inline">
            <button type="button" className="btn sm primary" onClick={() => void fitBasis()} disabled={basisBusy || steppingHeld || editsActive} title={editsActive ? "Reset geometry edits before fitting a new frozen basis" : "Fit the selected basis in Python and freeze it on the control record"} data-testid="geom-fit-basis">
              {basisBusy ? "Fitting…" : "Fit & freeze basis"}
            </button>
            <button type="button" className="btn sm" onClick={() => void resetBasis()} disabled={basisBusy || steppingHeld || editsActive} title={editsActive ? "Reset geometry edits before resetting the frozen basis" : "Explicitly clear the frozen basis"} data-testid="geom-reset-basis">
              Reset basis
            </button>
            {basisId && <span className="pill mono" data-testid="geom-basis-id">frozen {basisId.slice(0, 14)}</span>}
            {!basisId && <span className="pill ghost">no frozen basis bound</span>}
          </div>
          {basisError && <div className="dbg-alert dbg-alert-error small" role="alert" data-testid="geom-basis-error"><strong>Basis</strong><span>{basisError}</span></div>}
          <div className="faint small">
            Fitting and freezing is explicit; the frozen basis is reused for every later view (before/after) until Reset. An incompatible model/tokenizer space is flagged and never shares coordinates.
          </div>
        </div>

        <div className="geom-control-group">
          <span className="geom-group-title">Bounded sample & vocabulary search</span>
          <div className="row geom-inline">
            <label className="geom-num-label"><span className="faint">vocab start</span><input className="input mono geom-num" type="number" min={0} step={1} value={vocabStartDraft} onChange={(e) => setVocabStartDraft(e.target.value)} data-testid="geom-vocab-start" aria-label="vocab start" /></label>
            <label className="geom-num-label"><span className="faint">count (≤2000)</span><input className="input mono geom-num" type="number" min={1} max={2000} step={1} value={vocabCountDraft} onChange={(e) => setVocabCountDraft(e.target.value)} data-testid="geom-vocab-count" aria-label="vocab count" /></label>
          </div>
          <div className="row geom-inline">
            <label className="geom-check"><input type="checkbox" checked={includeVocab} onChange={(e) => setIncludeVocab(e.target.checked)} data-testid="geom-include-vocab" /> include vocabulary rows</label>
            <label className="geom-check"><input type="checkbox" checked={includeContext} onChange={(e) => setIncludeContext(e.target.checked)} data-testid="geom-include-context" /> include context hidden paths</label>
          </div>
          <div className="row geom-inline">
            <label className="geom-num-label"><span className="faint">token start</span><input className="input mono geom-num" type="number" min={0} step={1} placeholder="all" value={tokenStartDraft} onChange={(e) => setTokenStartDraft(e.target.value)} data-testid="geom-token-start" aria-label="token start" /></label>
            <label className="geom-num-label"><span className="faint">count</span><input className="input mono geom-num" type="number" min={1} step={1} placeholder="all" value={tokenCountDraft} onChange={(e) => setTokenCountDraft(e.target.value)} data-testid="geom-token-count" aria-label="token count" /></label>
            {tokenStartDraft.trim() || tokenCountDraft.trim() ? <span className="pill">{tokenStart != null || tokenCount != null ? "explicit window" : "window ignored (invalid)"}</span> : <span className="pill ghost">full grid when ≤4096 points</span>}
          </div>
          {pinnedIds.length > 0 && (
            <div className="row geom-inline small">
              <span className="pill accent">pinned vocab ids: {pinnedIds.join(", ")}</span>
              <button type="button" className="btn sm ghost" onClick={() => setPinnedIds([])} data-testid="geom-clear-pins">clear pins</button>
            </div>
          )}
          <div className="row geom-inline">
            <input
              className="input" style={{ flex: 1, minWidth: 120 }} placeholder="vocab search: text or #id"
              value={searchQuery} onChange={(e) => setSearchQuery(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter") void runSearch(); }}
              aria-label="Vocabulary search" data-testid="geom-search-input"
            />
            <button type="button" className="btn sm primary" onClick={() => void runSearch()} disabled={searchLoading || !searchQuery.trim()} data-testid="geom-search-btn">
              {searchLoading ? "Searching…" : "Search vocab"}
            </button>
          </div>
          {searchError && <div className="dbg-alert dbg-alert-error small" role="alert" data-testid="geom-search-error"><strong>Search</strong><span>{searchError}</span></div>}
          {searchResult && (
            <div className="geom-search-results" data-testid="geom-search-results">
              <div className="faint small">{searchResult.returned} shown / {searchResult.total_matches} match(es) · {searchResult.matched_by}</div>
              {(searchResult.matches || []).slice(0, 10).map((m: AnyObj) => (
                <div key={m.token_id} className="row geom-inline small">
                  <span className="chip-tok">{shortText(m.text, 18)}</span>
                  <span className="faint mono">#{m.token_id}</span>
                  {m.exact ? <span className="pill ok">exact</span> : null}
                  <span className="faint">{m.matched_by}</span>
                  <button type="button" className="btn sm ghost" onClick={() => pinToken(Number(m.token_id))} disabled={pinnedIds.includes(Number(m.token_id))} data-testid={`geom-pin-${m.token_id}`}>
                    {pinnedIds.includes(Number(m.token_id)) ? "pinned" : "pin into cloud"}
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="geom-control-group">
          <span className="geom-group-title">Lasso, path compare & distance</span>
          <div className="row geom-inline">
            <button type="button" className={`btn sm${lassoMode ? " primary" : ""}`} onClick={() => setLassoMode((v) => !v)} aria-pressed={lassoMode} data-testid="geom-lasso-toggle">
              {lassoMode ? "lasso mode ON (drag on 3D view)" : "Lasso select (3D drag)"}
            </button>
            <button type="button" className="btn sm ghost" onClick={clearLasso} disabled={lassoIds == null} data-testid="geom-clear-lasso">Clear lasso</button>
          </div>
          <div className="faint small">
            Lasso draws a closed polygon over the current 3D view and selects displayed points inside it; shift/ctrl-click adds or removes points. Selection is bound to stable point ids across revisions.
          </div>
          {data?.lasso && (
            <div className="geom-subpanel" data-testid="geom-lasso-panel">
              <div className="small"><b>Lasso summary (Python):</b> {data.lasso.count} selected {" "}
                {data.lasso.membership_valid ? <span className="pill ok">membership valid</span> : <span className="pill warn">unknown {data.lasso.unknown_ids?.length ?? 0} · missing {data.lasso.missing_ids?.length ?? 0}</span>}
              </div>
              <div className="small mono geom-wrap">
                centroid 3D [{Array.isArray(data.lasso.centroid_projected) ? data.lasso.centroid_projected.map((x: number) => fmt(x, 4)).join(", ") : "—"}]
                {" · "}original centroid norm {fmt(data.lasso.centroid_original_norm, 5)}
                {" · "}original radius rms {fmt(data.lasso.original_radius_rms, 5)}
                {" · "}original diameter {data.lasso.original_diameter == null ? "—" : fmt(data.lasso.original_diameter, 5)}
                {" · "}projected diameter {fmt(data.lasso.projected_diameter, 5)}
              </div>
              {data.lasso.unknown_ids?.length ? <div className="small faint">unknown/missing ids: {Array.from(new Set([...(data.lasso.unknown_ids || []), ...(data.lasso.missing_ids || [])])).join(", ")}</div> : null}
            </div>
          )}
          <div className="geom-subpanel" data-testid="geom-paths-panel">
            <div className="small"><b>Compare token paths across slots</b> <span className="faint">(Python original & projected step lengths; missing steps are gaps)</span></div>
            <div className="row geom-inline">
              <label className="geom-field"><span className="faint">token path A</span>
                <select className="input dbg-select" value={pathA} onChange={(e) => setPathA(e.target.value)} data-testid="geom-path-a">
                  {trajectories.map((t: AnyObj) => <option key={t.token_uid} value={String(t.token_uid)}>#{t.token_index} {shortText(t.token_text, 12)} · uid {t.token_uid}</option>)}
                </select>
              </label>
              <label className="geom-field"><span className="faint">token path B</span>
                <select className="input dbg-select" value={pathB} onChange={(e) => setPathB(e.target.value)} data-testid="geom-path-b">
                  {trajectories.map((t: AnyObj) => <option key={t.token_uid} value={String(t.token_uid)}>#{t.token_index} {shortText(t.token_text, 12)} · uid {t.token_uid}</option>)}
                </select>
              </label>
            </div>
            {pathRows.length > 0 && (
              <div className="scroll-x">
                <table className="t geom-table geom-path-table">
                  <thead>
                    <tr>
                      <th>slot / layer</th>
                      <th>A coordinates (3D)</th>
                      <th>A step orig / proj</th>
                      <th>B coordinates (3D)</th>
                      <th>B step orig / proj</th>
                      <th title="display derivation of two Python coordinates">Δ A−B (3D, derived)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {pathRows.map((row) => {
                      const t = row.title;
                      const a = row.a, b = row.b;
                      const ca = a?.computed ? a.coordinates : null;
                      const cb = b?.computed ? b.coordinates : null;
                      const delta = ca && cb ? ca.map((x: number, i: number) => x - cb[i]) : null;
                      return (
                        <tr key={row.i}>
                          <td className="mono small">{t?.source === "embed" ? "embed (slot -1)" : `slot ${t?.slot} · ${t?.slot_id} · L${t?.source_layer}`}</td>
                          <td className="mono small">{ca ? `[${ca.map((x: number) => fmt(x, 4)).join(", ")}]` : <span className="faint">{a ? `external missing · ${a.missing_reason}` : "—"}</span>}</td>
                          <td className="mono small">{row.segA ? `${fmt(row.segA.original_distance, 4)} / ${fmt(row.segA.projected_distance, 4)}` : "—"}</td>
                          <td className="mono small">{cb ? `[${cb.map((x: number) => fmt(x, 4)).join(", ")}]` : <span className="faint">{b ? `external missing · ${b.missing_reason}` : "—"}</span>}</td>
                          <td className="mono small">{row.segB ? `${fmt(row.segB.original_distance, 4)} / ${fmt(row.segB.projected_distance, 4)}` : "—"}</td>
                          <td className="mono small">{delta ? `[${delta.map((x: number) => fmt(x, 4)).join(", ")}]` : "—"}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
            {trajA && trajB && (
              <div className="faint small">
                Totals — A: original {fmt(trajA.total_original_length, 5)} · projected {fmt(trajA.total_projected_length, 5)} ({trajA.computed_steps} step(s));
                {" "}B: original {fmt(trajB.total_original_length, 5)} · projected {fmt(trajB.total_projected_length, 5)} ({trajB.computed_steps} step(s)).
              </div>
            )}
          </div>
          {selectedPoints.length >= 2 && distancePair && (
            <div className="geom-subpanel" data-testid="geom-distance-panel">
              <div className="small"><b>Inspect distance (full original hidden space)</b></div>
              <div className="small mono geom-wrap">{refText(distancePair[0])} ↔ {refText(distancePair[1])}</div>
              <div className="row geom-inline">
                <button type="button" className="btn sm primary" onClick={() => void runDistance()} disabled={distanceLoading || steppingHeld} data-testid="geom-distance-btn">
                  {distanceLoading ? "Measuring…" : "Inspect original-space distance"}
                </button>
                {!basisIdForEdit && <span className="faint">fit & freeze a basis to also inspect projected distance</span>}
              </div>
              {distanceError && <div className="dbg-alert dbg-alert-error small" role="alert" data-testid="geom-distance-error"><strong>Distance</strong><span>{distanceError}</span></div>}
              {distanceData && (
                <div className="small mono geom-wrap" data-testid="geom-distance-result">
                  <div>original distance <b>{fmtExact(distanceData.original?.distance, distanceData.original?.distance_exact)}</b> · dim {distanceData.original?.dimension} · dot {fmtExact(distanceData.original?.dot, distanceData.original?.dot_exact)} · cosine {distanceData.original?.cosine_defined ? fmtExact(distanceData.original?.cosine, distanceData.original?.cosine_exact) : "undefined (zero norm)"} {distanceData.original?.coincident ? <span className="pill warn">coincident</span> : null}</div>
                  <div>
                    projected distance:{" "}
                    {distanceData.projected?.available
                      ? <><b>{fmtExact(distanceData.projected.distance, distanceData.projected.distance_exact)}</b> · contraction ratio {fmt(distanceData.projected.contraction_ratio, 5)} · original−projected {fmt(distanceData.projected.original_minus_projected, 5)} · basis {distanceData.projected.basis_id}</>
                      : <span className="faint">{distanceData.projected?.reason} — {distanceData.projected?.note}</span>}
                  </div>
                </div>
              )}
            </div>
          )}
          {selectedPoints.length < 2 && (
            <div className="faint small">Shift/ctrl-click a second point (scene or table) or use lasso to enable original-space vs projected distance inspection.</div>
          )}
        </div>
      </div>

      {compositionIncompatible ? (
        <div className="dbg-alert dbg-alert-error" role="alert" data-testid="geom-incompatible">
          <strong>Incompatible frozen basis space</strong>
          <span>
            This frozen basis was fitted in an unaligned model/tokenizer space ({Array.isArray(data?.incompatible_reasons) ? data.incompatible_reasons.join(", ") : "space mismatch"}).
            No coordinates are emitted or compared across unaligned spaces. Reset the basis or fit & freeze a new basis in the current space.
          </span>
        </div>
      ) : (
        data && (
          <div className="geom-view-wrap">
            <Geometry3D
              data={data}
              scope={data.scope}
              currentRevision={labSessionRevision}
              theme={theme === "dark" ? "dark" : "light"}
              selectedIds={selectedIds}
              primaryId={primaryId}
              onSelect={(id, additive) => pickPoint(id, additive)}
              onClearSelection={clearSelection}
              lassoMode={lassoMode}
              onLasso={handleLasso}
              height={height}
            />
          </div>
        )
      )}

      {data && (
        <div className="geom-lower-grid">
          <BasisPanel data={data} basisNotice={basisNotice} />

          <div className="geom-panel" data-testid="geom-selected-panel">
            <div className="geom-panel-title">
              Selected point & exact hidden-vector drilldown
              {selectedIds.length > 1 ? <span className="pill accent">+{selectedIds.length - 1} more selected</span> : null}
            </div>
            {!primary ? (
              <div className="faint small">Click a point in the 3D view or table to inspect coordinates, original-space neighbors, exact hidden values and edit options. Shift/ctrl-click adds points for distance comparison.</div>
            ) : (
              <>
                <div className="small mono geom-wrap">
                  <div><b>{primary.id}</b> <span className="pill ghost">{primary.kind}</span> <span className={`pill ${primary.provenance === "intervention_forecast" ? "warn" : "ok"}`}>{primary.provenance}</span></div>
                  <div>token <span className="chip-tok">{shortText(primary.token_text, 20)}</span> #{primary.token_id} {primary.kind !== "vocab" ? `· uid ${primary.token_uid} · context index ${primary.token_index}` : "· embedding table row"}</div>
                  <div>slot {primary.slot} · slot_id {primary.slot_id} · source_layer {primary.source_layer ?? "—"} · occurrence {primary.occurrence ?? "—"}</div>
                  <div>coordinates (exact): [{Array.isArray(primary.coordinate_exact) ? primary.coordinate_exact.join(", ") : "—"}]</div>
                  <div>hidden norm {fmt(primary.hidden_norm, 6)} · projected norm {fmt(primary.projected_norm, 6)} · projection error {fmt(primary.projection_error_norm, 6)} (relative {fmt(primary.projection_error_relative, 6)})</div>
                  {primary.recorded_baseline && (
                    <div className="geom-forecast-box" data-testid="geom-selected-baseline">
                      <b>Recorded baseline (separate provenance):</b> coords [{Array.isArray(primary.recorded_baseline.coordinates) ? primary.recorded_baseline.coordinates.map((x: number) => fmt(x, 5)).join(", ") : "—"}] ·
                      {" "}Δ forecast−recorded [{Array.isArray(primary.recorded_baseline.delta_coordinates) ? primary.recorded_baseline.delta_coordinates.map((x: number) => fmt(x, 5)).join(", ") : "—"}] ·
                      {" "}changed {String(primary.recorded_baseline.changed_from_recorded)} · provenance {primary.recorded_baseline.provenance}
                    </div>
                  )}
                  <div>hidden-vector link: kind {primary.hidden_vector?.kind} · {primary.hidden_vector?.kind === "event_tensor"
                    ? `event #${primary.hidden_vector.event_index} (${primary.hidden_vector.operation}) addr ${primary.hidden_vector.address ?? "—"} fingerprint ${String(primary.hidden_vector.fingerprint ?? "").slice(0, 22)}… row ${primary.hidden_vector.token_row_index}`
                    : `source ${primary.hidden_vector?.source ?? "model.embed_tokens.weight"} row ${primary.hidden_vector?.row_index ?? primary.token_id} shape [${primary.hidden_vector?.shape?.join("×") ?? ""}]`}</div>
                </div>
                <div className="row geom-inline">
                  {primary.hidden_vector?.kind === "event_tensor" ? (
                    <>
                      <button type="button" className="btn sm primary" onClick={() => void loadExactHidden(0)} disabled={exactLoading || steppingHeld} data-testid="geom-exact-load">
                        {exactLoading ? "Loading exact values…" : "Load exact hidden vector (paged slice)"}
                      </button>
                      <button type="button" className="btn sm" onClick={openDebugTensor} data-testid="geom-open-debug-tensor" title="Open this recorded event in the Debug tensor inspector">
                        Open in Debug tensor inspector
                      </button>
                    </>
                  ) : (
                    <button type="button" className="btn sm" onClick={() => setTab("embeddings")} data-testid="geom-open-embeddings">
                      Open Embeddings tab (model row #{primary.token_id})
                    </button>
                  )}
                </div>
                {exactError && <div className="dbg-alert dbg-alert-error small" role="alert" data-testid="geom-exact-error"><strong>Exact hidden vector</strong><span>{exactError}</span></div>}
                {exactData && (
                  <div className="geom-subpanel" data-testid="geom-exact-panel">
                    <div className="small mono geom-wrap">
                      exact hidden vector · event #{exactData.descriptor?.event?.index ?? "?"} ({exactData.descriptor?.event?.operation ?? "?"}) · fingerprint {String(exactData.descriptor?.event?.fingerprint ?? "").slice(0, 24)}… ·
                      capture {exactData.descriptor?.value?.capture?.mode ?? "recorded"} · shape [{Array.isArray(exactData.selection?.shape) ? exactData.selection.shape.join("×") : "?"}] · dtype {exactData.selection?.dtype ?? "?"}
                    </div>
                    <div className="row geom-inline">
                      <button type="button" className="btn sm ghost" onClick={() => void loadExactHidden(Math.max(0, exactOffset - 64))} disabled={exactOffset <= 0 || exactLoading} data-testid="geom-exact-prev">Prev</button>
                      <button type="button" className="btn sm ghost" onClick={() => void loadExactHidden(exactOffset + 64)} disabled={!exactData.page?.has_more || exactLoading} data-testid="geom-exact-next">Next</button>
                      <span className="faint small">cells {exactData.page?.offset ?? 0}–{Math.min((exactData.page?.total ?? 0), (exactData.page?.offset ?? 0) + (exactData.page?.returned ?? 0))} of {exactData.page?.total ?? 0} (exact unrounded repr)</span>
                    </div>
                    <div className="geom-exact-grid" data-testid="geom-exact-values">
                      {(exactData.page?.cells || []).map((c: AnyObj) => (
                        <span key={c.flat_index} className="mono small" title={`coord ${JSON.stringify(c.coord)}`}>
                          h{c.coord?.[c.coord.length - 1]}: <b>{c.exact}</b>
                        </span>
                      ))}
                    </div>
                  </div>
                )}
                {primary.kind !== "vocab" && (
                  <>
                    <div className="row geom-inline">
                      <label className="geom-field"><span className="faint">neighbor space</span>
                        <select className="input dbg-select" value={neighborSpace} onChange={(e) => setNeighborSpace(e.target.value as any)} data-testid="geom-neighbor-space">
                          <option value="vocab">vocabulary embedding rows (full vocab)</option>
                          <option value="context">computed context hidden points</option>
                        </select>
                      </label>
                      <label className="geom-num-label"><span className="faint">k</span>
                        <input className="input mono geom-num" type="number" min={1} max={64} step={1} value={neighborK} onChange={(e) => setNeighborK(e.target.value)} data-testid="geom-neighbor-k" aria-label="neighbor k" />
                      </label>
                      <button type="button" className="btn sm primary" onClick={() => void runNeighbors()} disabled={neighborsLoading || steppingHeld} data-testid="geom-neighbors-btn">
                        {neighborsLoading ? "Searching original space…" : "Pin nearest neighbors (original space)"}
                      </button>
                    </div>
                    {neighborsError && <div className="dbg-alert dbg-alert-error small" role="alert" data-testid="geom-neighbors-error"><strong>Neighbors</strong><span>{neighborsError}</span></div>}
                    {neighborsData && (
                      <div className="geom-subpanel" data-testid="geom-neighbors-panel">
                        <div className="small">
                          <b>Original-space nearest neighbors</b> · full d={neighborsData.distances?.dimension} float64 Euclidean ·
                          {" "}ties {neighborsData.distances?.tie_summary?.has_ties ? `yes (max group ${neighborsData.distances?.tie_summary?.max_tie_group_size})` : "none"} · provenance {neighborsData.provenance}
                        </div>
                        <div className="scroll-x">
                          <table className="t geom-table">
                            <thead><tr><th>rank</th><th>candidate</th><th>original distance (exact)</th><th>cosine</th><th>ties</th><th /></tr></thead>
                            <tbody>
                              {(neighborsData.neighbors || []).map((n: AnyObj) => (
                                <tr key={n.id}>
                                  <td className="mono">{n.rank}{n.tied ? ` (tie rank ${n.competition_rank})` : ""}</td>
                                  <td>
                                    <span className="chip-tok">{shortText(n.text, 16)}</span>{" "}
                                    <span className="faint mono">{n.kind === "vocab" ? `#${n.token_id}` : `${n.kind} uid ${n.token_uid} slot ${n.slot} ${n.slot_id}`}</span>
                                  </td>
                                  <td className="mono small">{n.distance_exact}</td>
                                  <td className="mono small">{n.cosine_defined ? fmt(n.cosine, 5) : "undefined"}</td>
                                  <td>{n.tied ? <span className="pill warn">tied ×{n.tie_group_size}</span> : <span className="faint">—</span>}</td>
                                  <td>
                                    {n.kind === "vocab" ? (
                                      <button type="button" className="btn sm ghost" onClick={() => pinToken(Number(n.token_id))} disabled={pinnedIds.includes(Number(n.token_id))} data-testid={`geom-neighbor-pin-${n.token_id}`}>
                                        {pinnedIds.includes(Number(n.token_id)) ? "pinned" : "pin"}
                                      </button>
                                    ) : pointMap.has(String(n.id)) ? (
                                      <button type="button" className="btn sm ghost" onClick={() => pickPoint(String(n.id), false)} data-testid={`geom-neighbor-select-${n.id}`}>select</button>
                                    ) : null}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}

                    <div className="geom-subpanel" data-testid="geom-edit-panel">
                      <div className="geom-panel-title">
                        Inverse-projection edit
                        <span className="pill warn">CONSTRAINED APPROXIMATION</span>
                      </div>
                      <div className="faint small">
                        The 3D projection is not invertible: this isolated edit changes only the three projection-axis components (minimal-norm hidden delta) and holds the
                        orthogonal complement fixed. It requires a frozen compatible basis and is applied only inside an isolated workspace; the resulting view is an explicit
                        intervention forecast with recorded baseline kept separate.
                      </div>
                      {!basisIdForEdit || !data?.basis_frozen ? (
                        <div className="small faint">Fit & freeze a basis first to enable constrained inverse-projection edits.</div>
                      ) : !data?.basis?.compatible ? (
                        <div className="small faint">Frozen basis is incompatible with the current model/tokenizer space; reset or fit a new basis first.</div>
                      ) : (
                        <>
                          <div className="row geom-inline">
                            <span className="faint">Δ projected axes 0 / 1 / 2</span>
                            {[
                              { v: deltaX, set: setDeltaX, l: "Δx", tid: "geom-delta-x" },
                              { v: deltaY, set: setDeltaY, l: "Δy", tid: "geom-delta-y" },
                              { v: deltaZ, set: setDeltaZ, l: "Δz", tid: "geom-delta-z" },
                            ].map((it) => (
                              <label key={it.l} className="geom-num-label">
                                <span className="faint">{it.l}</span>
                                <input className="input mono geom-num" type="number" step="0.05" value={it.v} onChange={(e) => it.set(e.target.value)} data-testid={it.tid} aria-label={it.l} />
                              </label>
                            ))}
                            <button type="button" className="btn sm" onClick={() => void runEditPreview()} disabled={editPreviewLoading || steppingHeld} data-testid="geom-edit-preview-btn">
                              {editPreviewLoading ? "Previewing constrained delta…" : "Preview constrained edit"}
                            </button>
                            <button
                              type="button" className="btn sm primary"
                              onClick={() => void applyGeometryEdit("apply_edit")}
                              disabled={!editPreview || editPreview._key !== editTargetKey || editBusy || steppingHeld}
                              data-testid="geom-edit-apply-btn"
                              title={editPreview?._key !== editTargetKey ? "Preview the current point/delta/frozen basis first" : "Apply this constrained approximation in the isolated geometry workspace"}
                            >
                              {editBusy ? "Applying…" : "Apply isolated forecast edit"}
                            </button>
                          </div>
                          {editPreviewError && <div className="dbg-alert dbg-alert-error small" role="alert" data-testid="geom-edit-preview-error"><strong>Edit preview</strong><span>{editPreviewError}</span></div>}
                          {editPreview && editPreview._key === editTargetKey && (
                            <div className="geom-subpanel" data-testid="geom-edit-preview-panel">
                              <div className="small"><b>Constrained approximation preview (read-only):</b> <span className="mono">{editPreview.approximation?.kind}</span> · orthogonal complement held fixed {String(editPreview.approximation?.orthogonal_complement_held_fixed)}</div>
                              <div className="faint small">{editPreview.edit?.approximation_note}</div>
                              <div className="small mono geom-wrap">
                                <div>projected before [{Array.isArray(editPreview.edit?.projected_before) ? editPreview.edit.projected_before.map((x: number) => fmt(x, 5)).join(", ") : "—"}] → requested target [{Array.isArray(editPreview.edit?.requested_target_projected) ? editPreview.edit.requested_target_projected.map((x: number) => fmt(x, 5)).join(", ") : "—"}] → achieved (cast) [{Array.isArray(editPreview.edit?.achieved_after_projected) ? editPreview.edit.achieved_after_projected.map((x: number) => fmt(x, 5)).join(", ") : "—"}]</div>
                                <div>requested Δ {JSON.stringify(editPreview.edit?.delta_projected)} · achieved Δ [{Array.isArray(editPreview.edit?.achieved_delta_projected) ? editPreview.edit.achieved_delta_projected.map((x: number) => fmt(x, 5)).join(", ") : "—"}] · projected delta error norm {fmt(editPreview.edit?.projected_delta_error_norm, 6)} (dtype {editPreview.edit?.cast_dtype})</div>
                                <div>projection error before {fmt(editPreview.edit?.projection_error_before, 6)} → after {fmt(editPreview.edit?.projection_error_after, 6)} · hidden delta norm {fmt(editPreview.edit?.delta_hidden_norm, 6)} · delta_hidden head [{Array.isArray(editPreview.edit?.delta_hidden) ? editPreview.edit.delta_hidden.slice(0, 5).map((x: number) => fmt(x, 5)).join(", ") : "—"} …]</div>
                                <div>delta_hidden exact[0..2] {Array.isArray(editPreview.edit?.delta_hidden_exact) ? editPreview.edit.delta_hidden_exact.slice(0, 3).join(", ") : "—"} … (full d-length vector in response)</div>
                              </div>
                            </div>
                          )}
                        </>
                      )}
                      <div className="row geom-inline">
                        <button type="button" className="btn sm ghost" onClick={() => void applyGeometryEdit("undo")} disabled={editBusy || steppingHeld || !editsActive} data-testid="geom-edit-undo-btn">
                          Undo last geometry edit
                        </button>
                        <button type="button" className="btn sm ghost" onClick={() => void applyGeometryEdit("reset")} disabled={editBusy || steppingHeld || !editsActive} data-testid="geom-edit-reset-btn">
                          Reset geometry edits
                        </button>
                        {editsActive && <span className="pill warn" data-testid="geom-workspace-active">isolated workspace active · {editState?.entries?.length ?? 0} rule(s)</span>}
                      </div>
                      {editError && <div className="dbg-alert dbg-alert-error small" role="alert" data-testid="geom-edit-error"><strong>Geometry edit</strong><span>{editError}</span></div>}
                      {editNotice && <div className="small geom-notice" data-testid="geom-edit-notice">{editNotice}</div>}
                      {editsActive && (
                        <div className="geom-forecast-box small" data-testid="geom-edit-state">
                          <b>Isolated geometry workspace entries:</b>
                          {(editState?.entries || []).map((e: AnyObj) => (
                            <div key={e.id} className="mono small">{e.id} · {e.kind} · basis {e.basis_id} · Δ {JSON.stringify(e.delta_projected)} → {e.target?.kind} uid {e.target?.token_uid} slot {e.target?.slot} · constrained approximation</div>
                          ))}
                          {editState?.forecast_active ? <div className="faint">Forecast active: displayed context points are explicit intervention_forecast values; recorded baseline is kept separately.</div> : null}
                        </div>
                      )}
                    </div>
                  </>
                )}
              </>
            )}
          </div>
        </div>
      )}

      {forecastMode && data?.recorded_baseline && (
        <div className="geom-forecast-box small" data-testid="geom-recorded-baseline-box">
          <b>Separate recorded baseline replay:</b> {data.recorded_baseline.count} context point(s) projected with the same frozen basis · provenance {data.recorded_baseline.provenance}
          {" "}({data.recorded_replay?.mode ?? "recorded_pass_replay"}; replay through event #{data.capture_boundary_event ?? "—"}). Displayed points are forecast provenance intervention_forecast and never merged into recorded pass values.
        </div>
      )}
      {data && (
        <details className="geom-details">
          <summary>Coverage, trajectory summary & provenance labels</summary>
          <div className="small geom-wrap" data-testid="geom-coverage-block">
            <div>token window: [{data.coverage?.token_start}, {data.coverage?.token_end}) of {data.coverage?.token_total} · {data.coverage?.windowed ? (data.coverage?.automatic ? "automatic tail window" : "explicit window") : "full grid"} · {data.coverage?.window_points} planned context point(s) / budget {data.coverage?.max_cells}</div>
            <div>vocab sample: {data.coverage?.vocab?.sampled ?? 0} ids from [{data.coverage?.vocab?.start ?? 0}, {data.coverage?.vocab?.end ?? 0}) {Array.isArray(data.coverage?.vocab?.pinned_ids) && data.coverage.vocab.pinned_ids.length ? `+ pinned ${data.coverage.vocab.pinned_ids.join(", ")}` : ""} of vocab {data.coverage?.vocab?.vocab_size}</div>
            <div>replay provenance: {data.provenance} · recorded replay {data.recorded_replay?.mode ?? "—"} through event #{data.capture_boundary_event ?? "—"} · later ops executed {String(data.replay?.no_later_ops_executed)} · after-boundary ops {data.replay?.after_boundary_ops_executed ?? 0}</div>
            {data.label_notes || null}
            <div>{data.labels?.edit_approximation}</div>
            <div>{data.labels?.distances}</div>
            <div>{data.labels?.out_of_scope}</div>
          </div>
        </details>
      )}
    </section>
  );
}
