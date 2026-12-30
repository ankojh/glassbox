import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { noRunToRead } from "../debug/controller";
import { NeedsPausedRun } from "../debug/PausedRun";
import { useLab, viewportScopeKey } from "../store";
import { controlApi } from "../control";
import { debugWorkspaceMounted, refreshStatus } from "../debug/controller";
import { Memory3D } from "../three/Memory3D";
import { useViewportSelection } from "../three/viewport/selection";
import { gradientCss, vis } from "../lib/color";
import {
  memory3dApi,
  memory3dErrText,
  isAbort,
  isTransientRace,
  type MemoryAddressMode,
  type MemoryCacheLayout,
  type Memory3DRequest,
  type MemoryParamLayout,
  type MemoryHole,
} from "./api";
import { buildMemoryItems, memoryTransform } from "./items";
import "./memory.css";

type AnyObj = Record<string, any>;

let memCmdSeq = 0;
function newCmd(prefix: string): string {
  memCmdSeq += 1;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && crypto.randomUUID) rand = crypto.randomUUID().replace(/-/g, "").slice(0, 10);
  } catch {}
  if (!rand) rand = Math.random().toString(36).slice(2, 10);
  return `${prefix}-${rand}-${memCmdSeq.toString(36)}`.slice(0, 100);
}

function fmtBytes(n: any): string {
  const v = Number(n);
  if (!Number.isFinite(v)) return "—";
  if (Math.abs(v) < 1024) return `${v.toLocaleString()} B`;
  if (Math.abs(v) < 1024 * 1024) return `${(v / 1024).toFixed(2)} KB (${v.toLocaleString()} B)`;
  if (Math.abs(v) < 1024 * 1024 * 1024) return `${(v / (1024 * 1024)).toFixed(2)} MB (${v.toLocaleString()} B)`;
  return `${(v / (1024 ** 3)).toFixed(2)} GB (${v.toLocaleString()} B)`;
}

function fmtNum(v: any, digits = 6): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "string") return v;
  if (typeof v !== "number" || !Number.isFinite(v)) return String(v);
  if (Object.is(v, -0)) return "0";
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return v.toExponential(Math.max(1, digits - 1));
  return String(Number(v.toPrecision(digits)));
}

function Pill({ tone, children, title, testId }: { tone?: "ok" | "warn" | "ghost" | "accent" | "danger"; children: React.ReactNode; title?: string; testId?: string }) {
  return <span className={`pill${tone ? ` ${tone}` : ""}`} title={title} data-testid={testId}>{children}</span>;
}

export function Memory3DWorkbench({
  mode = "experiments",
  compact = false,
  height = 380,
}: {
  mode?: "experiments" | "debug";
  compact?: boolean;
  height?: number;
}) {
  const debug = useLab((s) => s.debug);
  const theme = useLab((s) => s.theme);
  const setTab = useLab((s) => s.setTab);
  const requestEditorFocus = useLab((s) => s.requestEditorFocus);
  const labSessionRevision = useLab((s) => s.state?.revision);
  const snap = debug.snapshot;
  const cap = debug.capability;
  const ownershipLost = debug.ownershipLost;
  const pendingMap = debug.pending;
  const pendingBusy = useMemo(() => Object.values(pendingMap || {}).some((p: any) => p && p.status === "inflight"), [pendingMap]);
  const ready = !!snap && !!cap && !ownershipLost && !snap.closed && !noRunToRead(debug);
  const steppingHeld = !!snap && (pendingBusy || snap.state === "running" || snap.state === "pause_requested");
  const pausedReady = ready && !!snap && (snap.state === "ready" || snap.state === "paused" || snap.state === "complete");
  const base = useMemo(() => (snap && cap ? {
    control_id: snap.control_id,
    owner_capability: cap,
    expected_revision: snap.revision,
    cursor: snap.cursor,
  } : null), [snap?.control_id, snap?.revision, snap?.cursor, cap]);

  useEffect(() => {
    if (!pausedReady || debugWorkspaceMounted()) return;
    const t = window.setInterval(() => {
      const d = useLab.getState().debug;
      if (d.snapshot && d.capability && !d.ownershipLost && Object.keys(d.pending || {}).length === 0) {
        void refreshStatus({ quiet: true, reason: "Memory 3D view open" });
      }
    }, 4500);
    return () => window.clearInterval(t);
  }, [pausedReady]);

  // ---- request / layout state ----
  const [sourceTab, setSourceTab] = useState<"cache" | "params">("cache");
  const [cacheLayout, setCacheLayout] = useState<MemoryCacheLayout>("slot");
  const [addressMode, setAddressMode] = useState<MemoryAddressMode>("physical");
  const [paramLayout, setParamLayout] = useState<MemoryParamLayout>("tensor");
  const [paramTiles, setParamTiles] = useState<number>(8);

  const [data, setData] = useState<AnyObj | null>(null);
  const [loading, setLoading] = useState(false);
  const [viewError, setViewError] = useState<string | null>(null);
  const [refreshNonce, setRefreshNonce] = useState(0);
  const reqSeq = useRef(0);

  // ---- filters ----
  const [cacheKindFilter, setCacheKindFilter] = useState<"all" | "k" | "v">("all");
  const [cacheStatusFilter, setCacheStatusFilter] = useState<string>("all");
  const [cacheDtypeFilter, setCacheDtypeFilter] = useState<string>("all");
  const [paramStatusFilter, setParamStatusFilter] = useState<string>("all");
  const [paramDtypeFilter, setParamDtypeFilter] = useState<string>("all");
  const [paramTensorFilter, setParamTensorFilter] = useState<string>("all");
  const [slotFocusUid, setSlotFocusUid] = useState<string>("");

  // ---- actions ----
  const [rebuilding, setRebuilding] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    if (!pausedReady || !base || steppingHeld) {
      setLoading(false);
      return;
    }
    let cancelled = false;
    let ctrl: AbortController | null = null;
    const seq = ++reqSeq.current;
    setLoading(true);
    setViewError(null);
    const timer = window.setTimeout(async () => {
      ctrl = new AbortController();
      try {
        const req: Memory3DRequest = {
          ...base,
          cache_layout: cacheLayout,
          address_mode: addressMode,
          param_layout: paramLayout,
          param_tiles: Math.max(1, Math.min(64, Math.trunc(paramTiles || 8))),
          max_param_blocks: 1600,
        };
        const res = await memory3dApi.view(req, { signal: ctrl.signal });
        if (cancelled || ctrl.signal.aborted || seq !== reqSeq.current) return;
        const live = useLab.getState().debug.snapshot;
        if (!live || live.control_id !== base.control_id || Number(live.revision) !== Number(base.expected_revision) || String(live.cursor) !== String(base.cursor)) return;
        if (res.control_id && res.control_id !== base.control_id) return;
        if (res.revision != null && Number(res.revision) !== Number(base.expected_revision)) return;
        if (res.cursor != null && String(res.cursor) !== String(base.cursor)) return;
        setData(res);
      } catch (e: any) {
        if (cancelled || ctrl?.signal.aborted || isAbort(e) || seq !== reqSeq.current) return;
        if (isTransientRace(e)) return;
        setViewError(memory3dErrText(e));
      } finally {
        if (!cancelled && seq === reqSeq.current) setLoading(false);
      }
    }, 70);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      ctrl?.abort();
    };
  }, [base, pausedReady, steppingHeld, cacheLayout, addressMode, paramLayout, paramTiles, refreshNonce]);

  const scope = data?.scope ?? null;
  const currentRevision = Math.max(Number(labSessionRevision ?? 0), Number(snap?.session_revision ?? 0));
  const scopeKey = viewportScopeKey(scope, currentRevision);

  const cachePart = data?.cache || {};
  const paramPart = data?.params || {};
  const cacheBlocksAll: AnyObj[] = useMemo(() => (Array.isArray(cachePart.blocks) ? cachePart.blocks : []), [cachePart]);
  const cacheHolesAll: MemoryHole[] = useMemo(() => (Array.isArray(cachePart.holes) ? cachePart.holes : []), [cachePart]);
  const paramBlocksAll: AnyObj[] = useMemo(() => (Array.isArray(paramPart.blocks) ? paramPart.blocks : []), [paramPart]);
  const cacheAllPack = useMemo(() => buildMemoryItems(cacheBlocksAll, cacheHolesAll, "cache"), [cacheBlocksAll, cacheHolesAll]);
  const paramAllPack = useMemo(() => buildMemoryItems(paramBlocksAll, [], "params"), [paramBlocksAll]);
  const cacheSel = useViewportSelection({ scopeKey, items: cacheAllPack.items });
  const paramSel = useViewportSelection({ scopeKey, items: paramAllPack.items });

  const cacheDtypes = useMemo(() => Object.keys(cachePart.breakdown?.dtype || {}), [cachePart]);
  const cacheStatuses = useMemo(() => Object.keys(cachePart.breakdown?.status || {}), [cachePart]);
  const paramDtypes = useMemo(() => Object.keys(paramPart.breakdown?.dtype || {}), [paramPart]);
  const paramStatuses = useMemo(() => Object.keys(paramPart.breakdown?.status || {}), [paramPart]);
  const paramAllocations: AnyObj[] = useMemo(() => (Array.isArray(paramPart.allocations) ? paramPart.allocations : []), [paramPart]);

  useEffect(() => {
    if (cacheDtypeFilter !== "all" && !cacheDtypes.includes(cacheDtypeFilter)) setCacheDtypeFilter("all");
  }, [cacheDtypes, cacheDtypeFilter]);
  useEffect(() => {
    if (paramDtypeFilter !== "all" && !paramDtypes.includes(paramDtypeFilter)) setParamDtypeFilter("all");
  }, [paramDtypes, paramDtypeFilter]);
  useEffect(() => {
    if (paramTensorFilter !== "all" && !paramAllocations.some((a) => a.id === paramTensorFilter)) setParamTensorFilter("all");
  }, [paramAllocations, paramTensorFilter]);

  const cacheBlocksVisible = useMemo(() => cacheBlocksAll.filter((b) => {
    if (cacheKindFilter !== "all" && b.which !== cacheKindFilter) return false;
    if (cacheStatusFilter !== "all") {
      if (cacheStatusFilter === "nonclean" && b.status === "clean") return false;
      if (cacheStatusFilter !== "nonclean" && b.status !== cacheStatusFilter) return false;
    }
    if (cacheDtypeFilter !== "all" && b.dtype !== cacheDtypeFilter) return false;
    return true;
  }), [cacheBlocksAll, cacheKindFilter, cacheStatusFilter, cacheDtypeFilter]);
  const cacheVisiblePack = useMemo(
    () => buildMemoryItems(cacheBlocksVisible, cacheHolesAll, "cache", cacheAllPack.transform),
    [cacheBlocksVisible, cacheHolesAll, cacheAllPack.transform],
  );

  const paramBlocksVisible = useMemo(() => paramBlocksAll.filter((b) => {
    if (paramStatusFilter !== "all" && b.status !== paramStatusFilter) return false;
    if (paramDtypeFilter !== "all" && b.dtype !== paramDtypeFilter) return false;
    if (paramTensorFilter !== "all" && b.allocation_id !== paramTensorFilter) return false;
    return true;
  }), [paramBlocksAll, paramStatusFilter, paramDtypeFilter, paramTensorFilter]);
  const paramVisiblePack = useMemo(
    () => buildMemoryItems(paramBlocksVisible, [], "params", paramAllPack.transform),
    [paramBlocksVisible, paramAllPack.transform],
  );

  // make sure the selected id still maps to an item even when the filter hides it
  const cachePrimary = cacheSel.primaryId ? cacheBlocksAll.find((b) => b.id === cacheSel.primaryId) ?? null : null;
  const paramPrimary = paramSel.primaryId ? paramBlocksAll.find((b) => b.id === paramSel.primaryId) ?? null : null;

  const slotOptions = useMemo(() => {
    const seen = new Map<string, AnyObj>();
    for (const b of cacheBlocksAll) {
      const key = `${b.slot}`;
      if (!seen.has(key)) seen.set(key, b);
    }
    return Array.from(seen.values()).sort((a, b) => Number(a.slot) - Number(b.slot));
  }, [cacheBlocksAll]);

  const focusSlot = (uidKey: string) => {
    setSlotFocusUid(uidKey);
    const b = cacheBlocksAll.find((x) => String(x.uid) === uidKey);
    if (b) cacheSel.select(String(b.id), false, "external");
  };

  const rebuildCache = useCallback(async () => {
    if (!snap || !cap || !pausedReady || steppingHeld || rebuilding) return;
    setRebuilding(true);
    setActionError(null);
    try {
      const body: AnyObj = await controlApi.cacheApply({
        control_id: snap.control_id,
        owner_capability: cap,
        command_id: newCmd("mem-rebuild"),
        expected_revision: snap.revision,
        cursor: snap.cursor,
        op: "rebuild",
        params: {},
      });
      const mut = body?.cache_result?.mutation || {};
      setNotice(
        `Rebuilt cache from context in Python: slots ${mut.slots_before ?? "—"} → ${mut.slots_after ?? "—"} · ` +
        `bytes ${fmtBytes(mut.bytes_before)} → ${fmtBytes(mut.bytes_after)} · command ${body?.command?.id ?? "?"}`,
      );
      try { await refreshStatus({ quiet: true, reason: "memory3d cache rebuild" }); } catch {}
      setRefreshNonce((n) => n + 1);
    } catch (e: any) {
      setActionError(memory3dErrText(e));
      if (isTransientRace(e)) {
        try { await refreshStatus({ quiet: true, reason: "memory3d rebuild race" }); } catch {}
      }
    } finally {
      setRebuilding(false);
    }
  }, [snap, cap, pausedReady, steppingHeld, rebuilding]);

  const openCacheEditor = () => {
    if (!cachePrimary) return;
    requestEditorFocus({
      kind: "cache",
      slot: Number(cachePrimary.slot),
      uid: Number(cachePrimary.uid),
      layerSlot: Number(cachePrimary.layer_slot ?? 0),
      kvHead: Number(cachePrimary.kv_head ?? 0),
    });
    setTab("debug");
  };

  const openWeightsEditor = () => {
    if (!paramPrimary) return;
    requestEditorFocus({
      kind: "weights",
      tensor: String(paramPrimary.tensor),
      row: Number(paramPrimary.row_start ?? 0),
      col: Number(paramPrimary.col_start ?? 0),
    });
    setTab("debug");
  };

  const invCache = data?.inventory?.cache || {};
  const invParams = data?.inventory?.parameters || {};
  const occupancy = cachePart.occupancy || {};
  const lastChange = occupancy.last_change || null;
  const holes: MemoryHole[] = cacheHolesAll;
  const cacheHighlight = cachePart.highlight || {};
  const paramHighlight = paramPart.highlight || {};

  const cacheLegend = (
    <div className="vp-legend mem-legend">
      <span><span className="ramp" style={{ background: gradientCss("seq") }} /> cube colour: derived L2 norm</span>
      <span><span className="swatch" style={{ background: "#f07a1a" }} /> selected</span>
      <span><span className="swatch" style={{ background: "#16a34a" }} /> read by current event</span>
      <span><span className="swatch" style={{ background: "#dc2626" }} /> write / staged write</span>
      <span><span className="swatch" style={{ background: "#c27c0e" }} /> stale</span>
      <span><span className="swatch" style={{ background: "#7c3aed" }} /> ghost</span>
      <span><span className="swatch" style={{ background: "#9ca3af" }} /> masked</span>
      <span><span className="swatch" style={{ background: "#2563eb" }} /> edited/copied</span>
      <span><span className="swatch mem-hole-swatch" /> wireframe = evicted hole</span>
      <span>cube volume ∝ exact block bytes</span>
    </div>
  );
  const paramLegend = (
    <div className="vp-legend mem-legend">
      <span><span className="ramp" style={{ background: gradientCss("seq") }} /> cube colour: derived L2 norm</span>
      <span><span className="swatch" style={{ background: "#f07a1a" }} /> selected</span>
      <span><span className="swatch" style={{ background: "#16a34a" }} /> read by current event</span>
      <span><span className="swatch" style={{ background: "#dc2626" }} /> recent weights write</span>
      <span><span className="swatch" style={{ background: "#ca8a04" }} /> modified</span>
      <span><span className="swatch" style={{ background: "#be185d" }} /> branch override</span>
      <span>cube volume ∝ exact block bytes (clamped min for visibility)</span>
    </div>
  );

  const overlayHint = (
    <div className="mem-overlay-hint" data-testid="memory-overlay-hint">
      {sourceTab === "cache"
        ? `${addressMode === "physical" ? "PHYSICAL modelled allocation layout" : "VIRTUAL dense slot layout"} · holes ${holes.filter((h) => h.visible).length} · Cut plane = cutaway`
        : `PARAMETER blocks · ${paramLayout} axes · tiles ${paramPart.layout?.target_tiles_per_allocation ?? paramTiles}/allocation`}
    </div>
  );

  const derivedLabels = data ? [
    "cube volume encodes exact block bytes (minimum display clamp for small parameter tiles); colour encodes a separately derived Python L2 norm — exact values/bytes are in the linked table and selected panel",
    `${addressMode === "physical" ? "physical" : "virtual"} cache layout: ${addressMode === "physical" ? "modelled allocation addresses with persistent holes (derived from UID arena; NOT real RAM addresses)" : "authoritative dense/compacted KVCache slot indices"}`,
    data.labels?.footprint,
  ].filter(Boolean) as string[] : [];

  if (!snap || !cap || ownershipLost || noRunToRead(debug)) {
    return (
      <section className="card mem-workbench" data-testid="memory-workbench" data-memory-mode={mode}>
        <div className="mem-head">
          <h3>Cache & parameter storage in 3D</h3>
          <Pill>model math in Python</Pill>
        </div>
        <NeedsPausedRun id="memory">
          <p className="faint small">
            This view is read-only and never runs the control forward or autoplays; use the Debug editor jumps to rebuild/repair stale entries or patch parameters.
          </p>
        </NeedsPausedRun>
      </section>
    );
  }

  return (
    <section className={`card mem-workbench${compact ? " compact" : ""}`} data-testid="memory-workbench" data-memory-mode={mode}>
      <div className="mem-head">
        <div>
          <h3>Cache & parameter storage in 3D</h3>
          <div className="faint small">
            Switch K/V shelves by slot, head or position and parameter blocks by tensor, row and column. Byte-proportional footprint is shown separately from the derived numeric value.
          </div>
        </div>
        <div className="row mem-head-actions">
          <button type="button" className="btn sm" onClick={() => setRefreshNonce((n) => n + 1)} data-testid="memory-refresh-btn">Refresh</button>
          <Pill tone={snap.state === "paused" || snap.state === "ready" ? "ok" : "warn"}>{snap.state}</Pill>
          <Pill tone={invCache.reconciles && invParams.reconciles ? "ok" : "danger"} testId="memory-reconcile-pill">
            byte reconcile {invCache.reconciles && invParams.reconciles ? "exact" : "MISMATCH"}
          </Pill>
        </div>
      </div>

      <div className="row mem-banner">
        <Pill tone="accent">bound · control rev {data?.revision ?? "—"} · cursor {String(data?.cursor ?? "—").slice(0, 22)}</Pill>
        <Pill>session rev {data?.session_revision ?? "—"} · cache v{data?.cache_version ?? "—"} · model v{data?.model_version ?? "—"}</Pill>
        <Pill>branch {data?.session_branch ?? "—"} {data?.branch?.session_branch_name ? `(${data.branch.session_branch_name})` : ""}</Pill>
        {data?.scope?.graph_plan && <Pill tone="ghost">plan slots {data.scope.graph_plan.length} · stable slot ids</Pill>}
        {steppingHeld && <Pill tone="warn">held while control steps/runs</Pill>}
        {loading && <span className="faint small">Reading authoritative Python storage…</span>}
      </div>

      {viewError && (
        <div className="dbg-alert dbg-alert-error" role="alert" data-testid="memory-error">
          <strong>Storage view request</strong><span>{viewError}</span>
        </div>
      )}
      {actionError && (
        <div className="dbg-alert dbg-alert-error" role="alert" data-testid="memory-action-error">
          <strong>Cache rebuild</strong><span>{actionError}</span>
        </div>
      )}
      {notice && (
        <div className="dbg-alert dbg-alert-info" role="status" data-testid="memory-notice">
          <span>{notice}</span>
          <button type="button" className="btn sm ghost" onClick={() => setNotice(null)}>Dismiss</button>
        </div>
      )}

      <div className="mem-tabs" role="tablist" aria-label="Storage source">
        <button type="button" role="tab" aria-selected={sourceTab === "cache"} className={`btn sm${sourceTab === "cache" ? " primary" : ""}`} onClick={() => setSourceTab("cache")} data-testid="memory-tab-cache">
          K/V cache shelves · {invCache.blocks_bytes?.toLocaleString?.() ?? "—"} B / {invCache.inventory_bytes?.toLocaleString?.() ?? "—"} B
        </button>
        <button type="button" role="tab" aria-selected={sourceTab === "params"} className={`btn sm${sourceTab === "params" ? " primary" : ""}`} onClick={() => setSourceTab("params")} data-testid="memory-tab-params">
          Parameter blocks · {invParams.blocks_bytes?.toLocaleString?.() ?? "—"} B / {invParams.inventory_bytes?.toLocaleString?.() ?? "—"} B
        </button>
      </div>

      {data && sourceTab === "cache" && (
        <>
          <div className="mem-controls">
            <div className="mem-control-group">
              <span className="mem-group-title">K/V shelves & layout</span>
              <div className="row mem-inline">
                <span className="faint small">view</span>
                {(["slot", "head", "position"] as const).map((v) => (
                  <button key={v} type="button" className={`btn sm${cacheLayout === v ? " primary" : ""}`} onClick={() => setCacheLayout(v)} aria-pressed={cacheLayout === v} data-testid={`memory-cache-layout-${v}`}>
                    by {v}
                  </button>
                ))}
                {(["physical", "virtual"] as const).map((v) => (
                  <button key={v} type="button" className={`btn sm${addressMode === v ? " primary" : ""}`} onClick={() => setAddressMode(v)} aria-pressed={addressMode === v} data-testid={`memory-addr-${v}`}>
                    {v} layout
                  </button>
                ))}
              </div>
              <div className="row mem-inline">
                <label className="small">focus slot{" "}
                  <select className="input mem-select" value={slotFocusUid} onChange={(e) => focusSlot(e.target.value)} data-testid="memory-slot-focus" aria-label="Focus cache slot by UID">
                    <option value="">choose slot / uid…</option>
                    {slotOptions.map((b) => (
                      <option key={String(b.uid)} value={String(b.uid)}>slot {b.slot} · uid {b.uid} · {String(b.text ?? "").slice(0, 12)}</option>
                    ))}
                  </select>
                </label>
                <span className="faint small">Focus selects the slot's first block by UID (survives repacking); the Viewport Focus button/shortcut F centers the camera.</span>
              </div>
            </div>

            <div className="mem-control-group">
              <span className="mem-group-title">Split & filters</span>
              <div className="row mem-inline">
                <label className="small">K/V{" "}
                  <select className="input mem-select" value={cacheKindFilter} onChange={(e) => setCacheKindFilter(e.target.value as any)} data-testid="memory-cache-kind-filter" aria-label="Filter K or V">
                    <option value="all">all K+V</option>
                    <option value="k">K only</option>
                    <option value="v">V only</option>
                  </select>
                </label>
                <label className="small">status{" "}
                  <select className="input mem-select" value={cacheStatusFilter} onChange={(e) => setCacheStatusFilter(e.target.value)} data-testid="memory-cache-status-filter" aria-label="Filter cache status">
                    <option value="all">all statuses</option>
                    <option value="nonclean">any non-clean</option>
                    {cacheStatuses.map((s) => <option key={s} value={s}>{s}</option>)}
                  </select>
                </label>
                <label className="small">dtype{" "}
                  <select className="input mem-select" value={cacheDtypeFilter} onChange={(e) => setCacheDtypeFilter(e.target.value)} data-testid="memory-cache-dtype-filter" aria-label="Filter cache dtype">
                    <option value="all">all dtypes</option>
                    {cacheDtypes.map((d) => <option key={d} value={d}>{d}</option>)}
                  </select>
                </label>
              </div>
              <div className="small mem-breakdown" data-testid="memory-cache-breakdown">
                {(cachePart.breakdown?.kind ? Object.entries(cachePart.breakdown.kind) : []).map(([k, v]: any) => (
                  <Pill key={`k-${k}`} tone={k === "k" ? "accent" : "ghost"}>{k.toUpperCase()}: {v.blocks} blocks · {fmtBytes(v.bytes)}</Pill>
                ))}
                {(cachePart.breakdown?.status ? Object.entries(cachePart.breakdown.status) : []).map(([k, v]: any) => (
                  <Pill key={`s-${k}`} tone={k === "clean" ? "ok" : k === "stale" || k === "ghost" ? "warn" : "ghost"}>{k}: {v.blocks} blocks · {fmtBytes(v.bytes)}</Pill>
                ))}
                {(cachePart.breakdown?.dtype ? Object.entries(cachePart.breakdown.dtype) : []).map(([k, v]: any) => (
                  <Pill key={`d-${k}`}>{k}: {fmtBytes(v.bytes)}</Pill>
                ))}
                {Object.entries(cachePart.breakdown?.branch || {}).map(([k, v]: any) => (
                  <Pill key={`b-${k}`}>branch {k}: {fmtBytes(v.bytes)}</Pill>
                ))}
              </div>
            </div>

            <div className="mem-control-group">
              <span className="mem-group-title">Occupancy before/after & repair</span>
              <div className="small mem-occ" data-testid="memory-occupancy">
                <div>
                  <b>current:</b> {occupancy.current?.slots ?? "—"} slots · {fmtBytes(occupancy.current?.bytes ?? 0)} · {occupancy.current?.block_count ?? "—"} live blocks · {occupancy.current?.hole_count ?? 0} holes ({fmtBytes(occupancy.current?.holes_freed_bytes ?? 0)} freed, not live)
                </div>
                <div data-testid="memory-occupancy-last">
                  <b>last change:</b>{" "}
                  {lastChange
                    ? <>#{lastChange.seq} {lastChange.op}{lastChange.reason ? ` (${lastChange.reason})` : ""} · slots {lastChange.slots_before ?? "—"} → {lastChange.slots_after ?? "—"} · bytes {fmtBytes(lastChange.bytes_before ?? 0)} → {fmtBytes(lastChange.bytes_after ?? 0)}</>
                    : "no cache mutation event with before/after recorded yet"}
                </div>
                <div className="mem-reconcile" data-testid="memory-cache-reconcile">
                  Σ blocks <b>{Number(invCache.blocks_bytes ?? 0).toLocaleString()}</b> B = inventory <b>{Number(invCache.inventory_bytes ?? 0).toLocaleString()}</b> B{" "}
                  {invCache.reconciles ? <Pill tone="ok">exact</Pill> : <Pill tone="danger">mismatch</Pill>}
                  {" "}· GQA stored K {Number(invCache.k_bytes ?? 0).toLocaleString()} B + V {Number(invCache.v_bytes ?? 0).toLocaleString()} B; theoretical MHA would be {Number(invCache.theoretical_mha_bytes ?? 0).toLocaleString()} B (saved {Number(invCache.gqa_saved_bytes ?? 0).toLocaleString()} B, no expansion)
                </div>
              </div>
              <div className="row mem-inline">
                <button type="button" className="btn sm" onClick={() => void rebuildCache()} disabled={rebuilding || steppingHeld || !pausedReady || snap?.cache?.boundary?.safe === false} data-testid="memory-rebuild-cache" title={snap?.cache?.boundary?.safe === false ? String(snap?.cache?.boundary?.message || "cache boundary not safe") : "Rebuild the live paused cache from current context (return to fresh)"}>
                  {rebuilding ? "Rebuilding…" : "Rebuild cache (clear stale status)"}
                </button>
                {snap?.cache?.boundary && snap.cache.boundary.safe === false && <span className="faint small">unsafe boundary: {String(snap.cache.boundary.reason ?? snap.cache.boundary.message ?? "")}</span>}
              </div>
            </div>
          </div>

          <div className="small mem-highlight" data-testid="memory-cache-highlight">
            <b>Current event:</b>{" "}
            {data.current_event
              ? <>#{data.current_event.index} <span className="mono">{data.current_event.operation}</span>{data.current_event.slot != null ? ` · slot ${data.current_event.slot}` : ""}{data.current_event.source_layer != null && data.current_event.source_layer >= 0 ? ` · source L${data.current_event.source_layer}` : ""}</>
              : "no recorded event yet"}{" "}
            · read blocks <b>{Array.isArray(cacheHighlight.cache_read_ids) ? cacheHighlight.cache_read_ids.length : 0}</b> · write/staged-write blocks <b>{Array.isArray(cacheHighlight.cache_write_ids) ? cacheHighlight.cache_write_ids.length : 0}</b>.
            {" "}{cacheHighlight.note}
          </div>

          <div className="mem-view-wrap">
            <Memory3D
              viewKey="memory-cache"
              sceneKind="memory-cache"
              title="KV cache storage shelves 3D viewport"
              mode="cache"
              items={cacheVisiblePack.items}
              holes={cacheHolesAll}
              transform={cacheAllPack.transform}
              scope={scope as any}
              currentRevision={currentRevision}
              theme={theme === "dark" ? "dark" : "light"}
              selectedIds={cacheSel.selectedIds}
              primaryId={cacheSel.primaryId}
              onSelect={(id, additive) => cacheSel.select(id, additive, "scene")}
              onClearSelection={() => cacheSel.clear("clear")}
              height={height}
              axisLabels={[
                String(cachePart.layout?.axes?.[0] ?? "slot"),
                String(cachePart.layout?.axes?.[1] ?? "layer slot"),
                String(cachePart.layout?.axes?.[2] ?? "KV head / K-V"),
              ]}
              legend={cacheLegend}
              hud={<div className="mem-hud"><Pill tone="accent">{cacheLayout}</Pill><Pill>{addressMode}</Pill><Pill tone={cacheHighlight.read_k || cacheHighlight.read_v ? "ok" : "ghost"}>event {data.current_event?.operation ?? "—"}</Pill></div>}
              derivedLabels={derivedLabels}
              tableLabel="KV cache storage blocks (exact bytes; derived L2 norm; stable UID/slot_id ids)"
              searchPlaceholder="filter blocks (K/V, uid, slot, token, layer slot, status, dtype…)"
              overlay={overlayHint}
            />
          </div>
          {cacheSel.scopeNotice && <div className="small mem-notice" data-testid="memory-cache-selection-notice">{cacheSel.scopeNotice}</div>}

          <div className="mem-lower-grid">
            <div className="mem-panel" data-testid="memory-selected-cache">
              <div className="mem-panel-title">Selected cache block</div>
              {!cachePrimary ? (
                <div className="faint small">Click a block in 3D or the table, or choose a slot to focus. Selection ids use the stable token UID + stable layer slot_id + KV head + K/V, so repacking a slot does not lose the selection; an evicted UID is reported as removed.</div>
              ) : (
                <>
                  <div className="small mono mem-wrap">
                    <div><b>{cachePrimary.id}</b></div>
                    <div>slot <b>{cachePrimary.slot}</b> · physical addr <b>{cachePrimary.physical_addr}</b> · uid <b>{cachePrimary.uid}</b> · token <span className="chip-tok">{vis(String(cachePrimary.text ?? ""))}</span> pos {cachePrimary.pos ?? "—"} · ctx idx {cachePrimary.ctx_index ?? "—"}</div>
                    <div>layer slot <b>{cachePrimary.layer_slot}</b> · slot_id <b>{cachePrimary.layer_slot_id}</b> → source L{cachePrimary.source_layer}{cachePrimary.occurrence > 0 ? `#${cachePrimary.occurrence + 1}` : ""} · KV head <b>{cachePrimary.kv_head}</b> · shared query heads [{String((cachePrimary.shared_query_heads || []).join(", "))}]</div>
                    <div>which <b>{String(cachePrimary.which).toUpperCase()}</b> · {cachePrimary.dtype} · vector dim {cachePrimary.d_head} × {cachePrimary.element_bytes} B · <b>{Number(cachePrimary.bytes).toLocaleString()} B</b> (exact block bytes) · derived L2 norm <b>{fmtNum(cachePrimary.value, 8)}</b></div>
                    <div>state <b>{cachePrimary.status}</b>{cachePrimary.states?.length ? ` (${(cachePrimary.states || []).join(", ")})` : ""} · stale {String(!!cachePrimary.stale)} · ghost {String(!!cachePrimary.ghost)} · masked {String(!!cachePrimary.masked)} · edited {String(!!cachePrimary.edited)} · dependency {String(cachePrimary.dependency?.origin ?? "—")} write rev {String(cachePrimary.dependency?.write_revision ?? "—")}/{String(cachePrimary.dependency?.write_compute_revision ?? "—")}</div>
                    <div>branch {String(cachePrimary.branch ?? "—")} {cachePrimary.branch_name ? `(${cachePrimary.branch_name})` : ""} · current-event highlight <b>{cachePrimary.highlight ?? "none"}</b></div>
                  </div>
                  <div className="row mem-inline">
                    <button type="button" className="btn sm primary" onClick={openCacheEditor} data-testid="memory-open-cache-editor">Open in cache editor (Debug)</button>
                    <button type="button" className="btn sm" onClick={() => setSlotFocusUid(String(cachePrimary.uid))} data-testid="memory-focus-slot-btn">Keep slot UID focused</button>
                  </div>
                </>
              )}
            </div>

            <div className="mem-panel" data-testid="memory-holes-panel">
              <div className="mem-panel-title">Evicted holes & virtual vs physical layout</div>
              <div className="small faint">
                <b>Virtual</b> layout shows authoritative dense/compacted slot indices: removing a slot shifts later indices. <b>Physical</b> layout shows modelled allocation addresses tracked per UID; evicted allocations leave wireframe holes with freed bytes (not live bytes). This is a logical layout, not real RAM addresses.
              </div>
              {holes.length === 0 ? (
                <div className="faint small">No evicted holes recorded in this session arena yet.</div>
              ) : (
                <div className="scroll-x mem-hole-table">
                  <table className="t small" data-testid="memory-holes-table">
                    <thead><tr><th>hole id</th><th>uid</th><th>token</th><th>old slot</th><th>pos</th><th>freed bytes</th><th>event</th><th>reason</th><th>visible</th></tr></thead>
                    <tbody>
                      {holes.map((h) => (
                        <tr key={String(h.id)}>
                          <td className="mono">addr {h.addr}</td>
                          <td className="num">{h.uid}</td>
                          <td>{vis(String(h.text ?? ""))}</td>
                          <td className="num">{h.slot_at_eviction ?? "—"}</td>
                          <td className="num">{h.pos ?? "—"}</td>
                          <td className="num">{Number(h.freed_bytes).toLocaleString()} B</td>
                          <td className="mono">#{h.event_seq ?? "—"} {h.event_op ?? "—"}</td>
                          <td>{String(h.reason ?? "—")}</td>
                          <td>{h.visible ? "yes" : "virtual only"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              {Array.isArray(occupancy.recent_events) && occupancy.recent_events.length > 0 && (
                <details className="mem-details">
                  <summary>Recent cache audit events ({occupancy.recent_events.length})</summary>
                  <div className="scroll-x"><table className="t small" data-testid="memory-cache-events-table">
                    <thead><tr><th>seq</th><th>op</th><th>reason</th><th>slots</th><th>bytes</th><th>rev</th></tr></thead>
                    <tbody>
                      {occupancy.recent_events.map((ev: AnyObj) => (
                        <tr key={String(ev.seq)}>
                          <td className="num">{ev.seq}</td>
                          <td className="mono">{ev.op}</td>
                          <td>{ev.reason ?? "—"}</td>
                          <td className="num">{ev.slots_before ?? "—"} → {ev.slots_after ?? "—"}</td>
                          <td className="num">{fmtNum(ev.bytes_before, 6)} → {fmtNum(ev.bytes_after, 6)}</td>
                          <td className="num">{ev.revision ?? "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table></div>
                </details>
              )}
            </div>
          </div>
        </>
      )}

      {data && sourceTab === "params" && (
        <>
          <div className="mem-controls">
            <div className="mem-control-group">
              <span className="mem-group-title">Parameter blocks by tensor, row & column</span>
              <div className="row mem-inline">
                <span className="faint small">axes</span>
                {(["tensor", "row", "column"] as const).map((v) => (
                  <button key={v} type="button" className={`btn sm${paramLayout === v ? " primary" : ""}`} onClick={() => setParamLayout(v)} aria-pressed={paramLayout === v} data-testid={`memory-param-layout-${v}`}>
                    by {v}
                  </button>
                ))}
                <label className="small">tiles / tensor{" "}
                  <input className="input mem-num" type="number" min={1} max={32} step={1} value={paramTiles} onChange={(e) => setParamTiles(Math.max(1, Math.min(32, Math.trunc(Number(e.target.value) || 1))))} data-testid="memory-param-tiles" aria-label="Tiles per tensor" />
                </label>
              </div>
              <div className="small faint">
                Each block is a contiguous row-range × column-range tile of one unique storage allocation. True tied aliases resolve to one allocation; equal values in separate storage stay separate.
              </div>
            </div>

            <div className="mem-control-group">
              <span className="mem-group-title">Split & filters</span>
              <div className="row mem-inline">
                <label className="small">tensor{" "}
                  <select className="input mem-select mem-select-wide" value={paramTensorFilter} onChange={(e) => setParamTensorFilter(e.target.value)} data-testid="memory-param-tensor-filter" aria-label="Filter tensor allocation">
                    <option value="all">all allocations ({paramAllocations.length})</option>
                    {paramAllocations.map((a) => (
                      <option key={a.id} value={a.id}>{a.representative}{a.aliases?.length > 1 ? ` (+${a.aliases.length - 1} alias)` : ""}</option>
                    ))}
                  </select>
                </label>
                <label className="small">status{" "}
                  <select className="input mem-select" value={paramStatusFilter} onChange={(e) => setParamStatusFilter(e.target.value)} data-testid="memory-param-status-filter" aria-label="Filter parameter status">
                    <option value="all">all statuses</option>
                    {paramStatuses.map((s) => <option key={s} value={s}>{s}</option>)}
                  </select>
                </label>
                <label className="small">dtype{" "}
                  <select className="input mem-select" value={paramDtypeFilter} onChange={(e) => setParamDtypeFilter(e.target.value)} data-testid="memory-param-dtype-filter" aria-label="Filter parameter dtype">
                    <option value="all">all dtypes</option>
                    {paramDtypes.map((d) => <option key={d} value={d}>{d}</option>)}
                  </select>
                </label>
              </div>
              <div className="small mem-breakdown" data-testid="memory-param-breakdown">
                {Object.entries(paramPart.breakdown?.dtype || {}).map(([k, v]: any) => <Pill key={`d-${k}`}>{k}: {v.allocations} allocs · {fmtBytes(v.bytes)}</Pill>)}
                {Object.entries(paramPart.breakdown?.status || {}).map(([k, v]: any) => <Pill key={`s-${k}`} tone={k === "clean" ? "ok" : k === "branch_override" ? "warn" : "ghost"}>{k}: {v.allocations} allocs · {fmtBytes(v.bytes)}</Pill>)}
                {Object.entries(paramPart.breakdown?.branch || {}).map(([k, v]: any) => <Pill key={`b-${k}`}>branch {k}: {v.allocations} allocs · {fmtBytes(v.bytes)}</Pill>)}
              </div>
            </div>

            <div className="mem-control-group">
              <span className="mem-group-title">Inventory & alias reconciliation</span>
              <div className="small mem-occ" data-testid="memory-param-reconcile">
                <div>
                  Σ tile blocks <b>{Number(invParams.blocks_bytes ?? 0).toLocaleString()}</b> B = unique allocation inventory <b>{Number(invParams.inventory_bytes ?? 0).toLocaleString()}</b> B{" "}
                  {invParams.reconciles ? <Pill tone="ok">exact</Pill> : <Pill tone="danger">mismatch</Pill>}
                </div>
                <div>
                  {invParams.tensor_count} tensors → <b>{invParams.allocation_count}</b> unique storage allocations · compute bytes {fmtBytes(invParams.unique_compute_bytes ?? 0)} · original storage {fmtBytes(invParams.unique_storage_bytes ?? 0)}
                </div>
                <div>
                  naive sum over tensors would be {Number(invParams.naive_compute_bytes_including_aliases ?? 0).toLocaleString()} B; tied aliases saved {(invParams.tied_aliases_resolved || []).length} duplicate allocation(s) ({Number(invParams.tied_saved_compute_bytes ?? 0).toLocaleString()} B not double-counted)
                </div>
                {(invParams.tied_aliases_resolved || []).map((a: AnyObj) => (
                  <div key={a.allocation_id} className="mono small">tied: {(a.aliases || []).join(" = ")} → one allocation</div>
                ))}
              </div>
            </div>
          </div>

          <div className="small mem-highlight" data-testid="memory-param-highlight">
            <b>Current event:</b>{" "}
            {data.current_event
              ? <>#{data.current_event.index} <span className="mono">{data.current_event.operation}</span>{data.current_event.source_layer != null && data.current_event.source_layer >= 0 ? ` · source L${data.current_event.source_layer}` : ""}</>
              : "no recorded event yet"}{" "}
            · read allocations <b>{(paramHighlight.param_read_allocations || []).length}</b> · recent weight-write allocations <b>{((paramHighlight.recent_weight_write?.allocations) || []).length}</b>.
            {" "}{paramHighlight.note}
          </div>

          <div className="mem-view-wrap">
            <Memory3D
              viewKey="memory-params"
              sceneKind="memory-params"
              title="Parameter storage blocks 3D viewport"
              mode="params"
              items={paramVisiblePack.items}
              holes={[]}
              transform={paramAllPack.transform}
              scope={scope as any}
              currentRevision={currentRevision}
              theme={theme === "dark" ? "dark" : "light"}
              selectedIds={paramSel.selectedIds}
              primaryId={paramSel.primaryId}
              onSelect={(id, additive) => paramSel.select(id, additive, "scene")}
              onClearSelection={() => paramSel.clear("clear")}
              height={height}
              axisLabels={[
                String(paramPart.layout?.axes?.[0] ?? "column tile"),
                String(paramPart.layout?.axes?.[1] ?? "row tile"),
                String(paramPart.layout?.axes?.[2] ?? "tensor allocation"),
              ]}
              legend={paramLegend}
              hud={<div className="mem-hud"><Pill tone="accent">{paramLayout}</Pill><Pill>{paramBlocksVisible.length}/{paramBlocksAll.length} blocks</Pill><Pill tone={paramHighlight.param_read_allocations?.length ? "ok" : "ghost"}>event {data.current_event?.operation ?? "—"}</Pill></div>}
              derivedLabels={derivedLabels}
              tableLabel="Parameter blocks (tile of one unique storage allocation; exact bytes partition; derived L2 norm)"
              searchPlaceholder="filter blocks (tensor, alias, rows, cols, dtype, status…)"
              overlay={overlayHint}
            />
          </div>
          {paramSel.scopeNotice && <div className="small mem-notice" data-testid="memory-param-selection-notice">{paramSel.scopeNotice}</div>}

          <div className="mem-lower-grid">
            <div className="mem-panel mem-panel-wide" data-testid="memory-selected-param">
              <div className="mem-panel-title">Selected parameter block</div>
              {!paramPrimary ? (
                <div className="faint small">Click a tile in 3D or the table to inspect its tensor allocation, exact row/column bounds, bytes, layout, derived L2 norm and edit status. Use the jump button to open the tensor/row/column in the live weights editor.</div>
              ) : (
                <>
                  <div className="small mono mem-wrap">
                    <div><b>{paramPrimary.id}</b> · allocation <b>{paramPrimary.allocation_id}</b></div>
                    <div>tensor <b>{paramPrimary.tensor}</b>{paramPrimary.aliases?.length > 1 ? ` · tied aliases [${(paramPrimary.aliases || []).join(", ")}] (${paramPrimary.alias_kind})` : " · unique storage allocation"}</div>
                    <div>shape [{Array.isArray(paramPrimary.shape) ? paramPrimary.shape.join(" × ") : "—"}] · tile rows [{paramPrimary.row_start}, {paramPrimary.row_end}) × cols [{paramPrimary.col_start}, {paramPrimary.col_end}) = <b>{Number(paramPrimary.elements).toLocaleString()}</b> elements</div>
                    <div>{paramPrimary.dtype} compute ({paramPrimary.element_bytes} B/element) → <b>{Number(paramPrimary.bytes).toLocaleString()} B</b> exact tile bytes · derived L2 norm <b>{fmtNum(paramPrimary.value, 8)}</b> · RMS <b>{fmtNum(paramPrimary.rms, 8)}</b></div>
                    <div>status <b>{paramPrimary.status}</b> · modified {String(!!paramPrimary.modified)} · branch changed {String(!!paramPrimary.branch_changed)}{(paramPrimary.branch_override_branches || []).length ? ` · override branches [${(paramPrimary.branch_override_branches || []).join(", ")}]` : ""} · roles [{(paramPrimary.roles || []).join(", ")}]</div>
                    <div>branch {String(paramPrimary.branch ?? "—")} · highlight <b>{paramPrimary.highlight ?? "none"}</b> · recent weights write {String(!!paramPrimary.recent_write)}</div>
                  </div>
                  <div className="row mem-inline">
                    <button type="button" className="btn sm primary" onClick={openWeightsEditor} data-testid="memory-open-weights-editor">Open in weights editor (Debug)</button>
                    <button type="button" className="btn sm" onClick={() => setParamTensorFilter(String(paramPrimary.allocation_id))} data-testid="memory-filter-tensor-btn">Filter to this allocation</button>
                  </div>
                </>
              )}
            </div>
            <div className="mem-panel" data-testid="memory-branch-panel">
              <div className="mem-panel-title">Branch changes & weight audit</div>
              <div className="small">
                <div>session branch <b>{String(data.branch?.session_branch ?? "—")}</b>{data.branch?.session_branch_name ? ` (${data.branch.session_branch_name})` : ""} · control branch {String(data.branch?.control_branch ?? "—")} · {Array.isArray(data.branch?.session_branches) ? data.branch.session_branches.length : 0} branch(es) recorded</div>
                <div>modified tensors: {(data.branch?.weight_branch_changes?.weights_branch_state?.branches?.[String(data.session_branch)] || []).length} override(s) on current branch</div>
                {data.branch?.weight_branch_changes?.recent_weights_change ? (
                  <div className="mono small mem-wrap">
                    latest weights audit #{data.branch.weight_branch_changes.recent_weights_change.seq} {data.branch.weight_branch_changes.recent_weights_change.action} {data.branch.weight_branch_changes.recent_weights_change.op} · model v{String(data.branch.weight_branch_changes.recent_weights_change.model_version_before ?? "—")} → v{String(data.branch.weight_branch_changes.recent_weights_change.model_version_after ?? "—")} · targets [{(data.branch.weight_branch_changes.recent_weights_change.targets || []).slice(0, 4).join(", ")}]
                  </div>
                ) : <div className="faint small">no live weight patch logged on this control yet</div>}
              </div>
            </div>
          </div>
        </>
      )}

      {!data && !loading && pausedReady && (
        <div className="faint small">No storage response yet. Use Refresh or wait for the paused control snapshot.</div>
      )}
      {steppingHeld && (
        <div className="dbg-alert dbg-alert-warn" role="status" data-testid="memory-held">
          <strong>Control is {snap.state}</strong>
          <span>The storage view is held until the control settles at a paused boundary; no request is sent while stepping or running.</span>
        </div>
      )}

      <div className="small faint mem-explain">
        <b>Authoritative Python values:</b> KV tensors and per-slot metadata, parameter shapes/strides/dtypes and storage alias groups are read directly in Python.
        Block L2 norms, occupancy before/after, holes (modelled allocation arena) and current-event read/write highlights are labelled derived metadata bound to control/session revisions.
        No autoplay, no run-ahead, and no real RAM addresses are inferred.
      </div>
    </section>
  );
}

export default Memory3DWorkbench;
