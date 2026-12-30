import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { NeedsPausedRun } from "../debug/PausedRun";
import { useModelShape } from "../model/shape";
import { useLab } from "../store";
import { Card } from "../components/ui";
import * as ctl from "../debug/controller";
import type { SliceCell } from "../control";
import { ActivationVolume3D } from "../three/ActivationVolume3D";
import {
  isAbort,
  volumeApi,
  volumeErrText,
  type VolumeCell,
  type VolumeCompareResponse,
  type VolumeFeatureMode,
  type VolumeGraphNode,
  type VolumeGraphResponse,
  type VolumeResponse,
  type VolumeScalarResponse,
  type VolumeSpec,
  type VolumeStatistic,
  type VolumeView,
} from "./api";
import "./volume.css";

const COMMON_OPS = [
  "resid_post", "resid_pre", "attn_out", "mlp_out", "resid_mid",
  "q", "k", "v", "scores", "mask_apply", "pattern", "z",
  "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
  "gate_activation", "act", "down_proj", "input_norm", "post_attention_norm",
  "embed", "final", "final_norm", "logits",
];

const STAT_OPTS: { v: VolumeStatistic; l: string }[] = [
  { v: "mean", l: "mean (signed)" },
  { v: "absmax", l: "absmax magnitude" },
  { v: "min", l: "min (signed)" },
  { v: "max", l: "max (signed)" },
  { v: "rms", l: "rms (root mean square)" },
  { v: "l2", l: "L2 norm" },
];

function parseOpt(raw: string): number | null {
  const s = raw.trim();
  if (!s) return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function fmt(v: number | null | undefined, digits = 6): string {
  if (v === null || v === undefined) return "—";
  if (typeof v !== "number" || !Number.isFinite(v)) return String(v);
  const av = Math.abs(v);
  if (av !== 0 && (av < 1e-4 || av >= 1e6)) return v.toExponential(Math.max(1, digits - 1));
  return String(Number(v.toPrecision(digits)));
}

function fmtExact(v: number | null | undefined, exact?: string | null): string {
  if (typeof exact === "string" && exact) return exact;
  return fmt(v, 8);
}

function decodeFlat(coord: number[], shape: number[]): number {
  let flat = 0;
  for (let i = 0; i < shape.length; i++) flat = flat * Math.max(1, shape[i]) + (coord[i] ?? 0);
  return flat;
}

function buildSpec(opts: {
  operation: string;
  slotFilter: string;
  featureMode: VolumeFeatureMode;
  feature: number;
  bins: number;
  statistic: VolumeStatistic;
  view: VolumeView;
}): VolumeSpec {
  return {
    operation: opts.operation,
    slot: opts.slotFilter === "all" ? null : Number(opts.slotFilter),
    feature_mode: opts.featureMode,
    feature: opts.featureMode === "binned" || opts.featureMode === "statistic" ? 0 : opts.feature,
    bins: opts.bins,
    statistic: opts.statistic,
    view: opts.view,
  };
}

function specLabel(spec: VolumeSpec, rev?: number): string {
  const slot = spec.slot == null ? "all slots" : `slot ${spec.slot}`;
  const f = spec.feature_mode === "exact"
    ? `feature ${spec.feature ?? 0}`
    : spec.feature_mode === "binned"
      ? `${spec.bins ?? 8} feature bins (${spec.statistic})`
      : `stat ${spec.statistic} over all features`;
  return `${spec.operation} · ${slot} · ${f} · view ${spec.view ?? "parent"}${rev != null ? ` · rev ${rev}` : ""}`;
}

function statusText(cell: VolumeCell): string {
  if (!cell.computed) return `uncomputed · ${cell.missing_reason ?? "missing"}`;
  return cell.nonfinite ? "nonfinite" : cell.derived ? "computed (derived)" : "computed";
}

// --------------------------------------------------------------- exploded graph
function ExplodedGraph({
  graph,
  selectedEvent,
  onPickNode,
}: {
  graph: VolumeGraphResponse;
  selectedEvent: number | null;
  onPickNode: (node: VolumeGraphNode) => void;
}) {
  const layout = useMemo(() => {
    const byId = new Map(graph.nodes.map((n) => [n.id, n]));
    const depth = new Map<string, number>();
    const visiting = new Set<string>();
    const parentsInternal = new Map<string, string[]>();
    for (const n of graph.nodes) {
      parentsInternal.set(n.id, n.parents.filter((p) => byId.has(p)));
    }
    const depthOf = (id: string): number => {
      if (depth.has(id)) return depth.get(id)!;
      if (visiting.has(id)) return 0;
      visiting.add(id);
      let d = 0;
      for (const p of parentsInternal.get(id) ?? []) d = Math.max(d, depthOf(p) + 1);
      visiting.delete(id);
      depth.set(id, d);
      return d;
    };
    const externalIds = new Map<string, { id: string; operation: string; slot_id?: string }>();
    for (const e of graph.edges) {
      if (e.external && !byId.has(e.parent)) {
        externalIds.set(e.parent, { id: e.parent, operation: String(e.parent_operation ?? "external parent") });
      }
    }
    const hasExternal = externalIds.size > 0;
    const colOffset = hasExternal ? 1 : 0;
    const cols = new Map<number, string[]>();
    for (const n of graph.nodes) {
      const col = depthOf(n.id) + colOffset;
      const arr = cols.get(col) ?? [];
      arr.push(n.id);
      cols.set(col, arr);
    }
    for (const n of graph.nodes) {
      const col = depth.get(n.id)! + colOffset;
      const arr = cols.get(col)!;
      arr.sort((a, b) => (byId.get(a)?.event_index ?? 0) - (byId.get(b)?.event_index ?? 0));
    }
    const extList = Array.from(externalIds.keys());
    const positions = new Map<string, { x: number; y: number; w: number; h: number }>();
    let maxRows = 1;
    for (const [col, ids] of Array.from(cols.entries()).sort((a, b) => a[0] - b[0])) {
      maxRows = Math.max(maxRows, ids.length);
      ids.forEach((id, row) => {
        positions.set(id, { x: 14 + col * 142, y: 14 + row * 40, w: 118, h: 27 });
      });
    }
    extList.forEach((id, row) => {
      positions.set(id, { x: 14, y: 14 + row * 40, w: 118, h: 27 });
    });
    const maxCol = Math.max(0, ...Array.from(cols.keys())) + colOffset;
    return {
      byId, positions, externalIds, maxRows,
      width: Math.max(420, (maxCol + 1) * 142 + 24),
      height: Math.max(96, maxRows * 40 + 28),
    };
  }, [graph]);

  const { byId, positions, width, height } = layout;
  if (!graph.nodes.length) {
    return (
      <div className="vol-graph-empty faint" data-testid="vol-graph-empty">
        No recorded tensor operation nodes for this slot up to the paused cursor. Future operations stay uncomputed until you step.
      </div>
    );
  }
  return (
    <div className="vol-graph-wrap" data-testid="vol-graph" data-records={graph.counts.nodes} data-edges={graph.counts.edges}>
      <div className="vol-graph-scroll">
        <svg width={width} height={height} role="img" aria-label={`Exploded operation graph for slot filter ${graph.filters.slot ?? "all"}: ${graph.nodes.length} recorded operations, ${graph.edges.length} directed parent links`}>
          <defs>
            <marker id="vol-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M 0 0 L 8 4 L 0 8 z" fill="currentColor" />
            </marker>
            <marker id="vol-arrow-skip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M 0 0 L 8 4 L 0 8 z" fill="#d97706" />
            </marker>
          </defs>
          {graph.edges.map((e, i) => {
            const p = positions.get(e.parent);
            const c = positions.get(e.child);
            if (!p || !c) return null;
            const x1 = p.x + p.w;
            const y1 = p.y + p.h / 2;
            const x2 = c.x;
            const y2 = c.y + c.h / 2;
            const dx = Math.max(22, Math.abs(x2 - x1) * 0.45);
            const skip = e.kind === "input_parent" && y2 - y1 > 28;
            const external = !!e.external;
            const d = external || skip
              ? `M ${x1} ${y1} C ${x1 + dx * 0.7} ${y1}, ${x2 - dx * 0.7} ${y2}, ${x2} ${y2}`
              : `M ${x1} ${y1} L ${x2} ${y2}`;
            return (
              <path
                key={`${e.parent}->${e.child}:${i}`}
                d={d}
                fill="none"
                stroke={skip ? "#d97706" : external ? "#94a3b8" : "currentColor"}
                strokeWidth={skip ? 2 : 1.1}
                strokeDasharray={external ? "4 3" : undefined}
                className="vol-graph-edge"
                markerEnd={`url(#${skip ? "vol-arrow-skip" : "vol-arrow"})`}
                data-testid={`vol-graph-edge-${e.parent}-${e.child}`}
                data-parent-event={e.parent_event_index ?? ""}
                data-child-event={e.child_event_index}
                data-skip={skip ? "1" : "0"}
                data-external={external ? "1" : "0"}
              />
            );
          })}
          {Array.from(layout.externalIds.entries()).map(([id, info]) => {
            const p = positions.get(id);
            if (!p) return null;
            return (
              <g key={`ext-${id}`} className="vol-graph-node vol-graph-external" transform={`translate(${p.x}, ${p.y})`}>
                <rect width={p.w} height={p.h} rx={5} ry={5} />
                <text x={6} y={18}>{info.operation.slice(0, 14)} (external)</text>
              </g>
            );
          })}
          {graph.nodes.map((n) => {
            const p = positions.get(n.id);
            if (!p) return null;
            const active = selectedEvent != null && n.event_index === selectedEvent;
            return (
              <g
                key={n.id}
                className={`vol-graph-node vol-cat-${n.category}${active ? " active" : ""}`}
                transform={`translate(${p.x}, ${p.y})`}
                role="button"
                tabIndex={0}
                data-testid={`vol-graph-node-${n.event_index}`}
                data-operation={n.operation}
                data-event-index={n.event_index}
                onClick={() => onPickNode(n)}
                onKeyDown={(ev) => {
                  if (ev.key === "Enter" || ev.key === " ") {
                    ev.preventDefault();
                    onPickNode(n);
                  }
                }}
              >
                <title>{`#${n.event_index} ${n.operation} · slot ${n.slot} ${n.slot_id} · L${n.source_layer}${n.occurrence > 0 ? ` #${n.occurrence + 1}` : ""}\nparents: ${n.parent_refs.length ? n.parent_refs.map((r) => (byId.get(n.parents.find((p) => r) ?? "")?.operation ?? r.slice(-10))).join(", ") : "(input/root)"}`}</title>
                <rect width={p.w} height={p.h} rx={5} ry={5} />
                <text x={6} y={18}>{n.operation.length > 15 ? `${n.operation.slice(0, 14)}…` : n.operation} #{n.event_index}</text>
              </g>
            );
          })}
        </svg>
      </div>
      <div className="vol-graph-key faint">
        <span><span className="vol-dot vol-dot-residual" /> residual / skip merge</span>
        <span><span className="vol-dot vol-dot-attention" /> attention</span>
        <span><span className="vol-dot vol-dot-mlp" /> MLP</span>
        <span><span className="vol-dot vol-dot-control" /> norm / setup</span>
        <span><svg width="26" height="8"><line x1="0" y1="4" x2="22" y2="4" stroke="#d97706" strokeWidth="2" markerEnd="url(#vol-arrow-skip)" /></svg> skip / multi-parent link</span>
        <span className="vol-graph-note">Orange edges are directed parent → child input links (click any node to focus its operation/slot). Only recorded boundaries up to the cursor appear.</span>
      </div>
    </div>
  );
}

/** The server draws at most this many cells: tokens × execution slots × bins. */
const MOST_CELLS = 4096;
export const fitBins = (columns: number) => Math.max(1, Math.min(8, Math.floor(MOST_CELLS / Math.max(1, columns))));

// ------------------------------------------------------------------- workbench
export function ActivationVolumeWorkbench({
  mode = "control",
  compact = false,
  height = 380,
}: {
  mode?: "control" | "experiments" | "debug";
  compact?: boolean;
  height?: number;
}) {
  const debug = useLab((s) => s.debug);
  const state = useLab((s) => s.state);
  const setTab = useLab((s) => s.setTab);
  const theme = useLab((s) => s.theme);
  const { layers } = useModelShape();
  const snap = debug.snapshot;
  const cap = debug.capability;
  const ownershipLost = debug.ownershipLost;
  const ready = !!snap && !!cap && !ownershipLost && !snap.closed && (mode === "debug" || !ctl.noRunToRead(debug));
  const snapKey = snap ? `${snap.control_id}:${snap.revision}:${snap.cursor}:${snap.session_revision ?? ""}` : "";
  const base = useMemo(() => (snap && cap ? {
    control_id: snap.control_id,
    owner_capability: cap,
    expected_revision: snap.revision,
    cursor: snap.cursor,
  } : null), [snap?.control_id, snap?.revision, snap?.cursor, cap]);

  // Keep the debug control lease fresh when this workbench is shown outside Debug tab.
  useEffect(() => {
    if (!ready || ctl.debugWorkspaceMounted()) return;
    const t = window.setInterval(() => {
      const d = useLab.getState().debug;
      if (d.snapshot && d.capability && !d.ownershipLost && Object.keys(d.pending || {}).length === 0) {
        void ctl.refreshStatus({ quiet: true, reason: "Activation volume view open" });
      }
    }, 4500);
    return () => window.clearInterval(t);
  }, [ready]);

  const [operation, setOperation] = useState("resid_post");
  const [slotFilter, setSlotFilter] = useState("all");
  const [featureMode, setFeatureMode] = useState<VolumeFeatureMode>("binned");
  const [statistic, setStatistic] = useState<VolumeStatistic>("mean");
  const [feature, setFeature] = useState(0);
  const [featureDraft, setFeatureDraft] = useState("0");
  // Eight bins of a long text are more cells than the server gives at once. The first picture uses as many as fit.
  const [bins, setBins] = useState(() => fitBins((snap?.run?.prompt?.encoding?.tokens?.length ?? state?.tokens.length ?? 0) * (state?.knobs?.layer_order?.length ?? layers)));
  const [binsDraft, setBinsDraft] = useState(String(bins));
  const binsPicked = useRef(false);
  const [view, setView] = useState<VolumeView>("parent");
  const [displayMode, setDisplayMode] = useState<"height" | "color">("height");
  const [thresholdMin, setThresholdMin] = useState("");
  const [thresholdMax, setThresholdMax] = useState("");
  const [rangeMin, setRangeMin] = useState("");
  const [rangeMax, setRangeMax] = useState("");
  const [sliceZ, setSliceZ] = useState<number | null>(null);

  const [graphSlot, setGraphSlot] = useState("0");
  const [graph, setGraph] = useState<VolumeGraphResponse | null>(null);
  const [graphError, setGraphError] = useState<string | null>(null);
  const [graphLoading, setGraphLoading] = useState(false);
  const [selectedGraphEvent, setSelectedGraphEvent] = useState<number | null>(null);

  const [volume, setVolume] = useState<VolumeResponse | null>(null);
  const [volumeLoading, setVolumeLoading] = useState(false);
  const [volumeError, setVolumeError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [scalar, setScalar] = useState<VolumeScalarResponse | null>(null);
  const [scalarLoading, setScalarLoading] = useState(false);
  const [scalarError, setScalarError] = useState<string | null>(null);

  const [lockA, setLockA] = useState<{ spec: VolumeSpec; label: string } | null>(null);
  const [lockB, setLockB] = useState<{ spec: VolumeSpec; label: string } | null>(null);
  const [deltaMode, setDeltaMode] = useState(false);
  const [compare, setCompare] = useState<VolumeCompareResponse | null>(null);
  const [compareLoading, setCompareLoading] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);

  const [editValue, setEditValue] = useState("");
  const [editTiming, setEditTiming] = useState<"after" | "before">("after");
  const [editScope, setEditScope] = useState<"one_shot" | "persistent">("one_shot");
  const [boundKey, setBoundKey] = useState<string | null>(null);
  const [editLocalError, setEditLocalError] = useState<string | null>(null);
  const [editLocalNotice, setEditLocalNotice] = useState<string | null>(null);

  const editWs = debug.edit.workspace ?? (snap as any)?.edit ?? null;
  const editWsEdits = Array.isArray(editWs?.edits) ? editWs.edits.length : 0;
  const editActive = !!editWs?.active && editWsEdits > 0;
  const editWsKey = `${editWs?.updated_at ?? ""}:${editWsEdits}:${editWs?.active ?? ""}:${editWs?.child?.computed_through_event ?? ""}`;

  const currentSpec = useMemo(
    () => buildSpec({ operation, slotFilter, featureMode, feature, bins, statistic, view: editActive ? view : "parent" }),
    [operation, slotFilter, featureMode, feature, bins, statistic, view, editActive],
  );
  const specKey = JSON.stringify(currentSpec);

  // Reset edit-only view when no edit child exists.
  useEffect(() => {
    if (view !== "parent" && !editActive) setView("parent");
  }, [view, editActive]);

  // Fetch operation graph (no tensor replay: metadata only, respects paused cursor).
  useEffect(() => {
    if (!base) return;
    const ac = new AbortController();
    setGraphLoading(true);
    setGraphError(null);
    volumeApi.graph({ ...base, slot: graphSlot === "all" ? null : Number(graphSlot) }, { signal: ac.signal })
      .then((d) => setGraph(d))
      .catch((e) => {
        if (isAbort(e)) return;
        setGraphError(volumeErrText(e));
      })
      .finally(() => {
        if (!ac.signal.aborted) setGraphLoading(false);
      });
    return () => ac.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [snapKey, cap, graphSlot]);

  // Fetch activation volume bounded to paused cursor/revision.
  useEffect(() => {
    if (!base) return;
    if (view !== "parent" && !editActive) return;
    const ac = new AbortController();
    setVolumeLoading(true);
    setVolumeError(null);
    volumeApi.volume({ ...base, ...currentSpec }, { signal: ac.signal })
      .then((d) => {
        setVolume(d);
        if (!Number.isFinite(feature) || feature >= d.axes.feature.dim) {
          setFeature(0);
          setFeatureDraft("0");
        }
        if (sliceZ != null && sliceZ >= d.axes.feature.bin_count) setSliceZ(null);
      })
      .catch((e) => {
        if (isAbort(e)) return;
        const over = String(e?.message ?? "").match(/has (\d+) cells, above the (\d+)-cell/);
        const fewer = over ? Math.floor((bins * Number(over[2])) / Number(over[1])) : 0;
        if (over && !binsPicked.current && featureMode === "binned") {
          // The text grew, or the first count was too low: ask again for less, and for one layer when even one bin is too much.
          if (fewer >= 1) { setBins(fewer); setBinsDraft(String(fewer)); return; }
          if (slotFilter === "all") { setSlotFilter("0"); return; }
        }
        setVolumeError(volumeErrText(e));
      })
      .finally(() => {
        if (!ac.signal.aborted) setVolumeLoading(false);
      });
    return () => ac.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [snapKey, cap, specKey, editWsKey]);

  // Compare locked A vs B (or current) in Python.
  const effectiveBSpec = lockB?.spec ?? currentSpec;
  const compareKey = JSON.stringify({ a: lockA?.spec ?? null, b: effectiveBSpec, base: snapKey });
  useEffect(() => {
    if (!base || !deltaMode) {
      setCompare(null);
      setCompareError(null);
      return;
    }
    if (!lockA) {
      setCompareError("Lock A first to compare against B or the current volume.");
      setCompare(null);
      return;
    }
    const ac = new AbortController();
    setCompareLoading(true);
    setCompareError(null);
    volumeApi.compare({ ...base, a: lockA.spec, b: effectiveBSpec }, { signal: ac.signal })
      .then((d) => setCompare(d))
      .catch((e) => {
        if (isAbort(e)) return;
        setCompareError(volumeErrText(e));
      })
      .finally(() => {
        if (!ac.signal.aborted) setCompareLoading(false);
      });
    return () => ac.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [deltaMode, compareKey, cap]);

  const compareView = deltaMode && !!compare && compare.revision === (snap?.revision ?? -1) && compare.cursor === (snap?.cursor ?? "");
  const displayVolume: (VolumeResponse | VolumeCompareResponse) | null = compareView ? compare! : volume;
  const displayCells: VolumeCell[] = useMemo(() => displayVolume?.cells ?? [], [displayVolume]);
  const selectedCell = useMemo(
    () => (selectedId ? displayCells.find((c) => c.id === selectedId) ?? null : null),
    [displayCells, selectedId],
  );

  // Drop selection when the item no longer exists in the new data scope.
  useEffect(() => {
    if (selectedId && displayCells.length && !displayCells.some((c) => c.id === selectedId)) {
      setSelectedId(null);
      setScalar(null);
    }
  }, [selectedId, displayCells]);

  // When a cell is picked, drill to the exact scalar / row / reduction / matrix.
  const scalarView: VolumeView = compareView
    ? (effectiveBSpec.view ?? "parent")
    : (editActive ? view : "parent");
  const scalarCellKey = selectedCell
    ? `${selectedCell.id}:${selectedCell.event_index ?? ""}:${selectedCell.feature_mode}:${selectedCell.bin_index}:${selectedCell.computed}:${scalarView}:${snapKey}:${(effectiveBSpec.bins ?? bins)}`
    : "";
  useEffect(() => {
    if (!base || !selectedCell || !selectedCell.computed || selectedCell.event_index == null) {
      setScalar(null);
      setScalarError(null);
      setScalarLoading(false);
      return;
    }
    const ac = new AbortController();
    setScalarLoading(true);
    setScalarError(null);
    const binsReq = displayVolume?.axes?.feature?.bins_requested ?? bins;
    volumeApi.scalar({
      ...base,
      operation: selectedCell.operation,
      event_index: selectedCell.event_index,
      token_uid: selectedCell.token_uid,
      feature_mode: selectedCell.feature_mode,
      feature: selectedCell.feature_mode === "exact" ? selectedCell.feature_index : selectedCell.bin_lo,
      bins: binsReq,
      bin_index: selectedCell.bin_index,
      statistic: (selectedCell.statistic ?? statistic) as VolumeStatistic,
      view: scalarView,
      coord: selectedCell.feature_mode === "exact" ? selectedCell.coord ?? undefined : undefined,
    }, { signal: ac.signal })
      .then((d) => {
        setScalar(d);
        const initExact = d.child_view?.exact ?? d.parent_view?.exact ?? d.raw.exact;
        const initValue = d.child_view?.value ?? d.parent_view?.value ?? d.raw.value;
        setEditValue(initExact != null && initExact !== "nan" && !initExact.includes("inf") ? initExact : String(initValue ?? "0"));
      })
      .catch((e) => {
        if (isAbort(e)) return;
        setScalarError(volumeErrText(e));
      })
      .finally(() => {
        if (!ac.signal.aborted) setScalarLoading(false);
      });
    return () => ac.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [base, scalarCellKey]);

  const onSelectCell = useCallback((id: string, _additive?: boolean) => {
    setSelectedId(id);
    setEditLocalError(null);
    setEditLocalNotice(null);
  }, []);
  const onClearSelection = useCallback(() => {
    setSelectedId(null);
    setScalar(null);
  }, []);

  const threshold = useMemo(() => ({ min: parseOpt(thresholdMin), max: parseOpt(thresholdMax) }), [thresholdMin, thresholdMax]);
  const range = useMemo(() => ({ min: parseOpt(rangeMin), max: parseOpt(rangeMax) }), [rangeMin, rangeMax]);
  const rangeActive = range.min != null || range.max != null;

  const counts = useMemo(() => {
    let computed = 0, missing = 0, visible = 0, inThreshold = 0, inRange = 0;
    for (const c of displayCells) {
      if (!c.computed) { missing++; continue; }
      computed++;
      const v = c.value;
      const passT = (threshold.min == null || (v != null && v >= threshold.min)) && (threshold.max == null || (v != null && v <= threshold.max));
      if (passT) { inThreshold++; visible++; }
      if ((range.min == null || (v != null && v >= range.min)) && (range.max == null || (v != null && v <= range.max))) inRange++;
    }
    return { computed, missing, visible, inThreshold, inRange };
  }, [displayCells, threshold.min, threshold.max, range.min, range.max]);

  const graphSlots = useMemo(() => {
    if (graph?.slots?.length) return graph.slots;
    const plan = graph?.scope?.graph_plan ?? volume?.scope?.graph_plan ?? [];
    return plan.map((p, i) => ({ slot: p.slot, slot_id: p.slot_id, source: p.source, occurrence: p.occurrence ?? 0, slot_index: i, events: 0, operations: [] }));
  }, [graph, volume]);

  const operationOptions = useMemo(() => {
    const set = new Set<string>(COMMON_OPS);
    if (operation) set.add(operation);
    for (const n of graph?.nodes ?? []) set.add(n.operation);
    for (const s of graph?.slots ?? []) for (const op of s.operations ?? []) set.add(op);
    for (const e of volume?.events_used ?? []) set.add(e.operation);
    return Array.from(set).sort((a, b) => {
      const ia = COMMON_OPS.indexOf(a), ib = COMMON_OPS.indexOf(b);
      if (ia >= 0 && ib >= 0) return ia - ib;
      if (ia >= 0) return -1;
      if (ib >= 0) return 1;
      return a.localeCompare(b);
    });
  }, [operation, graph, volume]);

  const planSlots = useMemo(() => {
    const plan = graph?.scope?.graph_plan ?? volume?.scope?.graph_plan ?? [];
    if (plan.length) return plan.map((p, i) => ({ slot: p.slot ?? i, slot_id: p.slot_id, source: p.source, occurrence: p.occurrence ?? 0 }));
    return (volume?.axes?.slot ?? []).map((s) => ({ slot: s.slot, slot_id: s.slot_id, source: s.source_layer, occurrence: s.occurrence }));
  }, [graph, volume]);

  // Graph node click focuses that operation and slot.
  const pickGraphNode = useCallback((n: VolumeGraphNode) => {
    setSelectedGraphEvent(n.event_index);
    setOperation(n.operation);
    if (n.slot >= 0 && planSlots.some((s) => s.slot === n.slot)) setSlotFilter(String(n.slot));
    else setSlotFilter("all");
    setSliceZ(null);
  }, [planSlots]);

  // ----------------------------------------------------- branch editor binding
  const bindAndPreview = useCallback(async (): Promise<VolumeScalarResponse | null> => {
    const cur = useLab.getState();
    const d = cur.debug;
    if (!d.snapshot || !d.capability || d.ownershipLost) {
      setEditLocalError("No owned live control. Start or resume a Debug control first.");
      return null;
    }
    const sc = scalar;
    if (!sc) {
      setEditLocalError("Pick a computed cell and wait for its scalar drilldown first.");
      return null;
    }
    if (!Number.isFinite(Number(editValue))) {
      setEditLocalError("Value must be a finite number.");
      return null;
    }
    setEditLocalError(null);
    setEditLocalNotice(null);
    try {
      await ctl.inspectTensorEvent(sc.event.event_index);
      const afterInspect = useLab.getState().debug;
      const desc = afterInspect.slice.descriptor?.descriptor;
      if (!desc || desc.kind !== "tensor" || !desc.available) {
        setEditLocalError("Tensor descriptor unavailable for this boundary.");
        return null;
      }
      const coord = sc.raw.coord.slice();
      const editBase = sc.child_view ?? sc.parent_view ?? sc.raw;
      const cell: SliceCell = {
        flat_index: decodeFlat(coord, sc.shape),
        coord,
        value: editBase.value ?? editBase.exact ?? 0,
        exact: editBase.exact ?? "",
        masked: !!sc.raw.masked,
        nonfinite: !!sc.raw.nonfinite,
      };
      ctl.selectSliceCell(cell);
      ctl.updateEditDraft({ action: "scalar", value: editValue.trim(), timing: editTiming, scope: editScope });
      const pv = await ctl.fetchEditPreview();
      setBoundKey(`${sc.event.event_index}:${coord.join(",")}:${editValue.trim()}:${editTiming}:${editScope}`);
      if (!pv) {
        const pe = useLab.getState().debug.edit.previewError;
        if (pe) setEditLocalError(pe);
      }
      return sc;
    } catch (e: any) {
      setEditLocalError(String(e?.message || e));
      return null;
    }
  }, [scalar, editValue, editTiming, editScope]);

  const applyEdit = useCallback(async () => {
    const sc = scalar;
    if (!sc) {
      setEditLocalError("Pick a computed cell first.");
      return;
    }
    const d = useLab.getState().debug;
    const wantKey = `${sc.event.event_index}:${sc.raw.coord.join(",")}:${editValue.trim()}:${editTiming}:${editScope}`;
    if (boundKey !== wantKey || !d.slice.selectedCell || !d.edit.preview) {
      const bound = await bindAndPreview();
      if (!bound) return;
    }
    setEditLocalError(null);
    const res = await ctl.applyCounterfactualEdit(true);
    if (!res) {
      const de = useLab.getState().debug.edit;
      setEditLocalError(de.error || de.previewError || "Counterfactual apply failed.");
      return;
    }
    setEditLocalNotice("Applied scalar edit on isolated child; parent untouched. Volume view switched to delta.");
    setDeltaMode(false);
    setView("delta");
  }, [scalar, editValue, editTiming, editScope, boundKey, bindAndPreview]);

  const runEditCommand = useCallback(async (cmd: "undo" | "redo" | "reset" | "step" | "run") => {
    setEditLocalError(null);
    let res: any = null;
    if (cmd === "undo") res = await ctl.undoCounterfactualEdit();
    else if (cmd === "redo") res = await ctl.redoCounterfactualEdit();
    else if (cmd === "reset") {
      res = await ctl.resetCounterfactualEdits();
      setView("parent");
    } else if (cmd === "step") res = await ctl.stepCounterfactualChild();
    else res = await ctl.runCounterfactualChild(512);
    if (!res) {
      const de = useLab.getState().debug.edit;
      setEditLocalError(de.error || "Edit command failed.");
    } else {
      setEditLocalNotice(`Child edit command ${cmd} acknowledged at rev ${res.revision}.`);
      const ws = useLab.getState().debug.edit.workspace;
      if (!ws?.active || !(ws.edits?.length)) setView("parent");
      else if (view === "parent") setView("delta");
    }
  }, [view]);

  const openInTensorInspector = useCallback(async () => {
    if (!scalar) return;
    try {
      ctl.selectEvent(scalar.event.event_index);
      await ctl.inspectTensorEvent(scalar.event.event_index);
      setTab("debug");
    } catch (e: any) {
      setEditLocalError(String(e?.message || e));
    }
  }, [scalar, setTab]);

  const lockCurrent = (slot: "A" | "B") => {
    const baseVol = volume;
    if (!baseVol) return;
    const spec = { ...currentSpec };
    const label = specLabel(spec, baseVol.revision);
    if (slot === "A") setLockA({ spec, label });
    else setLockB({ spec, label });
    setDeltaMode(false);
  };

  const preview = debug.edit.preview;
  const previewCmp = preview?.target_preview?.comparison;
  const previewCells = preview?.target_preview?.cells ?? [];
  const workspaceCmp = editWs?.comparison ?? null;
  const changedEvents = (workspaceCmp?.events ?? []).filter((e: any) => e.changed);
  const selectedCmpCell = useMemo(() => {
    if (!selectedCell || !scalar) return null;
    const coord = scalar.raw.coord;
    for (const ev of workspaceCmp?.events ?? []) {
      if (!ev?.cells) continue;
      if (ev.event_index !== scalar.event.event_index && ev.changed) continue;
      const hit = ev.cells.find((c: any) => Array.isArray(c.coord) && c.coord.length === coord.length && c.coord.every((v: number, i: number) => v === coord[i]));
      if (hit) return { event: ev, cell: hit };
    }
    return null;
  }, [workspaceCmp, scalar, selectedCell]);

  if (!ready) {
    return (
      <Card
        title="Activation volume · 3D tensor slices"
        info="activation"
      >
        <p className="small">
          The activation volume lays out <b>tokens × execution slots × selected feature or statistic</b>, explodes a block
          into recorded Python operation nodes with directed parent links, and drills any cell to its exact scalar,
          row, reduction terms and matrix. It needs a paused Debug run, so that every cell is bound to a revision,
          paused cursor and authoritative graph plan.
        </p>
        <NeedsPausedRun id="volume" openId="vol-open-debug" />
      </Card>
    );
  }

  const pausedState = snap?.state === "paused" || snap?.state === "ready" || snap?.state === "complete";
  const feed = displayVolume?.axes?.feature;
  const binsTotal = Math.max(1, feed?.bin_count ?? 1);
  const dim = feed?.dim ?? 0;
  const deltaActive = compareView;

  return (
    <section className={`card vol-workbench${compact ? " compact" : ""}`} aria-label="Activation volume workbench" data-testid="vol-workbench" data-volume-rev={volume?.revision ?? ""} data-volume-cursor={volume?.cursor ?? ""} data-volume-state={volume?.state ?? ""}>
      <div className="card-head vol-head">
        <h3>
          Activation volume
          <span className="pill accent">rev {volume?.revision ?? snap?.revision ?? "?"}</span>
          <span className="pill mono">{volume?.cursor ?? snap?.cursor ?? "—"}</span>
          {volume?.paused ? <span className="pill warn">paused cursor</span> : null}
          {deltaActive ? <span className="pill warn">delta B − A</span> : view !== "parent" ? <span className="pill warn">edit {view}</span> : null}
        </h3>
        <div className="row vol-head-actions">
          <button type="button" className="btn sm ghost" onClick={() => void openInTensorInspector()} disabled={!scalar} data-testid="vol-open-tensor">
            Open in tensor inspector (07)
          </button>
          <button type="button" className="btn sm primary" onClick={() => void bindAndPreview()} disabled={!selectedCell?.computed || !!debug.edit.busy} data-testid="vol-bind-preview">
            Preview picked scalar edit
          </button>
        </div>
      </div>
      <div className="row vol-banner">
        <span className="pill" title="Authoritative Session.viewport_scope() graph plan and bound revision">{planSlots.length} execution slots · model v{volume?.scope?.model_version ?? "?"}{volume?.scope?.graph_active ? " · graph active" : ""}</span>
        <span className="pill">recorded through event #{volume?.recorded_through_event ?? "—"} of {volume?.event_total ?? "—"}</span>
        <span className="pill">{volume?.stats?.computed_cells ?? 0} computed · {volume?.stats?.missing_cells ?? 0} uncomputed</span>
        <span className={`pill ${pausedState ? "ok" : "warn"}`}>{snap?.state ?? "?"}</span>
        <span className="faint small">
          Every value below is Python replay-derived from the recorded boundaries up to this cursor. Uncomputed/future regions are explicit missing cells (transparent wireframe), never fabricated zeros. Clicks never advance the control.
        </span>
      </div>

      {volumeError && <div className="dbg-alert dbg-alert-error" role="alert"><strong>Volume request</strong><span>{volumeError}</span></div>}
      {compareError && <div className="dbg-alert dbg-alert-error" role="alert"><strong>Locked A/B compare</strong><span>{compareError}</span></div>}

      <div className="vol-controls">
        <div className="vol-control-group">
          <span className="vol-group-title">Tensor & axes</span>
          <label className="vol-field"><span className="faint">Operation</span>
            <select className="input dbg-select" value={operation} onChange={(e) => { setOperation(e.target.value); setFeature(0); setFeatureDraft("0"); setSliceZ(null); }} data-testid="vol-operation">
              {operationOptions.map((op) => <option key={op} value={op}>{op}</option>)}
            </select>
          </label>
          <label className="vol-field"><span className="faint">Slot (tokens × slot)</span>
            <select className="input dbg-select" value={slotFilter} onChange={(e) => { setSlotFilter(e.target.value); setSliceZ(null); }} data-testid="vol-slot-filter">
              <option value="all">all execution slots</option>
              {planSlots.map((s) => <option key={`${s.slot}-${s.slot_id}`} value={s.slot}>slot {s.slot} · {s.slot_id} → L{s.source}{s.occurrence > 0 ? ` #${s.occurrence + 1}` : ""}</option>)}
            </select>
          </label>
          <label className="vol-field"><span className="faint">Feature / statistic</span>
            <select className="input dbg-select" value={featureMode} onChange={(e) => { setFeatureMode(e.target.value as VolumeFeatureMode); setSliceZ(null); }} data-testid="vol-feature-mode">
              <option value="binned">feature bins [lo, hi)</option>
              <option value="exact">exact feature index</option>
              <option value="statistic">statistic over all features</option>
            </select>
          </label>
          {featureMode !== "exact" && (
            <label className="vol-field"><span className="faint">Statistic</span>
              <select className="input dbg-select" value={statistic} onChange={(e) => setStatistic(e.target.value as VolumeStatistic)} data-testid="vol-statistic">
                {STAT_OPTS.map((o) => <option key={o.v} value={o.v}>{o.l}</option>)}
              </select>
            </label>
          )}
          {featureMode === "exact" && (
            <label className="vol-field"><span className="faint">Feature index (0–{Math.max(0, dim - 1) || "?"})</span>
              <span className="row vol-inline">
                <input className="input mono vol-num" type="number" min={0} max={Math.max(0, dim - 1)} value={featureDraft} onChange={(e) => setFeatureDraft(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") { const n = Math.max(0, Math.trunc(Number(featureDraft) || 0)); setFeature(n); setFeatureDraft(String(n)); } }} onBlur={() => { const n = Math.max(0, Math.trunc(Number(featureDraft) || 0)); if (Number.isFinite(n) && n !== feature) setFeature(n); }} data-testid="vol-feature-input" />
                <button type="button" className="btn sm" onClick={() => { const n = Math.max(0, Math.trunc(Number(featureDraft) || 0)); setFeature(n); setFeatureDraft(String(n)); }} data-testid="vol-feature-apply">Set</button>
              </span>
            </label>
          )}
          {featureMode === "binned" && (
            <label className="vol-field"><span className="faint">Feature bins (1–32)</span>
              <span className="row vol-inline">
                <input className="input mono vol-num" type="number" min={1} max={32} value={binsDraft} onChange={(e) => { binsPicked.current = true; setBinsDraft(e.target.value); }} onBlur={() => { const n = Math.max(1, Math.min(32, Math.trunc(Number(binsDraft) || 8))); setBinsDraft(String(n)); if (n !== bins) setBins(n); }} onKeyDown={(e) => { if (e.key === "Enter") { const n = Math.max(1, Math.min(32, Math.trunc(Number(binsDraft) || 8))); setBinsDraft(String(n)); setBins(n); } }} data-testid="vol-bins-input" />
                <button type="button" className="btn sm" onClick={() => { const n = Math.max(1, Math.min(32, Math.trunc(Number(binsDraft) || 8))); setBinsDraft(String(n)); setBins(n); }} data-testid="vol-bins-apply">Set</button>
              </span>
            </label>
          )}
          <label className="vol-field"><span className="faint">Branch edit view</span>
            <select className="input dbg-select" value={view} onChange={(e) => setView(e.target.value as VolumeView)} data-testid="vol-view">
              <option value="parent">parent (authoritative recorded)</option>
              <option value="child" disabled={!editActive}>isolated child after edit</option>
              <option value="delta" disabled={!editActive}>edit delta (child − parent)</option>
            </select>
          </label>
        </div>

        <div className="vol-control-group">
          <span className="vol-group-title">Signed display, threshold, range, slice</span>
          <span className="row vol-inline">
            <span className="faint">signed display</span>
            <button type="button" className={`btn sm${displayMode === "height" ? " primary" : ""}`} onClick={() => setDisplayMode("height")} aria-pressed={displayMode === "height"} data-testid="vol-display-height">signed height</button>
            <button type="button" className={`btn sm${displayMode === "color" ? " primary" : ""}`} onClick={() => setDisplayMode("color")} aria-pressed={displayMode === "color"} data-testid="vol-display-color">signed color</button>
          </span>
          <label className="vol-field"><span className="faint">Threshold min / max (hide outside)</span>
            <span className="row vol-inline">
              <input className="input mono vol-num" placeholder="min" value={thresholdMin} onChange={(e) => setThresholdMin(e.target.value)} data-testid="vol-threshold-min" />
              <input className="input mono vol-num" placeholder="max" value={thresholdMax} onChange={(e) => setThresholdMax(e.target.value)} data-testid="vol-threshold-max" />
            </span>
          </label>
          <label className="vol-field"><span className="faint">Range selection [lo, hi] (highlight)</span>
            <span className="row vol-inline">
              <input className="input mono vol-num" placeholder="lo" value={rangeMin} onChange={(e) => setRangeMin(e.target.value)} data-testid="vol-range-min" />
              <input className="input mono vol-num" placeholder="hi" value={rangeMax} onChange={(e) => setRangeMax(e.target.value)} data-testid="vol-range-max" />
              <button type="button" className="btn sm ghost" onClick={() => { setThresholdMin(""); setThresholdMax(""); setRangeMin(""); setRangeMax(""); }} data-testid="vol-clear-filters">Clear</button>
            </span>
          </label>
          {featureMode === "binned" && (
            <label className="vol-field"><span className="faint">Slice drag · feature bin {sliceZ ?? "all"}</span>
              <span className="row vol-inline">
                <input
                  className="vol-slider"
                  type="range"
                  min={0}
                  max={Math.max(0, binsTotal - 1)}
                  step={1}
                  value={sliceZ ?? 0}
                  onChange={(e) => setSliceZ(Number(e.target.value))}
                  data-testid="vol-slice-drag"
                  aria-label="Drag active feature bin slice"
                />
                <button type="button" className="btn sm ghost" onClick={() => setSliceZ(null)} data-testid="vol-slice-all">all slices</button>
              </span>
            </label>
          )}
          {featureMode === "exact" && (
            <label className="vol-field"><span className="faint">Slice drag · exact feature index {feature}</span>
              <span className="row vol-inline">
                <input
                  className="vol-slider"
                  type="range"
                  min={0}
                  max={Math.max(0, dim - 1)}
                  step={1}
                  value={Math.min(feature, Math.max(0, dim - 1))}
                  onChange={(e) => setFeatureDraft(e.target.value)}
                  onPointerUp={(e) => { const n = Math.trunc(Number((e.target as HTMLInputElement).value) || 0); setFeature(n); setFeatureDraft(String(n)); }}
                  onKeyUp={(e) => { if (["ArrowLeft", "ArrowRight", "Home", "End", "PageUp", "PageDown"].includes(e.key)) { const n = Math.trunc(Number((e.currentTarget as HTMLInputElement).value) || 0); setFeature(n); setFeatureDraft(String(n)); } }}
                  data-testid="vol-feature-slider"
                  aria-label="Drag exact feature slice"
                />
              </span>
            </label>
          )}
          <span className="faint small" data-testid="vol-counts">
            computed {counts.computed} · threshold-visible {counts.inThreshold} · range-selected {counts.inRange} · uncomputed {counts.missing}
            {feed ? ` · feature axis ${feed.axis}[${feed.dim}] · bins ${feed.bins.map((b) => `[${b.lo},${b.hi})`).join(" ")}` : ""}
          </span>
        </div>

        <div className="vol-control-group">
          <span className="vol-group-title">Locked A/B and delta</span>
          <div className="row vol-inline">
            <button type="button" className="btn sm" onClick={() => lockCurrent("A")} disabled={!volume} data-testid="vol-lock-a">Lock A</button>
            <button type="button" className="btn sm" onClick={() => lockCurrent("B")} disabled={!volume} data-testid="vol-lock-b">Lock B</button>
            <button type="button" className={`btn sm${deltaMode ? " primary" : ""}`} onClick={() => setDeltaMode((v) => !v)} disabled={!lockA} aria-pressed={deltaMode} data-testid="vol-delta-toggle">Delta (B − A)</button>
            <button type="button" className="btn sm ghost" onClick={() => { setLockA(null); setLockB(null); setDeltaMode(false); }} data-testid="vol-lock-clear">Clear locks</button>
          </div>
          <div className="small vol-lock-list">
            <div><span className="pill accent">A</span> {lockA ? <span className="mono">{lockA.label}</span> : <span className="faint">not locked</span>}</div>
            <div><span className="pill">B</span> {lockB ? <span className="mono">{lockB.label}</span> : <span className="faint">not locked · delta uses current live volume</span>}</div>
          </div>
          {compareLoading && <span className="faint small">Computing B − A in Python…</span>}
          {compareView && compare && (
            <span className="small" data-testid="vol-compare-summary">
              A vs B delta: {compare.stats.changed_cells ?? 0} changed of {compare.stats.computed_cells ?? 0} computed · max |Δ| {fmt(compare.domains.absmax, 6)}
            </span>
          )}
          {deltaMode && !lockA && <span className="small warn">Lock A first; B defaults to the current volume unless locked.</span>}
          {deltaMode && lockA && !lockB && <span className="faint small">B follows current controls. Toggle Delta off to change settings freely.</span>}
        </div>
      </div>

      <div className="vol-view-grid">
        <div className="vol-view-main">
          {volumeLoading && <div className="faint small vol-loading" data-testid="vol-loading">Recomputing activation volume on isolated replay…</div>}
          {displayVolume && displayCells.length > 0 ? (
            <ActivationVolume3D
              cells={displayCells}
              axes={displayVolume.axes as any}
              domains={displayVolume.domains as any}
              scope={(displayVolume.scope as any) ?? null}
              currentRevision={Number((displayVolume as any).session_revision ?? snap?.session_revision ?? state?.revision ?? 0)}
              theme={theme}
              selectedId={selectedId}
              onSelectCell={onSelectCell}
              onClearSelection={onClearSelection}
              displayMode={displayMode}
              threshold={threshold}
              range={range}
              sliceZ={featureMode === "binned" ? sliceZ : null}
              labels={[
                displayVolume.labels?.values,
                displayVolume.labels?.aggregation,
                displayVolume.labels?.missing,
                deltaActive ? "delta cells = B − A in float64 from two Python volume computations" : "",
              ].filter(Boolean) as string[]}
              height={height}
              delta={deltaActive}
            />
          ) : (
            <div className="vol-empty faint" data-testid="vol-empty">
              {volumeLoading ? "Loading volume…" : volumeError ? "Volume unavailable." : "No recorded tensor boundaries yet at this cursor. Step or Run the control to compute operations; nothing advances automatically."}
            </div>
          )}
          <div className="vol-picked-bar" data-testid="vol-picked" data-picked-id={selectedId ?? ""} data-picked-token={selectedCell?.token_uid ?? ""} data-picked-slot={selectedCell?.slot_id ?? ""} data-picked-bin={selectedCell ? `${selectedCell.bin_lo},${selectedCell.bin_hi}` : ""} data-picked-value={selectedCell?.exact ?? ""}>
            {selectedCell ? (
              <>
                <span className="pill accent">picked cell</span>
                <span>token #{selectedCell.token_index} <b>{selectedCell.token_text ?? `uid ${selectedCell.token_uid}`}</b> (uid {selectedCell.token_uid})</span>
                <span>· slot {selectedCell.slot} <span className="mono">{selectedCell.slot_id}</span> → L{selectedCell.source_layer}{selectedCell.occurrence > 0 ? ` #${selectedCell.occurrence + 1}` : ""}</span>
                <span>· {selectedCell.feature_mode === "exact" ? `feature ${selectedCell.feature_index}` : selectedCell.feature_mode === "binned" ? `bin ${selectedCell.bin_index} [${selectedCell.bin_lo}, ${selectedCell.bin_hi})` : `stat ${selectedCell.statistic} [${selectedCell.bin_lo}, ${selectedCell.bin_hi})`}</span>
                <span>· {selectedCell.computed ? <><b>{statusText(selectedCell)}</b> = <span className="mono">{selectedCell.computed ? fmtExact(selectedCell.value, selectedCell.exact) : "—"}</span></> : <span className="pill warn">uncomputed · {selectedCell.missing_reason}</span>}</span>
              </>
            ) : (
              <span className="faint">Pick a cell in the 3D volume, or use the linked table below (keyboard/table equivalent). Selection keeps the same camera and stable cell id across revisions when that slot/token/bin still exists.</span>
            )}
          </div>
        </div>
      </div>

      <div className="vol-lower-grid">
        <section className="vol-panel" aria-label="Scalar drilldown" data-testid="vol-scalar-panel">
          <div className="vol-panel-head">
            <h4>Scalar drilldown</h4>
            {scalarLoading && <span className="faint small">Loading exact scalar…</span>}
            {scalar && (
              <span className="pill mono">event #{scalar.event.event_index} · {scalar.event.operation} · slot {scalar.event.slot}</span>
            )}
          </div>
          {!selectedCell && <p className="faint small">Pick a computed cell to drill from the volume matrix → row → reduction terms → raw scalar.</p>}
          {selectedCell && !selectedCell.computed && (
            <p className="small" data-testid="vol-missing-note">
              <span className="pill warn">uncomputed region</span> {selectedCell.missing_reason === "uncomputed_future_slot_or_operation" ? "This operation/slot has not executed yet at the paused cursor. Step or Run the control to record it; no value is inferred." : selectedCell.missing_reason === "token_not_in_recorded_pass" ? "This token was not part of the recorded pass at this boundary (future token or not yet processed)." : `No computed value is available (${selectedCell.missing_reason}).`}
            </p>
          )}
          {scalarError && <div className="dbg-alert dbg-alert-error" role="alert"><strong>Scalar</strong><span>{scalarError}</span></div>}
          {scalar && (
            <div className="vol-scalar-body" data-testid="vol-scalar" data-event-index={scalar.event.event_index} data-coord={scalar.raw.coord.join(",")} data-exact={scalar.raw.exact ?? ""}>
              <div className="vol-kv-grid">
                <div><span className="faint">raw scalar coordinate</span><div className="mono">{scalar.axes.map((a, i) => `${a}=${scalar.raw.coord[i]}`).join(", ")}</div></div>
                <div><span className="faint">exact raw scalar</span><div className="mono vol-big" data-testid="vol-raw-value">{fmtExact(scalar.raw.value, scalar.raw.exact)}</div></div>
                <div><span className="faint">dtype · shape · units</span><div className="mono">{scalar.dtype} [{scalar.shape.join(" × ")}] · {scalar.axes.join(", ")}</div></div>
                <div><span className="faint">feature range / formula</span><div className="small">{scalar.feature.mode === "exact" ? `exact feature ${scalar.feature.raw_feature} · [${scalar.feature.range[0]}, ${scalar.feature.range[1]})` : `${scalar.feature.mode} ${scalar.statistic} over features [${scalar.feature.range[0]}, ${scalar.feature.range[1]})`} · {fmt(scalar.aggregate?.value, 8)}</div><div className="faint small mono">{scalar.reduction.formula}</div></div>
              </div>
              {(scalar.edit_compare && (scalar.parent_view || scalar.child_view)) && (
                <div className="vol-delta-line small" data-testid="vol-scalar-compare">
                  <span className="pill">parent</span> <span className="mono">{fmtExact(scalar.parent_view?.value, scalar.parent_view?.exact)}</span>
                  <span className="pill">child</span> <span className="mono">{fmtExact(scalar.child_view?.value, scalar.child_view?.exact)}</span>
                  <span className="pill acceler">Δ child − parent</span> <b className="mono" data-testid="vol-scalar-delta">{fmtExact(scalar.delta, scalar.delta_exact)}</b>
                  {scalar.changed != null && <span className={`pill ${scalar.changed ? "warn" : "ghost"}`}>{scalar.changed ? "changed" : "unchanged"}</span>}
                </div>
              )}
              <div className="vol-drill-grid">
                <div>
                  <div className="vol-subhead">Axes explained</div>
                  <ul className="vol-axes-list small">
                    {scalar.axes_explained.map((a) => (
                      <li key={`${a.axis}-${a.axis_index}`}><b>{a.axis}</b> [{a.dim}] @ {a.coord} · <span className="faint">{a.role}</span> — {a.note}</li>
                    ))}
                  </ul>
                  <div className="vol-subhead">Parent links (governing inputs)</div>
                  <ul className="vol-axes-list small">
                    {scalar.governing_input.parents.length === 0 && <li className="faint">input / root boundary (no upstream parent)</li>}
                    {scalar.governing_input.parents.map((p) => (
                      <li key={p.address}>
                        <span className="mono">{p.recorded ? `#${p.event_index} ${p.operation}` : "not recorded"}</span>
                        {p.slot != null && <span className="faint"> · slot {p.slot}</span>}
                        <span className="faint mono small"> · {p.address.slice(0, 42)}…</span>
                      </li>
                    ))}
                  </ul>
                  <p className="faint small">{scalar.labels.reduction}</p>
                </div>
                <div>
                  <div className="vol-subhead">Reduction terms ({scalar.reduction.terms_returned}/{scalar.reduction.terms_total}) · {scalar.reduction.derived ? `derived ${scalar.statistic}` : "exact (no aggregation)"}</div>
                  <div className="vol-term-list" data-testid="vol-reduction-terms">
                    {scalar.reduction.terms.map((t) => (
                      <span key={t.feature} className={`vol-term${t.selected ? " sel" : ""}${t.nonfinite ? " bad" : ""}`} title={`feature ${t.feature}: ${fmtExact(t.value, t.exact)}`}>
                        f{t.feature} <span className="mono">{fmtExact(t.value, t.exact)}</span>
                      </span>
                    ))}
                  </div>
                  <div className="small vol-agg-line">
                    finite {scalar.reduction.finite_count} · excluded nonfinite {scalar.reduction.excluded_count} · sum {fmt(scalar.reduction.sum, 6)} · Σx² {fmt(scalar.reduction.sum_squares, 6)} · mean {fmt(scalar.reduction.mean, 6)} · rms {fmt(scalar.reduction.rms, 6)} · l2 {fmt(scalar.reduction.l2, 6)} · absmax {fmt(scalar.reduction.absmax, 6)} · min {fmt(scalar.reduction.min, 6)} · max {fmt(scalar.reduction.max, 6)}
                  </div>
                  <div className="vol-subhead">Row slice along {scalar.row.axis} ({scalar.row.returned}/{scalar.row.total} entries)</div>
                  <div className="vol-term-list">
                    {scalar.row.cells.map((t) => (
                      <span key={t.feature} className={`vol-term${t.selected ? " sel" : ""}${t.nonfinite ? " bad" : ""}`}>f{t.feature} <span className="mono">{fmt(t.value, 5)}</span></span>
                    ))}
                  </div>
                </div>
              </div>
              <div className="vol-subhead">Matrix window · {scalar.matrix.row_axis} [{scalar.matrix.row_start}–{scalar.matrix.row_end}) × {scalar.matrix.col_axis} [{scalar.matrix.col_start}–{scalar.matrix.col_end}){scalar.matrix.truncated ? " · bounded window" : ""}</div>
              <div className="vol-matrix-wrap">
                <table className="vol-matrix" data-testid="vol-matrix">
                  <thead>
                    <tr>
                      <th>{scalar.matrix.row_axis}\{scalar.matrix.col_axis}</th>
                      {Array.from({ length: Math.max(0, scalar.matrix.col_end - scalar.matrix.col_start) }, (_, i) => <th key={i}>{scalar.matrix.col_start + i}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {Array.from({ length: Math.max(0, scalar.matrix.row_end - scalar.matrix.row_start) }, (_, ri) => {
                      const r = scalar.matrix.row_start + ri;
                      return (
                        <tr key={r}>
                          <th>{r}</th>
                          {scalar.matrix.cells.filter((c) => c.r === r).sort((a, b) => a.c - b.c).map((c) => (
                            <td key={c.c} className={c.selected ? "sel" : c.nonfinite ? "bad" : ""} title={`c=(${c.r}, ${c.c}) ${fmtExact(c.value, c.exact)}`}>{fmt(c.value, 3)}</td>
                          ))}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>

        <section className="vol-panel" aria-label="Branch editor and comparison" data-testid="vol-edit-panel">
          <div className="vol-panel-head">
            <h4>Branch editor · edit picked scalar</h4>
            {editActive && <span className="pill ok">{editWsEdits} active edit{editWsEdits === 1 ? "" : "s"} · child isolated</span>}
            {editWs?.child?.computed_through_event != null && <span className="pill ghost">child through #{editWs.child.computed_through_event}</span>}
          </div>
          {!scalar && <p className="faint small">Pick a computed cell; its exact raw scalar coordinate binds to the branch editor (ticket 09).</p>}
          {scalar && (
            <div className="vol-edit-form" data-testid="vol-edit-form" data-event-index={scalar.event.event_index} data-coord={scalar.raw.coord.join(",")} data-bound={boundKey ?? ""}>
              <div className="small vol-edit-target">
                Target boundary <b>#{scalar.event.event_index} {scalar.event.operation}</b> · slot {scalar.event.slot} · L{scalar.event.source_layer}
                {scalar.event.occurrence > 0 ? ` #${scalar.event.occurrence + 1}` : ""} · coord <span className="mono">[{scalar.raw.coord.join(", ")}]</span>
                <div className="faint">Exact raw scalar value {fmtExact(scalar.raw.value, scalar.raw.exact)}. Applying creates an isolated child counterfactual; the parent control/session/cache/RNG stay untouched. Camera in the volume viewport stays on the same viewKey while data switches to delta.</div>
              </div>
              <div className="row vol-edit-row">
                <label className="vol-field"><span className="faint">New finite scalar value</span>
                  <input className="input mono vol-num" value={editValue} onChange={(e) => { setEditValue(e.target.value); setBoundKey(null); }} data-testid="vol-edit-value" />
                </label>
                <label className="vol-field"><span className="faint">Timing</span>
                  <select className="input dbg-select" value={editTiming} onChange={(e) => { setEditTiming(e.target.value as any); setBoundKey(null); }} data-testid="vol-edit-timing">
                    <option value="after">after operation</option>
                    <option value="before">before hook</option>
                  </select>
                </label>
                <label className="vol-field"><span className="faint">Scope</span>
                  <select className="input dbg-select" value={editScope} onChange={(e) => { setEditScope(e.target.value as any); setBoundKey(null); }} data-testid="vol-edit-scope">
                    <option value="one_shot">one-shot</option>
                    <option value="persistent">persistent</option>
                  </select>
                </label>
              </div>
              <div className="row vol-edit-actions">
                <button type="button" className="btn sm" disabled={!!debug.edit.busy || debug.edit.previewLoading} onClick={() => void bindAndPreview()} data-testid="vol-edit-preview">Preview edit (debounced server)</button>
                <button type="button" className="btn sm primary" disabled={!!debug.edit.busy || !!debug.edit.previewLoading} onClick={() => void applyEdit()} data-testid="vol-edit-apply">Apply edit & compare delta</button>
                <button type="button" className="btn sm" disabled={!!debug.edit.busy || !(editWs?.undo_count > 0)} onClick={() => void runEditCommand("undo")} data-testid="vol-edit-undo">Undo</button>
                <button type="button" className="btn sm" disabled={!!debug.edit.busy || !(editWs?.redo_count > 0)} onClick={() => void runEditCommand("redo")} data-testid="vol-edit-redo">Redo</button>
                <button type="button" className="btn sm ghost" disabled={!!debug.edit.busy || !editActive} onClick={() => void runEditCommand("reset")} data-testid="vol-edit-reset">Reset</button>
                <button type="button" className="btn sm" disabled={!!debug.edit.busy || !editActive} onClick={() => void runEditCommand("step")} data-testid="vol-edit-step">Step child</button>
                <button type="button" className="btn sm" disabled={!!debug.edit.busy || !editActive} onClick={() => void runEditCommand("run")} data-testid="vol-edit-run">Run child</button>
              </div>
              {(editLocalError || debug.edit.error || debug.edit.previewError) && (
                <div className="dbg-alert dbg-alert-error" role="alert"><strong>Edit</strong><span>{editLocalError || debug.edit.error || debug.edit.previewError}</span></div>
              )}
              {(editLocalNotice || debug.edit.notice) && (
                <div className="dbg-alert dbg-alert-info" role="status"><span>{editLocalNotice || debug.edit.notice}</span></div>
              )}
              {debug.edit.previewLoading && <span className="faint small">Validating preview on server (read-only)…</span>}
              {preview && (
                <div className="vol-preview-box" data-testid="vol-edit-preview-box" data-dirty={previewCmp?.changed_count ?? 0}>
                  <div className="small">
                    <span className="pill">preview</span> valid · selection shape [{preview.selected_shape.join(" × ")}] · affects {preview.selected_count} coordinate(s) · dtype {preview.dtype.dtype} · timing {preview.timing}/{preview.scope}
                  </div>
                  <div className="faint small">governing input: #{preview.governing_input.event_index} {preview.governing_input.operation} · parents {preview.governing_input.input_parents.length} · preview is read-only derived exact transformation on the parent boundary tensor.</div>
                  {previewCmp && (
                    <div className="small">
                      changed cells {previewCmp.changed_count ?? 0} / {previewCmp.total ?? "?"} · max |Δ| {fmt(previewCmp.max_abs_delta ?? null, 6)} · L2 Δ {fmt(previewCmp.l2_delta ?? null, 6)}
                    </div>
                  )}
                  {previewCells.length > 0 && (
                    <div className="vol-term-list" data-testid="vol-preview-cells">
                      {previewCells.slice(0, 8).map((c: any, i: number) => (
                        <span key={i} className={`vol-term${c.changed ? " sel" : ""}${c.nonfinite || c.nonfinite_after ? " bad" : ""}`} title={`coord ${c.coord?.join(",")} before ${c.before_exact} after ${c.after_exact} Δ ${c.delta_exact}`}>
                          ({c.coord?.join(",")}) {fmt(c.before, 4)} → {fmt(c.after, 4)} <span className="mono">Δ {fmt(c.delta, 5)}</span>
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}
              {(workspaceCmp || selectedCmpCell) && (
                <div className="vol-cmp-box" data-testid="vol-edit-comparison">
                  <div className="small"><span className="pill warn">child comparison</span> {editAsSummary(workspaceCmp)}</div>
                  {changedEvents.length > 0 && (
                    <div className="faint small">
                      changed boundaries: {changedEvents.slice(0, 6).map((e: any) => `#${e.event_index} ${e.operation}${e.comparison?.max_abs_delta != null ? ` (max|Δ| ${fmt(e.comparison.max_abs_delta, 5)})` : ""}`).join(" · ")}
                    </div>
                  )}
                  {selectedCmpCell && (
                    <div className="small" data-testid="vol-selected-delta">
                      picked coord ({selectedCmpCell.cell.coord.join(",")}) in event #{selectedCmpCell.event.event_index}: parent <span className="mono">{selectedCmpCell.cell.before_exact}</span> → child <span className="mono">{selectedCmpCell.cell.after_exact}</span> · Δ{" "}
                      <b className="mono">{selectedCmpCell.cell.delta_exact}</b>
                    </div>
                  )}
                  <div className="row">
                    <button type="button" className="btn sm" disabled={!editActive} onClick={() => setView("delta")} data-testid="vol-view-delta-edit">Show edit delta volume</button>
                    <button type="button" className="btn sm ghost" disabled={!editActive} onClick={() => setView("parent")} data-testid="vol-view-parent-edit">Back to parent volume</button>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>
      </div>

      <section className="vol-panel vol-graph-panel" aria-label="Exploded operation graph">
        <div className="vol-panel-head">
          <h4>Exploded operation graph (actual recorded boundaries)</h4>
          <div className="row">
            <label className="vol-field inline"><span className="faint">Explode block slot</span>
              <select className="input dbg-select" value={graphSlot} onChange={(e) => { setGraphSlot(e.target.value); setSelectedGraphEvent(null); }} data-testid="vol-graph-slot">
                <option value="all">all slots</option>
                {planSlots.map((s) => <option key={`${s.slot}-${s.slot_id}`} value={s.slot}>slot {s.slot} · {s.slot_id} → L{s.source}</option>)}
              </select>
            </label>
            {graphLoading && <span className="faint small">Loading graph…</span>}
            {graph && <span className="faint small">recorded through #{graph.counts.recorded_through_event} · {graph.counts.nodes} nodes · {graph.counts.edges} edges · {graph.counts.external_edges} crossing-slot parent refs</span>}
          </div>
        </div>
        {graphError && <div className="dbg-alert dbg-alert-error" role="alert"><strong>Graph</strong><span>{graphError}</span></div>}
        {graph && <ExplodedGraph graph={graph} selectedEvent={selectedGraphEvent} onPickNode={pickGraphNode} />}
        <p className="faint small">{graph?.labels?.edges ?? "Directed parent links come from Python-recorded input_parents; future operations beyond the paused cursor are absent."}</p>
      </section>

      <footer className="vol-foot faint small">
        Python-authoritative calculations: replay-derived tensor captures (isolated), float64 reductions and deltas, authoritative graph_plan slot_ids from Session.viewport_scope(). Selection scope: {volume?.control_id ?? snap?.control_id} · run {volume?.run_id ?? "?"} · branch {volume?.branch ?? "?"} · seq {volume?.sequence ?? "?"}. Picking or editing never runs the model forward.
      </footer>
    </section>
  );
}

function editAsSummary(cmp: any): string {
  if (!cmp) return "no comparison yet";
  const child = cmp.child ?? {};
  const changed = (cmp.events ?? []).filter((e: any) => e.changed).length;
  return `${changed} changed boundary event(s); unchanged before edit through #${child.unchanged_before_edit ?? "?"}; parent untouched; child computed through #${child.computed_through_event ?? "?"}`;
}

export default ActivationVolumeWorkbench;
