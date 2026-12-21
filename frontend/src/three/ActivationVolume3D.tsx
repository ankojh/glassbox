import React, { useCallback, useLayoutEffect, useMemo, useRef } from "react";
import { ThreeEvent, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { Viewport } from "./viewport/Viewport";
import type { SceneContext, ViewportColumn, ViewportItem } from "./viewport/types";
import type { ViewportScope } from "../store";
import { viewportScopeKey } from "../store";
import { useViewportSelection } from "./viewport/selection";
import { additiveFromEvent, isClickGesture, pickHit } from "./viewport/picking";
import type { VolumeCell, VolumeResponse } from "../volume/api";

export type VolumeDisplayMode = "height" | "color";

type Props = {
  cells: VolumeCell[];
  axes: VolumeResponse["axes"];
  domains: VolumeResponse["domains"];
  scope?: ViewportScope | null;
  currentRevision?: number;
  theme: "light" | "dark";
  selectedId: string | null;
  onSelectCell?: (id: string, additive?: boolean) => void;
  onClearSelection?: () => void;
  displayMode: VolumeDisplayMode;
  threshold: { min: number | null; max: number | null };
  range: { min: number | null; max: number | null };
  sliceZ: number | null;
  labels?: string[];
  height?: number;
  delta?: boolean;
};

const COLUMNS: ViewportColumn[] = [
  { key: "token", label: "token", width: "minmax(86px, 1.3fr)" },
  { key: "tok", label: "tok #", width: "46px", align: "right", title: "token index in context" },
  { key: "uid", label: "uid", width: "48px", align: "right", title: "stable token uid" },
  { key: "slot", label: "slot", width: "44px", align: "right", title: "execution slot index" },
  { key: "slot_id", label: "slot_id", width: "92px", title: "stable graph_plan slot id" },
  { key: "layer", label: "L", width: "36px", align: "right", title: "source layer + occurrence" },
  { key: "feature", label: "feature", width: "112px", title: "exact feature or half-open bin [lo, hi)" },
  { key: "state", label: "state", width: "96px" },
  { key: "value", label: "value (exact)", width: "112px", align: "right" },
  { key: "exact", label: "raw repr", width: "128px", align: "right" },
];

function shortText(t: string, n = 14): string {
  const s = String(t ?? "").replace(/\n/g, "\\n").replace(/\t/g, "\\t");
  return s.length > n ? `${s.slice(0, n)}…` : s;
}

function inRange(v: number | null, r: { min: number | null; max: number | null }): boolean {
  if (r.min == null && r.max == null) return true;
  if (v == null || !Number.isFinite(v)) return false;
  if (r.min != null && v < r.min) return false;
  if (r.max != null && v > r.max) return false;
  return true;
}

function signedColor(v: number | null, maxAbs: number, theme: "light" | "dark", dim: boolean, selected: boolean): THREE.Color {
  const c = new THREE.Color();
  if (v == null || !Number.isFinite(v)) {
    c.set(theme === "dark" ? "#6b7280" : "#9aa3ad");
  } else {
    const t = Math.min(1, Math.sqrt(Math.abs(v) / Math.max(maxAbs, 1e-9)));
    const pos = new THREE.Color(theme === "dark" ? "#f59e0b" : "#c2410c");
    const neg = new THREE.Color(theme === "dark" ? "#60a5fa" : "#1d4ed8");
    const zero = new THREE.Color(theme === "dark" ? "#64748b" : "#cbd5e1");
    c.copy(zero).lerp(v >= 0 ? pos : neg, 0.18 + 0.82 * t);
  }
  if (dim) c.lerp(new THREE.Color(theme === "dark" ? "#1f2937" : "#eceff3"), 0.72);
  if (selected) c.offsetHSL(0, 0.05, theme === "dark" ? 0.16 : -0.1);
  return c;
}

type Extra = {
  cell: VolumeCell;
  computed: boolean;
  missing: boolean;
  visible: boolean;
  inThreshold: boolean;
  inRange: boolean;
  sliceDim: boolean;
  height: number;
  width: number;
  depth: number;
  value: number | null;
};

function VolumeInstances({
  ctx,
  kind,
  theme,
  displayMode,
  threshold,
  range,
  sliceZ,
  maxAbs,
}: {
  ctx: SceneContext;
  kind: "computed" | "missing";
  theme: "light" | "dark";
  displayMode: VolumeDisplayMode;
  threshold: { min: number | null; max: number | null };
  range: { min: number | null; max: number | null };
  sliceZ: number | null;
  maxAbs: number;
}) {
  const ref = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree((s) => s.invalidate);
  const selectedKey = useMemo(() => Array.from(ctx.selectedIds).sort().join(","), [ctx.selectedIds]);
  const entries = useMemo(() => {
    const out: { id: string; extra: Extra }[] = [];
    for (const it of ctx.items) {
      const ex = it.extra as Extra;
      if (!ex) continue;
      if (kind === "computed" && ex.computed) out.push({ id: it.id, extra: ex });
      if (kind === "missing" && ex.missing) out.push({ id: it.id, extra: ex });
    }
    return out;
  }, [ctx.items, kind]);
  const count = Math.max(1, entries.length);

  useLayoutEffect(() => {
    const m = ref.current;
    if (!m) return;
    const o = new THREE.Object3D();
    const hasSel = ctx.selectedIds.size > 0;
    for (let i = 0; i < entries.length; i++) {
      const { id, extra } = entries[i];
      const item = ctx.byId.get(id);
      const w = item?.world ?? [0, 0, 0];
      const isolatedOut = ctx.isolate && hasSel && !ctx.selectedIds.has(id);
      const selected = ctx.selectedIds.has(id);
      const primary = ctx.primaryId === id;
      if (kind === "missing") {
        const hide = isolatedOut;
        o.position.set(w[0], w[1], w[2]);
        o.scale.set(hide ? 0 : extra.width * 0.88, hide ? 0 : extra.height, hide ? 0 : extra.depth * 0.88);
        o.updateMatrix();
        m.setMatrixAt(i, o.matrix);
        const c = new THREE.Color(primary ? "#f07a1a" : selected ? "#f0b45a" : theme === "dark" ? "#5b6b8c" : "#7c8aa5");
        m.setColorAt(i, c);
        continue;
      }
      const show = extra.visible && !isolatedOut;
      const sliceDim = extra.sliceDim && sliceZ != null;
      const rangeMiss = (range.min != null || range.max != null) && !extra.inRange;
      const height = show ? extra.height * (sliceDim ? 0.35 : rangeMiss ? 0.28 : 1) : 0;
      o.position.set(w[0], show ? w[1] : 0, w[2]);
      o.scale.set(show ? extra.width : 0, show ? Math.max(0.0001, height) : 0, show ? extra.depth : 0);
      o.updateMatrix();
      m.setMatrixAt(i, o.matrix);
      const val = displayMode === "height" ? extra.value : extra.value;
      const c = signedColor(val, maxAbs, theme, sliceDim || rangeMiss, selected || primary);
      m.setColorAt(i, c);
    }
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
    if (m.boundingSphere) m.boundingSphere = null as any;
    try { (m as any).computeBoundingSphere?.(); } catch {}
    invalidate();
  }, [entries, kind, ctx.items, ctx.byId, ctx.selectedIds, selectedKey, ctx.primaryId, ctx.isolate, theme, displayMode, threshold.min, threshold.max, range.min, range.max, sliceZ, maxAbs, invalidate]);

  if (entries.length === 0) return null;

  const hitId = (e: ThreeEvent<MouseEvent> | ThreeEvent<PointerEvent>): string | null => {
    const hit = pickHit(e, ctx.clip, ref.current, "instances");
    if (!hit || hit.instanceId === undefined) return null;
    const row = entries[hit.instanceId];
    if (!row) return null;
    if (kind === "computed") {
      const ex = row.extra;
      if (!ex.visible) return null;
      if (!ex.inThreshold && threshold.min == null && threshold.max == null) return null;
      if (!ex.inThreshold) return null;
    }
    if (ctx.isolate && ctx.selectedIds.size > 0 && !ctx.selectedIds.has(row.id)) return null;
    return row.id;
  };

  const onClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    if (!isClickGesture(e)) return;
    const id = hitId(e);
    if (id) ctx.onPick(id, additiveFromEvent(e));
  };
  const onDoubleClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    const id = hitId(e);
    if (id) ctx.onFocusPick(id);
  };
  const onPointerMove = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    ctx.onHover(hitId(e));
  };

  return (
    <instancedMesh
      key={`${kind}-${count}`}
      ref={ref}
      args={[undefined as any, undefined as any, count]}
      frustumCulled={false}
      renderOrder={kind === "missing" ? 1 : 2}
      onClick={onClick}
      onDoubleClick={onDoubleClick}
      onPointerMove={onPointerMove}
      onPointerOut={() => ctx.onHover(null)}
    >
      <boxGeometry args={[1, 1, 1]} />
      {kind === "missing" ? (
        <meshBasicMaterial transparent opacity={0.16} wireframe depthWrite={false} color="#6b7c9e" />
      ) : (
        <meshLambertMaterial transparent opacity={0.94} />
      )}
    </instancedMesh>
  );
}

function VolumeScene({
  ctx,
  theme,
  displayMode,
  threshold,
  range,
  sliceZ,
  maxAbs,
}: {
  ctx: SceneContext;
  theme: "light" | "dark";
  displayMode: VolumeDisplayMode;
  threshold: { min: number | null; max: number | null };
  range: { min: number | null; max: number | null };
  sliceZ: number | null;
  maxAbs: number;
}) {
  const bounds = useMemo(() => {
    let mx = 1;
    for (const it of ctx.items) {
      const w = it.world;
      mx = Math.max(mx, Math.abs(w[0]) + 1, Math.abs(w[2]) + 1);
    }
    return mx;
  }, [ctx.items]);
  return (
    <>
      <ambientLight intensity={0.82} />
      <directionalLight position={[8, 16, 10]} intensity={1.15} />
      <directionalLight position={[-8, -10, -6]} intensity={0.35} />
      <gridHelper
        args={[Math.max(6, bounds * 2.2), 12, theme === "dark" ? "#3a4354" : "#c7ccd4", theme === "dark" ? "#262b36" : "#e3e6eb"]}
      />
      <VolumeInstances ctx={ctx} kind="missing" theme={theme} displayMode={displayMode} threshold={threshold} range={range} sliceZ={sliceZ} maxAbs={maxAbs} />
      <VolumeInstances ctx={ctx} kind="computed" theme={theme} displayMode={displayMode} threshold={threshold} range={range} sliceZ={sliceZ} maxAbs={maxAbs} />
    </>
  );
}

export function ActivationVolume3D(props: Props) {
  const {
    cells, axes, domains, scope, currentRevision, theme, selectedId, onSelectCell, onClearSelection,
    displayMode, threshold, range, sliceZ, labels = [], height = 380, delta = false,
  } = props;

  const tokens = axes.token;
  const slots = axes.slot;
  const feed = axes.feature;
  const T = Math.max(1, tokens.length);
  const L = Math.max(1, slots.length);
  const Z = Math.max(1, feed.bin_count || 1);
  const sx = Math.min(1.15, 6.5 / Math.max(T, 1));
  const sz = Math.min(0.95, 4.8 / Math.max(Z, 1));
  const maxAbs = useMemo(() => {
    let mx = 0;
    for (const c of cells) {
      if (c.computed && typeof c.value === "number" && Number.isFinite(c.value)) mx = Math.max(mx, Math.abs(c.value));
    }
    return mx > 0 ? mx : Math.max(1e-9, Number(domains.absmax ?? 0) || 1e-9);
  }, [cells, domains.absmax]);

  const tokenPos = useMemo(() => {
    const m = new Map<number, number>();
    tokens.forEach((t, i) => m.set(Number(t.uid), i));
    return m;
  }, [tokens]);
  const slotPos = useMemo(() => {
    const m = new Map<number, number>();
    slots.forEach((s, i) => m.set(Number(s.slot), i));
    return m;
  }, [slots]);

  const items = useMemo<ViewportItem[]>(() => {
    const out: ViewportItem[] = [];
    for (const cell of cells) {
      const xi = tokenPos.get(Number(cell.token_uid)) ?? (cell.token_index >= 0 ? cell.token_index : 0);
      const yi = slotPos.get(Number(cell.slot)) ?? cell.slot_index;
      const zi = cell.z_index;
      const x = (xi - (T - 1) / 2) * sx;
      const z = (zi - (Z - 1) / 2) * sz;
      const computed = !!cell.computed;
      const v = computed && typeof cell.value === "number" && Number.isFinite(cell.value) ? cell.value : null;
      const inThreshold = !computed ? false : inRange(v, threshold);
      const inRangeSel = !computed ? false : inRange(v, range);
      const sliceDim = !!feed && feed.mode === "binned" && sliceZ != null && zi !== sliceZ;
      const visible = computed && inThreshold;
      let h = 0.04;
      let y = 0.02;
      if (computed) {
        if (displayMode === "height") {
          const mag = v == null ? 0 : Math.min(1, Math.abs(v) / maxAbs);
          h = 0.16 + mag * 2.25;
          y = v != null && v < 0 ? -h / 2 : h / 2;
        } else {
          h = 0.22;
          y = 0.11;
        }
      }
      const world: [number, number, number] = [x, y, z];
      const tokenText = cell.token_text ?? tokens[xi]?.text ?? `uid ${cell.token_uid}`;
      const featureText = cell.feature_mode === "exact"
        ? `f=${cell.feature_index}`
        : `bin ${cell.bin_index} [${cell.bin_lo}, ${cell.bin_hi})`;
      const rangeOn = range.min != null || range.max != null;
      const state = computed ? (visible ? (rangeOn ? (inRangeSel ? "in range" : "outside range") : "computed") : "filtered out") : `uncomputed · ${cell.missing_reason ?? "missing"}`;
      const valText = computed
        ? (delta ? `Δ ${cell.exact ?? "nonfinite"}` : (cell.exact ?? "nonfinite"))
        : "—";
      const label = `token #${cell.token_index} ${shortText(tokenText)} (uid ${cell.token_uid}) · slot ${cell.slot} ${cell.slot_id} → L${cell.source_layer}${cell.occurrence > 0 ? ` #${cell.occurrence + 1}` : ""} · ${featureText} · ${computed ? (delta ? `Δ ${cell.exact ?? "nonfinite"}` : (cell.exact ?? "nonfinite")) : "uncomputed"}`;
      const extra: Extra = {
        cell, computed, missing: !computed, visible, inThreshold, inRange: inRangeSel, sliceDim,
        height: h, width: sx * 0.68, depth: sz * 0.68, value: v,
      };
      out.push({
        id: cell.id,
        world,
        label,
        value: v,
        extra,
        cells: [
          `${shortText(tokenText)}\n${cell.token_piece && cell.token_piece !== tokenText ? shortText(cell.token_piece, 10) : ""}`.trim(),
          cell.token_index,
          cell.token_uid,
          cell.slot,
          cell.slot_id,
          `L${cell.source_layer}${cell.occurrence > 0 ? `#${cell.occurrence + 1}` : ""}`,
          cell.feature_mode === "exact" ? `f${cell.feature_index}` : `[${cell.bin_lo}, ${cell.bin_hi})`,
          state,
          valText,
          computed ? (cell.exact ?? "nonfinite") : "—",
        ],
        searchText: `${cell.id} op ${cell.operation} token ${cell.token_index} ${tokenText} uid ${cell.token_uid} slot ${cell.slot} ${cell.slot_id} layer L${cell.source_layer} feature ${featureText} ${cell.feature_mode} ${cell.statistic ?? ""} status ${state} value ${valText}`,
      });
    }
    return out;
  }, [cells, tokenPos, slotPos, T, Z, sx, sz, threshold.min, threshold.max, range.min, range.max, feed, sliceZ, displayMode, maxAbs, delta, tokens]);

  const byId = useMemo(() => new Map(items.map((it) => [it.id, it])), [items]);
  const scopeKey = viewportScopeKey(scope, currentRevision);
  const externalPrimaryId = selectedId && byId.has(selectedId) ? selectedId : null;
  const selection = useViewportSelection({
    scopeKey,
    items,
    externalPrimaryId,
    onPrimaryChange: (id, meta) => {
      if (!id) {
        onClearSelection?.();
      } else {
        onSelectCell?.(id, !!meta.additive);
      }
    },
  });

  const defaultCamera = useMemo<{ position: [number, number, number]; target: [number, number, number]; fov: number }>(() => {
    const span = Math.max(T * sx, L * 0.9, Z * sz, 3);
    return { position: [span * 0.95, span * 1.15, span * 1.35], target: [0, 0, 0], fov: 42 };
  }, [T, sx, L, Z, sz]);

  const renderScene = useCallback(
    (ctx: SceneContext) => (
      <VolumeScene
        ctx={ctx}
        theme={theme === "dark" ? "dark" : "light"}
        displayMode={displayMode}
        threshold={threshold}
        range={range}
        sliceZ={sliceZ}
        maxAbs={maxAbs}
      />
    ),
    [theme, displayMode, threshold.min, threshold.max, range.min, range.max, sliceZ, maxAbs],
  );

  const derivedLabels = useMemo(() => {
    const out = labels.filter(Boolean);
    out.push(`zero baseline 0 · max |value| ${maxAbs.toPrecision(4)} · missing regions transparent wireframe (no fabricated zero)`);
    return out;
  }, [labels, maxAbs]);

  const legend = (
    <div className="vp-legend vol-legend">
      <span><span className="swatch" style={{ background: "#1d4ed8" }} /> negative ↓ below zero</span>
      <span><span className="swatch" style={{ background: "#cbd5e1" }} /> near zero</span>
      <span><span className="swatch" style={{ background: "#c2410c" }} /> positive ↑ above zero</span>
      <span><span className="swatch vol-legend-missing" /> uncomputed / missing (transparent)</span>
      <span><span className="swatch" style={{ background: "#f07a1a" }} /> selected / crosshair</span>
    </div>
  );

  return (
    <Viewport
      viewKey="activation-volume"
      sceneKind="volume"
      title="Activation volume 3D viewport"
      items={items}
      columns={COLUMNS}
      selectedIds={selection.selectedIds}
      primaryId={selection.primaryId}
      onSelect={(id, additive, source) => selection.select(id, additive, source)}
      onClearSelection={() => selection.clear("clear")}
      renderScene={renderScene}
      theme={theme === "dark" ? "dark" : "light"}
      defaultCamera={defaultCamera}
      height={height}
      axisLabels={["token (context index · uid)", "execution slot (slot_id)", feed.mode === "binned" ? "feature bin [lo, hi)" : `feature (${feed.axis})`]}
      legend={legend}
      scope={scope}
      currentRevision={currentRevision}
      scopeNotice={selection.scopeNotice}
      derivedLabels={derivedLabels}
      tableLabel={`Activation volume cells · tokens × execution slots × feature ${feed.mode === "binned" ? "bins" : feed.mode} (exact Python values, bound to scope; uncomputed cells explicit)`}
      searchPlaceholder="filter rows (token, uid, slot_id, layer, feature, state…)"
    />
  );
}
